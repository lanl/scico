#!/usr/bin/env python
# -*- coding: utf-8 -*-
# This file is part of the SCICO package. Details of the copyright
# and user license can be found in the 'LICENSE.txt' file distributed
# with the package.

r"""
TV-Regularized Sparse-View CT Reconstruction via Consensus ADMM
=================================================================

This example demonstrates solution of a sparse-view CT reconstruction
problem with isotropic total variation (TV) regularization

  $$\mathrm{argmin}_{\mathbf{x}} \; (1/2) \| \mathbf{y} - A \mathbf{x}
  \|_2^2 + \lambda R(\mathbf{x}) \;,$$

where $A$ is the X-ray transform (the CT forward projection operator),
$\mathbf{y}$ is the sinogram, and $R$ is the isotropic TV norm, via
[optimize.ConsensusADMM](../_autosummary/scico.optimize.rst#scico.optimize.ConsensusADMM)
rather than the companion
[example script](ct_astra_tv_admm.rst)'s
[optimize.MultiBlockADMM](../_autosummary/scico.optimize.rst#scico.optimize.MultiBlockADMM).

Rather than solving directly with the full set of projection angles,
the projections are partitioned into a number of disjoint angular
subsets, each associated with its own data-fidelity term
$f_i(\mathbf{x}_i) = (1/2) \| \mathbf{y}_i - A_i \mathbf{x}_i \|_2^2$,
where $A_i$ is the projector for subset $i$ and $\mathbf{y}_i$ is the
corresponding partial sinogram. These are combined via a consensus
constraint $\mathbf{x}_i = \mathbf{z}$ with a single shared
TV-regularized reconstruction $\mathbf{z}$. This illustrates the
typical motivation for the consensus form of ADMM: the
$\mathbf{x}_i$-updates, one per angular subset, are independent of one
another and so can be computed in parallel, which can be useful when
the full forward operator is too large or expensive to apply as a
single unit, or when projection data originate from independent
acquisitions (e.g. multiple scanners or detector modules) that are to
be combined into a single reconstruction. Since the TV norm does not
have a closed form proximal operator, an approximation is used, via
[functional.IsotropicTVNorm](../_autosummary/scico.functional.rst#scico.functional.IsotropicTVNorm),
and the consensus update exploits this approximation, via
[optimize.admm.ProxConsensusSubproblemSolver](../_autosummary/scico.optimize.admm.rst#scico.optimize.admm.ProxConsensusSubproblemSolver).
For comparison, the same problem is also solved directly, via the full
set of projection angles and an exact TV proximal operator, using
[optimize.ADMM](../_autosummary/scico.optimize.rst#scico.optimize.ADMM).
"""

import numpy as np

import komplot as kplt

import scico.numpy as snp
from scico import functional, linop, loss, metric
from scico.linop.xray.astra import XRayTransform2D
from scico.optimize import ADMM, ConsensusADMM
from scico.optimize.admm import LinearSubproblemSolver, ProxConsensusSubproblemSolver
from scico.util import device_info
from scico.xdesign import Foam, discrete_phantom

"""
Create a ground truth image.
"""
N = 512  # phantom size
np.random.seed(1234)
x_gt = snp.array(discrete_phantom(Foam(size_range=[0.075, 0.0025], gap=1e-3, porosity=1), size=N))


"""
Configure CT projection operators and generate synthetic measurements.
Projection angles are partitioned into disjoint, interleaved subsets,
one per consensus block, so that each subset still spans the full
angular range (just more sparsely) rather than being restricted to a
limited angular range.
"""
n_projection = 45  # total number of projections, across all subsets
n_block = 3  # number of consensus blocks
angles = np.linspace(0, np.pi, n_projection, endpoint=False)  # evenly spaced projection angles
det_count = int(N * 1.05 / np.sqrt(2.0))
det_spacing = np.sqrt(2)

A_list = [
    XRayTransform2D(x_gt.shape, det_count, det_spacing, angles[i::n_block]) for i in range(n_block)
]
y_list = [A_i @ x_gt for A_i in A_list]

# Full-angle projector and sinogram, for the centralized comparison solve.
A = XRayTransform2D(x_gt.shape, det_count, det_spacing, angles)
y = A @ x_gt


"""
Set up problem parameters common to both solvers. The two solvers use
different TV regularization parameters since the approximate TV prox
used by the consensus solver (see below) responds differently, in
scale, to its regularization parameter than the exact TV prox used by
the centralized solver.
"""
λ_centralized = 2e0  # TV regularization parameter for the centralized solve
λ_consensus = 1.5e-1  # TV regularization parameter for the consensus solve
ρ = 5e0  # ADMM/ConsensusADMM penalty parameter
maxiter = 50  # number of iterations
cg_tol = 1e-4  # CG relative tolerance
cg_maxiter = 25  # maximum CG iterations per solver step

x0 = snp.clip(A.fbp(y), 0, 1.0)


"""
Solve via the full set of projection angles, using
[optimize.ADMM](../_autosummary/scico.optimize.rst#scico.optimize.ADMM)
with an exact TV proximal operator, for comparison with the consensus
solution below.
"""
# The append=0 option makes the results of horizontal and vertical
# finite differences the same shape, which is required for the L21Norm,
# which is used so that g(Cx) corresponds to isotropic TV.
C = linop.FiniteDifference(input_shape=x_gt.shape, append=0)
g = λ_centralized * functional.L21Norm()
f = loss.SquaredL2Loss(y=y, A=A)

solver_centralized = ADMM(
    f=f,
    g=g,
    A=C,
    rho=ρ,
    x0=x0,
    maxiter=maxiter,
    x_subproblem_solver=LinearSubproblemSolver(cg_kwargs={"tol": cg_tol, "maxiter": cg_maxiter}),
    itstat_options={"display": True, "period": 5},
)
print(f"Solving on {device_info()}\n")
print("Centralized solve (full angle set, exact TV prox)")
solver_centralized.solve()
x_centralized = snp.clip(solver_centralized.x, 0, 1.0)


"""
Solve the same problem via consensus ADMM, splitting the projection
angles into independent subsets, each with its own data-fidelity term
and projector, combined via a single shared TV-regularized
reconstruction.
"""
f_list = [
    loss.SquaredL2Loss(y=y_i, A=A_i, prox_kwargs={"tol": cg_tol, "maxiter": cg_maxiter})
    for y_i, A_i in zip(y_list, A_list)
]
B_list = [linop.Identity(x_gt.shape) for _ in range(n_block)]
rho_list = [ρ] * n_block
g_consensus = λ_consensus * functional.IsotropicTVNorm(input_shape=x_gt.shape)

solver_consensus = ConsensusADMM(
    f_list=f_list,
    B_list=B_list,
    rho_list=rho_list,
    g=g_consensus,
    z0=x0,
    maxiter=maxiter,
    z_subproblem_solver=ProxConsensusSubproblemSolver(),
    itstat_options={"display": True, "period": 5},
)
print("\nConsensus solve (%d angular subsets, approximate TV prox)" % n_block)
solver_consensus.solve()
hist_consensus = solver_consensus.itstat_object.history(transpose=True)
x_consensus = snp.clip(solver_consensus.z, 0, 1.0)


"""
Show the recovered images.
"""
fig, ax = kplt.subplots(
    nrows=1, ncols=4, cbar=[False, False, False, True], sharex=True, sharey=True, figsize=(20, 5)
)
kplt.imview(x_gt, title="Ground truth", cmap=kplt.cm.Blues, ax=ax[0])
kplt.imview(
    x0,
    title="FBP Reconstruction: \nSNR: %.2f (dB), MAE: %.3f"
    % (metric.snr(x_gt, x0), metric.mae(x_gt, x0)),
    cmap=kplt.cm.Blues,
    ax=ax[1],
)
kplt.imview(
    x_centralized,
    title="Centralized ADMM\nSNR: %.2f (dB), MAE: %.3f"
    % (metric.snr(x_gt, x_centralized), metric.mae(x_gt, x_centralized)),
    cmap=kplt.cm.Blues,
    ax=ax[2],
)
imv = kplt.imview(
    x_consensus,
    title="Consensus ADMM\nSNR: %.2f (dB), MAE: %.3f"
    % (metric.snr(x_gt, x_consensus), metric.mae(x_gt, x_consensus)),
    cmap=kplt.cm.Blues,
    ax=ax[3],
)
imv.cbar_axes.set_ylabel("arbitrary units")
fig.show()


"""
Plot convergence statistics for the consensus solve.
"""
fig, ax = kplt.subplots(nrows=1, ncols=2, figsize=(12, 5))
kplt.plot(
    hist_consensus.Objective,
    title="Objective function",
    xlabel="Iteration",
    ylabel="Functional value",
    ax=ax[0],
)
kplt.plot(
    snp.array((hist_consensus.Prml_Rsdl, hist_consensus.Dual_Rsdl)).T,
    ylog=True,
    title="Residuals",
    xlabel="Iteration",
    legend=("Primal", "Dual"),
    ax=ax[1],
)
fig.show()


input("\nWaiting for input to close figures and exit")
