#!/usr/bin/env python
# -*- coding: utf-8 -*-
# This file is part of the SCICO package. Details of the copyright
# and user license can be found in the 'LICENSE.txt' file distributed
# with the package.

r"""
PPP (with BM3D) CT Reconstruction (ADMM with Fast SVMBIR Prox)
==============================================================

This example demonstrates the use of the ADMM Plug-and-Play Priors (PPP)
algorithm :cite:`venkatakrishnan-2013-plugandplay2`
:cite:`kamilov-2023-plugandplay` to solve the same tomographic
reconstruction problem

  $$\mathrm{argmin}_{\mathbf{x}} \; (1/2) \| \mathbf{y} - A \mathbf{x}
  \|_W^2 + R(\mathbf{x}) + \iota_{\mathrm{NN}}(\mathbf{x}) \;,$$

as the [CG version](ct_svmbir_ppp_bm3d_admm_cg.rst) of this example,
where $A$ is the SVMBIR :cite:`svmbir-2020` tomographic projector,
$\mathbf{y}$ is the sinogram, $W$ is a diagonal weighting operator
derived from the statistical noise model, $R$ is a pseudo-functional
having the BM3D denoiser :cite:`dabov-2008-image` as its proximal
operator, and $\iota_{\mathrm{NN}}$ is the indicator function of the
non-negativity constraint. Here, the data fidelity term is instead
included as one of the ADMM $g$ functionals, so that the optimization
with respect to the data fidelity is able to exploit the internal prox
of
[svmbir.SVMBIRSquaredL2Loss](../_autosummary/scico.linop.xray.svmbir.rst#scico.linop.xray.svmbir.SVMBIRSquaredL2Loss)
and
[svmbir.SVMBIRExtendedLoss](../_autosummary/scico.linop.xray.svmbir.rst#scico.linop.xray.svmbir.SVMBIRExtendedLoss),
avoiding the need for CG sub-iterations.

Two ways of exploiting the SVMBIR internal prox are explored in this
example:
1. Using `SVMBIRSquaredL2Loss` together with the BM3D pseudo-functional
   and a separate
   [functional.NonNegativeIndicator](../_autosummary/scico.functional.rst#scico.functional.NonNegativeIndicator),
   solved via
   [optimize.MultiBlockADMM](../_autosummary/scico.optimize.rst#scico.optimize.MultiBlockADMM)
   since there are three functionals (the loss and the two priors)
   sharing the same reconstruction variable, and
2. Using `SVMBIRExtendedLoss`, which builds the non-negativity
   constraint into its own prox, together with the BM3D
   pseudo-functional. Since this leaves only two functionals, each
   accessed via its own prox, this is instead solved via the simpler
   two-functional
   [optimize.ADMM](../_autosummary/scico.optimize.rst#scico.optimize.ADMM),
   with the loss playing the role of `f` and the BM3D pseudo-functional
   the role of `g`.
"""

import numpy as np

import komplot as kplt
import svmbir
from matplotlib.ticker import MaxNLocator

import scico.numpy as snp
from scico import metric
from scico.functional import BM3D, NonNegativeIndicator, ZeroFunctional
from scico.linop import Diagonal, Identity
from scico.linop.xray.svmbir import (
    SVMBIRExtendedLoss,
    SVMBIRSquaredL2Loss,
    XRayTransform,
)
from scico.optimize import ADMM, MultiBlockADMM
from scico.optimize.admm import LinearMultiBlockSubproblemSolver
from scico.util import device_info
from scico.xdesign import Foam, discrete_phantom

"""
Generate a ground truth image.
"""
N = 256  # image size
density = 0.025  # attenuation density of the image
np.random.seed(1234)
x_gt = discrete_phantom(Foam(size_range=[0.075, 0.005], gap=2e-3, porosity=1.0), size=N - 10)
x_gt = x_gt / np.max(x_gt) * density
x_gt = np.pad(x_gt, 5)
x_gt[x_gt < 0] = 0


"""
Generate tomographic projector and sinogram.
"""
num_angles = int(N / 2)
num_channels = N
angles = snp.linspace(0, snp.pi, num_angles, endpoint=False, dtype=snp.float32)
A = XRayTransform(x_gt.shape, angles, num_channels)
sino = A @ x_gt


"""
Impose Poisson noise on sinogram. Higher max_intensity means less noise.
"""
max_intensity = 2000
expected_counts = max_intensity * np.exp(-sino)
noisy_counts = np.random.poisson(expected_counts).astype(np.float32)
noisy_counts[noisy_counts == 0] = 1  # deal with 0s
y = -np.log(noisy_counts / max_intensity)


"""
Reconstruct using default prior of SVMBIR :cite:`svmbir-2020`.
"""
weights = svmbir.calc_weights(y, weight_type="transmission")

x_mrf = svmbir.recon(
    np.array(y[:, np.newaxis]),
    np.array(angles),
    weights=weights[:, np.newaxis],
    num_rows=N,
    num_cols=N,
    positivity=True,
    verbose=0,
)[0]


"""
Convert numpy arrays to jax arrays.
"""
y = snp.array(y)
x0 = snp.array(x_mrf)
weights = snp.array(weights)


"""
Set problem parameters and BM3D pseudo-functional.
"""
ρ = 10  # ADMM penalty parameter
σ = density * 0.26  # denoiser sigma
g0 = σ * ρ * BM3D()


"""
Set up problem using `SVMBIRSquaredL2Loss` and `NonNegativeIndicator`.
"""
f_l2loss = SVMBIRSquaredL2Loss(
    y=y, A=A, W=Diagonal(weights), scale=0.5, prox_kwargs={"maxiter": 5, "ctol": 0.0}
)
g1 = NonNegativeIndicator()

solver_l2loss = MultiBlockADMM(
    f=ZeroFunctional(),
    g_list=[f_l2loss, g0, g1],
    C_list=[Identity(x_mrf.shape), Identity(x_mrf.shape), Identity(x_mrf.shape)],
    rho_list=[ρ, ρ, ρ],
    x0=x0,
    maxiter=20,
    subproblem_solver=LinearMultiBlockSubproblemSolver(cg_kwargs={"tol": 1e-3, "maxiter": 100}),
    itstat_options={"display": True, "period": 5},
)


"""
Run the ADMM solver.
"""
print(f"Solving on {device_info()}\n")
x_l2loss = solver_l2loss.solve()
hist_l2loss = solver_l2loss.itstat_object.history(transpose=True)


"""
Set up problem using `SVMBIRExtendedLoss`, without need for `NonNegativeIndicator`.
"""
f_extloss = SVMBIRExtendedLoss(
    y=y,
    A=A,
    W=Diagonal(weights),
    scale=0.5,
    positivity=True,
    prox_kwargs={"maxiter": 5, "ctol": 0.0},
)

solver_extloss = ADMM(
    f=f_extloss,
    g=g0,
    rho=ρ,
    x0=x0,
    maxiter=20,
    itstat_options={"display": True, "period": 5},
)


"""
Run the ADMM solver.
"""
print()
x_extloss = solver_extloss.solve()
hist_extloss = solver_extloss.itstat_object.history(transpose=True)


"""
Show the recovered images.
"""
norm = kplt.colors.Normalize(vmin=-0.1 * density, vmax=1.2 * density)
fig, ax = kplt.subplots(2, 2, cbar="shared", sharex=True, sharey=True, figsize=(15, 14))
kplt.imview(x_gt, title="Ground Truth Image", cmap="Blues", ax=ax[0, 0], norm=norm)
kplt.imview(
    x_mrf,
    title=f"MRF (PSNR: {metric.psnr(x_gt, x_mrf):.2f} dB)",
    cmap="Blues",
    ax=ax[0, 1],
    norm=norm,
)
kplt.imview(
    x_l2loss,
    title=f"SquaredL2Loss + non-negativity (PSNR: {metric.psnr(x_gt, x_l2loss):.2f} dB)",
    cmap="Blues",
    ax=ax[1, 0],
    norm=norm,
)
kplt.imview(
    x_extloss,
    title=f"ExtendedLoss (PSNR: {metric.psnr(x_gt, x_extloss):.2f} dB)",
    cmap="Blues",
    ax=ax[1, 1],
    norm=norm,
)
fig.show()


"""
Plot convergence statistics.
"""
fig, ax = kplt.subplots(1, 2, figsize=(15, 5))
kplt.plot(
    snp.array((hist_l2loss.Prml_Rsdl, hist_l2loss.Dual_Rsdl)).T,
    ylog=True,
    title="Residuals (SquaredL2Loss + non-negativity)",
    xlabel="Iteration",
    legend=("Primal", "Dual"),
    ax=ax[0],
)
ax[0].set_ylim([1e-1, 5e0])
ax[0].xaxis.set_major_locator(MaxNLocator(integer=True))
kplt.plot(
    snp.array((hist_extloss.Prml_Rsdl, hist_extloss.Dual_Rsdl)).T,
    ylog=True,
    title="Residuals (ExtendedLoss)",
    xlabel="Iteration",
    legend=("Primal", "Dual"),
    ax=ax[1],
)
ax[1].set_ylim([1e-1, 5e0])
ax[1].xaxis.set_major_locator(MaxNLocator(integer=True))
fig.show()


input("\nWaiting for input to close figures and exit")
