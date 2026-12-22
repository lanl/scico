#!/usr/bin/env python
# -*- coding: utf-8 -*-
# This file is part of the SCICO package. Details of the copyright
# and user license can be found in the 'LICENSE.txt' file distributed
# with the package.

r"""
PPP (with BM3D) CT Reconstruction (ADMM with CG Subproblem Solver)
==================================================================

This example demonstrates the use of the ADMM Plug-and-Play Priors (PPP)
algorithm :cite:`venkatakrishnan-2013-plugandplay2`
:cite:`kamilov-2023-plugandplay` to solve a tomographic reconstruction
problem

  $$\mathrm{argmin}_{\mathbf{x}} \; (1/2) \| \mathbf{y} - A \mathbf{x}
  \|_W^2 + R(\mathbf{x}) + \iota_{\mathrm{NN}}(\mathbf{x}) \;,$$

where $A$ is the SVMBIR :cite:`svmbir-2020` tomographic projector,
$\mathbf{y}$ is the sinogram, $W$ is a diagonal weighting operator
derived from the statistical noise model, $R$ is a pseudo-functional
having the BM3D denoiser :cite:`dabov-2008-image` as its proximal
operator, and $\iota_{\mathrm{NN}}$ is the indicator function of the
non-negativity constraint.

There are two versions of this example, solving the same problem in two
different ways. This version uses the data fidelity term as the ADMM $f$,
and thus the optimization with respect to the data fidelity uses CG
rather than the prox of
[svmbir.SVMBIRSquaredL2Loss](../_autosummary/scico.linop.xray.svmbir.rst#scico.linop.xray.svmbir.SVMBIRSquaredL2Loss),
as in the [other version](ct_svmbir_ppp_bm3d_admm_prox.rst).
"""

import numpy as np

import komplot as kplt
import svmbir
from mpl_toolkits.axes_grid1 import make_axes_locatable

import scico.numpy as snp
from scico import metric
from scico.functional import BM3D, NonNegativeIndicator
from scico.linop import Diagonal, Identity
from scico.linop.xray.svmbir import SVMBIRSquaredL2Loss, XRayTransform
from scico.optimize.admm import ADMM, LinearSubproblemSolver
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
Set up an ADMM solver.
"""
y = snp.array(y)
x0 = snp.array(x_mrf)
weights = snp.array(weights)

ρ = 15  # ADMM penalty parameter
σ = density * 0.18  # denoiser sigma

f = SVMBIRSquaredL2Loss(y=y, A=A, W=Diagonal(weights), scale=0.5)
g0 = σ * ρ * BM3D()
g1 = NonNegativeIndicator()

solver = ADMM(
    f=f,
    g_list=[g0, g1],
    C_list=[Identity(x_mrf.shape), Identity(x_mrf.shape)],
    rho_list=[ρ, ρ],
    x0=x0,
    maxiter=20,
    subproblem_solver=LinearSubproblemSolver(cg_kwargs={"tol": 1e-4, "maxiter": 100}),
    itstat_options={"display": True, "period": 5},
)


"""
Run the solver.
"""
print(f"Solving on {device_info()}\n")
x_bm3d = solver.solve()
hist = solver.itstat_object.history(transpose=True)


"""
Show the recovered image.
"""
norm = kplt.colors.Normalize(vmin=-0.1 * density, vmax=1.2 * density)
fig, ax = kplt.subplots(
    1, 3, sharex=True, sharey=True, gridspec_kw={"width_ratios": [1, 1, 1.12]}, figsize=(15, 5)
)
kplt.imview(x_gt, title="Ground Truth Image", cmap="Blues", ax=ax[0], norm=norm)
kplt.imview(
    x_mrf,
    title=f"MRF (PSNR: {metric.psnr(x_gt, x_mrf):.2f} dB)",
    cmap="Blues",
    ax=ax[1],
    norm=norm,
)
kplt.imview(
    x_bm3d,
    title=f"BM3D (PSNR: {metric.psnr(x_gt, x_bm3d):.2f} dB)",
    cmap="Blues",
    ax=ax[2],
    norm=norm,
)
divider = make_axes_locatable(ax[2])
cax = divider.append_axes("right", size="5%", pad=0.2)
fig.colorbar(ax[2].get_images()[0], ax=ax[2], cax=cax)
fig.show()


"""
Plot convergence statistics.
"""
kplt.plot(
    snp.array((hist.Prml_Rsdl, hist.Dual_Rsdl)).T,
    ylog=True,
    title="Residuals",
    xlabel="Iteration",
    legend=("Primal", "Dual"),
)


input("\nWaiting for input to close figures and exit")
