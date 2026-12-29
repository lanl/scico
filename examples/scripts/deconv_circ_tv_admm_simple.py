#!/usr/bin/env python
# -*- coding: utf-8 -*-
# This file is part of the SCICO package. Details of the copyright
# and user license can be found in the 'LICENSE.txt' file distributed
# with the package.

r"""
Circulant Blur Image Deconvolution with TV Regularization (Two-Block ADMM)
============================================================================

This example demonstrates the solution of an image deconvolution problem
with isotropic total variation (TV) regularization

  $$\mathrm{argmin}_{\mathbf{x}} \; (1/2) \| \mathbf{y} - A \mathbf{x}
  \|_2^2 + \lambda \| C \mathbf{x} \|_{2,1} \;,$$

where $A$ is a circular convolution operator, $\mathbf{y}$ is the blurred
image, $C$ is a 2D finite difference operator, and $\mathbf{x}$ is the
deconvolved image.

This is the same problem solved by the companion
[example script](deconv_circ_tv_admm.rst), but, since it has only two
terms, it is solved here via the simpler two-block
[optimize.ADMM](../_autosummary/scico.optimize.rst#scico.optimize.ADMM)
class, using
[optimize.admm.CircularConvolveSolver](../_autosummary/scico.optimize.admm.rst#scico.optimize.admm.CircularConvolveSolver)
to exploit the shift invariance of both $A$ and $C$ in the DFT domain,
instead of the general
[optimize.MultiBlockADMM](../_autosummary/scico.optimize.rst#scico.optimize.MultiBlockADMM)
class and its
[optimize.admm.MultiBlockCircularConvolveSolver](../_autosummary/scico.optimize.admm.rst#scico.optimize.admm.MultiBlockCircularConvolveSolver).
The companion script is retained as a useful illustration of the
multi-block form of this DFT-domain solver.
"""

import komplot as kplt

import scico.numpy as snp
import scico.random
from scico import functional, linop, loss, metric
from scico.optimize import ADMM
from scico.optimize.admm import CircularConvolveSolver
from scico.util import device_info
from scico.xdesign import SiemensStar, discrete_phantom

"""
Create a ground truth image.
"""
phantom = SiemensStar(32)
N = 256  # image size
x_gt = snp.pad(discrete_phantom(phantom, N - 16), 8)


"""
Set up the forward operator and create a test signal consisting of a
blurred signal with additive Gaussian noise.
"""
n = 5  # convolution kernel size
σ = 20.0 / 255  # noise level

psf = snp.ones((n, n)) / (n * n)
A = linop.CircularConvolve(h=psf, input_shape=x_gt.shape)

Ax = A(x_gt)  # blurred image
noise, key = scico.random.randn(Ax.shape, seed=0)
y = Ax + σ * noise


"""
Set up an ADMM solver object.
"""
λ = 2e-2  # ℓ2,1 norm regularization parameter
ρ = 5e-1  # ADMM penalty parameter
maxiter = 50  # number of ADMM iterations

f = loss.SquaredL2Loss(y=y, A=A)
g = λ * functional.L21Norm()  # regularization functional
C = linop.FiniteDifference(x_gt.shape, circular=True)
solver = ADMM(
    f=f,
    g=g,
    A=C,
    rho=ρ,
    x0=A.adj(y),
    maxiter=maxiter,
    x_subproblem_solver=CircularConvolveSolver(),
    itstat_options={"display": True, "period": 10},
)


"""
Run the solver.
"""
print(f"Solving on {device_info()}\n")
x = solver.solve()
hist = solver.itstat_object.history(transpose=True)


"""
Show the recovered image.
"""
fig, ax = kplt.subplots(nrows=1, ncols=3, sharex=True, sharey=True, figsize=(15, 5))
kplt.imview(x_gt, cmap="Blues", title="Ground truth", ax=ax[0])
kplt.imview(
    y, cmap="Blues", title="Blurred, noisy image: %.2f (dB)" % metric.psnr(x_gt, y), ax=ax[1]
)
kplt.imview(x, cmap="Blues", title="Deconvolved image: %.2f (dB)" % metric.psnr(x_gt, x), ax=ax[2])
fig.show()


"""
Plot convergence statistics.
"""
fig, ax = kplt.subplots(nrows=1, ncols=2, figsize=(12, 5))
kplt.plot(
    hist.Objective,
    title="Objective function",
    xlabel="Iteration",
    ylabel="Functional value",
    ax=ax[0],
)
kplt.plot(
    snp.array((hist.Prml_Rsdl, hist.Dual_Rsdl)).T,
    ylog=True,
    title="Residuals",
    xlabel="Iteration",
    legend=("Primal", "Dual"),
    ax=ax[1],
)
fig.show()


input("\nWaiting for input to close figures and exit")
