#!/usr/bin/env python
# -*- coding: utf-8 -*-
# This file is part of the SCICO package. Details of the copyright
# and user license can be found in the 'LICENSE.txt' file distributed
# with the package.

r"""
PPP (with BM3D) Image Deconvolution (APGM Solver)
=================================================

This example demonstrates the use of the APGM Plug-and-Play Priors (PPP)
algorithm :cite:`kamilov-2017-plugandplay` :cite:`kamilov-2023-plugandplay`
to solve the same image deconvolution problem

  $$\mathrm{argmin}_{\mathbf{x}} \; (1/2) \| \mathbf{y} - A \mathbf{x}
  \|_2^2 + R(\mathbf{x}) \;$$

as the [ADMM version](deconv_ppp_bm3d_admm.rst) of this example, where
$A$ is a convolution operator, $\mathbf{y}$ is the blurred image, and
$R$ is a pseudo-functional having the BM3D denoiser
:cite:`dabov-2008-image`
([functional.BM3D](../_autosummary/scico.functional.rst#scico.functional.BM3D))
as its proximal operator. Since
[optimize.AcceleratedPGM](../_autosummary/scico.optimize.rst#scico.optimize.AcceleratedPGM)
only requires the gradient of the data fidelity term and the prox of
the regularization term, no variable splitting or sub-iterations are
needed, unlike the ADMM version.
"""

import numpy as np

import komplot as kplt

import scico.numpy as snp
from scico import functional, linop, loss, metric, random
from scico.optimize.pgm import AcceleratedPGM
from scico.util import device_info
from scico.xdesign import Foam, discrete_phantom

"""
Create a ground truth image.
"""
np.random.seed(1234)
N = 512  # image size
x_gt = discrete_phantom(Foam(size_range=[0.075, 0.0025], gap=1e-3, porosity=1), size=N)
x_gt = snp.array(x_gt)  # convert to jax array


"""
Set up forward operator and test signal consisting of blurred signal with
additive Gaussian noise.
"""
n = 5  # convolution kernel size
σ = 20.0 / 255  # noise level

psf = snp.ones((n, n)) / (n * n)
A = linop.Convolve(h=psf, input_shape=x_gt.shape)

Ax = A(x_gt)  # blurred image
noise, key = random.randn(Ax.shape)
y = Ax + σ * noise


"""
Set up PGM solver.
"""
f = loss.SquaredL2Loss(y=y, A=A)

L0 = 15  # APGM inverse step size parameter
λ = L0 * 2.0 / 255  # BM3D regularization strength
g = λ * functional.BM3D()

maxiter = 50  # number of APGM iterations

solver = AcceleratedPGM(
    f=f, g=g, L0=L0, x0=A.T @ y, maxiter=maxiter, itstat_options={"display": True, "period": 10}
)


"""
Run the solver.
"""
print(f"Solving on {device_info()}\n")
x = solver.solve()
x = snp.clip(x, 0, 1)
hist = solver.itstat_object.history(transpose=True)


"""
Show the recovered image.
"""
fig, ax = kplt.subplots(nrows=1, ncols=3, sharex=True, sharey=True, figsize=(15, 5))
kplt.imview(x_gt, cmap="Blues", title="Ground truth", ax=ax[0])
nc = n // 2
yc = snp.clip(y[nc:-nc, nc:-nc], 0, 1)
kplt.imview(
    y, cmap="Blues", title="Blurred, noisy image: %.2f (dB)" % metric.psnr(x_gt, yc), ax=ax[1]
)
kplt.imview(x, cmap="Blues", title="Deconvolved image: %.2f (dB)" % metric.psnr(x_gt, x), ax=ax[2])
fig.show()


"""
Plot convergence statistics.
"""
kplt.plot(hist.Residual, ylog=True, title="PGM Residual", xlabel="Iteration", ylabel="Residual")


input("\nWaiting for input to close figures and exit")
