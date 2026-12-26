#!/usr/bin/env python
# -*- coding: utf-8 -*-
# This file is part of the SCICO package. Details of the copyright
# and user license can be found in the 'LICENSE.txt' file distributed
# with the package.

r"""
PPP (with DnCNN) Image Superresolution
======================================

This example demonstrates the use of the ADMM Plug-and-Play Priors (PPP)
algorithm :cite:`venkatakrishnan-2013-plugandplay2`
:cite:`kamilov-2023-plugandplay` to solve an image superresolution
problem

  $$\mathrm{argmin}_{\mathbf{x}} \; (1/2) \| \mathbf{y} - A \mathbf{x}
  \|_2^2 + R(\mathbf{x}) \;,$$

where $A$ is a downsampling operator, $\mathbf{y}$ is the low-resolution
image, and $R$ is a pseudo-functional having the DnCNN denoiser
:cite:`zhang-2017-dncnn` as its proximal operator, solved via
[admm.ADMM](../_autosummary/scico.optimize.rst#scico.optimize.ADMM)
using
[loss.SquaredL2Loss](../_autosummary/scico.loss.rst#scico.loss.SquaredL2Loss)
and
[functional.DnCNN](../_autosummary/scico.functional.rst#scico.functional.DnCNN).
"""

import komplot as kplt
from matplotlib.pyplot import subplot2grid

import scico
import scico.numpy as snp
import scico.random
from scico import denoiser, functional, linop, loss, metric
from scico.data import kodim23
from scico.optimize.admm import LinearMultiBlockSubproblemSolver, MultiBlockADMM
from scico.solver import cg
from scico.util import device_info

"""
Define downsampling function.
"""


def downsample_image(img, rate):
    img = snp.mean(snp.reshape(img, (-1, rate, img.shape[1], img.shape[2])), axis=1)
    img = snp.mean(snp.reshape(img, (img.shape[0], -1, rate, img.shape[2])), axis=2)
    return img


"""
Read a ground truth image.
"""
img = snp.array(kodim23(asfloat=True)[160:416, 60:316])


"""
Create a test image by downsampling and adding Gaussian white noise.
"""
rate = 4  # downsampling rate
σ = 2e-2  # noise standard deviation

Afn = lambda x: downsample_image(x, rate=rate)
s = Afn(img)
input_shape = img.shape
output_shape = s.shape
noise, key = scico.random.randn(s.shape, seed=0)
sn = s + σ * noise


"""
Set up the PPP problem pseudo-functional. The DnCNN denoiser
:cite:`zhang-2017-dncnn` is used as a regularizer.
"""
A = linop.LinearOperator(input_shape=input_shape, output_shape=output_shape, eval_fn=Afn)
f = loss.SquaredL2Loss(y=sn, A=A)
C = linop.Identity(input_shape=input_shape)
g = functional.DnCNN("17M")


"""
Compute a baseline solution via denoising of the pseudo-inverse of the
forward operator. This baseline solution is also used to initialize the
PPP solver.
"""
xpinv, info = cg(A.T @ A, A.T @ sn, snp.zeros(input_shape))
xpinv = snp.clip(xpinv, 0.0, 1.0)
dncnn = denoiser.DnCNN("17M")
xden = snp.clip(dncnn(xpinv), 0.0, 1.0)


"""
Set up an ADMM solver and solve.
"""
ρ = 3.4e-2  # ADMM penalty parameter
maxiter = 12  # number of ADMM iterations
solver = MultiBlockADMM(
    f=f,
    g_list=[g],
    C_list=[C],
    rho_list=[ρ],
    x0=xden,
    maxiter=maxiter,
    subproblem_solver=LinearMultiBlockSubproblemSolver(cg_kwargs={"tol": 1e-3, "maxiter": 10}),
    itstat_options={"display": True},
)

print(f"Solving on {device_info()}\n")
xppp = snp.clip(solver.solve(), 0.0, 1.0)
hist = solver.itstat_object.history(transpose=True)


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


"""
Show reference and test images.
"""
fig = kplt.figure(figsize=(8, 6))
ax0 = subplot2grid((1, rate + 1), (0, 0), colspan=rate)
kplt.imview(img, title="Reference", ax=ax0)
ax1 = subplot2grid((1, rate + 1), (0, rate))
kplt.imview(snp.clip(sn, 0.0, 1.0), title="Downsampled", ax=ax1)
fig.show()


"""
Show recovered full-resolution images.
"""
fig, ax = kplt.subplots(nrows=1, ncols=3, sharex=True, sharey=True, figsize=(21, 7))
kplt.imview(xpinv, title="Pseudo-inverse: %.2f (dB)" % metric.psnr(img, xpinv), ax=ax[0])
kplt.imview(xden, title="Denoised pseudo-inverse: %.2f (dB)" % metric.psnr(img, xden), ax=ax[1])
kplt.imview(xppp, title="PPP solution: %.2f (dB)" % metric.psnr(img, xppp), ax=ax[2])
fig.show()


input("\nWaiting for input to close figures and exit")
