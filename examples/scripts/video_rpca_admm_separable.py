#!/usr/bin/env python
# -*- coding: utf-8 -*-
# This file is part of the SCICO package. Details of the copyright
# and user license can be found in the 'LICENSE.txt' file distributed
# with the package.

r"""
Video Decomposition via Robust PCA (Two-Block ADMM)
=====================================================

This example demonstrates video foreground/background separation via a
variant of the Robust PCA problem

  $$\mathrm{argmin}_{\mathbf{x}_0, \mathbf{x}_1} \; (1/2) \| \mathbf{x}_0
      + \mathbf{x}_1 - \mathbf{y} \|_2^2 + \lambda_0 \| \mathbf{x}_0 \|_*
      + \lambda_1 \| \mathbf{x}_1 \|_1 \;,$$

where $\mathbf{x}_0$ and $\mathbf{x}_1$ are respectively low-rank and
sparse components, $\| \cdot \|_*$ denotes the nuclear norm, and
$\| \cdot \|_1$ denotes the $\ell_1$ norm.

This is the same problem solved by the companion
[example script](video_rpca_admm.rst), but, rather than combining the
low-rank and sparse components into a single array split into two
blocks via
[linop.Slice](../_autosummary/scico.linop.rst#scico.linop.Slice)
operators within
[optimize.MultiBlockADMM](../_autosummary/scico.optimize.rst#scico.optimize.MultiBlockADMM),
the two components are represented directly as the two blocks of a
[BlockArray](../_autosummary/scico.numpy.rst#scico.numpy.BlockArray),
and combined into a single regularization functional via
[functional.SeparableFunctional](../_autosummary/scico.functional.rst#scico.functional.SeparableFunctional).
This allows the problem to be solved via the simpler two-block
[optimize.ADMM](../_autosummary/scico.optimize.rst#scico.optimize.ADMM)
instead, with the data-fidelity term playing the role of `g` (since its
forward operator, which sums the two blocks, is not a scaled identity,
requiring an iterative solver for that block update) and the separable
regularization functional, which has a closed form proximal operator,
playing the role of `f`.

Note: while video foreground/background separation is not an example of
the scientific and computational imaging problems that are the focus of
SCICO, it provides a convenient demonstration of Robust PCA, which does
have potential application in scientific imaging problems.
"""

import imageio.v3 as iio
import komplot as kplt

import scico.numpy as snp
from scico import functional, linop, loss
from scico.examples import rgb2gray
from scico.optimize import ADMM
from scico.util import device_info

"""
Load example video.
"""
vid = rgb2gray(
    iio.imread("imageio:newtonscradle.gif").transpose((1, 2, 3, 0)).astype(snp.float32) / 255.0
)


"""
Construct matrix with each column consisting of a vectorised video frame.
"""
y = vid.reshape((-1, vid.shape[-1]))


r"""
Define functionals for Robust PCA problem. The low-rank and sparse
components are represented as the two blocks of a
[BlockArray](../_autosummary/scico.numpy.rst#scico.numpy.BlockArray),
with `A` summing the two blocks to compare against the measured `y`,
and `f` applying the nuclear norm and $\ell_1$ norm to the respective
blocks.
"""
A = linop.LinearOperator(
    input_shape=(y.shape, y.shape),
    output_shape=y.shape,
    eval_fn=lambda x: x[0] + x[1],
    adj_fn=lambda z: snp.blockarray([z, z]),
)
λ0 = 1e1  # nuclear norm regularization parameter
λ1 = 3e1  # ℓ1 norm regularization parameter
g = loss.SquaredL2Loss(y=y, A=A, prox_kwargs={"tol": 1e-5, "maxiter": 100})
f = functional.SeparableFunctional([λ0 * functional.NuclearNorm(), λ1 * functional.L1Norm()])


"""
Set up an ADMM solver object.
"""
ρ = 2e1  # ADMM penalty parameter
maxiter = 50  # number of ADMM iterations

x0 = snp.blockarray([y / 2, y / 2])
solver = ADMM(
    f=f,
    g=g,
    rho=ρ,
    x0=x0,
    maxiter=maxiter,
    itstat_options={"display": True, "period": 10},
)


"""
Run the solver.
"""
print(f"Solving on {device_info()}\n")
x = solver.solve()
hist = solver.itstat_object.history(transpose=True)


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


"""
Reshape low-rank component as background video sequence and sparse component
as foreground video sequence.
"""
vbg = x[0].reshape(vid.shape)
vfg = x[1].reshape(vid.shape)


"""
Display original video frames and corresponding background and foreground frames.
"""
fig, ax = kplt.subplots(nrows=4, ncols=3, figsize=(10, 10))
ax[0][0].set_title("Original")
ax[0][1].set_title("Background")
ax[0][2].set_title("Foreground")
for n, fn in enumerate(range(1, 9, 2)):
    kplt.imview(vid[..., fn], ax=ax[n][0])
    kplt.imview(vbg[..., fn], ax=ax[n][1])
    kplt.imview(vfg[..., fn], ax=ax[n][2])
    ax[n][0].set_ylabel("Frame %d" % fn, labelpad=5, rotation=90, size="large")
fig.tight_layout()
fig.show()


input("\nWaiting for input to close figures and exit")
