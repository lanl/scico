#!/usr/bin/env python
# -*- coding: utf-8 -*-
# This file is part of the SCICO package. Details of the copyright
# and user license can be found in the 'LICENSE.txt' file distributed
# with the package.

r"""
Deconvolution Microscopy (All Channels)
=======================================

This example partially replicates a [GlobalBioIm
example](https://biomedical-imaging-group.github.io/GlobalBioIm/examples.html)
using the [microscopy data](http://bigwww.epfl.ch/deconvolution/bio/)
provided by the EPFL Biomedical Imaging Group.

The deconvolution problem is solved using class
[admm.MultiBlockADMM](../_autosummary/scico.optimize.rst#scico.optimize.MultiBlockADMM) to
solve an image deconvolution problem with isotropic total variation (TV)
regularization

  $$\mathrm{argmin}_{\mathbf{x}} \; (1/2) \| M (\mathbf{y} - A \mathbf{x})
  \|_2^2 + \lambda \| C \mathbf{x} \|_{2,1} +
  \iota_{\mathrm{NN}}(\mathbf{x}) \;,$$

where $M$ is a mask operator, $A$ is circular convolution,
$\mathbf{y}$ is the blurred image, $C$ is a convolutional gradient
operator, $\iota_{\mathrm{NN}}$ is the indicator function of the
non-negativity constraint, and $\mathbf{x}$ is the deconvolved image.
"""

# isort: off
import numpy as np

import logging
import ray

ray.init(logging_level=logging.ERROR)  # need to call init before jax import: ray-project/ray#44087

import komplot as kplt
import scico.numpy as snp
from scico import functional, linop, loss
from scico.data import epfl_deconv_data
from scico.examples import downsample_volume, tile_volume_slices
from scico.optimize.admm import MultiBlockADMM, MultiBlockCircularConvolveSolver

"""
Get and preprocess data. The data is downsampled to limit the memory
requirements and run time of the example. Reducing the downsampling rate
will make the example slower and more memory-intensive. To run this
example on a GPU it may be necessary to set environment variables
`XLA_PYTHON_CLIENT_ALLOCATOR=platform` and
`XLA_PYTHON_CLIENT_PREALLOCATE=false`. If your GPU does not have enough
memory, try setting the environment variable `JAX_PLATFORM_NAME=cpu` to
run on CPU.
"""
downsampling_rate = 2

y_list = []
y_pad_list = []
psf_list = []
for channel in range(3):
    y, psf = epfl_deconv_data(channel, verbose=True)  # get data
    y = downsample_volume(y, downsampling_rate)  # downsample
    psf = downsample_volume(psf, downsampling_rate)
    y -= y.min()  # normalize y
    y /= y.max()
    psf /= psf.sum()  # normalize psf
    if channel == 0:
        padding = [[0, p] for p in snp.array(psf.shape) - 1]
        mask = snp.pad(snp.ones_like(y), padding)
    y_pad = snp.pad(y, padding)  # zero-padded version of y
    y_list.append(y)
    y_pad_list.append(y_pad)
    psf_list.append(psf)
y = snp.stack(y_list, axis=-1)
yshape = y.shape
del y_list


"""
Define problem and algorithm parameters.
"""
λ = 2e-6  # ℓ1 norm regularization parameter
ρ0 = 1e-3  # ADMM penalty parameter for first auxiliary variable
ρ1 = 1e-3  # ADMM penalty parameter for second auxiliary variable
ρ2 = 1e-3  # ADMM penalty parameter for third auxiliary variable
maxiter = 100  # number of ADMM iterations


"""
Determine available computing resources, and put large arrays in ray
object store.
"""
ngpu = 0
ar = ray.available_resources()
ncpu = max(int(ar["CPU"]) // 3, 1)
if "GPU" in ar:
    ngpu = int(ar["GPU"]) // 3
print(f"Running on {ncpu} CPUs and {ngpu} GPUs per process")

y_pad_list = ray.put(y_pad_list)
psf_list = ray.put(psf_list)
mask_store = ray.put(mask)


"""
Define ray remote function for parallel solves.
"""


@ray.remote(num_cpus=ncpu, num_gpus=ngpu)
def deconvolve_channel(channel):
    """Deconvolve a single channel."""
    y_pad = ray.get(y_pad_list)[channel]
    psf = ray.get(psf_list)[channel]
    mask = ray.get(mask_store)
    M = linop.Diagonal(mask)
    C0 = linop.CircularConvolve(
        h=psf, input_shape=mask.shape, h_center=snp.array(psf.shape) / 2 - 0.5  # forward operator
    )
    C1 = linop.FiniteDifference(input_shape=mask.shape, circular=True)  # gradient operator
    C2 = linop.Identity(mask.shape)  # identity operator
    g0 = loss.SquaredL2Loss(y=y_pad, A=M)  # loss function (forward model)
    g1 = λ * functional.L21Norm()  # TV penalty (when applied to gradient)
    g2 = functional.NonNegativeIndicator()  # non-negativity constraint
    if channel == 0:
        print("Displaying solver status for channel 0")
        display = True
    else:
        display = False
    solver = MultiBlockADMM(
        f=functional.ZeroFunctional(),
        g_list=[g0, g1, g2],
        C_list=[C0, C1, C2],
        rho_list=[ρ0, ρ1, ρ2],
        maxiter=maxiter,
        itstat_options={"display": display, "period": 10, "overwrite": False},
        x0=y_pad,
        subproblem_solver=MultiBlockCircularConvolveSolver(),
    )
    x_pad = solver.solve()
    x = x_pad[: yshape[0], : yshape[1], : yshape[2]]
    return (x, solver.itstat_object.history(transpose=True))


"""
Solve problems for all three channels in parallel and extract results.
"""
ray_return = ray.get([deconvolve_channel.remote(channel) for channel in range(3)])
x = snp.stack([t[0] for t in ray_return], axis=-1)
solve_stats = [t[1] for t in ray_return]


"""
Show the recovered image.
"""
log_level = logging.getLogger("matplotlib.image").level
logging.getLogger("matplotlib.image").setLevel(logging.CRITICAL)
fig, ax = kplt.subplots(nrows=1, ncols=2, figsize=(14, 7))
kplt.imview(tile_volume_slices(y), title="Blurred measurements", ax=ax[0])
kplt.imview(tile_volume_slices(x), title="Deconvolved image", ax=ax[1])
fig.show()
logging.getLogger("matplotlib.image").setLevel(log_level)


"""
Plot convergence statistics.
"""
fig, ax = kplt.subplots(nrows=1, ncols=3, figsize=(18, 5))
kplt.plot(
    np.stack([s.Objective for s in solve_stats]).T,
    title="Objective function",
    xlabel="Iteration",
    ylabel="Functional value",
    legend=("CY3", "DAPI", "FITC"),
    ax=ax[0],
)
kplt.plot(
    np.stack([s.Prml_Rsdl for s in solve_stats]).T,
    ylog=True,
    title="Primal Residual",
    xlabel="Iteration",
    legend=("CY3", "DAPI", "FITC"),
    ax=ax[1],
)
kplt.plot(
    np.stack([s.Dual_Rsdl for s in solve_stats]).T,
    ylog=True,
    title="Dual Residual",
    xlabel="Iteration",
    legend=("CY3", "DAPI", "FITC"),
    ax=ax[2],
)
fig.show()


input("\nWaiting for input to close figures and exit")
