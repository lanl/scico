#!/usr/bin/env python
# -*- coding: utf-8 -*-
# This file is part of the SCICO package. Details of the copyright
# and user license can be found in the 'LICENSE.txt' file distributed
# with the package.

r"""
Deconvolution Microscopy (Single Channel, Sharded)
==================================================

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

This example uses array sharding to allow spreading the memory footprint
and computation across multiple GPUs, as opposed to the related
[example script](deconv_microscopy_tv_admm.rst) that does not used array
sharding.
"""

# isort: off
import os
import subprocess

# Configure 4 devices if running on CPU (no effect if GPUs available).
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"


def _avoid_memory_preallocation_if_gpu_memory_limited(threshold_mib: int = 24000) -> None:
    """Avoid memory preallocation by JAX's default allocator on GPUs with
    limited memory. jaxdecomp's distributed FFT (used by
    [CircularConvolve3D](../_autosummary/scico.linop.rst#scico.linop.CircularConvolve3D))
    sets up NCCL communication between devices, which can deadlock, or
    later fail with an out-of-memory error, if JAX's default allocator
    has preallocated most of the GPU's memory, leaving insufficient
    memory for NCCL's own buffers. This has been observed on GPUs with
    11 GB of memory, but not on GPUs with 80 GB, so the environment
    variables are set only if the smallest GPU found has less than
    `threshold_mib` MiB of memory. Must be called before jax is
    imported. Even with these variables set, an out-of-memory failure
    has occasionally (observed in roughly 1 in 13 trial runs) still
    occurred late in a solve on 11 GB GPUs, apparently due to a
    collective memory allocation internal to jaxdecomp/XLA that is not
    fully avoided by these settings.
    """
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        min_mem_mib = min(int(m) for m in out.stdout.split())
    except Exception:
        return
    if min_mem_mib < threshold_mib:
        os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


_avoid_memory_preallocation_if_gpu_memory_limited()
# isort: on

import numpy as np

import jax
from jax.sharding import AxisType, NamedSharding
from jax.sharding import PartitionSpec as P

import komplot as kplt

import scico.numpy as snp
from scico import functional, linop, loss, util
from scico.data import epfl_deconv_data
from scico.examples import downsample_volume, tile_volume_slices
from scico.numpy.util import pad_to_divisible
from scico.optimize.admm import MultiBlockADMM, MultiBlockCircularConvolve3DSolver

try:
    import jax_smi

    have_jax_smi = True
except ImportError:
    have_jax_smi = False

"""
Get and preprocess data. The data may be downsampled to limit the memory
requirements and run time of the example. Reducing the downsampling rate
will make the example slower and more memory-intensive. On GPUs with
limited memory, memory preallocation by JAX's default allocator is
disabled automatically (see top of script) to avoid an NCCL deadlock, or
later out-of-memory failure, between jaxdecomp and JAX's default
memory-preallocating allocator; this greatly reduces, but, at least on
11 GB GPUs, does not entirely eliminate, the chance of this failure mode.
If your GPUs do not have enough memory even with this allocator
configuration, try setting the environment variable
`JAX_PLATFORM_NAME=cpu` to run on CPU.
"""
channel = 0
downsampling_rate = 1

y, psf = epfl_deconv_data(channel, verbose=True)
y = downsample_volume(y, downsampling_rate)
psf = downsample_volume(psf, downsampling_rate)

y -= y.min()
y /= y.max()
psf /= psf.sum()


"""
Pad data to avoid boundary artifacts and create mask.
"""
padding = [[0, p] for p in np.array(psf.shape) - 1]
y_pad = np.pad(y, padding)
mask = np.pad(np.ones_like(y), padding)


"""
Further pad arrays to allow for sharding.
"""
num_dev = jax.device_count()
axes = (0, 2)  # Axis 2 included because the CircularConvolve3D FFT transposes arrays.
divisors = (num_dev, num_dev)
y_pad, _ = pad_to_divisible(y_pad, axes, divisors)
mask, _ = pad_to_divisible(mask, axes, divisors)
psf, _ = pad_to_divisible(psf, axes, divisors)


"""
Create mesh and sharding and sharded jax arrays.
"""
mesh = jax.make_mesh(
    (num_dev, 1),
    ("a", "b"),
    axis_types=(
        AxisType.Auto,
        AxisType.Auto,
    ),
)
shard = NamedSharding(mesh, P("a"))

# If jax_smi module installed, initialize it to allow memory usage tracking
# using jax-smi.
if have_jax_smi:
    jax_smi.initialise_tracking()

y_pad = jax.device_put(y_pad, shard)
mask = jax.device_put(mask, shard)
psf = jax.device_put(psf, shard)


"""
Define problem and algorithm parameters.
"""
λ = 2e-6  # ℓ1 norm regularization parameter
ρ0 = 1e-3  # ADMM penalty parameter for first auxiliary variable
ρ1 = 1e-3  # ADMM penalty parameter for second auxiliary variable
ρ2 = 1e-3  # ADMM penalty parameter for third auxiliary variable
maxiter = 100  # number of ADMM iterations


"""
Create operators.
"""
M = linop.Diagonal(mask)
C0 = linop.CircularConvolve3D(h=psf, input_shape=mask.shape, h_center=np.array(psf.shape) / 2 - 0.5)
C1 = linop.FiniteDifference(input_shape=mask.shape, circular=True)
C2 = linop.Identity(mask.shape)


"""
Create functionals.
"""
g0 = loss.SquaredL2Loss(y=y_pad, A=M)  # loss function (forward model)
g1 = λ * functional.L21Norm()  # TV penalty (when applied to gradient)
g2 = functional.NonNegativeIndicator()  # non-negativity constraint


"""
Set up ADMM solver object and solve problem.
"""
solver = MultiBlockADMM(
    f=functional.ZeroFunctional(),
    g_list=[g0, g1, g2],
    C_list=[C0, C1, C2],
    rho_list=[ρ0, ρ1, ρ2],
    maxiter=maxiter,
    itstat_options={"display": True, "period": 10},
    x0=y_pad,
    subproblem_solver=MultiBlockCircularConvolve3DSolver(shard),
)

print("Solving on %s\n" % util.device_info(shard))
x_pad = solver.solve()
solve_stats = solver.itstat_object.history(transpose=True)
x = np.array(x_pad)[: y.shape[0], : y.shape[1], : y.shape[2]]


"""
Show the recovered image.
"""
fig, ax = kplt.subplots(nrows=1, ncols=2, sharex=True, sharey=True, figsize=(14, 7))
kplt.imview(tile_volume_slices(y), title="Blurred measurements", ax=ax[0])
kplt.imview(tile_volume_slices(x), title="Deconvolved image", ax=ax[1])
fig.show()


"""
Plot convergence statistics.
"""
fig, ax = kplt.subplots(nrows=1, ncols=2, figsize=(12, 5))
kplt.plot(
    solve_stats.Objective,
    title="Objective function",
    xlabel="Iteration",
    ylabel="Functional value",
    ax=ax[0],
)
kplt.plot(
    snp.array((solve_stats.Prml_Rsdl, solve_stats.Dual_Rsdl)).T,
    ylog=True,
    title="Residuals",
    xlabel="Iteration",
    legend=("Primal", "Dual"),
    ax=ax[1],
)
fig.show()


input("\nWaiting for input to close figures and exit")
