# -*- coding: utf-8 -*-
# Copyright (C) 2026 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""Shared infrastructure for the scico benchmark suite.

The helpers here exist to avoid two mistakes that are specific to
benchmarking a jax-based library, both of which silently produce
meaningless timings rather than an error.

**Asynchronous dispatch.** A jax operation returns as soon as it has been
enqueued on the device, not when it has been computed, so timing a bare
call measures Python dispatch overhead alone. The discrepancy is not
subtle: a 2000x2000 ``float32`` matrix product measured 0.024 ms
unblocked against 247 ms blocked, a factor of about 10,000. Every timed
function in this suite therefore returns its result through :func:`sync`.

**Tracing and compilation.** The first call to a jitted function pays
tracing, lowering and compilation costs that are typically orders of
magnitude larger than the steady-state execution it is meant to measure.
Benchmarks that measure execution warm every jitted path up in ``setup``,
via :meth:`BenchmarkBase.warmup`; benchmarks that deliberately measure
compilation live in :mod:`benchmarks.bench_compile` and use
:func:`compile_time`, which defeats jax's caches by construction.
"""

from __future__ import annotations

import functools
from typing import Any, Callable, Tuple

import numpy as np

import jax

import scico.numpy as snp
import scico.random

__all__ = [
    "sync",
    "compile_time",
    "BenchmarkBase",
    "random_array",
    "random_blockarray",
    "phantom",
    "psf",
]


def sync(x: Any) -> Any:
    """Block until `x` has actually been computed, then return it.

    Wraps :func:`jax.block_until_ready`, which maps over arbitrary
    pytrees and so handles a :class:`.BlockArray`, a list of arrays as
    returned by the optimizers, and the ``(array, dict)`` pairs returned
    by the solvers in :mod:`scico.solver`. Values that contain no jax
    arrays, such as a Python float, are returned unchanged.

    Args:
        x: Value to wait on.

    Returns:
        The argument, once any jax arrays it contains are computed.
    """
    return jax.block_until_ready(x)


def compile_time(fn: Callable, *args: Any) -> Any:
    """Trace, lower and compile `fn` for `args`, defeating jax's caches.

    Wrapping `fn` in a freshly constructed :func:`jax.jit` object on every
    call gives it an identity that no cache has seen, so the work is
    repeated in full each time rather than being served from jax's
    in-memory compilation cache. This was confirmed by measurement: a
    fresh wrapper recompiles (11-20 ms for a 2000x2000 matrix product)
    and reports the same cost as an explicit :func:`jax.clear_caches`,
    while re-calling a retained wrapper does no compilation at all.

    Note that this does not defeat jax's *persistent*, on-disk
    compilation cache, which is disabled by default. Do not enable it
    when running :mod:`benchmarks.bench_compile`.

    Args:
        fn: Function to compile.
        *args: Arguments determining the shapes and dtypes to compile for.

    Returns:
        The resulting compiled object, which the caller should keep alive
        only as long as needed.
    """
    return jax.jit(lambda *a: fn(*a)).lower(*args).compile()


class BenchmarkBase:
    """Base class for scico benchmarks.

    Supplies the timing attributes that suit this suite and a
    :meth:`warmup` helper for use in ``setup``.

    The ``timeout`` is raised well above asv's 60 s default because
    ``setup`` compiles the jitted paths that the benchmark will exercise,
    and asv counts that against the same budget as the timed work.
    """

    #: asv re-runs ``setup`` for each round, so keep rounds low: the
    #: warm-up compilations in ``setup`` cost far more than the
    #: measurements, and jax's execution timings are repeatable enough
    #: that further rounds buy little.
    rounds = 2

    #: Number of timed calls per sample. Left at asv's automatic
    #: calibration, which picks a count from a trial run.
    number = 0

    #: asv's own warm-up, on top of the explicit warm-up in ``setup``.
    warmup_time = 0.01

    #: Seconds. Generous, to cover compilation performed in ``setup``.
    timeout = 600.0

    def warmup(self, fn: Callable, *args: Any) -> None:
        """Call `fn` once and wait for it, to force tracing and compilation.

        Args:
            fn: Function to warm up.
            *args: Arguments to call it with.
        """
        sync(fn(*args))


@functools.lru_cache(maxsize=None)
def random_array(shape: Tuple[int, ...], dtype: Any = np.float32, seed: int = 0) -> Any:
    """Return a cached array of normally distributed random values.

    Results are cached so that asv's repeated calls to ``setup`` do not
    re-generate identical data; the values are determined by `seed`, and
    hence identical across the commits being compared.

    Args:
        shape: Shape of the array.
        dtype: Dtype of the array.
        seed: Seed for the random number generator.

    Returns:
        An array of the requested shape and dtype.
    """
    x, _ = scico.random.randn(shape, dtype=dtype, seed=seed)
    return sync(x)


@functools.lru_cache(maxsize=None)
def random_blockarray(
    shapes: Tuple[Tuple[int, ...], ...], dtype: Any = np.float32, seed: int = 0
) -> Any:
    """Return a cached :class:`.BlockArray` of random values.

    Args:
        shapes: Shape of each block.
        dtype: Dtype of the blocks.
        seed: Seed for the random number generator.

    Returns:
        A :class:`.BlockArray` with the requested block shapes.
    """
    x, _ = scico.random.randn(shapes, dtype=dtype, seed=seed)
    return sync(x)


@functools.lru_cache(maxsize=None)
def phantom(shape: Tuple[int, ...] = (256, 256)) -> Any:
    """Return a cached piecewise-constant test image.

    Deliberately synthesised here rather than taken from
    :mod:`scico.examples` or :mod:`scico.data`: the latter depend on
    optional packages and on git submodules that are unpopulated in a
    fresh checkout, which would make the suite unrunnable rather than
    merely slower. A piecewise-constant image is also the right input for
    the TV-regularised problems that several benchmarks solve.

    Args:
        shape: Shape of the image. Must be 2D.

    Returns:
        An image of the requested shape, with values in [0, 1].
    """
    if len(shape) != 2:
        raise ValueError(f"Expected a 2D shape, got {shape}.")
    x = np.zeros(shape, dtype=np.float32)
    n0, n1 = shape
    x[n0 // 8 : n0 // 2, n1 // 8 : n1 // 2] = 1.0
    x[n0 // 3 : 2 * n0 // 3, 5 * n1 // 8 : 7 * n1 // 8] = 0.5
    x[5 * n0 // 8 : 7 * n0 // 8, n1 // 4 : 3 * n1 // 4] = 0.75
    # A linear ramp, so that the image is not merely piecewise constant.
    ramp = np.linspace(0.0, 0.25, n1, dtype=np.float32)
    x[7 * n0 // 8 :, :] = ramp[np.newaxis, :]
    return sync(snp.array(x))


@functools.lru_cache(maxsize=None)
def psf(size: int = 5, ndim: int = 2) -> Any:
    """Return a cached uniform blur kernel, normalised to unit sum.

    Args:
        size: Kernel side length.
        ndim: Number of kernel dimensions.

    Returns:
        A kernel of shape ``(size,) * ndim``.
    """
    return sync(snp.ones((size,) * ndim, dtype=np.float32) / size**ndim)
