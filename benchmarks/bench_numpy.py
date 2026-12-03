# -*- coding: utf-8 -*-
# Copyright (C) 2026 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""Benchmarks for :mod:`scico.numpy` and :class:`.BlockArray`.

:mod:`scico.numpy` wraps :mod:`jax.numpy` so that its functions accept a
:class:`.BlockArray`, and :class:`.BlockArray` itself is implemented as a
tuple of arrays registered as a jax pytree. Both are thin layers over
jax, and the purpose of these benchmarks is to keep them thin: each
:class:`.BlockArray` benchmark is paired with the equivalent operation on
a plain array of the same total size, so the overhead is read off as the
ratio rather than as an absolute figure that would vary with the machine.

Because the operations are individually cheap, these benchmarks are
sensitive to Python-level overhead, which is exactly what they are meant
to detect; they are correspondingly more affected by interpreter version
changes than the rest of the suite.
"""

from __future__ import annotations

import scico.numpy as snp

from .common import BenchmarkBase, random_array, random_blockarray, sync

#: Block shapes used throughout, and the flat shape of equal total size.
BLOCK_SHAPES = ((256, 256), (256, 256))
FLAT_SHAPE = (2, 256, 256)


class Arithmetic(BenchmarkBase):
    """Elementwise arithmetic, on a BlockArray and on a plain array."""

    def setup(self):
        self.xb = random_blockarray(BLOCK_SHAPES, seed=40)
        self.yb = random_blockarray(BLOCK_SHAPES, seed=41)
        self.xa = random_array(FLAT_SHAPE, seed=40)
        self.ya = random_array(FLAT_SHAPE, seed=41)
        for x, y in ((self.xb, self.yb), (self.xa, self.ya)):
            self.warmup(lambda a, b: a + b, x, y)
            self.warmup(lambda a, b: a * b, x, y)
            self.warmup(lambda a: 2.5 * a, x)

    def time_add_blockarray(self):
        sync(self.xb + self.yb)

    def time_add_array(self):
        sync(self.xa + self.ya)

    def time_multiply_blockarray(self):
        sync(self.xb * self.yb)

    def time_multiply_array(self):
        sync(self.xa * self.ya)

    def time_scalar_multiply_blockarray(self):
        sync(2.5 * self.xb)

    def time_scalar_multiply_array(self):
        sync(2.5 * self.xa)


class Reductions(BenchmarkBase):
    """Reductions, which must be mapped over blocks for a BlockArray."""

    def setup(self):
        self.xb = random_blockarray(BLOCK_SHAPES, seed=40)
        self.xa = random_array(FLAT_SHAPE, seed=40)
        for x in (self.xb, self.xa):
            self.warmup(snp.sum, x)
            self.warmup(snp.linalg.norm, x)
            self.warmup(snp.count_nonzero, x)
        self.warmup(snp.max, self.xa)

    def time_sum_blockarray(self):
        sync(snp.sum(self.xb))

    def time_sum_array(self):
        sync(snp.sum(self.xa))

    def time_norm_blockarray(self):
        sync(snp.linalg.norm(self.xb))

    def time_norm_array(self):
        sync(snp.linalg.norm(self.xa))

    def time_count_nonzero_blockarray(self):
        sync(snp.count_nonzero(self.xb))

    def time_count_nonzero_array(self):
        sync(snp.count_nonzero(self.xa))

    def time_max_array(self):
        # Deliberately array-only: snp.max, snp.min and snp.mean raise a
        # TypeError on a BlockArray, although snp.sum and
        # snp.count_nonzero accept one, so there is no BlockArray
        # counterpart to pair this with.
        sync(snp.max(self.xa))


class Construction(BenchmarkBase):
    """BlockArray construction, which is pure Python-level overhead."""

    def setup(self):
        self.blocks = tuple(random_array(s, seed=42 + i) for i, s in enumerate(BLOCK_SHAPES))
        self.warmup(snp.blockarray, self.blocks)
        self.warmup(snp.blockarray, [[1.0, 2.0, 3.0], [4.0, 5.0]])

    def time_blockarray(self):
        sync(snp.blockarray(self.blocks))

    def time_blockarray_from_lists(self):
        sync(snp.blockarray([[1.0, 2.0, 3.0], [4.0, 5.0]]))


class Indexing(BenchmarkBase):
    """Block and element indexing."""

    def setup(self):
        self.xb = random_blockarray(BLOCK_SHAPES, seed=40)
        self.xa = random_array(FLAT_SHAPE, seed=40)
        self.warmup(lambda: self.xb[0])
        self.warmup(lambda: self.xb[0][1:5, 1:5])
        self.warmup(lambda: self.xa[0, 1:5, 1:5])

    def time_block_select(self):
        sync(self.xb[0])

    def time_block_slice(self):
        # Indexing a BlockArray requires selecting the block first: it
        # takes an integer or a slice, not a tuple.
        sync(self.xb[0][1:5, 1:5])

    def time_array_slice(self):
        sync(self.xa[0, 1:5, 1:5])


class Ufuncs(BenchmarkBase):
    """Wrapped elementwise functions.

    Parametrized over the function name so that a regression can be
    attributed to a particular wrapper rather than to the wrapping
    mechanism as a whole.
    """

    params = (["abs", "exp", "sqrt", "sin"],)
    param_names = ("func",)

    def setup(self, name):
        self.f = getattr(snp, name)
        self.xb = snp.abs(random_blockarray(BLOCK_SHAPES, seed=40))
        self.xa = snp.abs(random_array(FLAT_SHAPE, seed=40))
        self.warmup(self.f, self.xb)
        self.warmup(self.f, self.xa)

    def time_blockarray(self, name):
        sync(self.f(self.xb))

    def time_array(self, name):
        sync(self.f(self.xa))


class Util(BenchmarkBase):
    """Helpers in :mod:`scico.numpy.util` that run on every operator call.

    These are inspection utilities rather than numerical kernels, so they
    are cheap individually but are invoked often enough that their cost
    is not negligible.
    """

    def setup(self):
        from scico.numpy.util import is_nested, shape_to_size

        self._is_nested = is_nested
        self._shape_to_size = shape_to_size
        self.block_shape = BLOCK_SHAPES
        self.flat_shape = FLAT_SHAPE

    def time_is_nested_block(self):
        self._is_nested(self.block_shape)

    def time_is_nested_flat(self):
        self._is_nested(self.flat_shape)

    def time_shape_to_size_block(self):
        self._shape_to_size(self.block_shape)

    def time_shape_to_size_flat(self):
        self._shape_to_size(self.flat_shape)


class FFT(BenchmarkBase):
    """Fourier transforms through :mod:`scico.numpy.fft`."""

    params = ([(256, 256), (512, 512)],)
    param_names = ("shape",)

    def setup(self, shape):
        self.x = random_array(shape, seed=43)
        self.xc = sync(self.x.astype(snp.complex64))
        self.warmup(snp.fft.fft2, self.xc)
        self.warmup(snp.fft.ifft2, self.xc)

    def time_fft2(self, shape):
        sync(snp.fft.fft2(self.xc))

    def time_ifft2(self, shape):
        sync(snp.fft.ifft2(self.xc))
