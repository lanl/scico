# -*- coding: utf-8 -*-
# Copyright (C) 2026 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""Benchmarks for :mod:`scico.linop`.

Each operator is benchmarked in forward application, adjoint application
and, where it is meaningful, application of the Gram operator
:math:`A^H A`, since the relative cost of the three is what determines
the cost of an iteration of most of the optimizers.
"""

from __future__ import annotations

from scico import linop

from .common import BenchmarkBase, psf, random_array, sync


class Convolve(BenchmarkBase):
    """Non-circular convolution."""

    params = ([(256, 256), (512, 512)], [5, 15])
    param_names = ("shape", "ksize")

    def setup(self, shape, ksize):
        self.x = random_array(shape)
        self.A = linop.Convolve(h=psf(ksize), input_shape=shape)
        self.y = sync(self.A(self.x))
        self.G = self.A.gram_op
        self.warmup(self.A, self.x)
        self.warmup(self.A.adj, self.y)
        self.warmup(self.G, self.x)

    def time_forward(self, shape, ksize):
        sync(self.A(self.x))

    def time_adjoint(self, shape, ksize):
        sync(self.A.adj(self.y))

    def time_gram(self, shape, ksize):
        sync(self.G(self.x))


class CircularConvolve(BenchmarkBase):
    """Circular convolution, which is applied in the frequency domain."""

    params = ([(256, 256), (512, 512)], [5, 15])
    param_names = ("shape", "ksize")

    def setup(self, shape, ksize):
        self.x = random_array(shape)
        self.A = linop.CircularConvolve(h=psf(ksize), input_shape=shape, ndims=2)
        self.warmup(self.A, self.x)
        self.warmup(self.A.adj, self.x)
        self.G = self.A.gram_op
        self.warmup(self.G, self.x)

    def time_forward(self, shape, ksize):
        sync(self.A(self.x))

    def time_adjoint(self, shape, ksize):
        sync(self.A.adj(self.x))

    def time_gram(self, shape, ksize):
        sync(self.G(self.x))


class CircularConvolveConstruct(BenchmarkBase):
    """Construction of a circular convolution operator.

    Construction transforms the kernel, so unlike most operators it does
    non-trivial work before any application.
    """

    params = ([(256, 256), (512, 512)],)
    param_names = ("shape",)

    def setup(self, shape):
        self.h = psf(5)
        self.warmup(lambda: linop.CircularConvolve(h=self.h, input_shape=shape, ndims=2).h_dft)

    def time_construct(self, shape):
        sync(linop.CircularConvolve(h=self.h, input_shape=shape, ndims=2).h_dft)


class DFT(BenchmarkBase):
    """Discrete Fourier transform."""

    params = ([(256, 256), (512, 512)],)
    param_names = ("shape",)

    def setup(self, shape):
        self.x = random_array(shape)
        self.A = linop.DFT(input_shape=shape)
        self.y = sync(self.A(self.x))
        self.warmup(self.A, self.x)
        self.warmup(self.A.adj, self.y)

    def time_forward(self, shape):
        sync(self.A(self.x))

    def time_adjoint(self, shape):
        sync(self.A.adj(self.y))


class FiniteDifference(BenchmarkBase):
    """Finite difference operator, as used for TV regularization.

    Benchmarked over both of the boundary treatments, since ``append``
    changes the output shape and hence the amount of work.
    """

    params = ([(256, 256), (512, 512)], [None, 0])
    param_names = ("shape", "append")

    def setup(self, shape, append):
        self.x = random_array(shape)
        self.A = linop.FiniteDifference(input_shape=shape, append=append)
        self.y = sync(self.A(self.x))
        self.warmup(self.A, self.x)
        self.warmup(self.A.adj, self.y)

    def time_forward(self, shape, append):
        sync(self.A(self.x))

    def time_adjoint(self, shape, append):
        sync(self.A.adj(self.y))


class SingleAxisFiniteDifference(BenchmarkBase):
    """Single-axis finite difference, which returns an array, not a BlockArray."""

    params = ([(256, 256), (512, 512)],)
    param_names = ("shape",)

    def setup(self, shape):
        self.x = random_array(shape)
        self.A = linop.SingleAxisFiniteDifference(input_shape=shape, axis=0, append=0)
        self.y = sync(self.A(self.x))
        self.warmup(self.A, self.x)
        self.warmup(self.A.adj, self.y)

    def time_forward(self, shape):
        sync(self.A(self.x))

    def time_adjoint(self, shape):
        sync(self.A.adj(self.y))


class Diagonal(BenchmarkBase):
    """Diagonal operator; a lower bound on per-call operator overhead."""

    params = ([(256, 256), (512, 512)],)
    param_names = ("shape",)

    def setup(self, shape):
        self.x = random_array(shape)
        self.A = linop.Diagonal(random_array(shape, seed=1))
        self.warmup(self.A, self.x)
        self.warmup(self.A.adj, self.x)

    def time_forward(self, shape):
        sync(self.A(self.x))

    def time_adjoint(self, shape):
        sync(self.A.adj(self.x))


class Identity(BenchmarkBase):
    """Identity operator: pure framework overhead, with no arithmetic.

    This is the control for the other operator benchmarks. A regression
    here is a regression in :class:`.LinearOperator` dispatch rather than
    in any numerical kernel.
    """

    params = (
        [
            (256, 256),
        ],
    )
    param_names = ("shape",)

    def setup(self, shape):
        self.x = random_array(shape)
        self.A = linop.Identity(input_shape=shape)
        self.warmup(self.A, self.x)

    def time_forward(self, shape):
        sync(self.A(self.x))


class MatrixOperator(BenchmarkBase):
    """Dense matrix operator."""

    params = ([256, 512],)
    param_names = ("size",)

    def setup(self, size):
        self.x = random_array((size,))
        self.A = linop.MatrixOperator(random_array((size, size), seed=2))
        self.G = self.A.gram_op
        self.warmup(self.A, self.x)
        self.warmup(self.A.adj, self.x)
        self.warmup(self.G, self.x)

    def time_forward(self, size):
        sync(self.A(self.x))

    def time_adjoint(self, size):
        sync(self.A.adj(self.x))

    def time_gram(self, size):
        sync(self.G(self.x))


class Stack(BenchmarkBase):
    """Stacked operators, as used to express multi-term splittings."""

    params = ([(256, 256)], [2, 4])
    param_names = ("shape", "nops")

    def setup(self, shape, nops):
        self.x = random_array(shape)
        ops = [linop.FiniteDifference(input_shape=shape, append=0) for _ in range(nops)]
        self.A = linop.VerticalStack(ops)
        self.y = sync(self.A(self.x))
        self.warmup(self.A, self.x)
        self.warmup(self.A.adj, self.y)

    def time_forward(self, shape, nops):
        sync(self.A(self.x))

    def time_adjoint(self, shape, nops):
        sync(self.A.adj(self.y))


class Composition(BenchmarkBase):
    """Composition of two operators.

    Tracks whether composition stays close to the sum of its parts.
    """

    params = ([(256, 256)],)
    param_names = ("shape",)

    def setup(self, shape):
        self.x = random_array(shape)
        C = linop.Convolve(h=psf(5), input_shape=shape)
        # Convolve defaults to a full convolution, so C expands the shape.
        D = linop.Diagonal(random_array(C.output_shape, seed=1))
        self.A = D @ C
        self.warmup(self.A, self.x)

    def time_forward(self, shape):
        sync(self.A(self.x))


class OperatorNorm(BenchmarkBase):
    """Operator norm estimation by power iteration.

    Unlike the benchmarks above this measures an iterative algorithm, so
    the iteration count is fixed to keep it comparable across commits.
    """

    params = ([(128, 128)],)
    param_names = ("shape",)

    def setup(self, shape):
        self.A = linop.Convolve(h=psf(5), input_shape=shape)
        self.x0 = random_array(shape, seed=3)
        self.warmup(self._run)

    def _run(self):
        return linop.operator_norm(self.A, maxiter=20, key=None)

    def time_operator_norm(self, shape):
        sync(self._run())
