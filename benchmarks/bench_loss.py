# -*- coding: utf-8 -*-
# Copyright (C) 2026 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""Benchmarks for :mod:`scico.loss`.

Losses are benchmarked in evaluation, in gradient evaluation and, where
one is available, in application of the proximal operator. The gradient
is included because it goes through jax's automatic differentiation
rather than through hand-written code, so its cost can change with the
jax version independently of anything in scico.
"""

from __future__ import annotations

import scico.numpy as snp
from scico import linop, loss

from .common import BenchmarkBase, phantom, psf, random_array, sync


class SquaredL2Loss(BenchmarkBase):
    """Weighted squared l2 loss, the most commonly used loss in scico.

    Parametrized over the forward operator, because the prox has a
    closed form for some operators (:class:`.Identity`,
    :class:`.Diagonal`, and circular convolution) and falls back to
    conjugate gradient iterations for a general one, a difference of
    orders of magnitude that is worth tracking separately.
    """

    params = (["Identity", "Diagonal", "CircularConvolve", "Convolve"], [(256, 256)])
    param_names = ("operator", "shape")

    def setup(self, opname, shape):
        self.A = _make_operator(opname, shape)
        y = sync(self.A(phantom(shape)))
        self.f = loss.SquaredL2Loss(y=y, A=self.A)
        self.x = random_array(shape)
        self.warmup(self.f, self.x)
        self.warmup(self.f.grad, self.x)
        self.warmup(self.f.prox, self.x, 0.1)

    def time_eval(self, opname, shape):
        sync(self.f(self.x))

    def time_grad(self, opname, shape):
        sync(self.f.grad(self.x))

    def time_prox(self, opname, shape):
        sync(self.f.prox(self.x, 0.1))


class WeightedSquaredL2Loss(BenchmarkBase):
    """Squared l2 loss with a diagonal weighting operator."""

    params = ([(256, 256)],)
    param_names = ("shape",)

    def setup(self, shape):
        A = linop.CircularConvolve(h=psf(5), input_shape=shape, ndims=2)
        y = sync(A(phantom(shape)))
        W = linop.Diagonal(snp.abs(random_array(shape, seed=4)) + 0.1)
        self.f = loss.SquaredL2Loss(y=y, A=A, W=W)
        self.x = random_array(shape)
        self.warmup(self.f, self.x)
        self.warmup(self.f.grad, self.x)

    def time_eval(self, shape):
        sync(self.f(self.x))

    def time_grad(self, shape):
        sync(self.f.grad(self.x))


class PoissonLoss(BenchmarkBase):
    """Poisson negative log likelihood.

    Has no prox, so the optimizers reach it through its gradient only.
    """

    params = ([(256, 256)],)
    param_names = ("shape",)

    def setup(self, shape):
        A = linop.CircularConvolve(h=psf(5), input_shape=shape, ndims=2)
        y = sync(snp.abs(A(phantom(shape))) + 1.0)
        self.f = loss.PoissonLoss(y=y, A=A)
        self.x = sync(snp.abs(random_array(shape)) + 1.0)
        self.warmup(self.f, self.x)
        self.warmup(self.f.grad, self.x)

    def time_eval(self, shape):
        sync(self.f(self.x))

    def time_grad(self, shape):
        sync(self.f.grad(self.x))


class SquaredL2AbsLoss(BenchmarkBase):
    """Squared l2 loss on the magnitude of a complex forward model.

    Exercises the complex-valued path, including scico's handling of
    gradients of real-valued functions of complex variables.
    """

    params = ([(256, 256)],)
    param_names = ("shape",)

    def setup(self, shape):
        A = linop.DFT(input_shape=shape)
        y = sync(snp.abs(A(phantom(shape))))
        self.f = loss.SquaredL2AbsLoss(y=y, A=A)
        self.x = sync(random_array(shape).astype(snp.complex64))
        self.warmup(self.f, self.x)
        self.warmup(self.f.grad, self.x)

    def time_eval(self, shape):
        sync(self.f(self.x))

    def time_grad(self, shape):
        sync(self.f.grad(self.x))


class SquaredL2SquaredAbsLoss(BenchmarkBase):
    """Squared l2 loss on the squared magnitude of a complex forward model.

    The squared-magnitude sibling of :class:`SquaredL2AbsLoss` above.
    """

    params = ([(256, 256)],)
    param_names = ("shape",)

    def setup(self, shape):
        A = linop.DFT(input_shape=shape)
        y = sync(snp.abs(A(phantom(shape))) ** 2)
        self.f = loss.SquaredL2SquaredAbsLoss(y=y, A=A)
        self.x = sync(random_array(shape).astype(snp.complex64))
        self.warmup(self.f, self.x)
        self.warmup(self.f.grad, self.x)

    def time_eval(self, shape):
        sync(self.f(self.x))

    def time_grad(self, shape):
        sync(self.f.grad(self.x))


def _make_operator(name, shape):
    """Construct a named forward operator of the given input shape."""
    if name == "Identity":
        return linop.Identity(input_shape=shape)
    if name == "Diagonal":
        return linop.Diagonal(snp.abs(random_array(shape, seed=5)) + 0.1)
    if name == "CircularConvolve":
        return linop.CircularConvolve(h=psf(5), input_shape=shape, ndims=2)
    if name == "Convolve":
        return linop.Convolve(h=psf(5), input_shape=shape)
    raise ValueError(f"Unrecognized operator name {name}.")


class GradientTracingOverhead(BenchmarkBase):
    r"""Cost of :meth:`.Functional.grad` with and without an enclosing jit.

    :class:`.Functional` builds its gradient as ``scico.grad(self.__call__)``
    without wrapping it in :func:`jax.jit`, so each call to
    :meth:`~.Functional.grad` re-traces the functional. On a
    :math:`256 \times 256` squared l2 loss with an
    :class:`.Identity` forward operator this was measured at about 4.7 ms
    per call against about 0.08 ms for the same gradient under
    :func:`jax.jit`, so tracing accounts for substantially all of the
    reported cost.

    The pair of benchmarks below separates the two contributions:
    ``time_grad`` is what a user calling :meth:`~.Functional.grad`
    directly pays, and ``time_grad_jit`` is the underlying gradient
    computation. Their ratio is the tracing overhead, and tracking both
    means a change in either is attributable.
    """

    params = (["Identity", "CircularConvolve"], [(256, 256)])
    param_names = ("operator", "shape")

    def setup(self, opname, shape):
        import jax

        A = _make_operator(opname, shape)
        y = sync(A(phantom(shape)))
        self.f = loss.SquaredL2Loss(y=y, A=A)
        self.x = random_array(shape)
        self.grad_jit = jax.jit(self.f.grad)
        self.warmup(self.f.grad, self.x)
        self.warmup(self.grad_jit, self.x)

    def time_grad(self, opname, shape):
        sync(self.f.grad(self.x))

    def time_grad_jit(self, opname, shape):
        sync(self.grad_jit(self.x))
