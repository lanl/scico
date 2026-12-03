# -*- coding: utf-8 -*-
# Copyright (C) 2026 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""Benchmarks for :mod:`scico.operator` and :mod:`scico.metric`.

:mod:`scico.operator` covers the non-linear operators, whose derivatives
go through jax's automatic differentiation rather than through the
explicit adjoints that :mod:`scico.linop` provides. The Jacobian-vector
and vector-Jacobian products are what the non-linear solvers
(:class:`.NonLinearPADMM`, and :class:`.PGM` through a loss) rely on, and
their cost is not predictable from the cost of the forward operator, so
it is measured directly.

:mod:`scico.metric` is included because its functions are called from
every example script, and because they force a device synchronization by
returning Python floats, which makes them easy to use accidentally
inside a loop.
"""

from __future__ import annotations

import scico.numpy as snp
from scico import metric, operator

from .common import BenchmarkBase, phantom, random_array, random_blockarray, sync


class Elementwise(BenchmarkBase):
    """Non-linear operators built by :func:`.operator_from_function`."""

    params = (["Abs", "Exp"], [(256, 256)])
    param_names = ("operator", "shape")

    def setup(self, name, shape):
        self.A = getattr(operator, name)(input_shape=shape, input_dtype=snp.float32)
        self.x = random_array(shape)
        self.v = random_array(shape, seed=60)
        self.warmup(self.A, self.x)
        self.warmup(self.A.jvp, self.x, self.v)

    def time_forward(self, name, shape):
        sync(self.A(self.x))

    def time_jvp(self, name, shape):
        sync(self.A.jvp(self.x, self.v))


class Derivatives(BenchmarkBase):
    """Jacobian-vector and vector-Jacobian products of a non-linear operator.

    ``vjp`` returns a callable alongside the primal output, so the cost of
    building it and the cost of applying it are reported separately: an
    optimizer builds it once per iteration but may apply it several times.
    """

    params = ([(256, 256)],)
    param_names = ("shape",)

    def setup(self, shape):
        self.A = operator.Exp(input_shape=shape, input_dtype=snp.float32)
        self.x = sync(0.1 * random_array(shape))
        self.v = random_array(shape, seed=61)
        self.warmup(self.A.jvp, self.x, self.v)
        _, self.vjp_fn = self.A.vjp(self.x)
        self.warmup(self.vjp_fn, self.v)

    def time_jvp(self, shape):
        sync(self.A.jvp(self.x, self.v))

    def time_vjp_build(self, shape):
        sync(self.A.vjp(self.x)[0])

    def time_vjp_apply(self, shape):
        sync(self.vjp_fn(self.v))


class BiConvolve(BenchmarkBase):
    """Bilinear convolution operator, and its partial freezing.

    :meth:`.Operator.freeze` turns a bilinear operator into a linear one
    in the remaining argument, which is how blind deconvolution problems
    alternate between the two; it rebuilds an operator, so it is not free.
    """

    params = ([(128, 128)], [7])
    param_names = ("shape", "ksize")

    def setup(self, shape, ksize):
        self.A = operator.BiConvolve(input_shape=(shape, (ksize, ksize)))
        self.x = random_blockarray((shape, (ksize, ksize)), seed=62)
        self.warmup(self.A, self.x)
        self.warmup(lambda: self.A.freeze(1, self.x[1]))

    def time_forward(self, shape, ksize):
        sync(self.A(self.x))

    def time_freeze(self, shape, ksize):
        self.A.freeze(1, self.x[1])


class Metric(BenchmarkBase):
    """Image quality metrics.

    Each returns a Python float, so each forces the device to synchronize
    and the figures here include that cost, as they do in real use.
    """

    params = (["mae", "mse", "snr", "psnr", "bsnr", "rel_res"], [(256, 256)])
    param_names = ("metric", "shape")

    def setup(self, name, shape):
        self.f = getattr(metric, name)
        self.ref = phantom(shape)
        self.cmp = sync(self.ref + 0.1 * random_array(shape, seed=63))
        self.warmup(self.f, self.ref, self.cmp)

    def time_metric(self, name, shape):
        self.f(self.ref, self.cmp)
