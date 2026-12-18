# -*- coding: utf-8 -*-
# Copyright (C) 2026 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""Benchmarks for :mod:`scico.functional`.

Functionals are benchmarked in evaluation (``__call__``) and in
application of the proximal operator (``prox``), which are the two
operations the optimizers in :mod:`scico.optimize` perform on them. The
cost of the two differs greatly between functionals, so they are reported
separately rather than combined.

The denoiser-based functionals (:class:`.BM3D`, :class:`.BM4D`,
:class:`.DnCNN`) are deliberately omitted: they require optional
dependencies, and :class:`.DnCNN` additionally requires model weights
from a git submodule that is unpopulated in a fresh checkout, so
including them would make the suite fail to run rather than run more
slowly.
"""

from __future__ import annotations

import scico.numpy as snp
from scico import functional, linop

from .common import BenchmarkBase, phantom, random_array, random_blockarray, sync


class Norms(BenchmarkBase):
    """Norm functionals on a dense array.

    The parametrization is over the functional name rather than over
    constructed objects so that asv's result database keys on a stable,
    readable string.
    """

    params = (
        ["L1Norm", "L2Norm", "SquaredL2Norm", "L0Norm", "HuberNorm", "L1MinusL2Norm"],
        [(256, 256)],
    )
    param_names = ("functional", "shape")

    def setup(self, name, shape):
        self.f = getattr(functional, name)()
        self.x = random_array(shape)
        self.warmup(self.f, self.x)
        self.warmup(self.f.prox, self.x, 0.1)

    def time_eval(self, name, shape):
        sync(self.f(self.x))

    def time_prox(self, name, shape):
        sync(self.f.prox(self.x, 0.1))


class NuclearNorm(BenchmarkBase):
    """Nuclear norm, whose prox requires an SVD.

    Kept separate from :class:`Norms` because it is two to three orders of
    magnitude more expensive, and because it accepts only 2D input.
    """

    params = ([(128, 128), (256, 256)],)
    param_names = ("shape",)

    def setup(self, shape):
        self.f = functional.NuclearNorm()
        self.x = random_array(shape)
        self.warmup(self.f, self.x)
        self.warmup(self.f.prox, self.x, 0.1)

    def time_eval(self, shape):
        sync(self.f(self.x))

    def time_prox(self, shape):
        sync(self.f.prox(self.x, 0.1))


class L21Norm(BenchmarkBase):
    """The l2,1 norm, as used for isotropic TV regularization.

    Benchmarked on the stacked-array layout produced by
    :class:`.FiniteDifference`, which is how the optimizers see it.
    """

    params = ([(2, 256, 256), (2, 512, 512)],)
    param_names = ("shape",)

    def setup(self, shape):
        self.f = functional.L21Norm()
        self.x = random_array(shape)
        self.warmup(self.f, self.x)
        self.warmup(self.f.prox, self.x, 0.1)

    def time_eval(self, shape):
        sync(self.f(self.x))

    def time_prox(self, shape):
        sync(self.f.prox(self.x, 0.1))


class BlockArrayNorms(BenchmarkBase):
    """Norm functionals on a :class:`.BlockArray`.

    Compare against :class:`Norms` at a comparable total size to see the
    overhead that the block structure imposes.
    """

    params = (["L1Norm", "SquaredL2Norm", "L21Norm"],)
    param_names = ("functional",)

    #: L21Norm requires l2_axis=None to accept BlockArray input.
    _kwargs = {"L21Norm": {"l2_axis": None}}

    def setup(self, name):
        self.f = getattr(functional, name)(**self._kwargs.get(name, {}))
        self.x = random_blockarray(((256, 256), (256, 256)))
        self.warmup(self.f, self.x)
        self.warmup(self.f.prox, self.x, 0.1)

    def time_eval(self, name):
        sync(self.f(self.x))

    def time_prox(self, name):
        sync(self.f.prox(self.x, 0.1))


class Indicators(BenchmarkBase):
    """Indicator functionals, whose prox is a projection.

    Evaluation is not benchmarked: an indicator evaluates to 0 or
    ``inf``, so the prox is the operation that matters in practice.
    """

    params = (["NonNegativeIndicator", "BoxIndicator", "L2BallIndicator"], [(256, 256)])
    param_names = ("functional", "shape")

    def setup(self, name, shape):
        self.f = getattr(functional, name)()
        self.x = random_array(shape)
        self.warmup(self.f.prox, self.x, 0.1)

    def time_prox(self, name, shape):
        sync(self.f.prox(self.x, 0.1))


class TVNorm(BenchmarkBase):
    """TV norm functionals.

    Their prox is itself iterative, so these are among the more expensive
    functionals, and are parametrized over the boundary treatment, which
    selects a different internal transform.
    """

    params = (["AnisotropicTVNorm", "IsotropicTVNorm"], [True, False], [(256, 256)])
    param_names = ("functional", "circular", "shape")

    def setup(self, name, circular, shape):
        # input_shape and input_dtype are supplied so that the internal
        # LinearOperator objects are built at construction rather than on
        # first use, keeping that cost out of the timed region.
        self.f = getattr(functional, name)(
            circular=circular, input_shape=shape, input_dtype=snp.float32
        )
        self.x = phantom(shape)
        self.warmup(self.f, self.x)
        self.warmup(self.f.prox, self.x, 0.1)

    def time_eval(self, name, circular, shape):
        sync(self.f(self.x))

    def time_prox(self, name, circular, shape):
        sync(self.f.prox(self.x, 0.1))


class ProximalAverage(BenchmarkBase):
    """Proximal average of several functionals.

    Its cost should track the sum of its components' costs; this
    benchmark exists to detect it drifting away from that.
    """

    params = ([(256, 256)],)
    param_names = ("shape",)

    def setup(self, shape):
        self.f = functional.ProximalAverage(
            [functional.L1Norm(), functional.SquaredL2Norm(), functional.NonNegativeIndicator()]
        )
        self.x = random_array(shape)
        self.warmup(self.f.prox, self.x, 0.1)

    def time_prox(self, shape):
        sync(self.f.prox(self.x, 0.1))


class SeparableFunctional(BenchmarkBase):
    """Separable functional over a BlockArray, as used by proximal ADMM."""

    params = ([(256, 256)],)
    param_names = ("shape",)

    def setup(self, shape):
        self.f = functional.SeparableFunctional((functional.SquaredL2Norm(), functional.L1Norm()))
        self.x = random_blockarray((shape, shape))
        self.warmup(self.f, self.x)
        self.warmup(self.f.prox, self.x, 0.1)

    def time_eval(self, shape):
        sync(self.f(self.x))

    def time_prox(self, shape):
        sync(self.f.prox(self.x, 0.1))


class ComposedFunctional(BenchmarkBase):
    """A functional composed with an orthogonal linear operator."""

    params = ([(256, 256)],)
    param_names = ("shape",)

    def setup(self, shape):
        A = linop.Transpose(shape, (1, 0))
        self.f = functional.ComposedFunctional(functional.L1Norm(), A)
        self.x = random_array(shape)
        self.warmup(self.f, self.x)
        self.warmup(self.f.prox, self.x, 0.1)

    def time_eval(self, shape):
        sync(self.f(self.x))

    def time_prox(self, shape):
        sync(self.f.prox(self.x, 0.1))


class FunctionalSum(BenchmarkBase):
    """Sum of two functionals.

    Has no prox (``has_prox`` is unconditionally ``False``), so only
    evaluation is benchmarked.
    """

    params = ([(256, 256)],)
    param_names = ("shape",)

    def setup(self, shape):
        self.f = functional.FunctionalSum(functional.L1Norm(), functional.SquaredL2Norm())
        self.x = random_array(shape)
        self.warmup(self.f, self.x)

    def time_eval(self, shape):
        sync(self.f(self.x))


class SetDistance(BenchmarkBase):
    """Distance to a convex set, specified by its projection function.

    :class:`SquaredSetDistance` below is the squared variant. Both are
    parametrized over the set's projection, here the non-negative
    orthant, reusing :class:`.NonNegativeIndicator.prox`.
    """

    params = (["SetDistance", "SquaredSetDistance"], [(256, 256)])
    param_names = ("functional", "shape")

    def setup(self, name, shape):
        proj = functional.NonNegativeIndicator().prox
        self.f = getattr(functional, name)(proj)
        self.x = random_array(shape)
        self.warmup(self.f, self.x)
        self.warmup(self.f.prox, self.x, 0.1)

    def time_eval(self, name, shape):
        sync(self.f(self.x))

    def time_prox(self, name, shape):
        sync(self.f.prox(self.x, 0.1))
