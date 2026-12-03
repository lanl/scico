# -*- coding: utf-8 -*-
# Copyright (C) 2026 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""Benchmarks for tracing and compilation cost.

Every other module in this suite measures steady-state execution, having
deliberately warmed compilation up in ``setup``. This module measures the
cost that warm-up hides, which for a jax-based library is a first-class
performance characteristic rather than an artifact: a scico user running
a solver on a single problem waits for it once, and for the smaller
problems it dominates the total run time. The first ADMM solve of a
256x256 deconvolution problem was measured at about 1227 ms against about
116 ms for each subsequent solve of the same size, so roughly 90% of a
single-shot run is compilation.

Unlike execution timings, these numbers depend on the structure of the
computation graph rather than on its arithmetic, so they move when jax or
XLA changes, or when scico changes the shape of what it asks them to
compile. They are correspondingly noisier, and more valuable as a trend
than as a single reading.

The two groups of benchmarks here defeat jax's caches in different ways.
:class:`OperatorCompile` and the classes that follow it build a fresh
:func:`jax.jit` wrapper per call, through
:func:`benchmarks.common.compile_time`, so the work has an identity no
cache has seen. :class:`ColdStart` instead calls :func:`jax.clear_caches`
inside the timed region, which is the only way to reach the compilation
that scico performs internally, through operators that hold their own
jitted functions.

Do not enable jax's persistent, on-disk compilation cache when running
this module; it is off by default, and it would defeat both approaches.
"""

from __future__ import annotations

import jax

import scico.numpy as snp
from scico import functional, linop, loss
from scico.optimize.admm import ADMM, LinearSubproblemSolver

from .common import BenchmarkBase, compile_time, phantom, psf, random_array, sync


class CompileBenchmarkBase(BenchmarkBase):
    """Base class for compilation benchmarks.

    Compilation is expensive and each call must do it in full, so asv is
    told to take one call per sample rather than calibrating a count, and
    its own warm-up is disabled. ``rounds`` is 1 because a second round
    would re-run ``setup`` and repeat the work for no extra information.
    """

    number = 1
    repeat = 3
    rounds = 1
    warmup_time = 0.0


class OperatorCompile(CompileBenchmarkBase):
    """Compilation of linear operator application.

    Parametrized over the operator, since the operators differ greatly in
    the size of the graph they produce: a :class:`.Diagonal` lowers to a
    single multiply, while a :class:`.Convolve` lowers to a padded
    convolution whose compilation XLA spends real effort on.
    """

    params = (["Identity", "Diagonal", "FiniteDifference", "CircularConvolve", "Convolve", "DFT"],)
    param_names = ("operator",)

    def setup(self, name):
        shape = (256, 256)
        self.x = random_array(shape)
        self.A = _make_operator(name, shape)

    def time_compile_forward(self, name):
        compile_time(self.A.__call__, self.x)

    def time_compile_adjoint(self, name):
        compile_time(self.A.adj, sync(self.A(self.x)))


class FunctionalCompile(CompileBenchmarkBase):
    """Compilation of functional evaluation and proximal operators."""

    params = (["L1Norm", "L21Norm", "NuclearNorm"],)
    param_names = ("functional",)

    def setup(self, name):
        self.f = getattr(functional, name)()
        self.x = random_array((256, 256))

    def time_compile_eval(self, name):
        compile_time(self.f.__call__, self.x)

    def time_compile_prox(self, name):
        compile_time(lambda v: self.f.prox(v, 0.1), self.x)


class TVNormCompile(CompileBenchmarkBase):
    """Compilation of the TV norm prox, which builds a larger graph.

    The TV prox is iterative, so its traced graph contains the unrolled
    or looped inner iteration, making it one of the more expensive things
    in scico to compile.
    """

    params = (["AnisotropicTVNorm", "IsotropicTVNorm"],)
    param_names = ("functional",)

    def setup(self, name):
        shape = (256, 256)
        self.f = getattr(functional, name)(
            circular=True, input_shape=shape, input_dtype=snp.float32
        )
        self.x = phantom(shape)

    def time_compile_prox(self, name):
        compile_time(lambda v: self.f.prox(v, 0.1), self.x)


class LossCompile(CompileBenchmarkBase):
    """Compilation of loss evaluation and of its gradient.

    The gradient graph is built by jax's automatic differentiation and is
    substantially larger than the evaluation graph, so the two are
    reported separately.
    """

    params = (["Identity", "CircularConvolve"],)
    param_names = ("operator",)

    def setup(self, name):
        shape = (256, 256)
        A = _make_operator(name, shape)
        y = sync(A(phantom(shape)))
        self.f = loss.SquaredL2Loss(y=y, A=A)
        self.x = random_array(shape)

    def time_compile_eval(self, name):
        compile_time(self.f.__call__, self.x)

    def time_compile_grad(self, name):
        compile_time(self.f.grad, self.x)


class ColdStart(CompileBenchmarkBase):
    """Total cost of a first solve, from cold caches.

    This is the figure a user sees when running a solver once: tracing,
    compilation and a single iteration, with nothing cached. It is
    measured by calling :func:`jax.clear_caches` inside the timed region,
    which is what makes it possible to reach the compilation performed
    inside scico's own operators, rather than only that of a wrapper
    built here.

    The call to :func:`jax.clear_caches` is itself included in the
    measurement. It is cheap relative to the compilation that follows,
    but it is not free, so treat this benchmark as an upper bound on
    cold-start cost.
    """

    params = ([(128, 128), (256, 256)],)
    param_names = ("shape",)

    #: One iteration: this measures start-up, not the iteration cost.
    maxiter = 1

    def setup(self, shape):
        x_gt = phantom(shape)
        self.A = linop.CircularConvolve(h=psf(5), input_shape=shape, ndims=2)
        self.y = sync(self.A(x_gt) + 0.01 * random_array(shape, seed=50))
        self.C = linop.FiniteDifference(input_shape=shape, circular=True)
        self.x0 = sync(self.A.adj(self.y))

    def time_cold_solve(self, shape):
        jax.clear_caches()
        f = loss.SquaredL2Loss(y=self.y, A=self.A)
        g = 2e-2 * functional.L21Norm()
        slv = ADMM(
            f=f,
            g_list=[g],
            C_list=[self.C],
            rho_list=[1e-1],
            x0=self.x0,
            maxiter=self.maxiter,
            subproblem_solver=LinearSubproblemSolver(cg_kwargs={"maxiter": 2}),
        )
        sync(slv.solve())


def _make_operator(name, shape):
    """Construct a named linear operator of the given input shape."""
    if name == "Identity":
        return linop.Identity(input_shape=shape)
    if name == "Diagonal":
        return linop.Diagonal(random_array(shape, seed=51))
    if name == "FiniteDifference":
        return linop.FiniteDifference(input_shape=shape, circular=True)
    if name == "CircularConvolve":
        return linop.CircularConvolve(h=psf(5), input_shape=shape, ndims=2)
    if name == "Convolve":
        return linop.Convolve(h=psf(5), input_shape=shape)
    if name == "DFT":
        return linop.DFT(input_shape=shape)
    raise ValueError(f"Unrecognized operator name {name}.")
