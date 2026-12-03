# -*- coding: utf-8 -*-
# Copyright (C) 2026 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""Benchmarks for :mod:`scico.optimize`.

Each benchmark constructs a solver and runs it for a fixed, small number
of iterations. Construction is included in the timed region because it is
cheap relative to the iterations -- measured at about 1.8 ms against
about 116 ms for ten ADMM iterations on a 256x256 problem -- and because
constructing a fresh solver is what makes the measurement deterministic:
:meth:`~.Optimizer.solve` mutates solver state, so repeatedly stepping a
single instance would time a different iterate on every call, and any
iteration-count-dependent inner solver would drift with it.

The iteration count is deliberately low. These benchmarks measure cost
per unit of work, not convergence, and the solutions they produce are not
checked for accuracy; correctness is the test suite's concern.

The first call to each solver is far more expensive than the rest, by
roughly a factor of ten, because it triggers tracing and compilation of
the operators it uses. ``denoise_tv_multi.py`` in the example scripts
notes the same effect and works around it in the same way. Every
benchmark here performs a discarded warm-up solve in ``setup``, so the
reported figures are steady-state.
"""

from __future__ import annotations

import functools

import numpy as np

import scico.numpy as snp
from scico import functional, linop, loss
from scico.optimize import PDHG, AcceleratedPGM, LinearizedADMM, ProximalADMM
from scico.optimize.admm import (
    ADMM,
    CircularConvolveSolver,
    FBlockCircularConvolveSolver,
    GenericSubproblemSolver,
    LinearSubproblemSolver,
    MatrixSubproblemSolver,
)

from .common import BenchmarkBase, phantom, psf, random_array, sync

#: Iterations per timed solve, for every benchmark in this module.
MAXITER = 10


@functools.lru_cache(maxsize=None)
def _denoise_problem(shape):
    r"""TV-regularized denoising problem.

    Minimizes :math:`(1/2) \| \mb{y} - \mb{x} \|_2^2 + \lambda \| C \mb{x}
    \|_{2,1}`, the problem used by the ``denoise_tv_multi.py`` example
    script, which is solvable by every first-order solver in
    :mod:`scico.optimize` and so permits a like-for-like comparison
    between them.

    Returns:
        Tuple ``(f, g, C, y)``.
    """
    y = sync(phantom(shape) + 0.1 * random_array(shape, seed=10))
    f = loss.SquaredL2Loss(y=y)
    g = 1e0 * functional.L21Norm()
    C = linop.FiniteDifference(input_shape=shape, circular=True)
    return f, g, C, y


@functools.lru_cache(maxsize=None)
def _deconv_problem(shape, circular=True):
    r"""TV-regularized deconvolution problem.

    Minimizes :math:`(1/2) \| \mb{y} - A \mb{x} \|_2^2 + \lambda \| C
    \mb{x} \|_{2,1}`, as in the ``deconv_tv_admm.py`` and
    ``deconv_circ_tv_admm.py`` example scripts. Unlike the denoising
    problem this has a non-trivial forward operator, so the ADMM
    :math:`\mb{x}`-step requires an inner solver.

    Returns:
        Tuple ``(f, g, C, A, y, x0)``.
    """
    x_gt = phantom(shape)
    A = linop.CircularConvolve(h=psf(5), input_shape=shape, ndims=2)
    y = sync(A(x_gt) + 0.01 * random_array(shape, seed=11))
    f = loss.SquaredL2Loss(y=y, A=A)
    g = 2e-2 * functional.L21Norm()
    C = linop.FiniteDifference(input_shape=shape, circular=circular)
    x0 = sync(A.adj(y))
    return f, g, C, A, y, x0


class TVDenoise(BenchmarkBase):
    """Every first-order solver on one TV denoising problem.

    Parametrized over the solver so that the four appear side by side in
    the results, which is how a change in their relative cost becomes
    visible. Algorithm parameters follow ``denoise_tv_multi.py``.
    """

    params = (["ADMM", "LinearizedADMM", "ProximalADMM", "PDHG"], [(256, 256)])
    param_names = ("solver", "shape")

    def setup(self, solver, shape):
        self.f, self.g, self.C, self.y = _denoise_problem(shape)
        if solver == "ProximalADMM":
            self.mu, self.nu = (float(v) for v in ProximalADMM.estimate_parameters(self.C))
        elif solver == "PDHG":
            self.tau, self.sigma = (float(v) for v in PDHG.estimate_parameters(self.C, factor=1.5))
        self.build = getattr(self, f"_build_{solver}")
        self.warmup(lambda: self.build(1).solve())

    def _build_ADMM(self, maxiter):
        return ADMM(
            f=self.f,
            g_list=[self.g],
            C_list=[self.C],
            rho_list=[1e1],
            x0=self.y,
            maxiter=maxiter,
            subproblem_solver=LinearSubproblemSolver(cg_kwargs={"maxiter": 2}),
        )

    def _build_LinearizedADMM(self, maxiter):
        return LinearizedADMM(
            f=self.f, g=self.g, C=self.C, mu=1e-2, nu=1e-1, x0=self.y, maxiter=maxiter
        )

    def _build_ProximalADMM(self, maxiter):
        return ProximalADMM(
            f=self.f,
            g=self.g,
            A=self.C,
            rho=1e0,
            mu=self.mu,
            nu=self.nu,
            x0=self.y,
            maxiter=maxiter,
        )

    def _build_PDHG(self, maxiter):
        return PDHG(
            f=self.f,
            g=self.g,
            C=self.C,
            tau=self.tau,
            sigma=self.sigma,
            x0=self.y,
            maxiter=maxiter,
        )

    def time_solve(self, solver, shape):
        sync(self.build(MAXITER).solve())


class ADMMSubproblemSolver(BenchmarkBase):
    """ADMM x-step inner solvers, on a deconvolution problem.

    The choice of inner solver is the single largest performance decision
    a user of :class:`.ADMM` makes, so the alternatives are benchmarked
    against each other on an identical problem.

    :class:`.CircularConvolveSolver` requires both a circular convolution
    forward operator and circular boundary conditions in ``C``, which the
    problem built here satisfies.
    """

    params = (["LinearSubproblemSolver", "CircularConvolveSolver"], [(256, 256)])
    param_names = ("subproblem_solver", "shape")

    def setup(self, name, shape):
        self.f, self.g, self.C, self.A, self.y, self.x0 = _deconv_problem(shape)
        self.name = name
        self.warmup(lambda: self._build(1).solve())

    def _subproblem_solver(self):
        if self.name == "LinearSubproblemSolver":
            return LinearSubproblemSolver(cg_kwargs={"maxiter": 3})
        return CircularConvolveSolver()

    def _build(self, maxiter):
        return ADMM(
            f=self.f,
            g_list=[self.g],
            C_list=[self.C],
            rho_list=[1e-1],
            x0=self.x0,
            maxiter=maxiter,
            subproblem_solver=self._subproblem_solver(),
        )

    def time_solve(self, name, shape):
        sync(self._build(MAXITER).solve())


class ADMMGenericSubproblemSolver(BenchmarkBase):
    """ADMM with the default, derivative-based generic inner solver.

    :class:`.GenericSubproblemSolver` is :class:`.ADMM`'s default when no
    inner solver is given, and runs a full scipy minimization in each
    iteration. It is therefore orders of magnitude slower than the
    specialized solvers, and is benchmarked on a much smaller problem so
    that it stays within a sane time budget.
    """

    params = ([(32, 32)],)
    param_names = ("shape",)

    def setup(self, shape):
        self.f, self.g, self.C, self.y = _denoise_problem(shape)
        self.warmup(lambda: self._build(1).solve())

    def _build(self, maxiter):
        return ADMM(
            f=self.f,
            g_list=[self.g],
            C_list=[self.C],
            rho_list=[1e1],
            x0=self.y,
            maxiter=maxiter,
            subproblem_solver=GenericSubproblemSolver(minimize_kwargs={"options": {"maxiter": 5}}),
        )

    def time_solve(self, shape):
        sync(self._build(MAXITER).solve())


class ADMMMatrixSubproblemSolver(BenchmarkBase):
    """ADMM with a direct inner solver for a dense matrix forward operator.

    :class:`.MatrixSubproblemSolver` factorizes once at construction and
    then back-substitutes, so unlike the iterative inner solvers its cost
    is dominated by setup rather than by the iterations.
    """

    params = ([128, 256],)
    param_names = ("size",)

    def setup(self, size):
        A = linop.MatrixOperator(random_array((size, size), seed=12))
        x_gt = random_array((size,), seed=13)
        y = sync(A(x_gt))
        self.f = loss.SquaredL2Loss(y=y, A=A)
        self.g = 1e-2 * functional.L1Norm()
        self.C = linop.Identity(input_shape=(size,))
        self.x0 = sync(snp.zeros((size,), dtype=np.float32))
        self.warmup(lambda: self._build(1).solve())

    def _build(self, maxiter):
        return ADMM(
            f=self.f,
            g_list=[self.g],
            C_list=[self.C],
            rho_list=[1e0],
            x0=self.x0,
            maxiter=maxiter,
            subproblem_solver=MatrixSubproblemSolver(),
        )

    def time_solve(self, size):
        sync(self._build(MAXITER).solve())


class PGM(BenchmarkBase):
    """Proximal gradient, accelerated and not.

    These solvers reach the loss through :meth:`.Functional.grad` rather
    than through a prox, so their per-iteration cost is dominated by the
    gradient; see :class:`.bench_loss.GradientTracingOverhead` for the
    tracing component of that.
    """

    params = (["PGM", "AcceleratedPGM"], [(256, 256)])
    param_names = ("solver", "shape")

    def setup(self, solver, shape):
        from scico.optimize import PGM as _PGM

        self.cls = {"PGM": _PGM, "AcceleratedPGM": AcceleratedPGM}[solver]
        self.f, self.g, self.C, self.A, self.y, self.x0 = _deconv_problem(shape)
        # g must have a prox and is applied directly to x, not through C.
        self.gx = 1e-2 * functional.L1Norm()
        self.warmup(lambda: self._build(1).solve())

    def _build(self, maxiter):
        return self.cls(f=self.f, g=self.gx, L0=1e1, x0=self.x0, maxiter=maxiter)

    def time_solve(self, solver, shape):
        sync(self._build(MAXITER).solve())


class ProximalADMMSplitting(BenchmarkBase):
    r"""Proximal ADMM on the two-block deconvolution splitting.

    Uses the splitting of the ``deconv_tv_padmm.py`` example, in which
    :math:`A` stacks the forward and regularization operators and
    :math:`g` is separable over the resulting blocks. This exercises the
    :class:`.BlockArray` path through an optimizer, which the other
    benchmarks in this module do not.
    """

    params = ([(256, 256)],)
    param_names = ("shape",)

    def setup(self, shape):
        x_gt = phantom(shape)
        C = linop.Convolve(h=psf(5), input_shape=shape)
        y = sync(C(x_gt) + 0.01 * random_array(C.output_shape, seed=14))
        self.f = functional.ZeroFunctional()
        g0 = loss.SquaredL2Loss(y=y)
        g1 = 2e-2 * functional.L21Norm()
        self.g = functional.SeparableFunctional((g0, g1))
        D = linop.FiniteDifference(input_shape=shape, append=0)
        self.A = linop.VerticalStack((C, D))
        self.mu, self.nu = (float(v) for v in ProximalADMM.estimate_parameters(self.A))
        self.x0 = sync(C.adj(y))
        self.warmup(lambda: self._build(1).solve())

    def _build(self, maxiter):
        return ProximalADMM(
            f=self.f,
            g=self.g,
            A=self.A,
            rho=5e-2,
            mu=self.mu,
            nu=self.nu,
            x0=self.x0,
            maxiter=maxiter,
        )

    def time_solve(self, shape):
        sync(self._build(MAXITER).solve())


class ConvSparseCoding(BenchmarkBase):
    r"""ADMM with the frequency-domain inner solver for a sum of convolutions.

    Solves the convolutional sparse coding problem of the
    ``sparsecode_conv_admm.py`` example,

    .. math::
        \argmin_{\mb{x}} \; \frac{1}{2} \Big\| \mb{y} - \sum_k \mb{h}_k
        \ast \mb{x}_k \Big\|_2^2 + \lambda \sum_k ( \| \mb{x}_k \|_1 -
        \| \mb{x}_k \|_2 ) \;,

    whose :math:`\mb{x}`-step is solved by
    :class:`.FBlockCircularConvolveSolver`. That solver reaches
    :class:`.ConvATADSolver`, which applies the Woodbury matrix identity,
    and is the only benchmark in this suite that exercises it.

    The dictionary and coefficient maps are synthesised here rather than
    via :func:`scico.examples.create_conv_sparse_phantom` so that the
    benchmark does not depend on :mod:`scico.examples` and its optional
    dependencies.
    """

    params = ([64, 128], [8])
    param_names = ("size", "nfilt")

    def setup(self, size, nfilt):
        rng = np.random.default_rng(seed=30)
        # Dictionary of normalized filters.
        h = rng.standard_normal((nfilt, 7, 7)).astype(np.float32)
        h /= np.sqrt(np.sum(h**2, axis=(1, 2), keepdims=True))
        # Sparse coefficient maps: a fixed number of non-zeros per filter.
        x_gt = np.zeros((nfilt, size, size), dtype=np.float32)
        for k in range(nfilt):
            idx = rng.choice(size * size, size=16, replace=False)
            x_gt[k].reshape(-1)[idx] = rng.standard_normal(16).astype(np.float32)

        C = linop.CircularConvolve(snp.array(h), input_shape=x_gt.shape, ndims=2)
        S = linop.Sum(input_shape=C.output_shape, axis=0)
        A = S @ C
        y = sync(A(snp.array(x_gt)))

        self.f = loss.SquaredL2Loss(y=y, A=A)
        self.g = 1e0 * functional.L1MinusL2Norm()
        self.C0 = linop.Identity(input_shape=x_gt.shape)
        self.warmup(lambda: self._build(1).solve())

    def _build(self, maxiter):
        return ADMM(
            f=self.f,
            g_list=[self.g],
            C_list=[self.C0],
            rho_list=[2e0],
            alpha=1.8,
            maxiter=maxiter,
            subproblem_solver=FBlockCircularConvolveSolver(),
        )

    def time_solve(self, size, nfilt):
        sync(self._build(MAXITER).solve())
