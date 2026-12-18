# -*- coding: utf-8 -*-
# Copyright (C) 2026 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""Benchmarks for :mod:`scico.solver`.

These are the inner solvers that the optimizers in
:mod:`scico.optimize` rely on, so a regression here propagates to
everything in :mod:`benchmarks.bench_optimize`; benchmarking them
separately is what makes it possible to tell the two apart.

Iteration counts are fixed rather than left to a convergence tolerance.
A tolerance would let the iteration count vary with numerical details
that differ between commits, which would make the timings incomparable
and would report a convergence change as a performance change.
"""

from __future__ import annotations

import numpy as np

import scico.numpy as snp
from scico import linop, solver

from .common import BenchmarkBase, random_array, sync


class CG(BenchmarkBase):
    """Conjugate gradient, scico's own implementation.

    The operator is a diagonally shifted Gram operator, which is
    symmetric positive definite by construction, so the iteration is
    well defined without depending on the conditioning of random data.
    """

    params = ([128, 256], [10, 50])
    param_names = ("size", "maxiter")

    def setup(self, size, maxiter):
        A = linop.MatrixOperator(random_array((size, size), seed=20))
        self.op = A.gram_op + linop.ScaledIdentity(1e0, input_shape=(size,))
        self.b = random_array((size,), seed=21)
        self.x0 = sync(snp.zeros((size,), dtype=np.float32))
        self.warmup(self._run, maxiter)

    def _run(self, maxiter):
        return solver.cg(self.op, self.b, self.x0, tol=0.0, maxiter=maxiter, info=True)

    def time_cg(self, size, maxiter):
        sync(self._run(maxiter))


class CGJax(BenchmarkBase):
    """jax's conjugate gradient, for comparison with scico's.

    :func:`scico.solver.cg` and :func:`jax.scipy.sparse.linalg.cg` are
    both reachable from :class:`.LinearSubproblemSolver` via its
    ``cg_function`` argument, so their relative cost is a real choice a
    user makes.

    Note that the timing reported here is largely insensitive to
    ``maxiter``, unlike :class:`CG`, so a fixed per-call cost rather than
    the iterations dominates it at this problem size. The cause has not
    been established, and the figure should not be read as a per-iteration
    cost.
    """

    params = ([128], [10, 50])
    param_names = ("size", "maxiter")

    def setup(self, size, maxiter):
        import jax.scipy.sparse.linalg as jsl

        self._cg = jsl.cg
        A = linop.MatrixOperator(random_array((size, size), seed=20))
        self.op = A.gram_op + linop.ScaledIdentity(1e0, input_shape=(size,))
        self.b = random_array((size,), seed=21)
        self.x0 = sync(snp.zeros((size,), dtype=np.float32))
        self.warmup(self._run, maxiter)

    def _run(self, maxiter):
        return self._cg(self.op, self.b, self.x0, tol=0.0, atol=0.0, maxiter=maxiter)

    def time_cg(self, size, maxiter):
        sync(self._run(maxiter))


class LstSq(BenchmarkBase):
    """Least squares by conjugate gradient on the normal equations."""

    params = ([128, 256], [10])
    param_names = ("size", "maxiter")

    def setup(self, size, maxiter):
        self.A = linop.MatrixOperator(random_array((size + 16, size), seed=22))
        self.b = random_array((size + 16,), seed=23)
        self.warmup(self._run, maxiter)

    def _run(self, maxiter):
        return solver.lstsq(self.A, self.b, tol=0.0, maxiter=maxiter)

    def time_lstsq(self, size, maxiter):
        sync(self._run(maxiter))


class MatrixATADSolver(BenchmarkBase):
    r"""Direct solver for :math:`(A^T W A + D) \mb{x} = \mb{b}`.

    Factorization and solution are timed separately: the factorization is
    performed once when an optimizer is constructed, while the solve runs
    in every iteration, so the two have very different weight in overall
    solver cost.
    """

    params = ([128, 256], [False, True])
    param_names = ("size", "cho_factor")

    def setup(self, size, cho_factor):
        self.A = linop.MatrixOperator(random_array((size, size), seed=24))
        self.D = linop.Diagonal(snp.abs(random_array((size,), seed=25)) + 1.0)
        self.b = random_array((size,), seed=26)
        self.cho_factor = cho_factor
        self.slv = self._factor()
        self.warmup(self._factor)
        self.warmup(self.slv.solve, self.b)

    def _factor(self):
        return solver.MatrixATADSolver(self.A, self.D, cho_factor=self.cho_factor)

    def time_factorize(self, size, cho_factor):
        sync(self._factor())

    def time_solve(self, size, cho_factor):
        sync(self.slv.solve(self.b))


class ConvATADSolver(BenchmarkBase):
    r"""Direct solver for :math:`(A^H A + D) \mb{x} = \mb{b}` by FFT.

    The convolutional analogue of :class:`MatrixATADSolver`: :math:`A`
    is a block-row operator with circulant blocks and :math:`D` is a
    circular convolution, so the problem is diagonalized by the DFT
    instead of factorized directly. :class:`.G0BlockCircularConvolveSolver`
    reaches this solver, but only as part of a full ADMM iteration in
    :class:`.bench_optimize.ConvSparseCodingMaskDecouple`; benchmarking it
    in isolation here, as :class:`MatrixATADSolver` already is, separates
    its cost from the rest of that solve.
    """

    params = ([128, 256], [8])
    param_names = ("size", "nfilt")

    def setup(self, size, nfilt):
        h = np.random.default_rng(seed=40).standard_normal((nfilt, 7, 7)).astype(np.float32)
        h /= np.sqrt(np.sum(h**2, axis=(1, 2), keepdims=True))
        C = linop.CircularConvolve(snp.array(h), input_shape=(nfilt, size, size), ndims=2)
        S = linop.Sum(input_shape=C.output_shape, axis=0)
        self.A = S @ C
        identity = linop.Identity(input_shape=(nfilt, size, size))
        self.D = 1e-1 * linop.CircularConvolve.from_operator(identity.gram_op, ndims=2)
        self.b = random_array((nfilt, size, size), seed=41)
        self.slv = self._factor()
        self.warmup(self._factor)
        self.warmup(self.slv.solve, self.b)

    def _factor(self):
        return solver.ConvATADSolver(self.A, self.D)

    def time_factorize(self, size, nfilt):
        sync(self._factor())

    def time_solve(self, size, nfilt):
        sync(self.slv.solve(self.b))


class Minimize(BenchmarkBase):
    """Wrapper around scipy minimization of a jax-differentiable objective.

    :func:`scico.solver.minimize` moves data between jax and numpy on
    every objective and gradient evaluation, which dominates its cost at
    these problem sizes; this is the path :class:`.GenericSubproblemSolver`
    takes.
    """

    params = ([(32, 32)], ["L-BFGS-B", "CG"])
    param_names = ("shape", "method")

    def setup(self, shape, method):
        self.y = random_array(shape, seed=27)
        self.x0 = sync(snp.zeros(shape, dtype=np.float32))
        self.method = method
        self.warmup(self._run)

    def _func(self, x):
        return snp.sum((x - self.y) ** 2) + 1e-2 * snp.sum(snp.abs(x))

    def _run(self):
        return solver.minimize(self._func, self.x0, method=self.method, options={"maxiter": 10})

    def time_minimize(self, shape, method):
        sync(self._run().x)


class MinimizeScalar(BenchmarkBase):
    """Scalar minimization, as used by some step size policies."""

    def setup(self):
        self.warmup(self._run)

    def _run(self):
        return solver.minimize_scalar(lambda t: (t - 0.3) ** 2 + 0.1 * abs(t), bracket=(-1, 1))

    def time_minimize_scalar(self):
        self._run()


class Bisect(BenchmarkBase):
    """Vectorized bisection root finding."""

    params = ([(256, 256)],)
    param_names = ("shape",)

    def setup(self, shape):
        self.a = sync(-snp.ones(shape, dtype=np.float32))
        self.b = sync(snp.ones(shape, dtype=np.float32))
        # f(x) = x**3 + x - c has a root in [-1, 1] only for |c| <= 2, and
        # unclipped normal samples exceed that often enough at this size to
        # make setup fail, so c is clipped well inside the bracket.
        self.c = sync(snp.clip(0.5 * random_array(shape, seed=28), -1.5, 1.5))
        self.warmup(self._run)

    def _run(self):
        return solver.bisect(lambda x: x**3 + x - self.c, self.a, self.b, xtol=1e-5)

    def time_bisect(self, shape):
        sync(self._run())
