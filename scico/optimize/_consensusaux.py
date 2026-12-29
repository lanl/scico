# -*- coding: utf-8 -*-
# Copyright (C) 2026 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""Consensus ADMM auxiliary classes (z-update subproblem solvers)."""

# Needed to annotate a class method that returns the encapsulating class;
# see https://www.python.org/dev/peps/pep-0563/
from __future__ import annotations

from functools import reduce
from typing import Any, List, Optional, Union

import jax
from jax import Device
from jax.scipy.sparse.linalg import cg as jax_cg
from jax.sharding import Sharding

import scico.numpy as snp
from scico.functional import Functional, ZeroFunctional
from scico.linop import LinearOperator, ScaledIdentity
from scico.loss import SquaredL2Loss
from scico.numpy import Array, BlockArray
from scico.solver import cg as scico_cg
from scico.solver import minimize

from ._admmaux import check_squaredl2loss, squaredl2loss_lhs_rhs


class ConsensusSubproblemSolver:
    r"""Base class for solvers for the :class:`.ConsensusADMM` z-update.

    The :math:`\mb{z}`-update of :class:`.ConsensusADMM` is

    ..  math::

        \argmin_{\mb{z}} \; g(\mb{z}) + \sum_i \frac{\rho_i}{2}
        \norm{B_i \mb{z} - \mb{v}_i}_2^2 \;,

    for the functional :math:`g`, operators :math:`B_i`, and penalty
    parameters :math:`\rho_i` attached via :meth:`attach`, and the
    per-block target values :math:`\mb{v}_i` passed explicitly to
    :meth:`solve` on each call (since, unlike :math:`g`/`B_i`/`\rho_i`,
    these change on every iteration, and, when relaxation is in use,
    are not simply :class:`.ConsensusADMM` state that this solver could
    read for itself). This class is a base class for solvers of that
    subproblem.

    Attributes:
        g (:class:`.Functional`): Functional :math:`g` of the subproblem
            to which this solver is attached.
        B_list (list of :class:`.LinearOperator`): List of :math:`B_i`
            operators of the subproblem to which this solver is
            attached.
        rho_list (list of scalars): List of :math:`\rho_i` penalty
            parameters of the subproblem to which this solver is
            attached.
    """

    #: True if the solver computes its accuracy after each solve. Declared, but
    #: not given a value, because :class:`.ConsensusADMM` reads it while only the
    #: solvers that support an accuracy check set it in their initializers.
    check_solve: bool

    def attach(self, g: Functional, B_list: List[LinearOperator], rho_list: List[float]) -> None:
        """Attach this solver to a specific :class:`.ConsensusADMM` z-update.

        Args:
            g: Functional :math:`g`.
            B_list: List of :math:`B_i` operators.
            rho_list: List of :math:`\\rho_i` penalty parameters.
        """
        self.g = g
        self.B_list = B_list
        self.rho_list = rho_list

    def solve(
        self, v_list: List[Union[Array, BlockArray]], z0: Union[Array, BlockArray]
    ) -> Union[Array, BlockArray]:
        r"""Solve the z-update to which this solver is attached.

        Args:
            v_list: List of per-block target values :math:`\mb{v}_i`.
            z0: Initial value, used to warm-start iterative solvers.

        Returns:
            Computed solution.
        """
        # Subclasses are required to override this method; it is declared here
        # because ConsensusADMM.step calls it on whichever solver it was given.
        raise NotImplementedError(f"Solver {type(self)} does not implement the solve method.")


class GenericConsensusSubproblemSolver(ConsensusSubproblemSolver):
    """Solver for a z-update without special structure.

    Note that this solver is only suitable for small-scale problems.

    Attributes:
        g (:class:`.Functional`): Functional :math:`g` of the subproblem
            to which this solver is attached.
        B_list (list of :class:`.LinearOperator`): List of :math:`B_i`
            operators of the subproblem to which this solver is
            attached.
        rho_list (list of scalars): List of :math:`\\rho_i` penalty
            parameters of the subproblem to which this solver is
            attached.
        minimize_kwargs (dict): Dictionary of arguments for
            :func:`scico.solver.minimize`.
    """

    def __init__(self, minimize_kwargs: dict = {"options": {"maxiter": 100}}):
        """Initialize a :class:`GenericConsensusSubproblemSolver` object.

        Args:
            minimize_kwargs: Dictionary of arguments for
                :func:`scico.solver.minimize`.
        """
        self.minimize_kwargs = minimize_kwargs
        self.info: dict = {}

    def solve(
        self, v_list: List[Union[Array, BlockArray]], z0: Union[Array, BlockArray]
    ) -> Union[Array, BlockArray]:
        """Solve the z-update to which this solver is attached.

        Args:
            v_list: List of per-block target values :math:`\\mb{v}_i`.
            z0: Initial value.

        Returns:
            Computed solution.
        """

        @jax.jit
        def obj(z):
            out = self.g(z)
            for rhoi, Bi, vi in zip(self.rho_list, self.B_list, v_list):
                out += 0.5 * rhoi * snp.sum(snp.abs(Bi(z) - vi) ** 2)
            return out

        res = minimize(obj, z0, **self.minimize_kwargs)
        for attrib in ("success", "status", "message", "nfev", "njev", "nhev", "nit", "maxcv"):
            self.info[attrib] = getattr(res, attrib, None)

        return res.x


class ProxConsensusSubproblemSolver(ConsensusSubproblemSolver):
    r"""Solver exploiting a proximal operator for scaled identity operators.

    Solver for the case in which every :math:`B_i` of the z-update is a
    :class:`.ScaledIdentity`, :math:`B_i = s_i I` for scalars
    :math:`s_i`. In this case the z-update

    ..  math::

        \argmin_{\mb{z}} \; g(\mb{z}) + \sum_i \frac{\rho_i}{2}
        \norm{s_i \mb{z} - \mb{v}_i}_2^2 =
        \argmin_{\mb{z}} \; g(\mb{z}) + \frac{W}{2}
        \norm{\mb{z} - \overline{\mb{z}}}_2^2

    has the closed-form solution :math:`\mathrm{prox}_{g / W}
    (\overline{\mb{z}})`, avoiding the cost of an iterative solver,
    where

    ..  math::

        W = \sum_i \rho_i s_i^2 \qquad \overline{\mb{z}} =
        \frac{1}{W} \sum_i \rho_i s_i \mb{v}_i \;.

    Attributes:
        g (:class:`.Functional`): Functional :math:`g` of the subproblem
            to which this solver is attached.
        B_list (list of :class:`.ScaledIdentity`): List of :math:`B_i`
            operators of the subproblem to which this solver is
            attached.
        rho_list (list of scalars): List of :math:`\\rho_i` penalty
            parameters of the subproblem to which this solver is
            attached.
    """

    def attach(self, g: Functional, B_list: List[LinearOperator], rho_list: List[float]) -> None:
        scalar_list = []
        for i, Bi in enumerate(B_list):
            if not isinstance(Bi, ScaledIdentity):
                raise TypeError(
                    f"ProxConsensusSubproblemSolver requires B[{i}] to be a "
                    f"scico.linop.ScaledIdentity; got {type(Bi)}."
                )
            scalar_list.append(Bi.scalar)
        super().attach(g, B_list, rho_list)
        self.scalar_list = scalar_list
        self.weight = sum(rhoi * si**2 for rhoi, si in zip(rho_list, self.scalar_list))

    def solve(
        self, v_list: List[Union[Array, BlockArray]], z0: Union[Array, BlockArray]
    ) -> Union[Array, BlockArray]:
        """Solve the z-update to which this solver is attached.

        Args:
            v_list: List of per-block target values :math:`\\mb{v}_i`.
            z0: Initial value.

        Returns:
            Computed solution.
        """
        zbar = (
            sum(rhoi * si * vi for rhoi, si, vi in zip(self.rho_list, self.scalar_list, v_list))
            / self.weight
        )
        return self.g.prox(zbar, 1.0 / self.weight, v0=z0)


class LinearConsensusSubproblemSolver(ConsensusSubproblemSolver):
    r"""Solver for quadratic functionals.

    Solver for the case in which the functional :math:`g` of the
    z-update is a quadratic function of :math:`\mb{z}`. It is a
    specialization of :class:`.ConsensusSubproblemSolver` for the case
    where :math:`g` is either an instance of :class:`.ZeroFunctional`,
    or an :math:`\ell_2` or weighted :math:`\ell_2` norm with a linear
    forward operator. This update step reduces to the solution of the
    linear system

    ..  math::

        \left(A^H W A + \sum_{i=1}^N \rho_i B_i^H B_i \right)
        \mb{z} = A^H W \mb{y} + \sum_{i=1}^N \rho_i B_i^H \mb{v}_i \;,

    where the :math:`A^H W \mb{y}` term is omitted when :math:`g` is a
    :class:`.ZeroFunctional`.

    Attributes:
        g (:class:`.Functional`): Functional :math:`g` of the subproblem
            to which this solver is attached.
        B_list (list of :class:`.LinearOperator`): List of :math:`B_i`
            operators of the subproblem to which this solver is
            attached.
        rho_list (list of scalars): List of :math:`\\rho_i` penalty
            parameters of the subproblem to which this solver is
            attached.
        cg_kwargs (dict): Dictionary of arguments for CG solver.
        cg (func): CG solver function (:func:`scico.solver.cg` or
            :func:`jax.scipy.sparse.linalg.cg`).
    """

    def __init__(
        self,
        cg_kwargs: Optional[dict[str, Any]] = None,
        cg_function: str = "scico",
        device: Optional[Union[Device, Sharding]] = None,
    ):
        """Initialize a :class:`LinearConsensusSubproblemSolver` object.

        Args:
            cg_kwargs: Dictionary of arguments for CG solver. See
                documentation for :func:`scico.solver.cg` or
                :func:`jax.scipy.sparse.linalg.cg`,
                including how to specify a preconditioner.
                Default values are the same as those of
                :func:`scico.solver.cg`, except for
                :code:`"tol": 1e-4` and :code:`"maxiter": 100`.
            cg_function: String indicating which CG implementation to
                use. One of "jax" or "scico"; default "scico". If
                "scico", uses :func:`scico.solver.cg`. If "jax", uses
                :func:`jax.scipy.sparse.linalg.cg`. The "jax" option is
                slower on small-scale problems or problems involving
                external functions, but can be differentiated through.
                The "scico" option is faster on small-scale problems, but
                slower on large-scale problems where the forward
                operator is written entirely in jax.
            device: Device or sharding for array constructed in
                :meth:`compute_rhs`.
        """
        default_cg_kwargs = {"tol": 1e-4, "maxiter": 100}
        if cg_kwargs:
            default_cg_kwargs.update(cg_kwargs)
        self.cg_kwargs = default_cg_kwargs
        self.cg_function = cg_function
        if cg_function == "scico":
            self.cg = scico_cg
        elif cg_function == "jax":
            self.cg = jax_cg
        else:
            raise ValueError(
                f"Argument 'cg_function' must be one of 'jax', 'scico'; got {cg_function}."
            )
        self.info = None
        self.device = device

    def attach(self, g: Functional, B_list: List[LinearOperator], rho_list: List[float]) -> None:
        if not isinstance(g, ZeroFunctional):
            check_squaredl2loss(
                g,
                LinearOperator,
                "LinearConsensusSubproblemSolver",
                "g",
                "a scico.linop.LinearOperator",
            )
            assert isinstance(g, SquaredL2Loss)
        super().attach(g, B_list, rho_list)

        # lhs_op = sum_i rho_i * Bi.H @ Bi [+ A^H W A when g is a SquaredL2Loss]
        # Use reduce as the initialization of this sum is messy otherwise
        lhs_op = reduce(
            lambda a, b: a + b, [rhoi * Bi.gram_op for rhoi, Bi in zip(rho_list, B_list)]
        )
        if isinstance(g, ZeroFunctional):
            self._loss_rhs = None
        else:
            hessian, self._loss_rhs = squaredl2loss_lhs_rhs(g)
            lhs_op += hessian

        self.lhs_op = lhs_op

    def compute_rhs(self, v_list: List[Union[Array, BlockArray]]) -> Union[Array, BlockArray]:
        r"""Compute the right hand side of the linear equation to be solved.

        Compute

        .. math::

            A^H W \mb{y} + \sum_{i=1}^N \rho_i B_i^H \mb{v}_i \;.

        Args:
            v_list: List of per-block target values :math:`\mb{v}_i`.

        Returns:
            Computed right hand side.
        """
        B0 = self.B_list[0]
        rhs = snp.zeros(B0.input_shape, B0.input_dtype, device=self.device)

        if self._loss_rhs is not None:
            rhs += self._loss_rhs

        for rhoi, Bi, vi in zip(self.rho_list, self.B_list, v_list):
            rhs += rhoi * Bi.adj(vi)
        return rhs

    def solve(
        self, v_list: List[Union[Array, BlockArray]], z0: Union[Array, BlockArray]
    ) -> Union[Array, BlockArray]:
        """Solve the z-update to which this solver is attached.

        Args:
            v_list: List of per-block target values :math:`\\mb{v}_i`.
            z0: Initial value.

        Returns:
            Computed solution.
        """
        rhs = self.compute_rhs(v_list)
        z, self.info = self.cg(self.lhs_op, rhs, z0, **self.cg_kwargs)  # type: ignore
        return z
