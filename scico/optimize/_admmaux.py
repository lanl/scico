# -*- coding: utf-8 -*-
# Copyright (C) 2026 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""ADMM auxiliary classes (base class, generic, prox, and linear
subproblem solvers)."""

# Needed to annotate a class method that returns the encapsulating class;
# see https://www.python.org/dev/peps/pep-0563/
from __future__ import annotations

from typing import Any, Optional, Tuple, Type, Union

import jax
from jax import Device
from jax.scipy.sparse.linalg import cg as jax_cg
from jax.sharding import Sharding

import scico.numpy as snp
from scico.functional import Functional
from scico.linop import Diagonal, LinearOperator, MatrixOperator, ScaledIdentity
from scico.loss import SquaredL2Loss
from scico.numpy import Array, BlockArray
from scico.solver import MatrixATADSolver
from scico.solver import cg as scico_cg
from scico.solver import minimize


def check_operator_type(
    operator: object,
    allowed_types: Union[Type, Tuple[Type, ...]],
    solver_name: str,
    attr_name: str,
    types_desc: str,
) -> None:
    """Raise :class:`TypeError` unless `operator` is of an allowed type.

    Shared by subproblem solvers (for both :class:`.ADMM` and
    :class:`.MultiBlockADMM`) that require a particular linear operator
    type, to standardize the resulting error message.

    Args:
        operator: Object to check (typically a linear operator, but not
            type-constrained as such since one caller may pass a value
            of a looser type pending the check performed here).
        allowed_types: Allowed type or tuple of allowed types.
        solver_name: Name of the solver class performing the check, for
            the error message.
        attr_name: Name of the attribute being checked (e.g. `"operator"`,
            `"f.A"`, `"C[0]"`), for the error message.
        types_desc: Description of `allowed_types`, for the error
            message (e.g. `"a Diagonal or MatrixOperator"`).

    Raises:
        TypeError: If `operator` is not an instance of `allowed_types`.
    """
    if not isinstance(operator, allowed_types):
        raise TypeError(
            f"{solver_name} requires {attr_name} to be {types_desc}; got {type(operator)}."
        )


def check_squaredl2loss(
    functional: Functional,
    allowed_A_types: Union[Type, Tuple[Type, ...]],
    solver_name: str,
    attr_name: str,
    A_types_desc: str,
) -> None:
    """Raise :class:`TypeError` unless `functional` is a suitable loss.

    Shared by subproblem solvers (for both :class:`.ADMM` and
    :class:`.MultiBlockADMM`) that require a functional to be a
    :class:`.SquaredL2Loss` with a forward operator of a particular type.

    Args:
        functional: Functional to check.
        allowed_A_types: Allowed type or tuple of allowed types for
            `functional.A`.
        solver_name: Name of the solver class performing the check, for
            the error message.
        attr_name: Name of the functional attribute being checked (e.g.
            `"functional"`, `"f"`, `"g_1"`), for the error message.
        A_types_desc: Description of `allowed_A_types`, for the error
            message (e.g. `"a scico.linop.LinearOperator"`).

    Raises:
        TypeError: If `functional` is not a :class:`.SquaredL2Loss`, or
            if `functional.A` is not an instance of `allowed_A_types`.
    """
    if not isinstance(functional, SquaredL2Loss):
        raise TypeError(
            f"{solver_name} requires {attr_name} to be a scico.loss.SquaredL2Loss; "
            f"got {type(functional)}."
        )
    check_operator_type(functional.A, allowed_A_types, solver_name, f"{attr_name}.A", A_types_desc)


def squaredl2loss_lhs_rhs(
    functional: SquaredL2Loss,
) -> Tuple[LinearOperator, Union[Array, BlockArray]]:
    r"""Compute the quadratic-system contribution of a `SquaredL2Loss` term.

    For `functional` :math:`= \alpha \norm{\mb{y} - A \mb{u}}_W^2`,
    return the pair :math:`(2 \alpha A^H W A, 2 \alpha A^H W \mb{y})`,
    i.e. the contributions made by this term to the left and (part of
    the) right hand side of the normal equations of a quadratic ADMM
    subproblem that includes it, as used by
    :class:`.LinearSubproblemSolver` and
    :class:`.LinearMultiBlockSubproblemSolver` (and their subclasses).

    Args:
        functional: A :class:`.SquaredL2Loss` instance (not checked by
            this function; callers are expected to have already done so
            via :func:`check_squaredl2loss`).

    Returns:
        A tuple `(hessian, rhs)` with `hessian` the (linear operator)
        Hessian of `functional`, and `rhs` the array
        :math:`2 \alpha A^H W \mb{y}`.
    """
    ATWy = functional.A.adj(functional.W.diagonal * functional.y)  # type: ignore
    rhs = 2.0 * functional.scale * ATWy  # type: ignore
    return functional.hessian, rhs


class SubproblemSolver:
    r"""Base class for solvers for the :class:`.ADMM` subproblems.

    The :math:`\mb{x}`- and :math:`\mb{z}`-update steps of
    :class:`.ADMM` are both of the form

    ..  math::

        \argmin_{\mb{u}} \; h(\mb{u}) + \frac{\rho}{2}
        \norm{D \mb{u} - \mb{v}}_2^2 \;,

    for some functional :math:`h` and linear operator :math:`D` (the
    :math:`\mb{x}`-update has :math:`h = f`, :math:`D = A`, while the
    :math:`\mb{z}`-update has :math:`h = g`, :math:`D = B`). This class
    is a base class for solvers of that subproblem, usable for either
    update step; :class:`.ADMM` holds two separate instances, one
    attached to :math:`(f, A, \rho)` and the other to :math:`(g, B,
    \rho)`.

    Attributes:
        functional (:class:`.Functional`): Functional :math:`h` of the
            subproblem to which this solver is attached.
        operator (:class:`.LinearOperator`): Linear operator :math:`D`
            of the subproblem to which this solver is attached.
        rho (scalar): Penalty parameter :math:`\rho` of the subproblem
            to which this solver is attached.
    """

    def attach(self, functional: Functional, operator: LinearOperator, rho: float) -> None:
        """Attach this solver to a specific ADMM subproblem.

        Args:
            functional: Functional :math:`h` of the subproblem.
            operator: Linear operator :math:`D` of the subproblem.
            rho: Penalty parameter :math:`\\rho` of the subproblem.
        """
        self.functional = functional
        self.operator = operator
        self.rho = rho

    def solve(
        self, v: Union[Array, BlockArray], u0: Union[Array, BlockArray]
    ) -> Union[Array, BlockArray]:
        r"""Solve the subproblem to which this solver is attached.

        Solve

        ..  math::

            \argmin_{\mb{u}} \; h(\mb{u}) + \frac{\rho}{2}
            \norm{D \mb{u} - \mb{v}}_2^2 \;,

        for the :math:`h`, :math:`D`, and :math:`\rho` passed to
        :meth:`attach`.

        Args:
            v: Point :math:`\mb{v}` in the quadratic penalty term.
            u0: Initial value, used to warm-start iterative solvers.

        Returns:
            Computed solution.
        """
        # Subclasses are required to override this method; it is declared here
        # because ADMM.step calls it on whichever solver it was given.
        raise NotImplementedError(f"Solver {type(self)} does not implement the solve method.")


class GenericSubproblemSolver(SubproblemSolver):
    """Solver for a subproblem without special structure.

    Note that this solver is only suitable for small-scale problems.

    Attributes:
        functional (:class:`.Functional`): Functional :math:`h` of the
            subproblem to which this solver is attached.
        operator (:class:`.LinearOperator`): Linear operator :math:`D`
            of the subproblem to which this solver is attached.
        rho (scalar): Penalty parameter :math:`\\rho` of the subproblem
            to which this solver is attached.
        minimize_kwargs (dict): Dictionary of arguments for
            :func:`scico.solver.minimize`.
    """

    def __init__(self, minimize_kwargs: dict = {"options": {"maxiter": 100}}):
        """Initialize a :class:`GenericSubproblemSolver` object.

        Args:
            minimize_kwargs: Dictionary of arguments for
                :func:`scico.solver.minimize`.
        """
        self.minimize_kwargs = minimize_kwargs
        self.info: dict = {}

    def solve(
        self, v: Union[Array, BlockArray], u0: Union[Array, BlockArray]
    ) -> Union[Array, BlockArray]:
        """Solve the subproblem to which this solver is attached.

        Args:
            v: Point in the quadratic penalty term.
            u0: Initial value.

        Returns:
            Computed solution.
        """

        @jax.jit
        def obj(u):
            return self.functional(u) + 0.5 * self.rho * snp.sum(snp.abs(self.operator(u) - v) ** 2)

        res = minimize(obj, u0, **self.minimize_kwargs)
        for attrib in ("success", "status", "message", "nfev", "njev", "nhev", "nit", "maxcv"):
            self.info[attrib] = getattr(res, attrib, None)

        return res.x


class ProxSubproblemSolver(SubproblemSolver):
    r"""Solver exploiting a proximal operator for a scaled identity operator.

    Solver for the case in which the linear operator :math:`D` of the
    subproblem is a :class:`.ScaledIdentity`, :math:`D = s I` for some
    scalar :math:`s`. In this case the subproblem

    ..  math::

        \argmin_{\mb{u}} \; h(\mb{u}) + \frac{\rho}{2}
        \norm{s \mb{u} - \mb{v}}_2^2 =
        \argmin_{\mb{u}} \; h(\mb{u}) + \frac{\rho s^2}{2}
        \norm{\mb{u} - \mb{v}/s}_2^2

    has the closed-form solution :math:`\mathrm{prox}_{h / (\rho s^2)}
    (\mb{v}/s)`, avoiding the cost of an iterative solver.

    Attributes:
        functional (:class:`.Functional`): Functional :math:`h` of the
            subproblem to which this solver is attached.
        operator (:class:`.ScaledIdentity`): Linear operator :math:`D`
            of the subproblem to which this solver is attached.
        rho (scalar): Penalty parameter :math:`\\rho` of the subproblem
            to which this solver is attached.
    """

    def attach(self, functional: Functional, operator: LinearOperator, rho: float) -> None:
        if not isinstance(operator, ScaledIdentity):
            raise TypeError(
                "ProxSubproblemSolver requires operator to be a scico.linop.ScaledIdentity; "
                f"got {type(operator)}."
            )
        super().attach(functional, operator, rho)
        self.scalar = operator.scalar

    def solve(
        self, v: Union[Array, BlockArray], u0: Union[Array, BlockArray]
    ) -> Union[Array, BlockArray]:
        """Solve the subproblem to which this solver is attached.

        Args:
            v: Point in the quadratic penalty term.
            u0: Initial value.

        Returns:
            Computed solution.
        """
        s = self.scalar
        return self.functional.prox(v / s, 1.0 / (self.rho * s**2), v0=u0)


class LinearSubproblemSolver(SubproblemSolver):
    r"""Solver for quadratic functionals.

    Solver for the case in which the functional :math:`h` of the
    subproblem is a quadratic function of :math:`\mb{u}`. It is a
    specialization of :class:`.SubproblemSolver` for the case where
    :math:`h` is an :math:`\ell_2` or weighted :math:`\ell_2` norm, and
    `h.A` is a linear operator, so that the subproblem involves solving
    a linear equation. This requires `h` to be an instance of
    :class:`.SquaredL2Loss`, and its forward operator `h.A` to be an
    instance of :class:`.LinearOperator`.

    The update step is

    ..  math::

        \argmin_{\mb{u}} \; \frac{1}{2} \norm{\mb{y} - A \mb{u}}_W^2 +
        \frac{\rho}{2} \norm{D \mb{u} - \mb{v}}_2^2 \;,

    where :math:`W` is a weighting :class:`.Diagonal` operator or an
    :class:`.Identity` operator (i.e., no weighting), and :math:`A` is
    the forward operator of :math:`h`. This update step reduces to the
    solution of the linear system

    ..  math::

        \left(A^H W A + \rho D^H D \right) \mb{u} =
        A^H W \mb{y} + \rho D^H \mb{v} \;.

    Attributes:
        functional (:class:`.SquaredL2Loss`): Functional :math:`h` of
            the subproblem to which this solver is attached.
        operator (:class:`.LinearOperator`): Linear operator :math:`D`
            of the subproblem to which this solver is attached.
        rho (scalar): Penalty parameter :math:`\\rho` of the subproblem
            to which this solver is attached.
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
        """Initialize a :class:`LinearSubproblemSolver` object.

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

    def attach(self, functional: Functional, operator: LinearOperator, rho: float) -> None:
        check_squaredl2loss(
            functional,
            LinearOperator,
            "LinearSubproblemSolver",
            "functional",
            "a scico.linop.LinearOperator",
        )
        assert isinstance(functional, SquaredL2Loss)
        super().attach(functional, operator, rho)

        # lhs_op = A^H W A + rho * D^H D
        hessian, self._loss_rhs = squaredl2loss_lhs_rhs(functional)
        self.lhs_op = hessian + rho * operator.gram_op

    def compute_rhs(self, v: Union[Array, BlockArray]) -> Union[Array, BlockArray]:
        r"""Compute the right hand side of the linear equation to be solved.

        Compute

        .. math::

            A^H W \mb{y} + \rho D^H \mb{v} \;.

        Args:
            v: Point in the quadratic penalty term.

        Returns:
            Computed right hand side.
        """
        return self._loss_rhs + self.rho * self.operator.adj(v)

    def solve(
        self, v: Union[Array, BlockArray], u0: Union[Array, BlockArray]
    ) -> Union[Array, BlockArray]:
        """Solve the subproblem to which this solver is attached.

        Args:
            v: Point in the quadratic penalty term.
            u0: Initial value.

        Returns:
            Computed solution.
        """
        rhs = self.compute_rhs(v)
        u, self.info = self.cg(self.lhs_op, rhs, u0, **self.cg_kwargs)  # type: ignore
        return u


class MatrixSubproblemSolver(LinearSubproblemSolver):
    r"""Solver for quadratic functionals involving matrix operators.

    Solver for the case in which the functional :math:`h` of the
    subproblem is a quadratic function of :math:`\mb{u}`, and both
    :math:`A` (the forward operator of :math:`h`) and :math:`D` are
    diagonal or matrix operators. It is a specialization of
    :class:`.LinearSubproblemSolver`.

    As for :class:`.LinearSubproblemSolver`, the update step is

    ..  math::

        \argmin_{\mb{u}} \; \frac{1}{2} \norm{\mb{y} - A \mb{u}}_W^2 +
        \frac{\rho}{2} \norm{D \mb{u} - \mb{v}}_2^2 \;,

    which reduces to the solution of the linear system

    ..  math::

        \left(A^H W A + \rho D^H D \right) \mb{u} =
        A^H W \mb{y} + \rho D^H \mb{v} \;,

    which is solved by factorization of the left hand side of the
    equation, using :class:`.MatrixATADSolver`.

    Attributes:
        functional (:class:`.SquaredL2Loss`): Functional :math:`h` of
            the subproblem to which this solver is attached.
        operator (:class:`.LinearOperator`): Linear operator :math:`D`
            of the subproblem to which this solver is attached.
        rho (scalar): Penalty parameter :math:`\\rho` of the subproblem
            to which this solver is attached.
        solve_kwargs (dict): Dictionary of arguments for solver
            :class:`.MatrixATADSolver` initialization.
    """

    def __init__(
        self,
        check_solve: bool = False,
        solve_kwargs: Optional[dict[str, Any]] = None,
        device: Optional[Union[Device, Sharding]] = None,
    ):
        """Initialize a :class:`MatrixSubproblemSolver` object.

        Args:
            check_solve: If ``True``, compute solver accuracy after each
                solve.
            solve_kwargs: Dictionary of arguments for solver
                :class:`.MatrixATADSolver` initialization.
            device: Device or sharding for array constructed in
                :meth:`compute_rhs`.
        """
        self.check_solve = check_solve
        default_solve_kwargs = {"cho_factor": False}
        if solve_kwargs:
            default_solve_kwargs.update(solve_kwargs)
        self.solve_kwargs = default_solve_kwargs
        self.device = device

    def attach(self, functional: Functional, operator: LinearOperator, rho: float) -> None:
        check_squaredl2loss(
            functional,
            (Diagonal, MatrixOperator),
            "MatrixSubproblemSolver",
            "functional",
            "a Diagonal or MatrixOperator",
        )
        check_operator_type(
            operator,
            (Diagonal, MatrixOperator),
            "MatrixSubproblemSolver",
            "operator",
            "a Diagonal or MatrixOperator",
        )
        assert isinstance(functional, SquaredL2Loss)

        SubproblemSolver.attach(self, functional, operator, rho)

        _, self._loss_rhs = squaredl2loss_lhs_rhs(functional)
        A = functional.A
        W = 2.0 * functional.scale * functional.W  # type: ignore
        self.solver = MatrixATADSolver(A, rho * operator.gram_op, W, **self.solve_kwargs)

    # This solver is backed by MatrixATADSolver, which handles arrays only, so it
    # narrows the Union[Array, BlockArray] declared by LinearSubproblemSolver.solve.
    def solve(self, v: Array, u0: Array) -> Array:  # type: ignore[override]
        """Solve the subproblem to which this solver is attached.

        Args:
            v: Point in the quadratic penalty term.
            u0: Initial value (ignored).

        Returns:
            Computed solution.
        """
        rhs = self.compute_rhs(v)
        u = self.solver.solve(rhs)
        if self.check_solve:
            self.accuracy = self.solver.accuracy(u, rhs)

        return u


def default_subproblem_solver(operator: LinearOperator) -> SubproblemSolver:
    """Select a default :class:`SubproblemSolver` for a given operator.

    A :class:`ProxSubproblemSolver` is selected when `operator` is a
    :class:`.ScaledIdentity` (the fast, closed-form path is always
    applicable and cheaper in that case); otherwise a
    :class:`GenericSubproblemSolver` is selected.

    Args:
        operator: Linear operator of the subproblem for which a solver
            is to be selected.

    Returns:
        A newly constructed subproblem solver instance.
    """
    if isinstance(operator, ScaledIdentity):
        return ProxSubproblemSolver()
    return GenericSubproblemSolver()
