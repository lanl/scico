# -*- coding: utf-8 -*-
# Copyright (C) 2026 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""ADMM solver."""

# Needed to annotate a class method that returns the encapsulating class;
# see https://www.python.org/dev/peps/pep-0563/
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import scico.numpy as snp
from scico.functional import Functional
from scico.linop import Identity, LinearOperator
from scico.numpy import Array, BlockArray
from scico.numpy.linalg import norm

from ._admmaux import (
    GenericSubproblemSolver,
    LinearSubproblemSolver,
    SubproblemSolver,
    default_subproblem_solver,
)
from ._common import Optimizer


class ADMM(Optimizer):
    r"""Alternating Direction Method of Multipliers (ADMM) algorithm.

    |

    Solve an optimization problem of the form

    .. math::
        \argmin_{\mb{x}, \mb{z}} \; f(\mb{x}) + g(\mb{z}) \;
        \text{such that}\; A \mb{x} + B \mb{z} = \mb{c} \;,

    where :math:`f` and :math:`g` are instances of :class:`.Functional`
    (in most cases :math:`f` will, more specifically, be an instance of
    :class:`.Loss`), and :math:`A` and :math:`B` are instances of
    :class:`.LinearOperator`.

    The optimization problem is solved via an ADMM algorithm
    :cite:`glowinski-1975-approximation` :cite:`gabay-1976-dual`
    :cite:`boyd-2010-distributed` consisting of the iterations (see
    :meth:`step`)

    .. math::
       \begin{aligned}
       \mb{x}^{(k+1)} &= \argmin_{\mb{x}} \; f(\mb{x}) + \frac{\rho}{2}
       \norm{A \mb{x} + B \mb{z}^{(k)} - \mb{c} + \mb{u}^{(k)}}_2^2 \\
       \mb{z}^{(k+1)} &= \argmin_{\mb{z}} \; g(\mb{z}) + \frac{\rho}{2}
       \norm{\widehat{A \mb{x}}^{(k+1)} + B \mb{z} - \mb{c} +
       \mb{u}^{(k)}}_2^2 \\
       \mb{u}^{(k+1)} &=  \mb{u}^{(k)} + \widehat{A \mb{x}}^{(k+1)} + B
       \mb{z}^{(k+1)} - \mb{c} \;,
       \end{aligned}

    where

    .. math::
       \widehat{A \mb{x}}^{(k+1)} = \alpha A \mb{x}^{(k+1)} -
       (1 - \alpha) \left( B \mb{z}^{(k)} - \mb{c} \right)

    is a relaxation of :math:`A \mb{x}^{(k+1)}` with relaxation
    parameter :math:`\alpha`.

    Unlike :class:`.MultiBlockADMM`, neither the :math:`\mb{x}`- nor
    the :math:`\mb{z}`-update generally reduces to a call to
    :meth:`.Functional.prox`: a general :math:`A`/:math:`B` makes both
    updates instances of the same kind of subproblem,
    :math:`\argmin_{\mb{u}} h(\mb{u}) + (\rho/2) \norm{D \mb{u} -
    \mb{v}}_2^2`, each solved by a dedicated, attachable
    :class:`.SubproblemSolver`; see `x_subproblem_solver` and
    `z_subproblem_solver` below.

    Attributes:
        f (:class:`.Functional`): Functional :math:`f` (usually a
            :class:`.Loss`).
        g (:class:`.Functional`): Functional :math:`g`.
        A (:class:`.LinearOperator`): :math:`A` linear operator. If
            ``None`` was passed to the initializer, this is an instance
            of :class:`.Identity`.
        B (:class:`.LinearOperator`): :math:`B` linear operator. If
            ``None`` was passed to the initializer, this is an instance
            of :math:`-1` times :class:`.Identity`.
        c (array-like): Constant :math:`\mb{c}`.
        rho (scalar): Penalty parameter.
        alpha (float): Relaxation parameter.
        x (array-like): Solution variable.
        z (array-like): Auxiliary variable :math:`\mb{z}` at current
            iteration.
        z_old (array-like): Auxiliary variable :math:`\mb{z}` at
            previous iteration.
        u (array-like): Scaled Lagrange multiplier :math:`\mb{u}` at
            current iteration.
        x_subproblem_solver (:class:`.SubproblemSolver`): Solver for the
            :math:`\mb{x}`-update step.
        z_subproblem_solver (:class:`.SubproblemSolver`): Solver for the
            :math:`\mb{z}`-update step.
    """

    def __init__(
        self,
        f: Functional,
        g: Functional,
        rho: float,
        A: Optional[LinearOperator] = None,
        B: Optional[LinearOperator] = None,
        c: Optional[Union[float, Array, BlockArray]] = None,
        alpha: float = 1.0,
        x0: Optional[Union[Array, BlockArray]] = None,
        z0: Optional[Union[Array, BlockArray]] = None,
        u0: Optional[Union[Array, BlockArray]] = None,
        x_subproblem_solver: Optional[SubproblemSolver] = None,
        z_subproblem_solver: Optional[SubproblemSolver] = None,
        **kwargs: Any,
    ):
        r"""Initialize an :class:`ADMM` object.

        Args:
            f: Functional :math:`f` (usually a loss function).
            g: Functional :math:`g`.
            rho: Penalty parameter.
            A: Linear operator :math:`A`. If ``None``, defaults to the
                identity operator, with shape and dtype inferred as
                described below.
            B: Linear operator :math:`B`. If ``None``, defaults to
                :math:`-1` times the identity operator, with shape and
                dtype inferred as described below.
            c: Constant :math:`\mb{c}`. If ``None``, defaults to
                (scalar) zero.
            alpha: Relaxation parameter. No relaxation for default 1.0.
            x0: Initial value for :math:`\mb{x}`. If ``None``, defaults
                to an array of zeros, with shape and dtype taken from
                `A` if it is not also ``None``, and from the output of
                `B` otherwise.
            z0: Initial value for :math:`\mb{z}`. If ``None``, defaults
                to an array of zeros, with shape and dtype taken from
                `B` if it is not also ``None``, and from the output of
                `A` otherwise.
            u0: Initial value for :math:`\mb{u}`. If ``None``, defaults
                to an array of zeros with the shape and dtype of the
                output of `A` (equivalently, of `B`).
            x_subproblem_solver: Solver for the :math:`\mb{x}`-update
                step. Defaults to ``None``, which implies the use of an
                instance of :class:`.ProxSubproblemSolver` if `A` is a
                :class:`.ScaledIdentity` (including when `A` is
                ``None``), or of :class:`.GenericSubproblemSolver`
                otherwise.
            z_subproblem_solver: Solver for the :math:`\mb{z}`-update
                step. Selected as for `x_subproblem_solver`, but with
                respect to `B`.
            **kwargs: Additional optional parameters handled by
                initializer of base class :class:`.Optimizer`.
        """
        self.f: Functional = f
        self.g: Functional = g
        self.rho: float = rho
        self.alpha: float = alpha

        if x0 is not None:
            xshape, xdtype = x0.shape, x0.dtype
        elif A is not None:
            xshape, xdtype = A.input_shape, A.input_dtype
        elif B is not None:
            xshape, xdtype = B.output_shape, B.output_dtype
        else:
            raise ValueError(
                "Unable to infer the shape and dtype of 'x': at least one of 'x0', 'A', "
                "or 'B' must be specified."
            )
        self.A: LinearOperator = A if A is not None else Identity(xshape, xdtype)

        if z0 is not None:
            zshape, zdtype = z0.shape, z0.dtype
        elif B is not None:
            zshape, zdtype = B.input_shape, B.input_dtype
        else:
            zshape, zdtype = self.A.output_shape, self.A.output_dtype
        # Operator.__neg__ is declared as returning an Operator, so without this
        # declaration B is inferred as one and its adjoint is not visible. Negating
        # an Identity in fact yields a ScaledIdentity, which is a LinearOperator.
        self.B: LinearOperator
        self.B = B if B is not None else -Identity(zshape, zdtype)

        self.c: Union[float, Array, BlockArray] = c if c is not None else 0.0

        if x0 is None:
            x0 = snp.zeros(xshape, dtype=xdtype)
        self.x = x0
        if z0 is None:
            z0 = snp.zeros(zshape, dtype=zdtype)
        self.z = z0
        self.z_old = self.z
        if u0 is None:
            u0 = snp.zeros(self.A.output_shape, dtype=self.A.output_dtype)
        self.u = u0

        if x_subproblem_solver is None:
            x_subproblem_solver = default_subproblem_solver(self.A)
        self.x_subproblem_solver: SubproblemSolver = x_subproblem_solver
        self.x_subproblem_solver.attach(self.f, self.A, self.rho)

        if z_subproblem_solver is None:
            z_subproblem_solver = default_subproblem_solver(self.B)
        self.z_subproblem_solver: SubproblemSolver = z_subproblem_solver
        self.z_subproblem_solver.attach(self.g, self.B, self.rho)

        super().__init__(**kwargs)

    def _working_vars_finite(self) -> bool:
        """Determine where ``NaN`` of ``Inf`` encountered in solve.

        Return ``False`` if a ``NaN`` or ``Inf`` value is encountered in
        a solver working variable.
        """
        return bool(
            snp.all(snp.isfinite(self.x))
            and snp.all(snp.isfinite(self.z))
            and snp.all(snp.isfinite(self.u))
        )

    def _objective_evaluatable(self) -> bool:
        """Determine whether the objective function can be evaluated."""
        return bool(self.f.has_eval and self.g.has_eval)

    def _itstat_extra_fields(self) -> Tuple[Dict[str, str], List[str]]:
        """Define ADMM-specific iteration statistics fields."""
        itstat_fields = {"Prml Rsdl": "%9.3e", "Dual Rsdl": "%9.3e"}
        itstat_attrib = ["norm_primal_residual()", "norm_dual_residual()"]

        for attr, label, solver in (
            ("x_subproblem_solver", "X", self.x_subproblem_solver),
            ("z_subproblem_solver", "Z", self.z_subproblem_solver),
        ):
            # subproblem solver info when available
            if isinstance(solver, GenericSubproblemSolver):
                itstat_fields.update({f"{label} FEv": "%6d", f"{label} Its": "%6d"})
                itstat_attrib.extend([f"{attr}.info['nfev']", f"{attr}.info['nit']"])
            elif type(solver) is LinearSubproblemSolver and solver.cg_function == "scico":
                itstat_fields.update({f"{label} CG It": "%5d", f"{label} CG Res": "%9.3e"})
                itstat_attrib.extend([f"{attr}.info['num_iter']", f"{attr}.info['rel_res']"])

        return itstat_fields, itstat_attrib

    def _state_variable_names(self) -> List[str]:
        return ["x", "z", "z_old", "u"]

    def minimizer(self) -> Union[Array, BlockArray]:
        return self.x

    def objective(
        self,
        x: Optional[Union[Array, BlockArray]] = None,
        z: Optional[Union[Array, BlockArray]] = None,
    ) -> float:
        r"""Evaluate the objective function.

        Evaluate the objective function

        .. math::
            f(\mb{x}) + g(\mb{z}) \;.

        Args:
            x: Point at which to evaluate objective function. If
                ``None``, the objective is evaluated at the current
                iterate `self.x`.
            z: Point at which to evaluate objective function. If
                ``None``, the objective is evaluated at the current
                iterate `self.z`.

        Returns:
            Value of the objective function.
        """
        if (x is None) != (z is None):
            raise ValueError("Both or neither of arguments 'x' and 'z' must be supplied.")
        if x is None:
            x = self.x
            z = self.z
        return self.f(x) + self.g(z)

    def norm_primal_residual(
        self,
        x: Optional[Union[Array, BlockArray]] = None,
        z: Optional[Union[Array, BlockArray]] = None,
    ) -> float:
        r"""Compute the :math:`\ell_2` norm of the primal residual.

        Compute the :math:`\ell_2` norm of the primal residual

        .. math::
            \norm{A \mb{x} + B \mb{z} - \mb{c}}_2 \;.

        Args:
            x: Point at which to evaluate primal residual. If ``None``,
                the primal residual is evaluated at the current iterate
                `self.x`.
            z: Point at which to evaluate primal residual. If ``None``,
                the primal residual is evaluated at the current iterate
                `self.z`.

        Returns:
            Norm of primal residual.
        """
        if (x is None) != (z is None):
            raise ValueError("Both or neither of arguments 'x' and 'z' must be supplied.")
        if x is None:
            x = self.x
            z = self.z

        return norm(self.A(x) + self.B(z) - self.c)

    def norm_dual_residual(self) -> float:
        r"""Compute the :math:`\ell_2` norm of the dual residual.

        Compute the :math:`\ell_2` norm of the dual residual

        .. math::
            \rho \norm{A^H B \left( \mb{z}^{(k)} - \mb{z}^{(k-1)}
            \right)}_2 \;.

        Returns:
            Norm of dual residual.
        """
        return self.rho * norm(self.A.adj(self.B(self.z - self.z_old)))

    def step(self) -> None:
        r"""Perform a single ADMM iteration.

        The primary variable :math:`\mb{x}` is updated by solving the
        optimization problem

        .. math::
            \mb{x}^{(k+1)} = \argmin_{\mb{x}} \; f(\mb{x}) +
            \frac{\rho}{2} \norm{A \mb{x} + B \mb{z}^{(k)} - \mb{c} +
            \mb{u}^{(k)}}_2^2 \;.

        The relaxed variable

        .. math::
            \widehat{A \mb{x}}^{(k+1)} = \alpha A \mb{x}^{(k+1)} -
            (1 - \alpha) \left( B \mb{z}^{(k)} - \mb{c} \right)

        is then used in place of :math:`A \mb{x}^{(k+1)}` in the
        remaining updates. Auxiliary variable :math:`\mb{z}` is updated
        by solving

        .. math::
            \mb{z}^{(k+1)} = \argmin_{\mb{z}} \; g(\mb{z}) +
            \frac{\rho}{2} \norm{\widehat{A \mb{x}}^{(k+1)} + B \mb{z}
            - \mb{c} + \mb{u}^{(k)}}_2^2 \;,

        and the scaled Lagrange multiplier :math:`\mb{u}` is updated
        according to

        .. math::
            \mb{u}^{(k+1)} = \mb{u}^{(k)} + \widehat{A \mb{x}}^{(k+1)}
            + B \mb{z}^{(k+1)} - \mb{c} \;.
        """
        v_x = self.c - self.B(self.z) - self.u
        self.x = self.x_subproblem_solver.solve(v_x, self.x)

        if self.alpha == 1.0:
            Ax_hat = self.A(self.x)
        else:
            Ax_hat = self.alpha * self.A(self.x) - (1.0 - self.alpha) * (self.B(self.z) - self.c)

        self.z_old = self.z
        v_z = self.c - self.u - Ax_hat
        self.z = self.z_subproblem_solver.solve(v_z, self.z)

        self.u = self.u + Ax_hat + self.B(self.z) - self.c
