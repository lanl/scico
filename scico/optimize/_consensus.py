# -*- coding: utf-8 -*-
# Copyright (C) 2026 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""Consensus ADMM solver."""

# Needed to annotate a class method that returns the encapsulating class;
# see https://www.python.org/dev/peps/pep-0563/
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import scico.numpy as snp
from scico.functional import Functional
from scico.linop import LinearOperator
from scico.numpy import Array, BlockArray
from scico.numpy.linalg import norm

from ._common import Optimizer
from ._consensusaux import (
    ConsensusSubproblemSolver,
    GenericConsensusSubproblemSolver,
    LinearConsensusSubproblemSolver,
)


class ConsensusADMM(Optimizer):
    r"""Consensus Alternating Direction Method of Multipliers (ADMM) algorithm.

    |

    Solve an optimization problem of the form

    .. math::
        \argmin_{\mb{x}_1,\dots,\mb{x}_N,\, \mb{z}} \; \sum_{i=1}^N
        f_i(\mb{x}_i) + g(\mb{z}) \; \text{such that}\; \mb{x}_i =
        B_i \mb{z} \;\; (i = 1, \dots, N) \;,

    where the :math:`f_i` and :math:`g` are instances of
    :class:`.Functional`, and the :math:`B_i` are instances of
    :class:`.LinearOperator`. This is the general-form (also called
    regularized) consensus problem :cite:`boyd-2010-distributed`
    (Sec. 7.1); plain consensus, in which all the local variables
    :math:`\mb{x}_i` are constrained to equal a shared global variable,
    is recovered as the special case in which all the :math:`B_i` are
    instances of :class:`.Identity` and :math:`g` is an instance of
    :class:`.ZeroFunctional`.

    The optimization problem is solved via an ADMM algorithm
    :cite:`glowinski-1975-approximation` :cite:`gabay-1976-dual`
    consisting of the iterations (see :meth:`step`)

    .. math::
       \begin{aligned}
       \mb{x}_i^{(k+1)} &= \argmin_{\mb{x}_i} \; f_i(\mb{x}_i) +
       \frac{\rho_i}{2} \norm{\mb{x}_i - B_i \mb{z}^{(k)} +
       \mb{u}_i^{(k)}}_2^2 = \mathrm{prox}_{f_i / \rho_i}(B_i
       \mb{z}^{(k)} - \mb{u}_i^{(k)}) \\
       \mb{z}^{(k+1)} &= \argmin_{\mb{z}} \; g(\mb{z}) + \sum_i
       \frac{\rho_i}{2} \norm{B_i \mb{z} - \widehat{\mb{x}}_i^{(k+1)} -
       \mb{u}_i^{(k)}}_2^2 \\
       \mb{u}_i^{(k+1)} &= \mb{u}_i^{(k)} + \widehat{\mb{x}}_i^{(k+1)}
       - B_i \mb{z}^{(k+1)} \;,
       \end{aligned}

    where

    .. math::
       \widehat{\mb{x}}_i^{(k+1)} = \alpha \mb{x}_i^{(k+1)} +
       (1 - \alpha) B_i \mb{z}^{(k)}

    is a relaxation of :math:`\mb{x}_i^{(k+1)}` with relaxation
    parameter :math:`\alpha`.

    Unlike :class:`.MultiBlockADMM`'s :math:`\mb{x}`-update, and
    :class:`.ADMM`'s :math:`\mb{x}`- and :math:`\mb{z}`-updates, the
    :math:`\mb{x}_i`-updates here are always direct
    :meth:`.Functional.prox` evaluations, independent across blocks
    (there being no operator to invert on that side of the splitting).
    The :math:`\mb{z}`-update, on the other hand, is of exactly the
    same form as :class:`.MultiBlockADMM`'s :math:`\mb{x}`-update
    (:math:`g` playing the role of :math:`f`, and the :math:`B_i`
    playing the role of the :math:`C_i`), and is solved by an
    attachable :class:`.ConsensusSubproblemSolver`; see
    `z_subproblem_solver` below.

    Attributes:
        f_list (list of :class:`.Functional`): List of :math:`f_i`
            functionals. Must be same length as `B_list` and
            `rho_list`.
        B_list (list of :class:`.LinearOperator`): List of :math:`B_i`
            operators. Must be same length as `f_list` and `rho_list`.
        rho_list (list of scalars): List of :math:`\rho_i` penalty
            parameters. Must be same length as `f_list` and `B_list`.
        g (:class:`.Functional`): Functional :math:`g`.
        alpha (float): Relaxation parameter.
        x_list (list of array-like): List of local variables
            :math:`\mb{x}_i` at current iteration.
        z (array-like): Consensus variable :math:`\mb{z}` at current
            iteration.
        z_old (array-like): Consensus variable :math:`\mb{z}` at
            previous iteration.
        u_list (list of array-like): List of scaled Lagrange
            multipliers :math:`\mb{u}_i` at current iteration.
        z_subproblem_solver (:class:`.ConsensusSubproblemSolver`):
            Solver for the :math:`\mb{z}`-update step.
    """

    def __init__(
        self,
        f_list: List[Functional],
        B_list: List[LinearOperator],
        rho_list: List[float],
        g: Functional,
        alpha: float = 1.0,
        z0: Optional[Union[Array, BlockArray]] = None,
        z_subproblem_solver: Optional[ConsensusSubproblemSolver] = None,
        **kwargs: Any,
    ):
        r"""Initialize a :class:`ConsensusADMM` object.

        Args:
            f_list: List of :math:`f_i` functionals. Must be same length
                as `B_list` and `rho_list`.
            B_list: List of :math:`B_i` operators.
            rho_list: List of :math:`\rho_i` penalty parameters. Must be
                same length as `f_list` and `B_list`.
            g: Functional :math:`g`. The zero function,
                :math:`g = 0`, can be specified by setting `g` to an
                instance of :class:`.ZeroFunctional`.
            alpha: Relaxation parameter. No relaxation for default 1.0.
            z0: Initial value for :math:`\mb{z}`. If ``None``, defaults
                to an array of zeros.
            z_subproblem_solver: Solver for :math:`\mb{z}`-update step.
                Defaults to ``None``, which implies use of an instance
                of :class:`.GenericConsensusSubproblemSolver`.
            **kwargs: Additional optional parameters handled by
                initializer of base class :class:`.Optimizer`.
        """
        N = len(f_list)
        if len(B_list) != N:
            raise ValueError(f"len(B_list)={len(B_list)} not equal to len(f_list)={N}.")
        if len(rho_list) != N:
            raise ValueError(f"len(rho_list)={len(rho_list)} not equal to len(f_list)={N}.")

        self.f_list: List[Functional] = f_list
        self.B_list: List[LinearOperator] = B_list
        self.rho_list: List[float] = rho_list
        self.g: Functional = g
        self.alpha: float = alpha

        if z0 is None:
            z0 = snp.zeros(B_list[0].input_shape, dtype=B_list[0].input_dtype)
        self.z = z0
        self.z_old = self.z
        self.x_list = self.x_init(self.z)
        self.u_list = self.u_init(self.z)

        if z_subproblem_solver is None:
            z_subproblem_solver = GenericConsensusSubproblemSolver()
        self.z_subproblem_solver: ConsensusSubproblemSolver = z_subproblem_solver
        self.z_subproblem_solver.attach(self.g, self.B_list, self.rho_list)

        super().__init__(**kwargs)

    def _working_vars_finite(self) -> bool:
        """Determine where ``NaN`` of ``Inf`` encountered in solve.

        Return ``False`` if a ``NaN`` or ``Inf`` value is encountered in
        a solver working variable.
        """
        for v in [self.z] + self.x_list + self.u_list:
            if not snp.all(snp.isfinite(v)):
                return False
        return True

    def _objective_evaluatable(self) -> bool:
        """Determine whether the objective function can be evaluated."""
        return bool(self.g.has_eval and all(fi.has_eval for fi in self.f_list))

    def _itstat_extra_fields(self) -> Tuple[Dict[str, str], List[str]]:
        """Define ADMM-specific iteration statistics fields."""
        itstat_fields = {"Prml Rsdl": "%9.3e", "Dual Rsdl": "%9.3e"}
        itstat_attrib = ["norm_primal_residual()", "norm_dual_residual()"]

        # subproblem solver info when available
        if isinstance(self.z_subproblem_solver, GenericConsensusSubproblemSolver):
            itstat_fields.update({"Num FEv": "%6d", "Num It": "%6d"})
            itstat_attrib.extend(
                ["z_subproblem_solver.info['nfev']", "z_subproblem_solver.info['nit']"]
            )
        elif (
            type(self.z_subproblem_solver) is LinearConsensusSubproblemSolver
            and self.z_subproblem_solver.cg_function == "scico"
        ):
            itstat_fields.update({"CG It": "%5d", "CG Res": "%9.3e"})
            itstat_attrib.extend(
                ["z_subproblem_solver.info['num_iter']", "z_subproblem_solver.info['rel_res']"]
            )

        return itstat_fields, itstat_attrib

    def _state_variable_names(self) -> List[str]:
        return ["x_list", "z", "z_old", "u_list"]

    def minimizer(self) -> Union[Array, BlockArray]:
        return self.z

    def objective(
        self,
        x_list: Optional[List[Union[Array, BlockArray]]] = None,
        z: Optional[Union[Array, BlockArray]] = None,
    ) -> float:
        r"""Evaluate the objective function.

        Evaluate the objective function

        .. math::
            \sum_{i=1}^N f_i(\mb{x}_i) + g(\mb{z}) \;.

        Args:
            x_list: Point at which to evaluate objective function. If
                ``None``, the objective is evaluated at the current
                iterate `self.x_list`.
            z: Point at which to evaluate objective function. If
                ``None``, the objective is evaluated at the current
                iterate `self.z`.

        Returns:
            Value of the objective function.
        """
        if (x_list is None) != (z is None):
            raise ValueError("Both or neither of arguments 'x_list' and 'z' must be supplied.")
        if x_list is None:
            x_list = self.x_list
            z = self.z
        out = self.g(z)
        for fi, xi in zip(self.f_list, x_list):
            out += fi(xi)
        return out

    def norm_primal_residual(self, z: Optional[Union[Array, BlockArray]] = None) -> float:
        r"""Compute the :math:`\ell_2` norm of the primal residual.

        Compute the :math:`\ell_2` norm of the primal residual

        .. math::
            \left( \sum_{i=1}^N \rho_i \left\| \mb{x}_i^{(k)} - B_i
            \mb{z} \right\|_2^2\right)^{1/2} \;.

        Note that, since the per-block residuals :math:`\mb{x}_i -
        B_i \mb{z}` generally live in distinct spaces (one per block),
        this is a :math:`\rho`-weighted combination of the per-block
        residual norms, not the norm of a single combined vector; this
        mirrors the convention used by
        :meth:`.MultiBlockADMM.norm_primal_residual` for the same
        reason.

        Args:
            z: Point at which to evaluate primal residual. If ``None``,
                the primal residual is evaluated at the current iterate
                `self.z`.

        Returns:
            Norm of primal residual.
        """
        if z is None:
            z = self.z

        sum = 0.0
        for rhoi, Bi, xi in zip(self.rho_list, self.B_list, self.x_list):
            sum += rhoi * norm(xi - Bi(z)) ** 2
        return snp.sqrt(sum)

    def norm_dual_residual(self) -> float:
        r"""Compute the :math:`\ell_2` norm of the dual residual.

        Compute the :math:`\ell_2` norm of the dual residual

        .. math::
            \left( \sum_{i=1}^N \rho_i \left\| B_i \left(
            \mb{z}^{(k)} - \mb{z}^{(k-1)} \right) \right\|_2^2
            \right)^{1/2} \;.

        As for :meth:`norm_primal_residual`, this is a
        :math:`\rho`-weighted combination of per-block norms rather
        than the norm of a single combined vector, since each block's
        contribution lives in its own (block-specific) space.

        Returns:
            Norm of dual residual.
        """
        sum = 0.0
        for rhoi, Bi in zip(self.rho_list, self.B_list):
            sum += rhoi * norm(Bi(self.z - self.z_old)) ** 2
        return snp.sqrt(sum)

    def x_init(self, z0: Union[Array, BlockArray]) -> List[Union[Array, BlockArray]]:
        r"""Initialize local variables :math:`\mb{x}_i`.

        Initialized to

        .. math::
            \mb{x}_i = B_i \mb{z}^{(0)} \;.

        Args:
            z0: Initial value of :math:`\mb{z}`.
        """
        return [Bi(z0) for Bi in self.B_list]

    def u_init(self, z0: Union[Array, BlockArray]) -> List[Union[Array, BlockArray]]:
        r"""Initialize scaled Lagrange multipliers :math:`\mb{u}_i`.

        Initialized to

        .. math::
            \mb{u}_i = \mb{0} \;.

        Note that the parameter `z0` is unused, but is provided for
        potential use in an overridden method.

        Args:
            z0: Initial value of :math:`\mb{z}`.
        """
        return [snp.zeros(xi.shape, dtype=xi.dtype, device=xi.sharding) for xi in self.x_list]

    def step(self) -> None:
        r"""Perform a single ADMM iteration.

        The local variables :math:`\mb{x}_i` are updated by evaluating

        .. math::
            \mb{x}_i^{(k+1)} = \mathrm{prox}_{f_i / \rho_i}(B_i
            \mb{z}^{(k)} - \mb{u}_i^{(k)}) \;.

        The consensus variable :math:`\mb{z}` is updated by solving the
        optimization problem

        .. math::
            \mb{z}^{(k+1)} = \argmin_{\mb{z}} \; g(\mb{z}) + \sum_i
            \frac{\rho_i}{2} \norm{B_i \mb{z} -
            \widehat{\mb{x}}_i^{(k+1)} - \mb{u}_i^{(k)}}_2^2 \;,

        and the scaled Lagrange multipliers :math:`\mb{u}_i` are
        updated according to

        .. math::
            \mb{u}_i^{(k+1)} = \mb{u}_i^{(k)} +
            \widehat{\mb{x}}_i^{(k+1)} - B_i \mb{z}^{(k+1)} \;.
        """
        self.z_old = self.z

        Bz_list = [Bi(self.z) for Bi in self.B_list]
        for i, (fi, rhoi, Bzi) in enumerate(zip(self.f_list, self.rho_list, Bz_list)):
            self.x_list[i] = fi.prox(Bzi - self.u_list[i], 1.0 / rhoi, v0=self.x_list[i])

        if self.alpha == 1.0:
            x_hat_list = self.x_list
        else:
            x_hat_list = [
                self.alpha * xi + (1.0 - self.alpha) * Bzi for xi, Bzi in zip(self.x_list, Bz_list)
            ]

        v_list = [xhati + ui for xhati, ui in zip(x_hat_list, self.u_list)]
        self.z = self.z_subproblem_solver.solve(v_list, self.z)

        for i, (xhati, Bi, ui) in enumerate(zip(x_hat_list, self.B_list, self.u_list)):
            self.u_list[i] = ui + xhati - Bi(self.z)
