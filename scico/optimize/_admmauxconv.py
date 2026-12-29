# -*- coding: utf-8 -*-
# Copyright (C) 2026 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""ADMM auxiliary classes (convolutional subproblem solver)."""

# Needed to annotate a class method that returns the encapsulating class;
# see https://www.python.org/dev/peps/pep-0563/
from __future__ import annotations

from typing import Optional, Type, Union

try:
    from jaxdecomp.fft import pfft3d, pifft3d

    have_jaxdecomp = True
except ImportError:
    have_jaxdecomp = False

from jax import Device
from jax.sharding import Sharding

import scico.numpy as snp
from scico.functional import Functional
from scico.linop import (
    CircularConvolve,
    CircularConvolve3D,
    ComposedLinearOperator,
    Identity,
    LinearOperator,
)
from scico.loss import SquaredL2Loss
from scico.numpy import Array, BlockArray
from scico.numpy.util import is_real_dtype
from scico.solver import ConvATADSolver

from ._admmaux import (
    LinearSubproblemSolver,
    SubproblemSolver,
    check_squaredl2loss,
    squaredl2loss_lhs_rhs,
)


class CircularConvolveSolver(LinearSubproblemSolver):
    r"""Solver for linear operators diagonalized, or block-diagonalized,
    in the DFT domain.

    Specialization of :class:`.LinearSubproblemSolver` for the case
    where `functional` is a :class:`.SquaredL2Loss` and `operator` is a
    shift invariant linear operator (examples of which include instances
    of :class:`.Identity` as well as some instances, depending on
    initializer parameters, of :class:`.CircularConvolve` and
    :class:`.FiniteDifference`; none of the instances of
    :class:`.CircularConvolve` may sum over any of their axes), and one
    of the following holds for the forward operator `functional.A`:

    - `functional.A` is itself a shift invariant linear operator (an
      instance of :class:`.Identity` or `conv_class`), in which case the
      subproblem is solved directly in the DFT domain, where all
      operators involved become diagonal; or
    - `functional.A` is a composition of a :class:`.Sum` operator and a
      :class:`.CircularConvolve` operator (the former summing over the
      first axis of its input, the latter convolving a set of filters,
      indexed by the first axis, with an input array having the same
      number of axes and the same length of first axis as the filter
      array), in which case the subproblem is solved via the Woodbury
      matrix identity based approach of :cite:`wohlberg-2014-efficient`,
      using :class:`.ConvATADSolver`, since the block structure of
      `functional.A` makes a direct DFT domain solution infeasible.

    These two cases are automatically distinguished when this solver is
    attached to a subproblem; no explicit choice is needed from the
    caller.

    Attributes:
        functional (:class:`.SquaredL2Loss`): Functional :math:`h` of
            the subproblem to which this solver is attached.
        operator (:class:`.LinearOperator`): Linear operator :math:`D`
            of the subproblem to which this solver is attached.
        rho (scalar): Penalty parameter :math:`\\rho` of the subproblem
            to which this solver is attached.
        woodbury (bool): ``True`` if `functional.A` is block-structured
            and the Woodbury-based solver is in use, ``False`` if a
            direct DFT domain solution is in use.
    """

    def __init__(
        self,
        ndims: Optional[int] = None,
        conv_class: Type[CircularConvolve] = CircularConvolve,
        check_solve: bool = False,
        device: Optional[Union[Device, Sharding]] = None,
    ):
        """Initialize a :class:`CircularConvolveSolver` object.

        Args:
            ndims: Number of trailing dimensions of the input and kernel
                involved in the :class:`.CircularConvolve` convolutions.
                In most cases this value is automatically determined
                from the optimization problem specification, but this
                parameter, when not ``None``, overrides the automatic
                mechanism. Not used when `functional.A` is block
                structured (the Woodbury-based solver is in use).
            conv_class: Circular convolution linear operator class for
                convolution operations.
            check_solve: If ``True``, and `functional.A` is block
                structured (the Woodbury-based solver is in use),
                compute solver accuracy after each solve.
            device: Device or sharding for new arrays.
        """
        self.ndims = ndims
        self.conv_class = conv_class
        self.check_solve = check_solve
        self.accuracy: Optional[float] = None
        self.device = device

    def attach(self, functional: Functional, operator: LinearOperator, rho: float) -> None:
        check_squaredl2loss(
            functional,
            (self.conv_class, Identity, ComposedLinearOperator),
            "CircularConvolveSolver",
            "functional",
            "a scico.linop.Identity, a scico.linop.CircularConvolve (or subclass), "
            "or a composition of Sum and CircularConvolve linear operators",
        )
        assert isinstance(functional, SquaredL2Loss)
        SubproblemSolver.attach(self, functional, operator, rho)

        self.real_result = is_real_dtype(operator.input_dtype)
        _, self._loss_rhs = squaredl2loss_lhs_rhs(functional)

        A = functional.A
        self.woodbury = isinstance(A, ComposedLinearOperator)

        if isinstance(A, ComposedLinearOperator):
            D = (
                rho
                * self.conv_class.from_operator(
                    operator.gram_op, ndims=self.ndims, device=self.device
                )
                / (2.0 * functional.scale)
            )
            self.solver = ConvATADSolver(A, D)
        else:
            assert isinstance(A, (self.conv_class, Identity))
            if self.ndims is None and isinstance(A, self.conv_class):
                self.ndims = A.ndims
            A_lhs = rho * self.conv_class.from_operator(
                operator.gram_op, ndims=self.ndims, device=self.device
            )
            A_lhs += (
                2.0
                * functional.scale
                * self.conv_class.from_operator(A.gram_op, ndims=self.ndims, device=self.device)
            )
            self.A_lhs = A_lhs

    def solve(
        self, v: Union[Array, BlockArray], u0: Union[Array, BlockArray]
    ) -> Union[Array, BlockArray]:
        """Solve the subproblem to which this solver is attached.

        Args:
            v: Point in the quadratic penalty term.
            u0: Initial value (unused, has no effect).

        Returns:
            Computed solution.
        """
        rhs = self.compute_rhs(v)

        if self.woodbury:
            rhs = rhs / (2.0 * self.functional.scale)  # type: ignore
            u = self.solver.solve(rhs)
            if self.check_solve:
                self.accuracy = self.solver.accuracy(u, rhs)
            return u

        rhs_dft = snp.fft.fftn(rhs, axes=self.A_lhs.x_fft_axes)
        u_dft = rhs_dft / self.A_lhs.h_dft
        u = snp.fft.ifftn(u_dft, axes=self.A_lhs.x_fft_axes)
        if self.real_result:
            u = u.real

        return u


class CircularConvolve3DSolver(CircularConvolveSolver):
    """Solver for 3D linear operators diagonalized in the DFT domain.

    This class specializes :class:`CircularConvolveSolver` for
    three-dimensional arrays, with the advantage of making use of
    sharding-efficient FFT operations (including via use of
    :class:`CircularConvolve3D` rather than :class:`CircularConvolve`)
    when `functional.A` is not block structured. When `functional.A` is
    block structured, this class falls back to the (non-sharded)
    Woodbury-based solver of its parent class, since
    :class:`.ConvATADSolver` does not support sharded FFTs.
    """

    def __init__(
        self,
        check_solve: bool = False,
        device: Optional[Union[Device, Sharding]] = None,
    ):
        """Initialize a :class:`CircularConvolve3DSolver` object.

        Args:
            check_solve: If ``True``, and `functional.A` is block
                structured (the Woodbury-based solver is in use),
                compute solver accuracy after each solve.
            device: Device or sharding for new arrays.
        """
        if not have_jaxdecomp:
            raise RuntimeError(
                "Package jaxdecomp is required for use of class CircularConvolve3DSolver."
            )

        super().__init__(
            ndims=3, conv_class=CircularConvolve3D, check_solve=check_solve, device=device
        )

    def solve(
        self, v: Union[Array, BlockArray], u0: Union[Array, BlockArray]
    ) -> Union[Array, BlockArray]:
        """Solve the subproblem to which this solver is attached.

        Args:
            v: Point in the quadratic penalty term.
            u0: Initial value (unused, has no effect).

        Returns:
            Computed solution.
        """
        if self.woodbury:
            return super().solve(v, u0)

        rhs = self.compute_rhs(v)
        rhs_dft = pfft3d(rhs)
        u_dft = rhs_dft / self.A_lhs.h_dft
        u = pifft3d(u_dft)
        if self.real_result:
            u = u.real

        return u
