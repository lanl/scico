# Copyright (C) 2020-2026 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""Miscellaneous linear operator definitions."""

# Needed to annotate a class method that returns the encapsulating class;
# see https://www.python.org/dev/peps/pep-0563/
from __future__ import annotations

from typing import Any, Optional, Union

import scico.numpy as snp
from scico.numpy import Array, BlockArray
from scico.numpy.util import broadcast_nested_shapes, is_nested
from scico.operator._operator import _wrap_mul_div_scalar
from scico.typing import BlockShape, DType, Shape

from ._linop import LinearOperator, _wrap_add_sub

__all__ = ["Diagonal", "Identity", "ScaledIdentity"]


class Diagonal(LinearOperator):
    """Diagonal linear operator."""

    def __init__(
        self,
        diagonal: Union[Array, BlockArray],
        input_shape: Optional[Union[int, Shape, BlockShape]] = None,
        input_dtype: Optional[DType] = None,
        **kwargs: Any,
    ):
        r"""
        Args:
            diagonal: Diagonal elements of this :class:`LinearOperator`.
            input_shape: Shape of input array, a bare integer being
               accepted as a shorthand for a one-dimensional shape, as in
               :meth:`.Operator.__init__`. By default, equal to
               `diagonal.shape`, but may also be set to a shape that is
               broadcast-compatible with `diagonal.shape`, in which case
               `diagonal` is broadcast against the input on evaluation.
               Since a diagonal operator maps an array to an array of the
               same shape, the result of that broadcast must be equal to
               `input_shape`; a `diagonal` that would expand the shape of
               the input is not supported.
            input_dtype: `dtype` of input argument. The default,
               ``None``, means `diagonal.dtype`.

        Raises:
            ValueError: If `diagonal` and `input_shape` are not of
               compatible nesting, or if broadcasting `diagonal` against
               an array of shape `input_shape` would not result in an
               array of shape `input_shape`.
        """
        self._diagonal = diagonal

        in_shape: Union[Shape, BlockShape]
        if input_shape is None:
            in_shape = self._diagonal.shape
        elif isinstance(input_shape, int):
            in_shape = (input_shape,)
        else:
            in_shape = input_shape

        if input_dtype is None:
            input_dtype = self._diagonal.dtype

        if isinstance(diagonal, BlockArray) and is_nested(in_shape):
            output_shape = broadcast_nested_shapes(in_shape, self._diagonal.shape)
        elif not isinstance(diagonal, BlockArray) and not is_nested(in_shape):
            output_shape = snp.broadcast_shapes(in_shape, self._diagonal.shape)
        elif isinstance(diagonal, BlockArray):
            raise ValueError("Argument 'diagonal' was a BlockArray but input_shape was not nested.")
        else:
            raise ValueError("Argument 'diagonal' was not a BlockArray but input_shape was nested.")

        if output_shape != in_shape:
            raise ValueError(
                f"Argument 'diagonal' with shape {self._diagonal.shape} and 'input_shape' "
                f"{in_shape} broadcast to shape {output_shape}, which differs from "
                "'input_shape'; a Diagonal operator must map its input to an array of the "
                "same shape."
            )

        super().__init__(
            input_shape=in_shape,
            input_dtype=input_dtype,
            output_shape=output_shape,
            output_dtype=input_dtype,
            **kwargs,
        )

    def _eval(self, x: Union[Array, BlockArray]) -> Union[Array, BlockArray]:
        return self._diagonal * x

    @property
    def diagonal(self) -> Union[Array, BlockArray]:
        """Return an array representing the diagonal component."""
        return self._diagonal

    def _with_diagonal(self, diagonal: Union[Array, BlockArray]) -> Diagonal:
        """Construct a :class:`Diagonal` with the input shape of this one.

        Construct a new :class:`Diagonal` with the specified diagonal, and
        the input shape of this one, which is not in general the shape of
        either diagonal.

        Args:
            diagonal: Diagonal elements of the new :class:`Diagonal`.
        """
        return Diagonal(
            diagonal=diagonal,
            input_shape=self.input_shape,
            input_dtype=snp.result_type(self.input_dtype, diagonal.dtype),
        )

    @property
    def T(self) -> Diagonal:
        """Transpose of this :class:`Diagonal`."""
        return self

    def conj(self) -> Diagonal:
        """Complex conjugate of this :class:`Diagonal`."""
        return self._with_diagonal(self.diagonal.conj())

    @property
    def H(self) -> Diagonal:
        """Hermitian transpose of this :class:`Diagonal`."""
        return self.conj()

    @property
    def gram_op(self) -> Diagonal:
        """Gram operator of this :class:`Diagonal`.

        Return a new :class:`Diagonal` `G` such that
        :code:`G(x) = A.adj(A(x))`.
        """
        return self._with_diagonal(self.diagonal.conj() * self.diagonal)

    @_wrap_add_sub
    def __add__(self, other):
        if self.shape == other.shape:
            return self._with_diagonal(self.diagonal + other.diagonal)
        raise ValueError(f"Incompatible shapes: {self.shape} != {other.shape}.")

    @_wrap_add_sub
    def __sub__(self, other):
        if self.shape == other.shape:
            return self._with_diagonal(self.diagonal - other.diagonal)
        raise ValueError(f"Incompatible shapes: {self.shape} != {other.shape}.")

    @_wrap_mul_div_scalar
    def __mul__(self, scalar):
        return self._with_diagonal(self.diagonal * scalar)

    @_wrap_mul_div_scalar
    def __truediv__(self, scalar):
        return self._with_diagonal(self.diagonal / scalar)

    def __matmul__(self, other):
        # self @ other
        if isinstance(other, Diagonal):
            if self.shape == other.shape:
                return self._with_diagonal(self.diagonal * other.diagonal)
            raise ValueError(f"Shapes {self.shape} and {other.shape} do not match.")
        else:
            return self(other)

    def _matrix_diagonal(self) -> Array:
        """Return the main diagonal of the matrix representing this operator.

        Return the main diagonal of the matrix representing this
        operator, as a one-dimensional array of length `input_size`.
        It consists of `diagonal`, broadcast to the input shape of this
        operator and flattened, and therefore differs from a flattened
        `diagonal` when the operator was constructed with an
        `input_shape` differing from the shape of `diagonal`, since each
        entry of the latter then corresponds to more than one entry of
        the matrix diagonal.
        """
        if is_nested(self.input_shape):
            diagonal: Union[Array, BlockArray] = snp.blockarray(
                [snp.broadcast_to(d, s) for d, s in zip(self._diagonal, self.input_shape)]
            )
        else:
            diagonal = snp.broadcast_to(self._diagonal, self.input_shape)
        return snp.ravel(diagonal)

    def norm(self, ord=None):  # pylint: disable=W0622
        """Compute the matrix norm of the diagonal operator.

        Valid values of `ord` and the corresponding norm definition
        are those listed under "norm for matrices" in the
        :func:`scico.numpy.linalg.norm` documentation.
        """
        ordfunc = {
            "fro": lambda x: snp.linalg.norm(x),
            "nuc": lambda x: snp.sum(snp.abs(x)),
            -snp.inf: lambda x: snp.abs(x).min(),
            snp.inf: lambda x: snp.abs(x).max(),
        }
        mord = ord
        if mord is None:
            mord = "fro"
        elif mord in (-1, -2):
            mord = -snp.inf
        elif mord in (1, 2):
            mord = snp.inf
        if mord not in ordfunc:
            raise ValueError(f"Invalid value {ord} for argument 'ord'.")
        return ordfunc[mord](self._matrix_diagonal())


class ScaledIdentity(Diagonal):
    """Scaled identity operator."""

    def __init__(
        self,
        scalar: float,
        input_shape: Union[Shape, BlockShape],
        input_dtype: DType = snp.float32,
        **kwargs: Any,
    ):
        """
        Args:
            scalar: Scaling of the identity.
            input_shape: Shape of input array.
            input_dtype: `dtype` of input argument.
        """
        self._scalar = scalar * snp.ones((), dtype=input_dtype)
        if is_nested(input_shape):
            diagonal = snp.blockarray((self._scalar,) * len(input_shape))
        else:
            diagonal = self._scalar
        super().__init__(
            diagonal=diagonal,
            input_shape=input_shape,
            input_dtype=input_dtype,
            **kwargs,
        )

    @property
    def diagonal(self) -> Union[Array, BlockArray]:
        return self._diagonal

    @property
    def scalar(self) -> Array:
        r"""Scalar :math:`\alpha` such that this operator is :math:`\alpha I`."""
        return self._scalar

    def conj(self) -> ScaledIdentity:
        """Complex conjugate of this :class:`ScaledIdentity`."""
        return ScaledIdentity(
            scalar=self._scalar.conj(), input_shape=self.input_shape, input_dtype=self.input_dtype
        )

    @property
    def gram_op(self) -> ScaledIdentity:
        """Gram operator of this :class:`ScaledIdentity`."""
        return ScaledIdentity(
            scalar=self._scalar * self._scalar.conj(),
            input_shape=self.input_shape,
            input_dtype=self.input_dtype,
        )

    @_wrap_add_sub
    def __add__(self, other):
        if self.input_shape == other.input_shape:
            return ScaledIdentity(
                scalar=self._scalar + other._scalar,
                input_shape=self.input_shape,
                input_dtype=self.input_dtype,
            )
        raise ValueError(f"Incompatible shapes: {self.shape} != {other.shape}.")

    @_wrap_add_sub
    def __sub__(self, other):
        if self.input_shape == other.input_shape:
            return ScaledIdentity(
                scalar=self._scalar - other._scalar,
                input_shape=self.input_shape,
                input_dtype=self.input_dtype,
            )
        raise ValueError(f"Incompatible shapes: {self.shape} != {other.shape}.")

    @_wrap_mul_div_scalar
    def __mul__(self, scalar):
        return ScaledIdentity(
            scalar=self._scalar * scalar,
            input_shape=self.input_shape,
            input_dtype=self.input_dtype,
        )

    @_wrap_mul_div_scalar
    def __truediv__(self, scalar):
        return ScaledIdentity(
            scalar=self._scalar / scalar,
            input_shape=self.input_shape,
            input_dtype=self.input_dtype,
        )

    def __matmul__(self, other):
        # self @ other
        if isinstance(other, Diagonal):
            if self.shape != other.shape:
                raise ValueError(f"Shapes {self.shape} and {other.shape} do not match.")
            if isinstance(other, ScaledIdentity):
                return ScaledIdentity(
                    scalar=self._scalar * other._scalar,
                    input_shape=self.input_shape,
                    input_dtype=self.input_dtype,
                )
            else:
                return self._with_diagonal(self._scalar * other.diagonal)
        else:
            return self(other)

    def norm(self, ord=None):  # pylint: disable=W0622
        """Compute the matrix norm of the identity operator.

        Valid values of `ord` and the corresponding norm definition
        are those listed under "norm for matrices" in the
        :func:`scico.numpy.linalg.norm` documentation.
        """
        N = self.input_size
        if ord is None or ord == "fro":
            return snp.abs(self._scalar) * snp.sqrt(N)
        elif ord == "nuc":
            return snp.abs(self._scalar) * N
        elif ord in (-snp.inf, -1, -2, 1, 2, snp.inf):
            return snp.abs(self._scalar)
        else:
            raise ValueError(f"Invalid value {ord} for argument 'ord'.")


class Identity(ScaledIdentity):
    """Identity operator."""

    def __init__(
        self, input_shape: Union[Shape, BlockShape], input_dtype: DType = snp.float32, **kwargs: Any
    ):
        """
        Args:
            input_shape: Shape of input array.
            input_dtype: `dtype` of input argument.
        """
        super().__init__(
            scalar=1.0,
            input_shape=input_shape,
            input_dtype=input_dtype,
            **kwargs,
        )

    def _eval(self, x: Union[Array, BlockArray]) -> Union[Array, BlockArray]:
        return x

    def conj(self) -> Identity:
        """Complex conjugate of this :class:`Identity`."""
        return self

    @property
    def gram_op(self) -> Identity:
        """Gram operator of this :class:`Identity`."""
        return self

    def __matmul__(self, other):
        return other

    def __rmatmul__(self, x: Union[Array, BlockArray]) -> Union[Array, BlockArray]:
        return x
