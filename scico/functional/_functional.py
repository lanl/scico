# -*- coding: utf-8 -*-
# Copyright (C) 2020-2026 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""Functional base class."""

# Needed to annotate a class method that returns the encapsulating class;
# see https://www.python.org/dev/peps/pep-0563/
from __future__ import annotations

from typing import Any, List, Optional, Union

import jax

import scico
from scico import numpy as snp
from scico.linop import LinearOperator
from scico.numpy import Array, BlockArray


class Functional:
    r"""Base class for functionals.

    A functional maps an :code:`array-like` to a scalar; abstractly, a
    functional is a mapping from :math:`\mathbb{R}^n` or
    :math:`\mathbb{C}^n` to :math:`\mathbb{R}`.
    """

    #: True if this functional can be evaluated, False otherwise.
    #: This attribute must be overridden and set to True or False in any derived classes.
    has_eval: Optional[bool] = None

    #: True if this functional has the prox method, False otherwise.
    #: This attribute must be overridden and set to True or False in any derived classes.
    has_prox: Optional[bool] = None

    def __init__(self) -> None:
        self._set_grad()

    def _set_grad(self) -> None:
        r"""Construct the gradient of this functional.

        The gradient is wrapped in :func:`jax.jit`. Without it,
        :meth:`grad` re-traces the functional on every call, which
        dominates its cost, typically by one to two orders of
        magnitude.

        A consequence is that attributes of ``self`` on which
        :meth:`__call__` depends are captured as constants when the
        gradient is first evaluated, so any mutation of one of them
        must be followed by a call to this method, or :meth:`grad`
        silently returns a gradient of the functional as it was before
        the mutation. :meth:`.Loss.set_scale` does this.
        """
        self._grad = jax.jit(scico.grad(self.__call__))

    def __str__(self) -> str:
        return f"""{self.__module__}.{self.__class__.__qualname__}"""

    def __repr__(self) -> str:
        return self.__str__() + f"""\n  has_eval: {self.has_eval}\n  has_prox: {self.has_prox}\n"""

    def __mul__(self, other: Union[float, int]) -> ScaledFunctional:
        if snp.util.is_scalar_equiv(other):
            return ScaledFunctional(self, other)
        return NotImplemented

    def __rmul__(self, other: Union[float, int]) -> ScaledFunctional:
        return self.__mul__(other)

    def __add__(self, other: Functional) -> FunctionalSum:
        if isinstance(other, Functional):
            return FunctionalSum(self, other)
        return NotImplemented

    # The Union[Array, BlockArray] annotated on the array arguments of this class
    # and its subclasses is the disjunction over all functionals, not a claim that
    # any one functional accepts both: a given functional is defined on one or the
    # other. Subclasses that are defined on only one therefore narrow the argument
    # type, which is a Liskov violation that mypy reports as [override]. Those
    # reports are suppressed individually, with a comment at each site recording
    # what the class is defined on.
    #
    # Expressing this properly needs Functional to be generic in its array type,
    # with prox typed (ArrayT) -> ArrayT. Because the parameter then appears in both
    # argument and return position it must be invariant, so Functional[Array] is not
    # assignable where Functional[Union[Array, BlockArray]] is expected, and the
    # parameter has to be threaded through Loss and every class that accepts a
    # functional (ADMM, PGM, PDHG, the ProximalADMM variants, ProximalAverage,
    # TVNorm). Those would have to accept Functional[Any] regardless, because an
    # ADMM g_list is routinely heterogeneous in array type: each g_i is applied to
    # C_i(x), and the C_i need not agree. The type parameter would therefore be
    # discarded at the public API boundary, which is where it would have to pay off.
    def __call__(self, x: Union[Array, BlockArray]) -> float:
        r"""Evaluate this functional at point :math:`\mb{x}`.

        Args:
           x: Point at which to evaluate this functional.

        Returns:
           Result of evaluating the functional at `x`.
        """
        # Functionals that can be evaluated should override this method.
        raise NotImplementedError(f"Functional {type(self)} cannot be evaluated.")

    def prox(
        self, v: Union[Array, BlockArray], lam: float = 1.0, **kwargs: Any
    ) -> Union[Array, BlockArray]:
        r"""Scaled proximal operator of functional.

        Evaluate scaled proximal operator of this functional, with
        scaling :math:`\lambda` = `lam` and evaluated at point
        :math:`\mb{v}` = `v`. The scaled proximal operator is defined as

        .. math::
           \prox_{\lambda f}(\mb{v}) = \argmin_{\mb{x}}
           \lambda f(\mb{x}) +
           \frac{1}{2} \norm{\mb{v} - \mb{x}}_2^2\;,

        where :math:`\lambda f(\mb{x})` represents this functional evaluated at
        :math:`\mb{x}` multiplied by :math:`\lambda`.

        Args:
            v: Point at which to evaluate prox function.
            lam: Proximal parameter :math:`\lambda`.
            **kwargs: Additional arguments that may be used by derived
                classes. These include `x0`, an initial guess for the
                minimizer in the definition of :math:`\prox`.

        Returns:
            Result of evaluating the scaled proximal operator at `v`.
        """
        # Functionals that have a prox should override this method.
        raise NotImplementedError(f"Functional {type(self)} does not have a prox.")

    def conj_prox(
        self, v: Union[Array, BlockArray], lam: float = 1.0, **kwargs: Any
    ) -> Union[Array, BlockArray]:
        r"""Scaled proximal operator of convex conjugate of functional.

        Evaluate scaled proximal operator of convex conjugate (Fenchel
        conjugate) of this functional, with scaling
        :math:`\lambda` = `lam`, and evaluated at point
        :math:`\mb{v}` = `v`. Denoting this functional by :math:`f` and
        its convex conjugate by :math:`f^*`, the proximal operator of
        :math:`f^*` is computed as follows by exploiting the extended
        Moreau decomposition (see Sec. 6.6 of :cite:`beck-2017-first`)

        .. math::
           \prox_{\lambda f^*}(\mb{v}) = \mb{v} - \lambda \,
           \prox_{\lambda^{-1} f}(\mb{v / \lambda}) \;.

        Args:
            v: Point at which to evaluate prox function.
            lam: Proximal parameter :math:`\lambda`.
            **kwargs: Additional keyword args, passed directly to
               `self.prox`.

        Returns:
            Result of evaluating the scaled proximal operator at `v`.
        """
        return v - lam * self.prox(v / lam, 1.0 / lam, **kwargs)

    def grad(self, x: Union[Array, BlockArray]) -> Union[Array, BlockArray]:
        r"""Evaluate the gradient of this functional at :math:`\mb{x}`.

        Note that the gradient is compiled on first use, and holds the
        values of the attributes on which it depends at that point.
        Functional attributes are intended to be set on initialization;
        code that nevertheless modifies one after construction must
        reconstruct the gradient, by calling the ``_set_grad`` method,
        for the change to be reflected here.

        Args:
            x: Point at which to evaluate gradient.

        Returns:
            The gradient at `x`.
        """
        g = self._grad(x)
        # If an operator on which this functional depends uses a host
        # callback (e.g. a LinearOperator wrapping a non-JAX external
        # library), its result is committed to a single device, and
        # that placement can leak through jax.jit's automatic sharding
        # of the (jitted) gradient's output even when the callback's
        # result is explicitly re-sharded before being returned, giving
        # a result that matches `x` in value but not in sharding, and
        # that jax may be unable to use in a subsequent sharded
        # computation. Since the gradient of a functional always has
        # the same shape and sharding as the point at which it is
        # evaluated, this is corrected by re-sharding the gradient to
        # match `x`, which is a cheap no-op when `g` is already
        # correctly sharded.
        if isinstance(x, BlockArray):
            return g
        try:
            sharding = x.sharding
        except AttributeError:
            return g
        return jax.device_put(g, device=sharding)


class ScaledFunctional(Functional):
    r"""A functional multiplied by a scalar."""

    def __init__(self, functional: Functional, scale: float):
        self.functional = functional
        self.scale = scale
        self.has_eval = functional.has_eval
        self.has_prox = functional.has_prox
        super().__init__()

    def __repr__(self) -> str:
        return (
            f"""{Functional.__repr__(self)}"""
            f"""  functional: {Functional.__str__(self.functional)}\n"""
            f"""  scale:      {self.scale}\n"""
        )

    def __call__(self, x: Union[Array, BlockArray]) -> float:
        return self.scale * self.functional(x)

    def __mul__(self, other: Union[float, int]) -> ScaledFunctional:
        if snp.util.is_scalar_equiv(other):
            return ScaledFunctional(self.functional, other * self.scale)
        return NotImplemented

    def prox(
        self, v: Union[Array, BlockArray], lam: float = 1.0, **kwargs: Any
    ) -> Union[Array, BlockArray]:
        r"""Evaluate the scaled proximal operator of the scaled functional.

        Note that, by definition, the scaled proximal operator of a
        functional is the proximal operator of the scaled functional. The
        scaled proximal operator of a scaled functional is the scaled
        proximal operator of the unscaled functional with the proximal
        operator scaling consisting of the product of the two scaling
        factors, i.e., for functional :math:`f` and scaling factors
        :math:`\alpha` and :math:`\beta`, the proximal operator with
        scaling parameter :math:`\alpha` of scaled functional
        :math:`\beta f` is the proximal operator with scaling parameter
        :math:`\alpha \beta` of functional :math:`f`,

        .. math::
           \prox_{\alpha (\beta f)}(\mb{v}) =
           \prox_{(\alpha \beta) f}(\mb{v}) \;.


        Args:
            v: Point at which to evaluate prox function.
            lam: Proximal parameter :math:`\lambda`.
            **kwargs: Additional arguments that may be used by derived
                classes. These include `x0`, an initial guess for the
                minimizer in the definition of :math:`\prox`.

        Returns:
            Result of evaluating the scaled proximal operator at `v`.
        """
        return self.functional.prox(v, lam * self.scale, **kwargs)


class SeparableFunctional(Functional):
    r"""A functional that is separable in its arguments.

    A separable functional :math:`f : \mathbb{C}^N \to \mathbb{R}` can
    be written as the sum of functionals :math:`f_i : \mathbb{C}^{N_i}
    \to \mathbb{R}` with :math:`\sum_i N_i = N`. In particular,

    .. math::
       f(\mb{x}) = f(\mb{x}_1, \dots, \mb{x}_N) = f_1(\mb{x}_1) + \dots
       + f_N(\mb{x}_N) \;.

    A :class:`SeparableFunctional` accepts a :class:`.BlockArray` and is
    separable in the block components.
    """

    def __init__(self, functional_list: List[Functional]):
        r"""
        Args:
            functional_list: List of component functionals f_i. This
               functional takes as an input a :class:`.BlockArray` with
               :code:`num_blocks == len(functional_list)`.
        """
        self.functional_list: List[Functional] = functional_list
        self.has_eval: bool = all(fi.has_eval for fi in functional_list)
        self.has_prox: bool = all(fi.has_prox for fi in functional_list)
        super().__init__()

    def __repr__(self) -> str:
        return (
            Functional.__repr__(self)
            + "  components: "
            + ", ".join([str(f) for f in self.functional_list])
            + "\n"
        )

    # A SeparableFunctional is defined only on a BlockArray, as the class docstring
    # states; see the comment on Functional.__call__ or issue #716 for why the narrowing
    # is suppressed rather than expressed in the type system.
    def __call__(self, x: BlockArray) -> float:  # type: ignore[override]
        if len(x.shape) == len(self.functional_list):
            return snp.sum(snp.array([fi(xi) for fi, xi in zip(self.functional_list, x)]))
        raise ValueError(
            f"Number of blocks in x, {len(x.shape)}, and length of functional_list, "
            f"{len(self.functional_list)}, do not match."
        )

    def prox(  # type: ignore[override]  # BlockArray only; see Functional.__call__
        self, v: BlockArray, lam: float = 1.0, **kwargs: Any
    ) -> BlockArray:
        r"""Evaluate proximal operator of the separable functional.

        Evaluate proximal operator of the separable functional (see
        Theorem 6.6 of :cite:`beck-2017-first`).

          .. math::
             \prox_{\lambda f}(\mb{v})
             =
             \begin{bmatrix}
               \prox_{\lambda f_1}(\mb{v}_1) \\ \vdots \\
               \prox_{\lambda f_N}(\mb{v}_N) \\
             \end{bmatrix} \;.

        Args:
            v: Input array :math:`\mb{v}`.
            lam: Proximal parameter :math:`\lambda`.
            **kwargs: Additional arguments that may be used by derived
                classes.

        Returns:
            Result of evaluating the scaled proximal operator at `v`.
        """
        if len(v.shape) == len(self.functional_list):
            return snp.blockarray(
                [fi.prox(vi, lam, **kwargs) for fi, vi in zip(self.functional_list, v)]
            )
        raise ValueError(
            f"Number of blocks in v, {len(v.shape)}, and length of functional_list, "
            f"{len(self.functional_list)}, do not match."
        )


class ComposedFunctional(Functional):
    r"""A functional constructed by composition.

    A functional constructed by composition of a functional with an
    orthogonal linear operator, i.e.

    .. math::
       f(\mb{x}) = g(A \mb{x})

    where :math:`f` is the composed functional, :math:`g` is the
    functional from which it is composed, and :math:`A` is an orthogonal
    linear operator. Note that the resulting :class:`Functional` can only
    be applied (either via evaluation or :meth:`prox` calls) to inputs
    of shape and dtype corresponding to the input specification of the
    linear operator.
    """

    def __init__(self, functional: Functional, linop: LinearOperator):
        r"""
        Args:
            functional: The functional :math:`g` to be composed.
            linop: The linear operator :math:`A` to be composed. Note
              that it is the user's responsibility to confirm that
              the linear operator is orthogonal. If it is not, the
              result of :meth:`prox` will be incorrect.
        """
        self.functional = functional
        self.linop = linop
        self.has_eval = functional.has_eval
        self.has_prox = functional.has_prox
        super().__init__()

    def __repr__(self) -> str:
        return (
            Functional.__repr__(self)
            + f"""  composition of: {self.functional.__str__()} and {self.linop.__str__()}\n"""
        )

    def __call__(self, x: Union[Array, BlockArray]) -> float:
        return self.functional(self.linop(x))

    def prox(
        self, v: Union[Array, BlockArray], lam: float = 1.0, **kwargs: Any
    ) -> Union[Array, BlockArray]:
        r"""Evaluate proximal operator of a composed functional.

        Evaluate proximal operator :math:`f(\mb{x}) = g(A \mb{x})`, where
        :math:`A` is an orthogonal linear operator, via a special case of
        Theorem 6.15 of :cite:`beck-2017-first`

        .. math::
           \prox_{\lambda f}(\mb{v}) = A^T \prox_{\lambda g}(A \mb{v}) \;.

        Examples of orthogonal linear operator in SCICO include
        :class:`.linop.Reshape` and :class:`.linop.Transpose`.

        Args:
            v: Input array :math:`\mb{v}`.
            lam: Proximal parameter :math:`\lambda`.
            **kwargs: Additional arguments that may be used by derived
                classes.

        Returns:
            Result of evaluating the scaled proximal operator at `v`.
        """
        return self.linop.H(self.functional.prox(self.linop(v), lam=lam, **kwargs))


class FunctionalSum(Functional):
    r"""A sum of two functionals."""

    def __init__(self, functional1: Functional, functional2: Functional):
        self.functional1 = functional1
        self.functional2 = functional2
        self.has_eval = functional1.has_eval and functional2.has_eval
        self.has_prox = False
        super().__init__()

    def __repr__(self) -> str:
        return (
            Functional.__repr__(self)
            + f"""  sum of functionals: {Functional.__str__(self.functional1)} and """
            + f"""{Functional.__str__(self.functional2)}\n"""
        )

    def __call__(self, x: Union[Array, BlockArray]) -> float:
        return self.functional1(x) + self.functional2(x)


class ZeroFunctional(Functional):
    r"""Zero functional, :math:`f(\mb{x}) = 0 \in \mbb{R}` for any input."""

    has_eval = True
    has_prox = True

    def __call__(self, x: Union[Array, BlockArray]) -> float:
        return 0.0

    def prox(
        self, v: Union[Array, BlockArray], lam: float = 1.0, **kwargs: Any
    ) -> Union[Array, BlockArray]:
        return v
