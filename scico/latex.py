# -*- coding: utf-8 -*-
# Copyright (C) 2026 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

r"""Mathematical description of functionals, operators, and optimization
problems.

This module builds a mathematical description of the objects a user
assembles from :mod:`scico.functional`, :mod:`scico.loss`,
:mod:`scico.operator`/:mod:`scico.linop`, and :mod:`scico.optimize`,
and renders it as LaTeX.

The description is built in two stages:

- A small, purely semantic *expression tree* (the :class:`Node`
  subclasses defined here, e.g. :class:`Norm`, :class:`Sum`,
  :class:`Problem`) that records *what* an object represents
  mathematically, with no formatting decisions baked in.
- A renderer (:func:`render`) that walks that tree and produces a LaTeX
  string, reusing the macro vocabulary already used throughout SCICO's
  documentation (see :mod:`scico._latex_macros`), in either `inline`
  mode (bare LaTeX, e.g. for a Jupyter ``Math()`` display or for pasting
  into a docstring) or `standalone` mode (the same LaTeX preceded by a
  ``\newcommand`` preamble, so the result is independently compilable).

The leaf symbol used for a given :class:`.Functional`, :class:`.Loss`, or
:class:`.LinearOperator` subclass is looked up in :data:`FUNCTIONAL_BUILDERS`
/ :data:`OPERATOR_BUILDERS` (a small, centrally reviewable registry, walked
via the class's MRO so that an unregistered subclass inherits its parent's
representation). Any instance can override its default via the
`display_name` keyword, which is useful both to disambiguate repeated
instances of the same class appearing in one problem (e.g. two
:class:`.L1Norm` instances in an ADMM `g_list`) and to let a user name
their own :class:`.Operator`/:class:`.LinearOperator` subclasses that have
no registry entry. Unregistered classes otherwise fall back to a generic
named-function/opaque-symbol rendering, so the feature degrades gracefully
for third-party or user-defined classes rather than raising an error.

Composite objects that already keep references to their components as
plain attributes (:class:`.FunctionalSum`, :class:`.ScaledFunctional`,
:class:`.ComposedFunctional`, :class:`.SeparableFunctional`,
:class:`.ComposedLinearOperator`, :class:`.VerticalStack`, ...) are
recognized structurally (by `isinstance`) and recursed into, rather than
being entries in the leaf registry.

A literal zero term (e.g. a :class:`.ZeroFunctional`) is elided from a
sum rather than printed as a cluttering "``0 +``". A scalar coefficient
(a loss/functional `scale`, a :class:`.ProximalAverage` weight, ...)
left at its class's own default (e.g. the `scale` of :math:`0.5` common
to several :class:`.Loss` subclasses) is shown as that plain constant
(rendered as a fraction, e.g. :math:`1/2`, where exact); only a value
*different* from that default is replaced by a symbol (e.g.
:math:`\lambda_1`), so that a user who has customized the problem's
weighting can immediately see which coefficients were customized. A
named operator (e.g. "H" for a :class:`.Convolve`) is likewise just a
symbol, and a variable that decomposes into blocks (e.g.
:class:`.ProximalADMM`'s :math:`\mb{z}`, built from a
:class:`.SeparableFunctional`) is noted as such. All of these are
recorded in a :class:`RenderContext`'s :attr:`~RenderContext.params`/
:attr:`~RenderContext.operators`/:attr:`~RenderContext.blocks` tables,
ending up on :class:`LatexExpr`/:class:`Problem` as a "legend" displayed
below the equation both by ``_repr_latex_`` (the Jupyter rich-display
hook) and by :meth:`~LatexExpr.to_text` (also used by
``print()``/``str()``), which renders readable plain text instead of
LaTeX, for use outside a notebook, e.g. when running an example script
directly from a terminal. :func:`show` picks whichever of these is
appropriate for the context the calling code is actually running in,
so a single call reads correctly both in a notebook and when the same
script is run directly from a terminal.

Example:
    >>> import scico.numpy as snp
    >>> from scico.functional import L1Norm
    >>> from scico.loss import SquaredL2Loss
    >>> from scico.linop import Identity
    >>> from scico.optimize import PGM
    >>> y = snp.zeros(8)
    >>> f = SquaredL2Loss(y=y, scale=0.3)  # a non-default scale
    >>> g = L1Norm()
    >>> solver = PGM(f=f, g=g, L0=1.0, x0=y)
    >>> show(problem(solver))  # doctest: +SKIP
    argmin_𝐱 λ₁ ‖ 𝐲 - 𝐱 ‖₂² + ‖ 𝐱 ‖₁
    where λ₁ = 0.3
"""

from __future__ import annotations

import inspect
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Type, Union

import scico.functional as functional
import scico.linop as linop
import scico.loss as loss
import scico.operator as operator
from scico._latex_macros import expand_macros, latex_newcommands
from scico.numpy import BlockArray

__all__ = [
    "RenderContext",
    "Node",
    "render",
    "functional_node",
    "operator_node",
    "indicator_constraint",
    "LatexExpr",
    "Problem",
    "functional_latex",
    "operator_latex",
    "problem",
]


# ----------------------------------------------------------------------
# Semantic IR
# ----------------------------------------------------------------------


class Node:
    """Base class for nodes in the semantic math-description tree.

    A :class:`Node` records *what* a (sub-)expression represents (a norm,
    a sum, an operator applied to its argument, ...); it carries no
    formatting/layout decisions, which are the responsibility of
    :func:`render`.
    """


@dataclass(frozen=True)
class Sym(Node):
    """A named symbol, e.g. a variable, parameter, function, or operator."""

    #: LaTeX-ready name, e.g. "x", "\\lambda", "g_1". Not escaped further.
    name: str
    #: If ``True``, render in bold (:code:`\\mb{}`), as is conventional
    #: in SCICO's documentation for vectors/arrays.
    vector: bool = False


@dataclass(frozen=True)
class Const(Node):
    """A scalar constant or parameter, rendered verbatim."""

    latex: str


@dataclass(frozen=True)
class Norm(Node):
    """A (possibly weighted, possibly squared) vector/matrix norm."""

    expr: Node
    #: 0, 1, 2, "2,1" (mixed norm), or "*" (nuclear norm).
    order: Union[int, str] = 2
    squared: bool = False
    #: Optional subscript overriding `order` in the rendered norm, used
    #: for a weighted norm, e.g. "W" for :math:`\\norm{\\cdot}_W`.
    subscript: Optional[str] = None


@dataclass(frozen=True)
class FuncApply(Node):
    """Application of a named function to an argument: ``name(arg)``."""

    name: str
    arg: Node


@dataclass(frozen=True)
class MacroApply(Node):
    """Application of a single-argument LaTeX macro to an argument:
    ``\\macro{arg}`` (e.g. the house ``\\abs`` macro)."""

    macro: str
    arg: Node


@dataclass(frozen=True)
class OpApply(Node):
    """Application of a named (linear) operator to an argument via
    juxtaposition: ``name arg`` (no parentheses), as is conventional for
    a matrix/linear operator acting on a vector."""

    name: str
    arg: Node


@dataclass(frozen=True)
class Sum(Node):
    """A sum of an arbitrary number of terms."""

    terms: List[Node]


@dataclass(frozen=True)
class Scale(Node):
    """A scalar coefficient multiplying an expression, by juxtaposition."""

    coeff: Node
    expr: Node


@dataclass(frozen=True)
class Sub(Node):
    """Subtraction: ``a - b``."""

    a: Node
    b: Node


@dataclass(frozen=True)
class Block(Node):
    """A column (or row) of stacked sub-expressions, e.g. for
    :class:`.VerticalStack`."""

    items: List[Node]


@dataclass(frozen=True)
class BlockIndex(Node):
    """The `index`-th (1-based) block of a :class:`.BlockArray`-valued
    expression, e.g. :math:`\\mb{x}_1` or :math:`(H \\mb{x})_1`. Used for
    :class:`.SeparableFunctional` and the block-diagonal stack operators
    (:class:`.DiagonalStack`, :class:`.DiagonalReplicated`), where a
    different operand (a different block of the same argument) is passed
    to each component."""

    expr: Node
    index: int


@dataclass(frozen=True)
class Pow(Node):
    """A power: ``base^exponent`` (e.g. for :math:`\\abs{A \\mb{x}}^2`)."""

    base: Node
    exponent: Union[int, str]


@dataclass(frozen=True)
class Raw(Node):
    """An escape hatch: pre-rendered LaTeX, used for formulas (or
    fallbacks) that do not decompose usefully into the rest of the IR."""

    latex: str


@dataclass(frozen=True)
class Constraint(Node):
    """A constraint on the optimization variable, e.g. ``x \\geq 0``."""

    latex: str


# ----------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------

#: Order value -> the exponent/subscript text used in rendered norm notation.
_NORM_ORDER_TEXT = {0: "0", 1: "1", 2: "2", "2,1": "{2,1}", "*": "*"}


def _needs_braces(node: Node) -> bool:
    """Return ``True`` if `node` must be parenthesized when it appears as
    a factor or operand of another expression (i.e. it is itself a sum or
    difference)."""
    return isinstance(node, (Sum, Sub))


def _render_factor(node: Node, mode: str) -> str:
    text = _render(node, mode)
    if _needs_braces(node):
        return r"\left(" + text + r"\right)"
    return text


def render(node: Node, mode: str = "inline") -> str:
    r"""Render a :class:`Node` (sub-)tree to a LaTeX string.

    Args:
        node: Root of the (sub-)tree to render.
        mode: ``"inline"`` for bare LaTeX using SCICO's documentation
            macros (see :mod:`scico._latex_macros`), suitable for
            embedding in a docstring or any other context where those
            macros are already defined (e.g. SCICO's own Sphinx docs).
            ``"standalone"`` additionally prepends a ``\providecommand``
            preamble defining those macros (a no-op if they are already
            defined, so it is safe to use even where ``"inline"`` would
            also have worked), so the result does not depend on an
            external definition and can be compiled, or rendered by
            MathJax, entirely on its own (e.g. with ``xelatex``, or in a
            Jupyter notebook with no SCICO-specific MathJax
            configuration loaded).

    Returns:
        The rendered LaTeX string.
    """
    if mode not in ("inline", "standalone"):
        raise ValueError(f"Unrecognized rendering mode {mode!r}; must be 'inline' or 'standalone'.")
    body = _render(node, mode)
    if mode == "standalone":
        return latex_newcommands() + "\n" + body
    return body


def _render(node: Node, mode: str) -> str:  # noqa: C901
    # NOTE: every recursive call in this function (and in the other
    # leading-underscore render helpers below) must go through this
    # private `_render`, not the public `render()`, which prepends the
    # standalone-mode preamble; calling `render()` recursively would
    # duplicate that preamble once per nesting level.
    if isinstance(node, Sym):
        return r"\mb{%s}" % node.name if node.vector else node.name
    if isinstance(node, Const):
        return node.latex
    if isinstance(node, Norm):
        inner = _render(node.expr, mode)
        sub = (
            node.subscript
            if node.subscript is not None
            else _NORM_ORDER_TEXT.get(node.order, str(node.order))
        )
        text = r"\norm{%s}_%s" % (inner, sub)
        if node.squared:
            text += "^2"
        return text
    if isinstance(node, FuncApply):
        return r"%s(%s)" % (node.name, _render(node.arg, mode))
    if isinstance(node, MacroApply):
        return r"\%s{%s}" % (node.macro, _render(node.arg, mode))
    if isinstance(node, OpApply):
        # Operator-on-vector juxtaposition conventionally omits the
        # parentheses used for ordinary function application.
        arg = node.arg
        arg_text = _render_factor(arg, mode)
        return r"%s %s" % (node.name, arg_text)
    if isinstance(node, Sum):
        return _render_sum(node.terms, mode)
    if isinstance(node, Scale):
        coeff_text = _render(node.coeff, mode)
        if coeff_text == "1":
            return _render_factor(node.expr, mode)
        return r"%s %s" % (coeff_text, _render_factor(node.expr, mode))
    if isinstance(node, Sub):
        return r"%s - %s" % (_render(node.a, mode), _render_factor(node.b, mode))
    if isinstance(node, Block):
        rows = r" \\ ".join(_render(item, mode) for item in node.items)
        return r"\begin{pmatrix} %s \end{pmatrix}" % rows
    if isinstance(node, Pow):
        return r"%s^{%s}" % (_render_factor(node.base, mode), node.exponent)
    if isinstance(node, BlockIndex):
        # A bare symbol subscripts directly ("x_1"); anything else is
        # parenthesized first to avoid ambiguity ("(H x)_1", not "H x_1"
        # which could misread as "H" times "x_1").
        inner = (
            _render(node.expr, mode)
            if isinstance(node.expr, (Sym, Const))
            else r"\left(" + _render(node.expr, mode) + r"\right)"
        )
        return r"%s_{%d}" % (inner, node.index)
    if isinstance(node, Raw):
        return node.latex
    if isinstance(node, Constraint):
        return node.latex
    if isinstance(node, Problem):
        return _render_problem(node, mode)
    raise TypeError(f"No renderer registered for node type {type(node)}.")  # pragma: no cover


def _is_zero_const(node: Node) -> bool:
    return isinstance(node, Const) and node.latex == "0"


def _render_sum(terms: Sequence[Node], mode: str) -> str:
    # A literal "0" term (e.g. an ADMM `f`/`g` that is a ZeroFunctional)
    # carries no information and only clutters the sum, so it is elided
    # unless it is the only term (an all-zero objective genuinely is 0).
    terms = [term for term in terms if not _is_zero_const(term)] or terms[:1]
    if not terms:
        return "0"
    parts = [_render(terms[0], mode)]
    for term in terms[1:]:
        # A negated scale (negative numeric coefficient) prints as "- c x"
        # rather than "+ -c x".
        if (
            isinstance(term, Scale)
            and isinstance(term.coeff, Const)
            and _is_negative(term.coeff.latex)
        ):
            flipped = Scale(Const(term.coeff.latex[1:]), term.expr)
            parts.append("- " + _render(flipped, mode))
        else:
            parts.append("+ " + _render(term, mode))
    return " ".join(parts)


def _is_negative(latex: str) -> bool:
    return latex.startswith("-")


def _render_problem(p: "Problem", mode: str) -> str:
    if isinstance(p.var, Node):
        var_text = _render(p.var, mode)
    else:
        var_text = ", ".join(_render(v, mode) for v in p.var)
    obj_text = _render(p.objective, mode)
    text = r"\argmin_{%s} \; %s" % (var_text, obj_text)
    if p.constraints:
        cons_text = r", \;".join(_render(c, mode) for c in p.constraints)
        text += r" \;\; \text{subject to} \;\; %s" % cons_text
    return text


# ----------------------------------------------------------------------
# Leaf registries
#
# Each entry maps a class to a callable (obj, arg, ctx) -> Node. Lookup
# walks the MRO of the actual instance's type, so an unregistered
# subclass inherits its nearest registered ancestor's representation
# (e.g. a user subclass of L1Norm renders as an L1 norm unless it
# registers its own entry or sets `display_name`).
# ----------------------------------------------------------------------


class RenderContext:
    """Per-render-call state: assigns stable fallback letters to
    operators that have neither a registry entry nor a `display_name`,
    so that distinct anonymous operators appearing in the same problem
    get distinct symbols; also accumulates the three "legend" tables
    (:attr:`params`, :attr:`operators`, :attr:`blocks`) displayed below
    a rendered equation, so a reader does not have to guess what a
    bare numeric coefficient or a single-letter operator symbol means,
    or that a variable is secretly block-structured."""

    _LETTERS = "ABCDEFGHJKLMNOPQRSTUVWXYZ"  # I is reserved for the identity

    def __init__(self) -> None:
        self._assigned: Dict[int, str] = {}
        self._next = 0
        #: Numeric-parameter symbol (e.g. ``"\\lambda_{1}"``) -> its
        #: value, in first-use order; populated by :meth:`param`/
        #: :meth:`scaled_param`.
        self.params: Dict[str, str] = {}
        self._param_next = 0
        #: Operator symbol (e.g. ``"H"``) -> a short description of the
        #: operator class it stands for, in first-use order; populated
        #: by :meth:`record_operator`.
        self.operators: Dict[str, str] = {}
        #: Bare problem-variable symbol name (e.g. ``"z"``) -> the
        #: number of blocks it decomposes into, in first-use order;
        #: populated by :meth:`note_block`.
        self.blocks: Dict[str, int] = {}

    def opaque_symbol(self, obj: Any) -> str:
        key = id(obj)
        if key not in self._assigned:
            letter = self._LETTERS[self._next % len(self._LETTERS)]
            self._next += 1
            self._assigned[key] = letter
        return self._assigned[key]

    def param(self, value: Any, base: str = r"\lambda") -> "Const":
        """Return a :class:`Const` node for scalar `value`: `value`
        itself, verbatim, if it is the trivial coefficient ``"1"`` (a
        no-op, not worth naming) or ``"-1"`` (so a sum of such terms
        still renders with the usual "``- x``" sign flip (handled by
        ``_render_sum``) rather than "``+ \\lambda x``"), otherwise a
        fresh symbol (e.g. ``\\lambda_{1}``) that stands for it,
        recorded in :attr:`params` for display below the equation."""
        text = value if isinstance(value, str) else _num(value)
        if text in ("1", "-1"):
            return Const(text)
        self._param_next += 1
        symbol = r"%s_{%d}" % (base, self._param_next)
        self.params[symbol] = text
        return Const(symbol)

    def scaled_param(self, value: Any, default: Any, base: str = r"\lambda") -> "Const":
        """Like :meth:`param`, but if `value` equals `default` (e.g. a
        :class:`.Loss` subclass's own natural default `scale`, found
        via :func:`_init_default`), render it as a plain constant
        (``"1/2"`` for 0.5, elided entirely for 1.0, exactly as
        :meth:`param` already does for those two values) rather than a
        symbol, since it is simply what the formula's own docstring
        already assumes, not a value the user chose. Any other value,
        or `default` being ``None`` (meaning no such natural default is
        known, e.g. a :class:`.ScaledFunctional`'s `scale`, which has
        no default at all since it is always given explicitly), is
        symbolized exactly as by :meth:`param`."""
        if default is not None:
            try:
                is_default = bool(value == default)
            except (TypeError, ValueError):
                is_default = False
            if is_default:
                return Const(_frac_num(value))
        return self.param(value, base)

    def record_operator(self, symbol: str, cls: Type) -> None:
        """Record that operator class `cls` was rendered using `symbol`
        (e.g. ``"H"``), for display below the equation. The first class
        recorded under a given `symbol` wins; later calls with the same
        `symbol` (e.g. a second use of the same operator instance) are
        ignored."""
        if symbol not in self.operators:
            self.operators[symbol] = _operator_description(cls)

    def note_block(self, name: str, index: int) -> None:
        """Record that the bare problem-variable symbol `name` (e.g.
        ``"z"``) decomposes into at least `index` blocks (1-based), for
        display below the equation; see :func:`_block_index`."""
        self.blocks[name] = max(self.blocks.get(name, 0), index)


FunctionalBuilder = Any  # Callable[[functional.Functional, Node, RenderContext], Node]
OperatorBuilder = Any  # Callable[[operator.Operator, Node, RenderContext], Node]

FUNCTIONAL_BUILDERS: Dict[Type, FunctionalBuilder] = {
    functional.L0Norm: lambda f, x, ctx: Norm(x, order=0),
    functional.L1Norm: lambda f, x, ctx: Norm(x, order=1),
    functional.SquaredL2Norm: lambda f, x, ctx: Norm(x, order=2, squared=True),
    functional.L2Norm: lambda f, x, ctx: Norm(x, order=2),
    functional.L21Norm: lambda f, x, ctx: Norm(x, order="2,1"),
    functional.NuclearNorm: lambda f, x, ctx: Norm(x, order="*"),
    functional.ZeroFunctional: lambda f, x, ctx: Const("0"),
    functional.NonNegativeIndicator: lambda f, x, ctx: Raw(
        r"\iota_{%s \geq 0}(%s)" % (render(x), render(x))
    ),
    functional.L2BallIndicator: lambda f, x, ctx: Raw(
        r"\iota_{\norm{%s}_2 \leq %s}(%s)" % (render(x), _num(f.radius), render(x))
    ),
    functional.BoxIndicator: lambda f, x, ctx: Raw(
        r"\iota_{%s \leq %s \leq %s}(%s)" % (_num(f.lb), render(x), _num(f.ub), render(x))
    ),
    functional.L1MinusL2Norm: lambda f, x, ctx: Sub(
        Norm(x, order=1), Scale(Const(_num(f.beta)), Norm(x, order=2))
    ),
    # H_delta(x), the docstring's own notation; the `separable` flag only
    # changes how it is computed, not what it means, so (like `circular`
    # on FiniteDifference/TVNorm) it is not reflected symbolically.
    functional.HuberNorm: lambda f, x, ctx: FuncApply(r"H_{%s}" % _num(f.delta), x),
    # TVNorm(norm=g) is, by its own docstring, equivalent to g(D @ x);
    # registering only the base class is enough for AnisotropicTVNorm
    # (g=L1Norm) and IsotropicTVNorm (g=L21Norm) too, via the MRO lookup.
    # `circular`/`axes` are likewise not reflected symbolically.
    functional.TVNorm: lambda f, x, ctx: functional_node(f.norm, OpApply("D", x), ctx),
    # P_C(x) ("projection onto C"), straight from SetDistance's own
    # docstring; there is no name for the set `C` in the code (`proj` is
    # an arbitrary callable), so this is a fixed notation rather than
    # something derived from an attribute.
    functional.SetDistance: lambda f, x, ctx: Norm(Sub(x, FuncApply("P_C", x)), order=2),
    functional.SquaredSetDistance: lambda f, x, ctx: Scale(
        Const("0.5"), Norm(Sub(x, FuncApply("P_C", x)), order=2, squared=True)
    ),
}

#: Indicator leaf classes that, when they appear as a term in an
#: :class:`Optimizer`'s problem description, should be promoted to a
#: :class:`Constraint` on the optimization variable rather than left as
#: an additive term in the objective (the more idiomatic presentation,
#: e.g. ``\argmin_x f(x) \;\; \text{subject to} \;\; x \geq 0`` rather
#: than inlining an indicator/characteristic function).
_INDICATOR_CONSTRAINTS: Dict[Type, Any] = {
    functional.NonNegativeIndicator: lambda f, x: r"%s \geq 0" % render(x),
    functional.L2BallIndicator: lambda f, x: r"\norm{%s}_2 \leq %s" % (render(x), _num(f.radius)),
    functional.BoxIndicator: lambda f, x: r"%s \leq %s \leq %s"
    % (_num(f.lb), render(x), _num(f.ub)),
}

LOSS_BUILDERS: Dict[Type, Any] = {}


def _scaled_identity_scalar(A: "linop.ScaledIdentity") -> Any:
    """Return the single scalar underlying a :class:`.ScaledIdentity`.
    `.diagonal` (the public property; `.scale`/`._scalar` is private) is
    that scalar directly when `A.input_shape` is a plain :class:`Shape`,
    but a :class:`.BlockArray` replicating the same scalar once per
    block when `A.input_shape` is nested/block (e.g. the default `B` of
    a :class:`.ProximalADMM` built from a block-shaped `A`) -- in the
    latter case, any one block is representative."""
    diag = A.diagonal
    if isinstance(diag, BlockArray):
        return diag[0]
    return diag


OPERATOR_BUILDERS: Dict[Type, OperatorBuilder] = {
    linop.ScaledIdentity: lambda A, x, ctx: Scale(ctx.param(_scaled_identity_scalar(A)), x),
    linop.Diagonal: lambda A, x, ctx: OpApply("W", x),
    linop.CircularConvolve: lambda A, x, ctx: OpApply("H", x),
    linop.Convolve: lambda A, x, ctx: OpApply("H", x),
    linop.DFT: lambda A, x, ctx: OpApply("F", x),
    linop.FiniteDifference: lambda A, x, ctx: OpApply("D", x),
    linop.SingleAxisFiniteDifference: lambda A, x, ctx: OpApply("D", x),
    linop.MatrixOperator: lambda A, x, ctx: OpApply("A", x),
}

#: Short, human-readable description of each registered operator leaf
#: class, used to build the "operator legend" displayed below a
#: rendered equation (e.g. "H: convolution"). Looked up via
#: ``_operator_description``, which walks the MRO the same way
#: ``_lookup`` does, so an unregistered subclass of e.g.
#: :class:`.Convolve` inherits its description too. Classes with no
#: entry here (including any third-party/unregistered class reached
#: only via the opaque-letter fallback) fall back to their own class
#: name, which is always meaningful even without a hand-written entry.
OPERATOR_DESCRIPTIONS: Dict[Type, str] = {
    linop.Diagonal: "diagonal operator",
    linop.CircularConvolve: "circular convolution",
    linop.Convolve: "convolution",
    linop.DFT: "discrete Fourier transform",
    linop.FiniteDifference: "finite difference",
    linop.SingleAxisFiniteDifference: "finite difference",
    linop.MatrixOperator: "matrix multiplication",
}


def _operator_description(cls: Type) -> str:
    for klass in cls.__mro__:
        if klass in OPERATOR_DESCRIPTIONS:
            return OPERATOR_DESCRIPTIONS[klass]
    return cls.__name__


def _num(value: Any) -> str:
    """Render a Python scalar as compact LaTeX (e.g. 0.5 not 0.500000,
    1 not 1.0), leaving an already-LaTeX string untouched. A complex
    scalar with a numerically zero imaginary part (e.g. the diagonal of
    a :class:`.ScaledIdentity` built from a complex-dtype ``-Identity``)
    is rendered as its real part, rather than an unreadable "(-1+0j)"."""
    if isinstance(value, str):
        return value
    try:
        cvalue = complex(value)
    except (TypeError, ValueError):
        return str(value)
    if cvalue.imag == 0:
        fvalue = cvalue.real
        if fvalue == int(fvalue):
            return str(int(fvalue))
        return repr(fvalue)
    return repr(cvalue)


def _frac_num(value: Any) -> str:
    """Like :func:`_num`, but render exactly 0.5 as ``"1/2"`` rather
    than ``"0.5"``, used for a :class:`.Loss` subclass's own natural
    default `scale` (see :meth:`RenderContext.scaled_param`) so that a
    "textbook" formula shows the conventional ``1/2 \\norm{...}``
    rather than a decimal."""
    text = _num(value)
    return "1/2" if text == "0.5" else text


def _init_default(cls: Type, param_name: str) -> Any:
    """Return `cls.__init__`'s own default value for parameter
    `param_name` (e.g. a :class:`.Loss` subclass's default `scale`),
    or ``None`` if it has no such parameter, or no default for it
    (including a parameter only ever forwarded on via ``**kwargs``,
    as for :class:`.SVMBIRSquaredL2Loss`, whose own ``__init__`` does
    not name `scale` at all)."""
    try:
        default = inspect.signature(cls.__init__).parameters[param_name].default
    except (KeyError, TypeError, ValueError):
        return None
    return None if default is inspect.Parameter.empty else default


# Tomography/optics operator families each share a single symbol; since
# lookup walks the MRO, registering the common base class is enough for
# its subclasses too (e.g. AngularSpectrumPropagator/FresnelPropagator
# via Propagator), with exceptions registered individually.
import scico.linop.optics as _optics  # noqa: E402
import scico.linop.xray as _xray  # noqa: E402
import scico.linop.xray.abel as _abel  # noqa: E402

OPERATOR_BUILDERS[_xray.XRayTransform2D] = lambda A, x, ctx: OpApply("P", x)
OPERATOR_BUILDERS[_xray.XRayTransform3D] = lambda A, x, ctx: OpApply("P", x)
OPERATOR_BUILDERS[_abel.AbelTransform] = lambda A, x, ctx: OpApply("P", x)
OPERATOR_BUILDERS[_optics.Propagator] = lambda A, x, ctx: OpApply("U", x)
OPERATOR_BUILDERS[_optics.FraunhoferPropagator] = lambda A, x, ctx: OpApply("U", x)

OPERATOR_DESCRIPTIONS[_xray.XRayTransform2D] = "X-ray transform"
OPERATOR_DESCRIPTIONS[_xray.XRayTransform3D] = "X-ray transform"
OPERATOR_DESCRIPTIONS[_abel.AbelTransform] = "Abel transform"
OPERATOR_DESCRIPTIONS[_optics.Propagator] = "optical propagator"
OPERATOR_DESCRIPTIONS[_optics.FraunhoferPropagator] = "Fraunhofer propagator"

# scico.linop.xray.svmbir wraps the optional `svmbir` package (not a
# hard scico dependency, unlike pyabel above) and raises ImportError at
# import time if it is not installed, so this registration is best
# -effort: skipped, rather than failing `import scico.latex`, when
# svmbir is unavailable. The corresponding Loss classes are registered
# alongside the other loss builders, below.
try:
    import scico.linop.xray.svmbir as _svmbir_xray
except ImportError:  # pragma: no cover - exercised only without svmbir installed
    _svmbir_xray = None  # type: ignore[assignment]

if _svmbir_xray is not None:
    OPERATOR_BUILDERS[_svmbir_xray.XRayTransform] = lambda A, x, ctx: OpApply("P", x)
    OPERATOR_DESCRIPTIONS[_svmbir_xray.XRayTransform] = "X-ray transform"


# ----------------------------------------------------------------------
# Tree-walking builders
# ----------------------------------------------------------------------


def _display_name(obj: Any) -> Optional[str]:
    return getattr(obj, "display_name", None)


def _lookup(registry: Dict[Type, Any], obj: Any) -> Optional[Any]:
    for cls in type(obj).__mro__:
        if cls in registry:
            return registry[cls]
    return None


def _block_index(x: Node, index: int, ctx: RenderContext) -> BlockIndex:
    """Build a ``BlockIndex(x, index)`` node, additionally recording in
    `ctx` that the bare problem-variable symbol `x` (if that is what
    `x` is -- a plain :class:`Sym`, rather than some already-composed
    sub-expression, e.g. an operator already applied to it) decomposes
    into at least `index` blocks, for display below the equation; see
    :meth:`RenderContext.note_block`."""
    if isinstance(x, Sym):
        ctx.note_block(x.name, index)
    return BlockIndex(x, index)


def functional_node(
    f: "functional.Functional", x: Node, ctx: Optional[RenderContext] = None
) -> Node:
    """Build the semantic node for functional `f` evaluated at (the
    already-built node for) `x`.

    Composite functionals (:class:`.FunctionalSum`, :class:`.ScaledFunctional`,
    :class:`.ComposedFunctional`, :class:`.SeparableFunctional`,
    :class:`.ProximalAverage`, :class:`.Loss`) are recognized structurally
    and recursed into. Leaf
    classes are looked up (by MRO) in :data:`FUNCTIONAL_BUILDERS` /
    :data:`LOSS_BUILDERS`. An instance's `display_name`, if set, always
    takes priority and collapses the whole (sub-)expression to a single
    named function application, which is also the fallback for any
    unregistered class.
    """
    ctx = ctx or RenderContext()
    name = _display_name(f)
    if name is not None:
        return FuncApply(name, x)

    if isinstance(f, functional.FunctionalSum):
        return Sum(
            [
                functional_node(f.functional1, x, ctx),
                functional_node(f.functional2, x, ctx),
            ]
        )
    if isinstance(f, functional.ScaledFunctional):
        inner = functional_node(f.functional, x, ctx)
        coeff = ctx.param(f.scale)
        if coeff.latex == "1":
            return inner
        return Scale(coeff, inner)
    if isinstance(f, functional.ComposedFunctional):
        return functional_node(f.functional, operator_node(f.linop, x, ctx), ctx)
    if isinstance(f, functional.SeparableFunctional):
        # Each f_i acts on the i-th block of whatever was actually passed
        # as `x` here (usually the bare problem variable, but this must
        # still hold if a SeparableFunctional is itself the inner
        # functional of a ComposedFunctional, i.e. x is already e.g.
        # "H \mb{x}"), not on a fresh, unrelated symbol.
        return Sum(
            [
                functional_node(fi, _block_index(x, i + 1, ctx), ctx)
                for i, fi in enumerate(f.functional_list)
            ]
        )
    if isinstance(f, functional.ProximalAverage):
        # A genuine N-ary weighted sum (sum_i alpha_i * f_i(x)), so this
        # belongs here as a structural case rather than as a static leaf
        # template, the same way FunctionalSum does. The default (equal
        # 1/n weights, used when `alpha_list` is not given explicitly)
        # is treated as "the formula's own convention" exactly like a
        # Loss subclass's default `scale` -- see `scaled_param`.
        default_alpha = 1.0 / len(f.func_list) if f.func_list else None
        terms = []
        for fi, alpha_i in zip(f.func_list, f.alpha_list):
            inner = functional_node(fi, x, ctx)
            coeff = ctx.scaled_param(alpha_i, default_alpha)
            terms.append(inner if coeff.latex == "1" else Scale(coeff, inner))
        return Sum(terms)
    if isinstance(f, loss.Loss):
        return _loss_node(f, x, ctx)

    builder = _lookup(FUNCTIONAL_BUILDERS, f)
    if builder is not None:
        return builder(f, x, ctx)

    return FuncApply(r"\mathrm{%s}" % type(f).__name__, x)


def _loss_node(obj: "loss.Loss", x: Node, ctx: RenderContext) -> Node:
    builder = _lookup(LOSS_BUILDERS, obj)
    if builder is not None:
        return builder(obj, x, ctx)

    if obj.f is not None:
        # Generic case: scale * f(y - A(x)), matching the "residual =
        # measured - predicted" convention used in the Loss subclasses'
        # own docstrings (e.g. SquaredL2Loss).
        residual = Sub(Sym("y", vector=True), operator_node(obj.A, x, ctx))
        inner = functional_node(obj.f, residual, ctx)
        coeff = ctx.scaled_param(obj.scale, _init_default(type(obj), "scale"))
        return inner if coeff.latex == "1" else Scale(coeff, inner)

    return FuncApply(r"\mathrm{%s}" % type(obj).__name__, x)


def _weighted_squared_l2_loss(obj: Any, x: Node, ctx: RenderContext, transform: Any) -> Node:
    """Shared builder for the ``scale * \\norm{y - transform(A(x))}_W^2``
    family: :class:`.SquaredL2Loss` (`transform` = identity),
    :class:`.SquaredL2AbsLoss` (`transform` = :math:`\\abs{\\cdot}`), and
    :class:`.SquaredL2SquaredAbsLoss` (`transform` = :math:`\\abs{\\cdot}^2`).
    """
    Ax = transform(operator_node(obj.A, x, ctx))
    identity_weight = isinstance(obj.W, linop.Identity)
    residual = Sub(Sym("y", vector=True), Ax)
    norm = Norm(residual, order=2, squared=True, subscript=None if identity_weight else "W")
    coeff = ctx.scaled_param(obj.scale, _init_default(type(obj), "scale"))
    return norm if coeff.latex == "1" else Scale(coeff, norm)


def _squared_l2_loss(obj: Any, x: Node, ctx: RenderContext) -> Node:
    return _weighted_squared_l2_loss(obj, x, ctx, lambda node: node)


def _squared_l2_abs_loss(obj: Any, x: Node, ctx: RenderContext) -> Node:
    return _weighted_squared_l2_loss(obj, x, ctx, lambda node: MacroApply("abs", node))


def _squared_l2_squared_abs_loss(obj: Any, x: Node, ctx: RenderContext) -> Node:
    return _weighted_squared_l2_loss(obj, x, ctx, lambda node: Pow(MacroApply("abs", node), 2))


def _poisson_loss(obj: Any, x: Node, ctx: RenderContext) -> Node:
    Ax_latex = render(operator_node(obj.A, x, ctx))
    coeff = ctx.scaled_param(obj.scale, _init_default(type(obj), "scale"))
    body = r"\sum_i \left( [%s]_i - y_i \log\left( [%s]_i \right) + \log(y_i!) \right)" % (
        Ax_latex,
        Ax_latex,
    )
    return Raw(body if coeff.latex == "1" else r"%s \left( %s \right)" % (coeff.latex, body))


LOSS_BUILDERS.update(
    {
        loss.SquaredL2Loss: _squared_l2_loss,
        loss.SquaredL2AbsLoss: _squared_l2_abs_loss,
        loss.SquaredL2SquaredAbsLoss: _squared_l2_squared_abs_loss,
        loss.PoissonLoss: _poisson_loss,
    }
)


def _svmbir_extended_loss(obj: Any, x: Node, ctx: RenderContext) -> Node:
    """Builder for :class:`.SVMBIRExtendedLoss` (and, via MRO,
    :class:`.SVMBIRSquaredL2Loss`, which always has `positivity=False`):
    the same weighted-squared-L2 formula as :class:`.SquaredL2Loss`, with
    an added non-negativity constraint folded in as a summed indicator
    term when `positivity` is set (unlike most of this module's other
    "computation detail" flags, `positivity` changes what the functional
    actually means -- it is infinite outside the non-negative orthant --
    so it must be reflected symbolically, not elided)."""
    quad = _weighted_squared_l2_loss(obj, x, ctx, lambda node: node)
    if getattr(obj, "positivity", False):
        indicator = Raw(r"\iota_{%s \geq 0}(%s)" % (render(x), render(x)))
        return Sum([quad, indicator])
    return quad


if _svmbir_xray is not None:
    LOSS_BUILDERS[_svmbir_xray.SVMBIRExtendedLoss] = _svmbir_extended_loss


def operator_node(A: "operator.Operator", x: Node, ctx: Optional[RenderContext] = None) -> Node:
    """Build the semantic node for operator `A` applied to (the
    already-built node for) `x`.

    See :func:`functional_node` for the general lookup/override rules;
    the same structure applies here, with :class:`.ComposedLinearOperator`
    and the stack operators (:class:`.VerticalStack`, :class:`.DiagonalStack`,
    :class:`.DiagonalReplicated`) recognized structurally. An
    :class:`.Identity` collapses to `x` itself: by convention, "apply the
    identity" is not written explicitly.
    """
    ctx = ctx or RenderContext()
    name = _display_name(A)
    if name is not None:
        return OpApply(name, x)

    if isinstance(A, linop.Identity):
        return x

    # Leaf registry lookup takes priority over the generic structural
    # fallbacks below, since e.g. FiniteDifference is itself built from
    # VerticalStack but should render as the single symbol "D", not as
    # an expanded stack of its per-axis components.
    builder = _lookup(OPERATOR_BUILDERS, A)
    if builder is not None:
        node = builder(A, x, ctx)
        if isinstance(node, OpApply):
            ctx.record_operator(node.name, type(A))
        return node

    if isinstance(A, linop.ComposedLinearOperator):
        return operator_node(A.A, operator_node(A.B, x, ctx), ctx)
    if isinstance(A, operator.VerticalStack):
        # Every component acts on the same argument: H(x) = (A_1 x; A_2 x; ...).
        return Block([operator_node(op_i, x, ctx) for op_i in A.ops])
    if isinstance(A, operator.DiagonalStack):
        # Each component acts on its own block of the argument:
        # H(x) = (A_1 x_1; A_2 x_2; ...), not on the whole of x.
        return Block(
            [operator_node(op_i, _block_index(x, i + 1, ctx), ctx) for i, op_i in enumerate(A.ops)]
        )
    if isinstance(A, operator.DiagonalReplicated):
        # A single operator `A.op` replicated `A.replicates` times, each
        # applied to its own block; unlike DiagonalStack this has no
        # `.ops` list. Truncated with an ellipsis row for large counts,
        # following the convention of VerticalStack's own docstring.
        n = A.replicates
        if n <= 4:
            items = [operator_node(A.op, _block_index(x, i + 1, ctx), ctx) for i in range(n)]
        else:
            items = [
                operator_node(A.op, _block_index(x, 1, ctx), ctx),
                operator_node(A.op, _block_index(x, 2, ctx), ctx),
                Raw(r"\vdots"),
                operator_node(A.op, _block_index(x, n, ctx), ctx),
            ]
        return Block(items)

    symbol = ctx.opaque_symbol(A)
    ctx.record_operator(symbol, type(A))
    return OpApply(symbol, x)


def indicator_constraint(
    f: "functional.Functional", x: Node, ctx: Optional[RenderContext] = None
) -> Optional[Node]:
    """If `f` is a recognized indicator functional (and has no
    `display_name` override), return a :class:`Constraint` node
    describing the feasible set it enforces on `x`; otherwise return
    ``None``, meaning `f` should be treated as an ordinary objective term
    via :func:`functional_node`.

    This lets optimizer integrations (e.g. :class:`.ADMM`, :class:`.PGM`)
    present an indicator term as ``subject to ...`` rather than as an
    opaque additive term, which is the more idiomatic presentation of a
    constrained problem.
    """
    if _display_name(f) is not None:
        return None
    builder = _lookup(_INDICATOR_CONSTRAINTS, f)
    if builder is None:
        return None
    return Constraint(builder(f, x))


# ----------------------------------------------------------------------
# "Legend" formatting: the numeric-parameter and operator tables
# accumulated in a RenderContext (see RenderContext.param/record_operator)
# are rendered as extra lines below the main equation, both in the
# Jupyter/MathJax display and in plain-text terminal output.
# ----------------------------------------------------------------------


def _block_legend_item(name: str, n: int) -> str:
    """Build a LaTeX fragment describing the bare problem-variable symbol
    `name` as decomposing into `n` blocks, e.g. ``"z = (z_{1}, z_{2})"``
    (truncating with ``\\ldots`` beyond 4 blocks), for inclusion in the
    "where" legend line built by :func:`_legend_lines`. Uses plain
    ``\\mathbf{}`` directly, rather than the house ``\\mb`` macro, so
    that (consistent with the other legend entries) this text needs no
    macro expansion."""
    sym = r"\mathbf{%s}" % name
    if n <= 4:
        parts = ", ".join("%s_{%d}" % (sym, i) for i in range(1, n + 1))
    else:
        parts = "%s_{1}, %s_{2}, \\ldots, %s_{%d}" % (sym, sym, sym, n)
    return r"%s = (%s)" % (sym, parts)


def _legend_lines(
    params: Dict[str, str], operators: Dict[str, str], blocks: Dict[str, int]
) -> List[str]:
    """Return 0-2 LaTeX strings describing `params`/`operators`/`blocks`
    (in the form used by ``LatexExpr``/``Problem``'s ``_repr_latex_``):
    a combined "where" line listing both `params` and `blocks` entries
    (omitted if both are empty), followed by an operator-legend line
    (omitted if `operators` is empty)."""
    lines = []
    where_items = [r"%s = %s" % (k, v) for k, v in params.items()]
    where_items += [_block_legend_item(name, n) for name, n in blocks.items()]
    if where_items:
        lines.append(r"\text{where } " + r", \ ".join(where_items))
    if operators:
        lines.append(r", \quad ".join(r"%s: \text{%s}" % (k, v) for k, v in operators.items()))
    return lines


def _repr_latex_body(
    eq_latex: str, params: Dict[str, str], operators: Dict[str, str], blocks: Dict[str, int]
) -> str:
    """Build the full ``text/latex`` string for `eq_latex` (already
    rendered via :func:`render` in ``"inline"`` mode): expands macros
    (see the module-level note on MathJax's ``\\providecommand``
    limitation), renders in *display* style so limits (e.g. the
    ``argmin`` subscript) appear below the operator rather than beside
    it, and appends any `params`/`operators`/`blocks` legend lines below
    the equation, inside the same display, via ``aligned``.
    """
    eq = expand_macros(eq_latex)
    lines = _legend_lines(params, operators, blocks)
    if not lines:
        return "$$" + eq + "$$"
    rows = [r"& " + eq] + [r"& " + line for line in lines]
    return r"$$\begin{aligned}" + r" \\ ".join(rows) + r"\end{aligned}$$"


def _legend_text_lines(
    params: Dict[str, str], operators: Dict[str, str], blocks: Dict[str, int]
) -> List[str]:
    """Plain-text equivalent of :func:`_legend_lines`, for :func:`to_text`."""
    lines = []
    where_items = [_latex_to_text("%s = %s" % (k, v)) for k, v in params.items()]
    where_items += [_latex_to_text(_block_legend_item(name, n)) for name, n in blocks.items()]
    if where_items:
        lines.append("where " + ", ".join(where_items))
    if operators:
        lines.append(", ".join("%s: %s" % (_latex_to_text(k), v) for k, v in operators.items()))
    return lines


# ----------------------------------------------------------------------
# Terminal (plain-text) rendering
#
# `scico.latex` fully controls the LaTeX vocabulary it generates (the
# house macros in `scico._latex_macros`, plus a small, fixed set of
# standard LaTeX commands used directly by `_render`), so a small,
# tailored converter is more reliable here than a general-purpose LaTeX
# parser: it never has to handle arbitrary user LaTeX, only the exact
# constructs this module itself emits.
# ----------------------------------------------------------------------

_BOLD_LETTERS: Dict[str, str] = {
    **{c: chr(0x1D400 + i) for i, c in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ")},
    **{c: chr(0x1D41A + i) for i, c in enumerate("abcdefghijklmnopqrstuvwxyz")},
}
_BLACKBOARD_LETTERS: Dict[str, str] = {
    "C": "\u2102",
    "H": "\u210d",
    "N": "\u2115",
    "P": "\u2119",
    "Q": "\u211a",
    "R": "\u211d",
    "Z": "\u2124",
}
_SUB_DIGITS = str.maketrans(
    "0123456789", "\u2080\u2081\u2082\u2083\u2084\u2085\u2086\u2087\u2088\u2089"
)
_SUP_DIGITS = str.maketrans(
    "0123456789", "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079"
)

#: Lowercase Greek letters used as parameter symbols (currently just
#: the default base used by :meth:`RenderContext.param`), mapped to
#: their Unicode character for plain-text display.
_GREEK_LETTERS: Dict[str, str] = {
    "alpha": "\u03b1",
    "beta": "\u03b2",
    "gamma": "\u03b3",
    "delta": "\u03b4",
    "epsilon": "\u03b5",
    "zeta": "\u03b6",
    "eta": "\u03b7",
    "theta": "\u03b8",
    "lambda": "\u03bb",
    "mu": "\u03bc",
    "nu": "\u03bd",
    "xi": "\u03be",
    "pi": "\u03c0",
    "rho": "\u03c1",
    "sigma": "\u03c3",
    "tau": "\u03c4",
    "phi": "\u03c6",
    "chi": "\u03c7",
    "psi": "\u03c8",
    "omega": "\u03c9",
}


def _bold_text(s: str) -> str:
    return "".join(_BOLD_LETTERS.get(c, c) for c in s)


def _blackboard_text(s: str) -> str:
    return "".join(_BLACKBOARD_LETTERS.get(c, c) for c in s)


def _h0(fn: Any) -> Any:
    fn.nargs = 0
    return fn


def _h1(fn: Any) -> Any:
    fn.nargs = 1
    return fn


#: Single-argument/zero-argument standard LaTeX commands this module's
#: renderer uses directly (i.e. not through `scico._latex_macros`),
#: mapped to a plain-text equivalent; used by :func:`_convert_commands`.
_TEXT_COMMANDS: Dict[str, Any] = {
    "mathbf": _h1(_bold_text),
    "boldsymbol": _h1(_bold_text),
    "mathbb": _h1(_blackboard_text),
    "mathrm": _h1(lambda s: s),
    "mathop": _h1(lambda s: s),
    "text": _h1(lambda s: s),
}


def _convert_commands(text: str, handlers: Dict[str, Any]) -> str:
    """Replace every use of a command in `handlers` with its plain-text
    equivalent (recursively converting the command's own argument
    first, so e.g. ``\\mathop{\\mathrm{argmin}}`` works), passing any
    unrecognized command or character through unchanged."""
    out: List[str] = []
    i = 0
    n = len(text)
    names = sorted(handlers.keys(), key=len, reverse=True)
    while i < n:
        if text[i] == "\\":
            for name in names:
                end = i + 1 + len(name)
                if text[i + 1 : end] == name and not (end < n and text[end].isalpha()):
                    handler = handlers[name]
                    if handler.nargs == 0:
                        out.append(handler())
                        i = end
                        break
                    if end < n and text[end] == "{":
                        depth = 1
                        j = end + 1
                        while j < n and depth > 0:
                            if text[j] == "{":
                                depth += 1
                            elif text[j] == "}":
                                depth -= 1
                            j += 1
                        out.append(handler(_convert_commands(text[end + 1 : j - 1], handlers)))
                        i = j
                        break
            else:
                out.append(text[i])
                i += 1
                continue
            continue
        out.append(text[i])
        i += 1
    return "".join(out)


def _convert_scripts(text: str) -> str:
    """Replace a ``_{digits}``/``_x`` subscript or ``^{digits}``/``^x``
    superscript with its Unicode equivalent where the content is purely
    digits, else with a plain ``_content``/``^content`` fallback."""

    def _sub(m: "re.Match") -> str:
        content = m.group(1) if m.group(1) is not None else m.group(2)
        return content.translate(_SUB_DIGITS) if content.isdigit() else "_" + content

    def _sup(m: "re.Match") -> str:
        content = m.group(1) if m.group(1) is not None else m.group(2)
        return content.translate(_SUP_DIGITS) if content.isdigit() else "^" + content

    text = re.sub(r"_\{([^{}]*)\}|_(\S)", _sub, text)
    text = re.sub(r"\^\{([^{}]*)\}|\^(\S)", _sup, text)
    return text


def _latex_to_text(text: str) -> str:
    """Convert a LaTeX string produced by this module's renderer (after
    :func:`~scico._latex_macros.expand_macros`) to readable plain text,
    for display in a terminal rather than a notebook."""
    text = text.replace(r"\left", "").replace(r"\right", "")
    text = text.replace(r"\lVert", "\u2016").replace(r"\rVert", "\u2016")
    text = text.replace(r"\geq", "\u2265").replace(r"\leq", "\u2264")
    text = text.replace(r"\vdots", "\u22ee").replace(r"\iota", "\u03b9")
    text = text.replace(r"\ldots", "...")
    text = text.replace(r"\begin{pmatrix}", "[").replace(r"\end{pmatrix}", "]")
    text = text.replace(r" \\ ", "; ")
    text = text.replace(r"\sum", "\u03a3").replace(r"\log", "log")
    text = text.replace(r"\;", " ").replace(r"\quad", "  ").replace(r"\,", " ")
    text = text.replace(r"\|", "\u2225")
    text = re.sub(
        r"\\(" + "|".join(_GREEK_LETTERS) + r")(?![a-zA-Z])",
        lambda m: _GREEK_LETTERS[m.group(1)],
        text,
    )
    text = _convert_commands(text, _TEXT_COMMANDS)
    text = _convert_scripts(text)
    # Fallback for any standard LaTeX command not explicitly handled
    # above: show its bare name rather than a raw "\command".
    text = re.sub(r"\\([a-zA-Z]+)", r"\1", text)
    return re.sub(r" +", " ", text).strip()


def _to_text_body(
    eq_latex: str, params: Dict[str, str], operators: Dict[str, str], blocks: Dict[str, int]
) -> str:
    """Render `eq_latex` (as returned by :meth:`LatexExpr.to_latex`/
    :meth:`Problem.to_latex`) plus its `params`/`operators`/`blocks`
    legend as plain, readable text for a terminal, e.g. when an example
    script is run directly rather than as a notebook (where
    ``_repr_latex_`` instead renders typeset math); see
    :meth:`LatexExpr.to_text`/:meth:`Problem.to_text`."""
    lines = [_latex_to_text(expand_macros(eq_latex))]
    lines.extend(_legend_text_lines(params, operators, blocks))
    return "\n".join(lines)


# ----------------------------------------------------------------------
# Public result types
# ----------------------------------------------------------------------


class LatexExpr:
    """A thin, displayable wrapper around a single :class:`Node`,
    returned by :func:`functional_latex`/:func:`operator_latex`.

    `params`/`operators`/`blocks` are the "legend" tables
    (numeric-parameter symbol -> value, operator symbol -> description,
    bare variable name -> block count) accumulated while building
    `node`, displayed below the equation both by ``_repr_latex_`` (the
    Jupyter rich-display hook) and by :meth:`to_text`; see
    :meth:`RenderContext.param`/:meth:`RenderContext.record_operator`/
    :meth:`RenderContext.note_block`.
    """

    def __init__(
        self,
        node: Node,
        params: Optional[Dict[str, str]] = None,
        operators: Optional[Dict[str, str]] = None,
        blocks: Optional[Dict[str, int]] = None,
    ) -> None:
        self.node = node
        self.params = params or {}
        self.operators = operators or {}
        self.blocks = blocks or {}

    def to_latex(self, mode: str = "inline") -> str:
        """Render this expression to a LaTeX string; see :func:`render`
        for the meaning of `mode`. Does not include the `params`/
        `operators`/`blocks` legend; see :meth:`to_text` (or, for the
        Jupyter rich-display form, ``_repr_latex_``)."""
        return render(self.node, mode)

    def to_text(self) -> str:
        """Render as readable plain text (no LaTeX markup), including
        the `params`/`operators`/`blocks` legend. Also used by
        ``__str__`` (hence ``print()``/``str()``)."""
        return _to_text_body(self.to_latex("inline"), self.params, self.operators, self.blocks)

    def _repr_latex_(self) -> str:
        """Jupyter's rich-display hook: the LaTeX form of :meth:`to_text`
        (macro-expanded, display-style, with the `params`/`operators`/
        `blocks` legend below the equation via a LaTeX ``aligned``
        environment)."""
        return _repr_latex_body(self.to_latex("inline"), self.params, self.operators, self.blocks)

    def __str__(self) -> str:
        return self.to_text()

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.to_latex('inline')!r})"


@dataclass(frozen=True)
class Problem(Node):
    """The semantic description of a full optimization problem: an
    ``argmin`` over `var` of `objective`, optionally subject to
    `constraints`.

    `var` is usually a single :class:`Node` (the problem's one variable),
    but may be a sequence of :class:`Node`\\ s for problems with more than
    one block variable (e.g. :class:`.ProximalADMM`'s :math:`\\mb{x}` and
    :math:`\\mb{z}`), rendered as a comma-separated ``argmin`` subscript.

    Returned by :func:`problem`; also usable as an ordinary :class:`Node`
    (e.g. nested in a larger description), but it is the main public
    entry point, so it also carries the display conveniences of
    :class:`LatexExpr`.

    `params`/`operators`/`blocks` are the "legend" tables
    (numeric-parameter symbol -> value, operator symbol -> description,
    bare variable name -> block count) accumulated while building this
    problem's objective/constraints, displayed below the equation both
    by ``_repr_latex_`` (the Jupyter rich-display hook) and by
    :meth:`to_text`; see :meth:`RenderContext.param`/
    :meth:`RenderContext.record_operator`/:meth:`RenderContext.note_block`.
    """

    var: Union[Node, Sequence[Node]]
    objective: Node
    constraints: List[Node] = field(default_factory=list)
    params: Dict[str, str] = field(default_factory=dict)
    operators: Dict[str, str] = field(default_factory=dict)
    blocks: Dict[str, int] = field(default_factory=dict)

    def to_latex(self, mode: str = "inline") -> str:
        """Render this problem to a LaTeX string; see :func:`render` for
        the meaning of `mode`. Does not include the `params`/`operators`/
        `blocks` legend; see :meth:`to_text` (or, for the Jupyter
        rich-display form, ``_repr_latex_``)."""
        return render(self, mode)

    def to_text(self) -> str:
        """Render as readable plain text (no LaTeX markup), including
        the `params`/`operators`/`blocks` legend. Also used by
        ``__str__`` (hence ``print()``/``str()``)."""
        return _to_text_body(self.to_latex("inline"), self.params, self.operators, self.blocks)

    def _repr_latex_(self) -> str:
        """Jupyter's rich-display hook: the LaTeX form of :meth:`to_text`
        (macro-expanded, display-style, with the `params`/`operators`/
        `blocks` legend below the equation via a LaTeX ``aligned``
        environment)."""
        return _repr_latex_body(self.to_latex("inline"), self.params, self.operators, self.blocks)

    def __str__(self) -> str:
        return self.to_text()


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------


def functional_latex(f: "functional.Functional", var: str = "x") -> LatexExpr:
    """Build a displayable LaTeX description of functional `f` evaluated
    at a vector named `var`.

    Args:
        f: The functional to describe.
        var: Name of the variable at which `f` is evaluated (rendered in
            bold, following SCICO's vector convention).

    Returns:
        A :class:`LatexExpr` wrapping the rendered description; use
        :meth:`LatexExpr.to_latex` for the LaTeX string, or display it
        directly in a Jupyter notebook.
    """
    ctx = RenderContext()
    node = functional_node(f, Sym(var, vector=True), ctx)
    return LatexExpr(node, params=ctx.params, operators=ctx.operators, blocks=ctx.blocks)


def operator_latex(A: "operator.Operator", var: str = "x") -> LatexExpr:
    """Build a displayable LaTeX description of operator `A` applied to
    a vector named `var`. See :func:`functional_latex`."""
    ctx = RenderContext()
    node = operator_node(A, Sym(var, vector=True), ctx)
    return LatexExpr(node, params=ctx.params, operators=ctx.operators, blocks=ctx.blocks)


def problem(optimizer: Any) -> Problem:
    """Build the semantic description of the optimization problem solved
    by `optimizer`.

    Args:
        optimizer: An :class:`.ADMM`, :class:`.PGM`, or :class:`.PDHG`
            instance (other :class:`.Optimizer` subclasses are not yet
            supported and raise :class:`NotImplementedError`).

    Returns:
        A :class:`Problem` describing the problem `optimizer` solves, in
        terms of the actual :class:`.Functional`/:class:`.Loss`/
        :class:`.Operator` objects it was constructed with. Use
        :meth:`Problem.to_latex` for the LaTeX string, or display it
        directly in a Jupyter notebook.
    """
    return optimizer._latex_problem()


def _in_notebook() -> bool:
    """Return ``True`` if running under a Jupyter kernel (a live
    notebook, JupyterLab, or a notebook executed programmatically, e.g.
    via ``nbclient``/``nbconvert``, as :mod:`scico`'s own example
    notebooks are), ``False`` otherwise (e.g. a plain
    ``python script.py`` invocation, or a terminal IPython session,
    neither of which can render LaTeX)."""
    try:
        # `get_ipython` is a builtin injected by IPython only when
        # running under it; see https://stackoverflow.com/q/15411967.
        shell = get_ipython().__class__.__name__  # type: ignore[name-defined]  # noqa: F821
    except NameError:
        return False
    return shell == "ZMQInteractiveShell"


def show(expr: Union[LatexExpr, Problem]) -> None:
    """Display `expr` appropriately for the current context: as
    rendered LaTeX (:meth:`~LatexExpr._repr_latex_`) when running under
    a Jupyter kernel, or as plain text (:meth:`~LatexExpr.to_text`)
    otherwise. Intended as the one call an example script needs to show
    a :func:`problem`/:func:`functional_latex`/:func:`operator_latex`
    result correctly both as a notebook and when run directly from a
    terminal, without an explicit ``if``/``else`` in the script itself.

    Args:
        expr: The :class:`LatexExpr`/:class:`Problem` to display, e.g.
            as returned by :func:`problem`.
    """
    if _in_notebook():
        from IPython.display import Latex, display

        display(Latex(expr._repr_latex_()))
    else:
        print(expr.to_text())
