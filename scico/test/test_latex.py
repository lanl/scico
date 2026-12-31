# -*- coding: utf-8 -*-
# Copyright (C) 2026 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""Tests for scico.latex."""

import numpy as np

import pytest

import scico.numpy as snp
from scico import functional, latex, linop, loss
from scico._latex_macros import expand_macros
from scico.function import Function
from scico.optimize import PDHG, PGM, LinearizedADMM
from scico.optimize._common import Optimizer
from scico.optimize._padmm import NonLinearPADMM, ProximalADMM
from scico.optimize.admm import ADMM

# ----------------------------------------------------------------------
# Leaf functionals: compared against the formula given in each class's
# own docstring, so the renderer and the hand-written docs cannot drift
# apart unnoticed.
# ----------------------------------------------------------------------


class TestFunctionalLeaves:
    def test_l0norm(self):
        assert latex.functional_latex(functional.L0Norm()).to_latex() == r"\norm{\mb{x}}_0"

    def test_l1norm(self):
        assert latex.functional_latex(functional.L1Norm()).to_latex() == r"\norm{\mb{x}}_1"

    def test_squaredl2norm(self):
        assert latex.functional_latex(functional.SquaredL2Norm()).to_latex() == r"\norm{\mb{x}}_2^2"

    def test_l2norm(self):
        assert latex.functional_latex(functional.L2Norm()).to_latex() == r"\norm{\mb{x}}_2"

    def test_l21norm(self):
        assert latex.functional_latex(functional.L21Norm()).to_latex() == r"\norm{\mb{x}}_{2,1}"

    def test_nuclearnorm(self):
        assert latex.functional_latex(functional.NuclearNorm()).to_latex() == r"\norm{\mb{x}}_*"

    def test_zerofunctional(self):
        assert latex.functional_latex(functional.ZeroFunctional()).to_latex() == "0"

    def test_nonnegative_indicator_standalone(self):
        text = latex.functional_latex(functional.NonNegativeIndicator()).to_latex()
        assert r"\geq 0" in text

    def test_l2ball_indicator_standalone(self):
        text = latex.functional_latex(functional.L2BallIndicator(radius=2.0)).to_latex()
        assert r"\norm{\mb{x}}_2" in text and "2" in text

    def test_box_indicator_standalone(self):
        text = latex.functional_latex(functional.BoxIndicator(lb=-1.0, ub=1.0)).to_latex()
        assert "-1" in text and r"\leq \mb{x} \leq 1" in text

    def test_l1minusl2norm(self):
        assert (
            latex.functional_latex(functional.L1MinusL2Norm(beta=0.5)).to_latex()
            == r"\norm{\mb{x}}_1 - 0.5 \norm{\mb{x}}_2"
        )

    def test_l1minusl2norm_elides_beta_of_one(self):
        assert (
            latex.functional_latex(functional.L1MinusL2Norm()).to_latex()
            == r"\norm{\mb{x}}_1 - \norm{\mb{x}}_2"
        )

    def test_hubernorm(self):
        assert (
            latex.functional_latex(functional.HuberNorm(delta=2.0)).to_latex() == "H_{2}(\\mb{x})"
        )

    def test_anisotropic_tvnorm(self):
        assert (
            latex.functional_latex(functional.AnisotropicTVNorm()).to_latex()
            == r"\norm{D \mb{x}}_1"
        )

    def test_isotropic_tvnorm(self):
        assert (
            latex.functional_latex(functional.IsotropicTVNorm()).to_latex()
            == r"\norm{D \mb{x}}_{2,1}"
        )

    def test_set_distance(self):
        f = functional.SetDistance(lambda x: snp.clip(x, 0, 1))
        assert latex.functional_latex(f).to_latex() == r"\norm{\mb{x} - P_C(\mb{x})}_2"

    def test_squared_set_distance(self):
        f = functional.SquaredSetDistance(lambda x: snp.clip(x, 0, 1))
        assert latex.functional_latex(f).to_latex() == r"0.5 \norm{\mb{x} - P_C(\mb{x})}_2^2"

    def test_unregistered_functional_falls_back(self):
        class CustomFunctional(functional.Functional):
            has_eval = True
            has_prox = False

            def __call__(self, x):
                return 0.0

        text = latex.functional_latex(CustomFunctional()).to_latex()
        assert text == r"\mathrm{CustomFunctional}(\mb{x})"

    def test_display_name_override(self):
        f = functional.L1Norm()
        f.display_name = "g_1"
        assert latex.functional_latex(f).to_latex() == "g_1(\\mb{x})"


# ----------------------------------------------------------------------
# Composite functionals
# ----------------------------------------------------------------------


class TestFunctionalComposites:
    def test_scaled(self):
        # A non-trivial scalar coefficient is replaced by a symbol
        # (recorded in `.params` for display below the equation), not
        # inlined directly -- see TestLegend for dedicated coverage.
        f = 0.5 * functional.L1Norm()
        expr = latex.functional_latex(f)
        assert expr.to_latex() == r"\lambda_{1} \norm{\mb{x}}_1"
        assert expr.params == {r"\lambda_{1}": "0.5"}

    def test_scaled_by_one_elides_coefficient(self):
        f = 1.0 * functional.L1Norm()
        assert latex.functional_latex(f).to_latex() == r"\norm{\mb{x}}_1"

    def test_sum(self):
        f = functional.L1Norm() + functional.SquaredL2Norm()
        assert latex.functional_latex(f).to_latex() == r"\norm{\mb{x}}_1 + \norm{\mb{x}}_2^2"

    def test_separable(self):
        f = functional.SeparableFunctional([functional.L1Norm(), functional.L2Norm()])
        assert latex.functional_latex(f).to_latex() == r"\norm{\mb{x}_{1}}_1 + \norm{\mb{x}_{2}}_2"

    def test_separable_threads_through_its_actual_argument(self):
        # Regression test: each f_i must act on the i-th block of whatever
        # was actually passed to the SeparableFunctional, not on a fresh,
        # unrelated symbol, even when the SeparableFunctional is nested
        # (here, as the inner functional of a ComposedFunctional).
        sep = functional.SeparableFunctional([functional.L1Norm(), functional.L2Norm()])
        A = linop.CircularConvolve(snp.ones(8) / 8.0, input_shape=(8,))
        f = functional.ComposedFunctional(sep, A)
        assert latex.functional_latex(f).to_latex() == (
            r"\norm{\left(H \mb{x}\right)_{1}}_1 + \norm{\left(H \mb{x}\right)_{2}}_2"
        )

    def test_composed(self):
        A = linop.FiniteDifference(input_shape=(8,), circular=True)
        f = functional.ComposedFunctional(functional.L1Norm(), A)
        assert latex.functional_latex(f).to_latex() == r"\norm{D \mb{x}}_1"

    def test_proximal_average(self):
        f = functional.ProximalAverage(
            [functional.L1Norm(), functional.NonNegativeIndicator()], alpha_list=[0.3, 0.7]
        )
        expr = latex.functional_latex(f)
        assert expr.to_latex() == (
            r"\lambda_{1} \norm{\mb{x}}_1 + \lambda_{2} \iota_{\mb{x} \geq 0}(\mb{x})"
        )
        assert expr.params == {r"\lambda_{1}": "0.3", r"\lambda_{2}": "0.7"}

    def test_proximal_average_default_equal_weights(self):
        # Equal (default) weights for two terms are ProximalAverage's own
        # default (1/n each = 0.5 for two terms), so -- like any other
        # functional/loss scaling left at its class default -- they are
        # shown as the plain constant "1/2", not assigned a symbol.
        f = functional.ProximalAverage([functional.L1Norm(), functional.L2Norm()])
        expr = latex.functional_latex(f)
        assert expr.to_latex() == r"1/2 \norm{\mb{x}}_1 + 1/2 \norm{\mb{x}}_2"
        assert expr.params == {}


# ----------------------------------------------------------------------
# Loss
# ----------------------------------------------------------------------


class TestLoss:
    def setup_method(self):
        self.y = snp.zeros(8)

    def test_generic_loss_with_f(self):
        obj = loss.Loss(y=self.y, f=functional.L1Norm())
        assert latex.functional_latex(obj).to_latex() == r"\norm{\mb{y} - \mb{x}}_1"

    def test_squaredl2loss_unweighted(self):
        # The default scale (0.5) is shown as the plain constant "1/2",
        # not assigned a symbol -- see TestDefaultScaling for dedicated
        # coverage of default-vs-explicit scaling.
        obj = loss.SquaredL2Loss(y=self.y)
        assert latex.functional_latex(obj).to_latex() == r"1/2 \norm{\mb{y} - \mb{x}}_2^2"

    def test_squaredl2loss_weighted(self):
        W = linop.Diagonal(snp.ones(8))
        obj = loss.SquaredL2Loss(y=self.y, W=W)
        assert latex.functional_latex(obj).to_latex() == r"1/2 \norm{\mb{y} - \mb{x}}_W^2"

    def test_squaredl2loss_with_operator(self):
        A = linop.CircularConvolve(snp.ones(8) / 8.0, input_shape=(8,))
        obj = loss.SquaredL2Loss(y=self.y, A=A)
        expr = latex.functional_latex(obj)
        assert expr.to_latex() == r"1/2 \norm{\mb{y} - H \mb{x}}_2^2"
        assert expr.params == {}
        assert expr.operators == {"H": "circular convolution"}

    def test_poissonloss(self):
        obj = loss.PoissonLoss(y=self.y, scale=1.0)
        text = latex.functional_latex(obj).to_latex()
        assert "y_i" in text and r"\log" in text

    def test_squaredl2squaredabsloss(self):
        obj = loss.SquaredL2SquaredAbsLoss(y=self.y)
        assert latex.functional_latex(obj).to_latex() == r"1/2 \norm{\mb{y} - \abs{\mb{x}}^{2}}_2^2"

    def test_squaredl2squaredabsloss_with_operator(self):
        A = linop.CircularConvolve(snp.ones(8) / 8.0, input_shape=(8,))
        obj = loss.SquaredL2SquaredAbsLoss(y=self.y, A=A)
        assert (
            latex.functional_latex(obj).to_latex() == r"1/2 \norm{\mb{y} - \abs{H \mb{x}}^{2}}_2^2"
        )


# ----------------------------------------------------------------------
# Operators
# ----------------------------------------------------------------------


class TestOperators:
    def test_identity_collapses(self):
        A = linop.Identity(input_shape=(8,))
        assert latex.operator_latex(A).to_latex() == r"\mb{x}"

    def test_scaled_identity(self):
        A = linop.ScaledIdentity(2.0, input_shape=(8,))
        expr = latex.operator_latex(A)
        assert expr.to_latex() == r"\lambda_{1} \mb{x}"
        assert expr.params == {r"\lambda_{1}": "2"}

    def test_scaled_identity_complex_dtype_zero_imaginary_part(self):
        # A complex-dtype -Identity (e.g. ProximalADMM's default `B`)
        # has a diagonal like (-1+0j); it should render as "-1", not
        # the unreadable "(-1+0j)".
        A = -linop.Identity(input_shape=(8,), input_dtype=snp.complex64)
        assert latex.operator_latex(A).to_latex() == r"-1 \mb{x}"

    def test_scaled_identity_block_shape(self):
        # A -Identity built over a block input_shape (e.g. ProximalADMM's
        # default `B` when `A.output_shape` is itself block-shaped, as it
        # is for a VerticalStack of operators with differently-shaped
        # outputs) has a BlockArray .diagonal replicating the same
        # scalar once per block; it should still render as a single "-1",
        # not a dump of the BlockArray's repr.
        A = -linop.Identity(input_shape=((8,), (4,)))
        assert latex.operator_latex(A).to_latex() == r"-1 \mb{x}"

    def test_diagonal(self):
        A = linop.Diagonal(snp.ones(8))
        assert latex.operator_latex(A).to_latex() == r"W \mb{x}"

    def test_circular_convolve(self):
        A = linop.CircularConvolve(snp.ones(8) / 8.0, input_shape=(8,))
        assert latex.operator_latex(A).to_latex() == r"H \mb{x}"

    def test_finite_difference(self):
        A = linop.FiniteDifference(input_shape=(8,), circular=True)
        assert latex.operator_latex(A).to_latex() == r"D \mb{x}"

    def test_dft(self):
        A = linop.DFT(input_shape=(8,))
        assert latex.operator_latex(A).to_latex() == r"F \mb{x}"

    def test_matrix_operator(self):
        A = linop.MatrixOperator(np.eye(3, dtype=np.float32))
        assert latex.operator_latex(A).to_latex() == r"A \mb{x}"

    def test_composed_linear_operator(self):
        A = linop.CircularConvolve(snp.ones(8) / 8.0, input_shape=(8,))
        D = linop.SingleAxisFiniteDifference(input_shape=(8,), axis=0, circular=True)
        composed = linop.ComposedLinearOperator(A, D)
        assert latex.operator_latex(composed).to_latex() == r"H D \mb{x}"

    def test_generic_vertical_stack_renders_as_block(self):
        # VerticalStack applies every component to the SAME argument:
        # H(x) = (A_1 x; A_2 x; ...).
        A = linop.CircularConvolve(snp.ones(8) / 8.0, input_shape=(8,))
        D = linop.SingleAxisFiniteDifference(input_shape=(8,), axis=0, circular=True)
        stack = linop.VerticalStack([A, D])
        assert (
            latex.operator_latex(stack).to_latex()
            == r"\begin{pmatrix} H \mb{x} \\ D \mb{x} \end{pmatrix}"
        )

    def test_diagonal_stack_applies_each_op_to_its_own_block(self):
        # Regression test: unlike VerticalStack, DiagonalStack applies
        # each component to its OWN block of the argument:
        # H(x) = (A_1 x_1; A_2 x_2; ...), not to the whole of x.
        A = linop.Identity(input_shape=(8,))
        H = linop.CircularConvolve(snp.ones(8) / 8.0, input_shape=(8,))
        stack = linop.DiagonalStack([A, H])
        assert (
            latex.operator_latex(stack).to_latex()
            == r"\begin{pmatrix} \mb{x}_{1} \\ H \mb{x}_{2} \end{pmatrix}"
        )

    def test_diagonal_replicated(self):
        # Regression test: DiagonalReplicated has no `.ops` list (just a
        # single `.op` and a `.replicates` count), and previously crashed
        # with AttributeError.
        H = linop.CircularConvolve(snp.ones(8) / 8.0, input_shape=(8,))
        replicated = linop.DiagonalReplicated(H, replicates=3)
        assert latex.operator_latex(replicated).to_latex() == (
            r"\begin{pmatrix} H \mb{x}_{1} \\ H \mb{x}_{2} \\ H \mb{x}_{3} \end{pmatrix}"
        )

    def test_diagonal_replicated_truncates_for_large_counts(self):
        H = linop.CircularConvolve(snp.ones(8) / 8.0, input_shape=(8,))
        replicated = linop.DiagonalReplicated(H, replicates=100)
        text = latex.operator_latex(replicated).to_latex()
        assert r"\vdots" in text and "H \\mb{x}_{100}" in text and "H \\mb{x}_{3}" not in text

    def test_unregistered_operator_gets_opaque_letter(self):
        A = linop.LinearOperator(input_shape=(8,), eval_fn=lambda x: x, adj_fn=lambda x: x)
        text = latex.operator_latex(A).to_latex()
        assert text[0].isalpha() and text[0] != "I"

    def test_distinct_unregistered_operators_get_distinct_letters(self):
        ctx = latex.RenderContext()
        A = linop.LinearOperator(input_shape=(8,), eval_fn=lambda x: x, adj_fn=lambda x: x)
        B = linop.LinearOperator(input_shape=(8,), eval_fn=lambda x: x, adj_fn=lambda x: x)
        x = latex.Sym("x", vector=True)
        node_a = latex.operator_node(A, x, ctx)
        node_b = latex.operator_node(B, x, ctx)
        assert node_a.name != node_b.name
        # Re-rendering the same operator in the same context reuses its letter.
        node_a_again = latex.operator_node(A, x, ctx)
        assert node_a.name == node_a_again.name

    def test_display_name_override(self):
        A = linop.CircularConvolve(snp.ones(8) / 8.0, input_shape=(8,))
        A.display_name = "P"
        assert latex.operator_latex(A).to_latex() == r"P \mb{x}"


# ----------------------------------------------------------------------
# Rendering modes
# ----------------------------------------------------------------------


class TestRenderModes:
    def test_inline_mode_has_no_preamble(self):
        text = latex.functional_latex(functional.L1Norm()).to_latex("inline")
        assert "newcommand" not in text

    def test_standalone_mode_has_preamble_and_body(self):
        text = latex.functional_latex(functional.L1Norm()).to_latex("standalone")
        assert text.startswith(r"\providecommand")
        assert r"\norm{\mb{x}}_1" in text

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError):
            latex.functional_latex(functional.L1Norm()).to_latex("bogus")

    def test_repr_latex_wraps_in_dollars_with_macros_expanded(self):
        # _repr_latex_ expands macros into plain LaTeX (rather than
        # using "standalone" mode's \providecommand preamble) because
        # MathJax, as used by Jupyter, does not correctly parse a
        # macro-with-arguments definition. It also renders in display
        # style ("$$...$$", not "$...$"), so limits (e.g. the argmin
        # subscript) appear below the operator rather than beside it.
        expr = latex.functional_latex(functional.L1Norm())
        assert expr._repr_latex_() == "$$" + r"\lVert \mathbf{x} \rVert_1" + "$$"
        assert "providecommand" not in expr._repr_latex_()
        assert r"\mb" not in expr._repr_latex_()

    def test_repr_latex_includes_legend_below_equation(self):
        # When there is a params/operators legend, it is appended below
        # the equation (via a LaTeX `aligned` environment, so it is
        # guaranteed to render on its own line regardless of surrounding
        # HTML), not inlined into the equation itself. A non-default
        # `scale` is used so that this term still produces a `params`
        # entry (see TestDefaultScaling for default-vs-explicit scaling).
        A = linop.CircularConvolve(snp.ones(8) / 8.0, input_shape=(8,))
        obj = loss.SquaredL2Loss(y=snp.zeros(8), A=A, scale=0.7)
        expr = latex.functional_latex(obj)
        text = expr._repr_latex_()
        assert text.startswith(r"$$\begin{aligned}")
        assert text.endswith(r"\end{aligned}$$")
        assert r"\text{where } \lambda_{1} = 0.7" in text
        assert r"H: \text{circular convolution}" in text


class TestShow:
    def test_outside_notebook_prints_text(self, monkeypatch, capsys):
        monkeypatch.setattr(latex, "_in_notebook", lambda: False)
        expr = latex.functional_latex(functional.L1Norm())
        latex.show(expr)
        assert capsys.readouterr().out == expr.to_text() + "\n"

    def test_inside_notebook_displays_latex(self, monkeypatch):
        monkeypatch.setattr(latex, "_in_notebook", lambda: True)
        displayed = []
        ipython_display = pytest.importorskip("IPython.display")
        monkeypatch.setattr(ipython_display, "display", lambda obj: displayed.append(obj.data))
        expr = latex.functional_latex(functional.L1Norm())
        latex.show(expr)
        assert len(displayed) == 1
        assert displayed[0] == expr._repr_latex_()

    def test_not_in_notebook_outside_ipython(self):
        # When not running under IPython at all (as is the case for
        # this test suite itself), `_in_notebook` must return `False`
        # rather than raising.
        assert latex._in_notebook() is False


class TestExpandMacros:
    def test_single_arg_macro(self):
        assert expand_macros(r"\mb{x}") == r"\mathbf{x}"

    def test_zero_arg_macro(self):
        assert expand_macros(r"\argmin_x f(x)") == r"\mathop{\mathrm{argmin}}_x f(x)"

    def test_nested_macro_in_argument(self):
        assert expand_macros(r"\norm{H \mb{x} - \mb{y}}_2") == (
            r"\lVert H \mathbf{x} - \mathbf{y} \rVert_2"
        )

    def test_adjacent_macro_names_not_confused(self):
        # "mb" must not match the leading "mb" of "mbs"/"mbb".
        assert expand_macros(r"\mbs{x} \mbb{R} \mb{y}") == (r"\boldsymbol{x} \mathbb{R} \mathbf{y}")

    def test_unexpanded_text_is_unaffected(self):
        assert expand_macros(r"x + y = 1") == r"x + y = 1"


# ----------------------------------------------------------------------
# Optimizer problem descriptions, compared against each optimizer's own
# docstring formula.
# ----------------------------------------------------------------------


class TestOptimizerProblems:
    def setup_method(self):
        self.y = snp.zeros(8)
        self.f = loss.SquaredL2Loss(y=self.y)
        self.g = functional.L1Norm()

    def test_pgm(self):
        # PGM docstring: argmin_x f(x) + g(x). self.f's default scale
        # (0.5) is shown as the plain constant "1/2", not assigned a
        # symbol.
        solver = PGM(f=self.f, g=self.g, L0=1.0, x0=self.y)
        p = latex.problem(solver)
        assert (
            p.to_latex() == r"\argmin_{\mb{x}} \; 1/2 \norm{\mb{y} - \mb{x}}_2^2 + \norm{\mb{x}}_1"
        )
        assert p.params == {}

    def test_pdhg(self):
        # PDHG docstring: argmin_x f(x) + g(Cx).
        C = linop.FiniteDifference(input_shape=(8,), circular=True)
        solver = PDHG(f=self.f, g=self.g, C=C, tau=1e-2, sigma=1e-2, x0=self.y, z0=snp.zeros((8,)))
        p = latex.problem(solver)
        assert p.to_latex() == (
            r"\argmin_{\mb{x}} \; 1/2 \norm{\mb{y} - \mb{x}}_2^2 + \norm{D \mb{x}}_1"
        )
        assert p.params == {}
        assert p.operators == {"D": "finite difference"}

    def test_admm(self):
        # ADMM docstring: argmin_x f(x) + sum_i g_i(C_i x).
        C_list = [
            linop.Identity(self.y.shape),
            linop.FiniteDifference(input_shape=(8,), circular=True),
        ]
        solver = ADMM(
            f=self.f,
            g_list=[functional.NonNegativeIndicator(), self.g],
            C_list=C_list,
            rho_list=[1.0, 1.0],
        )
        p = latex.problem(solver)
        assert p.to_latex() == (
            r"\argmin_{\mb{x}} \; 1/2 \norm{\mb{y} - \mb{x}}_2^2 + \norm{D \mb{x}}_1 \;\; "
            r"\text{subject to} \;\; \mb{x} \geq 0"
        )
        assert p.operators == {"D": "finite difference"}

    def test_linearized_admm(self):
        # LinearizedADMM docstring: argmin_x f(x) + g(Cx), same form as PDHG.
        C = linop.FiniteDifference(input_shape=(8,), circular=True)
        solver = LinearizedADMM(f=self.f, g=self.g, C=C, mu=1e-2, nu=1e-2, x0=self.y)
        p = latex.problem(solver)
        assert p.to_latex() == (
            r"\argmin_{\mb{x}} \; 1/2 \norm{\mb{y} - \mb{x}}_2^2 + \norm{D \mb{x}}_1"
        )

    def test_proximal_admm(self):
        # ProximalADMM docstring: argmin_x,z f(x) + g(z) s.t. Ax + Bz = c.
        # B defaults to -I (its trivial "-1" scale is not symbolized, so
        # it still renders as the usual "- z" sign flip), c defaults to 0.
        A = linop.Identity(self.y.shape)
        solver = ProximalADMM(f=self.f, g=self.g, A=A, rho=1.0, mu=1e-2, nu=1e-2, x0=self.y)
        p = latex.problem(solver)
        assert p.to_latex() == (
            r"\argmin_{\mb{x}, \mb{z}} \; 1/2 \norm{\mb{y} - \mb{x}}_2^2 + \norm{\mb{z}}_1 "
            r"\;\; \text{subject to} \;\; \mb{x} - \mb{z} = 0"
        )
        assert p.params == {}
        assert p.operators == {}

    def test_proximal_admm_explicit_b_and_c(self):
        # B's non-trivial "2" scale IS symbolized (ScaledIdentity's scale
        # has no "default" concept at all -- it is always explicit -- so
        # it is always symbolized).
        A = linop.Identity(self.y.shape)
        B = linop.ScaledIdentity(2.0, input_shape=self.y.shape)
        c = 3.5
        solver = ProximalADMM(
            f=self.f, g=self.g, A=A, B=B, c=c, rho=1.0, mu=1e-2, nu=1e-2, x0=self.y, z0=self.y
        )
        p = latex.problem(solver)
        assert p.to_latex() == (
            r"\argmin_{\mb{x}, \mb{z}} \; 1/2 \norm{\mb{y} - \mb{x}}_2^2 + \norm{\mb{z}}_1 "
            r"\;\; \text{subject to} \;\; \mb{x} + \lambda_{1} \mb{z} = 3.5"
        )
        assert p.params == {r"\lambda_{1}": "2"}

    def test_proximal_admm_array_c_falls_back_to_symbol(self):
        A = linop.Identity(self.y.shape)
        c = snp.ones(8)
        solver = ProximalADMM(f=self.f, g=self.g, A=A, c=c, rho=1.0, mu=1e-2, nu=1e-2, x0=self.y)
        text = latex.problem(solver).to_latex()
        assert text == (
            r"\argmin_{\mb{x}, \mb{z}} \; 1/2 \norm{\mb{y} - \mb{x}}_2^2 + \norm{\mb{z}}_1 "
            r"\;\; \text{subject to} \;\; \mb{x} - \mb{z} = \mb{c}"
        )

    def test_nonlinear_padmm(self):
        # NonLinearPADMM docstring: argmin_x,z f(x) + g(z) s.t. H(x, z) = 0.
        H = Function(
            input_shapes=(self.y.shape, self.y.shape),
            output_shape=self.y.shape,
            eval_fn=lambda x, z: x - z,
        )
        solver = NonLinearPADMM(
            f=self.f, g=self.g, H=H, rho=1.0, mu=1e-2, nu=1e-2, x0=self.y, z0=self.y
        )
        text = latex.problem(solver).to_latex()
        assert text == (
            r"\argmin_{\mb{x}, \mb{z}} \; 1/2 \norm{\mb{y} - \mb{x}}_2^2 + \norm{\mb{z}}_1 "
            r"\;\; \text{subject to} \;\; H(\mb{x}, \mb{z}) = 0"
        )

    def test_unsupported_optimizer_raises(self):
        solver = Optimizer()
        with pytest.raises(NotImplementedError):
            latex.problem(solver)


# ----------------------------------------------------------------------
# The "legend" (params/operators) accumulated by a RenderContext while
# building an expression, and elision of literal zero terms.
# ----------------------------------------------------------------------


class TestLegend:
    def test_zero_functional_term_elided_from_sum(self):
        # A ZeroFunctional f (e.g. a ProximalADMM problem whose split
        # puts the whole objective in g) contributes a literal "0" node,
        # which must not clutter a sum with a leading "0 +".
        y = snp.zeros(8)
        solver = ProximalADMM(
            f=functional.ZeroFunctional(),
            g=functional.L1Norm(),
            A=linop.Identity(y.shape),
            rho=1.0,
            mu=1e-2,
            nu=1e-2,
            x0=y,
        )
        text = latex.problem(solver).to_latex()
        assert "0 +" not in text
        assert text == (
            r"\argmin_{\mb{x}, \mb{z}} \; \norm{\mb{z}}_1 "
            r"\;\; \text{subject to} \;\; \mb{x} - \mb{z} = 0"
        )

    def test_all_zero_sum_renders_as_zero(self):
        assert latex._render_sum([latex.Const("0"), latex.Const("0")], "inline") == "0"

    def test_trivial_unit_scale_not_symbolized(self):
        f = 1.0 * functional.L1Norm()
        expr = latex.functional_latex(f)
        assert expr.to_latex() == r"\norm{\mb{x}}_1"
        assert expr.params == {}

    def test_trivial_negative_one_scale_not_symbolized(self):
        # So a sum of such terms keeps the usual "- x" sign flip
        # (handled by _render_sum) rather than printing "+ \lambda x".
        A = -linop.Identity(input_shape=(8,))
        expr = latex.operator_latex(A)
        assert expr.to_latex() == r"-1 \mb{x}"
        assert expr.params == {}

    def test_repeated_use_of_same_operator_recorded_once(self):
        H = linop.CircularConvolve(snp.ones(8) / 8.0, input_shape=(8,))
        ctx = latex.RenderContext()
        x = latex.Sym("x", vector=True)
        # H composed with itself uses the "H" symbol twice; it must
        # still appear only once in the legend.
        latex.operator_node(linop.ComposedLinearOperator(H, H), x, ctx)
        assert ctx.operators == {"H": "circular convolution"}

    def test_unregistered_operator_legend_uses_class_name(self):
        A = linop.LinearOperator(input_shape=(8,), eval_fn=lambda x: x, adj_fn=lambda x: x)
        expr = latex.operator_latex(A)
        (symbol,) = expr.operators
        assert expr.operators[symbol] == "LinearOperator"


# ----------------------------------------------------------------------
# Default-vs-explicit scaling: a loss/functional `scale` (or a
# ProximalAverage weight) left at its class's own default is shown as a
# plain constant, not assigned a symbol; only a value different from
# that default is symbolized.
# ----------------------------------------------------------------------


class TestDefaultScaling:
    def test_frac_num_renders_half_as_fraction(self):
        assert latex._frac_num(0.5) == "1/2"
        assert latex._frac_num(0.25) == "0.25"

    def test_init_default_finds_class_own_default(self):
        assert latex._init_default(loss.SquaredL2Loss, "scale") == 0.5

    def test_init_default_returns_none_when_param_absent(self):
        # SVMBIRSquaredL2Loss forwards `scale` only via **kwargs, so it
        # has no literal `scale` parameter in its own __init__ signature.
        assert latex._init_default(SVMBIRSquaredL2Loss, "scale") is None

    def test_default_scale_shown_as_constant(self):
        obj = loss.SquaredL2Loss(y=snp.zeros(8))
        expr = latex.functional_latex(obj)
        assert expr.params == {}
        assert expr.to_latex() == r"1/2 \norm{\mb{y} - \mb{x}}_2^2"

    def test_non_default_scale_is_symbolized(self):
        obj = loss.SquaredL2Loss(y=snp.zeros(8), scale=0.3)
        expr = latex.functional_latex(obj)
        assert expr.params == {r"\lambda_{1}": "0.3"}
        assert expr.to_latex() == r"\lambda_{1} \norm{\mb{y} - \mb{x}}_2^2"

    def test_poisson_loss_default_scale_shown_as_constant(self):
        obj = loss.PoissonLoss(y=snp.zeros(8))
        assert latex.functional_latex(obj).params == {}

    def test_poisson_loss_non_default_scale_is_symbolized(self):
        obj = loss.PoissonLoss(y=snp.zeros(8), scale=0.3)
        assert latex.functional_latex(obj).params == {r"\lambda_{1}": "0.3"}

    def test_proximal_average_unequal_weights_are_symbolized(self):
        # Unequal weights (necessarily different from the equal-weight
        # default for two terms, 0.5 each) are symbolized; see
        # test_proximal_average_default_equal_weights above for the
        # contrasting default case.
        f = functional.ProximalAverage(
            [functional.L1Norm(), functional.L2Norm()], alpha_list=[0.3, 0.7]
        )
        expr = latex.functional_latex(f)
        assert expr.params == {r"\lambda_{1}": "0.3", r"\lambda_{2}": "0.7"}


# ----------------------------------------------------------------------
# Block-variable legend: a bare problem-variable symbol (e.g. ProximalADMM's
# "z") that decomposes into blocks (via a SeparableFunctional or a
# block-diagonal stack operator) is noted as such in the "where" legend.
# ----------------------------------------------------------------------


class TestBlockLegend:
    def test_block_legend_item_lists_blocks(self):
        assert latex._block_legend_item("z", 2) == r"\mathbf{z} = (\mathbf{z}_{1}, \mathbf{z}_{2})"

    def test_block_legend_item_truncates_beyond_four(self):
        assert latex._block_legend_item("z", 6) == (
            r"\mathbf{z} = (\mathbf{z}_{1}, \mathbf{z}_{2}, \ldots, \mathbf{z}_{6})"
        )

    def test_separable_functional_records_block_count(self):
        f = functional.SeparableFunctional([functional.L1Norm(), functional.L2Norm()])
        expr = latex.functional_latex(f, var="z")
        assert expr.blocks == {"z": 2}

    def test_diagonal_stack_records_block_count(self):
        A = linop.Identity(input_shape=(8,))
        H = linop.CircularConvolve(snp.ones(8) / 8.0, input_shape=(8,))
        stack = linop.DiagonalStack([A, H])
        expr = latex.operator_latex(stack, var="z")
        assert expr.blocks == {"z": 2}

    def test_diagonal_replicated_records_true_block_count_even_when_truncated(self):
        H = linop.CircularConvolve(snp.ones(8) / 8.0, input_shape=(8,))
        replicated = linop.DiagonalReplicated(H, replicates=100)
        expr = latex.operator_latex(replicated, var="z")
        assert expr.blocks == {"z": 100}

    def test_nested_separable_does_not_record_bare_variable(self):
        # Regression test, mirroring
        # test_separable_threads_through_its_actual_argument: when the
        # SeparableFunctional acts on an already-transformed argument
        # (here, via ComposedFunctional), there is no single bare
        # problem-variable symbol to describe as block-structured, so no
        # block-legend entry is recorded.
        sep = functional.SeparableFunctional([functional.L1Norm(), functional.L2Norm()])
        A = linop.CircularConvolve(snp.ones(8) / 8.0, input_shape=(8,))
        f = functional.ComposedFunctional(sep, A)
        assert latex.functional_latex(f).blocks == {}

    def test_proximal_admm_problem_includes_block_legend(self):
        # Mirrors the deconv_tv_padmm example: g is a SeparableFunctional
        # over the "z" block variable, whose two blocks should show up
        # in the "where" legend, both in LaTeX and in plain text.
        y = snp.zeros(8)
        A = linop.CircularConvolve(snp.ones(8) / 8.0, input_shape=(8,))
        g0 = loss.SquaredL2Loss(y=y)
        g1 = 2.0e-2 * functional.L21Norm()
        g = functional.SeparableFunctional((g0, g1))
        D = linop.FiniteDifference(input_shape=(8,), circular=True)
        stacked = linop.VerticalStack((A, D))
        solver = ProximalADMM(
            f=functional.ZeroFunctional(), g=g, A=stacked, rho=1.0, mu=1e-2, nu=1e-2, x0=y
        )
        p = latex.problem(solver)
        assert p.blocks == {"z": 2}
        assert r"\mathbf{z} = (\mathbf{z}_{1}, \mathbf{z}_{2})" in p._repr_latex_()
        assert "\U0001d433 = (\U0001d433\u2081, \U0001d433\u2082)" in p.to_text()  # "𝐳 = (𝐳₁, 𝐳₂)"


# ----------------------------------------------------------------------
# Plain-text (terminal) rendering.
# ----------------------------------------------------------------------


class TestToText:
    def test_basic_expression(self):
        expr = latex.functional_latex(functional.L1Norm())
        assert expr.to_text() == "\u2016 \U0001d431 \u2016\u2081"  # "‖ 𝐱 ‖₁"

    def test_includes_legend(self):
        # A non-default `scale` is used so that this term still produces
        # a `params` entry (see TestDefaultScaling).
        A = linop.CircularConvolve(snp.ones(8) / 8.0, input_shape=(8,))
        obj = loss.SquaredL2Loss(y=snp.zeros(8), A=A, scale=0.7)
        text = latex.functional_latex(obj).to_text()
        lines = text.split("\n")
        assert len(lines) == 3
        assert lines[1] == "where \u03bb\u2081 = 0.7"  # "where λ₁ = 0.7"
        assert lines[2] == "H: circular convolution"

    def test_str_matches_to_text(self):
        expr = latex.functional_latex(functional.L1Norm())
        assert str(expr) == expr.to_text()

    def test_no_stray_backslash_or_braces(self):
        # Every construct scico.latex itself emits should be converted;
        # a leftover "\" or brace would indicate a gap in _latex_to_text.
        f = functional.TVNorm(functional.L21Norm())
        text = latex.functional_latex(f).to_text()
        assert "\\" not in text
        assert "{" not in text and "}" not in text


# ----------------------------------------------------------------------
# SVMBIR leaves: svmbir is an optional dependency (unlike pyabel), so
# scico.linop.xray.svmbir may not be importable; these tests are skipped
# in that case, matching scico.latex's own defensive import.
# ----------------------------------------------------------------------

svmbir = pytest.importorskip("svmbir")
from scico.linop.xray.svmbir import (  # noqa: E402
    SVMBIRExtendedLoss,
    SVMBIRSquaredL2Loss,
    XRayTransform,
)


class TestSVMBIR:
    def setup_method(self):
        self.input_shape = (8, 8)
        self.angles = snp.linspace(0, snp.pi, 4, dtype=snp.float32)
        self.A = XRayTransform(self.input_shape, self.angles, 8)
        self.y = snp.zeros(self.A.output_shape, dtype=snp.float32)

    def test_xray_transform(self):
        assert latex.operator_latex(self.A).to_latex() == r"P \mb{x}"

    def test_svmbir_extended_loss(self):
        # SVMBIRExtendedLoss's own default scale (0.5) is shown as the
        # plain constant "1/2", not assigned a symbol.
        f = SVMBIRExtendedLoss(y=self.y, A=self.A, positivity=False)
        text = latex.functional_latex(f).to_latex()
        assert text == r"1/2 \norm{\mb{y} - P \mb{x}}_2^2"

    def test_svmbir_extended_loss_positivity(self):
        f = SVMBIRExtendedLoss(y=self.y, A=self.A, positivity=True)
        text = latex.functional_latex(f).to_latex()
        assert text == r"1/2 \norm{\mb{y} - P \mb{x}}_2^2 + \iota_{\mb{x} \geq 0}(\mb{x})"

    def test_svmbir_squared_l2_loss(self):
        # SVMBIRSquaredL2Loss always forces positivity=False, so it renders
        # identically to the plain weighted-squared-L2 formula. Its own
        # __init__ forwards `scale` only via **kwargs (no literal `scale`
        # parameter in its own signature), so its default cannot be
        # introspected and it is always symbolized -- unlike
        # SVMBIRExtendedLoss above.
        f = SVMBIRSquaredL2Loss(y=self.y, A=self.A)
        text = latex.functional_latex(f).to_latex()
        assert text == r"\lambda_{1} \norm{\mb{y} - P \mb{x}}_2^2"
