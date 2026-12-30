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
        # Equal (default) weights for two terms are 0.5 each, not 1, so
        # they are NOT elided -- only an exact weight of 1 is. Each
        # occurrence gets its own symbol, even though the values happen
        # to coincide (they may not, in general, e.g. unequal weights).
        f = functional.ProximalAverage([functional.L1Norm(), functional.L2Norm()])
        expr = latex.functional_latex(f)
        assert expr.to_latex() == r"\lambda_{1} \norm{\mb{x}}_1 + \lambda_{2} \norm{\mb{x}}_2"
        assert expr.params == {r"\lambda_{1}": "0.5", r"\lambda_{2}": "0.5"}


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
        obj = loss.SquaredL2Loss(y=self.y)
        assert latex.functional_latex(obj).to_latex() == r"\lambda_{1} \norm{\mb{y} - \mb{x}}_2^2"

    def test_squaredl2loss_weighted(self):
        W = linop.Diagonal(snp.ones(8))
        obj = loss.SquaredL2Loss(y=self.y, W=W)
        assert latex.functional_latex(obj).to_latex() == r"\lambda_{1} \norm{\mb{y} - \mb{x}}_W^2"

    def test_squaredl2loss_with_operator(self):
        A = linop.CircularConvolve(snp.ones(8) / 8.0, input_shape=(8,))
        obj = loss.SquaredL2Loss(y=self.y, A=A)
        expr = latex.functional_latex(obj)
        assert expr.to_latex() == r"\lambda_{1} \norm{\mb{y} - H \mb{x}}_2^2"
        assert expr.operators == {"H": "circular convolution"}

    def test_poissonloss(self):
        obj = loss.PoissonLoss(y=self.y, scale=1.0)
        text = latex.functional_latex(obj).to_latex()
        assert "y_i" in text and r"\log" in text

    def test_squaredl2squaredabsloss(self):
        obj = loss.SquaredL2SquaredAbsLoss(y=self.y)
        assert (
            latex.functional_latex(obj).to_latex()
            == r"\lambda_{1} \norm{\mb{y} - \abs{\mb{x}}^{2}}_2^2"
        )

    def test_squaredl2squaredabsloss_with_operator(self):
        A = linop.CircularConvolve(snp.ones(8) / 8.0, input_shape=(8,))
        obj = loss.SquaredL2SquaredAbsLoss(y=self.y, A=A)
        assert (
            latex.functional_latex(obj).to_latex()
            == r"\lambda_{1} \norm{\mb{y} - \abs{H \mb{x}}^{2}}_2^2"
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
        # HTML), not inlined into the equation itself.
        A = linop.CircularConvolve(snp.ones(8) / 8.0, input_shape=(8,))
        obj = loss.SquaredL2Loss(y=snp.zeros(8), A=A)
        expr = latex.functional_latex(obj)
        text = expr._repr_latex_()
        assert text.startswith(r"$$\begin{aligned}")
        assert text.endswith(r"\end{aligned}$$")
        assert r"\text{where } \lambda_{1} = 0.5" in text
        assert r"H: \text{circular convolution}" in text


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
        # PGM docstring: argmin_x f(x) + g(x).
        solver = PGM(f=self.f, g=self.g, L0=1.0, x0=self.y)
        p = latex.problem(solver)
        assert (
            p.to_latex()
            == r"\argmin_{\mb{x}} \; \lambda_{1} \norm{\mb{y} - \mb{x}}_2^2 + \norm{\mb{x}}_1"
        )
        assert p.params == {r"\lambda_{1}": "0.5"}

    def test_pdhg(self):
        # PDHG docstring: argmin_x f(x) + g(Cx).
        C = linop.FiniteDifference(input_shape=(8,), circular=True)
        solver = PDHG(f=self.f, g=self.g, C=C, tau=1e-2, sigma=1e-2, x0=self.y, z0=snp.zeros((8,)))
        p = latex.problem(solver)
        assert p.to_latex() == (
            r"\argmin_{\mb{x}} \; \lambda_{1} \norm{\mb{y} - \mb{x}}_2^2 + \norm{D \mb{x}}_1"
        )
        assert p.params == {r"\lambda_{1}": "0.5"}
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
            r"\argmin_{\mb{x}} \; \lambda_{1} \norm{\mb{y} - \mb{x}}_2^2 + \norm{D \mb{x}}_1 \;\; "
            r"\text{subject to} \;\; \mb{x} \geq 0"
        )
        assert p.operators == {"D": "finite difference"}

    def test_linearized_admm(self):
        # LinearizedADMM docstring: argmin_x f(x) + g(Cx), same form as PDHG.
        C = linop.FiniteDifference(input_shape=(8,), circular=True)
        solver = LinearizedADMM(f=self.f, g=self.g, C=C, mu=1e-2, nu=1e-2, x0=self.y)
        p = latex.problem(solver)
        assert p.to_latex() == (
            r"\argmin_{\mb{x}} \; \lambda_{1} \norm{\mb{y} - \mb{x}}_2^2 + \norm{D \mb{x}}_1"
        )

    def test_proximal_admm(self):
        # ProximalADMM docstring: argmin_x,z f(x) + g(z) s.t. Ax + Bz = c.
        # B defaults to -I (its trivial "-1" scale is not symbolized, so
        # it still renders as the usual "- z" sign flip), c defaults to 0.
        A = linop.Identity(self.y.shape)
        solver = ProximalADMM(f=self.f, g=self.g, A=A, rho=1.0, mu=1e-2, nu=1e-2, x0=self.y)
        p = latex.problem(solver)
        assert p.to_latex() == (
            r"\argmin_{\mb{x}, \mb{z}} \; \lambda_{1} \norm{\mb{y} - \mb{x}}_2^2 + \norm{\mb{z}}_1 "
            r"\;\; \text{subject to} \;\; \mb{x} - \mb{z} = 0"
        )
        assert p.params == {r"\lambda_{1}": "0.5"}
        assert p.operators == {}

    def test_proximal_admm_explicit_b_and_c(self):
        # B's non-trivial "2" scale IS symbolized, as a second parameter.
        A = linop.Identity(self.y.shape)
        B = linop.ScaledIdentity(2.0, input_shape=self.y.shape)
        c = 3.5
        solver = ProximalADMM(
            f=self.f, g=self.g, A=A, B=B, c=c, rho=1.0, mu=1e-2, nu=1e-2, x0=self.y, z0=self.y
        )
        p = latex.problem(solver)
        assert p.to_latex() == (
            r"\argmin_{\mb{x}, \mb{z}} \; \lambda_{1} \norm{\mb{y} - \mb{x}}_2^2 + \norm{\mb{z}}_1 "
            r"\;\; \text{subject to} \;\; \mb{x} + \lambda_{2} \mb{z} = 3.5"
        )
        assert p.params == {r"\lambda_{1}": "0.5", r"\lambda_{2}": "2"}

    def test_proximal_admm_array_c_falls_back_to_symbol(self):
        A = linop.Identity(self.y.shape)
        c = snp.ones(8)
        solver = ProximalADMM(f=self.f, g=self.g, A=A, c=c, rho=1.0, mu=1e-2, nu=1e-2, x0=self.y)
        text = latex.problem(solver).to_latex()
        assert text == (
            r"\argmin_{\mb{x}, \mb{z}} \; \lambda_{1} \norm{\mb{y} - \mb{x}}_2^2 + \norm{\mb{z}}_1 "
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
            r"\argmin_{\mb{x}, \mb{z}} \; \lambda_{1} \norm{\mb{y} - \mb{x}}_2^2 + \norm{\mb{z}}_1 "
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
# Plain-text (terminal) rendering.
# ----------------------------------------------------------------------


class TestToText:
    def test_basic_expression(self):
        expr = latex.functional_latex(functional.L1Norm())
        assert expr.to_text() == "\u2016 \U0001d431 \u2016\u2081"  # "‖ 𝐱 ‖₁"

    def test_includes_legend(self):
        A = linop.CircularConvolve(snp.ones(8) / 8.0, input_shape=(8,))
        obj = loss.SquaredL2Loss(y=snp.zeros(8), A=A)
        text = latex.functional_latex(obj).to_text()
        lines = text.split("\n")
        assert len(lines) == 3
        assert lines[1] == "where \u03bb\u2081 = 0.5"  # "where λ₁ = 0.5"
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
        f = SVMBIRExtendedLoss(y=self.y, A=self.A, positivity=False)
        text = latex.functional_latex(f).to_latex()
        assert text == r"\lambda_{1} \norm{\mb{y} - P \mb{x}}_2^2"

    def test_svmbir_extended_loss_positivity(self):
        f = SVMBIRExtendedLoss(y=self.y, A=self.A, positivity=True)
        text = latex.functional_latex(f).to_latex()
        assert text == r"\lambda_{1} \norm{\mb{y} - P \mb{x}}_2^2 + \iota_{\mb{x} \geq 0}(\mb{x})"

    def test_svmbir_squared_l2_loss(self):
        # SVMBIRSquaredL2Loss always forces positivity=False, so it renders
        # identically to the plain weighted-squared-L2 formula.
        f = SVMBIRSquaredL2Loss(y=self.y, A=self.A)
        text = latex.functional_latex(f).to_latex()
        assert text == r"\lambda_{1} \norm{\mb{y} - P \mb{x}}_2^2"
