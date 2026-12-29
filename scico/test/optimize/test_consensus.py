import numpy as np

import pytest

import scico.numpy as snp
from scico import functional, linop, loss
from scico.optimize import ADMM, ConsensusADMM
from scico.optimize.admm import (
    GenericConsensusSubproblemSolver,
    LinearConsensusSubproblemSolver,
    LinearSubproblemSolver,
    ProxConsensusSubproblemSolver,
)


class TestMisc:
    def setup_method(self, method):
        np.random.seed(12345)
        n = 4
        self.f_list = [loss.SquaredL2Loss(y=snp.array(np.random.randn(n).astype(np.float32)))]
        self.B_list = [linop.Identity((n,), input_dtype=np.float32)]
        self.rho_list = [1.0]
        self.g = functional.ZeroFunctional()

    def test_length_mismatch(self):
        with pytest.raises(ValueError):
            ConsensusADMM(
                f_list=self.f_list,
                B_list=self.B_list + self.B_list,
                rho_list=self.rho_list,
                g=self.g,
            )
        with pytest.raises(ValueError):
            ConsensusADMM(
                f_list=self.f_list,
                B_list=self.B_list,
                rho_list=self.rho_list + self.rho_list,
                g=self.g,
            )

    def test_default_solver(self):
        cons = ConsensusADMM(
            f_list=self.f_list,
            B_list=self.B_list,
            rho_list=self.rho_list,
            g=self.g,
            maxiter=1,
            itstat_options={"display": False},
        )
        assert isinstance(cons.z_subproblem_solver, GenericConsensusSubproblemSolver)

    def test_linear_solver_type_error(self):
        # g is not a SquaredL2Loss or ZeroFunctional
        with pytest.raises(TypeError):
            ConsensusADMM(
                f_list=self.f_list,
                B_list=self.B_list,
                rho_list=self.rho_list,
                g=functional.L1Norm(),
                maxiter=1,
                z_subproblem_solver=LinearConsensusSubproblemSolver(),
            )

    def test_prox_solver_type_error(self):
        # B is not a ScaledIdentity
        n = self.B_list[0].input_shape[0]
        B_list = [linop.MatrixOperator(np.eye(n, dtype=np.float32))]
        with pytest.raises(TypeError):
            ConsensusADMM(
                f_list=self.f_list,
                B_list=B_list,
                rho_list=self.rho_list,
                g=self.g,
                maxiter=1,
                z_subproblem_solver=ProxConsensusSubproblemSolver(),
            )

    def test_itstat_fields(self):
        cons = ConsensusADMM(
            f_list=self.f_list,
            B_list=self.B_list,
            rho_list=self.rho_list,
            g=self.g,
            maxiter=2,
            itstat_options={"display": False},
            z_subproblem_solver=LinearConsensusSubproblemSolver(),
        )
        cons.solve()
        # Iter, Time, Objective, Prml Rsdl, Dual Rsdl, CG It, CG Res
        assert len(cons.itstat_object.fieldname) == 7


class TestConsensusCrossCheck:
    """Cross-check ConsensusADMM (single block) against ADMM, i.e. the two
    classes should solve the identical problem argmin_{x,z} f(x) + g(z)
    s.t. x = B(z), one via ADMM(A=I, B=-B), the other via
    ConsensusADMM(f_list=[f], B_list=[B])."""

    def setup_method(self, method):
        np.random.seed(12345)
        n = 6
        self.n = n
        Amx = np.eye(n, dtype=np.float32) + 0.1 * np.random.randn(n, n).astype(np.float32)
        self.y = snp.array(np.random.randn(n).astype(np.float32))
        self.A = linop.MatrixOperator(Amx)
        Q, _ = np.linalg.qr(np.random.randn(n, n))
        self.B = linop.MatrixOperator(Q.astype(np.float32))
        self.rho = 1.0

    def test_cross_check(self):
        maxiter = 50
        f = loss.SquaredL2Loss(y=self.y, A=self.A)
        g = functional.ZeroFunctional()

        admm_ref = ADMM(
            f=f,
            g=g,
            rho=self.rho,
            A=linop.Identity((self.n,), input_dtype=np.float32),
            B=-self.B,
            x0=snp.zeros((self.n,), dtype=np.float32),
            z0=snp.zeros((self.n,), dtype=np.float32),
            maxiter=maxiter,
            x_subproblem_solver=LinearSubproblemSolver(cg_kwargs={"tol": 1e-8}),
            itstat_options={"display": False},
        )
        x_ref = admm_ref.solve()

        cons = ConsensusADMM(
            f_list=[f],
            B_list=[self.B],
            rho_list=[self.rho],
            g=g,
            z0=snp.zeros((self.n,), dtype=np.float32),
            maxiter=maxiter,
            z_subproblem_solver=LinearConsensusSubproblemSolver(cg_kwargs={"tol": 1e-8}),
            itstat_options={"display": False},
        )
        cons.solve()

        np.testing.assert_allclose(x_ref, cons.x_list[0], atol=1e-4, rtol=0)
        np.testing.assert_allclose(admm_ref.z, cons.z, atol=1e-4, rtol=0)


class TestGlobalConsensus:
    """Plain (global variable) consensus: B_i = I for every block, so the
    problem reduces to argmin_z sum_i f_i(z) + g(z), solvable in closed
    form for quadratic f_i/g."""

    def setup_method(self, method):
        np.random.seed(12345)
        n = 5
        N = 3
        self.n, self.N = n, N
        A_arrays = [(np.eye(n) + 0.2 * np.random.randn(n, n)).astype(np.float32) for _ in range(N)]
        y_arrays = [np.random.randn(n).astype(np.float32) for _ in range(N)]
        self.A_arrays = A_arrays
        self.y_arrays = y_arrays
        self.f_list = [
            loss.SquaredL2Loss(y=snp.array(y_arrays[i]), A=linop.MatrixOperator(A_arrays[i]))
            for i in range(N)
        ]
        self.B_list = [linop.Identity((n,), input_dtype=np.float32) for _ in range(N)]
        self.rho_list = [1.0] * N

    def closed_form(self, g_mx=None, y_g=None):
        AtA = sum(a.T @ a for a in self.A_arrays)
        Aty = sum(a.T @ y for a, y in zip(self.A_arrays, self.y_arrays))
        if g_mx is not None:
            AtA = AtA + g_mx.T @ g_mx
            Aty = Aty + g_mx.T @ y_g
        return np.linalg.solve(AtA, Aty)

    def test_linear_solver(self):
        g = functional.ZeroFunctional()
        z_true = self.closed_form()
        cons = ConsensusADMM(
            f_list=self.f_list,
            B_list=self.B_list,
            rho_list=self.rho_list,
            g=g,
            z0=snp.zeros((self.n,), dtype=np.float32),
            maxiter=200,
            z_subproblem_solver=LinearConsensusSubproblemSolver(cg_kwargs={"tol": 1e-10}),
            itstat_options={"display": False},
        )
        z = cons.solve()
        np.testing.assert_allclose(z, z_true, atol=1e-4, rtol=0)

    def test_linear_solver_relaxed(self):
        g = functional.ZeroFunctional()
        z_true = self.closed_form()
        cons = ConsensusADMM(
            f_list=self.f_list,
            B_list=self.B_list,
            rho_list=self.rho_list,
            g=g,
            alpha=1.6,
            z0=snp.zeros((self.n,), dtype=np.float32),
            maxiter=200,
            z_subproblem_solver=LinearConsensusSubproblemSolver(cg_kwargs={"tol": 1e-10}),
            itstat_options={"display": False},
        )
        z = cons.solve()
        np.testing.assert_allclose(z, z_true, atol=1e-4, rtol=0)

    def test_generic_solver(self):
        g = functional.ZeroFunctional()
        z_true = self.closed_form()
        cons = ConsensusADMM(
            f_list=self.f_list,
            B_list=self.B_list,
            rho_list=self.rho_list,
            g=g,
            z0=snp.zeros((self.n,), dtype=np.float32),
            maxiter=300,
            z_subproblem_solver=GenericConsensusSubproblemSolver(
                minimize_kwargs={"options": {"maxiter": 200}}
            ),
            itstat_options={"display": False},
        )
        z = cons.solve()
        np.testing.assert_allclose(z, z_true, atol=1e-4, rtol=0)

    def test_prox_solver(self):
        # B_i = Identity is a ScaledIdentity with unit scale.
        g = functional.ZeroFunctional()
        z_true = self.closed_form()
        cons = ConsensusADMM(
            f_list=self.f_list,
            B_list=self.B_list,
            rho_list=self.rho_list,
            g=g,
            z0=snp.zeros((self.n,), dtype=np.float32),
            maxiter=200,
            z_subproblem_solver=ProxConsensusSubproblemSolver(),
            itstat_options={"display": False},
        )
        z = cons.solve()
        np.testing.assert_allclose(z, z_true, atol=1e-4, rtol=0)

    def test_linear_solver_with_g(self):
        np.random.seed(54321)
        y_g = np.random.randn(self.n).astype(np.float32)
        g_op = linop.Identity((self.n,), input_dtype=np.float32)
        g = loss.SquaredL2Loss(y=snp.array(y_g), A=g_op)
        z_true = self.closed_form(g_mx=np.eye(self.n), y_g=y_g)
        cons = ConsensusADMM(
            f_list=self.f_list,
            B_list=self.B_list,
            rho_list=self.rho_list,
            g=g,
            z0=snp.zeros((self.n,), dtype=np.float32),
            maxiter=300,
            z_subproblem_solver=LinearConsensusSubproblemSolver(cg_kwargs={"tol": 1e-10}),
            itstat_options={"display": False},
        )
        z = cons.solve()
        np.testing.assert_allclose(z, z_true, atol=1e-4, rtol=0)


class TestProxConsensusScaled:
    """Consensus with non-unit-scale B_i = ScaledIdentity(s_i), exercising
    ProxConsensusSubproblemSolver's closed-form weighting."""

    def setup_method(self, method):
        np.random.seed(13579)
        n = 5
        N = 3
        self.n, self.N = n, N
        self.s_list = [1.0, 2.0, 0.5]
        A_arrays = [(np.eye(n) + 0.2 * np.random.randn(n, n)).astype(np.float32) for _ in range(N)]
        y_arrays = [np.random.randn(n).astype(np.float32) for _ in range(N)]
        self.A_arrays = A_arrays
        self.y_arrays = y_arrays
        self.f_list = [
            loss.SquaredL2Loss(y=snp.array(y_arrays[i]), A=linop.MatrixOperator(A_arrays[i]))
            for i in range(N)
        ]
        self.B_list = [
            linop.ScaledIdentity(s, input_shape=(n,), input_dtype=np.float32) for s in self.s_list
        ]
        self.rho_list = [1.0] * N

    def closed_form(self):
        AtA = sum((s**2) * a.T @ a for a, s in zip(self.A_arrays, self.s_list))
        Aty = sum(s * a.T @ y for a, y, s in zip(self.A_arrays, self.y_arrays, self.s_list))
        return np.linalg.solve(AtA, Aty)

    def test_prox_solver_scaled(self):
        g = functional.ZeroFunctional()
        z_true = self.closed_form()
        cons = ConsensusADMM(
            f_list=self.f_list,
            B_list=self.B_list,
            rho_list=self.rho_list,
            g=g,
            z0=snp.zeros((self.n,), dtype=np.float32),
            maxiter=200,
            z_subproblem_solver=ProxConsensusSubproblemSolver(),
            itstat_options={"display": False},
        )
        z = cons.solve()
        np.testing.assert_allclose(z, z_true, atol=1e-4, rtol=0)

    def test_prox_solver_matches_linear_solver(self):
        g = functional.ZeroFunctional()
        cons_linear = ConsensusADMM(
            f_list=self.f_list,
            B_list=self.B_list,
            rho_list=self.rho_list,
            g=g,
            z0=snp.zeros((self.n,), dtype=np.float32),
            maxiter=200,
            z_subproblem_solver=LinearConsensusSubproblemSolver(cg_kwargs={"tol": 1e-10}),
            itstat_options={"display": False},
        )
        z_linear = cons_linear.solve()
        cons_prox = ConsensusADMM(
            f_list=self.f_list,
            B_list=self.B_list,
            rho_list=self.rho_list,
            g=g,
            z0=snp.zeros((self.n,), dtype=np.float32),
            maxiter=200,
            z_subproblem_solver=ProxConsensusSubproblemSolver(),
            itstat_options={"display": False},
        )
        z_prox = cons_prox.solve()
        np.testing.assert_allclose(z_prox, z_linear, atol=1e-4, rtol=0)


class TestGeneralFormConsensus:
    """General-form consensus with non-identity, non-square B_i (each
    block operator selects/extracts a different subset of a larger
    shared z)."""

    def test_general_form(self):
        np.random.seed(2468)
        m = 8
        n0, n1 = 3, 5
        y0 = np.random.randn(n0).astype(np.float32)
        y1 = np.random.randn(n1).astype(np.float32)
        B0mx = np.hstack([np.eye(n0), np.zeros((n0, n1))]).astype(np.float32)
        B1mx = np.hstack([np.zeros((n1, n0)), np.eye(n1)]).astype(np.float32)

        f_list = [
            loss.SquaredL2Loss(y=snp.array(y0)),
            loss.SquaredL2Loss(y=snp.array(y1)),
        ]
        B_list = [
            linop.MatrixOperator(B0mx),
            linop.MatrixOperator(B1mx),
        ]
        rho_list = [1.0, 1.0]
        g = functional.ZeroFunctional()

        # Closed form: blocks don't overlap, so z* = concat(y0, y1) exactly.
        z_true = np.concatenate([y0, y1])

        cons = ConsensusADMM(
            f_list=f_list,
            B_list=B_list,
            rho_list=rho_list,
            g=g,
            z0=snp.zeros((m,), dtype=np.float32),
            maxiter=200,
            z_subproblem_solver=LinearConsensusSubproblemSolver(cg_kwargs={"tol": 1e-10}),
            itstat_options={"display": False},
        )
        z = cons.solve()
        np.testing.assert_allclose(z, z_true, atol=1e-4, rtol=0)
