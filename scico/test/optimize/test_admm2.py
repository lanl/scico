import numpy as np

import pytest

import scico.numpy as snp
from scico import functional, linop, loss, metric, random
from scico.linop._circconv3d import have_jaxdecomp
from scico.optimize import ADMM, MultiBlockADMM
from scico.optimize.admm import (
    CircularConvolve3DSolver,
    CircularConvolveSolver,
    GenericSubproblemSolver,
    LinearMultiBlockSubproblemSolver,
    LinearSubproblemSolver,
    MatrixSubproblemSolver,
    ProxSubproblemSolver,
)


class TestMisc:
    def setup_method(self, method):
        np.random.seed(12345)
        self.y = snp.array(np.random.randn(16, 17).astype(np.float32))

    def test_admm(self):
        maxiter = 2
        ρ = 1e-1
        A = linop.Identity(self.y.shape)
        f = loss.SquaredL2Loss(y=self.y, A=A)
        g = functional.DnCNN()

        admm_ = ADMM(
            f=f,
            g=g,
            rho=ρ,
            A=A,
            maxiter=maxiter,
            itstat_options={"display": False},
            x_subproblem_solver=GenericSubproblemSolver(),
        )
        # Iter, Time, Prml Rsdl, Dual Rsdl, plus X FEv/Its from the explicit
        # GenericSubproblemSolver (no Objective field since DnCNN.has_eval is
        # False, and no Z FEv/Its since the default B = -I auto-selects
        # ProxSubproblemSolver, which reports no extra fields).
        assert len(admm_.itstat_object.fieldname) == 6
        assert snp.sum(admm_.x) == 0.0

        with pytest.raises(TypeError):
            ADMM(f=f, g=g, rho=ρ, A=A, invalid_keyword_arg=None)

        # GenericSubproblemSolver passes the warm-start value through to
        # scico.solver.minimize as its true starting point, so (unlike the
        # default ProxSubproblemSolver, whose DnCNN.prox ignores it) a NaN
        # there propagates to the result, which nanstop below relies on.
        admm_ = ADMM(
            f=f,
            g=g,
            rho=ρ,
            A=A,
            maxiter=maxiter,
            nanstop=True,
            x_subproblem_solver=GenericSubproblemSolver(),
        )
        admm_.step()
        admm_.x = admm_.x.at[0].set(np.nan)
        with pytest.raises(ValueError):
            admm_.solve()

    def test_default_operators(self):
        # A and B both default: x0/z0 of the same shape, A = I, B = -I.
        ρ = 1e-1
        f = loss.SquaredL2Loss(y=self.y)
        g = functional.L1Norm()
        admm_ = ADMM(f=f, g=g, rho=ρ, x0=self.y, maxiter=1, itstat_options={"display": False})
        assert admm_.A.input_shape == self.y.shape
        assert admm_.B.input_shape == self.y.shape
        assert isinstance(admm_.x_subproblem_solver, ProxSubproblemSolver)
        assert isinstance(admm_.z_subproblem_solver, ProxSubproblemSolver)

    def test_shape_inference_from_A(self):
        ρ = 1e-1
        A = linop.Identity(self.y.shape)
        f = loss.SquaredL2Loss(y=self.y, A=A)
        g = functional.L1Norm()
        # Neither x0 nor z0 supplied; shape/dtype inferred from A (and from A's
        # output for the default B).
        admm_ = ADMM(f=f, g=g, rho=ρ, A=A, maxiter=1, itstat_options={"display": False})
        assert admm_.x.shape == self.y.shape
        assert admm_.z.shape == self.y.shape
        assert admm_.u.shape == self.y.shape

    def test_shape_inference_from_B(self):
        ρ = 1e-1
        B = linop.Identity(self.y.shape)
        f = loss.SquaredL2Loss(y=self.y)
        g = functional.L1Norm()
        # A defaults to None; its shape must be inferred from B's output.
        admm_ = ADMM(f=f, g=g, rho=ρ, B=B, maxiter=1, itstat_options={"display": False})
        assert admm_.A.input_shape == self.y.shape
        assert admm_.x.shape == self.y.shape

    def test_shape_inference_failure(self):
        ρ = 1e-1
        f = loss.SquaredL2Loss(y=self.y)
        g = functional.L1Norm()
        with pytest.raises(ValueError):
            ADMM(f=f, g=g, rho=ρ, maxiter=1)

    def test_prox_subproblem_solver_type_error(self):
        ρ = 1e-1
        A = linop.MatrixOperator(np.random.randn(4, 4).astype(np.float32))
        f = loss.SquaredL2Loss(y=snp.zeros((4,), dtype=np.float32), A=A)
        g = functional.L1Norm()
        with pytest.raises(TypeError):
            ADMM(
                f=f,
                g=g,
                rho=ρ,
                A=A,
                maxiter=1,
                x_subproblem_solver=ProxSubproblemSolver(),
            )

    def test_linear_subproblem_solver_type_error(self):
        ρ = 1e-1
        A = linop.Identity(self.y.shape)
        f = functional.L1Norm()  # not a SquaredL2Loss
        g = functional.L1Norm()
        with pytest.raises(TypeError):
            ADMM(
                f=f,
                g=g,
                rho=ρ,
                A=A,
                maxiter=1,
                x_subproblem_solver=LinearSubproblemSolver(),
            )


class TestReal:
    def setup_method(self, method):
        np.random.seed(12345)
        MA = 4
        MB = 5
        N = 6
        # Set up arrays for problem argmin (𝛼/2) ||A x - y||_2^2 + (λ/2) ||B x||_2^2
        Amx = np.random.randn(MA, N).astype(np.float32)
        Bmx = np.random.randn(MB, N).astype(np.float32)
        y = np.random.randn(MA).astype(np.float32)
        𝛼 = np.pi  # sort of random number chosen to test non-default scale factor
        λ = 1e0
        self.Amx = Amx
        self.Bmx = Bmx
        self.y = snp.array(y)
        self.𝛼 = 𝛼
        self.λ = λ
        # Solution of problem is given by linear system (𝛼 A^T A + λ B^T B) x = 𝛼 A^T y
        self.grdA = lambda x: (𝛼 * Amx.T @ Amx + λ * Bmx.T @ Bmx) @ x
        self.grdb = 𝛼 * Amx.T @ y

    def test_admm_generic(self):
        maxiter = 25
        ρ = 2e-1
        A = linop.MatrixOperator(self.Amx)
        f = loss.SquaredL2Loss(y=self.y, A=A, scale=self.𝛼 / 2.0)
        g = (self.λ / 2) * functional.SquaredL2Norm()
        admm_ = ADMM(
            f=f,
            g=g,
            rho=ρ,
            A=linop.MatrixOperator(self.Bmx),
            maxiter=maxiter,
            itstat_options={"display": False},
            x0=A.adj(self.y),
            x_subproblem_solver=GenericSubproblemSolver(
                minimize_kwargs={"options": {"maxiter": 50}}
            ),
        )
        x = admm_.solve()
        assert (snp.linalg.norm(self.grdA(x) - self.grdb) / snp.linalg.norm(self.grdb)) < 1e-3

    def test_admm_quadratic_scico(self):
        maxiter = 25
        ρ = 4e-1
        A = linop.MatrixOperator(self.Amx)
        f = loss.SquaredL2Loss(y=self.y, A=A, scale=self.𝛼 / 2.0)
        g = (self.λ / 2) * functional.SquaredL2Norm()
        admm_ = ADMM(
            f=f,
            g=g,
            rho=ρ,
            A=linop.MatrixOperator(self.Bmx),
            maxiter=maxiter,
            itstat_options={"display": False},
            x0=A.adj(self.y),
            x_subproblem_solver=LinearSubproblemSolver(
                cg_kwargs={"tol": 1e-4}, cg_function="scico"
            ),
        )
        x = admm_.solve()
        assert (snp.linalg.norm(self.grdA(x) - self.grdb) / snp.linalg.norm(self.grdb)) < 1e-4

    def test_admm_quadratic_jax(self):
        maxiter = 25
        ρ = 1e0
        A = linop.MatrixOperator(self.Amx)
        f = loss.SquaredL2Loss(y=self.y, A=A, scale=self.𝛼 / 2.0)
        g = (self.λ / 2) * functional.SquaredL2Norm()
        admm_ = ADMM(
            f=f,
            g=g,
            rho=ρ,
            A=linop.MatrixOperator(self.Bmx),
            maxiter=maxiter,
            itstat_options={"display": False},
            x0=A.adj(self.y),
            x_subproblem_solver=LinearSubproblemSolver(cg_kwargs={"tol": 1e-4}, cg_function="jax"),
        )
        x = admm_.solve()
        assert (snp.linalg.norm(self.grdA(x) - self.grdb) / snp.linalg.norm(self.grdb)) < 1e-4

    def test_admm_quadratic_relax(self):
        maxiter = 25
        ρ = 1e0
        A = linop.MatrixOperator(self.Amx)
        f = loss.SquaredL2Loss(y=self.y, A=A, scale=self.𝛼 / 2.0)
        g = (self.λ / 2) * functional.SquaredL2Norm()
        admm_ = ADMM(
            f=f,
            g=g,
            rho=ρ,
            A=linop.MatrixOperator(self.Bmx),
            alpha=1.6,
            maxiter=maxiter,
            itstat_options={"display": False},
            x0=A.adj(self.y),
            x_subproblem_solver=LinearSubproblemSolver(cg_kwargs={"tol": 1e-4}, cg_function="jax"),
        )
        x = admm_.solve()
        assert (snp.linalg.norm(self.grdA(x) - self.grdb) / snp.linalg.norm(self.grdb)) < 1e-4


class TestRealWeighted:
    def setup_method(self, method):
        np.random.seed(12345)
        MA = 4
        MB = 5
        N = 6
        # Set up arrays for problem argmin (𝛼/2) ||A x - y||_W^2 + (λ/2) ||B x||_2^2
        Amx = np.random.randn(MA, N).astype(np.float32)
        W = np.abs(np.random.randn(MA, 1).astype(np.float32))
        Bmx = np.random.randn(MB, N).astype(np.float32)
        y = np.random.randn(MA).astype(np.float32)
        𝛼 = np.pi  # sort of random number chosen to test non-default scale factor
        λ = np.e
        self.Amx = Amx
        self.W = snp.array(W)
        self.Bmx = Bmx
        self.y = snp.array(y)
        self.𝛼 = 𝛼
        self.λ = λ
        # Solution of problem is given by linear system
        #   (𝛼 A^T W A + λ B^T B) x = 𝛼 A^T W y
        self.grdA = lambda x: (𝛼 * Amx.T @ (W * Amx) + λ * Bmx.T @ Bmx) @ x
        self.grdb = 𝛼 * Amx.T @ (W[:, 0] * y)

    def test_admm_quadratic_linear(self):
        maxiter = 100
        ρ = 1e0
        A = linop.MatrixOperator(self.Amx)
        f = loss.SquaredL2Loss(y=self.y, A=A, W=linop.Diagonal(self.W[:, 0]), scale=self.𝛼 / 2.0)
        g = (self.λ / 2) * functional.SquaredL2Norm()
        admm_ = ADMM(
            f=f,
            g=g,
            rho=ρ,
            A=linop.MatrixOperator(self.Bmx),
            maxiter=maxiter,
            itstat_options={"display": False},
            x0=A.adj(self.y),
            x_subproblem_solver=LinearSubproblemSolver(
                cg_kwargs={"tol": 1e-4}, cg_function="scico"
            ),
        )
        x = admm_.solve()
        assert (snp.linalg.norm(self.grdA(x) - self.grdb) / snp.linalg.norm(self.grdb)) < 1e-4

    def test_admm_quadratic_matrix(self):
        maxiter = 50
        ρ = 1e0
        A = linop.MatrixOperator(self.Amx)
        f = loss.SquaredL2Loss(y=self.y, A=A, W=linop.Diagonal(self.W[:, 0]), scale=self.𝛼 / 2.0)
        g = (self.λ / 2) * functional.SquaredL2Norm()
        admm_ = ADMM(
            f=f,
            g=g,
            rho=ρ,
            A=linop.MatrixOperator(self.Bmx),
            maxiter=maxiter,
            itstat_options={"display": False},
            x0=A.adj(self.y),
            x_subproblem_solver=MatrixSubproblemSolver(),
        )
        x = admm_.solve()
        assert (snp.linalg.norm(self.grdA(x) - self.grdb) / snp.linalg.norm(self.grdb)) < 1e-5


class TestComplex:
    def setup_method(self, method):
        MA = 4
        MB = 5
        N = 6
        Amx, key = random.randn((MA, N), dtype=np.complex64, key=None)
        Bmx, key = random.randn((MB, N), dtype=np.complex64, key=key)
        y, key = random.randn((MA,), dtype=np.complex64, key=key)
        𝛼 = 1.0 / 3.0
        λ = 1e0
        self.Amx = Amx
        self.Bmx = Bmx
        self.y = y
        self.𝛼 = 𝛼
        self.λ = λ
        self.grdA = lambda x: (𝛼 * Amx.conj().T @ Amx + λ * Bmx.conj().T @ Bmx) @ x
        self.grdb = 𝛼 * Amx.conj().T @ y

    def test_admm_quadratic_linear(self):
        maxiter = 50
        ρ = 1e0
        A = linop.MatrixOperator(self.Amx)
        f = loss.SquaredL2Loss(y=self.y, A=A, scale=self.𝛼 / 2.0)
        g = (self.λ / 2) * functional.SquaredL2Norm()
        admm_ = ADMM(
            f=f,
            g=g,
            rho=ρ,
            A=linop.MatrixOperator(self.Bmx),
            maxiter=maxiter,
            itstat_options={"display": False},
            x0=A.adj(self.y),
            x_subproblem_solver=LinearSubproblemSolver(cg_kwargs={"tol": 1e-4}),
        )
        x = admm_.solve()
        assert (snp.linalg.norm(self.grdA(x) - self.grdb) / snp.linalg.norm(self.grdb)) < 1e-4

    def test_admm_quadratic_matrix(self):
        maxiter = 50
        ρ = 1e0
        A = linop.MatrixOperator(self.Amx)
        f = loss.SquaredL2Loss(y=self.y, A=A, scale=self.𝛼 / 2.0)
        g = (self.λ / 2) * functional.SquaredL2Norm()
        admm_ = ADMM(
            f=f,
            g=g,
            rho=ρ,
            A=linop.MatrixOperator(self.Bmx),
            maxiter=maxiter,
            itstat_options={"display": False},
            x0=A.adj(self.y),
            x_subproblem_solver=MatrixSubproblemSolver(),
        )
        x = admm_.solve()
        assert (snp.linalg.norm(self.grdA(x) - self.grdb) / snp.linalg.norm(self.grdb)) < 1e-5


class TestMultiBlockCrossCheck:
    """Cross-check ADMM against MultiBlockADMM in their overlapping regime,
    i.e. A = I, B = -I (so that the ADMM z-update reduces to a direct
    g.prox call, as it always does in MultiBlockADMM)."""

    def setup_method(self, method):
        np.random.seed(12345)
        m, n = 20, 10
        self.Amx = np.random.randn(m, n).astype(np.float32)
        x_true = np.zeros(n, dtype=np.float32)
        x_true[:3] = np.array([1.0, -2.0, 0.5], dtype=np.float32)
        self.y = snp.array(self.Amx @ x_true + 0.01 * np.random.randn(m).astype(np.float32))
        self.n = n
        self.lam = 0.05

    def test_cross_check(self):
        maxiter = 50
        ρ = 1.0
        A = linop.MatrixOperator(self.Amx)
        f = loss.SquaredL2Loss(y=self.y, A=A)
        g = self.lam * functional.L1Norm()

        admm_new = ADMM(
            f=f,
            g=g,
            rho=ρ,
            A=linop.Identity((self.n,), input_dtype=np.float32),
            x0=snp.zeros((self.n,), dtype=np.float32),
            maxiter=maxiter,
            x_subproblem_solver=LinearSubproblemSolver(),
            itstat_options={"display": False},
        )
        x_new = admm_new.solve()

        admm_mb = MultiBlockADMM(
            f=f,
            g_list=[g],
            C_list=[linop.Identity((self.n,), input_dtype=np.float32)],
            rho_list=[ρ],
            x0=snp.zeros((self.n,), dtype=np.float32),
            maxiter=maxiter,
            subproblem_solver=LinearMultiBlockSubproblemSolver(),
            itstat_options={"display": False},
        )
        x_mb = admm_mb.solve()

        np.testing.assert_allclose(x_new, x_mb, atol=1e-5, rtol=0)


@pytest.mark.parametrize("extra_axis", (False, True))
@pytest.mark.parametrize("center", (None, [-1.0, 2.5]))
class TestCircularConvolveSolve:
    """Cross-check the direct (non-Woodbury) dispatch path of
    CircularConvolveSolver against LinearSubproblemSolver."""

    @pytest.fixture(scope="function", autouse=True)
    def setup_and_teardown(self, extra_axis, center):
        np.random.seed(12345)
        Nx = 8
        x = snp.pad(snp.ones((Nx, Nx), dtype=np.float32), Nx)
        Npsf = 3
        psf = snp.ones((Npsf, Npsf), dtype=np.float32) / (Npsf**2)
        if extra_axis:
            x = x[np.newaxis]
            psf = psf[np.newaxis]
        self.Aconv = linop.CircularConvolve(
            h=psf, input_shape=x.shape, ndims=2, input_dtype=np.float32, h_center=center
        )
        self.y = self.Aconv(x)
        λ = 1e-2
        self.f = loss.SquaredL2Loss(y=self.y, A=self.Aconv)
        self.g = λ * functional.L1Norm()
        self.A = linop.FiniteDifference(input_shape=x.shape, circular=True)
        yield

    def test_admm(self):
        maxiter = 50
        ρ = 1e-1
        admm_lin = ADMM(
            f=self.f,
            g=self.g,
            A=self.A,
            rho=ρ,
            maxiter=maxiter,
            itstat_options={"display": False},
            x0=self.Aconv.adj(self.y),
            x_subproblem_solver=LinearSubproblemSolver(),
        )
        x_lin = admm_lin.solve()
        admm_dft = ADMM(
            f=self.f,
            g=self.g,
            A=self.A,
            rho=ρ,
            maxiter=maxiter,
            itstat_options={"display": False},
            x0=self.Aconv.adj(self.y),
            x_subproblem_solver=CircularConvolveSolver(),
        )
        assert not admm_dft.x_subproblem_solver.woodbury
        assert admm_dft.x_subproblem_solver.A_lhs.ndims == 2
        x_dft = admm_dft.solve()
        np.testing.assert_allclose(x_dft, x_lin, atol=1e-4, rtol=0)
        assert metric.mse(x_lin, x_dft) < 1e-9


@pytest.mark.skipif(not have_jaxdecomp, reason="jaxdecomp package not installed")
@pytest.mark.parametrize("center", (None, [-1.0, 2.5, 0.0]))
class TestCircularConvolve3DSolve:
    @pytest.fixture(scope="function", autouse=True)
    def setup_and_teardown(self, center):
        np.random.seed(12345)
        Nx = 8
        x = snp.pad(snp.ones((Nx, Nx, 1), dtype=np.float32), Nx)
        Npsf = 3
        psf = snp.ones((Npsf, Npsf, 1), dtype=np.float32) / (Npsf**2)
        self.Aconv = linop.CircularConvolve3D(
            h=psf, input_shape=x.shape, input_dtype=np.float32, h_center=center
        )
        self.y = self.Aconv(x)
        λ = 1e-2
        self.f = loss.SquaredL2Loss(y=self.y, A=self.Aconv)
        self.g = λ * functional.L1Norm()
        self.A = linop.FiniteDifference(input_shape=x.shape, circular=True)
        yield

    def test_admm(self):
        maxiter = 100
        ρ = 8e-2
        admm_lin = ADMM(
            f=self.f,
            g=self.g,
            A=self.A,
            rho=ρ,
            maxiter=maxiter,
            itstat_options={"display": False},
            x0=self.Aconv.adj(self.y),
            x_subproblem_solver=LinearSubproblemSolver(),
        )
        x_lin = admm_lin.solve()
        admm_dft = ADMM(
            f=self.f,
            g=self.g,
            A=self.A,
            rho=ρ,
            maxiter=maxiter,
            itstat_options={"display": False},
            x0=self.Aconv.adj(self.y),
            x_subproblem_solver=CircularConvolve3DSolver(),
        )
        assert admm_dft.x_subproblem_solver.A_lhs.ndims == 3
        x_dft = admm_dft.solve()
        np.testing.assert_allclose(x_dft, x_lin, atol=5e-4, rtol=0)
        assert metric.mse(x_lin, x_dft) < 1e-9


class TestBlockCircularConvolveSolve:
    """Cross-check the Woodbury dispatch path of CircularConvolveSolver
    against LinearSubproblemSolver."""

    def setup_method(self, method):
        np.random.seed(12345)
        Nx = 8
        x = np.zeros((2, Nx, Nx), dtype=np.float32)
        x[0, 2, 2] = 1.0
        x[1, 3, 3] = 1.0
        Npsf = 3
        psf = np.zeros((2, Npsf, Npsf), dtype=np.float32)
        psf[0, 1] = 1.0
        psf[1, :, 1] = 1.0
        C = linop.CircularConvolve(h=psf, input_shape=x.shape, input_dtype=np.float32, ndims=2)
        S = linop.Sum(input_shape=x.shape, axis=0)
        self.Ablock = S @ C
        self.y = self.Ablock(x)
        λ = 1e-1
        self.f = loss.SquaredL2Loss(y=self.y, A=self.Ablock)
        self.g = λ * functional.L1Norm()
        self.A = linop.Identity(input_shape=x.shape)

    def test_init_errors(self):
        with pytest.raises(TypeError):
            ADMM(
                f=functional.L1Norm(),
                g=self.g,
                A=self.A,
                rho=1.0,
                itstat_options={"display": False},
                x_subproblem_solver=CircularConvolveSolver(),
            )
        with pytest.raises(TypeError):
            ADMM(
                f=loss.PoissonLoss(y=self.y),
                g=self.g,
                A=self.A,
                rho=1.0,
                itstat_options={"display": False},
                x_subproblem_solver=CircularConvolveSolver(),
            )

    def test_solve(self):
        maxiter = 50
        ρ = 1e1
        admm_lin = ADMM(
            f=self.f,
            g=self.g,
            A=self.A,
            rho=ρ,
            maxiter=maxiter,
            itstat_options={"display": False},
            x_subproblem_solver=LinearSubproblemSolver(),
        )
        x_lin = admm_lin.solve()

        admm_dft = ADMM(
            f=self.f,
            g=self.g,
            A=self.A,
            rho=ρ,
            maxiter=maxiter,
            itstat_options={"display": False},
            x_subproblem_solver=CircularConvolveSolver(check_solve=True),
        )
        assert admm_dft.x_subproblem_solver.woodbury
        x_dft = admm_dft.solve()
        np.testing.assert_allclose(x_dft, x_lin, atol=1e-4, rtol=0)
        assert metric.mse(x_lin, x_dft) < 1e-9
        assert admm_dft.x_subproblem_solver.accuracy <= 1e-6
