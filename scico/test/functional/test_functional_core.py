import numpy as np

import jax.numpy as jnp

import pytest
from prox import prox_test

import scico.numpy as snp
from scico import functional
from scico.random import randn

# Enable 64-bit mode for output dtype checks, scoped to this module by a
# fixture in scico/test/conftest.py.
pytestmark = pytest.mark.x64

NO_BLOCK_ARRAY = [
    functional.L21Norm,
    functional.L1MinusL2Norm,
    functional.NuclearNorm,
    functional.AnisotropicTVNorm,
    functional.IsotropicTVNorm,
    functional.TVNorm,
]
NO_COMPLEX = [functional.NonNegativeIndicator, functional.BoxIndicator]


def pytest_generate_tests(metafunc):
    level = int(metafunc.config.getoption("--level"))
    alpha_range = [1e-2, 1e-1, 1e0, 1e1]
    dtype_range = [np.float32, np.complex64, np.float64, np.complex128]
    if level == 2:
        alpha_range = [1e-2, 1e1]
        dtype_range = [np.float32, np.complex64, np.float64]
    elif level < 2:
        alpha_range = [1e-2]
        dtype_range = [np.float32, np.complex64]
    if "alpha" in metafunc.fixturenames:
        metafunc.parametrize("alpha", alpha_range)
    if "test_dtype" in metafunc.fixturenames:
        metafunc.parametrize("test_dtype", dtype_range)


class ProxTestObj:
    def __init__(self, dtype):
        key = None
        self.v, key = randn(shape=(11, 1), dtype=dtype, key=key, seed=3)
        self.vb, key = randn(shape=((3, 4), (2,)), dtype=dtype, key=key)
        self.scalar = np.pi
        self.vz = snp.zeros((3, 4), dtype=dtype)


@pytest.fixture
def test_prox_obj(test_dtype):
    return ProxTestObj(test_dtype)


class SeparableTestObject:
    def __init__(self, dtype):
        self.f = functional.L1Norm()
        self.g = functional.SquaredL2Norm()
        self.fg = functional.SeparableFunctional([self.f, self.g])

        n = 4
        m = 6
        key = None

        self.v1, key = randn((n,), key=key, dtype=dtype)  # point for prox eval
        self.v2, key = randn((m,), key=key, dtype=dtype)  # point for prox eval
        self.vb = snp.blockarray([self.v1, self.v2])


@pytest.fixture
def test_separable_obj(test_dtype):
    return SeparableTestObject(test_dtype)


def test_separable_eval(test_separable_obj):
    fv1 = test_separable_obj.f(test_separable_obj.v1)
    gv2 = test_separable_obj.g(test_separable_obj.v2)
    fgv = test_separable_obj.fg(test_separable_obj.vb)
    np.testing.assert_allclose(fv1 + gv2, fgv, rtol=5e-2)


def test_separable_prox(test_separable_obj):
    alpha = 0.1
    fv1 = test_separable_obj.f.prox(test_separable_obj.v1, alpha)
    gv2 = test_separable_obj.g.prox(test_separable_obj.v2, alpha)
    fgv = test_separable_obj.fg.prox(test_separable_obj.vb, alpha)
    out = snp.blockarray((fv1, gv2))
    snp.testing.assert_allclose(out, fgv, rtol=5e-2)


def test_separable_grad(test_separable_obj):
    # Test the separable grad
    fv1 = test_separable_obj.f.grad(test_separable_obj.v1)
    gv2 = test_separable_obj.g.grad(test_separable_obj.v2)
    fgv = test_separable_obj.fg.grad(test_separable_obj.vb)
    out = snp.blockarray((fv1, gv2))
    snp.testing.assert_allclose(out, fgv, rtol=5e-2)


class HuberNormSep(functional.HuberNorm):
    def __init__(self, delta=1.0):
        super().__init__(delta=delta, separable=True)


class HuberNormNonSep(functional.HuberNorm):
    def __init__(self, delta=1.0):
        super().__init__(delta=delta, separable=False)


@pytest.mark.parametrize("lam", [0.3, 1.0, 2.5])
def test_l0norm_prox_is_minimizer(lam):
    # The l0 prox problem is separable, and each entry of its minimizer is
    # either 0 or v_i. prox_test cannot check this: its local search starts
    # at the computed prox and the cost is not continuous.
    v = np.linspace(-3.0, 3.0, 61)
    p = np.asarray(functional.L0Norm.prox(snp.array(v), lam))
    cost_prox = lam * (p != 0) + 0.5 * (p - v) ** 2
    cost_best = np.minimum(lam, 0.5 * v**2)
    np.testing.assert_allclose(cost_prox, cost_best, rtol=1e-12, atol=1e-12)


class TestNormProx:
    normlist = [
        functional.L0Norm,
        functional.L1Norm,
        functional.SquaredL2Norm,
        functional.L2Norm,
        functional.L21Norm,
        functional.L1MinusL2Norm,
        HuberNormSep,
        HuberNormNonSep,
        functional.NuclearNorm,
        functional.ZeroFunctional,
    ]

    normlist_blockarray_ready = set(normlist.copy()) - set(NO_BLOCK_ARRAY)

    @pytest.mark.parametrize("norm", normlist)
    def test_prox(self, norm, alpha, test_prox_obj):
        nrmobj = norm()
        nrm = nrmobj.__call__
        prx = nrmobj.prox
        pf = prox_test(test_prox_obj.v, nrm, prx, alpha)

    @pytest.mark.parametrize("norm", normlist)
    def test_conj_prox(self, norm, alpha, test_prox_obj):
        nrmobj = norm()
        v = test_prox_obj.v
        # Test checks extended Moreau decomposition at a random vector
        lhs = nrmobj.prox(v, alpha) + alpha * nrmobj.conj_prox(v / alpha, 1.0 / alpha)
        rhs = v
        np.testing.assert_allclose(lhs, rhs, rtol=1e-6, atol=0.0)

    @pytest.mark.parametrize("norm", normlist_blockarray_ready)
    def test_prox_blockarray(self, norm, alpha, test_prox_obj):
        nrmobj = norm()
        nrm = nrmobj.__call__
        prx = nrmobj.prox
        pf = nrmobj.prox(snp.ravel(test_prox_obj.vb), alpha)
        pf_b = nrmobj.prox(test_prox_obj.vb, alpha)

        assert pf.dtype == test_prox_obj.vb.dtype
        assert pf_b.dtype == test_prox_obj.vb.dtype

        snp.testing.assert_allclose(pf, snp.ravel(pf_b), rtol=1e-6)

    @pytest.mark.parametrize("norm", normlist)
    def test_prox_zeros(self, norm, test_prox_obj):
        nrmobj = norm()
        nrm = nrmobj.__call__
        prx = nrmobj.prox
        pf = prox_test(test_prox_obj.vz, nrm, prx, alpha=1.0)

    @pytest.mark.parametrize("norm", normlist)
    def test_scaled_attrs(self, norm, test_prox_obj):
        alpha = np.sqrt(2)
        unscaled = norm()
        scaled = test_prox_obj.scalar * norm()

        assert scaled.has_eval == unscaled.has_eval
        assert scaled.has_prox == unscaled.has_prox
        assert scaled.scale == test_prox_obj.scalar

    @pytest.mark.parametrize("norm", normlist)
    def test_scaled_eval(self, norm, alpha, test_prox_obj):
        unscaled = norm()
        scaled = test_prox_obj.scalar * norm()

        a = test_prox_obj.scalar * unscaled(test_prox_obj.v)
        b = scaled(test_prox_obj.v)
        np.testing.assert_allclose(a, b)

    @pytest.mark.parametrize("norm", normlist)
    def test_scaled_prox(self, norm, alpha, test_prox_obj):
        # Test prox
        unscaled = norm()
        scaled = test_prox_obj.scalar * norm()
        a = unscaled.prox(test_prox_obj.v, alpha * test_prox_obj.scalar)
        b = scaled.prox(test_prox_obj.v, alpha)
        np.testing.assert_allclose(a, b)


class TestBlockArrayEval:
    # Ensures that functionals evaluate properly on a blockarray
    # By convention, should be the same as evaluating on the flattened array

    # Generate a list of all functionals in scico.functionals that we will check
    ignore = [
        functional.Functional,
        functional.ScaledFunctional,
        functional.SetDistance,
        functional.SquaredSetDistance,
    ]
    # Iterate over __all__ rather than __dict__ so that lazily resolved
    # functionals are included. None is currently affected, since BM3D, BM4D and
    # DnCNN all have has_eval False and so are excluded below in any case, but
    # __dict__ omits anything the module __getattr__ has not yet resolved.
    to_check = []
    for name in functional.__all__:
        cls = getattr(functional, name)
        if isinstance(cls, type):
            if issubclass(cls, functional.Functional):
                if cls not in ignore and cls.has_eval is True:
                    to_check.append(cls)

    to_check = set(to_check) - set(NO_BLOCK_ARRAY)

    @pytest.mark.parametrize("cls", to_check)
    def test_eval(self, cls, test_prox_obj):
        func = cls()  # instantiate the functional we are testing

        if cls in NO_COMPLEX and snp.util.is_complex_dtype(test_prox_obj.vb.dtype):
            with pytest.raises(ValueError):
                x = func(test_prox_obj.vb)
            return

        x = func(test_prox_obj.vb)
        y = func(test_prox_obj.vb.ravel())

        assert jnp.isscalar(x) or x.ndim == 0
        assert jnp.isscalar(y) or y.ndim == 0

        np.testing.assert_allclose(x, y, rtol=1e-6)


# single precision is used here (rather than the dtype_range used above) since
# these tests don't need the full type range, and this keeps the parametrization
# small; prox_test still requires 64-bit mode to be enabled (see module-level
# pytestmark above), independent of the dtype of the data under test
@pytest.fixture(params=[np.float32, np.complex64])
def test_proj_obj(request):
    return ProxTestObj(request.param)


class TestProj:
    cnstrlist = [functional.NonNegativeIndicator, functional.L2BallIndicator]
    sdistlist = [functional.SetDistance, functional.SquaredSetDistance]

    @pytest.mark.parametrize("cnstr", cnstrlist)
    def test_prox(self, cnstr, test_proj_obj):
        alpha = 1
        cnsobj = cnstr()
        cns = cnsobj.__call__
        prx = cnsobj.prox

        if cnstr in NO_COMPLEX and snp.util.is_complex_dtype(test_proj_obj.v.dtype):
            with pytest.raises(ValueError):
                prox_test(test_proj_obj.v, cns, prx, alpha)
            return

        prox_test(test_proj_obj.v, cns, prx, alpha)

    @pytest.mark.parametrize("cnstr", cnstrlist)
    def test_prox_scale_invariance(self, cnstr, test_proj_obj):
        alpha1 = 1e-2
        alpha2 = 1e0
        cnsobj = cnstr()
        u1 = cnsobj.prox(test_proj_obj.v, alpha1)
        u2 = cnsobj.prox(test_proj_obj.v, alpha2)
        assert np.linalg.norm(u1 - u2) / np.linalg.norm(u1) <= 1e-7

    @pytest.mark.parametrize("sdist", sdistlist)
    @pytest.mark.parametrize("cnstr", cnstrlist)
    def test_setdistance(self, sdist, cnstr, alpha, test_proj_obj):
        if cnstr in NO_COMPLEX and snp.util.is_complex_dtype(test_proj_obj.v.dtype):
            return
        cnsobj = cnstr()
        proj = cnsobj.prox
        sdobj = sdist(proj)
        call = sdobj.__call__
        prox = sdobj.prox
        prox_test(test_proj_obj.v, call, prox, alpha)


class TestGrad:
    # Functionals with their own __init__ must still set up the gradient
    # constructed in Functional.__init__.
    x = jnp.array([[0.5, -1.0, 2.0], [1.0, 2.0, 3.0]], dtype=jnp.float32)

    @pytest.mark.parametrize(
        "func",
        [
            functional.L21Norm(),
            functional.L1MinusL2Norm(),
            functional.SetDistance(lambda v: jnp.clip(v, 0.0, 1.0)),
            functional.SquaredSetDistance(lambda v: jnp.clip(v, 0.0, 1.0)),
            functional.BoxIndicator(lb=-2.0, ub=4.0),
            functional.AnisotropicTVNorm(),
        ],
        ids=lambda f: type(f).__name__,
    )
    def test_grad(self, func):
        g = func.grad(self.x)
        assert g.shape == self.x.shape
        assert snp.all(snp.isfinite(g))

    def test_l21norm_grad(self):
        g = functional.L21Norm().grad(self.x)
        np.testing.assert_allclose(g, self.x / jnp.linalg.norm(self.x, axis=0), rtol=1e-6)

    def test_squared_set_distance_grad(self):
        # The gradient of (1/2) d(x)^2 is x - P_C(x), including zero for x
        # inside the set.
        proj = lambda v: jnp.clip(v, 0.0, 1.0)
        f = functional.SquaredSetDistance(proj)
        np.testing.assert_allclose(f.grad(self.x), self.x - proj(self.x), rtol=1e-6)
        x_in = jnp.array([0.0, 0.5, 1.0], dtype=jnp.float32)
        np.testing.assert_array_equal(f.grad(x_in), jnp.zeros(3))
