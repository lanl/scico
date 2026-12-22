import numpy as np

import jax

import pytest

import scico.numpy as snp
from scico import functional, linop


class TestCheckAttrs:
    # Ensure that the has_eval, has_prox attrs are overridden
    # and set to True/False in the Functional subclasses.

    # Generate a list of all functionals in scico.functionals that we will check
    ignore = [
        functional.Functional,
        functional.FunctionalSum,
        functional.ScaledFunctional,
        functional.SeparableFunctional,
        functional.ComposedFunctional,
        functional.ProximalAverage,
    ]
    # Iterate over __all__ rather than __dict__ so that functionals resolved
    # lazily by the module __getattr__ (BM3D, BM4D and DnCNN) are included;
    # they are absent from __dict__ until first accessed.
    to_check = []
    for name in functional.__all__:
        cls = getattr(functional, name)
        if isinstance(cls, type):
            if issubclass(cls, functional.Functional):
                if cls not in ignore:
                    to_check.append(cls)

    @pytest.mark.parametrize("cls", to_check)
    def test_has_eval(self, cls):
        assert isinstance(cls.has_eval, bool)

    @pytest.mark.parametrize("cls", to_check)
    def test_has_prox(self, cls):
        assert isinstance(cls.has_prox, bool)


class TestJit:
    # Test whether functionals can be jitted.

    # Generate a list of all functionals in scico.functionals that we will check
    ignore = [
        functional.Functional,
        functional.ScaledFunctional,
        functional.SeparableFunctional,
        functional.AnisotropicTVNorm,  # requires input_shape parameter in order to be jittable
        functional.IsotropicTVNorm,  # requires input_shape parameter in order to be jittable
        functional.TVNorm,  # requires input_shape parameter in order to be jittable
        functional.BM3D,
        functional.BM4D,
    ]
    # See the comment on the corresponding loop in TestCheckAttrs.
    to_check = []
    for name in functional.__all__:
        cls = getattr(functional, name)
        if isinstance(cls, type):
            if issubclass(cls, functional.Functional):
                if cls not in ignore:
                    to_check.append(cls)

    @pytest.mark.parametrize("cls", to_check)
    def test_jit(self, cls):
        # Only test functionals that have no required __init__ parameters.
        try:
            f = cls()
        except TypeError:
            pass
        else:
            v = snp.arange(4.0)
            # Only test functionals that can take 1D input.
            try:
                u0 = f.prox(v)
            except ValueError:
                pass
            else:
                fprox = jax.jit(f.prox)
                u1 = fprox(v)
                assert np.allclose(u0, u1)


def test_functional_sum():
    x = np.random.randn(4, 4)
    f0 = functional.L1Norm()
    f1 = 2.0 * functional.L2Norm()
    f = f0 + f1
    assert f(x) == f0(x) + f1(x)
    with pytest.raises(TypeError):
        f = f0 + 2.0


def test_scalar_vmap():
    x = np.random.randn(4, 4)
    f = functional.L1Norm()

    def foo(c):
        return (c * f)(x)

    c_list = [1.0, 2.0, 3.0]
    non_vmap = np.array([foo(c) for c in c_list])

    vmapped = jax.vmap(foo)(snp.array(c_list))
    # The loop and the mapped computation are compiled differently, so their
    # float32 results may differ in the final bit. The numpy default rtol of
    # 1e-7 is below float32 resolution and so requires exact equality.
    np.testing.assert_allclose(non_vmap, vmapped, rtol=1e-6)


def test_scalar_pmap():
    x = np.random.randn(4, 4)
    f = functional.L1Norm()

    def foo(c):
        return (c * f)(x)

    c_list = np.random.randn(jax.device_count())
    non_pmap = np.array([foo(c) for c in c_list])
    pmapped = jax.pmap(foo)(c_list)
    # As in test_scalar_vmap, a tolerance coarser than float32 resolution.
    np.testing.assert_allclose(non_pmap, pmapped, rtol=1e-6)


def test_scalar_aggregation():
    f = functional.L2Norm()
    g = 2.0 * f
    h = 5.0 * g
    assert isinstance(g, functional.ScaledFunctional)
    assert isinstance(g.functional, functional.L2Norm)
    assert g.scale == 2.0
    assert isinstance(h, functional.ScaledFunctional)
    assert isinstance(h.functional, functional.L2Norm)
    assert h.scale == 10.0


@pytest.mark.parametrize(
    "func",
    [
        functional.ZeroFunctional(),
        functional.SeparableFunctional((functional.ZeroFunctional(), functional.ZeroFunctional())),
        functional.ComposedFunctional(functional.ZeroFunctional(), linop.Identity((4,))),
        functional.FunctionalSum(functional.ZeroFunctional(), functional.ZeroFunctional()),
    ],
)
def test_repr_str(func):
    fname = str(func)
    frepr = repr(func)
    assert fname in frepr
    assert "has_eval:" in frepr
    assert "has_prox:" in frepr
