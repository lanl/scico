import subprocess
import sys
import textwrap

# Run in a subprocess, started fresh rather than via pytest, so that the
# multi-device count requested below via XLA_FLAGS takes effect: pytest's
# own conftest.py already imports scico by the time any test module runs,
# which initializes jax's backend (with its default, single-device count)
# too early for a module-level `os.environ["XLA_FLAGS"] = ...` in a test
# file to have any effect.
_SCRIPT = textwrap.dedent("""
    import os

    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"

    import numpy as np

    import jax
    from jax.sharding import AxisType, NamedSharding
    from jax.sharding import PartitionSpec as P

    import scico
    from scico import linop, loss

    assert jax.device_count() == 4

    # A LinearOperator mimicking the structure of, e.g.,
    # linop.xray.astra.XRayTransform3D: a self-adjoint, sharded,
    # host-callback-based linear operator. jax.pure_callback can't be
    # differentiated directly, so its gradient is supplied via
    # jax.custom_vjp, as for the real astra-based operators.
    mesh = jax.make_mesh((jax.device_count(),), ("a",), axis_types=(AxisType.Auto,))
    sharding = NamedSharding(mesh, P("a"))
    shape = (16,)
    cpu_dev = jax.devices("cpu")[0]

    def fn(x):
        def f(x):
            return 2.0 * np.asarray(x)

        y = jax.pure_callback(
            f, jax.ShapeDtypeStruct(shape, x.dtype), jax.device_put(x, device=cpu_dev)
        )
        return jax.device_put(y, device=sharding)

    eval_fn = jax.custom_vjp(fn)
    eval_fn.defvjp(lambda x: (fn(x), None), lambda _, y: (fn(y),))
    A = linop.LinearOperator(
        input_shape=shape, output_shape=shape, eval_fn=eval_fn, adj_fn=eval_fn
    )

    x0 = jax.device_put(np.ones(shape, dtype=np.float32), device=sharding)
    y = A(x0)
    f = loss.SquaredL2Loss(y=y, A=A)

    # Reference value from the unjitted gradient, which is unaffected by
    # the bug (its result is correctly sharded).
    g_ref = scico.grad(f.__call__)(x0)

    # f.grad goes through Functional._set_grad's jax.jit-wrapped gradient.
    # Before the fix, this could return a result whose sharding was valid
    # for inspection, but unusable in a later computation (the `1.0 * g`
    # below raised a TypeError).
    g = f.grad(x0)
    result = np.array(1.0 * g)
    np.testing.assert_allclose(result, np.array(1.0 * g_ref))
    print("OK")
    """)


def test_grad_sharding_host_callback_operator():
    """`Functional.grad` must return a usably-sharded result.

    Regression test for the case of a jitted `Functional.grad` (see
    `Functional._set_grad`) applied to a loss that depends on a sharded
    `LinearOperator` implemented via a host callback: jax's automatic
    partitioner lost track of the operator's sharding across the
    callback, causing the jitted gradient to come back committed to a
    single device in a form that could not be used in a subsequent
    sharded computation.
    """
    proc = subprocess.run(
        [sys.executable, "-c", _SCRIPT], capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0 and "OK" in proc.stdout, proc.stdout + proc.stderr
