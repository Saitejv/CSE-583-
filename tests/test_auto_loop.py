import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_unroll.auto_loop import auto_fori_loop, precompute_fori_loop
from jax_unroll.model import LogCosts
from jax_unroll.schema import FACTORS, FEATURE_VERSION
from jax_unroll.selector import DecisionEngine


def step(i, carry):
    return {"values": (carry["values"][0] * 0.5 + i, carry["values"][1] + i)}


@pytest.mark.parametrize("options,factor", [
    ({}, 1),
    ({"force_factor": 3}, 3),
    ({"force_factor": 4, "disable": True}, 1),
    ({"unroll": True}, 17),
])
def test_static_pytree_and_unroll_only(options, factor):
    def native(carry):
        return jax.lax.fori_loop(-3, 14, step, carry)

    def wrapped(carry):
        return auto_fori_loop(-3, 14, step, carry, **options)

    carry = {"values": (jnp.arange(3, dtype=jnp.float32), jnp.int32(2))}
    expected = jax.jit(native)(carry)
    actual = jax.jit(wrapped)(carry)
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    jax.tree.map(np.testing.assert_array_equal, actual, expected)
    graph = str(jax.make_jaxpr(native)(carry))
    assert str(jax.make_jaxpr(wrapped)(carry)) == graph.replace("unroll=1\n", f"unroll={factor}\n")


def test_dynamic_and_empty_loops_use_native():
    def dynamic(stop, value):
        return auto_fori_loop(2, stop, lambda i, x: x + i, value, force_factor=8)

    assert jax.jit(dynamic)(6, 0) == 14
    graph = jax.make_jaxpr(dynamic)(6, 0).jaxpr
    assert [eq.primitive.name for eq in graph.eqns] == ["while"]
    assert auto_fori_loop(4, 2, lambda i, x: x + i, 7, force_factor=8) == 7


def test_engine_runs_native_loop_once_when_jit_is_disabled():
    def load_model():
        pytest.fail("the compiled cost model is unused with jit disabled")

    engine = DecisionEngine(model_loader=load_model)
    calls = []

    def body(i, carry):
        calls.append(i)
        return carry + i

    with jax.disable_jit():
        assert auto_fori_loop(0, 16, body, 0, engine=engine, R=5000) == 120

    assert calls == list(range(16))


def test_static_reverse_mode_and_closure_over_jit_input():
    @jax.jit
    def run(values):
        return auto_fori_loop(0, values.size, lambda i, acc: acc + values[i] ** 2, 0.,
                              force_factor=2)

    values = jnp.arange(7, dtype=jnp.float32)
    np.testing.assert_array_equal(jax.grad(run)(values), 2 * values)


def test_override_validation():
    with pytest.raises(ValueError, match="positive integer"):
        auto_fori_loop(0, 4, step, None, force_factor=0)
    with pytest.raises(ValueError, match="only one"):
        auto_fori_loop(0, 4, step, None, force_factor=2, unroll=True)


def test_engine_reuses_decision_and_outer_jit_specialization():
    class Model:
        version = "test"
        backend = jax.default_backend()
        feature_version = FEATURE_VERSION
        jax_versions = (jax.__version__, jax.lib.__version__)
        predictions = 0

        def supports(self, features):
            return features["trip_count"] == 16

        def predict_candidates(self, features):
            self.predictions += 1
            return {f: LogCosts(0., 0. if f == 4 else 1.) for f in FACTORS}

    model = Model()
    engine = DecisionEngine(model)
    traces = []

    @jax.jit
    def run(values):
        traces.append(values.shape)
        return auto_fori_loop(0, 16, lambda i, acc: acc + values, values, engine=engine, B=5, R=100)

    values = jnp.ones((2,), dtype=jnp.float32)
    np.testing.assert_array_equal(run(values), 17 * values)
    np.testing.assert_array_equal(run(2 * values), 34 * values)
    assert traces == [(2,)]
    assert model.predictions == 1
    graph = str(jax.make_jaxpr(run.__wrapped__)(values))
    assert "unroll=4" in graph
    assert model.predictions == 1

    graph = str(jax.make_jaxpr(
        lambda x: auto_fori_loop(0, 5, lambda i, carry: carry + i, x, engine=engine)
    )(values))
    assert "unroll=1" in graph
    assert model.predictions == 1


def test_shared_body_trace_respects_bounds_and_abstract_carry():
    class Model:
        version = "test-shared-body"
        backend = jax.default_backend()
        feature_version = FEATURE_VERSION
        jax_versions = (jax.__version__, jax.lib.__version__)

        def supports(self, features):
            return True

        def predict_candidates(self, features):
            return {f: LogCosts(0., -1. if f == 2 else 0.) for f in FACTORS}

    engine = DecisionEngine(Model())

    def body(i, carry):
        return carry + i

    for start, initial in [(-2, jnp.float32(0)), (3, jnp.float32(0)), (3, jnp.zeros(4, dtype=jnp.int32))]:
        wrapped = lambda carry: auto_fori_loop(start, start + 8, body, carry, engine=engine, R=100)
        native = lambda carry: jax.lax.fori_loop(start, start + 8, body, carry, unroll=2)
        assert str(jax.make_jaxpr(wrapped)(initial)) == str(jax.make_jaxpr(native)(initial))
        np.testing.assert_array_equal(jax.jit(wrapped)(initial), jax.jit(native)(initial))


def test_throughput_policy_uses_the_same_body_and_respects_budget():
    class Model:
        version = "test-throughput"
        backend = jax.default_backend()
        feature_version = FEATURE_VERSION
        jax_versions = (jax.__version__, jax.lib.__version__)

        def supports(self, features):
            return True

        def predict_candidates(self, features):
            return {f: LogCosts(3, -1) if f == 4 else LogCosts(0, 0) for f in FACTORS}

    engine = DecisionEngine(Model())
    carry = {"values": (jnp.ones(2), jnp.int32(2))}
    native = str(jax.make_jaxpr(lambda x: jax.lax.fori_loop(-3, 14, step, x))(carry))
    for options, expected in [({}, 1), ({"throughput_only": True}, 4),
                              ({"throughput_only": True, "B": 5}, 1)]:
        def run(x):
            return auto_fori_loop(-3, 14, step, x, engine=engine, **options)

        actual = str(jax.make_jaxpr(run)(carry))
        assert actual == native.replace("unroll=1\n", f"unroll={expected}\n")


@pytest.mark.parametrize("limit", [0, 1, 1024])
def test_precomputed_pytree_with_remainder_and_reverse_mode(limit):
    def run(values, start):
        def prepare(i):
            return {"value": values[i + 3], "index": i}

        def update(carry, data):
            return carry * 0.5 + data["value"] ** 2 + data["index"]

        return precompute_fori_loop(-3, 4, prepare, update, start, unroll=4, max_precompute_bytes=limit)

    def reference(values, start):
        return jax.lax.fori_loop(-3, 4, lambda i, c: c * 0.5 + values[i + 3] ** 2 + i, start)

    values = jnp.arange(7, dtype=jnp.float32)
    np.testing.assert_array_equal(jax.jit(run)(values, 0.), reference(values, 0.))
    np.testing.assert_array_equal(jax.grad(run)(values, 0.), jax.grad(reference)(values, 0.))


def test_precompute_respects_memory_cap_and_empty_range():
    def run(values, start, stop, limit):
        return precompute_fori_loop(
            start, stop, lambda i: values[i], jnp.add, 0.,
            max_precompute_bytes=limit,
        )

    values = jnp.arange(8, dtype=jnp.float32)
    buffered = jax.make_jaxpr(lambda x: run(x, 0, 8, 32))(values)
    fallback = jax.make_jaxpr(lambda x: run(x, 0, 8, 31))(values)
    assert len(buffered.jaxpr.eqns[-1].params["ft_in"].unpack()[2]) == 1
    assert len(fallback.jaxpr.eqns[-1].params["ft_in"].unpack()[2]) == 0
    assert run(values, 4, 1, 32) == 0
    with pytest.raises(ValueError, match="must be nonnegative"):
        run(values, 0, 8, -1)


def test_direct_scan_bind_handles_duplicate_leaf_and_empty_carry():
    from jax_unroll import cost_aware_engine

    engine = cost_aware_engine()

    @jax.jit
    def dup_run(init):
        return auto_fori_loop(
            0, 64, lambda i, c: {"a": c["a"] * 0.99 + i * 0.01, "b": c["a"]}, init,
            engine=engine, R=5_000, B=125,
        )

    @jax.jit
    def dup_ref(init):
        return jax.lax.fori_loop(
            0, 64, lambda i, c: {"a": c["a"] * 0.99 + i * 0.01, "b": c["a"]}, init,
        )

    init = {"a": jnp.float32(1.0), "b": jnp.float32(2.0)}
    actual = dup_run(init)
    expected = dup_ref(init)
    np.testing.assert_allclose(actual["a"], expected["a"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(actual["b"], expected["b"], rtol=1e-5, atol=1e-5)
    assert jax.jit(lambda u: auto_fori_loop(0, 16, lambda i, _: (), u, engine=engine, R=5_000))(()) == ()


def test_dynamic_trace_supports_grad_vmap_and_nested_fori():
    from jax_unroll import cost_aware_engine

    engine = cost_aware_engine()

    @jax.jit
    @jax.grad
    def grad_fn(vals):
        return auto_fori_loop(0, 32, lambda i, c: c * 0.9 + vals[i % 8], 0.0, engine=engine, R=5_000)

    @jax.jit
    @jax.grad
    def grad_ref(vals):
        return jax.lax.fori_loop(0, 32, lambda i, c: c * 0.9 + vals[i % 8], 0.0)

    vals = jnp.arange(8, dtype=jnp.float32)
    np.testing.assert_allclose(grad_fn(vals), grad_ref(vals), rtol=1e-5, atol=1e-5)

    @jax.jit
    @jax.vmap
    def vmap_fn(row):
        return auto_fori_loop(0, 16, lambda i, c: c + row[i % 4], jnp.float32(0.0), engine=engine, R=5_000)

    @jax.jit
    @jax.vmap
    def vmap_ref(row):
        return jax.lax.fori_loop(0, 16, lambda i, c: c + row[i % 4], jnp.float32(0.0))

    mat = jnp.arange(12, dtype=jnp.float32).reshape(3, 4)
    np.testing.assert_allclose(vmap_fn(mat), vmap_ref(mat), rtol=1e-5, atol=1e-5)

    @jax.jit
    def nested_fn(grid):
        def outer(i, acc):
            return auto_fori_loop(0, 8, lambda j, s: s + grid[i % 4, j % 4], acc, engine=engine, R=5_000)
        return auto_fori_loop(0, 4, outer, jnp.float32(0.0), engine=engine, R=5_000)

    @jax.jit
    def nested_ref(grid):
        def outer(i, acc):
            return jax.lax.fori_loop(0, 8, lambda j, s: s + grid[i % 4, j % 4], acc)
        return jax.lax.fori_loop(0, 4, outer, jnp.float32(0.0))

    grid = jnp.arange(16, dtype=jnp.float32).reshape(4, 4)
    np.testing.assert_allclose(nested_fn(grid), nested_ref(grid), rtol=1e-5, atol=1e-5)
