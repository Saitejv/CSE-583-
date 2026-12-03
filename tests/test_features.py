from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

from benchmarks.workloads import build_workload
from jax_unroll import features as feature_module
from jax_unroll.features import (
    FEATURE_COLUMNS,
    FeatureExtractionError,
    extract_features,
    extract_features_from_workload,
    extract_loop_body,
)


def _features(name: str, trip: int, factor: int):
    workload = build_workload(name, trip, factor)
    return workload, extract_features_from_workload(workload)


def test_feature_columns_match_feature_dict():
    _, features = _features("scalar_recurrence", 16, 1)
    assert tuple(features) == FEATURE_COLUMNS
    assert len(set(FEATURE_COLUMNS)) == len(FEATURE_COLUMNS)
    json.dumps(features, default=str)


def test_reused_body_analysis_preserves_layout_and_context(monkeypatch):
    analyze = feature_module._static_loop_features
    kinds = []

    def count(loop):
        kinds.append(loop.loop_kind)
        return analyze(loop)

    monkeypatch.setattr(feature_module, "_static_loop_features", count)
    closed = jax.make_jaxpr(lambda x: lax.fori_loop(0, 17, lambda i, v: v + i, x))(np.float32(0))
    options = {"closed_jaxpr": closed, "loop_kind": "fori_loop"}
    first = extract_features(**options, trip_count=17, factor=1, device="first", R=10)
    body_hash = first["body_hash"]
    first["body_hash"] = "modified"
    second = extract_features(**options, trip_count=17, factor=4, device="second", B=12)
    scan = extract_features(closed_jaxpr=closed, loop_kind="scan", trip_count=17, factor=4)

    assert kinds == ["fori_loop", "scan"]
    assert second["body_hash"] == scan["body_hash"] == body_hash
    assert second["unrolled_equations"] == 4 * first["num_equations"]
    assert second["remainder"] == 1 and second["R"] is None and second["B"] == 12
    assert second["device"] == "second" and first["device"] == "first"
    assert scan["carry_bytes"] > second["carry_bytes"]


def test_scalar_recurrence_known_features():
    _, features = _features("scalar_recurrence", 16, 1)

    assert features["loop_kind"] == "scan"
    assert features["loop_primitive"] == "scan"
    assert features["num_consts"] == 0
    assert features["num_carry"] == 1
    assert features["num_loop_carried"] == 1
    assert features["num_xs"] == 1
    assert features["num_invars"] == 2
    assert features["num_outvars"] == 1
    assert features["num_equations"] == 2
    assert features["eq_elementwise"] == 2
    assert features["eq_dot"] == features["eq_reduce"] == 0
    assert features["eq_gather_scatter"] == features["eq_convert"] == 0
    assert features["eq_other"] == 0
    assert features["carry_bytes"] == 4
    assert features["carry_elements"] == 1
    assert features["input_bytes"] == 8
    assert features["max_tensor_bytes"] == 4
    assert features["carry_shapes"] == "[[]]"
    assert features["remainder"] == 0
    assert features["divides_evenly"] is True
    assert features["has_tail"] is False
    assert features["full_chunks"] == 16
    assert features["unrolled_equations"] == 2
    assert features["equations_per_iteration"] == 2
    assert features["longest_path"] == 2
    assert features["dependence_density"] == 0.5
    assert features["dtype_bits"] == 32
    assert features["dtypes"] == '["float32"]'
    assert len(features["body_hash"]) == 16
    assert features["extraction_ms"] > 0
    assert features["B"] is None
    assert features["R"] is None


def test_remainder_and_unrolled_features():
    _, features = _features("elementwise_sine", 100, 8)

    assert features["trip_count"] == 100
    assert features["factor"] == 8
    assert features["full_chunks"] == 12
    assert features["remainder"] == 4
    assert features["remainder_ratio"] == pytest.approx(0.04)
    assert features["divides_evenly"] is False
    assert features["has_tail"] is True
    assert features["factor_over_trip"] == pytest.approx(0.08)
    assert features["unrolled_equations"] == features["num_equations"] * 8
    assert features["carry_bytes"] == 1024 * 4


def test_operation_mix_for_reduction_dot_and_indexed_workloads():
    _, reduction = _features("reduction_vector", 16, 1)
    assert reduction["eq_reduce"] == 1
    assert reduction["eq_elementwise"] == 2
    assert reduction["eq_dot"] == 0
    assert reduction["num_consts"] == 1
    assert reduction["const_bytes"] == 1024 * 4

    _, matvec = _features("dense_matvec", 16, 1)
    assert matvec["eq_dot"] == 1
    assert matvec["eq_elementwise"] == 1
    assert matvec["flops_proxy"] > 0

    _, indexed = _features("indexed_update", 16, 1)
    assert indexed["eq_gather_scatter"] == 2
    assert indexed["eq_elementwise"] >= 2
    assert indexed["dtype_bits"] == 32
    assert "int32" in indexed["dtypes"]


def test_fori_loop_features_exclude_counter_from_state():
    _, features = _features("jacobi_solver", 16, 1)

    assert features["loop_kind"] == "fori_loop"
    assert features["loop_primitive"] == "scan"
    assert features["num_consts"] == 1
    assert features["num_carry"] == 2
    assert features["num_loop_carried"] == 1
    assert features["num_xs"] == 0
    assert features["carry_bytes"] == 32 * 32 * 4
    assert features["carry_elements"] == 32 * 32
    assert features["divides_evenly"] is True
    assert features["eq_other"] >= 1


def test_scan_and_equivalent_fori_loop_parity():
    width = 8
    xs = jnp.arange(16 * width, dtype=jnp.float32).reshape((16, width))

    def step(carry, x):
        return jnp.sin(carry + x), None

    def scan_fn(init, xs_val):
        carry, _ = lax.scan(step, init, xs_val, unroll=1)
        return carry

    x0 = xs[0]

    def fori_body(_i, carry):
        return jnp.sin(carry + x0)

    def fori_fn(init):
        return lax.fori_loop(0, 16, fori_body, init, unroll=1)

    init = jnp.zeros((width,), dtype=jnp.float32)
    scan_features = extract_features(
        scan_fn, (init, xs), loop_kind="scan", trip_count=16, factor=1
    )
    fori_features = extract_features(
        fori_fn, (init,), loop_kind="fori_loop", trip_count=16, factor=1
    )

    assert scan_features["carry_bytes"] == fori_features["carry_bytes"]
    assert scan_features["carry_elements"] == fori_features["carry_elements"]
    assert scan_features["num_loop_carried"] == fori_features["num_loop_carried"]
    assert scan_features["max_tensor_bytes"] == fori_features["max_tensor_bytes"]
    assert scan_features["eq_dot"] == fori_features["eq_dot"] == 0
    assert scan_features["eq_reduce"] == fori_features["eq_reduce"] == 0
    assert (
        fori_features["eq_elementwise"]
        == scan_features["eq_elementwise"] + 1  # i + 1 counter update
    )
    assert scan_features["loop_primitive"] == "scan"
    assert fori_features["loop_primitive"] == "scan"
    assert scan_features["body_hash"] != fori_features["body_hash"]


def test_extraction_does_not_compile_or_lower(monkeypatch):
    def _forbidden(*args, **kwargs):
        raise AssertionError("feature extraction must not compile candidates")

    monkeypatch.setattr(jax, "jit", _forbidden)

    workload = build_workload("elementwise_sine", 64, 4)
    features = extract_features_from_workload(workload)
    assert features["num_equations"] > 0


def test_extraction_is_deterministic():
    workload = build_workload("indexed_update", 64, 2)
    first = extract_features_from_workload(workload)
    second = extract_features_from_workload(workload)

    assert first["body_hash"] == second["body_hash"]
    for column in FEATURE_COLUMNS:
        if column == "extraction_ms":
            continue
        assert first[column] == second[column], column


def test_extract_loop_body_without_loop_raises():
    with pytest.raises(FeatureExtractionError, match="no scan/while loop"):
        extract_features(
            lambda x: x + 1.0, (jnp.float32(0.0),), trip_count=16, factor=1
        )


def test_jitted_function_loop_is_found():
    width = 8

    def step(carry, x):
        return jnp.sin(carry + x), None

    def fn(init, xs_val):
        carry, _ = lax.scan(step, init, xs_val, unroll=2)
        return carry

    args = (
        jnp.zeros((width,), dtype=jnp.float32),
        jnp.ones((16, width), dtype=jnp.float32),
    )
    plain = extract_features(fn, args, loop_kind="scan", trip_count=16, factor=2)
    jitted = extract_features(
        jax.jit(fn), args, loop_kind="scan", trip_count=16, factor=2
    )

    assert jitted["loop_primitive"] == "scan"
    for column in FEATURE_COLUMNS:
        if column == "extraction_ms":
            continue
        assert jitted[column] == plain[column], column


def test_scan_kind_requested_for_dynamic_loop_raises():
    def body(i, carry):
        return carry + 1.0

    def dynamic_fn(carry):
        upper = jnp.asarray(16)
        return lax.fori_loop(0, upper, body, carry)

    with pytest.raises(FeatureExtractionError, match="dynamic trip counts"):
        extract_features(
            dynamic_fn,
            (jnp.zeros((4,), dtype=jnp.float32),),
            loop_kind="scan",
            trip_count=16,
            factor=1,
        )


def test_raw_while_loop_counts_carry_without_requested_kind():
    def fn(carry):
        def body(c):
            a, b = c
            return (a + 1.0, b * 2.0)

        return lax.while_loop(lambda c: c[0] < 10, body, carry)

    args = ((jnp.float32(0.0), jnp.ones(4)),)
    inferred = extract_features(fn, args, trip_count=16, factor=1)
    explicit = extract_features(fn, args, loop_kind="while", trip_count=16, factor=1)

    assert inferred["loop_kind"] == "while"
    for features in (inferred, explicit):
        assert features["loop_primitive"] == "while"
        assert features["num_carry"] == 2
        assert features["num_loop_carried"] == 2
        assert features["carry_bytes"] == 4 + 4 * 4
        assert features["output_bytes"] == 4 + 4 * 4


def test_single_carry_while_loop_is_not_treated_as_fori_counter():
    def fn(carry):
        return lax.while_loop(lambda c: c < 10, lambda c: c + 1.0, carry)

    features = extract_features(
        fn, (jnp.float32(0.0),), trip_count=16, factor=1
    )
    assert features["loop_kind"] == "while"
    assert features["num_loop_carried"] == 1
    assert features["carry_bytes"] == 4
    assert features["output_bytes"] == 4


def test_unrequested_kind_reports_traced_primitive():
    # A static-bound fori_loop traces to scan; with no requested kind the
    # reported kind is the traced primitive and the carry is counted as-is,
    # so the counter stays in the (upper-bound) loop-carried state.
    def fn(init):
        return lax.fori_loop(0, 16, lambda i, c: c + 1.0, init)

    features = extract_features(fn, (jnp.zeros(4,),), trip_count=16, factor=1)
    assert features["loop_kind"] == "scan"
    assert features["loop_primitive"] == "scan"
    assert features["num_loop_carried"] == features["num_carry"]


def test_dynamic_fori_loop_strips_counter_when_requested():
    def fn(carry):
        upper = jnp.asarray(16)
        return lax.fori_loop(0, upper, lambda i, c: c + 1.0, carry)

    loop = extract_loop_body(fn, (jnp.zeros(4,),), loop_kind="fori_loop")
    features = extract_features(
        fn, (jnp.zeros(4,),), loop_kind="fori_loop", trip_count=16, factor=1
    )
    assert loop.loop_primitive == "while"
    assert features["loop_primitive"] == "while"
    # The leading counter is stripped; any remaining bound scalars leave
    # num_loop_carried as an upper bound (documented for dynamic loops).
    assert features["num_loop_carried"] == features["num_carry"] - 1


def test_multiple_loops_raise():
    def fn(init, xs):
        c1, _ = lax.scan(lambda c, x: (c + x, None), init, xs)
        c2, _ = lax.scan(lambda c, x: (c * x, None), c1, xs)
        return c2

    args = (jnp.zeros(4,), jnp.ones((8, 4)))
    with pytest.raises(FeatureExtractionError, match="exactly one"):
        extract_features(fn, args, trip_count=16, factor=1)
    with pytest.raises(FeatureExtractionError, match="exactly one"):
        extract_loop_body(fn, args)


def test_bare_scan_body_separates_xs_from_carry():
    width = 4

    def step(carry, x):
        return carry + x, None

    features = extract_features(
        body_fn=step,
        body_args=(jnp.zeros((width,)), jnp.ones((width,))),
        loop_kind="scan",
        trip_count=16,
        factor=2,
        body_num_xs=1,
    )
    assert features["loop_primitive"] == "body"
    assert features["num_carry"] == 1
    assert features["num_loop_carried"] == 1
    assert features["num_xs"] == 1
    assert features["carry_bytes"] == width * 4
    assert features["xs_bytes"] == width * 4

    with pytest.raises(ValueError, match="body_num_consts \\+ body_num_xs"):
        extract_features(
            body_fn=step,
            body_args=(jnp.zeros((width,)), jnp.ones((width,))),
            loop_kind="scan",
            trip_count=16,
            factor=2,
            body_num_xs=3,
        )


def test_bare_body_extraction():
    width = 4

    def fori_body(i, carry):
        return carry + i.astype(jnp.float32)

    features = extract_features(
        body_fn=fori_body,
        body_args=(jnp.int32(0), jnp.zeros((width,), dtype=jnp.float32)),
        loop_kind="fori_loop",
        trip_count=16,
        factor=2,
    )
    assert features["loop_kind"] == "fori_loop"
    assert features["loop_primitive"] == "body"
    assert features["num_loop_carried"] == 1
    assert features["carry_bytes"] == width * 4
    assert features["num_equations"] >= 1

    loop = extract_loop_body(
        body_fn=lambda c, x: (c + x, None),
        body_args=(jnp.zeros((width,)), jnp.zeros((width,))),
        loop_kind="scan",
    )
    assert loop.source == "body"
    assert loop.num_carry == 2
    assert loop.num_xs == 0


def test_context_arguments_are_recorded():
    workload = build_workload("scalar_recurrence", 16, 1)
    features = extract_features_from_workload(workload, B=12.5, R=1000)
    assert features["B"] == 12.5
    assert features["R"] == 1000
    assert features["backend"] == jax.default_backend()
    assert features["device"] == str(jax.devices()[0])


def test_invalid_arguments_are_rejected():
    with pytest.raises(ValueError, match="trip_count must be positive"):
        extract_features(lambda x: x, (np.zeros(1),), trip_count=0, factor=1)
    with pytest.raises(ValueError, match="factor must be positive"):
        extract_features(lambda x: x, (np.zeros(1),), trip_count=1, factor=0)
    with pytest.raises(ValueError, match="B must be non-negative"):
        extract_features(
            lambda x: x, (np.zeros(1),), trip_count=1, factor=1, B=-1
        )
    with pytest.raises(ValueError, match="loop_kind"):
        extract_features(
            lambda x: x,
            (np.zeros(1),),
            loop_kind="bogus",
            trip_count=1,
            factor=1,
        )


def test_bare_body_fori_loop_multi_carry():
    def multi_carry_body(i, carry):
        a, b = carry
        return a + i.astype(jnp.float32), b * 2.0

    features = extract_features(
        body_fn=multi_carry_body,
        body_args=(jnp.int32(0), (jnp.zeros(4, dtype=jnp.float32), jnp.zeros(8, dtype=jnp.float32))),
        loop_kind="fori_loop",
        trip_count=16,
        factor=2,
    )
    assert features["loop_kind"] == "fori_loop"
    assert features["loop_primitive"] == "body"
    assert features["num_loop_carried"] == 2
    assert features["carry_bytes"] == (4 + 8) * 4
    assert features["output_bytes"] == (4 + 8) * 4
    assert features["output_elements"] == 12
    assert features["output_shapes"] == "[[4],[8]]"


def test_fori_loop_empty_carry():
    def empty_carry_fn():
        return lax.fori_loop(0, 16, lambda i, _: (), ())

    features = extract_features(
        empty_carry_fn,
        (),
        loop_kind="fori_loop",
        trip_count=16,
        factor=1,
    )
    assert features["loop_kind"] == "fori_loop"
    assert features["num_loop_carried"] == 0
    assert features["carry_bytes"] == 0
    assert features["output_bytes"] == 0
    assert features["output_elements"] == 0
    assert features["output_shapes"] == "[]"


def test_jaxpr_fingerprint_and_memoized_body_hash_exact():
    from hashlib import sha256

    def trace_loop(coeff):
        return jax.make_jaxpr(
            lambda x: lax.fori_loop(0, 32, lambda i, c: c * coeff + jax.jit(lambda v: v * 0.5)(x[i]), jnp.float32(0.0))
        )(jnp.ones((32,), dtype=jnp.float32))

    lb_a = feature_module.extract_loop_body(closed_jaxpr=trace_loop(0.9), loop_kind="fori_loop")
    lb_b = feature_module.extract_loop_body(closed_jaxpr=trace_loop(0.9), loop_kind="fori_loop")
    lb_c = feature_module.extract_loop_body(closed_jaxpr=trace_loop(0.5), loop_kind="fori_loop")

    assert lb_a.jaxpr is not lb_b.jaxpr
    assert feature_module._jaxpr_fingerprint(lb_a.jaxpr) == feature_module._jaxpr_fingerprint(lb_b.jaxpr)
    assert feature_module._jaxpr_fingerprint(lb_a.jaxpr) != feature_module._jaxpr_fingerprint(lb_c.jaxpr)

    feat_a = feature_module._static_loop_features(lb_a)
    feat_b = feature_module._static_loop_features(lb_b)
    expected_hash = sha256(str(lb_a.jaxpr).encode("utf-8")).hexdigest()[:16]
    assert feat_a["body_hash"] == feat_b["body_hash"] == expected_hash

