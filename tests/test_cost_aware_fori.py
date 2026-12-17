from __future__ import annotations

import math
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from benchmarks.corpus.fori_workflows.cases import settings as wf_settings
from benchmarks.corpus.fori_scalar.cases import settings as scalar_settings
from jax_unroll import (
    CostAwareForiPredictor,
    DecisionEngine,
    FACTORS,
    FEATURE_VERSION,
    RiskAwarePolicy,
    auto_fori_loop,
    cost_aware_engine,
)
from jax_unroll.cost_aware_fori import DATA_PATH, frame_to_matrix, rich_fori_features, row_to_array, stack_factor_rows
from jax_unroll.features import extract_features, extract_loop_body
from jax_unroll.model import LogCosts, RiskLogCosts


def test_cost_aware_engine_deferred_load_and_bypass(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("bypass must not trace features or load the model")

    monkeypatch.setattr("jax_unroll.selector._extract_loop_features", forbidden)
    engine = DecisionEngine(
        model_loader=forbidden, payoff=RiskAwarePolicy(decision_ms=2.0, model_load_ms=3.0),
    )

    def loop_fn(x):
        return auto_fori_loop(0, 64, lambda i, c: c * 0.9 + x[i], jnp.float32(0), engine=engine, R=1, B=100)

    x = jnp.ones((64,), dtype=jnp.float32)
    assert "unroll=1\n" in str(jax.make_jaxpr(loop_fn)(x))

    # Neither tracing nor loading is needed if the policy overhead consumes the budget.
    def tight_budget(x):
        return auto_fori_loop(0, 64, lambda i, c: c * 0.9 + x[i], jnp.float32(0), engine=engine, R=5000, B=4)

    assert "unroll=1\n" in str(jax.make_jaxpr(tight_budget)(x))
    assert engine.decide(trip_count=64, R=5000, B=4).fallback_reason == "insufficient_budget"


def test_single_trace_exact_graph_and_grad_with_cost_aware_engine():
    trace_calls = []

    def body(i, carry):
        trace_calls.append(i)
        return {
            "acc": carry["acc"] * 0.95 + carry["vec"][i % 4],
            "vec": carry["vec"],
            "step": carry["step"] + 1,
        }

    engine = cost_aware_engine()
    assert engine.model is None
    carry = {"acc": jnp.float32(0.0), "vec": jnp.arange(4, dtype=jnp.float32), "step": jnp.int32(0)}

    def wrapped(c):
        return auto_fori_loop(0, 2048, body, c, engine=engine, R=5000, B=125)

    def native(c, factor):
        return jax.lax.fori_loop(0, 2048, body, c, unroll=factor)

    wrapped_jaxpr = str(jax.make_jaxpr(wrapped)(carry))
    assert len(trace_calls) == 1
    assert engine.model is not None

    chosen = next(f for f in FACTORS if f"unroll={f}\n" in wrapped_jaxpr)
    assert wrapped_jaxpr == str(jax.make_jaxpr(lambda c: native(c, chosen))(carry))

    actual = jax.jit(wrapped)(carry)
    expected = jax.jit(lambda c: native(c, chosen))(carry)
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5), actual, expected)

    @jax.jit
    def grad_wrapped(vals):
        return auto_fori_loop(0, 256, lambda i, a: a + vals[i % 16] ** 2, jnp.float32(0), engine=engine, R=5000, B=125)

    @jax.jit
    def grad_native(vals):
        return jax.lax.fori_loop(0, 256, lambda i, a: a + vals[i % 16] ** 2, jnp.float32(0))

    vals = jnp.arange(16, dtype=jnp.float32)
    np.testing.assert_allclose(jax.grad(grad_wrapped)(vals), jax.grad(grad_native)(vals), rtol=1e-5, atol=1e-5)


def test_risk_aware_policy_validation_and_safety_gates():
    base = {
        1: RiskLogCosts(math.log(20), math.log(100), log_wr_q80=0.0, p_harm=0.0),
        2: RiskLogCosts(math.log(22), math.log(50), log_wr_q80=-0.3, p_harm=0.05),
        4: RiskLogCosts(math.log(25), math.log(30), log_wr_q80=0.10, p_harm=0.10),  # fails q80_gate
        8: RiskLogCosts(math.log(28), math.log(20), log_wr_q80=-0.4, p_harm=0.50),  # fails harm_gate
    }
    policy = RiskAwarePolicy(decision_ms=1.0, cold_margin=1.05, q80_gate=0.02, harm_gate=0.35)
    assert policy.choose(base, R=1000, B=100) == 2
    with_load = replace(policy, model_load_ms=3.0)
    assert policy.choose(base, R=1000, B=26) == 2
    assert with_load.choose(base, R=1000, B=26) == 1
    assert with_load.choose(base, R=1000, B=28) == 2
    assert policy.choose(base, R=1000, B=24.0) == 1  # 22 * 1.05 = 23.1 > 23.0 (= B - decision_ms)
    assert policy.choose(base, R=2, B=100) == 1  # 2.0ms compile increase + 1ms overhead > 0.05ms savings

    # Fallback compatibility when plain LogCosts are supplied without q80/p_harm fields
    plain = {f: LogCosts(v.log_cold_ms, v.log_warm_us) for f, v in base.items()}
    assert policy.choose(plain, R=1000, B=100) in FACTORS[1:]

    for bad in (
        dict(min_calls=1), dict(small_min_calls=1), dict(small_min_calls=True),
        dict(large_carry_bytes=-1), dict(large_carry_bytes=True),
        dict(decision_ms=-0.1), dict(cold_margin=0.9),
        dict(q80_weight=1.2), dict(harm_gate=-0.1), dict(q80_gate=math.nan),
    ):
        with pytest.raises(ValueError):
            replace(policy, **bad)

    defaults = RiskAwarePolicy()
    assert defaults.decision_ms == pytest.approx(1.2)
    assert defaults.small_min_calls == 800
    assert defaults.large_carry_bytes == 2048
    assert not defaults.needs_forecast(1, None)
    assert not defaults.needs_forecast(300, jnp.float32(0.0))
    assert defaults.needs_forecast(300, jnp.zeros((32, 32), dtype=jnp.float32))
    assert defaults.needs_forecast(300, None)
    assert defaults.needs_forecast(800, jnp.float32(0.0))


def test_retraced_fori_body_reuses_exact_decision(monkeypatch):
    def body(i, carry):
        return 0.95 * carry + i

    def trace(trip, step=body):
        def run(carry):
            return jax.lax.fori_loop(0, trip, step, carry)

        return jax.make_jaxpr(run)(jnp.float32(0))

    engine = cost_aware_engine()
    first = trace(256)
    retraced = trace(256)
    assert first.jaxpr is not retraced.jaxpr
    assert extract_loop_body(closed_jaxpr=first).jaxpr is extract_loop_body(closed_jaxpr=retraced).jaxpr
    context = {"loop_kind": "fori_loop", "trip_count": 256, "R": 5000}
    expected = engine.decide(closed_jaxpr=first, **context)
    assert expected.signature is not None and not expected.cache_hit and expected.fallback_reason is None

    def forbidden(*args, **kwargs):
        pytest.fail("an exact body cache hit must skip feature extraction")

    with monkeypatch.context() as patch:
        patch.setattr("jax_unroll.selector._extract_loop_features", forbidden)
        assert engine.decide(closed_jaxpr=retraced, **context) == replace(expected, cache_hit=True)

    equivalent = trace(256, lambda i, carry: 0.95 * carry + i)
    assert extract_loop_body(closed_jaxpr=first).jaxpr is not extract_loop_body(closed_jaxpr=equivalent).jaxpr
    with monkeypatch.context() as patch:
        patch.setattr(CostAwareForiPredictor, "loop_features", staticmethod(forbidden))
        assert engine.decide(closed_jaxpr=equivalent, **context) == replace(expected, cache_hit=True)

    # The same forecast serves a changed budget and horizon, while the factor
    # decision is stored separately for each context.
    other_context = {**context, "R": 10000, "B": 20}
    other_expected = cost_aware_engine().decide(closed_jaxpr=retraced, **other_context)
    with monkeypatch.context() as patch:
        patch.setattr(CostAwareForiPredictor, "loop_features", staticmethod(forbidden))
        patch.setattr(CostAwareForiPredictor, "predict_for_risk", forbidden)
        assert engine.decide(closed_jaxpr=retraced, **other_context) == other_expected
        assert engine.decide(closed_jaxpr=retraced, **other_context) == replace(other_expected, cache_hit=True)

    longer_trace = trace(513)
    assert extract_loop_body(closed_jaxpr=longer_trace).jaxpr is extract_loop_body(closed_jaxpr=first).jaxpr
    longer_context = {**context, "closed_jaxpr": longer_trace, "trip_count": 513}
    longer_expected = cost_aware_engine().decide(**longer_context)
    with monkeypatch.context() as patch:
        patch.setattr("jax_unroll.selector._extract_loop_features", forbidden)
        patch.setattr(CostAwareForiPredictor, "loop_features", staticmethod(forbidden))
        longer = engine.decide(**longer_context)
    assert longer == longer_expected
    assert longer.signature == replace(expected.signature, trip_count=513)

    # Revisiting a prior trip with a new horizon still has its own forecast.
    return_context = {**context, "closed_jaxpr": retraced, "R": 7500}
    return_expected = cost_aware_engine().decide(**return_context)
    with monkeypatch.context() as patch:
        patch.setattr(CostAwareForiPredictor, "predict_for_risk", forbidden)
        assert engine.decide(**return_context) == return_expected


def test_row_to_array_matches_frame_to_matrix_and_series_inputs():
    model = CostAwareForiPredictor.load()
    rows = []
    for spec, size, trip in wf_settings("test")[:2] + scalar_settings("test")[:2]:
        wl = spec.build(trip, 1, size)
        feat = extract_features(
            wl.fn, wl.args, trip_count=trip, loop_kind="fori_loop", factor=1,
            feature_block=rich_fori_features,
        )
        assert model.supports(feat)
        rows.append(feat)
    frame = pd.DataFrame(rows)
    mat = frame_to_matrix(frame)
    batched = stack_factor_rows(mat, frame, FACTORS)
    for i, row in enumerate(rows):
        x = row_to_array(row)
        np.testing.assert_allclose(x, mat[i], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(stack_factor_rows(x, row, FACTORS), batched[i::len(rows)], rtol=1e-12, atol=1e-12)
        p_dict = model.predict_candidates(row)
        p_series = model.predict_candidates(frame.iloc[i])
        for factor in FACTORS:
            assert p_dict[factor] == p_series[factor]
        first_eligible = min(p_dict[factor].log_wr_q80 for factor in FACTORS[1:])
        assert model.predict_for_risk(row, q80_gate=first_eligible) == p_dict
        assert model.predict_for_risk(row, q80_gate=math.nextafter(first_eligible, -math.inf)) is None

    malformed = {**rows[0], "trip_count": 0, "last_dim_max": math.inf, "dependence_density": math.nan}
    with np.errstate(divide="ignore", invalid="ignore"):
        np.testing.assert_array_equal(row_to_array(malformed), frame_to_matrix(pd.DataFrame([malformed]))[0])

    assert not model.supports({**rows[0], "trip_count": 8})
    assert not model.supports({**rows[0], "loop_kind": "scan"})
    assert model.feature_version == FEATURE_VERSION


def test_load_compressed_cost_aware_model(tmp_path):
    path = tmp_path / "compressed.npz"
    with np.load(DATA_PATH, allow_pickle=False) as archive:
        np.savez_compressed(path, **archive)

    packaged = CostAwareForiPredictor.load()
    compressed = CostAwareForiPredictor.load(path)
    spec, variant, trip = wf_settings("test")[0]
    workload = spec.build(trip, 1, variant)
    row = extract_features(
        workload.fn, workload.args, trip_count=trip, loop_kind="fori_loop",
        factor=1, feature_block=rich_fori_features,
    )
    assert compressed.predict_candidates(row) == packaged.predict_candidates(row)


def test_cached_risk_veto_does_not_apply_to_other_policies_or_throughput():
    spec, variant, trip = wf_settings("test")[0]
    workload = spec.build(trip, 1, variant)
    closed = jax.make_jaxpr(workload.fn)(*workload.args)
    engine = cost_aware_engine(payoff=RiskAwarePolicy(q80_gate=-10.0))
    context = dict(closed_jaxpr=closed, trip_count=trip, loop_kind="fori_loop", R=5000)

    assert engine.decide(**context).factor == 1
    assert engine.decide(**context, throughput_only=True).factor > 1

    engine.payoff = RiskAwarePolicy()
    assert engine.decide(**context).factor == cost_aware_engine().decide(**context).factor > 1


@pytest.mark.parametrize("throughput_first", [False, True])
def test_complete_trace_forecast_is_reused_between_risk_and_throughput(monkeypatch, throughput_first):
    spec, variant, trip = wf_settings("test")[0]
    workload = spec.build(trip, 1, variant)
    context = dict(fn=workload.fn, args=workload.args, trip_count=trip, loop_kind="fori_loop", R=5000)
    engine = cost_aware_engine()
    engine.decide(**context, throughput_only=throughput_first)
    expected = cost_aware_engine().decide(**context, throughput_only=not throughput_first)
    assert expected.factor > 1

    def forbidden(*args, **kwargs):
        pytest.fail("a complete forecast is available for this trace")

    monkeypatch.setattr(CostAwareForiPredictor, "predict_for_risk", forbidden)
    monkeypatch.setattr(CostAwareForiPredictor, "predict_candidates", forbidden)
    assert engine.decide(**context, throughput_only=not throughput_first) == expected


def test_risk_aware_low_r_small_carry_bypass_and_large_carry_forecast(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("low-R small-carry loop must bypass without tracing or loading")

    monkeypatch.setattr("jax_unroll.selector._extract_loop_features", forbidden)
    bypass_engine = DecisionEngine(model_loader=forbidden, payoff=RiskAwarePolicy())

    def scalar_low_r(x):
        return auto_fori_loop(0, 64, lambda i, c: c * 0.9 + x[i], jnp.float32(0), engine=bypass_engine, R=300, B=125)

    x = jnp.ones((64,), dtype=jnp.float32)
    assert "unroll=1\n" in str(jax.make_jaxpr(scalar_low_r)(x))

    # Above large_carry_bytes at R=300, cost_aware_engine loads and evaluates instead of bypassing.
    monkeypatch.undo()
    live_engine = cost_aware_engine()

    def large_low_r(mat):
        return auto_fori_loop(
            0, 256, lambda i, a: a * 0.99 + jnp.float32(0.01), mat, engine=live_engine, R=300, B=125,
        )

    mat = jnp.zeros((32, 32), dtype=jnp.float32)  # 4096 bytes >= 2048 large_carry_bytes
    assert not live_engine.can_bypass(R=300, B=125, fori_carry=mat)
    assert live_engine.can_bypass(R=300, B=125, fori_carry=jnp.float32(0))
    _ = jax.make_jaxpr(large_low_r)(mat)
    assert live_engine.model is not None

    # Direct decide callers passing fori_carry=None still evaluate at R=300.
    direct = cost_aware_engine()
    decision = direct.decide(lambda m: jax.lax.fori_loop(0, 256, lambda i, a: a + 1, m), (mat,), trip_count=256, R=300, B=125)
    assert decision.fallback_reason != "insufficient_calls"
    assert direct.model is not None


def test_equivalent_fori_closures_hit_structural_cache_and_distinguish_literals(monkeypatch):
    def make_trace(coeff, trip=256):
        def run(x):
            return jax.lax.fori_loop(0, trip, lambda i, c: c * coeff + x[i], jnp.float32(0.0))

        return jax.make_jaxpr(run)(jnp.ones((trip,), dtype=jnp.float32))

    engine = cost_aware_engine()
    first = make_trace(0.95)
    equivalent = make_trace(0.95)
    different_coeff = make_trace(0.50)

    context = dict(loop_kind="fori_loop", trip_count=256, R=5000, B=125)
    expected = engine.decide(closed_jaxpr=first, **context)
    assert expected.signature is not None and not expected.cache_hit

    def forbidden(*args, **kwargs):
        pytest.fail("equivalent structural closure must reuse cached analysis and decision")

    with monkeypatch.context() as patch:
        patch.setattr("jax_unroll.selector._extract_loop_features", forbidden)
        patch.setattr(CostAwareForiPredictor, "loop_features", staticmethod(forbidden))
        patch.setattr(CostAwareForiPredictor, "predict_for_risk", forbidden)
        hit = engine.decide(closed_jaxpr=equivalent, **context)
    assert hit == replace(expected, cache_hit=True)

    # Different literal constants must not alias in the structural cache.
    other = engine.decide(closed_jaxpr=different_coeff, **context)
    assert other.signature is not None and other.signature.body_hash != expected.signature.body_hash


def test_fused_forest_matches_individual_forests():
    model = CostAwareForiPredictor.load()
    assert model._fused_groups is not None
    spec, variant, trip = wf_settings("test")[0]
    wl = spec.build(trip, 1, variant)
    row = extract_features(
        wl.fn, wl.args, trip_count=trip, loop_kind="fori_loop",
        factor=1, feature_block=rich_fori_features,
    )
    fused_preds = model.predict_candidates(row)
    orig_groups = model._fused_groups
    model._fused_groups = None
    try:
        unfused_preds = model.predict_candidates(row)
    finally:
        model._fused_groups = orig_groups
    for factor in FACTORS:
        assert fused_preds[factor].log_cold_ms == pytest.approx(unfused_preds[factor].log_cold_ms, abs=1e-6)
        assert fused_preds[factor].log_warm_us == pytest.approx(unfused_preds[factor].log_warm_us, abs=1e-6)
        assert fused_preds[factor].log_wr_q80 == pytest.approx(unfused_preds[factor].log_wr_q80, abs=1e-7)
        assert fused_preds[factor].p_harm == pytest.approx(unfused_preds[factor].p_harm, abs=1e-7)


def test_legacy_160_predictor_compatibility(tmp_path):
    legacy_path = tmp_path / "legacy_160.npz"
    with np.load(DATA_PATH, allow_pickle=False) as archive:
        payload = {k: archive[k] for k in archive.files if k not in {"w1_per_iter", "base_width", "factor_width"}}
    for key in list(payload):
        if key.endswith("_feat"):
            feat = payload[key].copy()
            # Keep every split within the legacy 160/171 schema bounds.
            feat[feat >= 0] %= 160
            payload[key] = feat
    np.savez(legacy_path, **payload)

    legacy = CostAwareForiPredictor.load(legacy_path)
    assert legacy.legacy_160 is True
    assert legacy.w1_per_iter is False
    spec, variant, trip = wf_settings("test")[0]
    wl = spec.build(trip, 1, variant)
    row = extract_features(
        wl.fn, wl.args, trip_count=trip, loop_kind="fori_loop",
        factor=1, feature_block=rich_fori_features,
    )
    preds = legacy.predict_candidates(row)
    assert set(preds) == set(FACTORS)


def test_v2_model_structures_and_legacy_v1_8_forest_compatibility(tmp_path):
    packaged = CostAwareForiPredictor.load()
    assert packaged.v2_format is True
    assert packaged.w1_lin_w is not None
    assert packaged.w1_lin_wt == pytest.approx(0.10)
    assert set(packaged.forests) == {
        "cold_hgb", "cold_et", "w1_hgb", "w1_et", "wr_hgb", "wr_rf", "q80_hgb", "harm_hgb", "harm_rf",
    }

    # Verify v1 (8-forest, base_width=169) archives load cleanly alongside v2.
    with np.load(DATA_PATH, allow_pickle=False) as archive:
        v1_payload = {
            k: archive[k]
            for k in archive.files
            if not k.startswith(("wr_rf_", "harm_rf_", "w1_lin_"))
        }
    v1_payload["wr_et_left"] = v1_payload["cold_et_left"]
    v1_payload["wr_et_right"] = v1_payload["cold_et_right"]
    v1_payload["wr_et_feat"] = v1_payload["cold_et_feat"]
    v1_payload["wr_et_thresh"] = v1_payload["cold_et_thresh"]
    v1_payload["wr_et_value"] = v1_payload["cold_et_value"][:, :3]
    v1_payload["wr_et_roots"] = v1_payload["cold_et_roots"]
    v1_payload["wr_et_base"] = np.zeros((3,), dtype=np.float32)
    v1_payload["wr_et_mode"] = np.array("median")
    v1_payload["wr_et_depth"] = v1_payload["cold_et_depth"]

    v1_path = tmp_path / "legacy_v1_169.npz"
    np.savez(v1_path, **v1_payload)
    v1_model = CostAwareForiPredictor.load(v1_path)
    assert v1_model.v2_format is False
    assert v1_model.legacy_160 is False
    assert v1_model._fused_groups is not None

    spec, variant, trip = wf_settings("test")[0]
    wl = spec.build(trip, 1, variant)
    row = extract_features(
        wl.fn, wl.args, trip_count=trip, loop_kind="fori_loop", factor=1, feature_block=rich_fori_features,
    )
    fused = v1_model.predict_candidates(row)
    v1_model._fused_groups = None
    unfused = v1_model.predict_candidates(row)
    for factor in FACTORS:
        assert fused[factor].log_cold_ms == pytest.approx(unfused[factor].log_cold_ms, abs=1e-6)
        assert fused[factor].log_warm_us == pytest.approx(unfused[factor].log_warm_us, abs=1e-6)
