import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks.train_cost_aware import main
from jax_unroll import auto_fori_loop, cost_aware_engine
from jax_unroll.schema import FACTORS


def test_machine_training_exports_a_model_the_wrapper_can_use(tmp_path, capsys):
    model_path = tmp_path / "model.npz"
    assert main(["--quick", "--output", str(model_path)]) == 0
    assert "Held-out replay" in capsys.readouterr().out
    engine = cost_aware_engine(model_path=str(model_path))

    def run(values, loop):
        def step(i, carry):
            return 0.999 * carry + values[i]

        return loop(0, values.size, step, jnp.zeros((), dtype=values.dtype))

    def automatic(lower, upper, step, initial):
        return auto_fori_loop(lower, upper, step, initial, engine=engine, R=5_000)

    values = jnp.linspace(0.0, 1.0, 2048, dtype=jnp.float32)
    actual = jax.jit(lambda x: run(x, automatic))(values)
    expected = jax.jit(lambda x: run(x, jax.lax.fori_loop))(values)
    np.testing.assert_allclose(actual, expected, rtol=1e-5)
    assert engine.model.version.startswith("cost-aware-fori-cpu-v1-local-")


def test_training_measurement_cache_and_skip_validation(tmp_path, capsys):
    cache_path = tmp_path / "measurements.json"
    model1 = tmp_path / "m1.npz"
    model2 = tmp_path / "m2.npz"
    assert main([
        "--quick", "--skip-validation", "--save-measurements", str(cache_path),
        "--jobs", "1", "--output", str(model1),
    ]) == 0
    out1 = capsys.readouterr().out
    assert "Held-out replay" not in out1
    cache = json.loads(cache_path.read_text())
    assert cache["metadata"]["host"]["jax"] == jax.__version__
    assert cache["metadata"]["factors"] == list(FACTORS)
    assert set(cache["configurations"]) == {"train"}
    assert len(cache["configurations"]["train"]) == len(cache["train_costs"])
    assert main(["--from-measurements", str(cache_path), "--jobs", "1", "--output", str(model2)]) == 0
    assert model2.exists()

    cache["metadata"]["host"]["jax"] = "different-version"
    cache_path.write_text(json.dumps(cache))
    original_model = model2.read_bytes()
    with pytest.raises(SystemExit, match="2"):
        main(["--from-measurements", str(cache_path), "--output", str(model2)])
    assert "cached jax differs" in capsys.readouterr().err
    assert model2.read_bytes() == original_model
