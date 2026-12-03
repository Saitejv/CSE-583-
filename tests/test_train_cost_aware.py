import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.train_cost_aware import main
from jax_unroll import auto_fori_loop, cost_aware_engine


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
