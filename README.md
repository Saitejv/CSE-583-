# Compilation-Budget-Aware Loop Unroll Selection for JAX

`jax-unroll` is an opt-in selector for static `jax.lax.fori_loop` loops on CPU. It uses Jaxpr features to predict the startup and warm runtime of unroll factors 1, 2, 4, and 8. The policy uses the expected number of calls to each compiled specialization and an optional startup budget to decide whether the savings justify unrolling.

## Train on your machine

From the repository root, install the training dependencies in a Python 3.13 environment. The package currently pins JAX and jaxlib to 0.12.0.1.

```sh
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -e '.[train]'
python -m benchmarks.train_cost_aware --output results/raw/cost-aware-local.npz
```

The trainer measures the four factors on your CPU, checks each output against factor 1, and fits the model from repeated first-call and warm timings. It prints a comparison against native JAX and the best measured factors on separate validation loops. This comparison estimates total time from the measured factors and excludes wrapper overhead. The output is a portable NumPy `.npz` model calibrated for the measured machine and JAX versions.

Add `--quick` for a smoke test with fewer workloads and one fresh process. Use the default run for a model you plan to evaluate in your program. Retrain when your target CPU or supported JAX version changes.

## Use the model in a JAX program

Create one shared engine and call `auto_fori_loop` inside a stable `jax.jit` function. Point `model_path` at the trained file.

```python
from pathlib import Path

import jax
import jax.numpy as jnp
from jax_unroll import auto_fori_loop, cost_aware_engine

engine = cost_aware_engine(model_path=Path("results/raw/cost-aware-local.npz"))

@jax.jit
def weighted_sum(samples):
    def step(i, acc):
        return 0.999 * acc + samples[i]

    initial = jnp.zeros((), dtype=samples.dtype)
    return auto_fori_loop(
        0, samples.shape[0], step, initial, engine=engine, R=5_000, B=125.0
    )

result = weighted_sum(jnp.linspace(0.0, 1.0, 8192, dtype=jnp.float32)).block_until_ready()
print(result)
```

- `R` is the expected number of calls to the same compiled specialization, including its first call. Estimate it per shape and dtype where JAX specializes. The default is one call.
- `B` is an optional predicted startup budget in milliseconds. Measure actual first-call latency if you have a latency target.
- Use `cost_aware_engine()` to try the bundled model calibrated on Apple M2. Use `disable=True` to compare with native JAX. Dynamic bounds use native JAX. The public `auto_scan` API is deferred.

## Build a wheel

The editable install above works for development and local use. To install the runtime into a separate application environment, build a wheel from the repository root.

```sh
uv build --wheel
```

In your application environment, install the wheel with `uv pip install /path/to/jax_unroll-0.1.0-py3-none-any.whl`. Copy the trained `.npz` alongside the application and set `model_path` to its location. The runtime loads the model with NumPy. You can retrain and replace the model file independently of the wheel. Create a new engine and recompile the caller to pick up the updated file.

## Development and research

`uv pip install -r requirements.txt` installs the pinned research and test dependencies. Use `make test` for the test suite, `make quick` for the original benchmark smoke sweep, and `make phase5-replay` to reproduce the course report's tables from archived data. Write new measurements under `results/raw/` to keep the published results reproducible.

- [Original project proposal](CSE583_Cost_Aware_JAX_Loop_Unrolling_Proposal.docx)
- [Final report and reproduction guide](docs/final_report.md)
- [Extended application benchmarks](docs/fori_application.md)
- [Measurement protocol and dataset schema](docs/data_schema.md)

CSE 583 Advanced Compilers, Group 10. Saitej Velaga, Maanas Pavuluri, and Jack McClure.
