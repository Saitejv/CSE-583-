# jax-unroll

`jax-unroll` is an opt-in library for CPU loops written with `jax.lax.fori_loop`. It uses features extracted from JAX's traced program to choose among unroll factors 1, 2, 4, and 8. The selector weighs the predicted first-call cost and warm runtime against how often each compiled specialization will run.

## Set up and run

Use **Python 3.13** and **uv**. The runtime installs JAX and jaxlib `0.12.0.1` and NumPy. The training extra also installs pandas `3.1.1` and scikit-learn `1.9.1`. You need a CPU-compatible jaxlib wheel for the pinned version on your platform. [Install uv](https://docs.astral.sh/uv/getting-started/installation/) · [JAX platform support](https://docs.jax.dev/en/latest/installation.html)

From the repository root, create an environment and run the demo.

```sh
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -e '.[train]'
JAX_PLATFORMS=cpu python -m jax_unroll
JAX_PLATFORMS=cpu python -m jax_unroll demo
```

For runtime-only use, install with `uv pip install -e .`. The commands above use a POSIX shell. In PowerShell, activate with `& .venv/Scripts/Activate.ps1` and set `$env:JAX_PLATFORMS = 'cpu'` before running Python.

The demo checks that both implementations produce equivalent results. It reports synchronized first-call latency, median warm latency per call across repeated timing blocks, and an estimated total for the requested call count. The first call includes JIT tracing and compilation, along with model loading and selection when the policy uses them. The demo starts with the bundled Apple M2 calibration.

## Train on the CPU where you will run JAX

Unroll factors can have different costs across CPU models, thread settings, and JAX versions. Run the trainer from the repository checkout on the target machine, with the CPU and threading settings you expect to use in your application. Use a representative system load and avoid other CPU-heavy work while collecting calibration timings.

```sh
# Check the training pipeline with a small workload set.
python -m benchmarks.train_cost_aware --quick \
    --output results/raw/calibration/smoke.npz

# Measure the full corpus and preserve the timings for re-fitting.
python -m benchmarks.train_cost_aware \
    --output results/raw/calibration/cost-aware-local.npz \
    --save-measurements results/raw/calibration/measurements.json

# Compare native JAX with the locally trained model on the example loop.
JAX_PLATFORMS=cpu python -m jax_unroll demo \
    --model results/raw/calibration/cost-aware-local.npz --calls 5000
```

The trainer launches CPU measurement workers automatically. Each worker checks every factor's result against factor 1 and records first-call and warm timings. The full run uses three fresh processes and fits on the training workloads. It then compares the selected factors with native JAX and the best measured factors on held-out workloads at 5,000 calls per configuration. That comparison is a replay of factor timings and excludes wrapper overhead. Use your own representative loops and input shapes to measure end-to-end performance before deploying.

- Use `--jobs 1` to run the model-fitting jobs serially. `--repeats N` controls the number of fresh measurement processes.
- Use `--from-measurements results/raw/calibration/measurements.json` to re-fit from saved timings. The cache records the measurement host, JAX versions, factor order, and the workload, variant, and trip count for each row in each split. Re-fitting still targets the CPU that produced the timings.
- Collect new measurements when the target CPU or JAX environment changes. Match the project's JAX and jaxlib pins. [pyproject.toml](pyproject.toml)

## Use the local model in an application

Create one shared engine and call `auto_fori_loop` inside a stable jitted function. Pass a static trip count, such as one derived from an input shape.

```python
from pathlib import Path

import jax
import jax.numpy as jnp
from jax_unroll import auto_fori_loop, cost_aware_engine

engine = cost_aware_engine(
    model_path=Path("results/raw/calibration/cost-aware-local.npz")
)

@jax.jit
def weighted_sum(samples):
    def step(i, acc):
        return 0.999 * acc + samples[i]

    initial = jnp.zeros((), dtype=samples.dtype)
    return auto_fori_loop(
        0, samples.shape[0], step, initial, engine=engine, R=5_000, B=125.0
    )

samples = jnp.linspace(0.0, 1.0, 8192, dtype=jnp.float32)
print(weighted_sum(samples).block_until_ready())
```

- `R` is the expected number of calls to the same compiled specialization, including the first. Estimate it separately for shapes and dtypes that cause JAX to compile again. The default is one call.
- `B` is an optional predicted first-call budget in milliseconds. Measure actual first-call latency if you have a latency target.
- Use `disable=True` to compare with native JAX, and wait with `jax.block_until_ready` or `.block_until_ready()` when timing each call. Dynamic loop bounds fall back to native JAX. Use `jax.lax.scan` for scan loops.

## Build and install a wheel

Build the wheel from the checkout and check it in a separate environment.

```sh
uv build --wheel
uv venv --python 3.13 .venv-wheel
uv pip install --python .venv-wheel/bin/python dist/jax_unroll-0.1.0-py3-none-any.whl
JAX_PLATFORMS=cpu .venv-wheel/bin/python -m jax_unroll demo
```

The wheel includes the bundled model and uses NumPy to load `.npz` files. Train from the checkout and copy your local model into the application environment. Point `model_path` at that file. To pick up a replacement model, create a new engine and recompile the caller.

## Repository layout and research reproduction

| Path | Contents |
| --- | --- |
| `src/jax_unroll/` | Runtime API, feature extraction, and selection policies |
| `src/jax_unroll/data/` | Bundled CPU model assets |
| `benchmarks/corpus/` | Workload definitions, split manifests, and benchmark inputs |
| `data/`, `models/`, `results/` | Frozen datasets, model snapshots, and results used by course reproduction commands |
| `results/raw/calibration/` | Git-ignored local calibration models and optional timing caches |
| `tests/` | Runtime, training, and research regression tests |
| `docs/course/` | Proposal, slides, and project log |

Local calibration uses the targeted, scalar, and workflow workload sets. The checkout supplies their inputs, and the trainer collects the timing labels on your CPU. [Workload selection and splits](benchmarks/train_cost_aware.py)

For development and research, run `uv pip install -r requirements.txt` for the pinned test and plotting dependencies. Run `JAX_PLATFORMS=cpu python -m pytest` for the tests. GNU Make is optional. `make quick` runs the original benchmark smoke sweep, and `make phase5-replay` uses the archived measurements to reproduce the course tables.

- [Final report and reproduction guide](docs/final_report.md)
- [Extended application benchmarks and workload sources](docs/fori_application.md)
- [Measurement protocol and research dataset schema](docs/data_schema.md)
- [Proposal](docs/course/proposal.docx) and [final presentation](docs/course/final-slides.pptx)

CSE 583 Advanced Compilers, Group 10. Saitej Velaga, Maanas Pavuluri, and Jack McClure.
