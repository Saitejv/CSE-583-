from __future__ import annotations

import argparse
import math
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from . import __version__, auto_fori_loop, cost_aware_engine
from .autotune import _times


def _demo(model_path: Path | None, calls: int, budget_ms: float | None) -> None:
    jax.config.update("jax_enable_compilation_cache", False)
    samples = jnp.linspace(0.0, 1.0, 8192, dtype=jnp.float32).block_until_ready()
    engine = cost_aware_engine(model_path=model_path)

    def weighted_sum(values, *, disable):
        def step(i, carry):
            return 0.999 * carry + values[i]

        return auto_fori_loop(
            0, values.size, step, jnp.zeros((), dtype=values.dtype),
            engine=engine, R=calls, B=budget_ms, disable=disable,
        )

    measurements = {}
    for name, disable in (("Native JAX", True), ("Auto unroll", False)):
        jax.clear_caches()
        run = jax.jit(partial(weighted_sum, disable=disable))
        start = perf_counter()
        output = run(samples).block_until_ready()
        first_ms = (perf_counter() - start) * 1000
        warm_us = median(_times(run, (samples,), 20) for _ in range(7))
        measurements[name] = output, first_ms, warm_us

    np.testing.assert_allclose(measurements["Native JAX"][0], measurements["Auto unroll"][0], rtol=1e-5)
    print(f"Weighted-sum outputs agree. Estimated totals use {calls:,} calls.")
    for name, (_, first_ms, warm_us) in measurements.items():
        total_ms = first_ms + (calls - 1) * warm_us / 1000
        print(f"{name:12} first {first_ms:8.3f} ms  warm {warm_us:8.3f} µs  estimated total {total_ms:9.3f} ms")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Check the JAX installation or run a CPU unrolling demo.")
    commands = parser.add_subparsers(dest="command")
    demo = commands.add_parser("demo", help="compare auto unrolling with native JAX on a sample loop")
    demo.add_argument("--model", type=Path, help="locally trained .npz model (default: bundled Apple M2 model)")
    demo.add_argument("--calls", type=int, default=5_000, help="expected calls per compiled specialization")
    demo.add_argument("--budget-ms", type=float, help="optional predicted first-call budget in milliseconds")
    args = parser.parse_args(argv)
    if args.command == "demo":
        if args.calls < 1:
            demo.error("--calls must be at least 1")
        if args.budget_ms is not None and (not math.isfinite(args.budget_ms) or args.budget_ms < 0):
            demo.error("--budget-ms must be finite and nonnegative")
        if args.model is not None and not args.model.is_file():
            demo.error(f"model file does not exist: {args.model}")
        if jax.default_backend() != "cpu":
            demo.error("the demo requires the CPU backend. Set JAX_PLATFORMS=cpu.")

    print(f"jax-unroll {__version__}")
    print(f"jax {jax.__version__} backend={jax.default_backend()} devices={jax.devices()}")
    if args.command == "demo":
        _demo(args.model, args.calls, args.budget_ms)


if __name__ == "__main__":
    main()
