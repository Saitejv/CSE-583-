"""Shared timing and correctness checks for CPU loop calibration."""

from __future__ import annotations

import platform
import random
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import jax
import jax.numpy as jnp
import jaxlib
import numpy as np

from jax_unroll.autotune import _times
from jax_unroll.features import extract_features
from jax_unroll.schema import FACTORS

REPEATS = 3


def warm_backend() -> None:
    trivial = jax.jit(lambda x: x + jnp.float32(1.0))
    lowered = trivial.lower(jnp.float32(0.0))
    lowered.compile()(jnp.float32(0.0)).block_until_ready()
    jax.clear_caches()


def compile_and_run(fn, args):
    start = perf_counter_ns()
    kernel = jax.jit(fn).lower(*args).compile()
    output = jax.block_until_ready(kernel(*args))
    return kernel, output, (perf_counter_ns() - start) / 1e6


def check_output(actual, expected, spec):
    if jax.tree.structure(actual) != jax.tree.structure(expected):
        raise ValueError(f"{spec.name}: mismatched output structure")
    for got, want in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        if np.issubdtype(want.dtype, np.inexact):
            np.testing.assert_allclose(got, want, rtol=spec.rtol, atol=spec.atol, equal_nan=False)
            if not np.isfinite(got).all():
                raise ValueError(f"{spec.name}: nonfinite output")
        else:
            np.testing.assert_array_equal(got, want)


def assert_same_graph(fn, args, native_graph, factor):
    graph = str(jax.make_jaxpr(fn)(*args))
    if native_graph.count("unroll=1\n") != 1 or graph != native_graph.replace(
        "unroll=1\n", f"unroll={factor}\n"
    ):
        raise ValueError("expected exactly one fori_loop with only the unroll parameter changed")


def measure(settings, repeat, *, feature_block=None):
    """Measure a fixed list of (spec, variant, trip) settings with paired factors."""
    jax.config.update("jax_enable_compilation_cache", False)
    warm_backend()
    rng = random.Random(583_404 + repeat)
    settings = list(settings)
    rng.shuffle(settings)
    rows = []
    for spec, size, trip in settings:
        builds = {factor: spec.build(trip, factor, size) for factor in FACTORS}
        native = builds[1]
        args = jax.block_until_ready(jax.device_put(native.args))
        graph = str(jax.make_jaxpr(native.fn)(*args))
        for factor, build in builds.items():
            jax.tree.map(np.testing.assert_array_equal, build.args, native.args)
            assert_same_graph(build.fn, args, graph, factor)
        features = extract_features(
            native.fn, args, trip_count=trip, factor=1, loop_kind="fori_loop",
            feature_block=feature_block,
        )

        order = list(FACTORS)
        rng.shuffle(order)
        compiled, cold, outputs = {}, {}, {}
        for factor in order:
            jax.clear_caches()
            compiled[factor], outputs[factor], cold[factor] = compile_and_run(builds[factor].fn, args)
        for output in outputs.values():
            check_output(output, outputs[1], spec)
        calls = min(160, max(6, int(1_500 / _times(compiled[1], args, 5))))
        warm = {factor: [] for factor in FACTORS}
        for _ in range(9):
            rng.shuffle(order)
            for factor in order:
                warm[factor].append(_times(compiled[factor], args, calls))
        rows.append({
            "workload": spec.name, "family": spec.family, "variant": size, "trip_count": trip,
            "repeat": repeat, "features": features, "calls_per_sample": calls,
            "cold_ms": [cold[f] for f in FACTORS],
            "warm_samples_us": [warm[f] for f in FACTORS],
        })
    return rows


def measured_costs(group):
    """Aggregate process repeats into [factor, (first-call ms, warm µs)]."""
    return np.median([
        np.column_stack((r["cold_ms"], list(map(median, r["warm_samples_us"]))))
        for r in group
    ], axis=0)


def host():
    """Describe the hardware and compiler that produced the timing labels."""
    processor = platform.processor()
    if sys.platform == "darwin":
        try:
            processor = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    elif sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                key, _, value = line.partition(":")
                if key.strip() == "model name":
                    processor = value.strip()
                    break
        except OSError:
            pass
    return {
        "machine": platform.machine(),
        "platform": platform.platform(),
        "processor": processor,
        "jax": jax.__version__,
        "jaxlib": jaxlib.__version__,
        "backend": "cpu",
    }
