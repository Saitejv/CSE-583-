"""Measure this CPU and train a model for auto_fori_loop."""

from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.corpus.fori_scalar import cases as scalar_cases
from benchmarks.corpus.fori_targeted.registry import EVAL_SPECS, TRAIN_SPECS
from benchmarks.corpus.fori_workflows import cases as workflow_cases
from benchmarks.cpu_measurement import REPEATS, host, measure, measured_costs
from jax_unroll.cost_aware_fori import (
    COST_AWARE_MODEL_VERSION,
    DATA_PATH,
    CostAwareForiPredictor,
    export_cost_aware_model,
    rich_fori_features,
)
from jax_unroll.schema import FACTORS, FEATURE_VERSION
from jax_unroll.selector import RiskAwarePolicy

EVAL_CALLS = 5_000
DEFAULT_OUTPUT = Path("results/raw/calibration/cost-aware-local.npz")


def _family_representatives(specs):
    representatives = {}
    for spec in specs:
        representatives.setdefault(spec.family, spec)
    return tuple(representatives.values())


def _settings(quick):
    train_specs = _family_representatives(TRAIN_SPECS) if quick else TRAIN_SPECS
    sizes = ("small",) if quick else ("small", "large")
    trips = (255,) if quick else (255, 1024)
    train = list(product(train_specs, sizes, trips))
    validation = list(product(_family_representatives(EVAL_SPECS), ("small",), trips))
    scalar_train = scalar_cases.settings("train")
    scalar_validation = scalar_cases.settings("test")
    workflow_train = [] if quick else workflow_cases.settings("train")
    workflow_validation = [] if quick else workflow_cases.settings("test")
    if quick:
        scalar_train = [case for case in scalar_train if case[2] == 2048]
        scalar_validation = [case for case in scalar_validation if case[2] == 3073]
    return {
        "train": train + scalar_train + workflow_train,
        "validation": validation + scalar_validation + workflow_validation,
    }


def _check_costs(features, costs, split):
    if not features or costs.shape != (len(features), len(FACTORS), 2):
        raise ValueError(f"{split}: expected one timing pair per feature row and factor")
    if not (np.isfinite(costs) & (costs > 0)).all():
        raise ValueError(f"{split}: expected positive, finite first-call and warm timings")


def _configuration_keys(settings):
    return sorted((spec.name, variant, trip) for spec, variant, trip in settings)


def _aggregate(runs, settings):
    def key(row):
        return row["workload"], row["variant"], row["trip_count"]

    configurations = _configuration_keys(settings)
    expected = set(configurations)
    by_process = [{key(row): row for row in run} for run in runs]
    if any(set(rows) != expected or len(rows) != len(run)
           for rows, run in zip(by_process, runs, strict=True)):
        raise ValueError("incomplete or duplicate timing matrix")

    features, labels = [], []
    for config in configurations:
        group = [rows[config] for rows in by_process]
        if len({row["features"]["body_hash"] for row in group}) != 1:
            raise ValueError(f"inconsistent loop body for {config}")
        features.append(group[0]["features"])
        labels.append(measured_costs(group))

    costs = np.asarray(labels)
    _check_costs(features, costs, "measurement")
    return features, costs


def _read_measurements(path, current_host):
    data = json.loads(path.read_text())
    metadata = data.get("metadata")
    if metadata is None:
        print("Measurement cache has no hardware or version metadata.", file=sys.stderr)
    else:
        if metadata["factors"] != list(FACTORS) or metadata["feature_version"] != FEATURE_VERSION:
            raise ValueError("cached factor order or feature version is incompatible")
        target = metadata["host"]
        for field in ("backend", "jax", "jaxlib"):
            if target[field] != current_host[field]:
                raise ValueError(f"cached {field} differs from this environment. Remeasure on the target CPU.")
        print(f"Measurement target: {json.dumps(target)}", flush=True)
        if target != current_host:
            print("Cached timings describe a different host environment.", file=sys.stderr)

    train = data["train"]
    train_costs = np.asarray(data["train_costs"], dtype=float)
    _check_costs(train, train_costs, "training cache")
    validation = data.get("validation")
    validation_costs = data.get("validation_costs")
    if validation is not None or validation_costs is not None:
        validation_costs = np.asarray(validation_costs, dtype=float)
        _check_costs(validation, validation_costs, "validation cache")
    return train, train_costs, validation, validation_costs


def _write_measurements(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        staged.write_text(json.dumps(data) + "\n")
        staged.replace(path)


def _validate(model, features, costs):
    policy = RiskAwarePolicy()
    totals = costs[:, :, 0] + (EVAL_CALLS - 1) * costs[:, :, 1] / 1000
    picks = []
    for row in features:
        if not model.supports(row):
            raise ValueError("model does not support a measured validation loop")
        forecasts = model.predict_for_risk(row, q80_gate=policy.q80_gate)
        picks.append(policy.choose(forecasts, R=EVAL_CALLS))
    selected = totals[np.arange(len(picks)), [FACTORS.index(factor) for factor in picks]]
    counts = {factor: picks.count(factor) for factor in FACTORS}
    print(
        f"Held-out replay at {EVAL_CALLS:,} calls per configuration "
        f"({len(picks)} configurations, before wrapper overhead):\n"
        f"  Native: {totals[:, 0].sum() / 1000:.3f} s\n"
        f"  Selected: {selected.sum() / 1000:.3f} s\n"
        f"  Best measured factors: {totals.min(axis=1).sum() / 1000:.3f} s\n"
        f"  Factor counts: {counts}"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="path to the generated .npz model (default: %(default)s)")
    parser.add_argument("--quick", action="store_true", help="use a small smoke-test workload set")
    parser.add_argument("--repeats", type=int, help="fresh measurement processes (default: 3, or 1 with --quick)")
    parser.add_argument("--skip-validation", action="store_true",
                        help="skip measuring and replaying the validation split for faster calibration")
    parser.add_argument("--save-measurements", type=Path,
                        help="optional JSON path to cache aggregated CPU timings for fast re-fitting")
    parser.add_argument("--from-measurements", type=Path,
                        help="fit directly from a cached measurements JSON file instead of running workers")
    parser.add_argument("--jobs", type=int, default=-1,
                        help="parallel worker count for model fitting (-1 uses all cores; 1 is serial)")
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.from_measurements is not None and args.repeats is not None:
        parser.error("--repeats cannot be combined with --from-measurements")
    if args.from_measurements is not None and args.save_measurements is not None:
        parser.error("--save-measurements cannot be combined with --from-measurements")
    if args.jobs == 0:
        parser.error("--jobs must be nonzero")
    repeats = args.repeats if args.repeats is not None else (1 if args.quick else REPEATS)
    if repeats < 1:
        parser.error("--repeats must be at least 1")
    if args.worker is not None:
        # Only the parent starts workers, with the CPU backend selected.
        settings = _settings(args.quick)
        cases = settings["train"] if args.skip_validation else settings["train"] + settings["validation"]
        print(json.dumps(measure(cases, args.worker, feature_block=rich_fori_features)))
        return 0

    output = args.output.resolve()
    if output.suffix != ".npz":
        parser.error("--output must end in .npz")
    if output.is_dir():
        parser.error("--output must be a model file, not a directory")
    destinations = [output]
    if args.save_measurements is not None:
        destinations.append(args.save_measurements.resolve())
    if any(path.is_relative_to(DATA_PATH.resolve().parent) for path in destinations):
        parser.error("write calibration artifacts outside the bundled model directory")
    if any(cache is not None and cache.resolve() == output
           for cache in (args.from_measurements, args.save_measurements)):
        parser.error("the measurement cache and output model must use different paths")
    try:
        import pandas as pd
        from sklearn import __version__ as sklearn_version
    except ModuleNotFoundError as error:
        parser.error(f"{error}. From the repository root, install with uv pip install -e '.[train]'.")

    if args.from_measurements is not None:
        try:
            train, train_costs, validation, validation_costs = _read_measurements(args.from_measurements, host())
        except (OSError, ValueError, KeyError, TypeError) as error:
            parser.error(f"could not load measurements from {args.from_measurements}: {error}")
        print(f"Loaded {len(train)} training configurations from {args.from_measurements}", flush=True)
    else:
        settings = _settings(args.quick)
        train_names = {spec.name for spec, _, _ in settings["train"]}
        validation_names = {spec.name for spec, _, _ in settings["validation"]}
        if train_names & validation_names:
            parser.error("training and validation workloads must be disjoint")
        target = host()
        print(f"Training target: {json.dumps(target)}", flush=True)
        cmd = [sys.executable, "-m", __spec__.name]
        if args.quick:
            cmd.append("--quick")
        if args.skip_validation:
            cmd.append("--skip-validation")
        runs = []
        n_cfg = len(settings["train"]) if args.skip_validation else sum(map(len, settings.values()))
        for repeat in range(repeats):
            print(f"Measuring process {repeat + 1}/{repeats} "
                  f"({n_cfg} configurations × {len(FACTORS)} factors)", flush=True)
            try:
                raw = subprocess.check_output(
                    [*cmd, "--worker", str(repeat)], text=True, env={**os.environ, "JAX_PLATFORMS": "cpu"},
                )
            except subprocess.CalledProcessError as error:
                parser.exit(1, f"CPU measurement process {repeat + 1} exited with status {error.returncode}.\n")
            runs.append(json.loads(raw))

        train, train_costs = _aggregate(
            [[row for row in run if row["workload"] in train_names] for run in runs], settings["train"],
        )
        if args.skip_validation:
            validation, validation_costs = None, None
        else:
            validation, validation_costs = _aggregate(
                [[row for row in run if row["workload"] not in train_names] for run in runs], settings["validation"],
            )
        if args.save_measurements is not None:
            try:
                _write_measurements(args.save_measurements, {
                    "metadata": {
                        "host": target,
                        "feature_version": FEATURE_VERSION,
                        "factors": FACTORS,
                        "quick": args.quick,
                        "repeats": repeats,
                    },
                    "configurations": {
                        split: [
                            {"workload": name, "variant": variant, "trip_count": trip}
                            for name, variant, trip in _configuration_keys(cases)
                        ]
                        for split, cases in settings.items()
                        if split == "train" or not args.skip_validation
                    },
                    "train": train,
                    "train_costs": train_costs.tolist(),
                    "validation": validation,
                    "validation_costs": None if validation_costs is None else validation_costs.tolist(),
                })
            except OSError as error:
                parser.error(f"could not save measurements to {args.save_measurements}: {error}")

    digest = sha256(json.dumps(train, sort_keys=True).encode())
    digest.update(train_costs.tobytes())
    digest.update(sklearn_version.encode())
    version = f"{COST_AWARE_MODEL_VERSION}-local-{digest.hexdigest()[:16]}"
    print(f"Fitting {len(train)} training configurations.", flush=True)
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as temp:
            staged = Path(temp) / output.name
            export_cost_aware_model(pd.DataFrame(train), train_costs, staged, version=version, n_jobs=args.jobs)
            if validation is not None and validation_costs is not None and not args.skip_validation:
                _validate(CostAwareForiPredictor.load(staged), validation, validation_costs)
            staged.replace(output)
    except OSError as error:
        parser.exit(1, f"Could not save the model to {output}: {error.strerror}.\n")
    print(f"Model saved to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
