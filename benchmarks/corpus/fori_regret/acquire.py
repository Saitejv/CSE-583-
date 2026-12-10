"""Sweep native factors on the frozen regret-targeted development or holdout split."""

from __future__ import annotations

import argparse
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from benchmarks.corpus.fori_regret.workloads import cases
from benchmarks.cpu_measurement import (
    REPEATS,
    assert_same_graph,
    host,
    measure,
    measured_costs,
)
from jax_unroll.schema import FACTORS

OUT = Path("results/fori_regret")
SIZES = ("small", "large")
TRIPS = (255, 256, 1023, 1024)


def worker(split, repeat):
    return measure(list(product(cases(split).values(), SIZES, TRIPS)), repeat)


def run_workers(module, arguments, repeats, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    runs = []
    for repeat in range(repeats):
        print(f"{path.stem} process {repeat + 1}/{repeats}", file=sys.stderr, flush=True)
        cmd = [sys.executable, "-m", module, *arguments, "--worker", str(repeat)]
        runs.append(json.loads(subprocess.check_output(
            cmd, text=True, env={**os.environ, "JAX_PLATFORMS": "cpu"},
        )))
        path.write_text(json.dumps({"host": host(), "runs": runs}, separators=(",", ":")) + "\n")
    return runs


def read(split):
    import pandas as pd

    data = json.loads((OUT / f"{split}_runs.json").read_text())
    keys = list(product(cases(split), SIZES, TRIPS))
    lookup = {(r["workload"], r["variant"], r["trip_count"], r["repeat"]): r
              for run in data["runs"] for r in run}
    expected = {(*key, repeat) for key in keys for repeat in range(REPEATS)}
    if len(lookup) != sum(map(len, data["runs"])) or set(lookup) != expected:
        raise ValueError(f"incomplete or duplicate {split} timing matrix")
    frame, labels = [], []
    for key in sorted(keys):
        group = [lookup[(*key, repeat)] for repeat in range(REPEATS)]
        row = group[0]
        if len({r["features"]["body_hash"] for r in group}) != 1:
            raise ValueError(f"inconsistent body hash for {key}")
        frame.append({
            **row["features"], "workload": row["workload"], "family": row["family"],
            "variant": row["variant"], "source": "regret",
        })
        labels.append(measured_costs(group))
    costs = np.asarray(labels)
    if costs.shape != (len(keys), len(FACTORS), 2) or not (np.isfinite(costs) & (costs > 0)).all():
        raise ValueError(f"invalid measured costs in {split}")
    return pd.DataFrame(frame), costs


def main():
    from benchmarks.corpus.fori_regret.freeze import check

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("train", "holdout"))
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is not None:
        print(json.dumps(worker(args.split, args.worker)))
        return
    check()
    run_workers(__spec__.name, [args.split], REPEATS, OUT / f"{args.split}_runs.json")


if __name__ == "__main__":
    main()
