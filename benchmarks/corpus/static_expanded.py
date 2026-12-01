"""Replay the Jaxpr feature ablation on archived, family-grouped CPU timings."""

import argparse
import json
from pathlib import Path

import jax
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from benchmarks.corpus import pilot, static_experiment, static_matched, train_fori, train_targeted
from benchmarks.corpus.fori_agent_cases import dataset as agents
from benchmarks.corpus.fori_application import applications, scan_ports, transfer
from benchmarks.corpus.fori_expansion import registry as expansion
from benchmarks.corpus.fori_horizon import cohort, coverage, transfer as horizon_transfer
from benchmarks.corpus.fori_horizon.replay import curves
from benchmarks.corpus.fori_iterations import confirmation
from benchmarks.corpus.fori_prediction import acquire as prediction, train as prediction_train
from benchmarks.corpus.fori_proposal import workloads as proposal
from benchmarks.corpus.fori_regret import workloads as regret
from benchmarks.corpus.fori_scalar import cases as scalar
from benchmarks.corpus.fori_targeted import acquire as targeted_data, registry as targeted
from benchmarks.corpus.fori_workflows import cases as workflows
from benchmarks.oracle import load_raw
from benchmarks.recovery_data import require_cpu
from jax_unroll.features import extract_features
from jax_unroll.fori_model import ForiCostPredictor
from jax_unroll.schema import FACTORS
from jax_unroll.static_indices import index_features
from jax_unroll.static_structure import structure_features

RESULTS = Path("results")


def source_tables():
    """Yield one factor curve per observed configuration in each source."""
    manifest = pd.read_csv(train_fori.SPLIT)
    for split, partitions in (("train", {"train"}), ("eval", {"historical_eval", "fresh_eval"})):
        frame, costs = train_fori.read(train_fori.DATA / f"{split}_features.csv", partitions, manifest)
        yield f"expansion/{split}", frame, costs[:, :, 1], expansion.build_workload
    for split in ("train", "sealed_eval"):
        frame, costs = train_targeted.audited_table(split)
        yield f"targeted/{split}", frame, costs[:, :, 1], targeted.build_workload
    for split in ("train", "holdout", "confirm"):
        frame, costs = prediction_train.read_generated(split)
        yield f"prediction/{split}", frame, costs[:, :, 1], spec_builder(prediction.cases(split).values())

    sources = {
        "fori_proposal/native": [c.spec for c in proposal.settings()],
        "fori_iterations/confirmation_native": confirmation.CASES,
        "fori_horizon/sweep": [*cohort.CASES, *(s for s, _, _ in horizon_transfer.settings())],
        "fori_horizon/coverage/sweep": [s for s, _, _ in coverage.matrix()],
        "fori_application/application": [s for s, _, _ in applications.settings()],
        "fori_application/transfer": [s for s, _, _ in transfer.settings()],
        "fori_application/scan_ports": [s for s, _, _ in scan_ports.settings()],
    }
    for split in ("train", "holdout"):
        sources[f"fori_regret/{split}"] = regret.cases(split).values()
    for module, name, splits in (
        (agents, "fori_agent_cases", ("train", "eval")),
        (scalar, "fori_scalar", ("train", "test")),
        (workflows, "fori_workflows", ("train", "test")),
    ):
        for split in splits:
            sources[f"{name}/{split}"] = [s for s, _, _ in module.settings(split)]
    for source, specs in sources.items():
        suffix = ".json" if source.endswith(("confirmation_native", "/sweep")) else "_runs.json"
        rows, warm = [], []
        for row, _, times in curves(RESULTS / f"{source}{suffix}"):
            rows.append({**row["features"], **{k: row[k] for k in ("workload", "family", "variant", "trip_count")}})
            warm.append(np.median(times, axis=0))
        yield source, pd.DataFrame(rows), np.array(warm), spec_builder(specs)


def spec_builder(specs):
    by_name = {spec.name: spec for spec in specs}

    def build(name, trip, factor, size):
        return by_name[name].build(trip, factor, size)

    return build


def collect():
    rows, timings = [], []
    for source, frame, warm, builder in source_tables():
        print(source, len(frame), flush=True)
        for i, row in enumerate(frame.to_dict("records")):
            if i % 64 == 0:
                jax.clear_caches()
            trip, name, variant = int(row["trip_count"]), row["workload"], row["variant"]
            workload = builder(name, trip, 1, variant)
            current = extract_features(
                workload.fn, workload.args, trip_count=trip, loop_kind="fori_loop", factor=1,
                feature_block=lambda loop: {**structure_features(loop), **index_features(loop)},
            )
            # Older archives use a different fingerprint representation.
            for key in ("num_equations", "carry_bytes", "flops_proxy", "bytes_moved_proxy"):
                if current[key] != row[key]:
                    raise ValueError(f"changed archived trace: {source} {name} {variant} {trip} {key}")
            rows.append({**current, "archive_hash": row["body_hash"], "source": source,
                         "workload": name, "variant": variant, "family": row["family"]})
            timings.append(warm[i])

    for source, path, builder, validate in (
        ("pilot", pilot.PILOT / "primary_1023_raw.csv", static_experiment.build_workload, pilot.validate_acquisition),
        ("matched", static_experiment.OUT / "matched_raw.csv", static_matched.build_workload,
         static_experiment.matched_validation),
    ):
        raw = validate(load_raw(path))[0]
        records, _ = static_experiment.prepare(raw, builder)
        for group in static_experiment.group_configs(records):
            base = group[1]
            rows.append({**base, "archive_hash": base["body_hash"], "source": source})
            timings.append([np.exp(float(group[u]["log_warm_us"])) for u in FACTORS])
    return pd.DataFrame(rows), np.asarray(timings)


def components(frame):
    """Join family, body, and declared lineages, including archived trace hashes."""
    parent = {}

    def root(key):
        parent.setdefault(key, key)
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def link(*keys):
        first, *others = keys
        for key in others:
            parent[root(key)] = root(first)

    for row in frame.itertuples():
        link(("name", row.workload), ("family", row.family),
             ("hash", row.body_hash), ("hash", row.archive_hash))

    old = pd.read_csv(train_fori.SPLIT)
    new = pd.read_csv(targeted_data.SPLIT_CSV)
    for row in pd.concat([old, new]).itertuples():
        link(("name", row.workload), ("lineage", row.related_group))
    for spec in targeted.TRAIN_SPECS:
        source = spec.provenance.source
        if source.startswith("Adapted from "):
            ancestor = source.split()[2]
            names = old.loc[(old.workload == ancestor) | (old.mechanism == ancestor), "workload"]
            for name in names:
                link(("name", spec.name), ("name", name))
    for members in static_experiment.components().values():
        link(*[("name", name) for name in members])
    for name in frame.workload.unique():
        if name.startswith("conv_"):
            link(("name", name), ("name", name.removeprefix("conv_")))
    for name, ancestor in (
        ("scalar", "scalar_recurrence"), ("elementwise", "elementwise_sine"),
        ("reduction", "reduction_vector"), ("matrix", "dense_matvec"),
    ):
        link(("name", name), ("name", ancestor))
    return pd.factorize(frame.workload.map(lambda name: str(root(("name", name)))))[0]


def replay(frame, warm):
    log_ratio = np.log(warm / warm[:, :1])
    baseline = ForiCostPredictor.effect_features(frame)
    ridge = {
        block: np.array([[static_experiment.design(
            dict(row, factor=u, has_tail=int(row["trip_count"]) % u != 0), block
        ) for u in FACTORS] for row in frame.to_dict("records")])
        for block in static_experiment.BLOCKS
    }
    trees = {block: np.column_stack((baseline, np.log1p(frame[list(fields)].to_numpy(float))))
             for block, fields in static_experiment.BLOCKS.items()}
    methods = ["zero", "median", *(f"{model}/{block}" for model in ("ridge", "trees") for block in ridge)]
    predictions = {name: np.zeros_like(log_ratio) for name in methods}
    frame["fold"] = -1
    for fold, (train, test) in enumerate(GroupKFold(8).split(frame, groups=frame.group)):
        frame.loc[test, "fold"] = fold
        predictions["median"][test] = np.median(log_ratio[train], axis=0)
        for block, matrix in ridge.items():
            fit = Ridge(alpha=.025, fit_intercept=False)
            fit.fit(matrix[train].reshape(-1, matrix.shape[-1]), log_ratio[train].ravel())
            predictions[f"ridge/{block}"][test] = fit.predict(
                matrix[test].reshape(-1, matrix.shape[-1])
            ).reshape(-1, len(FACTORS))
        for block, matrix in trees.items():
            fit = ExtraTreesRegressor(n_estimators=128, min_samples_leaf=3, random_state=583, n_jobs=1)
            fit.fit(matrix[train], log_ratio[train, 1:])
            predictions[f"trees/{block}"][test, 1:] = fit.predict(matrix[test])
    return predictions, log_ratio


def metrics(frame, warm, actual, forecasts):
    summary, choices = {}, {}
    groups = frame[["group", "workload"]]
    rng = np.random.default_rng(583)
    draws = rng.integers(frame.group.nunique(), size=(5000, frame.group.nunique()))
    errors = {name: np.abs(p[:, 1:] - actual[:, 1:]).mean(axis=1) for name, p in forecasts.items()}
    for name, forecast in forecasts.items():
        pick = forecast.argmin(axis=1)
        choices[name] = pick
        selected = warm[np.arange(len(warm)), pick]
        minimum = warm.min(axis=1)
        body = groups.assign(error=errors[name], gain=np.log(warm[:, 0] / selected)).groupby(
            ["group", "workload"]
        ).mean()
        baseline = name.split("/")[0] + "/warm_refit" if "/" in name else "zero"
        delta = groups.assign(delta=errors[name] - errors[baseline]).groupby(
            ["group", "workload"]
        ).mean().groupby(level=0).mean().delta.to_numpy()
        summary[name] = dict(
            mae=errors[name].mean(), body_weighted_mae=body.error.mean(),
            pooled_speedup=warm[:, 0].sum() / selected.sum(),
            body_weighted_speedup=np.exp(body.gain.mean()),
            within_10_percent=np.mean(selected <= 1.1 * minimum),
            worst_slowdown=np.max(selected / warm[:, 0]),
            fold_mae=frame.assign(error=errors[name]).groupby("fold").error.mean().tolist(),
            group_weighted_delta_vs_base=delta.mean(),
            delta_ci95=np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist(),
            delta_baseline=baseline,
        )
    return summary, choices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS / "static_expanded")
    args = parser.parse_args()
    require_cpu()
    frame, warm = collect()
    inventory = frame.source.value_counts().sort_index().to_dict()
    frame["group"] = components(frame)
    # Repeated acquisitions of the same workload and shape contribute once.
    # Prefer the first source in the registry and record the pre-dedup inventory.
    keep = ~frame.duplicated(["workload", "variant", "trip_count", "loop_kind", "body_hash"])
    frame, warm = frame.loc[keep].reset_index(drop=True), warm[keep.to_numpy()]
    frame["group"] = pd.factorize(frame.group)[0]
    forecasts, actual = replay(frame, warm)
    summary, choices = metrics(frame, warm, actual, forecasts)
    cohorts = {
        "original_pilot": frame.source.isin(["pilot", "matched"]),
        "static_fori": frame.loop_kind.eq("fori_loop"),
        "recent_application_scalar_workflow": frame.source.str.startswith(
            ("fori_application/", "fori_scalar/", "fori_workflows/")
        ),
    }
    cohort_metrics = {
        name: metrics(frame.loc[mask], warm[mask], actual[mask],
                      {method: pred[mask] for method, pred in forecasts.items()})[0]
        for name, mask in cohorts.items()
    }
    report = dict(
        configurations=len(frame), workload_names=frame.workload.nunique(),
        groups=frame.group.nunique(), source_rows=inventory,
        retained_source_rows=frame.source.value_counts().sort_index().to_dict(),
        folds=frame.groupby("fold").size().tolist(), metrics=summary, cohort_metrics=cohort_metrics,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    detail = frame[["workload", "family", "source", "variant", "trip_count", "loop_kind",
                    "body_hash", "archive_hash", "group", "fold"]].copy()
    for j, factor in enumerate(FACTORS):
        detail[f"warm_us_{factor}"] = warm[:, j]
        for name, pred in forecasts.items():
            detail[f"{name}_log_ratio_{factor}"] = pred[:, j]
    for name, pick in choices.items():
        detail[f"{name}_factor"] = np.asarray(FACTORS)[pick]
    detail.to_csv(args.out / "predictions.csv", index=False)
    print(pd.DataFrame(summary).T[["mae", "body_weighted_mae", "body_weighted_speedup", "pooled_speedup"]])


if __name__ == "__main__":
    main()
