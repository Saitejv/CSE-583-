# Jaxpr feature ablation on the expanded CPU corpus

The structure features helped the original ridge design transfer across families. The combined structure and index features gave Extra Trees a small reduction in pooled prediction error and reduced the warm speedup of its selected factors.

## Data and method

The replay used 1,177 configurations with timings for factors 1, 2, 4, and 8, drawn from 315 workload names and 105 connected groups. It combined the original pilot and matched-input checks with the expansion, targeted, generated, proposal, horizon, regret, agent, application, scalar, and workflow datasets. The source inventory contains 1,195 configurations before removing 18 repeated acquisitions of identical workload, variant, trip count, loop kind, and current body hash. The first listed source supplies the timing for any duplicate. Existing sweep timings supply the labels, and the current factor-1 Jaxpr supplies the additional features.

Eight folds keep whole families, workload names, identical current or archived body hashes, and known adaptation lineages together. Each configuration is scored by a fit that excluded its group. This is a retrospective replay over the combined archives, including previously scored partitions. The folds provide an out-of-group comparison on these archives.

The ridge fits reuse the original experiment's warm-effect design and penalty. Extra Trees uses the existing fori_loop predictor's base effect features with a fixed 128-tree fit and a minimum leaf size of three. For each estimator, the ablation adds structure, indices, or both. MAE measures the absolute error in predicted log warm-time ratios for factors 2, 4, and 8 against factor 1. Warm speedup replays the predicted fastest factor using saved timings and excludes tracing, inference, and compilation costs.

## Results

| Model | Added features | Pooled log-ratio MAE ↓ | Equal-workload log-ratio MAE ↓ | Pooled warm speedup vs factor 1 ↑ |
|---|---|---:|---:|---:|
| Zero effect | — | 0.3055 | 0.2821 | 1.0000× |
| Ridge | — | 0.3370 | 0.3273 | 1.0025× |
| Ridge | Structure | 0.3135 | 0.3017 | 1.0056× |
| Ridge | Index provenance | 0.3463 | 0.3392 | 1.0010× |
| Ridge | Both | 0.3175 | 0.3048 | 1.0007× |
| Extra Trees | — | 0.2594 | 0.2429 | 1.0294× |
| Extra Trees | Structure | 0.2618 | 0.2420 | 1.0224× |
| Extra Trees | Index provenance | 0.2599 | 0.2402 | 1.0116× |
| Extra Trees | Both | 0.2586 | 0.2377 | 1.0134× |

For ridge, structure alone reduced pooled error by 7.0% versus the same-design refit. The equal-group paired MAE difference was −0.0268 with a bootstrap interval of [−0.0518, −0.0018]. Its pooled error remained above the zero-effect baseline.

For Extra Trees, adding both blocks reduced pooled error by 0.3% and equal-workload error by 2.1%. The equal-group paired MAE difference was −0.0093 [−0.0194, +0.0011]. The fraction of configurations within 10% of the fastest measured factor went from 85.7% to 84.8%. On the 46 application, scalar, and workflow configurations, the same ablation changed pooled error from 0.1675 to 0.1663 and pooled speedup from 1.1046× to 1.0593×.

The feature additions improve some error metrics on this corpus. The base Extra Trees model still has the strongest pooled warm factor selection among the tested fits.

## Reproduction

```sh
PYTHONPATH=src:. JAX_PLATFORMS=cpu .venv/bin/python -m benchmarks.corpus.static_expanded
```

[Source inventory, fold and cohort metrics](../results/static_expanded/report.json) · [Per-configuration predictions and factor choices](../results/static_expanded/predictions.csv)
