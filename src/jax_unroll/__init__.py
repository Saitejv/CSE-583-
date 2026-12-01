"""Compilation-budget-aware loop unroll selection for JAX.

Phase status (see TASKS.md):
    Phase 0: package scaffolding.
    Phase 1: workload registry and measurement sweep.
    Phase 2: Jaxpr features, baselines, dataset, and frozen splits.
    Phase 3: cost model and selector.
    Phase 4: opt-in fori_loop and compile-once CPU reductions.
"""

from __future__ import annotations

from jax_unroll.auto_loop import auto_fori_loop, auto_scan, precompute_fori_loop
from jax_unroll.cost_aware_fori import CostAwareForiPredictor, cost_aware_engine
from jax_unroll.schema import FACTORS, FEATURE_VERSION
from jax_unroll.selector import (
    DecisionEngine,
    HorizonPolicy,
    PayoffPolicy,
    RiskAwarePolicy,
    SavingsPolicy,
)

__version__ = "0.1.0"

__all__ = [
    "FACTORS",
    "FEATURE_VERSION",
    "CostAwareForiPredictor",
    "DecisionEngine",
    "HorizonPolicy",
    "PayoffPolicy",
    "RiskAwarePolicy",
    "SavingsPolicy",
    "__version__",
    "auto_fori_loop",
    "auto_scan",
    "cost_aware_engine",
    "precompute_fori_loop",
]
