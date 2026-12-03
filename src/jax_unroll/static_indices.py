"""Experimental index-kind/provenance block, separate from frozen features v1.

Provenance describes SSA input dependency, not actual index values. ``constant``
means loop invariant (including runtime arguments closed over by the body), not
known at compile time. A carried value may be deterministic or data dependent;
we conservatively call either ``carry``. No inference of locality, uniqueness,
or collisions is attempted. Mixed dynamic origins increment each source count.
"""
from __future__ import annotations

from typing import Any

from jax.extend import core

from jax_unroll.features import LoopBody

KINDS = ("gather", "scatter", "scatter_add", "scatter_min", "scatter_other")
SOURCES = ("constant", "counter", "scanned", "carry", "unknown")
INDEX_COLUMNS = tuple(f"index_{kind}_count" for kind in KINDS) + tuple(
    f"index_from_{source}" for source in SOURCES
) + ("index_mixed_sources_count", "index_opaque_call_count")
_SOURCE_MASKS = {source: 1 << bit for bit, source in enumerate(SOURCES)}
_SOURCE_COLUMNS = tuple((mask, f"index_from_{source}") for source, mask in _SOURCE_MASKS.items())


_KIND_COLUMNS = tuple(f"index_{kind}_count" for kind in KINDS)
_KIND_INDEX = {kind: idx for idx, kind in enumerate(KINDS)}


def _nested_jaxprs(value: Any) -> list[core.Jaxpr]:
    if hasattr(value, "jaxpr"):
        return [value.jaxpr]
    if isinstance(value, core.Jaxpr):
        return [value]
    if isinstance(value, (tuple, list)):
        found: list[core.Jaxpr] = []
        for item in value:
            found.extend(_nested_jaxprs(item))
        return found
    return []


def index_features(loop: LoopBody) -> dict[str, int]:
    """Count indexed operations and conservative transitive index origins.

    ``jit``/``pjit`` calls are interpreted positionally through their Jaxpr.
    Unsupported control-flow regions are traversed with unknown origins for
    counting, and their outputs retain an unknown marker. Only an explicitly
    declared fori_loop gives the leading carry the counter interpretation.
    """
    kind_counts = [0, 0, 0, 0, 0]
    from_constant = 0
    from_counter = 0
    from_scanned = 0
    from_carry = 0
    from_unknown = 0
    mixed_sources_count = 0
    opaque_call_count = 0
    constant = _SOURCE_MASKS["constant"]
    counter = _SOURCE_MASKS["counter"]
    scanned = _SOURCE_MASKS["scanned"]
    carry = _SOURCE_MASKS["carry"]
    unknown = _SOURCE_MASKS["unknown"]
    non_const_mask = ~constant

    def walk(jaxpr: core.Jaxpr, inputs: list[int]) -> list[int]:
        nonlocal from_constant, from_counter, from_scanned, from_carry, from_unknown
        nonlocal mixed_sources_count, opaque_call_count
        env: dict[core.Var, int] = dict(zip(jaxpr.invars, inputs, strict=True))
        for var in jaxpr.constvars:
            env[var] = constant
        env_get = env.get

        for eqn in jaxpr.eqns:
            name = eqn.primitive.name
            params = eqn.params
            if name in ("jit", "pjit") and "jaxpr" in params:
                inner = params["jaxpr"]
                inner = getattr(inner, "jaxpr", inner)
                inner_inputs = [
                    env_get(var, unknown) if isinstance(var, core.Var) else constant
                    for var in eqn.invars
                ]
                for var, origin in zip(eqn.outvars, walk(inner, inner_inputs), strict=True):
                    if isinstance(var, core.Var):
                        env[var] = origin
                continue
            scatter = name.startswith("scatter")
            if name == "gather" or scatter:
                kind = name.replace("-", "_") if "-" in name else name
                idx = _KIND_INDEX.get(kind, 4)
                kind_counts[idx] += 1
                if len(eqn.invars) > 1:
                    iv1 = eqn.invars[1]
                    index_source = env_get(iv1, unknown) if isinstance(iv1, core.Var) else constant
                else:
                    index_source = unknown
                if index_source & constant:
                    from_constant += 1
                if index_source & counter:
                    from_counter += 1
                if index_source & scanned:
                    from_scanned += 1
                if index_source & carry:
                    from_carry += 1
                if index_source & unknown:
                    from_unknown += 1
                if index_source.bit_count() > 1:
                    mixed_sources_count += 1
            combined = 0
            for var in eqn.invars:
                combined |= env_get(var, unknown) if isinstance(var, core.Var) else constant
            opaque = False
            if params:
                for key, value in params.items():
                    if scatter and key == "update_jaxpr":
                        continue
                    for inner in _nested_jaxprs(value):
                        opaque = True
                        walk(inner, [unknown] * len(inner.invars))
            if opaque:
                opaque_call_count += 1
                combined |= unknown
            combined = (combined & non_const_mask) or constant
            for var in eqn.outvars:
                if isinstance(var, core.Var):
                    env[var] = combined
        return [
            env_get(var, unknown) if isinstance(var, core.Var) else constant
            for var in jaxpr.outvars
        ]

    num_consts = loop.num_consts
    carry_stop = num_consts + loop.num_carry
    is_fori = loop.loop_kind == "fori_loop"
    inputs = [
        constant
        if position < num_consts
        else (counter if (is_fori and position == num_consts) else carry)
        if position < carry_stop
        else scanned
        for position in range(len(loop.jaxpr.invars))
    ]
    walk(loop.jaxpr, inputs)
    return {
        _KIND_COLUMNS[0]: kind_counts[0],
        _KIND_COLUMNS[1]: kind_counts[1],
        _KIND_COLUMNS[2]: kind_counts[2],
        _KIND_COLUMNS[3]: kind_counts[3],
        _KIND_COLUMNS[4]: kind_counts[4],
        "index_from_constant": from_constant,
        "index_from_counter": from_counter,
        "index_from_scanned": from_scanned,
        "index_from_carry": from_carry,
        "index_from_unknown": from_unknown,
        "index_mixed_sources_count": mixed_sources_count,
        "index_opaque_call_count": opaque_call_count,
    }
