"""Experimental static structure block, schema ``static-structure-v1``.

These are SSA graph proxies, not compiler traffic estimates. Static slices of
carry-derived values expose neighborhood-style structure, but do not establish
an exact stencil radius, cache locality, aliasing, or bytes physically copied.
Only jit/pjit wrappers are inlined. Other nested regions are conservatively
opaque: their outputs may depend on every input and count as one path step.
No lowering, compilation, execution, or runtime array inspection occurs here.
"""
from __future__ import annotations

from jax.extend import core

from jax_unroll.features import LoopBody, _as_jaxpr, _aval_bytes

STRUCTURE_VERSION = "static-structure-v1"
STRUCTURE_COLUMNS = (
    "slice_count", "concatenate_count", "carry_slice_count",
    "carry_slice_bytes", "carry_concatenate_count", "carry_updated_bytes",
    "carry_dependency_bytes", "carry_dependency_pairs",
    "carry_to_carry_max_depth", "structural_opaque_count",
)


def _has_nested_jaxpr(params: dict) -> bool:
    for value in params.values():
        if hasattr(value, "jaxpr") or isinstance(value, core.Jaxpr):
            return True
        if isinstance(value, (list, tuple)):
            for child in value:
                if hasattr(child, "jaxpr") or isinstance(child, core.Jaxpr):
                    return True
    return False


def structure_features(loop: LoopBody) -> dict[str, int]:
    """Characterize explicit slice/concatenate structure and carry feedback.

    ``carry_dependency_pairs`` counts distinct (input carry, next carry) paths;
    ``carry_dependency_bytes`` counts each participating input carry once.
    Path depth counts primitive equations after jit inlining; directly forwarded
    carry has depth zero. The explicitly identified fori counter is excluded.
    ``carry_updated_bytes`` counts abstract output bytes with a different SSA
    identity from the corresponding input, including replacement by scanned data.
    It does not claim that every element changes or that a copy is performed.
    """
    start = loop.num_consts + int(loop.loop_kind == "fori_loop" and loop.num_carry > 0)
    stop = loop.num_consts + loop.num_carry
    carries = loop.jaxpr.invars[start:stop]
    state: dict[int, dict[int, int]] = {
        id(value): {index: 0} for index, value in enumerate(carries)
    }

    no_dependencies: dict[int, int] = {}
    slice_count = 0
    concatenate_count = 0
    carry_slice_count = 0
    carry_slice_bytes = 0
    carry_concatenate_count = 0
    structural_opaque_count = 0

    def walk(jaxpr: core.Jaxpr, env: dict[int, dict[int, int]]) -> list[dict[int, int]]:
        nonlocal slice_count, concatenate_count, carry_slice_count, carry_slice_bytes
        nonlocal carry_concatenate_count, structural_opaque_count
        env_get = env.get
        for eqn in jaxpr.eqns:
            name = eqn.primitive.name
            params = eqn.params
            if name in ("jit", "pjit") and "jaxpr" in params:
                inner = _as_jaxpr(params["jaxpr"])
                inner_env = {
                    id(var): env_get(id(value), no_dependencies)
                    for var, value in zip(inner.invars, eqn.invars, strict=True)
                }
                outputs = walk(inner, inner_env)
                for var, deps in zip(eqn.outvars, outputs, strict=True):
                    env[id(var)] = deps
                continue
            parents: dict[int, int] = {}
            for value in eqn.invars:
                dependencies = env_get(id(value))
                if dependencies:
                    for source, depth in dependencies.items():
                        next_depth = depth + 1
                        prev_depth = parents.get(source, 0)
                        if next_depth > prev_depth:
                            parents[source] = next_depth
            if name == "slice":
                slice_count += 1
                if parents:
                    carry_slice_count += 1
                    for v in eqn.outvars:
                        carry_slice_bytes += _aval_bytes(v.aval)
            elif name == "concatenate":
                concatenate_count += 1
                if parents:
                    carry_concatenate_count += 1
            if params and _has_nested_jaxpr(params):
                structural_opaque_count += 1
            for value in eqn.outvars:
                env[id(value)] = parents
        return [env_get(id(value), no_dependencies) for value in jaxpr.outvars]

    output_dependencies = walk(loop.jaxpr, state)
    output_start = int(loop.loop_kind == "fori_loop" and loop.source == "loop" and loop.num_carry > 0)
    output_stop = output_start + len(carries)
    outputs = loop.jaxpr.outvars[output_start:output_stop]
    dependencies = output_dependencies[output_start:output_stop]
    used: set[int] = set()
    carry_updated_bytes = 0
    carry_dependency_pairs = 0
    carry_to_carry_max_depth = 0
    for carry, output, deps in zip(carries, outputs, dependencies, strict=True):
        if output is not carry:
            carry_updated_bytes += _aval_bytes(output.aval)
        if deps:
            used.update(deps)
            carry_dependency_pairs += len(deps)
            max_d = max(deps.values())
            if max_d > carry_to_carry_max_depth:
                carry_to_carry_max_depth = max_d
    return {
        "slice_count": slice_count,
        "concatenate_count": concatenate_count,
        "carry_slice_count": carry_slice_count,
        "carry_slice_bytes": carry_slice_bytes,
        "carry_concatenate_count": carry_concatenate_count,
        "carry_updated_bytes": carry_updated_bytes,
        "carry_dependency_bytes": sum(_aval_bytes(carries[index].aval) for index in used),
        "carry_dependency_pairs": carry_dependency_pairs,
        "carry_to_carry_max_depth": carry_to_carry_max_depth,
        "structural_opaque_count": structural_opaque_count,
    }
