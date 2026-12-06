"""Static Jaxpr feature extraction for fixed-trip-count loops.

The public entry point is :func:`extract_features`. It traces a jitted loop
function (or a bare loop body) with ``jax.make_jaxpr``, locates the loop
primitive, and derives a flat, JSON/CSV-serializable feature dictionary from the
body Jaxpr. It never lowers, compiles, or benchmarks a candidate factor.

JAX 0.12 traces ``lax.fori_loop`` with Python-integer bounds to the ``scan``
primitive, so a ``fori_loop`` body is handled by the same code path as
``scan``; its integer counter is excluded from the loop-carried state features.
Dynamic-bound ``fori_loop`` / ``while_loop`` bodies trace to ``while`` and are
recognized but not fully characterized (see ``docs/features.md``). The fori
counter is stripped only when the caller requests ``loop_kind="fori_loop"``;
with no requested kind, the traced primitive is reported as ``loop_kind``
(``scan`` or ``while``) and the carry is counted as-is.
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass
from enum import Enum
from threading import RLock
from typing import Any, Callable, Mapping, Sequence
from weakref import WeakKeyDictionary

import jax
import numpy as np
from jax.extend import core

from jax_unroll.schema import FEATURE_COLUMNS

__all__ = [
    "FEATURE_COLUMNS",
    "FeatureExtractionError",
    "LoopBody",
    "extract_features",
    "extract_features_from_workload",
    "extract_loop_body",
]

_LOOP_PRIMITIVES = frozenset({"scan", "while"})
_INLINED_PRIMITIVES = frozenset({"jit", "pjit"})

_ELEMENTWISE_PRIMITIVES = frozenset(
    {
        "abs",
        "acos",
        "acosh",
        "add",
        "and",
        "asin",
        "asinh",
        "atan",
        "atan2",
        "atanh",
        "bessel_i0e",
        "bessel_i1e",
        "betainc",
        "cbrt",
        "ceil",
        "clamp",
        "complex",
        "conj",
        "cos",
        "cosh",
        "digamma",
        "div",
        "eq",
        "erf",
        "erfc",
        "erf_inv",
        "exp",
        "expm1",
        "floor",
        "ge",
        "gt",
        "igamma",
        "igammac",
        "imag",
        "integer_pow",
        "le",
        "lgamma",
        "log",
        "log1p",
        "logistic",
        "lt",
        "max",
        "min",
        "mul",
        "ne",
        "neg",
        "not",
        "or",
        "pow",
        "real",
        "reciprocal",
        "relu",
        "rem",
        "round",
        "rsqrt",
        "select",
        "select_n",
        "shift_left",
        "shift_right_arithmetic",
        "shift_right_logical",
        "sign",
        "sin",
        "sinh",
        "softplus",
        "sqrt",
        "square",
        "sub",
        "tan",
        "tanh",
        "xor",
    }
)
_DOT_PRIMITIVES = frozenset({"dot", "dot_general"})
_GATHER_SCATTER_PRIMITIVES = frozenset(
    {
        "dynamic_index_in_dim",
        "dynamic_slice",
        "dynamic_slice_in_dim",
        "dynamic_update_slice",
        "dynamic_update_slice_in_dim",
        "gather",
        "index_in_dim",
        "scatter",
        "slice",
        "static_index_in_dim",
    }
)
_CONVERT_PRIMITIVES = frozenset({"bitcast_convert_type", "convert_element_type"})


class FeatureExtractionError(RuntimeError):
    """Raised when a loop body cannot be traced or located."""


@dataclass(frozen=True)
class LoopBody:
    """A traced loop body plus the static structure needed for features."""

    loop_kind: str
    loop_primitive: str
    jaxpr: core.Jaxpr
    num_consts: int
    num_carry: int
    num_xs: int
    unroll: int | None
    source: str


_FeatureAnalysis = Callable[[LoopBody], dict[str, Any]]
_FeatureLayout = tuple[_FeatureAnalysis, str, str, str, int, int, int, bool | None]
_loop_features_cache: WeakKeyDictionary[core.Jaxpr, dict[_FeatureLayout, dict[str, Any]]] = WeakKeyDictionary()
_jaxpr_fingerprint_cache: WeakKeyDictionary[core.Jaxpr, tuple[Any, ...] | None] = WeakKeyDictionary()
_BODY_HASH_CACHE_MAX = 512
_body_hash_cache: dict[tuple[Any, bool], str] = {}
_loop_features_lock = RLock()
_UNHASHABLE = object()
_FP_MISS = object()


def _cached_loop_features(
    loop: LoopBody, analyze: _FeatureAnalysis, *, print_color: bool | None = None,
) -> dict[str, Any]:
    """Share static analysis across contexts without retaining the JAX body."""
    layout = (
        analyze, loop.loop_kind, loop.loop_primitive, loop.source,
        loop.num_consts, loop.num_carry, loop.num_xs, print_color,
    )
    with _loop_features_lock:
        layouts = _loop_features_cache.get(loop.jaxpr)
        features = layouts.get(layout) if layouts is not None else None
    if features is None:
        features = analyze(loop)
        with _loop_features_lock:
            _loop_features_cache.setdefault(loop.jaxpr, {})[layout] = features
    return features


def _prod(shape: Sequence[int]) -> int:
    return int(math.prod(int(dim) for dim in shape))


def _aval_metrics(aval: Any) -> tuple[int, int, int, int, Any]:
    """Return ``(bytes, elements, dtype_bits, rank, dtype)`` for an abstract value."""
    try:
        elems = aval.size
        dtype = aval.dtype
        itemsize = dtype.itemsize
        rank = len(aval.shape)
        if type(elems) is int and type(itemsize) is int:
            return elems * itemsize, elems, itemsize * 8, rank, dtype
        return int(elems) * int(itemsize), int(elems), int(itemsize) * 8, rank, dtype
    except Exception:
        return _aval_metrics_slow(aval)


def _aval_metrics_slow(aval: Any) -> tuple[int, int, int, int, Any]:
    try:
        elems = _prod(aval.shape)
    except Exception:
        elems = 0
    try:
        dtype = getattr(aval, "dtype", None)
        itemsize = int(np.dtype(dtype).itemsize)
    except Exception:
        dtype = None
        itemsize = 0
    try:
        rank = len(aval.shape)
    except Exception:
        rank = 0
    return elems * itemsize, elems, itemsize * 8, rank, dtype


def _aval_bytes(aval: Any) -> int:
    return _aval_metrics(aval)[0]


def _aval_elements(aval: Any) -> int:
    return _aval_metrics(aval)[1]


def _aval_dtype_bits(aval: Any) -> int:
    return _aval_metrics(aval)[2]


def _json_shapes(avals: Sequence[Any]) -> str:
    return "[" + ",".join("[" + ",".join(map(str, aval.shape)) + "]" for aval in avals) + "]"


def _array_fingerprint(value: Any) -> Any:
    if isinstance(value, (bool, int, float, str, bytes)):
        return type(value), value
    if isinstance(value, np.generic):
        return type(value), value.dtype, value.tobytes()
    if hasattr(value, "__array__"):
        arr = np.asarray(value)
        payload = arr.tobytes()
        if arr.size > 64:
            payload = hashlib.sha256(payload).digest()
        return arr.dtype, arr.shape, payload
    return _UNHASHABLE


def _literal_fingerprint(lit: core.Literal) -> Any:
    payload = _array_fingerprint(lit.val)
    if payload is _UNHASHABLE:
        return _UNHASHABLE
    aval = lit.aval
    return ("L", aval.shape, aval.dtype, getattr(aval, "weak_type", False), payload)


def _param_fingerprint(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str, bytes, np.dtype)):
        return type(value), value
    if isinstance(value, Enum):
        return type(value), value.name
    if isinstance(value, np.generic):
        return type(value), value.dtype, value.tobytes()
    if isinstance(value, slice):
        return (slice, value.start, value.stop, value.step)
    if isinstance(value, (tuple, list)):
        items = []
        for item in value:
            fp = _param_fingerprint(item)
            if fp is _UNHASHABLE:
                return _UNHASHABLE
            items.append(fp)
        return (type(value), tuple(items))
    if isinstance(value, dict):
        items = []
        for key in sorted(value):
            fp = _param_fingerprint(value[key])
            if fp is _UNHASHABLE:
                return _UNHASHABLE
            items.append((key, fp))
        return ("dict", tuple(items))
    if isinstance(value, frozenset):
        items = [_param_fingerprint(item) for item in value]
        if _UNHASHABLE in items:
            return _UNHASHABLE
        return (frozenset, frozenset(items))
    if isinstance(value, core.ClosedJaxpr):
        jk = _jaxpr_fingerprint(value.jaxpr)
        if jk is None:
            return _UNHASHABLE
        consts = []
        for const in value.consts:
            cf = _array_fingerprint(const)
            if cf is _UNHASHABLE:
                return _UNHASHABLE
            consts.append(cf)
        return ("cj", jk, tuple(consts))
    if isinstance(value, core.Jaxpr):
        jk = _jaxpr_fingerprint(value)
        return _UNHASHABLE if jk is None else ("j", jk)
    cls = type(value)
    if cls.__module__.startswith("jax"):
        name = cls.__name__
        if name == "UnspecifiedValue":
            return cls
        if name in ("Mesh", "AbstractMesh", "NamedSharding", "SingleDeviceSharding"):
            return (cls, repr(value))
    return _UNHASHABLE


def _jaxpr_fingerprint(jaxpr: core.Jaxpr) -> tuple[Any, ...] | None:
    """Return a lossless canonical structural key for ``jaxpr``, or None if unhashable."""
    with _loop_features_lock:
        try:
            cached = _jaxpr_fingerprint_cache.get(jaxpr, _FP_MISS)
        except TypeError:
            cached = _FP_MISS
        if cached is not _FP_MISS:
            return cached
    fp = _compute_jaxpr_fingerprint(jaxpr)
    with _loop_features_lock:
        try:
            _jaxpr_fingerprint_cache[jaxpr] = fp
        except TypeError:
            pass
    return fp


def _compute_jaxpr_fingerprint(jaxpr: core.Jaxpr) -> tuple[Any, ...] | None:
    var_ids: dict[Any, int] = {}
    nxt = 0
    constvars = []
    for var in jaxpr.constvars:
        var_ids[var] = nxt
        nxt += 1
        aval = var.aval
        constvars.append((aval.shape, aval.dtype, getattr(aval, "weak_type", False)))
    invars = []
    for var in jaxpr.invars:
        var_ids[var] = nxt
        nxt += 1
        aval = var.aval
        invars.append((aval.shape, aval.dtype, getattr(aval, "weak_type", False)))
    eqns = []
    for eqn in jaxpr.eqns:
        eqn_in = []
        for var in eqn.invars:
            if isinstance(var, core.Literal):
                lit_fp = _literal_fingerprint(var)
                if lit_fp is _UNHASHABLE:
                    return None
                eqn_in.append(lit_fp)
            else:
                eqn_in.append(var_ids.get(var, -1))
        eqn_out = []
        for var in eqn.outvars:
            var_ids[var] = nxt
            nxt += 1
            aval = var.aval
            eqn_out.append((aval.shape, aval.dtype, getattr(aval, "weak_type", False)))
        if eqn.params:
            params_fp = _param_fingerprint(eqn.params)
            if params_fp is _UNHASHABLE:
                return None
        else:
            params_fp = ()
        effects = tuple(sorted(map(repr, eqn.effects))) if eqn.effects else ()
        eqns.append((eqn.primitive.name, tuple(eqn_in), tuple(eqn_out), params_fp, effects))
    outvars = []
    for var in jaxpr.outvars:
        if isinstance(var, core.Literal):
            lit_fp = _literal_fingerprint(var)
            if lit_fp is _UNHASHABLE:
                return None
            outvars.append(lit_fp)
        else:
            outvars.append(var_ids.get(var, -1))
    effects = tuple(sorted(map(repr, jaxpr.effects))) if jaxpr.effects else ()
    return (tuple(constvars), tuple(invars), tuple(eqns), tuple(outvars), effects)


def _body_hash(jaxpr: core.Jaxpr, print_color: bool) -> str:
    """Compute JAX's printed body hash, memoized by canonical Jaxpr structure."""
    fp = _jaxpr_fingerprint(jaxpr)
    if fp is not None:
        cache_key = (fp, print_color)
        with _loop_features_lock:
            cached = _body_hash_cache.get(cache_key)
        if cached is not None:
            return cached
        digest = hashlib.sha256(str(jaxpr).encode("utf-8")).hexdigest()[:16]
        with _loop_features_lock:
            if len(_body_hash_cache) >= _BODY_HASH_CACHE_MAX and cache_key not in _body_hash_cache:
                _body_hash_cache.pop(next(iter(_body_hash_cache)))
            _body_hash_cache[cache_key] = digest
        return digest
    return hashlib.sha256(str(jaxpr).encode("utf-8")).hexdigest()[:16]


def _iter_loop_candidates(
    jaxpr: core.Jaxpr,
) -> list[tuple[core.JaxprEqn, str]]:
    """Collect loop equations, looking through jit/pjit wrappers.

    A jitted loop function traces to a top-level ``jit`` equation whose nested
    Jaxpr contains the ``scan``/``while``; descending into those wrappers is
    required for ``extract_features(jax.jit(fn), ...)`` to work. Nested loops
    inside a loop body are not searched once a loop equation is found.
    """
    candidates: list[tuple[core.JaxprEqn, str]] = []
    for eqn in jaxpr.eqns:
        primitive = eqn.primitive.name
        if primitive in _LOOP_PRIMITIVES:
            candidates.append((eqn, primitive))
        elif primitive in _INLINED_PRIMITIVES and "jaxpr" in eqn.params:
            candidates.extend(_iter_loop_candidates(_as_jaxpr(eqn.params["jaxpr"])))
    return candidates


def _find_loop_eqn(
    jaxpr: core.Jaxpr,
    requested_kind: str | None,
) -> tuple[core.JaxprEqn, str]:
    candidates = _iter_loop_candidates(jaxpr)
    if not candidates:
        raise FeatureExtractionError(
            "no scan/while loop found in traced function; pass body_fn=... for a "
            "bare loop body"
        )
    if len(candidates) > 1:
        raise FeatureExtractionError(
            f"found {len(candidates)} scan/while loops in the traced function; "
            "feature extraction supports exactly one top-level loop per function"
        )
    if requested_kind == "scan":
        for eqn, primitive in candidates:
            if primitive == "scan":
                return eqn, "scan"
        raise FeatureExtractionError(
            "requested loop_kind='scan' but the traced function contains only a "
            "while loop; dynamic trip counts are out of scope, so pass "
            "loop_kind='fori_loop' or use a static-bound loop"
        )
    if requested_kind == "fori_loop":
        for eqn, primitive in candidates:
            if primitive == "scan":
                return eqn, "scan"
        for eqn, primitive in candidates:
            if primitive == "while":
                return eqn, "while"
    if requested_kind == "while":
        for eqn, primitive in candidates:
            if primitive == "while":
                return eqn, "while"
        raise FeatureExtractionError(
            "requested loop_kind='while' but the traced function contains only a "
            "scan loop; use loop_kind='scan' or 'fori_loop'"
        )
    return candidates[0]


def _as_jaxpr(value: Any) -> core.Jaxpr:
    return value.jaxpr if hasattr(value, "jaxpr") else value


def _parse_scan(eqn: core.JaxprEqn, loop_kind: str) -> LoopBody:
    params = eqn.params
    jaxpr = _as_jaxpr(params["jaxpr"])
    if "ft_in" in params:
        consts_tree, carry_tree, xs_tree = params["ft_in"].unpack()
        num_consts = len(consts_tree)
        num_carry = len(carry_tree)
        num_xs = len(xs_tree)
    else:  # older JAX scan params
        num_consts = int(params["num_consts"])
        num_carry = int(params["num_carry"])
        num_xs = len(jaxpr.invars) - num_consts - num_carry
    return LoopBody(
        loop_kind=loop_kind,
        loop_primitive="scan",
        jaxpr=jaxpr,
        num_consts=num_consts,
        num_carry=num_carry,
        num_xs=num_xs,
        unroll=params.get("unroll"),
        source="loop",
    )


def _parse_while(eqn: core.JaxprEqn, loop_kind: str) -> LoopBody:
    params = eqn.params
    jaxpr = _as_jaxpr(params["body_jaxpr"])
    num_consts = int(params.get("body_nconsts", 0))
    num_carry = max(len(jaxpr.invars) - num_consts, 0)
    return LoopBody(
        loop_kind=loop_kind,
        loop_primitive="while",
        jaxpr=jaxpr,
        num_consts=num_consts,
        num_carry=num_carry,
        num_xs=0,
        unroll=None,
        source="loop",
    )


def extract_loop_body(
    fn: Callable[..., Any] | None = None,
    args: Sequence[Any] = (),
    *,
    loop_kind: str | None = None,
    body_fn: Callable[..., Any] | None = None,
    body_args: Sequence[Any] = (),
    body_num_consts: int = 0,
    body_num_xs: int = 0,
    closed_jaxpr: Any = None,
) -> LoopBody:
    """Trace ``fn`` (or ``body_fn``) and return its loop-body structure.

    ``fn`` must contain exactly one ``scan`` or ``while`` loop; loops behind
    ``jit``/``pjit`` wrappers are found by descending into the wrapper, and a
    function with more than one loop raises ``FeatureExtractionError``. When a
    bare body is supplied through ``body_fn``, the caller states how many
    leading body inputs are closed-over constants via ``body_num_consts`` and
    how many trailing body inputs are scanned values via ``body_num_xs``; the
    remaining inputs are loop-carried state.

    Pass `closed_jaxpr` to inspect an already captured `jax.make_jaxpr` result.

    With ``loop_kind=None`` the reported kind is the traced primitive
    (``scan`` or ``while``) and the carry is counted as-is. Pass
    ``loop_kind="fori_loop"`` to mark a loop whose carry starts with the
    ``fori_loop`` counter; only then is that counter stripped from the
    loop-carried state and output features.
    """

    if loop_kind not in {None, "scan", "fori_loop", "while"}:
        raise ValueError(
            f"loop_kind must be 'scan', 'fori_loop', 'while', or None, got {loop_kind!r}"
        )

    if sum(value is not None for value in (fn, body_fn, closed_jaxpr)) != 1:
        raise ValueError("pass exactly one of fn, body_fn, or closed_jaxpr")
    if body_fn is not None:
        closed = jax.make_jaxpr(body_fn)(*body_args)
        jaxpr = closed.jaxpr
        kind = loop_kind or "scan"
        num_consts = int(body_num_consts)
        num_xs = int(body_num_xs)
        if num_consts < 0 or num_consts > len(jaxpr.invars):
            raise ValueError("body_num_consts must be within the body input count")
        if num_xs < 0 or num_consts + num_xs > len(jaxpr.invars):
            raise ValueError(
                "body_num_consts + body_num_xs must be within the body input count"
            )
        num_carry = len(jaxpr.invars) - num_consts - num_xs
        return LoopBody(
            loop_kind=kind,
            loop_primitive="body",
            jaxpr=jaxpr,
            num_consts=num_consts,
            num_carry=num_carry,
            num_xs=num_xs,
            unroll=None,
            source="body",
        )

    closed = jax.make_jaxpr(fn)(*args) if closed_jaxpr is None else closed_jaxpr
    eqn, primitive = _find_loop_eqn(closed.jaxpr, loop_kind)
    # With no requested kind, report the traced primitive verbatim ("scan" or
    # "while") and count the carry as-is. Counter stripping in
    # ``extract_features`` only applies to an explicitly requested
    # ``loop_kind="fori_loop"``, whose loop carries the counter first.
    kind = loop_kind or primitive
    if primitive == "scan":
        return _parse_scan(eqn, kind)
    return _parse_while(eqn, kind)


def _classify(primitive: str) -> str:
    if primitive in _DOT_PRIMITIVES:
        return "dot"
    if primitive in _GATHER_SCATTER_PRIMITIVES:
        return "gather_scatter"
    if primitive in _CONVERT_PRIMITIVES:
        return "convert"
    if primitive.startswith("reduce_") or primitive in {"argmax", "argmin"}:
        return "reduce"
    if primitive in _ELEMENTWISE_PRIMITIVES:
        return "elementwise"
    return "other"


def _dot_flops(eqn: core.JaxprEqn) -> int:
    try:
        lhs = eqn.invars[0].aval
        rhs = eqn.invars[1].aval
        dimension_numbers = eqn.params.get("dimension_numbers")
        if dimension_numbers is None:
            return 0
        (lhs_contract, rhs_contract), (lhs_batch, rhs_batch) = dimension_numbers
        lhs_batch = tuple(lhs_batch)
        rhs_batch = tuple(rhs_batch)
        lhs_contract = tuple(lhs_contract)
        rhs_contract = tuple(rhs_contract)
        batch = _prod([lhs.shape[i] for i in lhs_batch])
        m = _prod(
            [
                lhs.shape[i]
                for i in range(len(lhs.shape))
                if i not in set(lhs_contract) | set(lhs_batch)
            ]
        )
        n = _prod(
            [
                rhs.shape[i]
                for i in range(len(rhs.shape))
                if i not in set(rhs_contract) | set(rhs_batch)
            ]
        )
        k = _prod([lhs.shape[i] for i in lhs_contract])
        return 2 * batch * m * n * k
    except Exception:
        return 0


def _eqn_flops(eqn: core.JaxprEqn, category: str) -> int:
    try:
        if category == "dot":
            return _dot_flops(eqn)
        if category == "reduce":
            return _aval_elements(eqn.invars[0].aval)
        if category == "elementwise":
            return _aval_elements(eqn.outvars[0].aval)
        return 0
    except Exception:
        return 0


def _body_counts(jaxpr: core.Jaxpr) -> tuple[int, dict[str, int], int, int]:
    """Count leaf equations after inlining jit wrappers, plus flops and max tensor."""

    counts = {
        "elementwise": 0,
        "dot": 0,
        "reduce": 0,
        "gather_scatter": 0,
        "convert": 0,
        "other": 0,
    }

    def walk(eqns: Sequence[core.JaxprEqn]) -> tuple[int, int, int]:
        n_eqns = 0
        flops = 0
        max_bytes = 0
        for eqn in eqns:
            primitive = eqn.primitive.name
            if primitive in _INLINED_PRIMITIVES and "jaxpr" in eqn.params:
                inner_n, inner_flops, inner_max = walk(
                    _as_jaxpr(eqn.params["jaxpr"]).eqns
                )
                n_eqns += inner_n
                flops += inner_flops
                if inner_max > max_bytes:
                    max_bytes = inner_max
                continue
            category = _classify(primitive)
            counts[category] += 1
            n_eqns += 1
            flops += _eqn_flops(eqn, category)
            for value in eqn.invars:
                b = _aval_bytes(value.aval)
                if b > max_bytes:
                    max_bytes = b
            for value in eqn.outvars:
                b = _aval_bytes(value.aval)
                if b > max_bytes:
                    max_bytes = b
        return n_eqns, flops, max_bytes

    n_eqns, flops, max_bytes = walk(jaxpr.eqns)
    return n_eqns, counts, flops, max_bytes


def _walk_eqns_dependence(
    jaxpr: core.Jaxpr, output_ids: set[int] | None = None,
) -> tuple[dict[str, float], int, int, int, int, set[Any]]:
    """Compute top-level dependence depth/fanout and optional outvar size stats in one pass."""
    depth_by_value: dict[int, int] = {}
    longest_path = 0
    edge_count = 0
    uses: dict[int, int] = {}
    intermediate_bytes = 0
    max_tensor_bytes = 0
    max_rank = 0
    dtype_bits = 0
    dtypes: set[Any] = set()
    get_depth = depth_by_value.get
    get_uses = uses.get
    collect_stats = output_ids is not None

    for eqn in jaxpr.eqns:
        parent_depth = 0
        for invar in eqn.invars:
            key = id(invar)
            depth = get_depth(key, 0)
            if depth:
                edge_count += 1
                uses[key] = get_uses(key, 0) + 1
                if depth > parent_depth:
                    parent_depth = depth
        depth = parent_depth + 1
        if depth > longest_path:
            longest_path = depth
        for outvar in eqn.outvars:
            oid = id(outvar)
            depth_by_value[oid] = depth
            if collect_stats:
                b, _, bits, rank, dtype = _aval_metrics(outvar.aval)
                if oid not in output_ids:
                    intermediate_bytes += b
                if b > max_tensor_bytes:
                    max_tensor_bytes = b
                if rank > max_rank:
                    max_rank = rank
                if bits > dtype_bits:
                    dtype_bits = bits
                dtypes.add(dtype)

    dep = {
        "longest_path": longest_path,
        "max_out_degree": int(max(uses.values(), default=0)),
        "num_feed_forward_values": int(len(uses)),
        "dependence_density": edge_count / len(jaxpr.eqns) if jaxpr.eqns else 0.0,
    }
    return dep, intermediate_bytes, max_tensor_bytes, max_rank, dtype_bits, dtypes


def _dependence_features(jaxpr: core.Jaxpr) -> dict[str, float]:
    return _walk_eqns_dependence(jaxpr)[0]


def _sum_avals(avals: Sequence[Any]) -> tuple[int, int]:
    return sum(_aval_bytes(aval) for aval in avals), sum(
        _aval_elements(aval) for aval in avals
    )


def _validate_like(name: str, value: Any) -> None:
    if name in {"trip_count", "factor"} and not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")


def _extend_features(
    features: dict[str, Any], loop: LoopBody, feature_block: Callable[[LoopBody], Mapping[str, Any]],
) -> None:
    extra = feature_block(loop)
    if features.keys() & extra.keys():
        raise FeatureExtractionError("additional features overlap the base schema")
    features.update(extra)


def _loop_count_features(trip_count: int, factor: int) -> dict[str, Any]:
    full_chunks, remainder = divmod(trip_count, factor)
    return {
        "trip_count": int(trip_count),
        "factor": int(factor),
        "full_chunks": int(full_chunks),
        "remainder": int(remainder),
        "remainder_ratio": float(remainder / trip_count),
        "divides_evenly": bool(remainder == 0),
        "has_tail": bool(remainder > 0),
        "factor_over_trip": float(factor / trip_count),
    }


def extract_features(
    fn: Callable[..., Any] | None = None,
    args: Sequence[Any] = (),
    *,
    loop_kind: str | None = None,
    trip_count: int,
    factor: int,
    B: float | None = None,
    R: int | None = None,
    backend: str | None = None,
    device: str | None = None,
    body_fn: Callable[..., Any] | None = None,
    body_args: Sequence[Any] = (),
    body_num_consts: int = 0,
    body_num_xs: int = 0,
    closed_jaxpr: Any = None,
    feature_block: Callable[[LoopBody], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Return static features for one ``(loop, trip_count, factor)`` configuration.

    ``fn`` is traced with :func:`jax.make_jaxpr`; no candidate factor is
    compiled or timed. ``fn`` may be plain or wrapped in ``jax.jit``; the loop
    is located through ``jit``/``pjit`` wrappers. When ``body_fn`` is given, it
    is traced as a bare loop body instead of locating a ``scan``/``while``
    equation inside ``fn``.

    An optional ``feature_block`` can derive additional columns from the same
    traced loop. Its keys must be disjoint from the base schema.
    """

    _validate_like("trip_count", trip_count)
    _validate_like("factor", factor)
    if trip_count <= 0:
        raise ValueError(f"trip_count must be positive, got {trip_count}")
    if factor <= 0:
        raise ValueError(f"factor must be positive, got {factor}")
    if B is not None and B < 0:
        raise ValueError(f"B must be non-negative, got {B}")
    if R is not None and R < 0:
        raise ValueError(f"R must be non-negative, got {R}")

    started = time.perf_counter()
    loop = extract_loop_body(
        fn,
        args,
        loop_kind=loop_kind,
        body_fn=body_fn,
        body_args=body_args,
        body_num_consts=body_num_consts,
        body_num_xs=body_num_xs,
        closed_jaxpr=closed_jaxpr,
    )
    result = _extract_loop_features(
        loop, trip_count=trip_count, factor=factor, B=B, R=R, backend=backend,
        device=device, started=started,
    )
    if feature_block is not None:
        _extend_features(result, loop, feature_block)
    return result


def _extract_loop_features(
    loop: LoopBody, *, trip_count: int, factor: int, started: float,
    B: float | None = None, R: int | None = None, backend: str | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    # The frozen body hash uses JAX's printed representation, including its color setting.
    static = _cached_loop_features(loop, _static_loop_features, print_color=jax.config.jax_pprint_use_color)
    features = {
        **static,
        **_loop_count_features(trip_count, factor),
        "backend": backend if backend is not None else jax.default_backend(),
        "device": device if device is not None else str(jax.devices()[0]),
        "B": None if B is None else float(B),
        "R": None if R is None else int(R),
        "unrolled_equations": int(static["num_equations"] * factor),
        "extraction_ms": (time.perf_counter() - started) * 1e3,
    }
    try:
        return {column: features[column] for column in FEATURE_COLUMNS}
    except KeyError as error:
        missing = set(FEATURE_COLUMNS).difference(features)
        raise FeatureExtractionError(f"feature extractor omitted columns: {sorted(missing)}") from error


def _static_loop_features(loop: LoopBody) -> dict[str, Any]:
    """Analyze a live JAX body independently of the factor and caller context."""
    jaxpr = loop.jaxpr

    invars = jaxpr.invars
    outvars = jaxpr.outvars
    num_consts = loop.num_consts
    carry_stop = num_consts + loop.num_carry
    state_carry_start = num_consts + int(loop.loop_kind == "fori_loop" and loop.num_carry > 0)

    const_avals = [value.aval for value in invars[:num_consts]]
    carry_avals = [value.aval for value in invars[num_consts:carry_stop]]
    state_carry_avals = carry_avals[state_carry_start - num_consts :]
    xs_avals = [value.aval for value in invars[carry_stop:]]
    if loop.loop_kind == "fori_loop":
        state_outvars = outvars[1:] if loop.source == "loop" else outvars
    else:
        state_outvars = outvars
    out_avals = [value.aval for value in state_outvars]
    all_input_avals = [value.aval for value in invars]

    const_bytes = carry_bytes = carry_elements = xs_bytes = input_bytes = input_elements = 0
    max_tensor_bytes = max_rank = dtype_bits = 0
    dtypes: set[Any] = set()

    for idx, aval in enumerate(all_input_avals):
        b, elems, bits, rank, dtype = _aval_metrics(aval)
        input_bytes += b
        input_elements += elems
        if idx < num_consts:
            const_bytes += b
        elif idx < carry_stop:
            if idx >= state_carry_start:
                carry_bytes += b
                carry_elements += elems
        else:
            xs_bytes += b
        if b > max_tensor_bytes:
            max_tensor_bytes = b
        if rank > max_rank:
            max_rank = rank
        if bits > dtype_bits:
            dtype_bits = bits
        dtypes.add(dtype)

    output_bytes = output_elements = 0
    for aval in out_avals:
        b, elems, bits, rank, dtype = _aval_metrics(aval)
        output_bytes += b
        output_elements += elems
        if b > max_tensor_bytes:
            max_tensor_bytes = b
        if rank > max_rank:
            max_rank = rank
        if bits > dtype_bits:
            dtype_bits = bits
        dtypes.add(dtype)

    output_ids = {id(value) for value in outvars}
    dependence, intermediate_bytes, eq_max_bytes, eq_max_rank, eq_bits, eq_dtypes = (
        _walk_eqns_dependence(jaxpr, output_ids=output_ids)
    )
    if eq_max_bytes > max_tensor_bytes:
        max_tensor_bytes = eq_max_bytes
    if eq_max_rank > max_rank:
        max_rank = eq_max_rank
    if eq_bits > dtype_bits:
        dtype_bits = eq_bits
    dtypes.update(eq_dtypes)

    num_equations, counts, flops_proxy, max_inline_bytes = _body_counts(jaxpr)
    if max_inline_bytes > max_tensor_bytes:
        max_tensor_bytes = max_inline_bytes
    dtype_names = sorted({str(dtype) for dtype in dtypes})
    bytes_moved_proxy = input_bytes + output_bytes + intermediate_bytes

    return {
        "loop_kind": loop.loop_kind,
        "loop_primitive": loop.loop_primitive,
        "dtype_bits": int(dtype_bits),
        "num_consts": int(num_consts),
        "num_carry": int(loop.num_carry),
        "num_loop_carried": int(len(state_carry_avals)),
        "num_xs": int(loop.num_xs),
        "num_invars": int(len(invars)),
        "num_outvars": int(len(outvars)),
        "num_equations": int(num_equations),
        "eq_elementwise": int(counts["elementwise"]),
        "eq_dot": int(counts["dot"]),
        "eq_reduce": int(counts["reduce"]),
        "eq_gather_scatter": int(counts["gather_scatter"]),
        "eq_convert": int(counts["convert"]),
        "eq_other": int(counts["other"]),
        "carry_bytes": int(carry_bytes),
        "xs_bytes": int(xs_bytes),
        "const_bytes": int(const_bytes),
        "input_bytes": int(input_bytes),
        "output_bytes": int(output_bytes),
        "intermediate_bytes": int(intermediate_bytes),
        "max_tensor_bytes": int(max_tensor_bytes),
        "bytes_moved_proxy": int(bytes_moved_proxy),
        "input_elements": int(input_elements),
        "output_elements": int(output_elements),
        "carry_elements": int(carry_elements),
        "max_rank": int(max_rank),
        "carry_shapes": _json_shapes(state_carry_avals),
        "const_shapes": _json_shapes(const_avals),
        "input_shapes": _json_shapes(all_input_avals),
        "output_shapes": _json_shapes(out_avals),
        "dtypes": str(dtype_names).replace("'", '"'),
        "longest_path": dependence["longest_path"],
        "max_out_degree": dependence["max_out_degree"],
        "num_feed_forward_values": dependence["num_feed_forward_values"],
        "dependence_density": float(dependence["dependence_density"]),
        "flops_proxy": int(flops_proxy),
        "arithmetic_intensity_proxy": (
            float(flops_proxy / bytes_moved_proxy) if bytes_moved_proxy > 0 else 0.0
        ),
        "equations_per_iteration": int(num_equations),
        "body_hash": _body_hash(jaxpr, bool(jax.config.jax_pprint_use_color)),
    }


def extract_features_from_workload(
    workload: Any,
    *,
    B: float | None = None,
    R: int | None = None,
) -> dict[str, Any]:
    """Convenience wrapper for a ``benchmarks.workloads.Workload``-like object."""

    return extract_features(
        workload.fn,
        workload.args,
        loop_kind=workload.loop_kind,
        trip_count=int(workload.trip_count),
        factor=int(workload.factor),
        B=B,
        R=R,
    )
