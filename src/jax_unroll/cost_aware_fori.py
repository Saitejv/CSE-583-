"""Compact compiler-grounded CPU predictor and risk-aware fori_loop engine."""

from __future__ import annotations

import ast
import math
import re
import struct
from io import BytesIO
from pathlib import Path
from typing import Any, Mapping, Sequence
from zipfile import ZIP_STORED, ZipFile

import numpy as np

from jax_unroll.features import (
    LoopBody,
    _as_jaxpr,
    _aval_elements,
    _aval_metrics,
    _cached_loop_features,
)
from jax_unroll.model import RiskLogCosts
from jax_unroll.schema import FACTORS, FEATURE_VERSION
from jax_unroll.selector import DecisionEngine, RiskAwarePolicy
from jax_unroll.static_indices import index_features
from jax_unroll.static_structure import structure_features

__all__ = [
    "COST_AWARE_MODEL_VERSION",
    "CostAwareForiPredictor",
    "cost_aware_engine",
    "export_cost_aware_model",
    "rich_fori_features",
]

COST_AWARE_MODEL_VERSION = "cost-aware-fori-cpu-v1"
DATA_PATH = Path(__file__).with_name("data") / "cost_aware_cpu.npz"

_HEAVY_TRANSCENDENTAL = frozenset({
    "sin", "cos", "tan", "sinh", "cosh", "tanh", "asin", "acos", "atan", "atan2",
    "asinh", "acosh", "atanh", "exp", "expm1", "log", "log1p", "sqrt", "rsqrt",
    "cbrt", "pow", "erf", "erfc", "erf_inv", "lgamma", "digamma", "bessel_i0e",
    "bessel_i1e", "betainc", "igamma", "igammac", "logistic", "softplus",
})
_MEDIUM_ARITH = frozenset({"div", "rem", "integer_pow", "population_count"})
_CHEAP_FLOAT_ARITH = frozenset({
    "add", "sub", "mul", "neg", "abs", "min", "max", "clamp",
    "square", "relu", "floor", "ceil", "round", "sign", "reciprocal",
})
_CMP_SELECT = frozenset({"eq", "ne", "lt", "le", "gt", "ge", "select", "select_n"})
_BITWISE = frozenset({
    "and", "or", "xor", "not",
    "shift_left", "shift_right_arithmetic", "shift_right_logical",
})
_SHAPE_MOVE = frozenset({
    "broadcast_in_dim", "reshape", "transpose", "squeeze",
    "rev", "pad", "concatenate", "slice", "copy",
})
_SEQ_INDEX = frozenset({"dynamic_slice", "dynamic_slice_in_dim", "static_index_in_dim", "index_in_dim"})
_MUTATE_INDEX = frozenset({"dynamic_update_slice", "dynamic_update_slice_in_dim", "scatter"})
_RAND_GATHER = frozenset({"gather", "dynamic_index_in_dim"})

_LOG_COLS: tuple[str, ...] = (
    "trip_count", "num_consts", "num_carry", "num_loop_carried", "num_xs",
    "num_invars", "num_outvars", "num_equations", "eq_elementwise", "eq_dot",
    "eq_reduce", "eq_gather_scatter", "eq_convert", "eq_other",
    "carry_bytes", "xs_bytes", "const_bytes", "input_bytes", "output_bytes",
    "intermediate_bytes", "max_tensor_bytes", "bytes_moved_proxy",
    "input_elements", "output_elements", "carry_elements", "max_rank",
    "longest_path", "max_out_degree", "num_feed_forward_values", "flops_proxy",
    "slice_count", "concatenate_count", "carry_slice_count", "carry_slice_bytes",
    "carry_concatenate_count", "carry_updated_bytes", "carry_dependency_bytes",
    "carry_dependency_pairs", "carry_to_carry_max_depth", "structural_opaque_count",
    "index_gather_count", "index_scatter_count", "index_scatter_add_count",
    "index_scatter_min_count", "index_scatter_other_count",
    "index_from_constant", "index_from_counter", "index_from_scanned",
    "index_from_carry", "index_from_unknown", "index_mixed_sources_count",
    "n_transcendental", "transcendental_elems", "max_transcendental_elems",
    "scalar_trans_count", "vec_trans_count",
    "n_div_rem", "scalar_div_rem", "vec_div_rem", "div_rem_elems",
    "n_popcnt", "popcnt_elems",
    "n_cheap_arith", "n_cmp_select", "n_bitwise", "n_shape_move",
    "n_seq_index", "n_mutate_index", "n_rand_gather", "n_broadcast",
    "n_reshape_transpose", "n_cond_nested", "n_jit_calls", "max_jit_depth",
    "top_slice_count", "top_concat_count", "jit_slice_count", "jit_concat_count",
    "n_roll_like_jits", "n_remainder_jits", "n_dyn_slice_carry", "n_dyn_update_carry",
    "n_gather_stream", "n_gather_table", "dot_elems", "reduce_elems", "n_unique_prims",
    "max_op_elems", "total_op_elems", "total_op_bytes",
    "scalar_eqns", "vec_eqns", "vec_arith_elems", "stream_slice_elems",
    "n_select_scalar", "n_select_vec", "carry_max_elems", "max_carry_array_bytes",
    "nonscalar_carry_bytes", "num_nonscalar_carries", "num_scalar_carries",
    "last_dim_max", "last_dim_min", "const_scalar_count", "const_array_count", "max_const_lead_dim",
)

_RAW_COLS: tuple[str, ...] = (
    "dependence_density", "carry_min_rank", "carry_max_rank",
    "carry_has_2d", "carry_all_scalar", "const_max_rank",
    "n_carry_dtypes_float", "n_carry_dtypes_int", "n_carry_dtypes_bool", "n_carry_dtypes_uint",
)

_FOREST_NAMES: tuple[str, ...] = (
    "cold_hgb", "cold_et",
    "w1_hgb", "w1_et",
    "wr_hgb", "wr_et",
    "q80_hgb", "harm_hgb",
)


def rich_fori_features(loop: LoopBody) -> dict[str, Any]:
    """Extract compiler-grounded structural, indexing, and XLA cost features from a loop body."""
    return _cached_loop_features(loop, _rich_fori_features).copy()


def _rich_fori_features(loop: LoopBody) -> dict[str, Any]:
    base_struct = structure_features(loop)
    base_idx = index_features(loop)
    jaxpr = loop.jaxpr

    carry_start = loop.num_consts + int(loop.loop_kind == "fori_loop" and loop.num_carry > 0)
    carry_stop = loop.num_consts + loop.num_carry
    invars = jaxpr.invars
    carry_var_ids = {id(v) for v in invars[carry_start:carry_stop]}
    const_var_ids = {id(v) for v in invars[:loop.num_consts]}

    carry_min_rank = 0
    carry_max_rank = 0
    carry_has_2d = 0
    carry_all_scalar = 1
    carry_max_elems = 0
    max_carry_array_bytes = 0
    nonscalar_carry_bytes = 0
    num_nonscalar_carries = 0
    num_scalar_carries = 0
    last_dim_max = 0
    last_dim_min = 0
    has_nonscalar = False
    n_carry_float = n_carry_int = n_carry_bool = n_carry_uint = 0

    for idx, v in enumerate(invars[carry_start:carry_stop]):
        a = v.aval
        b, elems, _, r, dtype = _aval_metrics(a)
        if idx == 0:
            carry_min_rank = carry_max_rank = r
        else:
            if r < carry_min_rank:
                carry_min_rank = r
            if r > carry_max_rank:
                carry_max_rank = r
        if elems > carry_max_elems:
            carry_max_elems = elems
        if b > max_carry_array_bytes:
            max_carry_array_bytes = b
        if r > 0:
            if r >= 2:
                carry_has_2d = 1
            carry_all_scalar = 0
            nonscalar_carry_bytes += b
            num_nonscalar_carries += 1
            ld = a.shape[-1]
            if not has_nonscalar:
                last_dim_max = last_dim_min = ld
                has_nonscalar = True
            else:
                if ld > last_dim_max:
                    last_dim_max = ld
                if ld < last_dim_min:
                    last_dim_min = ld
        else:
            num_scalar_carries += 1
        dname = str(dtype)
        if "float" in dname:
            n_carry_float += 1
        if "uint" in dname:
            n_carry_uint += 1
        elif "int" in dname:
            n_carry_int += 1
        if "bool" in dname:
            n_carry_bool += 1

    const_scalar_count = 0
    const_array_count = 0
    const_max_rank = 0
    max_const_lead_dim = 0
    for v in invars[:loop.num_consts]:
        s = v.aval.shape
        r = len(s)
        if r == 0:
            const_scalar_count += 1
        else:
            const_array_count += 1
            if r > const_max_rank:
                const_max_rank = r
            if s[0] > max_const_lead_dim:
                max_const_lead_dim = s[0]
    num_xs_arrays = len(invars) - carry_stop

    n_transcendental = transcendental_elems = max_transcendental_elems = 0
    scalar_trans_count = vec_trans_count = 0
    n_div_rem = scalar_div_rem = vec_div_rem = div_rem_elems = 0
    n_popcnt = popcnt_elems = 0
    n_cheap_arith = n_cmp_select = n_bitwise = 0
    n_shape_move = n_seq_index = n_mutate_index = n_rand_gather = 0
    n_broadcast = n_reshape_transpose = n_cond_nested = 0
    n_jit_calls = max_jit_depth = 0
    top_slice_count = top_concat_count = jit_slice_count = jit_concat_count = 0
    n_roll_like_jits = n_remainder_jits = 0
    n_dyn_slice_carry = n_dyn_update_carry = 0
    n_gather_stream = n_gather_table = 0
    max_op_elems = total_op_elems = total_op_bytes = 0
    scalar_eqns = vec_eqns = 0
    vec_arith_elems = stream_slice_elems = 0
    n_select_scalar = n_select_vec = 0
    dot_elems = reduce_elems = 0
    prims_seen: set[str] = set()

    heavy = _HEAVY_TRANSCENDENTAL
    medium = _MEDIUM_ARITH
    cheap = _CHEAP_FLOAT_ARITH
    cmps = _CMP_SELECT
    bits = _BITWISE
    seqi = _SEQ_INDEX
    muti = _MUTATE_INDEX
    randg = _RAND_GATHER
    shpm = _SHAPE_MOVE

    def walk(eqns: Sequence[Any], depth: int = 0) -> None:
        nonlocal n_transcendental, transcendental_elems, max_transcendental_elems
        nonlocal scalar_trans_count, vec_trans_count
        nonlocal n_div_rem, scalar_div_rem, vec_div_rem, div_rem_elems
        nonlocal n_popcnt, popcnt_elems
        nonlocal n_cheap_arith, n_cmp_select, n_bitwise
        nonlocal n_shape_move, n_seq_index, n_mutate_index, n_rand_gather
        nonlocal n_broadcast, n_reshape_transpose, n_cond_nested
        nonlocal n_jit_calls, max_jit_depth
        nonlocal top_slice_count, top_concat_count, jit_slice_count, jit_concat_count
        nonlocal n_roll_like_jits, n_remainder_jits
        nonlocal n_dyn_slice_carry, n_dyn_update_carry
        nonlocal n_gather_stream, n_gather_table
        nonlocal max_op_elems, total_op_elems, total_op_bytes
        nonlocal scalar_eqns, vec_eqns, vec_arith_elems, stream_slice_elems
        nonlocal n_select_scalar, n_select_vec, dot_elems, reduce_elems
        if depth > max_jit_depth:
            max_jit_depth = depth
        for eqn in eqns:
            p = eqn.primitive.name
            params = eqn.params
            if p in ("jit", "pjit") and "jaxpr" in params:
                n_jit_calls += 1
                sub = _as_jaxpr(params["jaxpr"])
                if str(params.get("name", "")) == "remainder":
                    n_remainder_jits += 1
                sub_eqns = sub.eqns
                sub_slices = sub_concats = 0
                for se in sub_eqns:
                    sp = se.primitive.name
                    if sp == "slice":
                        sub_slices += 1
                    elif sp == "concatenate":
                        sub_concats += 1
                if sub_slices == 2 and sub_concats == 1:
                    n_roll_like_jits += 1
                walk(sub_eqns, depth + 1)
                continue
            prims_seen.add(p)
            if p in ("cond", "while", "scan"):
                n_cond_nested += 1
            out_elems = out_bytes = 0
            for value in eqn.outvars:
                b, e, _, _, _ = _aval_metrics(value.aval)
                out_elems += e
                out_bytes += b
            if out_elems > max_op_elems:
                max_op_elems = out_elems
            total_op_elems += out_elems
            total_op_bytes += out_bytes
            if out_elems <= 1:
                scalar_eqns += 1
            else:
                vec_eqns += 1

            if p == "slice":
                if depth == 0:
                    top_slice_count += 1
                else:
                    jit_slice_count += 1
            elif p == "concatenate":
                if depth == 0:
                    top_concat_count += 1
                else:
                    jit_concat_count += 1

            if p in heavy:
                n_transcendental += 1
                transcendental_elems += out_elems
                if out_elems > max_transcendental_elems:
                    max_transcendental_elems = out_elems
                if out_elems <= 1:
                    scalar_trans_count += 1
                else:
                    vec_trans_count += 1
            elif p in medium:
                n_div_rem += 1
                div_rem_elems += out_elems
                if out_elems <= 1:
                    scalar_div_rem += 1
                else:
                    vec_div_rem += 1
                if p == "population_count":
                    n_popcnt += 1
                    popcnt_elems += out_elems
            elif p in cheap:
                n_cheap_arith += 1
                if out_elems > 1:
                    vec_arith_elems += out_elems
            elif p in cmps:
                n_cmp_select += 1
                if out_elems <= 1:
                    n_select_scalar += 1
                else:
                    n_select_vec += 1
            elif p in bits:
                n_bitwise += 1
            elif p in seqi:
                n_seq_index += 1
                stream_slice_elems += out_elems
                if eqn.invars and id(eqn.invars[0]) in carry_var_ids:
                    n_dyn_slice_carry += 1
            elif p in muti:
                n_mutate_index += 1
                if eqn.invars and id(eqn.invars[0]) in carry_var_ids:
                    n_dyn_update_carry += 1
            elif p in randg:
                n_rand_gather += 1
                if eqn.invars and id(eqn.invars[0]) in const_var_ids and eqn.invars[0].aval.shape:
                    n_gather_stream += 1
                else:
                    n_gather_table += 1
            elif p in ("dot", "dot_general"):
                dot_elems += out_elems
            elif p.startswith("reduce_") or p in ("argmax", "argmin"):
                for v in eqn.invars:
                    reduce_elems += _aval_elements(v.aval)
            elif p in shpm:
                n_shape_move += 1
                if p == "broadcast_in_dim":
                    n_broadcast += 1
                elif p in ("reshape", "transpose", "squeeze", "rev", "pad"):
                    n_reshape_transpose += 1

    walk(jaxpr.eqns, 0)

    return {
        **base_struct,
        **base_idx,
        "n_transcendental": n_transcendental,
        "transcendental_elems": transcendental_elems,
        "max_transcendental_elems": max_transcendental_elems,
        "scalar_trans_count": scalar_trans_count,
        "vec_trans_count": vec_trans_count,
        "n_div_rem": n_div_rem,
        "scalar_div_rem": scalar_div_rem,
        "vec_div_rem": vec_div_rem,
        "div_rem_elems": div_rem_elems,
        "n_popcnt": n_popcnt,
        "popcnt_elems": popcnt_elems,
        "n_cheap_arith": n_cheap_arith,
        "n_cmp_select": n_cmp_select,
        "n_bitwise": n_bitwise,
        "n_shape_move": n_shape_move,
        "n_seq_index": n_seq_index,
        "n_mutate_index": n_mutate_index,
        "n_rand_gather": n_rand_gather,
        "n_broadcast": n_broadcast,
        "n_reshape_transpose": n_reshape_transpose,
        "n_cond_nested": n_cond_nested,
        "n_jit_calls": n_jit_calls,
        "max_jit_depth": max_jit_depth,
        "top_slice_count": top_slice_count,
        "top_concat_count": top_concat_count,
        "jit_slice_count": jit_slice_count,
        "jit_concat_count": jit_concat_count,
        "n_roll_like_jits": n_roll_like_jits,
        "n_remainder_jits": n_remainder_jits,
        "n_dyn_slice_carry": n_dyn_slice_carry,
        "n_dyn_update_carry": n_dyn_update_carry,
        "n_gather_stream": n_gather_stream,
        "n_gather_table": n_gather_table,
        "max_op_elems": max_op_elems,
        "total_op_elems": total_op_elems,
        "total_op_bytes": total_op_bytes,
        "scalar_eqns": scalar_eqns,
        "vec_eqns": vec_eqns,
        "vec_arith_elems": vec_arith_elems,
        "stream_slice_elems": stream_slice_elems,
        "n_select_scalar": n_select_scalar,
        "n_select_vec": n_select_vec,
        "dot_elems": dot_elems,
        "reduce_elems": reduce_elems,
        "n_unique_prims": len(prims_seen),
        "n_carry_dtypes_float": n_carry_float,
        "n_carry_dtypes_int": n_carry_int,
        "n_carry_dtypes_bool": n_carry_bool,
        "n_carry_dtypes_uint": n_carry_uint,
        "carry_min_rank": carry_min_rank,
        "carry_max_rank": carry_max_rank,
        "carry_has_2d": carry_has_2d,
        "carry_all_scalar": carry_all_scalar,
        "carry_max_elems": carry_max_elems,
        "max_carry_array_bytes": max_carry_array_bytes,
        "nonscalar_carry_bytes": nonscalar_carry_bytes,
        "num_nonscalar_carries": num_nonscalar_carries,
        "num_scalar_carries": num_scalar_carries,
        "last_dim_max": last_dim_max,
        "last_dim_min": last_dim_min,
        "const_scalar_count": const_scalar_count,
        "const_array_count": const_array_count,
        "const_max_rank": const_max_rank,
        "max_const_lead_dim": max_const_lead_dim,
        "num_xs_arrays": num_xs_arrays,
    }


_NumericColumn = np.ndarray | float | np.float64


def _ratio_block(
    *,
    neq: _NumericColumn,
    cbytes: _NumericColumn,
    bmov: _NumericColumn,
    trip: _NumericColumn,
    cs: _NumericColumn,
    ccat: _NumericColumn,
    max_cb: _NumericColumn,
    const_b: _NumericColumn,
    stream_elems: _NumericColumn,
    tr_elems: _NumericColumn,
    n_tr: _NumericColumn,
    flops: _NumericColumn,
    div_elems: _NumericColumn,
    max_tr: _NumericColumn,
    dot: _NumericColumn,
    red: _NumericColumn,
    ig: _NumericColumn,
    isc: _NumericColumn,
    isa: _NumericColumn,
    n_trans: _NumericColumn,
    n_cheap: _NumericColumn,
    n_cmp: _NumericColumn,
    n_bit: _NumericColumn,
    n_mut: _NumericColumn,
    n_rgath: _NumericColumn,
    n_seq: _NumericColumn,
    vdiv: _NumericColumn,
    sdiv: _NumericColumn,
    nbcast: _NumericColumn,
    seqns: _NumericColumn,
    nsel_v: _NumericColumn,
    n_roll: _NumericColumn,
    n_dsc: _NumericColumn,
    ldmax: _NumericColumn,
    mcldim: _NumericColumn,
    csl_bytes: _NumericColumn,
    total_elems: _NumericColumn,
    vec_arith: _NumericColumn,
    cupd: _NumericColumn,
    cdep: _NumericColumn,
    cdepth: _NumericColumn,
    lpath: _NumericColumn,
    top_bytes: _NumericColumn,
    celems: _NumericColumn,
    ib: _NumericColumn,
    cdep_p: _NumericColumn,
    ncarry: _NumericColumn,
    nup: _NumericColumn,
    aip: _NumericColumn,
    ncond: _NumericColumn,
    cmax: _NumericColumn,
    rede: _NumericColumn,
    ngath: _NumericColumn,
) -> tuple[_NumericColumn | bool | np.bool_, ...]:
    transcendental_size = tr_elems / n_tr
    wflops = flops + 20.0 * tr_elems + 8.0 * div_elems
    return (
        n_trans / neq,
        transcendental_size,
        np.log1p(transcendental_size),
        (max_tr >= 16),
        ((max_tr >= 32) & (dot == 0) & (red == 0)),
        (n_cheap + n_cmp + n_bit) / neq,
        (n_mut + n_rgath + cs + ccat) / neq,
        (dot + red) / neq,
        n_seq / neq,
        vdiv / neq,
        sdiv / neq,
        nbcast / neq,
        seqns / neq,
        nsel_v / neq,
        ((cs > 0) & (ccat == 0)),
        ((cs >= 2) & (ccat >= 1)),
        ((cs >= 2 * np.maximum(1.0, ccat)) & (ccat >= 1)),
        (n_roll > 0),
        (n_dsc > 0),
        (cbytes <= 256),
        (cbytes <= 64),
        np.log1p(cbytes / 16.0),
        (ldmax % 4 == 0),
        ((n_seq > 0) & (ig == 0) & (isc == 0) & (isa == 0) & (dot == 0) & (red == 0) & (cs == 0) & (max_tr < 16)),
        (mcldim == trip),
        np.log1p(csl_bytes / max_cb),
        np.log1p(tr_elems / cbytes),
        np.log1p(wflops / neq),
        np.log1p(wflops / bmov),
        np.log1p(wflops / cbytes),
        np.log1p(wflops),
        np.log1p(trip * wflops),
        np.log1p(trip * total_elems),
        np.log1p(trip * bmov),
        np.log1p((const_b / trip) / cbytes),
        np.log1p(vec_arith / stream_elems),
        cupd / cbytes,
        cdep / cbytes,
        cdepth / lpath,
        top_bytes / bmov,
        (trip % 8) / 8.0,
        (trip % 4) / 4.0,
        (trip % 2),
        np.log1p(celems / neq),
        np.log1p(np.maximum(0.0, ib)),
        np.log1p(np.maximum(0.0, div_elems)),
        cdep_p / ncarry,
        nup / neq,
        np.log1p(np.maximum(0.0, aip)),
        (ncond > 0),
        np.log1p(np.maximum(0.0, cmax)),
        np.log1p(np.maximum(0.0, rede)),
        ngath / neq,
    )


def frame_to_matrix(frame: Any) -> np.ndarray:
    """Convert a DataFrame of base + rich_fori_features rows into the dense model matrix."""
    col = lambda name: frame[name].to_numpy(dtype=float)
    neq = np.maximum(1.0, col("num_equations"))
    cbytes = np.maximum(1.0, col("carry_bytes"))
    bmov = np.maximum(1.0, col("bytes_moved_proxy"))
    trip = col("trip_count")
    x_log = np.log1p(np.clip(frame[list(_LOG_COLS)].to_numpy(dtype=float), 0.0, None))
    x_raw = frame[list(_RAW_COLS)].to_numpy(dtype=float)
    ratios = _ratio_block(
        neq=neq, cbytes=cbytes, bmov=bmov, trip=trip,
        cs=col("carry_slice_count"), ccat=col("carry_concatenate_count"),
        max_cb=np.maximum(1.0, col("max_carry_array_bytes")), const_b=col("const_bytes"),
        stream_elems=np.maximum(1.0, col("stream_slice_elems")),
        tr_elems=col("transcendental_elems"), n_tr=np.maximum(1.0, col("n_transcendental")),
        flops=col("flops_proxy"), div_elems=col("div_rem_elems"),
        max_tr=col("max_transcendental_elems"), dot=col("eq_dot"), red=col("eq_reduce"),
        ig=col("index_gather_count"), isc=col("index_scatter_count"), isa=col("index_scatter_add_count"),
        n_trans=col("n_transcendental"), n_cheap=col("n_cheap_arith"), n_cmp=col("n_cmp_select"),
        n_bit=col("n_bitwise"), n_mut=col("n_mutate_index"), n_rgath=col("n_rand_gather"),
        n_seq=col("n_seq_index"), vdiv=col("vec_div_rem"), sdiv=col("scalar_div_rem"),
        nbcast=col("n_broadcast"), seqns=col("scalar_eqns"), nsel_v=col("n_select_vec"),
        n_roll=col("n_roll_like_jits"), n_dsc=col("n_dyn_slice_carry"),
        ldmax=col("last_dim_max"), mcldim=col("max_const_lead_dim"),
        csl_bytes=col("carry_slice_bytes"), total_elems=col("total_op_elems"),
        vec_arith=col("vec_arith_elems"), cupd=col("carry_updated_bytes"),
        cdep=col("carry_dependency_bytes"), cdepth=col("carry_to_carry_max_depth"),
        lpath=np.maximum(1.0, col("longest_path")), top_bytes=col("total_op_bytes"),
        celems=col("carry_elements"),
        ib=col("intermediate_bytes"), cdep_p=col("carry_dependency_pairs"),
        ncarry=np.maximum(1.0, col("num_carry")), nup=col("n_unique_prims"),
        aip=col("arithmetic_intensity_proxy"), ncond=col("n_cond_nested"),
        cmax=col("carry_max_elems"), rede=col("reduce_elems"),
        ngath=col("n_gather_stream"),
    )
    return np.nan_to_num(np.column_stack((x_log, x_raw, *ratios)), copy=False, nan=0.0, posinf=0.0, neginf=0.0)


_N_RATIO_COLS = 53
_N_FACTOR_COLS = 15
_BASE_WIDTH = len(_LOG_COLS) + len(_RAW_COLS) + _N_RATIO_COLS
_FACTOR_LOGS = {f: math.log2(f) for f in FACTORS}
_ZIP_LOCAL_HDR = struct.Struct("<4s5H3I2H")
_NPY_HEADER_RE = re.compile(
    r"^\{\s*'descr':\s*'([^'\\]+)',\s*'fortran_order':\s*False,\s*'shape':\s*\(([0-9, ]*)\)"
)
_ROW_OFF_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _row_offsets(n_rows: int, n_cols: int) -> np.ndarray:
    key = (n_rows, n_cols)
    cached = _ROW_OFF_CACHE.get(key)
    if cached is not None:
        return cached
    arr = (np.arange(n_rows, dtype=np.intp) * n_cols)[:, None]
    if len(_ROW_OFF_CACHE) < 64:
        _ROW_OFF_CACHE[key] = arr
    return arr


def _read_npz_arrays(path: Path) -> dict[str, np.ndarray]:
    """Load an .npz archive using zero-copy frombuffer for uncompressed .npy entries."""
    raw = path.read_bytes()
    mv = memoryview(raw)
    arrays: dict[str, np.ndarray] = {}
    match_hdr = _NPY_HEADER_RE.match
    with ZipFile(BytesIO(raw)) as archive:
        for info in archive.infolist():
            name = info.filename
            if not name.endswith(".npy"):
                continue
            key = name[:-4]
            if info.compress_type == ZIP_STORED:
                off = info.header_offset
                sig, _, _, _, _, _, _, _, _, nlen, elen = _ZIP_LOCAL_HDR.unpack_from(mv, off)
                if sig == b"PK\x03\x04":
                    pos = off + 30 + nlen + elen
                    if mv[pos : pos + 6] == b"\x93NUMPY":
                        maj = mv[pos + 6]
                        if maj == 1:
                            hlen = int.from_bytes(mv[pos + 8 : pos + 10], "little")
                            dpos = pos + 10 + hlen
                            hdr_bytes = bytes(mv[pos + 10 : dpos])
                        elif maj in (2, 3):
                            hlen = int.from_bytes(mv[pos + 8 : pos + 12], "little")
                            dpos = pos + 12 + hlen
                            hdr_bytes = bytes(mv[pos + 12 : dpos])
                        else:
                            hdr_bytes = b""
                            dpos = 0
                        if hdr_bytes:
                            hdr_s = hdr_bytes.decode("latin1")
                            m = match_hdr(hdr_s)
                            if m is not None:
                                descr, shape_s = m.group(1), m.group(2)
                                shape = tuple(int(p) for p in shape_s.split(",") if p.strip()) if shape_s else ()
                                fortran = False
                            else:
                                parsed = ast.literal_eval(hdr_s)
                                descr = parsed["descr"]
                                fortran = parsed["fortran_order"]
                                shape = parsed["shape"]
                            dt = np.dtype(descr)
                            if not fortran and not dt.hasobject:
                                count = math.prod(shape)
                                arrays[key] = np.frombuffer(
                                    mv, dtype=dt, count=count, offset=dpos,
                                ).reshape(shape)
                                continue
            if info.file_size <= 256 * 1024:
                arrays[key] = np.lib.format.read_array(BytesIO(archive.read(info)), allow_pickle=False)
            else:
                with archive.open(info) as stream:
                    arrays[key] = np.lib.format.read_array(stream, allow_pickle=False)
    return arrays


def row_to_array(row: Mapping[str, Any]) -> np.ndarray:
    """Convert one feature mapping into a 1D float64 vector matching `frame_to_matrix`."""
    isfinite = math.isfinite
    log1p = math.log1p
    vals: list[float] = []
    append = vals.append
    finite = True
    for k in _LOG_COLS:
        v = float(row[k])
        if isfinite(v):
            append(log1p(v) if v > 0.0 else 0.0)
        else:
            append(0.0)
            finite = False
    for k in _RAW_COLS:
        v = float(row[k])
        if isfinite(v):
            append(v)
        else:
            append(0.0)
            finite = False
    trip = float(row["trip_count"])
    if finite and isfinite(trip) and trip > 0.0:
        neq = float(row["num_equations"])
        if neq < 1.0:
            neq = 1.0
        cbytes = float(row["carry_bytes"])
        if cbytes < 1.0:
            cbytes = 1.0
        bmov = float(row["bytes_moved_proxy"])
        if bmov < 1.0:
            bmov = 1.0
        cs = float(row["carry_slice_count"])
        ccat = float(row["carry_concatenate_count"])
        max_cb = float(row["max_carry_array_bytes"])
        if max_cb < 1.0:
            max_cb = 1.0
        const_b = float(row["const_bytes"])
        stream_elems = float(row["stream_slice_elems"])
        if stream_elems < 1.0:
            stream_elems = 1.0
        tr_elems = float(row["transcendental_elems"])
        n_tr = float(row["n_transcendental"])
        if n_tr < 1.0:
            n_tr = 1.0
        flops = float(row["flops_proxy"])
        div_elems = float(row["div_rem_elems"])
        max_tr = float(row["max_transcendental_elems"])
        dot = float(row["eq_dot"])
        red = float(row["eq_reduce"])
        ig = float(row["index_gather_count"])
        isc = float(row["index_scatter_count"])
        isa = float(row["index_scatter_add_count"])
        n_trans = float(row["n_transcendental"])
        n_cheap = float(row["n_cheap_arith"])
        n_cmp = float(row["n_cmp_select"])
        n_bit = float(row["n_bitwise"])
        n_mut = float(row["n_mutate_index"])
        n_rgath = float(row["n_rand_gather"])
        n_seq = float(row["n_seq_index"])
        vdiv = float(row["vec_div_rem"])
        sdiv = float(row["scalar_div_rem"])
        nbcast = float(row["n_broadcast"])
        seqns = float(row["scalar_eqns"])
        nsel_v = float(row["n_select_vec"])
        n_roll = float(row["n_roll_like_jits"])
        n_dsc = float(row["n_dyn_slice_carry"])
        ldmax = float(row["last_dim_max"])
        mcldim = float(row["max_const_lead_dim"])
        csl_bytes = float(row["carry_slice_bytes"])
        total_elems = float(row["total_op_elems"])
        vec_arith = float(row["vec_arith_elems"])
        cupd = float(row["carry_updated_bytes"])
        cdep = float(row["carry_dependency_bytes"])
        cdepth = float(row["carry_to_carry_max_depth"])
        lpath = float(row["longest_path"])
        if lpath < 1.0:
            lpath = 1.0
        top_bytes = float(row["total_op_bytes"])
        celems = float(row["carry_elements"])
        ib = float(row["intermediate_bytes"])
        cdep_p = float(row["carry_dependency_pairs"])
        ncarry = float(row["num_carry"])
        if ncarry < 1.0:
            ncarry = 1.0
        nup = float(row["n_unique_prims"])
        aip = float(row["arithmetic_intensity_proxy"])
        ncond = float(row["n_cond_nested"])
        cmax = float(row["carry_max_elems"])
        rede = float(row["reduce_elems"])
        ngath = float(row["n_gather_stream"])

        trans_size = tr_elems / n_tr
        wflops = flops + 20.0 * tr_elems + 8.0 * div_elems
        ccat_pos = 1.0 if ccat < 1.0 else ccat
        inv_neq = 1.0 / neq
        inv_cbytes = 1.0 / cbytes
        inv_bmov = 1.0 / bmov
        vals.extend((
            n_trans * inv_neq,
            trans_size,
            log1p(trans_size),
            1.0 if max_tr >= 16.0 else 0.0,
            1.0 if (max_tr >= 32.0 and dot == 0.0 and red == 0.0) else 0.0,
            (n_cheap + n_cmp + n_bit) * inv_neq,
            (n_mut + n_rgath + cs + ccat) * inv_neq,
            (dot + red) * inv_neq,
            n_seq * inv_neq,
            vdiv * inv_neq,
            sdiv * inv_neq,
            nbcast * inv_neq,
            seqns * inv_neq,
            nsel_v * inv_neq,
            1.0 if (cs > 0.0 and ccat == 0.0) else 0.0,
            1.0 if (cs >= 2.0 and ccat >= 1.0) else 0.0,
            1.0 if (cs >= 2.0 * ccat_pos and ccat >= 1.0) else 0.0,
            1.0 if n_roll > 0.0 else 0.0,
            1.0 if n_dsc > 0.0 else 0.0,
            1.0 if cbytes <= 256.0 else 0.0,
            1.0 if cbytes <= 64.0 else 0.0,
            log1p(cbytes / 16.0),
            1.0 if (ldmax % 4.0) == 0.0 else 0.0,
            1.0 if (n_seq > 0.0 and ig == 0.0 and isc == 0.0 and isa == 0.0 and dot == 0.0 and red == 0.0 and cs == 0.0 and max_tr < 16.0) else 0.0,
            1.0 if mcldim == trip else 0.0,
            log1p(csl_bytes / max_cb),
            log1p(tr_elems * inv_cbytes),
            log1p(wflops * inv_neq),
            log1p(wflops * inv_bmov),
            log1p(wflops * inv_cbytes),
            log1p(wflops),
            log1p(trip * wflops),
            log1p(trip * total_elems),
            log1p(trip * bmov),
            log1p((const_b / trip) * inv_cbytes),
            log1p(vec_arith / stream_elems),
            cupd * inv_cbytes,
            cdep * inv_cbytes,
            cdepth / lpath,
            top_bytes * inv_bmov,
            (trip % 8.0) / 8.0,
            (trip % 4.0) / 4.0,
            trip % 2.0,
            log1p(celems * inv_neq),
            log1p(ib) if ib > 0.0 else 0.0,
            log1p(div_elems) if div_elems > 0.0 else 0.0,
            cdep_p / ncarry,
            nup * inv_neq,
            log1p(aip) if aip > 0.0 else 0.0,
            1.0 if ncond > 0.0 else 0.0,
            log1p(cmax) if cmax > 0.0 else 0.0,
            log1p(rede) if rede > 0.0 else 0.0,
            ngath * inv_neq,
        ))
        return np.asarray(vals, dtype=np.float64)

    g = lambda k: float(row[k])
    x_log = np.fromiter(map(row.__getitem__, _LOG_COLS), dtype=float, count=len(_LOG_COLS))
    np.maximum(x_log, 0.0, out=x_log)
    np.log1p(x_log, out=x_log)
    x_raw = np.fromiter(map(row.__getitem__, _RAW_COLS), dtype=float, count=len(_RAW_COLS))
    ratios = _ratio_block(
        neq=np.maximum(1.0, g("num_equations")), cbytes=np.maximum(1.0, g("carry_bytes")),
        bmov=np.maximum(1.0, g("bytes_moved_proxy")), trip=np.float64(trip),
        cs=g("carry_slice_count"), ccat=g("carry_concatenate_count"),
        max_cb=np.maximum(1.0, g("max_carry_array_bytes")), const_b=g("const_bytes"),
        stream_elems=np.maximum(1.0, g("stream_slice_elems")),
        tr_elems=g("transcendental_elems"), n_tr=np.maximum(1.0, g("n_transcendental")),
        flops=g("flops_proxy"), div_elems=g("div_rem_elems"),
        max_tr=g("max_transcendental_elems"), dot=g("eq_dot"), red=g("eq_reduce"),
        ig=g("index_gather_count"), isc=g("index_scatter_count"), isa=g("index_scatter_add_count"),
        n_trans=g("n_transcendental"), n_cheap=g("n_cheap_arith"), n_cmp=g("n_cmp_select"),
        n_bit=g("n_bitwise"), n_mut=g("n_mutate_index"), n_rgath=g("n_rand_gather"),
        n_seq=g("n_seq_index"), vdiv=g("vec_div_rem"), sdiv=g("scalar_div_rem"),
        nbcast=g("n_broadcast"), seqns=g("scalar_eqns"), nsel_v=g("n_select_vec"),
        n_roll=g("n_roll_like_jits"), n_dsc=g("n_dyn_slice_carry"),
        ldmax=g("last_dim_max"), mcldim=g("max_const_lead_dim"),
        csl_bytes=g("carry_slice_bytes"), total_elems=g("total_op_elems"),
        vec_arith=g("vec_arith_elems"), cupd=g("carry_updated_bytes"),
        cdep=g("carry_dependency_bytes"), cdepth=g("carry_to_carry_max_depth"),
        lpath=np.maximum(1.0, g("longest_path")), top_bytes=g("total_op_bytes"),
        celems=g("carry_elements"),
        ib=g("intermediate_bytes"), cdep_p=g("carry_dependency_pairs"),
        ncarry=np.maximum(1.0, g("num_carry")), nup=g("n_unique_prims"),
        aip=g("arithmetic_intensity_proxy"), ncond=g("n_cond_nested"),
        cmax=g("carry_max_elems"), rede=g("reduce_elems"),
        ngath=g("n_gather_stream"),
    )
    x = np.concatenate((x_log, x_raw, ratios))
    if not np.isfinite(x).all():
        np.nan_to_num(x, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return x


def stack_factor_rows(X: np.ndarray, row_or_frame: Any, factors: Sequence[int]) -> np.ndarray:
    """Append candidate unroll-factor and interaction columns to dense row(s) X."""
    n_factors = len(factors)
    if n_factors == 0:
        raise ValueError("at least one unroll factor is required")

    if X.ndim == 1:
        trip = float(row_or_frame["trip_count"])
        eq = float(row_or_frame["num_equations"])
        ib = float(row_or_frame["intermediate_bytes"])
        cs = float(row_or_frame["carry_slice_count"])
        ccat = float(row_or_frame["carry_concatenate_count"])
        stencil = 1.0 if (cs >= 2.0 and ccat >= 1.0) else 0.0
        vec_trans = 1.0 if float(row_or_frame["max_transcendental_elems"]) >= 32.0 else 0.0
        stream_gather = 1.0 if float(row_or_frame["n_gather_stream"]) > 0.0 else 0.0
        seq_clean = (
            1.0
            if (
                float(row_or_frame["n_seq_index"]) > 0.0
                and float(row_or_frame["index_gather_count"]) == 0.0
                and float(row_or_frame["eq_dot"]) == 0.0
                and cs == 0.0
            )
            else 0.0
        )
        num_features = X.shape[0]
        width = num_features + _N_FACTOR_COLS
        rows = np.empty((n_factors, width), dtype=np.result_type(X, float))
        rows[:, :num_features] = X
        log1p = math.log1p
        log2_map = _FACTOR_LOGS
        for idx, factor in enumerate(factors):
            u = float(factor)
            lu = log2_map.get(factor)
            if lu is None:
                lu = math.log2(factor)
            rem = trip % u
            chunks = trip // u
            base = num_features
            rows[idx, base] = u
            rows[idx, base + 1] = lu
            rows[idx, base + 2] = 1.0 if rem > 0.0 else 0.0
            rows[idx, base + 3] = rem / u
            rows[idx, base + 4] = log1p(chunks)
            rows[idx, base + 5] = log1p(eq * u)
            rows[idx, base + 6] = log1p(ib * u)
            rows[idx, base + 7] = u * seq_clean
            rows[idx, base + 8] = u * stencil
            rows[idx, base + 9] = u * vec_trans
            rows[idx, base + 10] = u * stream_gather
            rows[idx, base + 11] = 1.0 if rem == 0.0 else 0.0
            rows[idx, base + 12] = 1.0 if (eq * u) <= 64.0 else 0.0
            rows[idx, base + 13] = 1.0 if chunks <= 8.0 else 0.0
            rows[idx, base + 14] = log1p(rem * eq)
        return rows

    col = lambda k: row_or_frame[k].to_numpy(dtype=float)
    trip, eq, ib = col("trip_count"), col("num_equations"), col("intermediate_bytes")
    cs, ccat = col("carry_slice_count"), col("carry_concatenate_count")
    stencil = (cs >= 2) & (ccat >= 1)
    vec_trans = col("max_transcendental_elems") >= 32
    stream_gather = col("n_gather_stream") > 0
    seq_clean = (col("n_seq_index") > 0) & (col("index_gather_count") == 0) & (col("eq_dot") == 0) & (cs == 0)

    factor_values = [float(factor) for factor in factors]
    unroll = np.array(factor_values)[:, None]
    log_unroll = np.array([math.log2(factor) for factor in factor_values])[:, None]
    remainder = trip % unroll
    chunks = trip // unroll
    interactions = (
        unroll,
        log_unroll,
        remainder > 0,
        remainder / unroll,
        np.log1p(chunks),
        np.log1p(eq * unroll),
        np.log1p(ib * unroll),
        unroll * seq_clean,
        unroll * stencil,
        unroll * vec_trans,
        unroll * stream_gather,
        remainder == 0,
        (eq * unroll) <= 64.0,
        chunks <= 8.0,
        np.log1p(remainder * eq),
    )
    num_features = X.shape[1]
    width = num_features + len(interactions)
    rows = np.empty((len(unroll), len(X), width), dtype=np.result_type(X, float))
    rows[..., :num_features] = X
    for index, values in enumerate(interactions, start=num_features):
        rows[..., index] = values
    return rows.reshape(len(unroll) * len(X), width)


def _finalize_branchless(
    left: np.ndarray, right: np.ndarray, feat: np.ndarray, roots: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Rewrite leaf nodes as self-loops and return max root-to-leaf depth."""
    leaf_ids = np.flatnonzero(feat < 0)
    left = left.copy()
    right = right.copy()
    feat = feat.copy()
    left[leaf_ids] = leaf_ids
    right[leaf_ids] = leaf_ids
    feat[leaf_ids] = 0

    depth = 0
    frontier = roots.tolist()
    while frontier:
        next_level: list[int] = []
        for node in frontier:
            if left[node] != node:  # not leaf self-loop -> internal
                next_level.append(int(left[node]))
                next_level.append(int(right[node]))
        if not next_level:
            break
        depth += 1
        frontier = next_level
    return left, right, feat, depth


class _PackedForest:
    """Zero-dependency branchless vectorized evaluator for HistGBDT and ExtraTrees ensembles."""

    __slots__ = (
        "left", "right", "feat", "thresh", "value", "roots", "base", "mode", "depth",
        "root_splits",
    )

    def __init__(
        self,
        *,
        left: np.ndarray,
        right: np.ndarray,
        feat: np.ndarray,
        thresh: np.ndarray,
        value: np.ndarray,
        roots: np.ndarray,
        base: np.ndarray,
        mode: str,
        depth: int,
    ) -> None:
        # NumPy's native index dtype avoids widening each gather during traversal.
        self.left = left.astype(np.intp, copy=False)
        self.right = right.astype(np.intp, copy=False)
        self.feat = feat.astype(np.intp, copy=False)
        self.thresh = thresh
        self.value = value
        self.roots = roots.astype(np.intp, copy=False)
        self.base = base
        self.mode = mode
        self.depth = int(depth)
        self.root_splits = (
            self.feat[self.roots], self.thresh[self.roots],
            self.left[self.roots], self.right[self.roots],
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        left, right, feat, thresh = self.left, self.right, self.feat, self.thresh
        root_feat, root_thresh, root_left, root_right = self.root_splits
        if X.ndim == 1:
            idx = self.roots
            if self.depth:
                idx = np.where(X[root_feat] <= root_thresh, root_left, root_right)
            for _ in range(1, self.depth):
                idx = np.where(X[feat[idx]] <= thresh[idx], left[idx], right[idx])
            leaf_vals = self.value[idx]  # (n_trees, n_outputs)
            if self.mode == "sum":
                return leaf_vals.sum(axis=0) + self.base
            if self.mode == "sigmoid":
                logit = float(leaf_vals[:, 0].sum() + self.base[0])
                return np.array([1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))])
            if self.mode == "mean":
                return leaf_vals.mean(axis=0)
            if self.mode == "median":
                return np.median(leaf_vals, axis=0)
            raise ValueError(f"unknown forest aggregation mode: {self.mode!r}")

        n_rows, n_cols = X.shape
        x_flat = X.ravel() if X.flags.c_contiguous else np.ascontiguousarray(X).ravel()
        row_off = _row_offsets(n_rows, n_cols)
        if self.depth:
            idx = np.where(x_flat[row_off + root_feat] <= root_thresh, root_left, root_right)
        else:
            idx = np.broadcast_to(self.roots, (n_rows, len(self.roots)))
        for _ in range(1, self.depth):
            idx = np.where(x_flat[row_off + feat[idx]] <= thresh[idx], left[idx], right[idx])
        leaf_vals = self.value[idx]  # (n_rows, n_trees, n_outputs)
        if self.mode == "sum":
            return leaf_vals.sum(axis=1) + self.base
        if self.mode == "sigmoid":
            logits = leaf_vals[:, :, 0].sum(axis=1) + self.base[0]
            return (1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0))))[:, None]
        if self.mode == "mean":
            return leaf_vals.mean(axis=1)
        if self.mode == "median":
            return np.median(leaf_vals, axis=1)
        raise ValueError(f"unknown forest aggregation mode: {self.mode!r}")


class _PackedForestGroup:
    """Merged branchless traversal across multiple _PackedForest instances on a shared input."""

    __slots__ = ("left", "right", "feat", "thresh", "roots", "root_splits", "depth", "slices")

    def __init__(self, forests: Sequence[_PackedForest]) -> None:
        lefts, rights, feats, threshs, roots = [], [], [], [], []
        slices: list[tuple[np.ndarray, Any, str, int, int, int]] = []
        node_off = 0
        tree_off = 0
        depth = 0
        for forest in forests:
            lefts.append(forest.left + node_off)
            rights.append(forest.right + node_off)
            feats.append(forest.feat)
            threshs.append(forest.thresh)
            roots.append(forest.roots + node_off)
            n_trees = len(forest.roots)
            slices.append((
                forest.value,
                forest.base[0] if forest.mode in ("sum", "sigmoid") else np.float32(0.0),
                forest.mode,
                node_off,
                tree_off,
                tree_off + n_trees,
            ))
            node_off += len(forest.feat)
            tree_off += n_trees
            if forest.depth > depth:
                depth = forest.depth
        self.left = np.concatenate(lefts)
        self.right = np.concatenate(rights)
        self.feat = np.concatenate(feats)
        self.thresh = np.concatenate(threshs)
        self.roots = np.concatenate(roots)
        self.root_splits = (
            self.feat[self.roots],
            self.thresh[self.roots],
            self.left[self.roots],
            self.right[self.roots],
        )
        self.depth = depth
        self.slices = tuple(slices)

    def predict_1d(self, x: np.ndarray) -> list[np.ndarray | float]:
        left, right, feat, thresh = self.left, self.right, self.feat, self.thresh
        if self.depth:
            rf, rt, rl, rr = self.root_splits
            idx = np.where(x[rf] <= rt, rl, rr)
            for _ in range(1, self.depth):
                idx = np.where(x[feat[idx]] <= thresh[idx], left[idx], right[idx])
        else:
            idx = self.roots
        out: list[np.ndarray | float] = []
        for value, base, mode, n_off, t_start, t_end in self.slices:
            nodes = idx[t_start:t_end] - n_off
            if mode == "sum":
                out.append(float(value[nodes, 0].sum() + base))
            elif mode == "mean":
                vals = value[nodes]
                out.append(float(vals[:, 0].mean()) if vals.shape[1] == 1 else vals.mean(axis=0))
            elif mode == "median":
                out.append(np.median(value[nodes], axis=0))
            else:
                raise ValueError(f"unknown forest aggregation mode: {mode!r}")
        return out

    def predict_2d(self, X: np.ndarray) -> list[np.ndarray]:
        n_rows, n_cols = X.shape
        x_flat = X.ravel() if X.flags.c_contiguous else np.ascontiguousarray(X).ravel()
        row_off = _row_offsets(n_rows, n_cols)
        left, right, feat, thresh = self.left, self.right, self.feat, self.thresh
        if self.depth:
            rf, rt, rl, rr = self.root_splits
            idx = np.where(x_flat[row_off + rf] <= rt, rl, rr)
            for _ in range(1, self.depth):
                idx = np.where(x_flat[row_off + feat[idx]] <= thresh[idx], left[idx], right[idx])
        else:
            idx = np.broadcast_to(self.roots, (n_rows, len(self.roots)))
        out: list[np.ndarray] = []
        for value, base, mode, n_off, t_start, t_end in self.slices:
            nodes = idx[:, t_start:t_end] - n_off
            if mode == "sum":
                out.append(value[nodes, 0].sum(axis=1) + base)
            elif mode == "sigmoid":
                logits = value[nodes, 0].sum(axis=1) + base
                out.append(1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0))))
            else:
                raise ValueError(f"unknown forest aggregation mode: {mode!r}")
        return out


def _pack_hgb(model: Any, *, mode: str) -> dict[str, np.ndarray]:
    lefts, rights, feats, threshs, values, roots = [], [], [], [], [], []
    offset = 0
    for (tp,) in model._predictors:
        nodes = tp.nodes
        is_leaf = nodes["is_leaf"].astype(bool)
        lefts.append(np.where(is_leaf, -1, nodes["left"].astype(np.int32) + offset).astype(np.int32))
        rights.append(np.where(is_leaf, -1, nodes["right"].astype(np.int32) + offset).astype(np.int32))
        feats.append(np.where(is_leaf, -1, nodes["feature_idx"].astype(np.int16)).astype(np.int16))
        threshs.append(nodes["num_threshold"].astype(np.float64))
        values.append(nodes["value"].astype(np.float32)[:, None])
        roots.append(offset)
        offset += len(nodes)
    roots_arr = np.asarray(roots, dtype=np.int32)
    left, right, feat, depth = _finalize_branchless(
        np.concatenate(lefts), np.concatenate(rights), np.concatenate(feats), roots_arr,
    )
    base = np.array([float(np.asarray(model._baseline_prediction).item())], dtype=np.float32)
    return dict(
        left=left, right=right, feat=feat,
        thresh=np.concatenate(threshs),
        value=np.vstack(values),
        roots=roots_arr,
        base=base,
        mode=np.array(mode),
        depth=np.array(depth, dtype=np.int32),
    )


def _pack_et(model: Any, *, mode: str) -> dict[str, np.ndarray]:
    lefts, rights, feats, threshs, values, roots = [], [], [], [], [], []
    offset = 0
    for est in model.estimators_:
        t = est.tree_
        cl = t.children_left
        cr = t.children_right
        is_leaf = cl < 0
        lefts.append(np.where(is_leaf, -1, cl + offset).astype(np.int32))
        rights.append(np.where(is_leaf, -1, cr + offset).astype(np.int32))
        feats.append(np.where(is_leaf, -1, t.feature).astype(np.int16))
        threshs.append(t.threshold.astype(np.float64))
        values.append(t.value.reshape(t.node_count, -1).astype(np.float32))
        roots.append(offset)
        offset += t.node_count
    roots_arr = np.asarray(roots, dtype=np.int32)
    left, right, feat, depth = _finalize_branchless(
        np.concatenate(lefts), np.concatenate(rights), np.concatenate(feats), roots_arr,
    )
    return dict(
        left=left, right=right, feat=feat,
        thresh=np.concatenate(threshs),
        value=np.vstack(values),
        roots=roots_arr,
        base=np.zeros((values[0].shape[1],), dtype=np.float32),
        mode=np.array(mode),
        depth=np.array(depth, dtype=np.int32),
    )


class CostAwareForiPredictor:
    """Compact pure-NumPy predictor for end-to-end unroll selection on CPU."""

    loop_features = staticmethod(rich_fori_features)

    @property
    def _cache_trace_predictions(self) -> bool:
        # Custom predictors can have stateful feature or prediction hooks.
        return type(self) is CostAwareForiPredictor

    def __init__(
        self,
        *,
        version: str,
        backend: str,
        feature_version: int,
        jax_versions: tuple[str, str],
        forests: dict[str, _PackedForest],
        w1_per_iter: bool = False,
        legacy_160: bool = False,
    ) -> None:
        self.version = version
        self.backend = backend
        self.feature_version = int(feature_version)
        self.jax_versions = jax_versions
        self.forests = forests
        self.w1_per_iter = bool(w1_per_iter)
        self.legacy_160 = bool(legacy_160)
        self._fused_groups: tuple[_PackedForestGroup, _PackedForestGroup, _PackedForestGroup] | None = None
        if all(name in forests for name in _FOREST_NAMES):
            # Depth-grouped fused evaluators traverse same-depth ensembles in one loop.
            et_group = _PackedForestGroup((forests["cold_et"], forests["w1_et"], forests["wr_et"]))
            hgb1_group = _PackedForestGroup((forests["w1_hgb"], forests["cold_hgb"]))
            hgb2_group = _PackedForestGroup((forests["cold_hgb"], forests["wr_hgb"], forests["harm_hgb"]))
            self._fused_groups = (et_group, hgb1_group, hgb2_group)

    @classmethod
    def load(cls, path: Path | None = None) -> CostAwareForiPredictor:
        resolved = DATA_PATH if path is None else Path(path)
        arrays = _read_npz_arrays(resolved)
        version = str(arrays["version"].item())
        backend = str(arrays["backend"].item())
        feature_version = int(arrays["feature_version"].item())
        jax_versions = (str(arrays["jax_version"].item()), str(arrays["jaxlib_version"].item()))
        w1_per_iter = bool(int(arrays["w1_per_iter"].item())) if "w1_per_iter" in arrays else False
        legacy_160 = int(arrays["base_width"].item()) == 160 if "base_width" in arrays else True
        forests: dict[str, _PackedForest] = {}
        for name in _FOREST_NAMES:
            forests[name] = _PackedForest(
                left=arrays[f"{name}_left"],
                right=arrays[f"{name}_right"],
                feat=arrays[f"{name}_feat"],
                thresh=arrays[f"{name}_thresh"],
                value=arrays[f"{name}_value"],
                roots=arrays[f"{name}_roots"],
                base=arrays[f"{name}_base"],
                mode=str(arrays[f"{name}_mode"].item()),
                depth=int(arrays[f"{name}_depth"].item()),
            )
        return cls(
            version=version, backend=backend,
            feature_version=feature_version, jax_versions=jax_versions, forests=forests,
            w1_per_iter=w1_per_iter, legacy_160=legacy_160,
        )

    def supports(self, row: Mapping[str, Any]) -> bool:
        return (
            row["backend"] == self.backend
            and row["loop_kind"] == "fori_loop"
            and row["loop_primitive"] == "scan"
            and int(row["trip_count"]) >= 16
        )

    def predict_candidates(self, row: Mapping[str, Any]) -> dict[int, RiskLogCosts]:
        x, candidates, q80 = self._quantile_inputs(row)
        return self._predict_costs(x, candidates, q80, trip_count=float(row["trip_count"]))

    def predict_for_risk(
        self, row: Mapping[str, Any], *, q80_gate: float,
    ) -> dict[int, RiskLogCosts] | None:
        """Skip remaining forests when the quantile vetoes every larger factor."""
        if type(self) is not CostAwareForiPredictor:
            return self.predict_candidates(row)
        x, candidates, q80 = self._quantile_inputs(row)
        # NaN quantiles fall back to the predicted warm ratio in RiskAwarePolicy.
        if all(float(value) > q80_gate for value in q80):
            return None
        return self._predict_costs(x, candidates, q80, trip_count=float(row["trip_count"]))

    def _quantile_inputs(
        self, row: Mapping[str, Any],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = row_to_array(row)
        candidates = stack_factor_rows(x, row, FACTORS)
        if self.legacy_160:
            x = x[:160]
            candidates = np.ascontiguousarray(
                np.concatenate((candidates[:, :160], candidates[:, _BASE_WIDTH : _BASE_WIDTH + 11]), axis=1)
            )
        q80 = self.forests["q80_hgb"].predict(candidates[1:])[:, 0]
        return x, candidates, q80

    def _predict_costs(
        self, x: np.ndarray, x4: np.ndarray, q80: np.ndarray, *, trip_count: float | None = None,
    ) -> dict[int, RiskLogCosts]:
        x3 = x4[1:]  # factors (2, 4, 8)
        if self._fused_groups is not None:
            et_group, hgb1_group, hgb2_group = self._fused_groups
            cold_et, w1_et, wr_et = et_group.predict_1d(x)
            w1_hgb, cold_hgb_0 = hgb1_group.predict_1d(x4[0])
            cold_hgb_3, wr_hgb, p_harm = hgb2_group.predict_2d(x3)
            log_cold_0 = 0.55 * float(cold_hgb_0) + 0.45 * float(cold_et[0])
            log_cold_3 = 0.55 * cold_hgb_3 + 0.45 * cold_et[1:]
            log_w1 = 0.55 * float(w1_hgb) + 0.45 * float(w1_et)
            log_wr = 0.55 * wr_hgb + 0.45 * wr_et
        else:
            log_cold = (
                0.55 * self.forests["cold_hgb"].predict(x4)[:, 0]
                + 0.45 * self.forests["cold_et"].predict(x)
            )
            log_cold_0 = float(log_cold[0])
            log_cold_3 = log_cold[1:]
            log_w1 = float(
                0.55 * self.forests["w1_hgb"].predict(x)[0]
                + 0.45 * self.forests["w1_et"].predict(x)[0]
            )
            log_wr = (
                0.55 * self.forests["wr_hgb"].predict(x3)[:, 0]
                + 0.45 * self.forests["wr_et"].predict(x)
            )
            p_harm = self.forests["harm_hgb"].predict(x3)[:, 0]

        if self.w1_per_iter and trip_count is not None:
            log_w1 += math.log(max(1.0, float(trip_count)))

        result: dict[int, RiskLogCosts] = {
            1: RiskLogCosts(log_cold_0, log_w1, log_wr_q80=0.0, p_harm=0.0),
        }
        for k, factor in enumerate(FACTORS[1:]):
            result[factor] = RiskLogCosts(
                float(log_cold_3[k]),
                log_w1 + float(log_wr[k]),
                log_wr_q80=float(q80[k]),
                p_harm=float(p_harm[k]),
            )
        return result


_FAMILY_SIGNATURE_COLS = (
    "num_equations", "longest_path", "eq_elementwise", "eq_dot",
    "eq_reduce", "eq_gather_scatter", "num_loop_carried", "n_transcendental",
)


def _balanced_sample_weights(frame: Any) -> np.ndarray | None:
    """Inverse sqrt frequency weights so multi-variant workloads do not drown rare kernels."""
    n = len(frame)
    if n <= 1:
        return None
    if hasattr(frame, "columns") and "workload" in frame.columns:
        groups = frame["workload"]
    elif hasattr(frame, "columns") and all(col in frame.columns for col in _FAMILY_SIGNATURE_COLS):
        groups = frame[list(_FAMILY_SIGNATURE_COLS)].astype(str).agg("|".join, axis=1)
    else:
        return None
    counts = groups.map(groups.value_counts()).to_numpy(dtype=float)
    weights = 1.0 / np.sqrt(np.maximum(1.0, counts))
    return weights / weights.mean()


def export_cost_aware_model(
    frame: Any,
    costs: np.ndarray,
    output_path: Path | None = None,
    *,
    version: str = COST_AWARE_MODEL_VERSION,
    backend: str = "cpu",
    compressed: bool = False,
) -> Path:
    """Fit the cost-aware ensembles on `frame`/`costs` and export compact pure-NumPy weights."""
    import jax
    import jaxlib
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor

    X = frame_to_matrix(frame)
    sw1 = _balanced_sample_weights(frame)
    sw3 = np.tile(sw1, 3) if sw1 is not None else None
    sw4 = np.tile(sw1, 4) if sw1 is not None else None

    trip = np.maximum(1.0, frame["trip_count"].to_numpy(dtype=float))
    log_cold = np.log(costs[:, :, 0])
    # Predicting per-iteration warm time preserves accuracy when trip counts extrapolate.
    log_w1 = np.log(costs[:, 0, 1]) - np.log(trip)
    log_wr = np.log(costs[:, 1:, 1] / costs[:, :1, 1])

    X4 = stack_factor_rows(X, frame, FACTORS)
    yc = np.concatenate([log_cold[:, k] for k in range(4)])
    X3 = stack_factor_rows(X, frame, FACTORS[1:])
    yw = np.concatenate([log_wr[:, k] for k in range(3)])

    cold_hgb = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=180, learning_rate=0.06,
        max_leaf_nodes=35, max_depth=7, min_samples_leaf=5, l2_regularization=0.3, random_state=583,
    ).fit(X4, yc, sample_weight=sw4)
    cold_et = ExtraTreesRegressor(
        n_estimators=45, max_depth=12, min_samples_leaf=3, max_features=0.6, random_state=583, n_jobs=-1,
    ).fit(X, log_cold, sample_weight=sw1)

    w1_hgb = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=180, learning_rate=0.06,
        max_leaf_nodes=35, max_depth=7, min_samples_leaf=5, l2_regularization=0.3, random_state=583,
    ).fit(X, log_w1, sample_weight=sw1)
    w1_et = ExtraTreesRegressor(
        n_estimators=45, max_depth=12, min_samples_leaf=3, max_features=0.6, random_state=583, n_jobs=-1,
    ).fit(X, log_w1, sample_weight=sw1)

    wr_hgb = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=200, learning_rate=0.05,
        max_leaf_nodes=31, max_depth=7, min_samples_leaf=8, l2_regularization=0.5, max_features=0.7, random_state=583,
    ).fit(X3, yw, sample_weight=sw3)
    wr_et = ExtraTreesRegressor(
        n_estimators=45, max_depth=12, min_samples_leaf=3, max_features=0.5, random_state=583, n_jobs=-1,
    ).fit(X, log_wr, sample_weight=sw1)

    q80_hgb = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.80, max_iter=200, learning_rate=0.05,
        max_leaf_nodes=31, max_depth=7, min_samples_leaf=10, l2_regularization=0.5, max_features=0.7, random_state=583,
    ).fit(X3, yw, sample_weight=sw3)

    harm_hgb = HistGradientBoostingClassifier(
        max_iter=180, learning_rate=0.05, max_leaf_nodes=31, max_depth=7, min_samples_leaf=10,
        l2_regularization=0.5, max_features=0.7, random_state=583,
    ).fit(X3, (yw > math.log(1.02)).astype(int), sample_weight=sw3)

    packed_forests = {
        "cold_hgb": _pack_hgb(cold_hgb, mode="sum"),
        "cold_et": _pack_et(cold_et, mode="mean"),
        "w1_hgb": _pack_hgb(w1_hgb, mode="sum"),
        "w1_et": _pack_et(w1_et, mode="mean"),
        "wr_hgb": _pack_hgb(wr_hgb, mode="sum"),
        "wr_et": _pack_et(wr_et, mode="median"),
        "q80_hgb": _pack_hgb(q80_hgb, mode="sum"),
        "harm_hgb": _pack_hgb(harm_hgb, mode="sigmoid"),
    }

    payload: dict[str, np.ndarray] = {
        "version": np.array(version),
        "backend": np.array(backend),
        "feature_version": np.array(FEATURE_VERSION, dtype=np.int32),
        "jax_version": np.array(jax.__version__),
        "jaxlib_version": np.array(jaxlib.__version__),
        "w1_per_iter": np.array(1, dtype=np.int32),
        "base_width": np.array(_BASE_WIDTH, dtype=np.int32),
        "factor_width": np.array(_BASE_WIDTH + _N_FACTOR_COLS, dtype=np.int32),
    }
    for name, arrays in packed_forests.items():
        for suffix, arr in arrays.items():
            payload[f"{name}_{suffix}"] = arr

    dest = DATA_PATH if output_path is None else Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    save_fn = np.savez_compressed if compressed else np.savez
    save_fn(dest, **payload)
    return dest


def cost_aware_engine(
    *,
    model_path: str | Path | None = None,
    payoff: RiskAwarePolicy | None = None,
) -> DecisionEngine:
    """Build a CPU selector that loads the bundled or locally trained model when needed."""
    rule = RiskAwarePolicy() if payoff is None else payoff
    path = DATA_PATH if model_path is None else Path(model_path)
    return DecisionEngine(model_loader=lambda: CostAwareForiPredictor.load(path), payoff=rule)
