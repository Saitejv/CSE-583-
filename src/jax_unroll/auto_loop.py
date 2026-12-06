"""Opt-in unroll selection for project-owned JAX loops."""

from __future__ import annotations

from operator import index
from threading import RLock
from types import FunctionType
from typing import Any, Callable
from weakref import WeakKeyDictionary, ref

import jax
import jax.numpy as jnp
from jax import errors, lax
from jax._src import api_util, linear_util as lu
from jax._src.interpreters import partial_eval as pe
from jax.extend import core
from jax.extend.core import concrete_or_error

from jax_unroll.selector import DecisionEngine, HorizonPolicy, RiskAwarePolicy


_rolled_traces: WeakKeyDictionary[FunctionType, Callable[..., Any] | None] = WeakKeyDictionary()
_rolled_trace_lock = RLock()


def _trace_fori_loop_dynamic(
    lower: Any, upper: Any, body_fun: Callable[..., Any], carry: Any, rolled: Callable[..., Any],
) -> tuple[core.ClosedJaxpr, list[Any], Any]:
    """Trace `lax.fori_loop` directly via dynamic partial eval, with make_jaxpr fallback."""
    try:
        flat_in, in_tree = jax.tree.flatten(carry)
        in_avals = [jax.typeof(x) for x in flat_in]
        out_trees: list[Any] = []

        def wrapped(*flat: Any) -> list[Any]:
            out = lax.fori_loop(lower, upper, body_fun, jax.tree.unflatten(in_tree, flat))
            out_flat, out_tree = jax.tree.flatten(out)
            out_trees.append(out_tree)
            return out_flat

        dbg = api_util.debug_info("fori_loop", body_fun, (lower, carry), {})
        f = lu.wrap_init(wrapped, debug_info=dbg)
        jaxpr, _, consts = pe.trace_to_jaxpr_dynamic(f, in_avals)
        return core.ClosedJaxpr(jaxpr, consts), flat_in, out_trees[0]
    except Exception:
        closed, out_shape = jax.make_jaxpr(rolled, return_shape=True)(carry)
        return closed, jax.tree.leaves(carry), jax.tree.structure(out_shape)


def _trace_fori_loop(
    lower: Any, upper: Any, body_fun: Callable[..., Any], carry: Any, rolled: Callable[..., Any],
) -> tuple[core.ClosedJaxpr, list[Any], Any]:
    if type(lower) is not int or type(upper) is not int or type(body_fun) is not FunctionType:
        return _trace_fori_loop_dynamic(lower, upper, body_fun, carry, rolled)
    with _rolled_trace_lock:
        if body_fun not in _rolled_traces:
            # Bodies created inside another trace often appear only once.
            _rolled_traces[body_fun] = trace = None
        else:
            trace = _rolled_traces[body_fun]
            if trace is None:
                # Keep the staging function stable without keeping closed-over values alive.
                body_ref = ref(body_fun)

                def run(start, stop, init):
                    return lax.fori_loop(start, stop, body_ref(), init)

                trace = jax.make_jaxpr(run, static_argnums=(0, 1), return_shape=True)
                _rolled_traces[body_fun] = trace
    if trace is None:
        return _trace_fori_loop_dynamic(lower, upper, body_fun, carry, rolled)
    closed, out_shape = trace(lower, upper, carry)
    return closed, jax.tree.leaves(carry), jax.tree.structure(out_shape)


def auto_scan(
    f: Callable[..., Any],
    init: Any,
    xs: Any,
    *,
    B: float | None = None,
    R: int = 1,
    force_factor: int | None = None,
    disable: bool = False,
    **scan_kwargs: Any,
) -> Any:
    """Reserved scan interface."""
    raise NotImplementedError(
        "auto_scan is deferred beyond Phase 4. Use jax.lax.scan with unroll=."
    )


def auto_fori_loop(
    lower: Any,
    upper: Any,
    body_fun: Callable[..., Any],
    init_val: Any,
    *,
    B: float | None = None,
    R: int = 1,
    force_factor: int | None = None,
    disable: bool = False,
    unroll: int | bool | None = None,
    engine: DecisionEngine | None = None,
    throughput_only: bool = False,
) -> Any:
    """Run a native fori_loop, optionally specializing its unroll factor.

    `disable=True` always takes the native default. `unroll` passes through
    JAX's own option and validation. `force_factor` overrides the experimental
    engine for static, nonempty loops and is ignored for dynamic or empty loops.
    Pass a shared engine to opt into selection using budget `B` in milliseconds
    and invocation count `R`. An engine configured with a PayoffPolicy requires
    predicted savings over factor 1 after setup and uncertainty. With
    `throughput_only=True`, rank feasible factors by predicted warm latency.
    Supply an engine with `model_loader` to defer loading until a decision
    requires predictions. An engine with HorizonPolicy can bypass selection
    below a known call-count crossover and use a calibrated matrix decision.
    Under an enclosing jit, selection happens on trace and the executable is
    reused by JAX on cache hits. When JAX disables jit, the built-in engine
    runs the native loop without selecting a compiled unroll factor.
    """
    if disable or (force_factor is None and engine is None):
        return lax.fori_loop(lower, upper, body_fun, init_val, unroll=None if disable else unroll)
    if unroll is not None:
        if force_factor is not None:
            raise ValueError("specify only one of force_factor and unroll")
        return lax.fori_loop(lower, upper, body_fun, init_val, unroll=unroll)

    if type(lower) is int and type(upper) is int:
        start, stop = lower, upper
    else:
        try:
            start = concrete_or_error(int, lower, "static fori_loop lower bound")
            stop = concrete_or_error(int, upper, "static fori_loop upper bound")
        except (TypeError, errors.InconclusiveDimensionOperation):
            return lax.fori_loop(lower, upper, body_fun, init_val)
    if stop <= start:
        return lax.fori_loop(lower, upper, body_fun, init_val)

    if force_factor is not None:
        factor = index(force_factor)
        if isinstance(force_factor, bool) or factor < 1:
            raise ValueError("force_factor must be a positive integer")
        return lax.fori_loop(lower, upper, body_fun, init_val, unroll=factor)

    inner = getattr(engine, "engine", engine)
    if type(engine) is DecisionEngine and jax.config.jax_disable_jit:
        return lax.fori_loop(lower, upper, body_fun, init_val)

    def rolled(carry):
        return lax.fori_loop(lower, upper, body_fun, carry)

    hints = {"fori_carry": init_val} if isinstance(getattr(inner, "payoff", None), (HorizonPolicy, RiskAwarePolicy)) else {}
    if isinstance(inner, DecisionEngine):
        bypass = inner.can_bypass(R=R, B=B, throughput_only=throughput_only, fori_carry=init_val)
        if bypass:
            factor = engine.decide(
                rolled, (init_val,), trip_count=stop - start, loop_kind="fori_loop",
                B=B, R=R, throughput_only=throughput_only, **hints,
            ).factor
            return lax.fori_loop(lower, upper, body_fun, init_val, unroll=factor)

        closed, flat_in, out_tree = _trace_fori_loop(lower, upper, body_fun, init_val, rolled)
        factor = engine.decide(
            rolled, (init_val,), trip_count=stop - start, loop_kind="fori_loop",
            B=B, R=R, throughput_only=throughput_only, closed_jaxpr=closed, **hints,
        ).factor
        eqns = closed.jaxpr.eqns
        if len(eqns) == 1 and eqns[0].primitive.name == "scan" and "unroll" in eqns[0].params:
            scan_eqn = eqns[0]
            j = closed.jaxpr
            env = dict(zip(j.constvars, closed.consts, strict=True))
            env.update(zip(j.invars, flat_in, strict=True))
            scan_in = [v.val if isinstance(v, core.Literal) else env[v] for v in scan_eqn.invars]
            params = dict(scan_eqn.params, unroll=factor) if factor != scan_eqn.params["unroll"] else scan_eqn.params
            scan_out = scan_eqn.primitive.bind(*scan_in, **params)
            env.update(zip(scan_eqn.outvars, scan_out, strict=True))
            flat_out = [v.val if isinstance(v, core.Literal) else env[v] for v in j.outvars]
            return jax.tree.unflatten(out_tree, flat_out)
        return lax.fori_loop(lower, upper, body_fun, init_val, unroll=factor)

    factor = engine.decide(
        rolled, (init_val,), trip_count=stop - start, loop_kind="fori_loop",
        B=B, R=R, throughput_only=throughput_only, **hints,
    ).factor
    return lax.fori_loop(lower, upper, body_fun, init_val, unroll=factor)


def precompute_fori_loop(
    lower: int,
    upper: int,
    prepare: Callable[..., Any],
    step: Callable[..., Any],
    init_val: Any,
    *,
    unroll: int | bool = 4,
    max_precompute_bytes: int = 8 * 1024 * 1024,
) -> Any:
    """Batch carry-independent work before a static, partially unrolled loop.

    This is equivalent to applying `step(carry, prepare(i))` in ascending index
    order. Both functions must be pure and `prepare` must support `jax.vmap`.
    It receives a scalar JAX integer. Its result can be a pytree of arrays.
    Include the index in that pytree if `step` also needs it.

    The byte limit covers the materialized results of `prepare`, excluding
    compiler temporaries. Above the limit, evaluate `prepare` within a native
    fori_loop with the same unroll setting. Bounds must be static integers.
    """
    start, stop = index(lower), index(upper)
    limit = index(max_precompute_bytes)
    if limit < 0:
        raise ValueError("max_precompute_bytes must be nonnegative")
    length = max(stop - start, 0)
    dtype = jax.dtypes.canonicalize_dtype(int)

    def body(i, carry):
        return step(carry, prepare(jnp.asarray(i, dtype=dtype)))

    if length == 0 or limit == 0:
        return lax.fori_loop(start, stop, body, init_val, unroll=unroll)

    prepared_shape = jax.eval_shape(prepare, jax.ShapeDtypeStruct((), dtype))
    bytes_per_step = sum(leaf.size * leaf.dtype.itemsize for leaf in jax.tree.leaves(prepared_shape))
    if length * bytes_per_step > limit:
        return lax.fori_loop(start, stop, body, init_val, unroll=unroll)

    prepared = jax.vmap(prepare)(jnp.arange(start, stop, dtype=dtype))

    def advance(carry, inputs):
        return step(carry, inputs), None

    return lax.scan(advance, init_val, prepared, length=length, unroll=unroll)[0]
