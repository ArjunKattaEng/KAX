from collections.abc import Callable
from typing import Any

import numpy as np

from kax._src.core import PRIMITIVES, Eqn, KaxPR, Tracer, inline_kaxpr

ELEMENTWISE = frozenset(
    {"add", "sub", "mul", "div", "neg", "sin", "cos", "sqrt", "exp", "log", "tanh"}
)
Value = tuple[Any, bool]


def _apply(eqn: Eqn, args: list[Any]) -> Any:
    if eqn.op == "const":
        return eqn.val
    if eqn.op == "vmap":
        return map_over_leading_axis(eqn.val, args[0])
    return PRIMITIVES[eqn.op](*args)


def eval_kaxpr(kaxpr: KaxPR, x: Any) -> Any:
    env: dict[str, Any] = {kaxpr.in_var: np.asarray(x, float)}
    for eqn in kaxpr.eqns:
        env[eqn.out] = _apply(eqn, [env[v] for v in eqn.inputs])
    return env[kaxpr.out_var]


def map_over_leading_axis(body: KaxPR, batch: Any) -> Any:
    batch = np.asarray(batch, float)
    if batch.ndim == 0 or batch.shape[0] == 0:
        raise ValueError("vmap requires a non-empty leading batch axis")
    value, batched = _eval_batched(body, batch)
    if batched:
        return value
    return np.broadcast_to(value, (batch.shape[0],) + np.shape(value)).copy()


def _expand(value: Any, batched: bool, extra: int) -> Any:
    if batched and extra > 0:
        return value.reshape(value.shape[:1] + (1,) * extra + value.shape[1:])
    return value


def _per_example_rank(value: Any, batched: bool) -> int:
    return np.ndim(value) - 1 if batched else np.ndim(value)


def _elementwise(op: str, operands: list[Value]) -> Value:
    rank = max(_per_example_rank(v, b) for v, b in operands)
    aligned = [_expand(v, b, rank - _per_example_rank(v, b)) for v, b in operands]
    return PRIMITIVES[op](*aligned), any(b for _, b in operands)


def _sum(operand: Value) -> Value:
    value, batched = operand
    if not batched:
        return np.sum(value), False
    return np.sum(value, axis=tuple(range(1, np.ndim(value)))), True


def _dot(first: Value, second: Value) -> Value:
    ranks = [_per_example_rank(v, b) for v, b in (first, second)]
    if ranks == [2, 2]:
        return _matmul(first, second)
    rank = max(ranks)
    if rank > 1:
        raise ValueError("batched dot supports per-example vectors or matrix pairs only")
    if rank == 0:
        return PRIMITIVES["mul"](first[0], second[0]), any(b for _, b in (first, second))
    first_value, second_value = (
        _expand(v, b, rank - _per_example_rank(v, b)) for v, b in (first, second)
    )
    return np.sum(first_value * second_value, axis=-1), True


def _matmul(first: Value, second: Value) -> Value:
    for value, batched in (first, second):
        if _per_example_rank(value, batched) not in (1, 2):
            raise ValueError("batched matmul supports per-example matrices or vectors")
    return np.matmul(first[0], second[0]), True


def _transpose(operand: Value) -> Value:
    value, batched = operand
    if _per_example_rank(value, batched) < 2:
        return value, batched
    return np.swapaxes(value, -1, -2), batched


def _looped(op: str, operands: list[Value], size: int) -> Value:
    results = []
    for index in range(size):
        args = [v[index] if b else v for v, b in operands]
        results.append(PRIMITIVES[op](*args))
    return np.stack(results), True


def _apply_batched(eqn: Eqn, operands: list[Value], size: int) -> Value:
    if eqn.op == "const":
        return eqn.val, False
    if eqn.op == "vmap":
        value, batched = operands[0]
        if not batched:
            return map_over_leading_axis(eqn.val, value), False
        return np.stack([map_over_leading_axis(eqn.val, row) for row in value]), True
    if not any(b for _, b in operands):
        return _apply(eqn, [v for v, _ in operands]), False
    if eqn.op in ELEMENTWISE:
        return _elementwise(eqn.op, operands)
    if eqn.op == "sum":
        return _sum(operands[0])
    if eqn.op in ("ones_like", "zeros_like"):
        return PRIMITIVES[eqn.op](operands[0][0]), operands[0][1]
    if eqn.op == "dot":
        return _dot(*operands)
    if eqn.op == "matmul":
        return _matmul(*operands)
    if eqn.op == "transpose":
        return _transpose(operands[0])
    return _looped(eqn.op, operands, size)


def _eval_batched(kaxpr: KaxPR, batch: Any) -> Value:
    size = batch.shape[0]
    env: dict[str, Value] = {kaxpr.in_var: (batch, True)}
    for eqn in kaxpr.eqns:
        operands = [env[v] for v in eqn.inputs]
        env[eqn.out] = _apply_batched(eqn, operands, size)
    return env[kaxpr.out_var]


def make_callable(kaxpr: KaxPR) -> Callable[[Any], Any]:
    def call(x: Any) -> Any:
        if isinstance(x, Tracer):
            return inline_kaxpr(kaxpr, x)[kaxpr.out_var]
        return eval_kaxpr(kaxpr, x)

    return call
