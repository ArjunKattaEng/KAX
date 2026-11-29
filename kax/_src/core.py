from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array: TypeAlias = NDArray[np.float64]
Primitive: TypeAlias = Callable[..., Any]


@dataclass(frozen=True)
class Eqn:
    op: str
    inputs: tuple[str, ...]
    out: str
    val: Any = None


@dataclass(frozen=True)
class KaxPR:
    in_var: str
    eqns: tuple[Eqn, ...]
    out_var: str


class Tape:
    def __init__(self) -> None:
        self.eqns: list[Eqn] = []
        self._counter = 0

    def var(self) -> str:
        name = f"v{self._counter}"
        self._counter += 1
        return name

    def push(self, op: str, *inputs: str, val: Any = None) -> str:
        out = self.var()
        self.eqns.append(Eqn(op, inputs, out, val))
        return out


def _transpose(a: Array) -> Array:
    return np.swapaxes(a, -1, -2) if np.ndim(a) >= 2 else a


PRIMITIVES: dict[str, Primitive] = {
    "add": np.add,
    "sub": np.subtract,
    "mul": np.multiply,
    "div": np.divide,
    "neg": np.negative,
    "sum": np.sum,
    "sin": np.sin,
    "cos": np.cos,
    "sqrt": np.sqrt,
    "tanh": np.tanh,
    "log": np.log,
    "exp": np.exp,
    "ones_like": np.ones_like,
    "zeros_like": np.zeros_like,
    "dot": np.dot,
    "matmul": np.matmul,
    "transpose": _transpose,
}


class Tracer:
    __array_ufunc__ = None

    def __init__(self, var: str, tape: Tape) -> None:
        self.var = var
        self.tape = tape

    def _lift(self, other: Any) -> Tracer:
        if isinstance(other, Tracer):
            return other
        return Tracer(self.tape.push("const", val=np.asarray(other, float)), self.tape)

    def _binary(self, op: str, other: Any, reverse: bool = False) -> Tracer:
        other = self._lift(other)
        lhs, rhs = (other.var, self.var) if reverse else (self.var, other.var)
        return Tracer(self.tape.push(op, lhs, rhs), self.tape)

    def _unary(self, op: str) -> Tracer:
        return Tracer(self.tape.push(op, self.var), self.tape)

    def __add__(self, other: Any) -> Tracer:
        return self._binary("add", other)

    def __radd__(self, other: Any) -> Tracer:
        return self._binary("add", other, reverse=True)

    def __sub__(self, other: Any) -> Tracer:
        return self._binary("sub", other)

    def __rsub__(self, other: Any) -> Tracer:
        return self._binary("sub", other, reverse=True)

    def __mul__(self, other: Any) -> Tracer:
        return self._binary("mul", other)

    def __rmul__(self, other: Any) -> Tracer:
        return self._binary("mul", other, reverse=True)

    def __truediv__(self, other: Any) -> Tracer:
        return self._binary("div", other)

    def __rtruediv__(self, other: Any) -> Tracer:
        return self._binary("div", other, reverse=True)

    def __matmul__(self, other: Any) -> Tracer:
        return self._binary("matmul", other)

    def __rmatmul__(self, other: Any) -> Tracer:
        return self._binary("matmul", other, reverse=True)

    def __neg__(self) -> Tracer:
        return self._unary("neg")

    def __pow__(self, exponent: Any) -> Tracer:
        if not isinstance(exponent, int) or isinstance(exponent, bool) or exponent < 1:
            raise TypeError("tracers support integer powers of at least 1")
        result = self
        for _ in range(exponent - 1):
            result = result * self
        return result

    @property
    def T(self) -> Tracer:
        return self._unary("transpose")

    def dot(self, other: Any) -> Tracer:
        return self._binary("dot", other)

    def sum(self) -> Tracer:
        return self._unary("sum")

    def sin(self) -> Tracer:
        return self._unary("sin")

    def cos(self) -> Tracer:
        return self._unary("cos")

    def sqrt(self) -> Tracer:
        return self._unary("sqrt")

    def tanh(self) -> Tracer:
        return self._unary("tanh")

    def log(self) -> Tracer:
        return self._unary("log")

    def exp(self) -> Tracer:
        return self._unary("exp")

    def ones_like(self) -> Tracer:
        return self._unary("ones_like")

    def zeros_like(self) -> Tracer:
        return self._unary("zeros_like")


def trace(fn: Callable[[Tracer], Any]) -> KaxPR:
    if not callable(fn):
        raise TypeError(f"trace expects a callable, got {type(fn).__name__}")
    tape = Tape()
    in_var = tape.var()
    out = fn(Tracer(in_var, tape))
    if not isinstance(out, Tracer):
        out = Tracer(tape.push("const", val=np.asarray(out, float)), tape)
    return KaxPR(in_var, tuple(tape.eqns), out.var)


def _map_over_leading_axis(body: KaxPR, batch: ArrayLike) -> Array:
    batch = np.asarray(batch, float)
    if batch.ndim == 0 or batch.shape[0] == 0:
        raise ValueError("vmap requires a non-empty leading batch axis")
    return np.stack([eval_kaxpr(body, example) for example in batch])


def _apply(eqn: Eqn, args: list[Any]) -> Any:
    if eqn.op == "const":
        return eqn.val
    if eqn.op == "vmap":
        return _map_over_leading_axis(eqn.val, args[0])
    return PRIMITIVES[eqn.op](*args)


def eval_kaxpr(kaxpr: KaxPR, x: ArrayLike) -> Any:
    env: dict[str, Any] = {kaxpr.in_var: np.asarray(x, float)}
    for eqn in kaxpr.eqns:
        env[eqn.out] = _apply(eqn, [env[v] for v in eqn.inputs])
    return env[kaxpr.out_var]


def inline_kaxpr(kaxpr: KaxPR, x_tracer: Tracer) -> dict[str, Tracer]:
    tape = x_tracer.tape
    env: dict[str, Tracer] = {kaxpr.in_var: x_tracer}
    for eqn in kaxpr.eqns:
        if eqn.op == "const":
            env[eqn.out] = Tracer(tape.push("const", val=eqn.val), tape)
        else:
            in_vars = [env[v].var for v in eqn.inputs]
            env[eqn.out] = Tracer(tape.push(eqn.op, *in_vars, val=eqn.val), tape)
    return env


def make_callable(kaxpr: KaxPR) -> Callable[[Any], Any]:
    def call(x: Any) -> Any:
        if isinstance(x, Tracer):
            return inline_kaxpr(kaxpr, x)[kaxpr.out_var]
        return eval_kaxpr(kaxpr, x)

    return call


def _format_lines(kaxpr: KaxPR, depth: int) -> list[str]:
    pad = "    " * depth
    lines = [f"{pad}in {kaxpr.in_var}"]
    for eqn in kaxpr.eqns:
        if eqn.op == "const":
            value = np.array2string(np.asarray(eqn.val), separator=", ")
            lines.append(f"{pad}{eqn.out} = const {value}")
        elif eqn.op == "vmap":
            lines.append(f"{pad}{eqn.out} = vmap {eqn.inputs[0]} {{")
            lines.extend(_format_lines(eqn.val, depth + 1))
            lines.append(f"{pad}}}")
        else:
            lines.append(f"{pad}{eqn.out} = {eqn.op} {' '.join(eqn.inputs)}")
    lines.append(f"{pad}out {kaxpr.out_var}")
    return lines


def format_kaxpr(kaxpr: KaxPR) -> str:
    if not isinstance(kaxpr, KaxPR):
        raise TypeError(f"format_kaxpr expects a KaxPR, got {type(kaxpr).__name__}")
    return "\n".join(_format_lines(kaxpr, 0))
