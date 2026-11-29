from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import reduce
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from kax.seam import Species, Term, join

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


def equation_label(op: str, val: Any) -> str:
    if op == "const":
        value = np.asarray(val, float)
        return f"const:{value.shape}:{value.tobytes()!r}"
    if op == "vmap":
        return f"vmap:{id(val)}"
    return op


def lift_equation(op: str, inputs: tuple[str, ...], val: Any, terms: dict[str, Term]) -> Term:
    head = Species(equation_label(op, val), (1,), (1,))
    if not inputs:
        return head
    operand = reduce(join, (terms[var] for var in inputs))
    return join(head, operand)


class Tape:
    def __init__(self) -> None:
        self.eqns: list[Eqn] = []
        self._counter = 0
        self._terms: dict[str, Term] = {}
        self._equations: dict[Term, Eqn] = {}

    def var(self) -> str:
        name = f"v{self._counter}"
        self._counter += 1
        return name

    def new_input(self) -> str:
        name = self.var()
        self._terms[name] = Species("input", (1,), (1,))
        return name

    def push(self, op: str, *inputs: str, val: Any = None) -> str:
        term = lift_equation(op, inputs, val, self._terms)
        twin = self._equations.get(term)
        if twin is not None and _same_equation(twin, op, inputs, val):
            return twin.out
        out = self.var()
        eqn = Eqn(op, inputs, out, val)
        self.eqns.append(eqn)
        self._terms[out] = term
        self._equations.setdefault(term, eqn)
        return out


def _same_equation(eqn: Eqn, op: str, inputs: tuple[str, ...], val: Any) -> bool:
    return (
        eqn.op == op
        and eqn.inputs == inputs
        and equation_label(eqn.op, eqn.val) == equation_label(op, val)
    )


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
    in_var = tape.new_input()
    out = fn(Tracer(in_var, tape))
    if not isinstance(out, Tracer):
        out = Tracer(tape.push("const", val=np.asarray(out, float)), tape)
    return KaxPR(in_var, tuple(tape.eqns), out.var)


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
