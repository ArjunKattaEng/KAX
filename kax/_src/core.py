from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Eqn:
    op: str
    inputs: tuple
    out: str
    val: object = None


@dataclass(frozen=True)
class KaxPR:
    in_var: str
    eqns: tuple
    out_var: str


class Tape:
    def __init__(self):
        self.eqns = []
        self._counter = 0

    def var(self):
        name = f"v{self._counter}"
        self._counter += 1
        return name

    def push(self, op, *inputs, val=None):
        out = self.var()
        self.eqns.append(Eqn(op, inputs, out, val))
        return out


def _transpose(a):
    return np.swapaxes(a, -1, -2) if np.ndim(a) >= 2 else a


PRIMITIVES = {
    "add": np.add,
    "sub": np.subtract,
    "mul": np.multiply,
    "div": np.divide,
    "neg": np.negative,
    "sum": np.sum,
    "sin": np.sin,
    "cos": np.cos,
    "sqrt": np.sqrt,
    "ones_like": np.ones_like,
    "zeros_like": np.zeros_like,
    "dot": np.dot,
    "matmul": np.matmul,
    "transpose": _transpose,
}


class Tracer:
    __array_ufunc__ = None

    def __init__(self, var, tape):
        self.var = var
        self.tape = tape

    def _lift(self, other):
        if isinstance(other, Tracer):
            return other
        return Tracer(self.tape.push("const", val=np.asarray(other, float)), self.tape)

    def _binary(self, op, other, reverse=False):
        other = self._lift(other)
        lhs, rhs = (other.var, self.var) if reverse else (self.var, other.var)
        return Tracer(self.tape.push(op, lhs, rhs), self.tape)

    def _unary(self, op):
        return Tracer(self.tape.push(op, self.var), self.tape)

    def __add__(self, other):
        return self._binary("add", other)

    def __radd__(self, other):
        return self._binary("add", other, reverse=True)

    def __sub__(self, other):
        return self._binary("sub", other)

    def __rsub__(self, other):
        return self._binary("sub", other, reverse=True)

    def __mul__(self, other):
        return self._binary("mul", other)

    def __rmul__(self, other):
        return self._binary("mul", other, reverse=True)

    def __truediv__(self, other):
        return self._binary("div", other)

    def __rtruediv__(self, other):
        return self._binary("div", other, reverse=True)

    def __matmul__(self, other):
        return self._binary("matmul", other)

    def __rmatmul__(self, other):
        return self._binary("matmul", other, reverse=True)

    def __neg__(self):
        return self._unary("neg")

    def __pow__(self, exponent):
        if not isinstance(exponent, int) or isinstance(exponent, bool) or exponent < 1:
            raise TypeError("tracers support integer powers of at least 1")
        result = self
        for _ in range(exponent - 1):
            result = result * self
        return result

    @property
    def T(self):
        return self._unary("transpose")

    def dot(self, other):
        return self._binary("dot", other)

    def sum(self):
        return self._unary("sum")

    def sin(self):
        return self._unary("sin")

    def cos(self):
        return self._unary("cos")

    def sqrt(self):
        return self._unary("sqrt")

    def ones_like(self):
        return self._unary("ones_like")

    def zeros_like(self):
        return self._unary("zeros_like")


def trace(fn):
    tape = Tape()
    in_var = tape.var()
    out = fn(Tracer(in_var, tape))
    if not isinstance(out, Tracer):
        out = Tracer(tape.push("const", val=np.asarray(out, float)), tape)
    return KaxPR(in_var, tuple(tape.eqns), out.var)


def _map_over_leading_axis(body, batch):
    batch = np.asarray(batch, float)
    if batch.ndim == 0 or batch.shape[0] == 0:
        raise ValueError("vmap requires a non-empty leading batch axis")
    return np.stack([eval_kaxpr(body, example) for example in batch])


def _apply(eqn, args):
    if eqn.op == "const":
        return eqn.val
    if eqn.op == "vmap":
        return _map_over_leading_axis(eqn.val, args[0])
    return PRIMITIVES[eqn.op](*args)


def eval_kaxpr(kaxpr, x):
    env = {kaxpr.in_var: np.asarray(x, float)}
    for eqn in kaxpr.eqns:
        env[eqn.out] = _apply(eqn, [env[v] for v in eqn.inputs])
    return env[kaxpr.out_var]


def inline_kaxpr(kaxpr, x_tracer):
    tape = x_tracer.tape
    env = {kaxpr.in_var: x_tracer}
    for eqn in kaxpr.eqns:
        if eqn.op == "const":
            env[eqn.out] = Tracer(tape.push("const", val=eqn.val), tape)
        else:
            in_vars = [env[v].var for v in eqn.inputs]
            env[eqn.out] = Tracer(tape.push(eqn.op, *in_vars, val=eqn.val), tape)
    return env


def make_callable(kaxpr):
    def call(x):
        if isinstance(x, Tracer):
            return inline_kaxpr(kaxpr, x)[kaxpr.out_var]
        return eval_kaxpr(kaxpr, x)

    return call
