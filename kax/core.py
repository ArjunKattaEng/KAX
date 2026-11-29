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
        self._id = 0

    def var(self):
        name = f"v{self._id}"
        self._id += 1
        return name

    def push(self, op, *inputs, val=None):
        out = self.var()
        self.eqns.append(Eqn(op, inputs, out, val))
        return out


class Tracer:
    def __init__(self, var, tape):
        self.var = var
        self.tape = tape

    def _lift(self, other):
        if isinstance(other, Tracer):
            return other
        return Tracer(self.tape.push("const", val=np.asarray(other, float)), self.tape)

    def _binop(self, op, other, reverse=False):
        other = self._lift(other)
        lhs, rhs = (other.var, self.var) if reverse else (self.var, other.var)
        return Tracer(self.tape.push(op, lhs, rhs), self.tape)

    def _unop(self, op):
        return Tracer(self.tape.push(op, self.var), self.tape)

    __add__ = lambda self, other: self._binop("add", other)
    __radd__ = lambda self, other: self._binop("add", other, reverse=True)
    __sub__ = lambda self, other: self._binop("sub", other)
    __rsub__ = lambda self, other: self._binop("sub", other, reverse=True)
    __mul__ = lambda self, other: self._binop("mul", other)
    __rmul__ = lambda self, other: self._binop("mul", other, reverse=True)
    __neg__ = lambda self: self._unop("neg")
    sum = lambda self: self._unop("sum")
    sin = lambda self: self._unop("sin")
    cos = lambda self: self._unop("cos")


PRIMITIVES = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "neg": lambda a: -a,
    "sum": np.sum,
    "sin": np.sin,
    "cos": np.cos,
}

VJP_RULES = {
    "add": lambda g, a, b: (g, g),
    "sub": lambda g, a, b: (g, -g),
    "mul": lambda g, a, b: (g * b, g * a),
    "neg": lambda g, a: (-g,),
    "sum": lambda g, a: (g * np.ones_like(a),),
    "sin": lambda g, a: (g * np.cos(a),),
    "cos": lambda g, a: (-g * np.sin(a),),
}

MANIFOLDS = {
    "euclidean": lambda x, v: v,
    "sphere": lambda x, v: v - np.dot(v, x) * x,
    "hyperbolic": lambda x, v: v + (-x * v + np.dot(x[1:], v[1:])) * x,
}


def trace(fn):
    tape = Tape()
    in_var = tape.var()
    out = fn(Tracer(in_var, tape))
    if not isinstance(out, Tracer):
        out = Tracer(tape.push("const", val=np.asarray(out, float)), tape)
    return KaxPR(in_var, tuple(tape.eqns), out.var)


def eval_kaxpr(kaxpr, x):
    env = {kaxpr.in_var: np.asarray(x, float)}
    for eqn in kaxpr.eqns:
        if eqn.op == "const":
            env[eqn.out] = eqn.val
        else:
            args = [env[v] for v in eqn.inputs]
            env[eqn.out] = PRIMITIVES[eqn.op](*args)
    return env[kaxpr.out_var], env


def riemannian_grad(fn, manifold="sphere"):
    if manifold not in MANIFOLDS:
        raise ValueError(f"Unknown manifold: {manifold}")

    kaxpr = trace(fn)
    project = MANIFOLDS[manifold]

    def grad_fn(x):
        x = np.asarray(x, float)
        _, env = eval_kaxpr(kaxpr, x)

        grads = {kaxpr.out_var: 1.0}
        for eqn in reversed(kaxpr.eqns):
            if eqn.op == "const" or eqn.out not in grads:
                continue
            g = grads[eqn.out]
            args = [env[v] for v in eqn.inputs]
            for var, d_in in zip(eqn.inputs, VJP_RULES[eqn.op](g, *args)):
                grads[var] = grads.get(var, 0.0) + d_in

        euc_grad = grads.get(kaxpr.in_var, np.zeros_like(x))
        return project(x, euc_grad)

    return grad_fn