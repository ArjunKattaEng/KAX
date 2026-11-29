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
    ones_like = lambda self: self._unop("ones_like")
    zeros_like = lambda self: self._unop("zeros_like")
    dot = lambda self, other: self._binop("dot", other)


PRIMITIVES = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "neg": lambda a: -a,
    "sum": np.sum,
    "sin": np.sin,
    "cos": np.cos,
    "ones_like": np.ones_like,
    "zeros_like": np.zeros_like,
    "dot": np.dot,
}

VJP_RULES = {
    "add": lambda g, a, b: (g, g),
    "sub": lambda g, a, b: (g, -g),
    "mul": lambda g, a, b: (g * b, g * a),
    "neg": lambda g, a: (-g,),
    "sum": lambda g, a: (g * a.ones_like(),),
    "sin": lambda g, a: (g * a.cos(),),
    "cos": lambda g, a: (-g * a.sin(),),
    "ones_like": lambda g, a: (a.zeros_like(),),
    "zeros_like": lambda g, a: (a.zeros_like(),),
    "dot": lambda g, a, b: (g * b, g * a),
}

MANIFOLDS = {
    "euclidean": lambda x, v: v,
    "sphere": lambda x, v: v - v.dot(x) * x,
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
    return env[kaxpr.out_var]


def inline_kaxpr(kaxpr, x_tracer):
    tape = x_tracer.tape
    env = {kaxpr.in_var: x_tracer}
    for eqn in kaxpr.eqns:
        if eqn.op == "const":
            env[eqn.out] = Tracer(tape.push("const", val=eqn.val), tape)
        else:
            in_vars = [env[v].var for v in eqn.inputs]
            env[eqn.out] = Tracer(tape.push(eqn.op, *in_vars), tape)
    return env


def grad_kaxpr(kaxpr, manifold="euclidean"):
    if manifold not in MANIFOLDS:
        raise ValueError(f"Unknown manifold: {manifold}")

    def grad_program(x_tracer):
        env = inline_kaxpr(kaxpr, x_tracer)
        grads = {kaxpr.out_var: x_tracer._lift(1.0)}

        for eqn in reversed(kaxpr.eqns):
            if eqn.op == "const" or eqn.out not in grads:
                continue
            g = grads[eqn.out]
            args = [env[v] for v in eqn.inputs]
            for var, d_in in zip(eqn.inputs, VJP_RULES[eqn.op](g, *args)):
                grads[var] = grads[var] + d_in if var in grads else d_in

        euc_grad = grads.get(kaxpr.in_var, x_tracer.zeros_like())
        return MANIFOLDS[manifold](x_tracer, euc_grad)

    return trace(grad_program)


def riemannian_grad(fn, manifold="sphere"):
    fwd_ir = trace(fn)
    bwd_ir = grad_kaxpr(fwd_ir, manifold=manifold)

    def wrapped(x):
        if isinstance(x, Tracer):
            return inline_kaxpr(bwd_ir, x)[bwd_ir.out_var]
        return eval_kaxpr(bwd_ir, x)

    return wrapped
