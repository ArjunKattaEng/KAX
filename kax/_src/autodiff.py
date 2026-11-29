from kax._src.core import inline_kaxpr, make_callable, trace
from kax._src.manifolds import MANIFOLDS, project_tangent


VJP_RULES = {
    "add": lambda g, a, b: (g, g),
    "sub": lambda g, a, b: (g, -g),
    "mul": lambda g, a, b: (g * b, g * a),
    "div": lambda g, a, b: (g / b, -g * a / (b * b)),
    "neg": lambda g, a: (-g,),
    "sum": lambda g, a: (g * a.ones_like(),),
    "sin": lambda g, a: (g * a.cos(),),
    "cos": lambda g, a: (-g * a.sin(),),
    "sqrt": lambda g, a: (g / (2.0 * a.sqrt()),),
    "ones_like": lambda g, a: (a.zeros_like(),),
    "zeros_like": lambda g, a: (a.zeros_like(),),
    "dot": lambda g, a, b: (g * b, g * a),
    "matmul": lambda g, a, b: (g @ b.T, a.T @ g),
    "transpose": lambda g, a: (g.T,),
}

def grad_kaxpr(kaxpr, manifold="euclidean"):
    if manifold not in MANIFOLDS:
        raise ValueError(f"Unknown manifold: {manifold}")

    def grad_program(x_tracer):
        env = inline_kaxpr(kaxpr, x_tracer)
        grads = {kaxpr.out_var: x_tracer._lift(1.0)}

        for eqn in reversed(kaxpr.eqns):
            if eqn.op == "const" or eqn.out not in grads:
                continue
            if eqn.op not in VJP_RULES:
                raise NotImplementedError(f"no VJP rule for primitive {eqn.op!r}")
            g = grads[eqn.out]
            args = [env[v] for v in eqn.inputs]
            for var, d_in in zip(eqn.inputs, VJP_RULES[eqn.op](g, *args)):
                grads[var] = grads[var] + d_in if var in grads else d_in

        euc_grad = grads.get(kaxpr.in_var, x_tracer.zeros_like())
        return project_tangent(manifold, x_tracer, euc_grad)

    return trace(grad_program)


def riemannian_grad(fn, manifold="sphere"):
    fwd_ir = trace(fn)
    return make_callable(grad_kaxpr(fwd_ir, manifold=manifold))
