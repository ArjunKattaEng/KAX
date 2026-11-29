from collections.abc import Callable
from typing import Any

from kax._src.core import KaxPR, Tracer, inline_kaxpr, trace
from kax._src.interpreter import make_callable
from kax._src.manifolds import MANIFOLDS, project_tangent


def _vjp_add(g: Tracer, a: Tracer, b: Tracer) -> tuple[Tracer, ...]:
    return g, g


def _vjp_sub(g: Tracer, a: Tracer, b: Tracer) -> tuple[Tracer, ...]:
    return g, -g


def _vjp_mul(g: Tracer, a: Tracer, b: Tracer) -> tuple[Tracer, ...]:
    return g * b, g * a


def _vjp_div(g: Tracer, a: Tracer, b: Tracer) -> tuple[Tracer, ...]:
    return g / b, -g * a / (b * b)


def _vjp_neg(g: Tracer, a: Tracer) -> tuple[Tracer, ...]:
    return (-g,)


def _vjp_sum(g: Tracer, a: Tracer) -> tuple[Tracer, ...]:
    return (g * a.ones_like(),)


def _vjp_sin(g: Tracer, a: Tracer) -> tuple[Tracer, ...]:
    return (g * a.cos(),)


def _vjp_cos(g: Tracer, a: Tracer) -> tuple[Tracer, ...]:
    return (-g * a.sin(),)


def _vjp_sqrt(g: Tracer, a: Tracer) -> tuple[Tracer, ...]:
    return (g / (2.0 * a.sqrt()),)


def _vjp_exp(g: Tracer, a: Tracer) -> tuple[Tracer, ...]:
    return (g * a.exp(),)


def _vjp_log(g: Tracer, a: Tracer) -> tuple[Tracer, ...]:
    return (g / a,)


def _vjp_tanh(g: Tracer, a: Tracer) -> tuple[Tracer, ...]:
    return (g * (1.0 - a.tanh() * a.tanh()),)


def _vjp_zero(g: Tracer, a: Tracer) -> tuple[Tracer, ...]:
    return (a.zeros_like(),)


def _vjp_dot(g: Tracer, a: Tracer, b: Tracer) -> tuple[Tracer, ...]:
    return g * b, g * a


def _vjp_matmul(g: Tracer, a: Tracer, b: Tracer) -> tuple[Tracer, ...]:
    return g @ b.T, a.T @ g


def _vjp_transpose(g: Tracer, a: Tracer) -> tuple[Tracer, ...]:
    return (g.T,)


VJP_RULES: dict[str, Callable[..., tuple[Tracer, ...]]] = {
    "add": _vjp_add,
    "sub": _vjp_sub,
    "mul": _vjp_mul,
    "div": _vjp_div,
    "neg": _vjp_neg,
    "sum": _vjp_sum,
    "sin": _vjp_sin,
    "cos": _vjp_cos,
    "sqrt": _vjp_sqrt,
    "tanh": _vjp_tanh,
    "log": _vjp_log,
    "exp": _vjp_exp,
    "ones_like": _vjp_zero,
    "zeros_like": _vjp_zero,
    "dot": _vjp_dot,
    "matmul": _vjp_matmul,
    "transpose": _vjp_transpose,
}


def grad_kaxpr(kaxpr: KaxPR, manifold: str = "euclidean") -> KaxPR:
    if manifold not in MANIFOLDS:
        raise ValueError(f"Unknown manifold: {manifold}")

    def grad_program(x_tracer: Tracer) -> Tracer:
        env = inline_kaxpr(kaxpr, x_tracer)
        grads: dict[str, Any] = {kaxpr.out_var: x_tracer._lift(1.0)}

        for eqn in reversed(kaxpr.eqns):
            if eqn.op == "const" or eqn.out not in grads:
                continue
            if eqn.op not in VJP_RULES:
                raise NotImplementedError(f"no VJP rule for primitive {eqn.op!r}")
            cotangent = grads[eqn.out]
            args = [env[v] for v in eqn.inputs]
            for var, d_in in zip(eqn.inputs, VJP_RULES[eqn.op](cotangent, *args)):
                grads[var] = grads[var] + d_in if var in grads else d_in

        euc_grad = grads.get(kaxpr.in_var, x_tracer.zeros_like())
        return project_tangent(manifold, x_tracer, euc_grad)

    return trace(grad_program)


def riemannian_grad(
    fn: Callable[[Tracer], Any],
    manifold: str = "sphere",
) -> Callable[[Any], Any]:
    fwd_ir = trace(fn)
    return make_callable(grad_kaxpr(fwd_ir, manifold=manifold))


def grad(fn: Callable[[Tracer], Any]) -> Callable[[Any], Any]:
    return riemannian_grad(fn, manifold="euclidean")
