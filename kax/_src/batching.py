from kax._src.core import Eqn, KaxPR, make_callable, trace


def vmap_kaxpr(kaxpr):
    return KaxPR("b0", (Eqn("vmap", ("b0",), "b1", kaxpr),), "b1")


def vmap(fn):
    return make_callable(vmap_kaxpr(trace(fn)))
