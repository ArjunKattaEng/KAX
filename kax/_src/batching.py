from collections.abc import Callable
from typing import Any

from kax._src.core import Eqn, KaxPR, make_callable, trace


def vmap_kaxpr(kaxpr: KaxPR) -> KaxPR:
    return KaxPR("b0", (Eqn("vmap", ("b0",), "b1", kaxpr),), "b1")


def vmap(fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
    return make_callable(vmap_kaxpr(trace(fn)))
