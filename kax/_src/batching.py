from collections.abc import Callable
from typing import Any

import numpy as np

from kax._src.core import Eqn, KaxPR, Tracer, trace
from kax._src.interpreter import make_callable


def vmap_kaxpr(kaxpr: KaxPR) -> KaxPR:
    return KaxPR("b0", (Eqn("vmap", ("b0",), "b1", kaxpr),), "b1")


def vmap(fn: Callable[[Any], Any], in_axis: int = 0) -> Callable[[Any], Any]:
    if not isinstance(in_axis, int) or isinstance(in_axis, bool):
        raise TypeError(f"in_axis must be an int, got {type(in_axis).__name__}")
    batched = make_callable(vmap_kaxpr(trace(fn)))
    if in_axis == 0:
        return batched

    def call(x: Any) -> Any:
        if isinstance(x, Tracer):
            raise TypeError("in_axis other than 0 requires concrete arrays, not tracers")
        return batched(np.moveaxis(np.asarray(x, float), in_axis, 0))

    return call
