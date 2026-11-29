from collections.abc import Callable
from typing import Any

from kax._src.core import Tracer, trace
from kax._src.interpreter import make_callable


def iterate(step: Callable[[Tracer], Any], steps: int) -> Callable[[Any], Any]:
    if not isinstance(steps, int) or isinstance(steps, bool):
        raise TypeError(f"steps must be an int, got {type(steps).__name__}")
    if steps < 0:
        raise ValueError(f"steps must be non-negative, got {steps}")
    stepper = make_callable(trace(step))

    def run(state: Any) -> Any:
        for _ in range(steps):
            state = stepper(state)
        return state

    return run
