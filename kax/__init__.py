__version__ = "0.0.2"

from kax._src.autodiff import grad, grad_kaxpr, riemannian_grad
from kax._src.batching import vmap, vmap_kaxpr
from kax._src.unroll import iterate
from kax._src.core import KaxPR, format_kaxpr, trace
from kax._src.interpreter import eval_kaxpr
from kax._src.manifolds import project_tangent, retract
from kax._src.optimize import optimize_kaxpr

__all__ = [
    "__version__",
    "KaxPR",
    "eval_kaxpr",
    "format_kaxpr",
    "grad",
    "grad_kaxpr",
    "iterate",
    "optimize_kaxpr",
    "project_tangent",
    "retract",
    "riemannian_grad",
    "trace",
    "vmap",
    "vmap_kaxpr",
]
