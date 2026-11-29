__version__ = "0.1.0"

from kax._src.autodiff import grad_kaxpr, riemannian_grad
from kax._src.batching import vmap, vmap_kaxpr
from kax._src.core import KaxPR, eval_kaxpr, trace
from kax._src.manifolds import project_tangent, retract
from kax._src.optimize import optimize_kaxpr

__all__ = [
    "__version__",
    "KaxPR",
    "eval_kaxpr",
    "grad_kaxpr",
    "optimize_kaxpr",
    "project_tangent",
    "retract",
    "riemannian_grad",
    "trace",
    "vmap",
    "vmap_kaxpr",
]
