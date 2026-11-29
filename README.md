# KAX

KAX is a small NumPy-based engine for geometric autodiff. Programs are traced
into an immutable SSA intermediate representation, and the transformations
(reverse mode, batching, optimization) are IR-to-IR, so they compose freely.

## Install

```bash
pip install .            # from a checkout
pip install ".[dev]"     # with pytest and pyflakes for development
```

Requires Python 3.10+ and NumPy 1.24+.

## Quick start

Riemannian gradient on the unit sphere:

```python
import numpy as np
import kax

target = np.array([0.0, 0.0, 1.0])

def loss(x):
    diff = x - target
    return (diff * diff).sum()

grad = kax.riemannian_grad(loss, manifold="sphere")
grad(np.array([1.0, 0.0, 0.0]))   # array([ 0.,  0., -2.])
```

Plain Euclidean gradients use `kax.grad`:

```python
kax.grad(lambda x: (x ** 3).sum())(np.array([1.0, 2.0]))   # array([ 3., 12.])
```

Batch the same gradient over a leading axis (or another axis with `in_axis`):

```python
batch = np.array([[1.0, 0.0, 0.0], [0.0, 0.6, 0.8]])
kax.vmap(grad)(batch)             # shape (2, 3)
```

Inspect and optimize the traced program:

```python
ir = kax.trace(loss)
print(kax.format_kaxpr(kax.grad_kaxpr(ir, manifold="sphere")))
optimized = kax.optimize_kaxpr(kax.grad_kaxpr(ir, manifold="sphere"))
kax.eval_kaxpr(optimized, np.array([1.0, 0.0, 0.0]))
```

Runnable versions of these, plus an SO(3) fitting example, live in
[`examples/`](examples).

## What is included

| Area | Public names | Notes |
| --- | --- | --- |
| Tracing and IR | `trace`, `eval_kaxpr`, `format_kaxpr`, `KaxPR` | Immutable `Eqn` and `KaxPR` records |
| Reverse mode | `grad`, `riemannian_grad`, `grad_kaxpr` | Gradients are projected onto the tangent space |
| Batching | `vmap`, `vmap_kaxpr` | Lowers to a single `vmap` primitive |
| Manifolds | `project_tangent`, `retract` | `euclidean`, `sphere`, `so3`, `hyperbolic` |
| Optimizer | `optimize_kaxpr` | Common subexpression elimination and dead-code removal |
| Dynamics | `iterate` | Unrolled time-stepping, differentiable end to end |
| Topology | `kax.topology` | Simplicial complexes, Betti numbers over GF(2) and Q, Hodge Laplacian |

Primitives available inside traced functions: `+ - * /`, `**` with integer
exponents, `neg`, `sum`, `sin`, `cos`, `exp`, `log`, `tanh`, `sqrt`, `dot`,
`@` (matmul) and `.T`.

Manifolds:

- `euclidean`: identity projection and additive retraction.
- `sphere`: projection onto the tangent space at a unit vector, normalizing retraction.
- `so3`: tangent space of 3x3 rotation matrices, polar retraction.
- `hyperbolic`: Poincare ball model, conformal rescaling and Mobius exponential retraction.

Functions passed to `grad`, `riemannian_grad` and `vmap` must return a scalar
for gradients to be meaningful.

## Seam algebra and dynamics

Seam terms are hash-consed DAGs with cached digests, so normal forms and
mass computations stay linear in the size of the shared structure. The tracer
value-numbers every equation with its seam key, so repeated subexpressions are
merged while a program is built.

`kax.seam` implements Causal Seam Algebra: immutable terms with a
confluent normal form (`nf`), structural weight, capacity decoration and dual
mass. `kax.dynamics` builds on it with canonical multisets,
binding affinity, seam formation and catalytic cleavage. The optimizer uses
seam normal forms as the hash key for common subexpressions.

## Known limits

- `iterate` unrolls the loop at trace time, so program size grows with the
  number of steps. A loop primitive with reverse-mode support is planned.
- The IR is not yet shape-typed; shape errors surface at evaluation time.
- `in_axis` other than 0 works only on concrete arrays, not inside another
  traced function.
- Reverse mode through `vmap` raises `NotImplementedError`.
- The `matmul` and `transpose` VJPs assume 2-D operands.
- Evaluation is float64 NumPy only.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for the project rules and the checks to
run before each commit.

```bash
pip install -e ".[dev]"
python -m pyflakes kax/__init__.py kax/_src kax/seam.py kax/dynamics.py tests examples
pytest
```

## License

MIT. See [LICENSE](LICENSE).
