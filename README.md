# KAX

KAX is a small NumPy-based engine for geometric autodiff. Programs are traced
into an immutable SSA intermediate representation, and the transformations
(reverse mode, batching, optimization) are IR-to-IR, so they compose freely.

## Install

```bash
pip install .            # from a checkout
pip install ".[test]"    # with pytest for development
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

Batch the same gradient over a leading axis:

```python
batch = np.array([[1.0, 0.0, 0.0], [0.0, 0.6, 0.8]])
kax.vmap(grad)(batch)             # shape (2, 3)
```

Inspect and optimize the traced program:

```python
ir = kax.trace(loss)
optimized = kax.optimize_kaxpr(kax.grad_kaxpr(ir, manifold="sphere"))
kax.eval_kaxpr(optimized, np.array([1.0, 0.0, 0.0]))
```

## What is included

| Area | Public names | Notes |
| --- | --- | --- |
| Tracing and IR | `trace`, `eval_kaxpr`, `KaxPR` | Immutable `Eqn` and `KaxPR` records |
| Reverse mode | `grad_kaxpr`, `riemannian_grad` | Gradients are projected onto the tangent space |
| Batching | `vmap`, `vmap_kaxpr` | Lowers to a single `vmap` primitive |
| Manifolds | `project_tangent`, `retract` | `euclidean`, `sphere`, `so3`, `hyperbolic` |
| Optimizer | `optimize_kaxpr` | Common subexpression elimination and dead-code removal |

Manifolds:

- `euclidean`: identity projection and additive retraction.
- `sphere`: projection onto the tangent space at a unit vector, normalizing retraction.
- `so3`: tangent space of 3x3 rotation matrices, polar retraction.
- `hyperbolic`: Poincare ball model, conformal rescaling and Mobius exponential retraction.

## Experimental

`kax.experimental.seam` implements Causal Seam Algebra: immutable terms with a
confluent normal form (`nf`), structural weight, capacity decoration and dual
mass. `kax.experimental.dynamics` builds on it with canonical multisets,
binding affinity, seam formation and catalytic cleavage. The optimizer uses
seam normal forms as the hash key for common subexpressions.

## Known limits in 0.1

- `vmap` maps over the leading axis one example at a time. It is correct but
  not yet vectorized.
- Reverse mode through `vmap` raises `NotImplementedError`.
- The `matmul` and `transpose` VJPs assume 2-D operands.
- Evaluation is float64 NumPy only.

## Development

```bash
pip install -e ".[test]"
pytest
```

Each test module also runs standalone, for example `python3 -m tests.test_vmap`.

## License

MIT. See [LICENSE](LICENSE).
