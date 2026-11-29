# Changelog

## Unreleased

- Immutable SSA IR with `trace`, `eval_kaxpr`, `KaxPR` and `format_kaxpr`.
- Reverse mode: `grad`, `grad_kaxpr` and `riemannian_grad`, composable with
  itself for higher-order derivatives.
- Primitives: `+ - * /`, integer powers, `neg`, `sum`, `sin`, `cos`, `exp`,
  `log`, `tanh`, `sqrt`, `dot`, `matmul`, `transpose`.
- Tangent projections and retractions for `euclidean`, `sphere`, `so3` and
  `hyperbolic` (Poincare ball), with domain and shape validation.
- Batching: `vmap` and `vmap_kaxpr`, lowered to a single `vmap` primitive,
  with `in_axis` for concrete arrays.
- `optimize_kaxpr`: common subexpression elimination keyed by seam normal
  forms, plus dead-code removal.
- Experimental: Causal Seam Algebra (`kax.experimental.seam`) and seam
  dynamics (`kax.experimental.dynamics`).
- Runnable examples in `examples/`, covered by the test suite.
- Style rules enforced by `tests/test_style.py`.
