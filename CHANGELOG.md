# Changelog

## Unreleased

Pre-release development of the first usable version.

- Immutable SSA IR with `trace`, `eval_kaxpr` and `KaxPR`.
- IR-to-IR reverse mode: `grad_kaxpr` and `riemannian_grad`, composable with itself for higher-order derivatives.
- Tangent projections and retractions for `euclidean`, `sphere`, `so3` and `hyperbolic` (Poincare ball).
- `matmul`, `transpose`, `div` and `sqrt` primitives.
- Batching via `vmap` and `vmap_kaxpr`, lowered to a single `vmap` primitive.
- `optimize_kaxpr`: common subexpression elimination keyed by seam normal forms, plus dead-code removal.
- Experimental: Causal Seam Algebra (`kax.experimental.seam`) and seam dynamics (`kax.experimental.dynamics`).
