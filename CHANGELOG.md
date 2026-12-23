# Changelog

## Unreleased

- Immutable SSA IR with trace, eval_kaxpr, KaxPR and format_kaxpr.
- Reverse mode: `grad`, `grad_kaxpr` and `riemannian_grad`, composable with
  itself for higher-order derivatives.
- Primitives: `+ - * /`, integer powers, `neg`, `sum`, `sin`, `cos`, `exp`,
  `log`, `tanh`, `sqrt`, `dot`, `matmul`, `transpose`.
- Tangent projections and retractions for `euclidean`, `sphere`, `so3` and
  `hyperbolic` (Poincare ball), with domain and shape validation.
- Batching: `vmap` and `vmap_kaxpr`, lowered to a single `vmap` primitive and
  evaluated by a vectorized batched interpreter, with `in_axis` for concrete arrays.
- `iterate`: unrolled time-stepping that stays differentiable.
- `kax.topology`: simplicial complexes with closure checks, oriented boundary
  operators, Betti numbers over GF(2) and the rationals, and Hodge Laplacians.
- `optimize_kaxpr`: common subexpression elimination keyed by seam normal
  forms, plus dead-code removal.
- Causal Seam Algebra (`kax.seam`) and seam dynamics (`kax.dynamics`) as core
  modules, with hash-consed terms.
- Runnable examples in `examples/`, covered by the test suite.
- Style rules enforced by `tests/test_style.py`.


TODO:
- Add optimizations to the library
- 
