from functools import reduce
from typing import Any

import numpy as np

from kax._src.core import Eqn, KaxPR
from kax.experimental.seam import Species, Term, join, nf


def _label(eqn: Eqn) -> str:
    if eqn.op == "const":
        value = np.asarray(eqn.val, float)
        return f"const:{value.shape}:{value.tobytes()!r}"
    if eqn.op == "vmap":
        return f"vmap:{id(eqn.val)}"
    return eqn.op


def lift_terms(kaxpr: KaxPR) -> dict[str, Term]:
    terms: dict[str, Term] = {kaxpr.in_var: Species("input", (1,), (1,))}
    for eqn in kaxpr.eqns:
        head = Species(_label(eqn), (1,), (1,))
        if eqn.inputs:
            operand = reduce(join, (terms[var] for var in eqn.inputs))
            terms[eqn.out] = join(head, operand)
        else:
            terms[eqn.out] = head
    return terms


def _same_computation(first: Eqn, second: Eqn) -> bool:
    return (
        first.op == second.op
        and first.inputs == second.inputs
        and _label(first) == _label(second)
    )


def _eliminate_dead(kaxpr: KaxPR) -> KaxPR:
    live = {kaxpr.out_var}
    kept: list[Eqn] = []
    for eqn in reversed(kaxpr.eqns):
        if eqn.out in live:
            kept.append(eqn)
            live.update(eqn.inputs)
    return KaxPR(kaxpr.in_var, tuple(reversed(kept)), kaxpr.out_var)


def optimize_kaxpr(kaxpr: KaxPR) -> KaxPR:
    if not isinstance(kaxpr, KaxPR):
        raise TypeError(f"optimize_kaxpr expects a KaxPR, got {type(kaxpr).__name__}")
    terms = lift_terms(kaxpr)
    canonical: dict[str, str] = {kaxpr.in_var: kaxpr.in_var}
    first_by_term: dict[Any, Eqn] = {}
    eqns: list[Eqn] = []
    for eqn in kaxpr.eqns:
        renamed = Eqn(
            eqn.op,
            tuple(canonical[var] for var in eqn.inputs),
            eqn.out,
            eqn.val,
        )
        key = nf(terms[eqn.out])
        twin = first_by_term.get(key)
        if twin is not None and _same_computation(twin, renamed):
            canonical[eqn.out] = twin.out
            continue
        canonical[eqn.out] = eqn.out
        if twin is None:
            first_by_term[key] = renamed
        eqns.append(renamed)
    optimized = KaxPR(kaxpr.in_var, tuple(eqns), canonical[kaxpr.out_var])
    return _eliminate_dead(optimized)
