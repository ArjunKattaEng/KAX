from collections import Counter, defaultdict
from collections.abc import Mapping

from kax.seam import Kappa, Term, nf


def nf_multiset(multiset: Mapping[Term, int]) -> Counter:
    normalized = Counter()
    knot_totals: defaultdict = defaultdict(int)
    for term, count in multiset.items():
        if not isinstance(count, int) or isinstance(count, bool):
            raise TypeError(f"multiplicity must be an int, got {type(count).__name__}")
        if count < 0:
            raise ValueError(f"multiplicity must be non-negative, got {count}")
        if count == 0:
            continue
        reduced = nf(term)
        if isinstance(reduced, Kappa):
            knot_totals[reduced.body] += reduced.k * count
        else:
            normalized[reduced] += count
    for core, total in knot_totals.items():
        normalized[Kappa(total, core)] += 1
    return normalized
