import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence

from kax.seam import Capacity, Kappa, Term, nf, v_in, v_out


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


def _positive_weights(weights: Sequence[float]) -> tuple[float, ...]:
    weights = tuple(weights)
    for weight in weights:
        if weight <= 0:
            raise ValueError(f"weights must be positive, got {weight}")
    return weights


def _overlap(first: Capacity, second: Capacity) -> Capacity:
    return tuple(min(a, b) for a, b in zip(first, second, strict=True))


def affinity(
    donor: Term,
    acceptor: Term,
    weights: Sequence[float],
    gamma: float = 0.0,
) -> float:
    if gamma < 0:
        raise ValueError(f"gamma must be non-negative, got {gamma}")
    weights = _positive_weights(weights)
    overlap = _overlap(v_out(donor), v_in(acceptor))
    raw = sum(w * c for w, c in zip(weights, overlap, strict=True))
    self_inhibition = gamma if donor == acceptor else 0.0
    return raw - self_inhibition


def can_bind(donor: Term, acceptor: Term, tau_bind: int = 1) -> bool:
    if not isinstance(tau_bind, int) or isinstance(tau_bind, bool):
        raise TypeError(f"tau_bind must be an int, got {type(tau_bind).__name__}")
    if tau_bind < 1:
        raise ValueError(f"tau_bind must be at least 1, got {tau_bind}")
    return sum(_overlap(v_out(donor), v_in(acceptor))) >= tau_bind


def binding_gain(
    donor: Term,
    acceptor: Term,
    weights: Sequence[float],
    gamma: float = 0.0,
    tau_bind: int = 1,
) -> float:
    if not can_bind(donor, acceptor, tau_bind):
        return -math.inf
    return affinity(donor, acceptor, weights, gamma)
