import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from itertools import product

from kax.experimental.seam import Capacity, Join, Kappa, Term, nf, v_in, v_out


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


def phase1_seam_formation(
    multiset: Mapping[Term, int],
    weights: Sequence[float],
    gamma: float = 0.0,
    tau_bind: int = 1,
    theta: float = 0.0,
) -> tuple[Counter, float]:
    state = nf_multiset(multiset)
    if not state:
        raise ValueError("phase 1 requires a non-empty state")
    support = list(state)
    seams = [
        nf(Join(donor, acceptor))
        for donor, acceptor in product(support, repeat=2)
        if binding_gain(donor, acceptor, weights, gamma, tau_bind) > theta
    ]
    active_pairs = sum(
        state[donor] * state[acceptor]
        for donor, acceptor in product(support, repeat=2)
        if binding_gain(donor, acceptor, weights, gamma, tau_bind) > theta
    )
    total = sum(state.values())
    inertness = 1.0 - active_pairs / total**2
    return nf_multiset(state + Counter(seams)), inertness


def phase2_catalytic_cleavage(
    knot: Term,
    reagent: Term,
    weights: Sequence[float],
    gamma: float = 0.0,
    tau_bind: int = 1,
    theta_cleave: float = 0.0,
) -> tuple[Term, Term] | None:
    if theta_cleave < 0:
        raise ValueError(f"theta_cleave must be non-negative, got {theta_cleave}")
    match knot:
        case Kappa(1, Join(left, right)):
            pass
        case _:
            raise ValueError("knot must be a single-copy Kappa over a Join")
    base = affinity(left, right, weights, gamma)
    margin_left = affinity(left, reagent, weights, gamma) - base
    margin_right = affinity(reagent, right, weights, gamma) - base
    if (
        can_bind(left, reagent, tau_bind)
        and margin_left >= margin_right
        and margin_left > theta_cleave
    ):
        return nf(Join(left, reagent)), right
    if (
        can_bind(reagent, right, tau_bind)
        and margin_right > margin_left
        and margin_right > theta_cleave
    ):
        return nf(Join(reagent, right)), left
    return None
