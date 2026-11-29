import math
from collections import Counter

from kax.experimental.dynamics import (
    affinity,
    binding_gain,
    can_bind,
    nf_multiset,
    phase1_seam_formation,
    phase2_catalytic_cleavage,
)
from kax.experimental.seam import Join, Kappa, Species, m_inv

A = Species("a", (1, 0), (0, 1))
B = Species("b", (0, 1), (1, 0))
U = Join(A, B)


def multiset_inv_mass(multiset):
    total = Counter()
    for term, count in multiset.items():
        for species, n in m_inv(term).items():
            total[species] += n * count
    return total


def test_nf_multiset_collapses_kappas_on_same_core():
    result = nf_multiset(Counter({Kappa(1, U): 1, Kappa(2, U): 1}))
    assert result == Counter({Kappa(3, U): 1})


def test_nf_multiset_folds_multiplicity_into_knot_count():
    result = nf_multiset(Counter({Kappa(1, U): 2}))
    assert result == Counter({Kappa(2, U): 1})


def test_nf_multiset_keeps_distinct_cores_apart():
    other = Join(B, A)
    result = nf_multiset(Counter({Kappa(1, U): 1, Kappa(1, other): 1}))
    assert result == Counter({Kappa(1, U): 1, Kappa(1, other): 1})


def test_nf_multiset_normalizes_self_pairing():
    result = nf_multiset(Counter({Join(U, U): 1, A: 2}))
    assert result == Counter({Kappa(2, U): 1, A: 2})


def test_nf_multiset_preserves_inverse_mass():
    original = Counter({Kappa(1, U): 2, Join(U, U): 1, B: 3})
    assert multiset_inv_mass(nf_multiset(original)) == multiset_inv_mass(original)


def test_nf_multiset_rejects_negative_multiplicity():
    try:
        nf_multiset(Counter({A: -1}))
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_affinity_counts_donor_outflow_against_acceptor_inflow():
    assert affinity(A, B, (1.0, 1.0)) == 1.0
    assert affinity(B, A, (2.0, 3.0)) == 2.0


def test_affinity_applies_self_inhibition_only_on_identity():
    assert affinity(A, A, (1.0, 1.0), gamma=0.5) == -0.5
    assert affinity(A, B, (1.0, 1.0), gamma=0.5) == 1.0


def test_affinity_rejects_invalid_parameters():
    for bad_weights in [(0.0, 1.0), (-1.0, 1.0)]:
        try:
            affinity(A, B, bad_weights)
        except ValueError:
            continue
        raise AssertionError("expected ValueError for weights")
    try:
        affinity(A, B, (1.0, 1.0), gamma=-0.1)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for gamma")


def test_can_bind_respects_threshold():
    assert can_bind(A, B, tau_bind=1)
    assert not can_bind(A, B, tau_bind=2)
    assert not can_bind(A, A, tau_bind=1)


def test_binding_gain_is_negative_infinity_without_binding():
    assert binding_gain(A, A, (1.0, 1.0)) == -math.inf
    assert binding_gain(A, B, (1.0, 1.0)) == 1.0


def test_phase1_forms_seams_between_binding_pairs():
    state = Counter({A: 1, B: 1})
    bound, inertness = phase1_seam_formation(state, (1.0, 1.0), theta=0.5)
    assert bound == Counter({A: 1, B: 1, U: 1, Join(B, A): 1})
    assert inertness == 0.5


def test_phase1_is_fully_inert_above_all_gains():
    bound, inertness = phase1_seam_formation(Counter({A: 1, B: 1}), (1.0, 1.0), theta=1.5)
    assert bound == Counter({A: 1, B: 1})
    assert inertness == 1.0


def test_phase1_counts_multiplicities_in_inertness():
    _, inertness = phase1_seam_formation(Counter({A: 2, B: 1}), (1.0, 1.0), theta=0.5)
    assert math.isclose(inertness, 1.0 - 4 / 9)


def test_phase1_rejects_empty_state():
    try:
        phase1_seam_formation(Counter(), (1.0, 1.0))
    except ValueError:
        return
    raise AssertionError("expected ValueError")


X = Species("x", (0, 0), (1, 0))
Y = Species("y", (2, 0), (0, 0))
F = Species("f", (0, 0), (2, 0))
P = Species("p", (0, 0), (2, 0))
Q = Species("q", (1, 0), (0, 0))
E = Species("e", (2, 0), (0, 0))


def test_phase2_cleaves_towards_left_when_left_margin_dominates():
    result = phase2_catalytic_cleavage(Kappa(1, Join(P, Q)), E, (1.0, 1.0))
    assert result == (Join(P, E), Q)


def test_phase2_cleaves_towards_right_when_right_margin_dominates():
    result = phase2_catalytic_cleavage(Kappa(1, Join(X, Y)), F, (1.0, 1.0))
    assert result == (Join(F, Y), X)


def test_phase2_respects_cleavage_threshold():
    assert phase2_catalytic_cleavage(Kappa(1, Join(P, Q)), E, (1.0, 1.0), theta_cleave=1.5) is None


def test_phase2_rejects_multi_copy_knots():
    try:
        phase2_catalytic_cleavage(Kappa(2, Join(X, Y)), E, (1.0, 1.0))
    except ValueError:
        return
    raise AssertionError("expected ValueError")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
    print("All dynamics tests passed!")
