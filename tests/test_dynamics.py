from collections import Counter

from kax.dynamics import nf_multiset
from kax.seam import Join, Kappa, Species, m_inv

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


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
    print("All dynamics tests passed!")
