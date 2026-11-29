from kax.experimental.seam import (
    Join,
    Kappa,
    Species,
    height,
    kappa,
    join,
    m_inv,
    m_struct,
    nf,
    v_in,
    v_out,
    weight,
)

A = Species("a", (1, 0), (0, 1))
B = Species("b", (0, 1), (1, 0))
SAMPLE_WEIGHT_LIMIT = 8


def assert_raises(error, action):
    try:
        action()
    except error:
        return
    raise AssertionError(f"expected {error.__name__}")


def root_reducts(term):
    reducts = []
    if isinstance(term, Join):
        if term.left == term.right and height(term.left) >= 1:
            reducts.append(Kappa(2, term.left))
        if isinstance(term.left, Kappa) and isinstance(term.right, Kappa):
            if term.left.body == term.right.body:
                reducts.append(Kappa(term.left.k + term.right.k, term.left.body))
    if isinstance(term, Kappa) and isinstance(term.body, Kappa):
        reducts.append(Kappa(term.k * term.body.k, term.body.body))
    return reducts


def one_step_reducts(term):
    yield from root_reducts(term)
    if isinstance(term, Join):
        for new_left in one_step_reducts(term.left):
            yield Join(new_left, term.right)
        for new_right in one_step_reducts(term.right):
            yield Join(term.left, new_right)
    elif isinstance(term, Kappa):
        for new_body in one_step_reducts(term.body):
            yield Kappa(term.k, new_body)


def sample_terms(limit):
    by_weight = {1: [A, B]}
    for size in range(2, limit + 1):
        level = set()
        for left_size in range(1, size - 1):
            for left in by_weight.get(left_size, []):
                for right in by_weight.get(size - 1 - left_size, []):
                    level.add(Join(left, right))
        for inner in by_weight.get(size - 1, []):
            if not isinstance(inner, Species):
                level.update(Kappa(k, inner) for k in (1, 2))
        by_weight[size] = sorted(level, key=repr)
    return [term for size in range(1, limit + 1) for term in by_weight[size]]


def test_species_rejects_malformed_capacities():
    assert_raises(TypeError, lambda: Species("c", [1], (1,)))
    assert_raises(ValueError, lambda: Species("c", (-1,), (1,)))
    assert_raises(ValueError, lambda: Species("c", (1,), (1, 0)))
    assert_raises(ValueError, lambda: Species("", (1,), (1,)))


def test_kappa_rejects_atomic_body_and_nonpositive_k():
    assert_raises(ValueError, lambda: Kappa(1, A))
    assert_raises(ValueError, lambda: Kappa(0, Join(A, B)))
    assert_raises(TypeError, lambda: Kappa(True, Join(A, B)))


def test_self_pairing_condenses():
    assert nf(Join(Join(A, B), Join(A, B))) == Kappa(2, Join(A, B))


def test_self_pairing_on_atom_is_not_condensed():
    assert nf(Join(A, A)) == Join(A, A)


def test_additive_coalescence():
    term = Join(Kappa(1, Join(A, B)), Kappa(3, Join(A, B)))
    assert nf(term) == Kappa(4, Join(A, B))


def test_multiplicative_unnesting():
    assert nf(Kappa(3, Kappa(2, Join(A, B)))) == Kappa(6, Join(A, B))


def test_critical_overlap_nested_kappa_over_self_pairing():
    assert nf(Kappa(3, Join(Join(A, B), Join(A, B)))) == Kappa(6, Join(A, B))


def test_critical_overlap_inner_reduction_under_kappa():
    inner = Join(Kappa(1, Join(A, B)), Kappa(1, Join(A, B)))
    assert nf(Kappa(2, inner)) == Kappa(4, Join(A, B))


def test_critical_overlap_self_pairing_with_inner_reduction():
    inner = Join(Kappa(1, Join(A, B)), Kappa(1, Join(A, B)))
    assert nf(Join(inner, inner)) == Kappa(4, Join(A, B))


def test_critical_overlap_unnesting_with_additive_coalescence():
    term = Join(Kappa(2, Kappa(3, Join(A, B))), Kappa(5, Join(A, B)))
    assert nf(term) == Kappa(11, Join(A, B))


def test_normal_form_is_irreducible_and_idempotent():
    for term in sample_terms(SAMPLE_WEIGHT_LIMIT):
        normal = nf(term)
        assert nf(normal) == normal
        assert next(one_step_reducts(normal), None) is None


def test_church_rosser_over_one_step_reducts():
    for term in sample_terms(SAMPLE_WEIGHT_LIMIT):
        normal = nf(term)
        for reduct in one_step_reducts(term):
            assert nf(reduct) == normal


def test_weight_strictly_decreases_on_reduction():
    for term in sample_terms(SAMPLE_WEIGHT_LIMIT):
        for reduct in one_step_reducts(term):
            assert 1 <= weight(reduct) < weight(term)
        assert 1 <= weight(nf(term)) <= weight(term)


def test_inv_mass_preserved_and_struct_mass_non_increasing():
    for term in sample_terms(SAMPLE_WEIGHT_LIMIT):
        for reduct in one_step_reducts(term):
            assert m_inv(reduct) == m_inv(term)
            assert m_struct(reduct) <= m_struct(term)
        assert m_inv(nf(term)) == m_inv(term)
        assert m_struct(nf(term)) <= m_struct(term)


def test_mass_of_kappa_scales_inv_mass_only():
    term = Kappa(3, Join(A, B))
    assert m_inv(term) == {A: 3, B: 3}
    assert m_struct(term) == {A: 1, B: 1}


def test_capacity_of_join_is_order_sensitive():
    assert v_in(Join(A, B)) == (1, 0)
    assert v_out(Join(A, B)) == (1, 0)
    assert v_in(Join(B, A)) == (0, 1)
    assert v_out(Join(B, A)) == (0, 1)


def test_kappa_capacity_follows_eta():
    term = Kappa(2, Join(A, B))
    assert v_in(term, eta=0) == (1, 0)
    assert v_out(term, eta=0) == (1, 0)
    assert v_in(term, eta=1) == (0, 0)
    assert v_out(term, eta=1) == (0, 0)


def test_eta_rejects_values_outside_zero_one():
    assert_raises(ValueError, lambda: v_in(Join(A, B), eta=2))
    assert_raises(TypeError, lambda: v_out(Join(A, B), eta=0.5))


def test_height_and_weight_match_definitions():
    term = Join(Join(A, B), Kappa(1, Join(A, B)))
    assert height(term) == 2
    assert weight(term) == 8
    assert height(Kappa(4, Join(A, B))) == 0
    assert weight(Kappa(4, Join(A, B))) == 4


def test_smart_constructors_normalize_directly():
    assert join(Join(A, B), Join(A, B)) == Kappa(2, Join(A, B))
    assert kappa(2, Kappa(3, Join(A, B))) == Kappa(6, Join(A, B))


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
    print("All seam algebra tests passed!")
