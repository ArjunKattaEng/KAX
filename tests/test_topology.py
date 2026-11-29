import numpy as np
import pytest

from kax import riemannian_grad
from kax.topology import SimplicialComplex, betti_numbers, hodge_laplacian

PROJECTIVE_PLANE = [
    (1, 2, 4), (1, 2, 6), (1, 3, 5), (1, 3, 6), (1, 4, 5),
    (2, 3, 4), (2, 3, 5), (2, 5, 6), (3, 4, 6), (4, 5, 6),
]


def test_hollow_triangle_is_a_circle():
    cycle = SimplicialComplex.from_simplices([(0, 1), (1, 2), (0, 2)])
    assert betti_numbers(cycle) == (1, 1)
    assert betti_numbers(cycle, field="rational") == (1, 1)


def test_filled_triangle_is_contractible():
    disk = SimplicialComplex.from_simplices([(0, 1, 2)])
    assert betti_numbers(disk) == (1, 0, 0)


def test_tetrahedron_boundary_is_a_sphere():
    sphere = SimplicialComplex.from_simplices(
        [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
    )
    assert betti_numbers(sphere) == (1, 0, 1)
    assert sphere.euler_characteristic() == 2


def test_disjoint_points_count_components():
    points = SimplicialComplex.from_simplices([(0,), (5,)])
    assert betti_numbers(points) == (2,)


def test_projective_plane_depends_on_the_coefficient_field():
    plane = SimplicialComplex.from_simplices(PROJECTIVE_PLANE)
    assert plane.euler_characteristic() == 1
    assert betti_numbers(plane, field="gf2") == (1, 1, 1)
    assert betti_numbers(plane, field="rational") == (1, 0, 0)


def test_rejects_complex_not_closed_under_faces():
    with pytest.raises(ValueError):
        SimplicialComplex(frozenset({(0, 1)}))


def test_rejects_unsorted_or_negative_simplices():
    with pytest.raises(ValueError):
        SimplicialComplex.from_simplices([(1, 0)])
    with pytest.raises(TypeError):
        SimplicialComplex.from_simplices([(-1,)])


def test_remove_takes_the_star_of_a_vertex():
    cycle = SimplicialComplex.from_simplices([(0, 1), (1, 2), (0, 2)])
    opened = cycle.remove((0,))
    assert opened.simplices == frozenset({(1,), (2,), (1, 2)})
    assert betti_numbers(opened) == (1, 0)


def test_insert_closes_under_faces_and_is_immutable():
    points = SimplicialComplex.from_simplices([(0,), (1,), (2,)])
    filled = points.insert((0, 1, 2))
    assert (0, 1) in filled.simplices
    assert betti_numbers(filled) == (1, 0, 0)
    assert len(points) == 3


def test_graph_laplacian_kernel_counts_components():
    path = SimplicialComplex.from_simplices([(0, 1), (1, 2)])
    laplacian = hodge_laplacian(path, 0)
    assert laplacian.shape == (3, 3)
    assert 3 - np.linalg.matrix_rank(laplacian) == 1


def test_hodge_kernel_matches_rational_betti_numbers():
    plane = SimplicialComplex.from_simplices(PROJECTIVE_PLANE)
    rational = betti_numbers(plane, field="rational")
    for k, expected in enumerate(rational):
        laplacian = hodge_laplacian(plane, k)
        assert laplacian.shape[0] - np.linalg.matrix_rank(laplacian) == expected


def test_laplacian_smoothing_energy_differentiates_through_ir():
    cycle = SimplicialComplex.from_simplices([(0, 1), (1, 2), (0, 2)])
    laplacian = hodge_laplacian(cycle, 0)

    def energy(values):
        return (values * (laplacian @ values)).sum()

    values = np.array([[1.0], [-2.0], [0.5]])
    gradient = riemannian_grad(energy, manifold="euclidean")(values)
    assert np.allclose(gradient, 2.0 * laplacian @ values)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
    print("All topology tests passed!")
