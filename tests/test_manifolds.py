import numpy as np

from kax import project_tangent, retract, riemannian_grad


def random_rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def test_sphere_tangent_is_orthogonal_to_point():
    rng = np.random.default_rng(0)
    x = rng.normal(size=4)
    x /= np.linalg.norm(x)
    projected = project_tangent("sphere", x, rng.normal(size=4))
    assert np.isclose(np.dot(projected, x), 0.0)


def test_so3_riemannian_gradient_is_in_tangent_space():
    rng = np.random.default_rng(1)
    rotation = random_rotation(rng)
    cost = rng.normal(size=(3, 3))

    grad_fn = riemannian_grad(lambda r: (cost * r).sum(), manifold="so3")
    tangent = rotation.T @ grad_fn(rotation)
    assert np.allclose(tangent + tangent.T, 0.0, atol=1e-10)


def test_so3_projection_matches_closed_form():
    rng = np.random.default_rng(2)
    rotation = random_rotation(rng)
    gradient = rng.normal(size=(3, 3))
    skew = (rotation.T @ gradient - gradient.T @ rotation) * 0.5
    expected = rotation @ skew
    assert np.allclose(project_tangent("so3", rotation, gradient), expected)


def test_hyperbolic_gradient_scales_by_inverse_metric():
    target = np.array([0.2, -0.3])
    grad_fn = riemannian_grad(lambda x: (x * target).sum(), manifold="hyperbolic")
    x = np.array([0.4, 0.1])
    conformal = 1.0 - np.dot(x, x)
    expected = conformal * conformal * 0.25 * target
    assert np.allclose(grad_fn(x), expected)


def test_sphere_retraction_stays_on_sphere():
    rng = np.random.default_rng(3)
    x = np.array([0.0, 0.6, 0.8])
    tangent = project_tangent("sphere", x, rng.normal(size=3))
    assert np.isclose(np.linalg.norm(retract("sphere", x, tangent)), 1.0)


def test_so3_retraction_stays_in_rotation_group():
    rng = np.random.default_rng(4)
    rotation = random_rotation(rng)
    tangent = project_tangent("so3", rotation, rng.normal(size=(3, 3)))
    moved = retract("so3", rotation, 0.1 * tangent)
    assert np.allclose(moved @ moved.T, np.eye(3), atol=1e-10)
    assert np.isclose(np.linalg.det(moved), 1.0)


def test_hyperbolic_retraction_stays_inside_ball():
    x = np.array([0.3, -0.2])
    tangent = np.array([2.0, 1.5])
    moved = retract("hyperbolic", x, tangent)
    assert np.dot(moved, moved) < 1.0


def test_zero_tangent_retraction_is_identity():
    x = np.array([0.3, -0.2])
    for manifold in ["euclidean", "hyperbolic"]:
        assert np.allclose(retract(manifold, x, np.zeros(2)), x)


def test_retraction_rejects_points_off_the_manifold():
    for manifold, point in [
        ("sphere", np.array([2.0, 0.0])),
        ("hyperbolic", np.array([1.2, 0.0])),
        ("so3", np.eye(3) * 2.0),
    ]:
        try:
            retract(manifold, point, np.zeros_like(point))
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {manifold}")


def test_retraction_rejects_shape_mismatch():
    try:
        retract("euclidean", np.zeros(2), np.zeros(3))
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_euclidean_projection_is_identity():
    gradient = np.array([1.0, -2.0, 3.0])
    assert np.array_equal(project_tangent("euclidean", np.ones(3), gradient), gradient)


def test_unknown_manifold_is_rejected():
    try:
        project_tangent("torus", np.ones(2), np.ones(2))
    except ValueError:
        return
    raise AssertionError("expected ValueError")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
    print("All manifold tests passed!")
