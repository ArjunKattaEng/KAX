import numpy as np
from kax import riemannian_grad, trace


def test_equator_to_north_pole():
    def loss(x):
        target = np.array([0.0, 0.0, 1.0])
        diff = x - target
        return (diff * diff).sum()

    grad_fn = riemannian_grad(loss, manifold="sphere")
    x = np.array([1.0, 0.0, 0.0])
    g = grad_fn(x)

    assert np.allclose(g, np.array([0.0, 0.0, -2.0])), f"Expected [0, 0, -2], got {g}"


def test_tangent_orthogonality_and_finite_diff():
    def energy(x):
        return (x.sin() * 2.0 + x.cos() * x).sum()

    grad_fn = riemannian_grad(energy, manifold="sphere")


    rng = np.random.default_rng(42)
    x = rng.normal(size=3)
    x /= np.linalg.norm(x)

    g = grad_fn(x)


    assert np.isclose(np.dot(x, g), 0.0, atol=1e-7), f"Not tangent: dot={np.dot(x, g)}"


    v = rng.normal(size=3)
    v -= np.dot(v, x) * x
    v /= np.linalg.norm(v)

    eps = 1e-6
    x_plus = (x + eps * v) / np.linalg.norm(x + eps * v)
    x_minus = (x - eps * v) / np.linalg.norm(x - eps * v)


    f_plus = np.sum(np.sin(x_plus) * 2.0 + np.cos(x_plus) * x_plus)
    f_minus = np.sum(np.sin(x_minus) * 2.0 + np.cos(x_minus) * x_minus)

    fd_dir_deriv = (f_plus - f_minus) / (2 * eps)
    ad_dir_deriv = np.dot(g, v)

    assert np.isclose(fd_dir_deriv, ad_dir_deriv, atol=1e-5), (
        f"Gradient mismatch: AD={ad_dir_deriv}, FD={fd_dir_deriv}"
    )


def test_kaxpr_inspection():
    def f(x):
        return (x * x + 1.0).sum()

    ir = trace(f)
    ops = [eqn.op for eqn in ir.eqns]
    assert ops == ["mul", "const", "add", "sum"], f"Unexpected IR ops: {ops}"


if __name__ == "__main__":
    test_equator_to_north_pole()
    test_tangent_orthogonality_and_finite_diff()
    test_kaxpr_inspection()
    print("All KAX Commit #1 tests passed!")
