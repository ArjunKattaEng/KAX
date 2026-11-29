import numpy as np
from kax import riemannian_grad, trace


def test_second_order_derivative():
    f = lambda x: (x * x * x).sum()
    df = riemannian_grad(f, manifold="euclidean")
    d2f = riemannian_grad(lambda x: df(x).sum(), manifold="euclidean")

    x = np.array([2.0, -3.0])
    assert np.allclose(df(x), np.array([12.0, 27.0]))
    assert np.allclose(d2f(x), np.array([12.0, -18.0]))


def test_grad_is_pure_ir():
    loss = lambda x: (x * x).sum()
    grad_fn = riemannian_grad(loss, manifold="sphere")
    ir = trace(grad_fn)
    ops = [eqn.op for eqn in ir.eqns]
    assert "dot" in ops


if __name__ == "__main__":
    test_second_order_derivative()
    test_grad_is_pure_ir()
    print("All Commit #2 higher-order IR tests passed!")
