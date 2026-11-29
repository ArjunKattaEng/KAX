import numpy as np

from kax import riemannian_grad, trace
from kax.core import eval_kaxpr
from kax.vmap import vmap, vmap_kaxpr


def test_vmap_of_elementwise_function_matches_broadcast():
    batch = np.arange(12.0).reshape(4, 3)
    batched = vmap(lambda x: x.sin() * 2.0 + x)
    assert np.allclose(batched(batch), np.sin(batch) * 2.0 + batch)


def test_vmap_reduces_each_example_independently():
    batch = np.arange(12.0).reshape(4, 3)
    batched = vmap(lambda x: (x * x).sum())
    assert np.allclose(batched(batch), (batch * batch).sum(axis=1))


def test_vmap_of_matmul_is_per_example():
    batch = np.arange(16.0).reshape(2, 2, 4)
    batched = vmap(lambda x: x @ x.T)
    expected = np.stack([example @ example.T for example in batch])
    assert np.allclose(batched(batch), expected)


def test_vmap_of_riemannian_gradient_matches_loop():
    target = np.array([0.0, 0.0, 1.0])
    grad_fn = riemannian_grad(lambda x: ((x - target) * (x - target)).sum(), manifold="sphere")
    batch = np.array([[1.0, 0.0, 0.0], [0.0, 0.6, 0.8], [0.6, 0.0, 0.8]])
    expected = np.stack([grad_fn(example) for example in batch])
    assert np.allclose(vmap(grad_fn)(batch), expected)


def test_vmap_lowers_to_single_primitive():
    ir = vmap_kaxpr(trace(lambda x: x.sin()))
    assert [eqn.op for eqn in ir.eqns] == ["vmap"]
    assert np.allclose(eval_kaxpr(ir, np.array([[0.0], [np.pi / 2]])), [[0.0], [1.0]])


def test_vmap_rejects_empty_batch():
    try:
        vmap(lambda x: x)(np.zeros((0, 2)))
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_grad_through_vmap_is_not_silently_wrong():
    try:
        riemannian_grad(lambda x: vmap(lambda y: (y * y).sum())(x), manifold="euclidean")(
            np.ones((2, 2))
        )
    except NotImplementedError:
        return
    raise AssertionError("expected NotImplementedError")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
    print("All vmap tests passed!")
