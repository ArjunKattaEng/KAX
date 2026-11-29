import numpy as np

import kax


def test_version_is_exposed():
    assert kax.__version__ == "0.1.0"


def test_every_exported_name_resolves():
    for name in kax.__all__:
        assert hasattr(kax, name), name


def test_optimized_batched_gradient_composes_end_to_end():
    target = np.array([0.0, 0.0, 1.0])
    loss = lambda x: ((x - target) * (x - target)).sum()
    grad_fn = kax.riemannian_grad(loss, manifold="sphere")
    batch = np.array([[1.0, 0.0, 0.0], [0.0, 0.6, 0.8]])
    expected = np.stack([grad_fn(example) for example in batch])
    batched_ir = kax.vmap_kaxpr(kax.optimize_kaxpr(kax.trace(grad_fn)))
    assert np.allclose(kax.eval_kaxpr(batched_ir, batch), expected)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
    print("All API tests passed!")
