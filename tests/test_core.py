import numpy as np

from kax import eval_kaxpr, format_kaxpr, grad, riemannian_grad, trace, vmap_kaxpr


def finite_difference_gradient(fn, x, eps=1e-6):
    grad = np.zeros_like(x)
    for index in np.ndindex(x.shape):
        bump = np.zeros_like(x)
        bump[index] = eps
        grad[index] = (fn(x + bump) - fn(x - bump)) / (2 * eps)
    return grad


def test_matmul_and_transpose_evaluate_like_numpy():
    a = np.arange(6.0).reshape(2, 3)
    b = np.arange(12.0).reshape(3, 4)
    ir = trace(lambda x: x @ b)
    assert np.allclose(eval_kaxpr(ir, a), a @ b)
    ir_t = trace(lambda x: x.T)
    assert np.allclose(eval_kaxpr(ir_t, a), a.T)


def test_format_lists_inputs_equations_and_output():
    text = format_kaxpr(trace(lambda x: (x * x).sum()))
    lines = text.splitlines()
    assert lines[0] == "in v0"
    assert lines[1] == "v1 = mul v0 v0"
    assert lines[2] == "v2 = sum v1"
    assert lines[-1] == "out v2"


def test_format_indents_nested_vmap_bodies():
    text = format_kaxpr(vmap_kaxpr(trace(lambda x: x.sin())))
    assert "    v1 = sin v0" in text.splitlines()


def test_numpy_left_operand_dispatches_to_tracer():
    w = np.array([[1.0, 2.0], [3.0, 4.0]])
    ir = trace(lambda x: w @ x)
    x = np.array([[0.5, -1.0], [2.0, 0.0]])
    assert np.allclose(eval_kaxpr(ir, x), w @ x)


def test_exp_gradient_matches_closed_form():
    x = np.array([0.5, -1.0, 2.0])
    assert np.allclose(riemannian_grad(lambda t: t.exp().sum(), manifold="euclidean")(x), np.exp(x))

def test_log_gradient_matches_reciprocal():
    x = np.array([0.5, 1.0, 2.0])
    assert np.allclose(riemannian_grad(lambda t: t.log().sum(), manifold="euclidean")(x), 1.0 / x)

def test_tanh_gradient_matches_closed_form():
    x = np.array([0.1, -0.7, 1.5])
    gradient = riemannian_grad(lambda t: t.tanh().sum(), manifold="euclidean")(x)
    assert np.allclose(gradient, 1.0 - np.tanh(x) ** 2)

def test_div_and_sqrt_evaluate_like_numpy():
    ir = trace(lambda x: (x / 2.0).sqrt())
    x = np.array([4.0, 9.0])
    assert np.allclose(eval_kaxpr(ir, x), np.sqrt(x / 2.0))


def test_grad_is_euclidean_riemannian_grad():
    loss = lambda x: (x * x * x).sum()
    x = np.array([2.0, -3.0])
    assert np.allclose(grad(loss)(x), 3.0 * x * x)


def test_integer_power_gradient_matches_closed_form():
    grad_fn = riemannian_grad(lambda x: (x ** 3).sum(), manifold="euclidean")
    x = np.array([1.0, -2.0, 0.5])
    assert np.allclose(grad_fn(x), 3.0 * x ** 2)


def test_non_integer_power_is_rejected():
    try:
        trace(lambda x: x ** 0.5)
    except TypeError:
        return
    raise AssertionError("expected TypeError")


def test_matmul_gradient_matches_finite_differences():
    def loss(x):
        return (x @ x.T).sum()

    grad_fn = riemannian_grad(loss, manifold="euclidean")
    x = np.array([[1.0, -2.0], [0.5, 3.0]])
    expected = finite_difference_gradient(lambda m: np.sum(m @ m.T), x)
    assert np.allclose(grad_fn(x), expected, atol=1e-5)


def test_transpose_gradient_matches_finite_differences():
    def loss(x):
        return ((x.T * x.T).sum() * 2.0)

    grad_fn = riemannian_grad(loss, manifold="euclidean")
    x = np.array([[0.3, 1.0], [-1.5, 2.0]])
    expected = finite_difference_gradient(lambda m: 2.0 * np.sum(m.T * m.T), x)
    assert np.allclose(grad_fn(x), expected, atol=1e-5)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
    print("All core tests passed!")
