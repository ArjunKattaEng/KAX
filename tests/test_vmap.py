import numpy as np

from kax import eval_kaxpr, riemannian_grad, trace, vmap, vmap_kaxpr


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


def test_in_axis_batches_over_requested_axis():
    batch = np.arange(12.0).reshape(3, 4)
    batched = vmap(lambda x: x.sin(), in_axis=1)
    assert np.allclose(batched(batch), np.sin(batch.T))


def test_in_axis_rejects_tracer_inputs():
    try:
        riemannian_grad(lambda x: vmap(lambda y: y.sin(), in_axis=1)(x), manifold="euclidean")
    except TypeError:
        return
    raise AssertionError("expected TypeError")


def random_elementwise_program(seed):
    rng = np.random.default_rng(seed)
    ops = ["add", "mul", "sub", "sin", "cos", "exp", "tanh", "neg"]
    plan = [
        (str(rng.choice(ops)), int(rng.integers(0, i + 1)), int(rng.integers(0, i + 1)))
        for i in range(10)
    ]

    def program(x):
        pool = [x, x * 0.5 + 1.0]
        for op, i, j in plan:
            a, b = pool[i], pool[j]
            if op == "sin":
                pool.append(a.sin())
            elif op == "cos":
                pool.append(a.cos())
            elif op == "exp":
                pool.append(a.exp())
            elif op == "tanh":
                pool.append(a.tanh())
            elif op == "neg":
                pool.append(-a)
            elif op == "add":
                pool.append(a + b)
            elif op == "sub":
                pool.append(a - b)
            else:
                pool.append(a * b)
        return pool[-1].sum()

    return program


def test_batched_interpreter_matches_loop_on_random_programs():
    rng = np.random.default_rng(11)
    for seed in range(30):
        program = random_elementwise_program(seed)
        batch = rng.normal(size=(5, 4))
        loop = np.stack([eval_kaxpr(trace(program), row) for row in batch])
        assert np.allclose(vmap(program)(batch), loop)


def test_batched_dot_matmul_and_transpose_match_loop():
    target = np.array([0.5, -1.0, 2.0])
    matrix = np.arange(9.0).reshape(3, 3)
    programs = [
        lambda x: x.dot(target),
        lambda x: (x @ matrix).dot(x),
        lambda x: (x.T @ x).sum(),
        lambda x: (x @ x.T + matrix).sum(),
    ]
    batch = np.arange(18.0).reshape(2, 3, 3) / 7.0
    vectors = batch[:, 0, :]
    for program in programs:
        loop_input = vectors if program is programs[0] else batch
        loop = np.stack([eval_kaxpr(trace(program), row) for row in loop_input])
        assert np.allclose(vmap(program)(loop_input), loop)


def test_batched_constant_output_is_broadcast_per_example():
    batched = vmap(lambda x: x * 0.0 + 3.0)
    assert np.allclose(batched(np.zeros((4, 2))), np.full((4, 2), 3.0))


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
