import time

import numpy as np

from kax import eval_kaxpr, grad_kaxpr, optimize_kaxpr, riemannian_grad, trace, vmap


def random_program(seed, steps):
    rng = np.random.default_rng(seed)
    plan = []
    width = 1
    for _ in range(steps):
        op = rng.choice(["add", "mul", "sub", "sin", "cos"])
        picks = rng.integers(0, width, size=2)
        plan.append((op, picks))
        width += 1

    def program(x):
        pool = [x]
        for op, (i, j) in plan:
            a, b = pool[i], pool[j]
            if op == "sin":
                pool.append(a.sin())
            elif op == "cos":
                pool.append(a.cos())
            elif op == "add":
                pool.append(a + b)
            elif op == "sub":
                pool.append(a - b)
            else:
                pool.append(a * b)
        return pool[-1].sum()

    return program


def test_repeated_subexpressions_are_emitted_once():
    ir = trace(lambda x: x.sin() + x.sin())
    optimized = optimize_kaxpr(ir)
    assert sum(eqn.op == "sin" for eqn in optimized.eqns) == 1
    x = np.array([0.5, 1.5])
    assert np.allclose(eval_kaxpr(optimized, x), eval_kaxpr(ir, x))


def test_sibling_duplicates_are_merged():
    ir = trace(lambda x: (x.sin() * x.sin()).sum())
    optimized = optimize_kaxpr(ir)
    assert [eqn.op for eqn in ir.eqns].count("sin") == 1
    assert len(optimized.eqns) == len(ir.eqns)
    x = np.array([0.1, 0.2, 0.3])
    assert np.allclose(eval_kaxpr(optimized, x), eval_kaxpr(ir, x))


def test_dead_code_is_removed():
    ir = trace(lambda x: (x.cos(), x * 2.0)[1])
    optimized = optimize_kaxpr(ir)
    assert "cos" not in [eqn.op for eqn in optimized.eqns]


def test_identity_program_has_no_equations():
    optimized = optimize_kaxpr(trace(lambda x: x))
    assert optimized.eqns == ()
    assert np.allclose(eval_kaxpr(optimized, np.array([3.0])), [3.0])


def test_constants_with_equal_values_are_shared():
    ir = trace(lambda x: x * 2.0 + x * 2.0)
    optimized = optimize_kaxpr(ir)
    assert [eqn.op for eqn in optimized.eqns].count("const") == 1


def test_batched_equations_with_different_bodies_are_not_merged():
    program = trace(lambda x: vmap(lambda y: y.sin())(x) + vmap(lambda y: y.cos())(x))
    optimized = optimize_kaxpr(program)
    assert [eqn.op for eqn in optimized.eqns].count("vmap") == 2
    batch = np.arange(6.0).reshape(3, 2)
    assert np.allclose(eval_kaxpr(optimized, batch), eval_kaxpr(program, batch))


def test_optimized_batched_program_keeps_semantics():
    program = trace(lambda x: vmap(lambda y: (y * y).sum())(x))
    optimized = optimize_kaxpr(program)
    batch = np.arange(6.0).reshape(3, 2)
    assert np.allclose(eval_kaxpr(optimized, batch), (batch * batch).sum(axis=1))


def test_reused_expression_chain_optimizes_in_linear_time():
    def chain(x):
        for _ in range(40):
            x = x * (x + 1.0)
        return x.sum()

    ir = trace(chain)
    start = time.perf_counter()
    optimized = optimize_kaxpr(ir)
    assert time.perf_counter() - start < 2.0
    x = np.array([0.01, 0.02])
    assert np.allclose(eval_kaxpr(optimized, x), eval_kaxpr(ir, x))


def test_random_programs_keep_their_semantics():
    rng = np.random.default_rng(7)
    for seed in range(25):
        program = random_program(seed, steps=12)
        ir = trace(program)
        optimized = optimize_kaxpr(ir)
        x = rng.normal(size=3)
        assert np.allclose(eval_kaxpr(optimized, x), eval_kaxpr(ir, x))
        assert len(optimized.eqns) <= len(ir.eqns)


def test_optimized_gradient_matches_original():
    loss = lambda x: (x.sin() * x.sin() + x.cos() * x).sum()
    ir = grad_kaxpr(trace(loss), manifold="euclidean")
    optimized = optimize_kaxpr(ir)
    x = np.array([0.4, -1.2, 2.0])
    assert np.allclose(eval_kaxpr(optimized, x), riemannian_grad(loss, "euclidean")(x))
    assert len(optimized.eqns) < len(ir.eqns)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
    print("All optimizer tests passed!")
