import numpy as np

from kax import grad, iterate

ROTATION = np.array([[0.0, -1.0], [1.0, 0.0]])


def integrate(state, steps=50, dt=0.01):
    def step(s):
        return s + dt * (ROTATION @ s)

    return iterate(step, steps)(state)


def test_iterate_zero_steps_is_identity():
    state = np.array([[1.0], [2.0]])
    assert np.allclose(iterate(lambda s: s * 2.0, 0)(state), state)


def test_iterate_matches_manual_time_stepping():
    state = np.array([[1.0], [0.0]])
    manual = state
    for _ in range(7):
        manual = manual + 0.1 * (ROTATION @ manual)
    assert np.allclose(iterate(lambda s: s + 0.1 * (ROTATION @ s), 7)(state), manual)


def test_gradient_flows_through_the_simulation():
    def energy(state):
        final = iterate(lambda s: s + 0.01 * (ROTATION @ s), 30)(state)
        return (final * final).sum()

    state = np.array([[0.5], [-1.0]])
    eps = 1e-6
    numeric = np.zeros_like(state)
    for index in range(2):
        bump = np.zeros_like(state)
        bump[index, 0] = eps
        numeric[index, 0] = (
            np.sum(integrate(state + bump, 30, 0.01) ** 2)
            - np.sum(integrate(state - bump, 30, 0.01) ** 2)
        ) / (2 * eps)
    assert np.allclose(grad(energy)(state), numeric, atol=1e-5)


def test_rejects_negative_steps():
    try:
        iterate(lambda s: s, -1)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
    print("All dynamics program tests passed!")
