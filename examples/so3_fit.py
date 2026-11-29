import numpy as np

import kax

QUARTER_TURN = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def cost(rotation: np.ndarray) -> np.ndarray:
    diff = rotation - QUARTER_TURN
    return (diff * diff).sum()


def main(steps: int = 300, step_size: float = 0.1) -> float:
    grad = kax.riemannian_grad(cost, manifold="so3")
    rotation = np.eye(3)
    for _ in range(steps):
        rotation = kax.retract("so3", rotation, -step_size * grad(rotation))
    error = float(np.abs(rotation - QUARTER_TURN).max())
    print(f"Max deviation from target rotation after {steps} steps: {error:.2e}")
    return error


if __name__ == "__main__":
    main()
