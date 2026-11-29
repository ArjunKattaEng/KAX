import numpy as np

import kax

TARGET = np.array([0.0, 0.0, 1.0])


def loss(x: np.ndarray) -> np.ndarray:
    diff = x - TARGET
    return (diff * diff).sum()


def main() -> np.ndarray:
    grad = kax.riemannian_grad(loss, manifold="sphere")
    gradient = grad(np.array([1.0, 0.0, 0.0]))
    print(f"Riemannian gradient on the sphere: {gradient}")
    return gradient


if __name__ == "__main__":
    main()
