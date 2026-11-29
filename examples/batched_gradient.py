import numpy as np

import kax

TARGET = np.array([0.0, 0.0, 1.0])


def loss(x: np.ndarray) -> np.ndarray:
    diff = x - TARGET
    return (diff * diff).sum()


def main() -> np.ndarray:
    grad = kax.riemannian_grad(loss, manifold="sphere")
    batch = np.array([[1.0, 0.0, 0.0], [0.0, 0.6, 0.8], [0.6, 0.0, 0.8]])
    gradients = kax.vmap(grad)(batch)
    print(f"Gradients for a batch of {len(batch)} points:\n{gradients}")
    return gradients


if __name__ == "__main__":
    main()
