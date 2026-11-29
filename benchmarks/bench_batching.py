import time

import numpy as np

import kax


TARGET = np.array([0.0, 0.0, 1.0])


def loss(x):
    diff = x - TARGET
    return (diff * diff).sum()


def timed(fn, repeats: int = 3) -> float:
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    return best


def main(batch_sizes=(100, 1000, 10000)):
    grad = kax.riemannian_grad(loss, manifold="sphere")
    batched = kax.vmap(grad)
    rng = np.random.default_rng(0)
    for size in batch_sizes:
        batch = rng.normal(size=(size, 3))
        loop = np.stack([grad(row) for row in batch])
        assert np.allclose(batched(batch), loop)
        seconds = timed(lambda: batched(batch))
        print(f"batch={size:>6}  vmap(riemannian_grad): {seconds * 1e3:9.2f} ms")


if __name__ == "__main__":
    main()
