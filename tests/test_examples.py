import runpy
from pathlib import Path

import numpy as np

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def run_example(name: str):
    namespace = runpy.run_path(str(EXAMPLES / name), run_name="example")
    return namespace["main"]


def test_sphere_gradient_example_points_toward_target():
    gradient = run_example("sphere_gradient.py")()
    assert np.allclose(gradient, [0.0, 0.0, -2.0])


def test_batched_gradient_example_has_one_row_per_point():
    gradients = run_example("batched_gradient.py")()
    assert gradients.shape == (3, 3)


def test_so3_fit_example_converges_to_target_rotation():
    assert run_example("so3_fit.py")() < 1e-6


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
    print("All example tests passed!")
