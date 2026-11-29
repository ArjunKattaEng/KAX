from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]
Tangent = Callable[[Any, Any], Any]
Retraction = Callable[[Array, Array], Array]


def _euclidean_tangent(x: Any, gradient: Any) -> Any:
    return gradient


def _sphere_tangent(x: Any, gradient: Any) -> Any:
    return gradient - gradient.dot(x) * x


def _so3_tangent(x: Any, gradient: Any) -> Any:
    skew = (x.T @ gradient - gradient.T @ x) * 0.5
    return x @ skew


def _hyperbolic_tangent(x: Any, gradient: Any) -> Any:
    conformal = 1.0 - x.dot(x)
    return conformal * conformal * 0.25 * gradient


MANIFOLDS: dict[str, Tangent] = {
    "euclidean": _euclidean_tangent,
    "sphere": _sphere_tangent,
    "so3": _so3_tangent,
    "hyperbolic": _hyperbolic_tangent,
}


def project_tangent(manifold: str, x: Any, gradient: Any) -> Any:
    if manifold not in MANIFOLDS:
        raise ValueError(f"Unknown manifold: {manifold}")
    return MANIFOLDS[manifold](x, gradient)


def _euclidean_retract(x: Array, tangent: Array) -> Array:
    return x + tangent


def _sphere_retract(x: Array, tangent: Array) -> Array:
    step = x + tangent
    return step / np.linalg.norm(step)


def _so3_retract(x: Array, tangent: Array) -> Array:
    left, _, right = np.linalg.svd(x + tangent)
    correction = np.ones(3)
    correction[-1] = np.linalg.det(left @ right)
    return left @ np.diag(correction) @ right


def _mobius_add(x: Array, y: Array) -> Array:
    xy = np.dot(x, y)
    x_sq = np.dot(x, x)
    y_sq = np.dot(y, y)
    numerator = (1.0 + 2.0 * xy + y_sq) * x + (1.0 - x_sq) * y
    return numerator / (1.0 + 2.0 * xy + x_sq * y_sq)


def _hyperbolic_retract(
    x: Array,
    tangent: Array,
) -> Array:
    norm = np.linalg.norm(tangent)
    if norm == 0.0:
        return x
    scale = 2.0 / (1.0 - np.dot(x, x))
    return _mobius_add(x, np.tanh(scale * norm / 2.0) * tangent / norm)


RETRACTIONS: dict[str, Retraction] = {
    "euclidean": _euclidean_retract,
    "sphere": _sphere_retract,
    "so3": _so3_retract,
    "hyperbolic": _hyperbolic_retract,
}


def _check_domain(manifold: str, x: Array) -> None:
    if manifold == "sphere" and not np.isclose(np.linalg.norm(x), 1.0):
        raise ValueError("sphere points must have unit norm")
    if manifold == "hyperbolic" and np.dot(x, x) >= 1.0:
        raise ValueError("hyperbolic points must lie strictly inside the unit ball")
    if manifold == "so3" and not np.allclose(x.T @ x, np.eye(3)):
        raise ValueError("so3 points must be orthogonal 3x3 matrices")


def retract(manifold: str, x: ArrayLike, tangent: ArrayLike) -> Array:
    if manifold not in RETRACTIONS:
        raise ValueError(f"Unknown manifold: {manifold}")
    x = np.asarray(x, float)
    tangent = np.asarray(tangent, float)
    if x.shape != tangent.shape:
        raise ValueError(f"shape mismatch: point {x.shape} vs tangent {tangent.shape}")
    _check_domain(manifold, x)
    return RETRACTIONS[manifold](x, tangent)
