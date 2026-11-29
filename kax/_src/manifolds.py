import numpy as np


def _euclidean_tangent(x, gradient):
    return gradient


def _sphere_tangent(x, gradient):
    return gradient - gradient.dot(x) * x


def _so3_tangent(x, gradient):
    skew = (x.T @ gradient - gradient.T @ x) * 0.5
    return x @ skew


def _hyperbolic_tangent(x, gradient):
    conformal = 1.0 - x.dot(x)
    return conformal * conformal * 0.25 * gradient


MANIFOLDS = {
    "euclidean": _euclidean_tangent,
    "sphere": _sphere_tangent,
    "so3": _so3_tangent,
    "hyperbolic": _hyperbolic_tangent,
}


def project_tangent(manifold, x, gradient):
    if manifold not in MANIFOLDS:
        raise ValueError(f"Unknown manifold: {manifold}")
    return MANIFOLDS[manifold](x, gradient)


def _euclidean_retract(x, tangent):
    return x + tangent


def _sphere_retract(x, tangent):
    step = x + tangent
    return step / np.linalg.norm(step)


def _so3_retract(x, tangent):
    left, _, right = np.linalg.svd(x + tangent)
    correction = np.ones(3)
    correction[-1] = np.linalg.det(left @ right)
    return left @ np.diag(correction) @ right


def _mobius_add(x, y):
    xy = np.dot(x, y)
    x_sq = np.dot(x, x)
    y_sq = np.dot(y, y)
    numerator = (1.0 + 2.0 * xy + y_sq) * x + (1.0 - x_sq) * y
    return numerator / (1.0 + 2.0 * xy + x_sq * y_sq)


def _hyperbolic_retract(x, tangent):
    norm = np.linalg.norm(tangent)
    if norm == 0.0:
        return x
    scale = 2.0 / (1.0 - np.dot(x, x))
    return _mobius_add(x, np.tanh(scale * norm / 2.0) * tangent / norm)


RETRACTIONS = {
    "euclidean": _euclidean_retract,
    "sphere": _sphere_retract,
    "so3": _so3_retract,
    "hyperbolic": _hyperbolic_retract,
}


def retract(manifold, x, tangent):
    if manifold not in RETRACTIONS:
        raise ValueError(f"Unknown manifold: {manifold}")
    x = np.asarray(x, float)
    tangent = np.asarray(tangent, float)
    return RETRACTIONS[manifold](x, tangent)
