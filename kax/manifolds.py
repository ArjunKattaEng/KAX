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
