from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TypeAlias

Capacity: TypeAlias = tuple[int, ...]


def _require_int(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")


def _require_capacity(name: str, vector: object) -> None:
    if not isinstance(vector, tuple):
        raise TypeError(f"{name} must be a tuple, got {type(vector).__name__}")
    for entry in vector:
        _require_int(entry, name)
        if entry < 0:
            raise ValueError(f"{name} entries must be non-negative, got {entry}")


def _require_eta(eta: object) -> None:
    _require_int(eta, "eta")
    if eta not in (0, 1):
        raise ValueError(f"eta must be 0 or 1, got {eta}")


def _not_a_term(value: object) -> TypeError:
    return TypeError(f"not a seam term: {value!r}")


def _require_term(value: object) -> None:
    if not isinstance(value, (Species, Join, Kappa)):
        raise _not_a_term(value)


@dataclass(frozen=True)
class Species:
    name: str
    v_in: Capacity
    v_out: Capacity

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError(f"name must be a str, got {type(self.name).__name__}")
        if not self.name:
            raise ValueError("name must be non-empty")
        _require_capacity("v_in", self.v_in)
        _require_capacity("v_out", self.v_out)
        if len(self.v_in) != len(self.v_out):
            raise ValueError("v_in and v_out must share a dimension")


@dataclass(frozen=True)
class Join:
    left: Term
    right: Term

    def __post_init__(self) -> None:
        _require_term(self.left)
        _require_term(self.right)


@dataclass(frozen=True)
class Kappa:
    k: int
    body: Term

    def __post_init__(self) -> None:
        _require_int(self.k, "k")
        if self.k < 1:
            raise ValueError(f"k must be at least 1, got {self.k}")
        _require_term(self.body)
        if isinstance(self.body, Species):
            raise ValueError("kappa body must be non-atomic")


Term: TypeAlias = Species | Join | Kappa


def height(term: Term) -> int:
    match term:
        case Species():
            return 0
        case Join(left, right):
            return 1 + max(height(left), height(right))
        case Kappa():
            return 0
    raise _not_a_term(term)


def weight(term: Term) -> int:
    match term:
        case Species():
            return 1
        case Join(left, right):
            return weight(left) + weight(right) + 1
        case Kappa(_, body):
            return weight(body) + 1
    raise _not_a_term(term)


def _meet(first: Capacity, second: Capacity) -> Capacity:
    return tuple(min(a, b) for a, b in zip(first, second, strict=True))


def _join_capacity(first: Capacity, second: Capacity, overlap: Capacity) -> Capacity:
    return tuple(a + b - c for a, b, c in zip(first, second, overlap, strict=True))


def _scale_capacity(vector: Capacity, factor: int) -> Capacity:
    return tuple(factor * entry for entry in vector)


def v_in(term: Term, eta: int = 0) -> Capacity:
    _require_eta(eta)
    match term:
        case Species():
            return term.v_in
        case Join(left, right):
            overlap = _meet(v_out(left, eta), v_in(right, eta))
            return _join_capacity(v_in(left, eta), v_in(right, eta), overlap)
        case Kappa(_, body):
            return _scale_capacity(v_in(body, eta), 1 - eta)
    raise _not_a_term(term)


def v_out(term: Term, eta: int = 0) -> Capacity:
    _require_eta(eta)
    match term:
        case Species():
            return term.v_out
        case Join(left, right):
            overlap = _meet(v_out(left, eta), v_in(right, eta))
            return _join_capacity(v_out(left, eta), v_out(right, eta), overlap)
        case Kappa(_, body):
            return _scale_capacity(v_out(body, eta), 1 - eta)
    raise _not_a_term(term)


def m_struct(term: Term) -> Counter[Species]:
    match term:
        case Species():
            return Counter({term: 1})
        case Join(left, right):
            return m_struct(left) + m_struct(right)
        case Kappa(_, body):
            return m_struct(body)
    raise _not_a_term(term)


def m_inv(term: Term) -> Counter[Species]:
    match term:
        case Species():
            return Counter({term: 1})
        case Join(left, right):
            return m_inv(left) + m_inv(right)
        case Kappa(k, body):
            return Counter({species: k * count for species, count in m_inv(body).items()})
    raise _not_a_term(term)


def join(left: Term, right: Term) -> Term:
    candidate = Join(left, right)
    if left == right and height(left) >= 1:
        return kappa(2, left)
    match candidate:
        case Join(Kappa(k, body), Kappa(j, other)) if body == other:
            return kappa(k + j, body)
    return candidate


def kappa(k: int, body: Term) -> Term:
    candidate = Kappa(k, body)
    match candidate:
        case Kappa(outer, Kappa(inner, nested)):
            return kappa(outer * inner, nested)
    return candidate


def nf(term: Term) -> Term:
    match term:
        case Species():
            return term
        case Join(left, right):
            return join(nf(left), nf(right))
        case Kappa(k, body):
            return kappa(k, nf(body))
    raise _not_a_term(term)
