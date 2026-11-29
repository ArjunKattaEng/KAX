from __future__ import annotations

import weakref
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, TypeAlias

Capacity: TypeAlias = tuple[int, ...]
_INTERNED: weakref.WeakValueDictionary[tuple[Any, ...], Any] = weakref.WeakValueDictionary()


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


def _interned(key: tuple[Any, ...], build: Any) -> Any:
    node = _INTERNED.get(key)
    if node is None:
        node = build()
        _INTERNED[key] = node
    return node


@dataclass(frozen=True)
class Species:
    name: str
    v_in: Capacity
    v_out: Capacity
    _digest: int = field(init=False, compare=False, repr=False)
    _height: int = field(init=False, compare=False, repr=False)
    _weight: int = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError(f"name must be a str, got {type(self.name).__name__}")
        if not self.name:
            raise ValueError("name must be non-empty")
        _require_capacity("v_in", self.v_in)
        _require_capacity("v_out", self.v_out)
        if len(self.v_in) != len(self.v_out):
            raise ValueError("v_in and v_out must share a dimension")
        object.__setattr__(self, "_digest", hash(("species", self.name, self.v_in, self.v_out)))
        object.__setattr__(self, "_height", 0)
        object.__setattr__(self, "_weight", 1)

    def __hash__(self) -> int:
        return self._digest


@dataclass(frozen=True)
class Join:
    left: Term
    right: Term
    _digest: int = field(init=False, compare=False, repr=False)
    _height: int = field(init=False, compare=False, repr=False)
    _weight: int = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        _require_term(self.left)
        _require_term(self.right)
        left, right = self.left, self.right
        object.__setattr__(self, "_digest", hash(("join", left._digest, right._digest)))
        object.__setattr__(self, "_height", 1 + max(left._height, right._height))
        object.__setattr__(self, "_weight", left._weight + right._weight + 1)

    def __hash__(self) -> int:
        return self._digest


@dataclass(frozen=True)
class Kappa:
    k: int
    body: Term
    _digest: int = field(init=False, compare=False, repr=False)
    _height: int = field(init=False, compare=False, repr=False)
    _weight: int = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        _require_int(self.k, "k")
        if self.k < 1:
            raise ValueError(f"k must be at least 1, got {self.k}")
        _require_term(self.body)
        if isinstance(self.body, Species):
            raise ValueError("kappa body must be non-atomic")
        object.__setattr__(self, "_digest", hash(("kappa", self.k, self.body._digest)))
        object.__setattr__(self, "_height", 0)
        object.__setattr__(self, "_weight", self.body._weight + 1)

    def __hash__(self) -> int:
        return self._digest


Term: TypeAlias = Species | Join | Kappa


def height(term: Term) -> int:
    _require_term(term)
    return term._height


def weight(term: Term) -> int:
    _require_term(term)
    return term._weight


def _meet(first: Capacity, second: Capacity) -> Capacity:
    return tuple(min(a, b) for a, b in zip(first, second, strict=True))


def _add_overlap(first: Capacity, second: Capacity, overlap: Capacity) -> Capacity:
    return tuple(a + b - c for a, b, c in zip(first, second, overlap, strict=True))


def _scale(vector: Capacity, factor: int) -> Capacity:
    return tuple(factor * entry for entry in vector)


def _capacities(
    term: Term,
    eta: int,
    memo: dict[int, tuple[Capacity, Capacity]],
) -> tuple[Capacity, Capacity]:
    cached = memo.get(id(term))
    if cached is not None:
        return cached
    match term:
        case Species():
            result = (term.v_in, term.v_out)
        case Join(left, right):
            left_in, left_out = _capacities(left, eta, memo)
            right_in, right_out = _capacities(right, eta, memo)
            overlap = _meet(left_out, right_in)
            result = (
                _add_overlap(left_in, right_in, overlap),
                _add_overlap(left_out, right_out, overlap),
            )
        case Kappa(_, body):
            body_in, body_out = _capacities(body, eta, memo)
            result = (_scale(body_in, 1 - eta), _scale(body_out, 1 - eta))
        case _:
            raise _not_a_term(term)
    memo[id(term)] = result
    return result


def v_in(term: Term, eta: int = 0) -> Capacity:
    _require_term(term)
    _require_eta(eta)
    return _capacities(term, eta, {})[0]


def v_out(term: Term, eta: int = 0) -> Capacity:
    _require_term(term)
    _require_eta(eta)
    return _capacities(term, eta, {})[1]


def _masses(term: Term, memo: dict[int, tuple[Counter, Counter]]) -> tuple[Counter, Counter]:
    cached = memo.get(id(term))
    if cached is not None:
        return cached
    match term:
        case Species():
            result = (Counter({term: 1}), Counter({term: 1}))
        case Join(left, right):
            left_struct, left_inv = _masses(left, memo)
            right_struct, right_inv = _masses(right, memo)
            result = (left_struct + right_struct, left_inv + right_inv)
        case Kappa(k, body):
            body_struct, body_inv = _masses(body, memo)
            scaled = Counter({species: k * count for species, count in body_inv.items()})
            result = (body_struct, scaled)
        case _:
            raise _not_a_term(term)
    memo[id(term)] = result
    return result


def m_struct(term: Term) -> Counter:
    _require_term(term)
    return _masses(term, {})[0]


def m_inv(term: Term) -> Counter:
    _require_term(term)
    return _masses(term, {})[1]


def join(left: Term, right: Term) -> Term:
    _require_term(left)
    _require_term(right)
    if left == right and left._height >= 1:
        return kappa(2, left)
    candidate = _interned(("join", id(left), id(right)), lambda: Join(left, right))
    match candidate:
        case Join(Kappa(k, body), Kappa(j, other)) if body == other:
            return kappa(k + j, body)
    return candidate


def kappa(k: int, body: Term) -> Term:
    _require_int(k, "k")
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    _require_term(body)
    if isinstance(body, Species):
        raise ValueError("kappa body must be non-atomic")
    if isinstance(body, Kappa):
        return kappa(k * body.k, body.body)
    return _interned(("kappa", k, id(body)), lambda: Kappa(k, body))


def _normalize(term: Term, memo: dict[int, Term]) -> Term:
    cached = memo.get(id(term))
    if cached is not None:
        return cached
    match term:
        case Species():
            result = term
        case Join(left, right):
            result = join(_normalize(left, memo), _normalize(right, memo))
        case Kappa(k, body):
            result = kappa(k, _normalize(body, memo))
        case _:
            raise _not_a_term(term)
    memo[id(term)] = result
    return result


def nf(term: Term) -> Term:
    _require_term(term)
    return _normalize(term, {})
