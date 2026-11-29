from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

Simplex: TypeAlias = tuple[int, ...]
Matrix: TypeAlias = NDArray[np.float64]


def _require_simplex(simplex: object) -> Simplex:
    if not isinstance(simplex, tuple):
        raise TypeError(f"simplex must be a tuple, got {type(simplex).__name__}")
    if not simplex:
        raise ValueError("simplex must have at least one vertex")
    for vertex in simplex:
        if not isinstance(vertex, int) or isinstance(vertex, bool) or vertex < 0:
            raise TypeError(f"vertices must be non-negative ints, got {vertex!r}")
    if any(a >= b for a, b in zip(simplex, simplex[1:])):
        raise ValueError(f"simplex vertices must be strictly increasing: {simplex}")
    return simplex


def faces(simplex: Simplex) -> frozenset[Simplex]:
    _require_simplex(simplex)
    return frozenset(
        combo for size in range(1, len(simplex) + 1) for combo in combinations(simplex, size)
    )


def _rank_gf2(matrix: NDArray[np.uint8]) -> int:
    work = matrix.copy() % 2
    rows, cols = work.shape
    rank = 0
    for col in range(cols):
        pivots = np.nonzero(work[rank:, col])[0]
        if pivots.size == 0:
            continue
        pivot = rank + pivots[0]
        work[[rank, pivot]] = work[[pivot, rank]]
        eliminate = np.nonzero(work[:, col])[0]
        eliminate = eliminate[eliminate != rank]
        work[eliminate] ^= work[rank]
        rank += 1
        if rank == rows:
            break
    return rank


@dataclass(frozen=True)
class SimplicialComplex:
    simplices: frozenset[Simplex]

    def __post_init__(self) -> None:
        if not isinstance(self.simplices, frozenset):
            raise TypeError("simplices must be a frozenset")
        for simplex in self.simplices:
            _require_simplex(simplex)
        for simplex in self.simplices:
            missing = [face for face in faces(simplex) if face not in self.simplices]
            if missing:
                raise ValueError(f"complex is not closed under faces: {simplex} needs {missing[0]}")

    @classmethod
    def from_simplices(cls, simplices: Iterable[Simplex]) -> SimplicialComplex:
        closed: set[Simplex] = set()
        for simplex in simplices:
            closed.update(faces(_require_simplex(simplex)))
        return cls(frozenset(closed))

    def __len__(self) -> int:
        return len(self.simplices)

    @property
    def dimension(self) -> int:
        if not self.simplices:
            return -1
        return max(len(simplex) for simplex in self.simplices) - 1

    def of_dimension(self, k: int) -> tuple[Simplex, ...]:
        if not isinstance(k, int) or isinstance(k, bool):
            raise TypeError(f"dimension must be an int, got {type(k).__name__}")
        return tuple(sorted(s for s in self.simplices if len(s) == k + 1))

    def insert(self, simplex: Simplex) -> SimplicialComplex:
        return SimplicialComplex(self.simplices | faces(_require_simplex(simplex)))

    def remove(self, simplex: Simplex) -> SimplicialComplex:
        _require_simplex(simplex)
        if simplex not in self.simplices:
            raise ValueError(f"simplex {simplex} is not in the complex")
        doomed = {s for s in self.simplices if set(simplex) <= set(s)}
        return SimplicialComplex(self.simplices - doomed)

    def euler_characteristic(self) -> int:
        return sum((-1) ** (k) * len(self.of_dimension(k)) for k in range(self.dimension + 1))


def boundary(complex_: SimplicialComplex, k: int) -> Matrix:
    upper = complex_.of_dimension(k)
    lower = complex_.of_dimension(k - 1)
    index = {simplex: row for row, simplex in enumerate(lower)}
    matrix = np.zeros((len(lower), len(upper)))
    for column, simplex in enumerate(upper):
        for position, vertex in enumerate(simplex):
            face = simplex[:position] + simplex[position + 1 :]
            matrix[index[face], column] = (-1) ** position
    return matrix


def betti_numbers(complex_: SimplicialComplex, field: str = "gf2") -> tuple[int, ...]:
    if field not in ("gf2", "rational"):
        raise ValueError(f"field must be 'gf2' or 'rational', got {field!r}")
    if complex_.dimension < 0:
        return ()
    ranks = [0] * (complex_.dimension + 2)
    for k in range(1, complex_.dimension + 1):
        matrix = boundary(complex_, k)
        if matrix.size == 0:
            continue
        if field == "gf2":
            ranks[k] = _rank_gf2(matrix.astype(np.uint8))
        else:
            ranks[k] = int(np.linalg.matrix_rank(matrix))
    sizes = [len(complex_.of_dimension(k)) for k in range(complex_.dimension + 1)]
    return tuple(sizes[k] - ranks[k] - ranks[k + 1] for k in range(complex_.dimension + 1))


def hodge_laplacian(complex_: SimplicialComplex, k: int) -> Matrix:
    if k < 0 or k > complex_.dimension:
        raise ValueError(f"dimension {k} is outside the complex")
    size = len(complex_.of_dimension(k))
    lower = boundary(complex_, k) if k > 0 else np.zeros((0, size))
    upper = boundary(complex_, k + 1) if k < complex_.dimension else np.zeros((size, 0))
    return lower.T @ lower + upper @ upper.T
