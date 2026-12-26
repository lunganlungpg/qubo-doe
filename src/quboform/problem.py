"""Quadratic unconstrained binary optimisation, and squares of linear demands."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Qubo:
    """Minimise y'Qy + offset over y in {0, 1}^n. Q is symmetric.

    demands: the linear equations behind the squares, for solvers that prefer them.
    target: the energy of a perfect solution, if it is known (0 for exact designs).
    decode: turns a solution into a design. check: is this design what was asked for?
    """

    Q: np.ndarray
    offset: float = 0.0
    target: float | None = None
    decode: Callable[[np.ndarray], object] = field(default=lambda y: np.where(y)[0], repr=False)
    check: Callable[[object], bool] = field(default=lambda d: True, repr=False)
    name: str = ""
    demands: tuple[np.ndarray, np.ndarray] | None = field(default=None, repr=False)  # A y = b

    def __post_init__(self):
        self.Q = (np.asarray(self.Q, float) + np.asarray(self.Q, float).T) / 2

    @property
    def size(self) -> int:
        return len(self.Q)

    def energy(self, y) -> np.ndarray:
        """Energy of one solution, or of many (one in each row)."""
        y = np.asarray(y, float)
        return np.sum((y @ self.Q) * y, -1) + self.offset

    def solved(self, y) -> bool:
        good = self.target is None or abs(float(self.energy(y)) - self.target) < 1e-6
        return bool(good and self.check(self.decode(np.asarray(y))))

    def ising(self) -> tuple[np.ndarray, np.ndarray, float]:
        """(J, h, c) with energy s'Js + h's + c for spins s = 2y - 1; J has a zero diagonal."""
        J = self.Q / 4
        c = self.offset + J.sum() + np.trace(J)
        h = 2 * J.sum(1)
        J = J - np.diag(np.diag(J))
        return J, h, float(c)

    def density(self) -> float:
        """Share of the pairs of variables that are coupled."""
        n = self.size
        return float(np.count_nonzero(np.triu(self.Q, 1)) / max(1, n * (n - 1) / 2))

    def terms(self) -> dict[tuple[int, int], float]:
        """{(i, j): coefficient} with i <= j, the format that annealing libraries read."""
        U = np.triu(self.Q, 1) * 2 + np.diag(np.diag(self.Q))
        return {(int(i), int(j)): float(U[i, j]) for i, j in zip(*np.nonzero(U))}


def squares(A, b, weight=None) -> tuple[np.ndarray, float]:
    """(Q, offset) of the sum of w_i (A_i y - b_i)^2 for y in {0, 1}^n.

    Every demand that is linear in the choice becomes quadratic by squaring. The energy is 0
    if and only if all demands are met.
    """
    A, b = np.atleast_2d(np.asarray(A, float)), np.atleast_1d(np.asarray(b, float))
    w = np.ones(len(b)) if weight is None else np.broadcast_to(np.asarray(weight, float), b.shape)
    Q = A.T @ (w[:, None] * A)
    Q[np.diag_indices_from(Q)] -= 2 * A.T @ (w * b)  # y = y^2
    return Q, float(np.sum(w * b * b))


def fix(q: Qubo, chosen: Sequence[int]) -> Qubo:
    """Set some variables to 1 (for example the first block, to break the symmetry)."""
    chosen = sorted(set(chosen))
    rest = np.setdiff1d(np.arange(q.size), chosen)
    Q = q.Q[np.ix_(rest, rest)].copy()
    Q[np.diag_indices_from(Q)] += 2 * q.Q[np.ix_(rest, chosen)].sum(1)

    def full(y):
        out = np.zeros(q.size, int)
        out[rest] = y
        out[chosen] = 1
        return out

    demands = None
    if q.demands is not None:  # the chosen variables have already met a part of the demands
        A, b = q.demands
        demands = (A[:, rest], b - A[:, chosen].sum(1))
    return Qubo(Q, q.offset + q.Q[np.ix_(chosen, chosen)].sum(), q.target,
                lambda y: q.decode(full(y)), q.check, q.name, demands)  # fmt: skip
