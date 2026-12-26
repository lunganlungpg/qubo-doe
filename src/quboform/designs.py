"""Designs as a choice among candidates.

Counting how often two treatments meet is quadratic in the usual 0/1 layout, and its square is
quartic. If whole blocks (or runs, or rows) are chosen from a list, the same count is linear
in the choice, and its square is a QUBO without extra variables.
"""

from __future__ import annotations

import itertools

import numpy as np

from .problem import Qubo, squares


def block_design(v: int, k: int, lam: int, repeat: bool = False) -> Qubo:
    """Balanced incomplete block design: every pair of v treatments meets in lam blocks of k.

    Variables: all C(v, k) blocks. repeat: allow a block to occur twice (doubles the variables).
    """
    pairs = list(itertools.combinations(range(v), 2))
    blocks = list(itertools.combinations(range(v), k)) * (2 if repeat else 1)
    if lam * (v - 1) % (k - 1) or lam * v * (v - 1) % (k * (k - 1)):
        raise ValueError("the necessary conditions for a balanced design are not met")
    A = np.array([[set(p) <= set(b) for b in blocks] for p in pairs], float)
    want = np.full(len(pairs), float(lam))
    Q, c = squares(A, want)

    def check(design):
        n = np.zeros((v, v), int)
        for b in design:
            n[np.ix_(b, b)] += 1
        return bool(np.all(n[np.triu_indices(v, 1)] == lam))

    return Qubo(
        Q,
        c,
        0.0,
        lambda y: [blocks[i] for i in np.where(y)[0]],
        check,
        f"BIBD({v},{k},{lam})",
        (A, want),
    )


def resolvable_design(v: int, k: int, classes: int) -> Qubo:
    """Blocks in classes: each treatment once per class, each pair at most once overall.

    Variables: (block, class). With classes = (v - 1) / (k - 1) every pair meets exactly once.
    """
    if v % k:
        raise ValueError("v must be a multiple of k")
    blocks = list(itertools.combinations(range(v), k))
    n = len(blocks)
    pairs = list(itertools.combinations(range(v), 2))
    P = np.array([[set(p) <= set(b) for b in blocks] for p in pairs], float)
    T = np.array([[t in b for b in blocks] for t in range(v)], float)
    # each treatment exactly once in every class
    A = np.zeros((v * classes, n * classes))
    for c in range(classes):
        A[c * v : (c + 1) * v, c * n : (c + 1) * n] = T
    Q, off = squares(A, np.ones(v * classes))
    # two chosen blocks must not share a pair: common pairs cost 1 for each occurrence
    M = P.T @ P
    np.fill_diagonal(M, 0)
    Q += (
        np.kron(np.ones((classes, classes)), M) / 2
        + np.kron(
            np.ones((classes, classes)) - np.eye(classes), np.diag(np.full(n, k * (k - 1) / 2))
        )
        / 2
    )

    def decode(y):
        y = np.asarray(y).reshape(classes, n)
        return [[blocks[i] for i in np.where(row)[0]] for row in y]

    def check(design):
        seen: set = set()
        for c in design:
            if sorted(t for b in c for t in b) != list(range(v)):
                return False
            for b in c:
                for p in itertools.combinations(b, 2):
                    if p in seen:
                        return False
                    seen.add(p)
        return True

    demands = None
    if classes * (k - 1) == v - 1:  # then every pair meets exactly once
        A = np.vstack([A, np.tile(P, classes)])
        demands = (A, np.ones(len(A)))
    return Qubo(Q, off, 0.0, decode, check, f"resolvable({v},{k},{classes})", demands)


def orthogonal_array(runs: int, levels: tuple[int, ...], strength: int = 2) -> Qubo:
    """Orthogonal array without repeated runs, as a choice among all level combinations.

    Demand: every combination of levels of any `strength` factors occurs equally often.
    """
    points = np.array(list(itertools.product(*(range(s) for s in levels))))
    rows, want = [], []
    for S in itertools.combinations(range(len(levels)), strength):
        cells = np.prod([levels[j] for j in S])
        if runs % cells:
            raise ValueError(f"{runs} runs cannot be balanced over {cells} combinations")
        for combo in itertools.product(*(range(levels[j]) for j in S)):
            rows.append(np.all(points[:, S] == combo, axis=1))
            want.append(runs / cells)
    A, want = np.array(rows, float), np.array(want, float)
    Q, c = squares(A, want)

    def check(D):
        for S in itertools.combinations(range(len(levels)), strength):
            n = np.unique(D[:, S], axis=0, return_counts=True)[1]
            if len(n) != np.prod([levels[j] for j in S]) or np.ptp(n):
                return False
        return len(D) == runs

    text = "x".join(map(str, levels))
    return Qubo(
        Q,
        c,
        0.0,
        lambda y: points[np.asarray(y).astype(bool)],
        check,
        f"OA({runs},{text},{strength})",
        (A, want),
    )


def neighbour_design(v: int, blocks: int) -> Qubo:
    """Complete blocks in a line in which all pairs of treatments are neighbours equally often.

    Variables: all orders of the treatments, one of each pair of mirror images.
    """
    total = blocks * (v - 1)
    pairs = list(itertools.combinations(range(v), 2))
    if total % len(pairs):
        raise ValueError(f"{total} neighbourhoods cannot be shared equally by {len(pairs)} pairs")
    orders = [p for p in itertools.permutations(range(v)) if p[0] < p[-1]]
    A = np.zeros((len(pairs), len(orders)))
    at = {p: i for i, p in enumerate(pairs)}
    for j, p in enumerate(orders):
        for x, y in itertools.pairwise(p):
            A[at[min(x, y), max(x, y)], j] += 1
    want = total // len(pairs)
    b = np.full(len(pairs), float(want))
    Q, c = squares(A, b)

    def check(design):
        n = dict.fromkeys(pairs, 0)
        for p in design:
            for i, j in itertools.pairwise(p):
                n[min(i, j), max(i, j)] += 1
        return set(n.values()) == {want}

    return Qubo(
        Q,
        c,
        0.0,
        lambda y: [orders[i] for i in np.where(y)[0]],
        check,
        f"neighbours({v},{blocks})",
        (A, b),
    )


def latin_hypercube(n: int, k: int = 2, power: int = 10, penalty: float = 10.0) -> Qubo:
    """Space-filling Latin hypercube: n points on an n^k grid, one in every slice.

    The energy adds (smallest useful distance / distance)^power over all pairs of points, which
    approaches the maximin criterion for a large power, and a penalty for wrong slices. Unlike
    the exact designs this needs a compromise: a small penalty gives points that share a
    slice, a large one hides the distances from the solver.
    """
    if n**k > 4096:
        raise ValueError("more than 4096 candidate points")
    points = np.array(list(itertools.product(range(n), repeat=k)))
    d = np.sqrt(((points[:, None] - points[None]) ** 2).sum(-1)).astype(float)
    scale = max(1.0, (n ** (k - 1)) ** (1 / k))  # order of the best smallest distance
    with np.errstate(divide="ignore"):
        E = np.where(d > 0, (scale / np.maximum(d, 1e-9)) ** power, 0.0)
    # two points in one slice are forbidden anyway: do not let them dominate the scale
    clash = (points[:, None] == points[None]).any(-1)
    E[clash] = 0
    E = np.minimum(E, 50.0)
    A = np.array([points[:, j] == a for j in range(k) for a in range(n)], float)
    Q, c = squares(A, np.ones(n * k), penalty)

    def check(D):
        return D.shape == (n, k) and all(len(set(col)) == n for col in D.T)

    return Qubo(
        Q + E / 2, c, None, lambda y: points[np.asarray(y).astype(bool)], check, f"LHD({n},{k})"
    )


def smallest_distance(D) -> float:
    D = np.asarray(D, float)
    d = np.sqrt(((D[:, None] - D[None]) ** 2).sum(-1))
    return float(d[np.triu_indices(len(D), 1)].min())
