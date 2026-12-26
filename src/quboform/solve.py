"""Three solvers that work on many copies at once, and an exact one for comparison."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .problem import Qubo


@dataclass
class Answer:
    y: np.ndarray  # best solution
    energy: float
    energies: np.ndarray  # best energy of every copy
    success: float  # share of copies that reached the target (nan if there is no target)
    seconds: float
    impossible: bool = False  # proven by `integer_program`: no solution meets the demands

    def time_to_solution(self, sure: float = 0.99) -> float:
        """Expected seconds until one copy has succeeded with this probability.

        One copy is charged its share of the run time.
        """
        p, one = self.success, self.seconds / len(self.energies)
        if not p > 0:
            return float("inf")
        return one if p >= sure else float(one * np.log(1 - sure) / np.log(1 - p))


def _finish(q: Qubo, Y: np.ndarray, start: float) -> Answer:
    E = q.energy(Y)
    i = int(E.argmin())
    ok = np.nan if q.target is None else float(np.mean(np.abs(E - q.target) < 1e-6))
    return Answer(Y[i].astype(int), float(E[i]), E, ok, time.perf_counter() - start)


def bifurcation(
    q: Qubo,
    steps: int = 3000,
    copies: int = 64,
    rng=None,
    dt: float = 1.0,
    discrete: bool = False,
    first: bool = False,
) -> Answer:
    """Simulated bifurcation (Goto et al. 2021) in its discrete or ballistic form.

    Every spin is a particle between two walls at -1 and 1. A slowly rising pump pushes the
    particles to the walls while the couplings pull them. Each step is one matrix product,
    so the method suits graphics cards; here it runs on the processor.
    first: stop as soon as one copy has reached the target.
    """
    start = time.perf_counter()
    rng = rng or np.random.default_rng()
    J, h, _ = q.ising()
    n = q.size
    # the field as one more spin that is always 1; forces are minus the gradient of the energy
    K = np.zeros((n + 1, n + 1))
    K[:n, :n], K[:n, n], K[n, :n] = -2 * J, -h, -h
    sd = np.sqrt((K**2).sum() / (n * (n + 1))) or 1.0
    c0 = 0.5 / (sd * np.sqrt(n + 1))
    x = rng.uniform(-0.1, 0.1, (copies, n + 1))
    p = rng.uniform(-0.1, 0.1, (copies, n + 1))
    best, low = (x[:, :n] > 0).astype(float), np.full(copies, np.inf)
    for s in range(steps):
        a = s / steps
        f = np.sign(x) if discrete else x
        f[:, n] = 1.0
        p += dt * (-(1 - a) * x + c0 * (f @ K))
        x += dt * p
        hit = np.abs(x) > 1
        x[hit] = np.sign(x[hit])
        p[hit] = 0
        if s % 10 == 9 or s == steps - 1:
            Y = (x[:, :n] * np.where(x[:, n:] < 0, -1, 1) > 0).astype(float)
            E = q.energy(Y)
            better = E < low
            best[better], low[better] = Y[better], E[better]
            if q.target is not None and (np.any if first else np.all)(low <= q.target + 1e-6):
                break
    return _finish(q, best, start)


def annealing(
    q: Qubo,
    sweeps: int = 300,
    copies: int = 64,
    rng=None,
    hot: float | None = None,
    cold: float | None = None,
    first: bool = False,
) -> Answer:
    """Simulated annealing with single flips. The temperature falls from hot to cold."""
    return _metropolis(q, sweeps, copies, rng, hot, cold, False, first)


def tempering(
    q: Qubo,
    sweeps: int = 300,
    copies: int = 64,
    rng=None,
    hot: float | None = None,
    cold: float | None = None,
    first: bool = True,
) -> Answer:
    """Parallel tempering: the copies stay at fixed temperatures and exchange their states."""
    return _metropolis(q, sweeps, copies, rng, hot, cold, True, first)


def _metropolis(q, sweeps, copies, rng, hot, cold, exchange, first) -> Answer:
    start = time.perf_counter()
    rng = rng or np.random.default_rng()
    n, W, d = q.size, 2 * q.Q, np.diag(q.Q).copy()
    W = W - np.diag(np.diag(W))
    steps = np.abs(W[W != 0])
    if q.target is None and steps.size:  # a mixture of penalties and a fine-grained criterion
        hot, cold = (
            hot or float(np.quantile(steps, 0.99)) / 2,
            cold or float(np.quantile(steps, 0.99)) / 400,
        )
    hot = hot or float(np.median(steps) if steps.size else 1) * 3
    cold = cold or float(steps.min() if steps.size else 1) / 6
    T = np.geomspace(hot, cold, copies if exchange else sweeps)
    Y = (rng.random((copies, n)) < 0.5).astype(float)
    F = Y @ W + d  # change of the energy if a variable goes from 0 to 1
    E = q.energy(Y)
    best, low = Y.copy(), E.copy()
    done = np.zeros(copies, bool)
    for s in range(sweeps):
        beta = 1 / T if exchange else np.full(copies, 1 / T[s])
        U = -np.log(rng.random((n, copies))) / beta
        for i in rng.permutation(n):
            sign = 1 - 2 * Y[:, i]
            change = sign * F[:, i]
            go = np.where(change < U[i])[0]
            if go.size:
                Y[go, i] += sign[go]
                E[go] += change[go]
                F[go] += sign[go, None] * W[i]
        better = E < low - 1e-9
        best[better], low[better] = Y[better], E[better]
        if q.target is not None:
            done |= low <= q.target + 1e-6
            if done.all() or (first and done.any()):
                break
        if exchange:
            for k in range(s % 2, copies - 1, 2):
                a = (beta[k] - beta[k + 1]) * (E[k] - E[k + 1])
                if a >= 0 or rng.random() < np.exp(a):
                    for Z in (Y, F):
                        Z[[k, k + 1]] = Z[[k + 1, k]]
                    E[[k, k + 1]] = E[[k + 1, k]]
    out = _finish(q, best, start)
    if exchange and q.target is not None:  # the copies work together: one success counts for all
        out.success = float(out.energy <= q.target + 1e-6)
        out.energies = out.energies[:1] * 0 + out.energy
    return out


def exhaustive(q: Qubo) -> Answer:
    """All 2^n solutions, for small problems only."""
    if q.size > 22:
        raise ValueError("more than 22 variables")
    start = time.perf_counter()
    best, low = None, np.inf
    for block in range(0, 2**q.size, 1 << 16):
        i = np.arange(block, min(block + (1 << 16), 2**q.size))
        Y = (i[:, None] >> np.arange(q.size)) & 1
        E = q.energy(Y)
        if E.min() < low:
            low, best = float(E.min()), Y[E.argmin()]
    return _finish(q, best[None].astype(float), start)


def integer_program(q: Qubo, limit: float = 60.0) -> Answer:
    """The same demands as linear equations for the exact solver HiGHS (needs scipy).

    If `impossible` is True, the solver has proven that no such design exists among the
    candidates. An energy above 0 without it only means that the time was too short.
    """
    from scipy.optimize import Bounds, LinearConstraint, milp

    if q.demands is None:
        raise ValueError("this problem has no linear demands")
    start = time.perf_counter()
    A, b = q.demands
    n = A.shape[1]
    r = milp(np.zeros(n), constraints=LinearConstraint(A, b, b), integrality=np.ones(n),
             bounds=Bounds(0, 1), options={"time_limit": limit})  # fmt: skip
    y = np.zeros(n) if r.x is None else np.round(r.x)
    out = _finish(q, y[None], start)
    out.impossible = r.status == 2
    return out
