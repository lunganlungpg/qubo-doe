"""Worked examples. `python examples/run.py` rewrites results/ and assets/.

--quick runs small versions and does not touch the stored files.
"""

import sys
import time

import figstyle as fs
import numpy as np

import quboform as Q

QUICK = "--quick" in sys.argv
if QUICK:
    fs.save = lambda fig, name: fs.plt.close(fig)
    fs.table = lambda name, rows, digits=5: print(name, rows[0])

LIMIT = 2.0 if QUICK else 10.0  # seconds for each attempt
SOLVERS = {
    "tempering": lambda q, r: Q.tempering(q, 400, 24, r),
    "annealing": lambda q, r: Q.annealing(q, 200, 32, r, first=True),
    "bifurcation": lambda q, r: Q.bifurcation(q, 3000, 32, r, first=True),
}


def first_solution(q, solve, seed):
    """Seconds until a correct design is found, with restarts. inf after the limit."""
    rng, start = np.random.default_rng(seed), time.perf_counter()
    while time.perf_counter() - start < LIMIT:
        if q.solved(solve(q, rng).y):
            return time.perf_counter() - start
    return np.inf


def benchmark():
    problems = [
        Q.block_design(7, 3, 1), Q.block_design(9, 3, 1), Q.orthogonal_array(12, (2,) * 5, 2),
    ]  # fmt: skip
    if not QUICK:
        problems += [
            Q.orthogonal_array(16, (2,) * 6, 3), Q.orthogonal_array(9, (3,) * 4, 2), Q.neighbour_design(5, 5),
            Q.neighbour_design(6, 3), Q.resolvable_design(9, 3, 4), Q.block_design(10, 4, 2), Q.block_design(13, 3, 1),
            Q.block_design(15, 3, 1), Q.orthogonal_array(20, (2,) * 7, 2),
        ]  # fmt: skip
    Q.integer_program(problems[0])  # loads scipy, so that the first time is not too long
    rows = []
    for q in problems:
        row = dict(design=q.name, variables=q.size, coupled_pairs=100 * q.density())
        for name, solve in SOLVERS.items():
            t = [first_solution(q, solve, s) for s in range(2 if QUICK else 5)]
            row[name] = float(np.median(t))
            row[f"{name}_solved"] = int(np.isfinite(t).sum())
        t = time.perf_counter()
        exact = Q.integer_program(q)
        row["integer_program"] = time.perf_counter() - t
        assert q.solved(exact.y)
        rows.append(row)
        print(row, flush=True)
    return rows


def exchange(n, k, seconds, rng, power=10):
    """The usual search: swap two levels of one factor while the points move apart."""
    best, bestD, start, up = np.inf, None, time.perf_counter(), np.triu_indices(n, 1)
    value = lambda D: float((((D[:, None] - D[None]) ** 2).sum(-1)[up] ** (-power / 2)).sum())  # noqa: E731
    while time.perf_counter() - start < seconds:
        D = np.array([rng.permutation(n) for _ in range(k)]).T.astype(float)
        v, moved = value(D), True
        while moved:
            moved = False
            for j in range(k):
                for a in range(n):
                    for b in range(a + 1, n):
                        D[[a, b], j] = D[[b, a], j]
                        w = value(D)
                        if w < v - 1e-12:
                            v, moved = w, True
                        else:
                            D[[a, b], j] = D[[b, a], j]
        if v < best:
            best, bestD = v, D.copy()
    return best, bestD


def hypercubes():
    rows = []
    for n, k in (
        ((6, 2), (8, 2)) if QUICK else ((6, 2), (8, 2), (10, 2), (12, 2), (14, 2), (6, 3), (7, 3))
    ):
        up, row = np.triu_indices(n, 1), dict(points=n, factors=k, variables=n**k)
        phi = lambda D: float((((D[:, None] - D[None]) ** 2).sum(-1)[up] ** (-5.0)).sum())  # noqa: B023, E731
        seconds = 0.5 if QUICK else 5.0
        _, D = exchange(n, k, seconds, np.random.default_rng(0))
        row["exchange_distance2"] = round(Q.smallest_distance(D) ** 2)
        reference = phi(D)
        for penalty in (3.0, 10.0, 30.0):
            q, rng, start, best = (
                Q.latin_hypercube(n, k, penalty=penalty),
                np.random.default_rng(0),
                time.perf_counter(),
                None,
            )
            good = total = 0
            while time.perf_counter() - start < seconds:
                a = Q.annealing(q, 300, 32, rng)
                total += 1
                if q.solved(a.y):
                    good += 1
                    E = q.decode(a.y).astype(float)
                    if best is None or phi(E) < phi(best):
                        best = E
            row[f"penalty_{penalty:g}_distance2"] = (
                round(Q.smallest_distance(best) ** 2) if best is not None else "none"
            )
            row[f"penalty_{penalty:g}_criterion"] = (
                phi(best) / reference if best is not None else "none"
            )
            row[f"penalty_{penalty:g}_valid"] = 100 * good / total
        rows.append(row)
    return rows


def main():
    rows = benchmark()
    fs.table("benchmark", rows, 3)
    fs.table("hypercubes", hypercubes(), 4)
    draw(rows)


def draw(rows):
    fig, ax = fs.plt.subplots(1, 2, figsize=(10.5, 4.3), width_ratios=[1, 1.35])
    q = Q.block_design(7, 3, 1)
    M = q.Q.copy()
    m = np.abs(M).max()
    ax[0].imshow(M, cmap="RdBu_r", vmin=-m, vmax=m)
    ax[0].set_title("QUBO of the (7, 3, 1) design, 35 variables", fontsize=10)
    ax[0].set(xticks=[], yticks=[])
    ax[0].grid(False)
    y = np.arange(len(rows))[::-1]
    for key, color, mark, label in (
        ("bifurcation", fs.GREY, "x", "simulated bifurcation"), ("annealing", fs.ORANGE, "^", "simulated annealing"),
        ("tempering", fs.BLUE, "o", "parallel tempering"), ("integer_program", fs.GREEN, "s", "integer program, no QUBO"),
    ):  # fmt: skip
        t = np.array([r[key] for r in rows])
        ok = np.isfinite(t)
        ax[1].plot(t[ok], y[ok], mark, color=color, label=label, ms=6)
        ax[1].plot(np.full((~ok).sum(), 25), y[~ok], mark, color=color, ms=6, alpha=0.5)
    ax[1].axvspan(14, 45, color="#f1f0ec", lw=0)
    ax[1].text(25, len(rows) - 0.35, "not found\nin 10 s", ha="center", va="bottom", fontsize=8)
    ax[1].set_xscale("log")
    ax[1].set(
        xlabel="seconds to the first correct design (median of 5)",
        xlim=(5e-4, 45),
        ylim=(-0.6, len(rows) + 0.6),
    )
    ax[1].set_yticks(y, [f"{r['design']}  ·  {r['variables']}" for r in rows], fontsize=8.5)
    ax[1].legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2)
    fs.save(fig, "qubo")


if __name__ == "__main__":
    main()
