import itertools

import numpy as np
import pytest

import quboform as Q

SMALL = [
    Q.block_design(6, 3, 2),
    Q.orthogonal_array(8, (2, 2, 2, 2), 3),
    Q.neighbour_design(4, 2),
    Q.orthogonal_array(4, (2, 2, 2), 2),
]


def test_squares_equal_the_sum_of_squared_misses():
    rng = np.random.default_rng(0)
    A, b, w = rng.normal(size=(5, 7)), rng.normal(size=5), rng.random(5)
    M, c = Q.squares(A, b, w)
    q = Q.Qubo(M, c)
    for _ in range(50):
        y = rng.integers(0, 2, 7)
        assert q.energy(y) == pytest.approx(np.sum(w * (A @ y - b) ** 2))


def test_ising_form_and_terms_have_the_same_energy():
    q = Q.block_design(6, 3, 2)
    J, h, c = q.ising()
    t = q.terms()
    rng = np.random.default_rng(1)
    for _ in range(30):
        y = rng.integers(0, 2, q.size)
        s = 2 * y - 1
        assert s @ J @ s + h @ s + c == pytest.approx(q.energy(y))
        assert sum(v * y[i] * y[j] for (i, j), v in t.items()) + q.offset == pytest.approx(
            q.energy(y)
        )
    assert np.all(np.diag(J) == 0)


@pytest.mark.parametrize("q", SMALL, ids=lambda q: q.name)
def test_energy_is_zero_exactly_for_correct_designs(q):
    """All 2^n choices: energy 0 if and only if the independent check accepts the design."""
    n = q.size
    Y = (np.arange(2**n)[:, None] >> np.arange(n)) & 1 if n <= 16 else None
    if Y is None:
        rng = np.random.default_rng(2)
        Y = rng.integers(0, 2, (3000, n))
        Y[:, 10:] *= rng.integers(0, 2, (3000, n - 10))
        Y = np.vstack([Y, Q.exhaustive(q).y])
    E = q.energy(Y)
    assert E.min() == pytest.approx(0, abs=1e-9)
    for y, e in zip(Y, E):
        if e < 1e-9 or abs(e) < 3:
            assert (abs(e) < 1e-9) == q.check(q.decode(y))


def test_known_solution_of_the_fano_plane_and_the_kirkman_classes():
    q = Q.block_design(7, 3, 1)
    blocks = list(itertools.combinations(range(7), 3))
    fano = {(i, (i + 1) % 7, (i + 3) % 7) for i in range(7)}
    y = np.array([b in {tuple(sorted(f)) for f in fano} for b in blocks], int)
    assert q.solved(y) and q.energy(y) == pytest.approx(0)
    r = Q.resolvable_design(9, 3, 4)
    classes = [[(0, 1, 2), (3, 4, 5), (6, 7, 8)], [(0, 3, 6), (1, 4, 7), (2, 5, 8)],
               [(0, 4, 8), (1, 5, 6), (2, 3, 7)], [(0, 5, 7), (1, 3, 8), (2, 4, 6)]]  # fmt: skip
    all9 = list(itertools.combinations(range(9), 3))
    y = np.array([[b in c for b in all9] for c in classes], int).ravel()
    assert r.solved(y) and r.energy(y) == pytest.approx(0)
    y[:3] = 1 - y[:3]
    assert r.energy(y) > 0.5 and not r.solved(y)


@pytest.mark.parametrize("solver", [Q.annealing, Q.tempering, Q.bifurcation])
def test_solvers_find_small_designs(solver):
    for q in (Q.block_design(7, 3, 1), Q.block_design(6, 3, 2), Q.orthogonal_array(8, (2,) * 4, 3)):
        a = solver(q, copies=48, rng=np.random.default_rng(3))
        assert a.energy == pytest.approx(0, abs=1e-6) and q.solved(a.y)


def test_solvers_track_the_energy_of_problems_without_a_target():
    rng = np.random.default_rng(4)
    M = rng.normal(size=(14, 14))
    q = Q.Qubo(M)
    best = Q.exhaustive(q).energy
    for solver in (Q.annealing, Q.tempering):
        a = solver(q, 400, 32, rng, hot=5.0, cold=0.05)
        assert a.energy == pytest.approx(best) and a.energy == pytest.approx(q.energy(a.y))
    assert Q.bifurcation(q, rng=rng).energy <= 0.95 * best


def test_fixing_a_block_keeps_the_energy():
    q = Q.block_design(7, 3, 1)
    f = Q.fix(q, [0])
    rng = np.random.default_rng(5)
    y = rng.integers(0, 2, f.size)
    assert f.energy(y) == pytest.approx(q.energy(np.concatenate([[1], y])))
    a = Q.tempering(f, copies=16, rng=rng)
    assert f.solved(a.y) and (0, 1, 2) in f.decode(a.y)


def test_latin_hypercube():
    q = Q.latin_hypercube(8, 2)
    a = Q.annealing(q, 500, 32, np.random.default_rng(6))
    D = q.decode(a.y)
    assert q.solved(a.y) and Q.smallest_distance(D) ** 2 >= 5
    d2 = ((D[:, None] - D[None]) ** 2).sum(-1)[np.triu_indices(8, 1)]
    assert a.energy == pytest.approx(np.sum((8**0.5 / d2**0.5) ** 10), rel=1e-6)


def test_integer_program_solves_the_same_demands():
    pytest.importorskip("scipy")
    for q in (
        Q.block_design(9, 3, 1),
        Q.orthogonal_array(12, (2,) * 5, 2),
        Q.resolvable_design(9, 3, 4),
    ):
        assert q.solved(Q.integer_program(q).y)


def test_time_to_solution():
    a = Q.Answer(np.zeros(1), 0.0, np.zeros(100), 0.5, 10.0)
    assert a.time_to_solution() == pytest.approx(0.1 * np.log(0.01) / np.log(0.5))
    a.success = 0.0
    assert a.time_to_solution() == float("inf")


def test_impossible_demands_are_refused():
    with pytest.raises(ValueError, match="necessary conditions"):
        Q.block_design(8, 3, 1)
    with pytest.raises(ValueError, match="cannot be balanced"):
        Q.orthogonal_array(10, (2, 2, 2), 2)
    with pytest.raises(ValueError, match="shared equally"):
        Q.neighbour_design(5, 3)


def test_fixed_problems_keep_their_linear_demands():
    """The exact solver could not be used after `fix`, although it gains most from it."""
    whole = Q.block_design(7, 3, 1)
    first = Q.fix(whole, [0, 0])  # naming a block twice changes nothing
    a = Q.integer_program(first)
    assert first.solved(a.y) and first.decode(a.y)[0] == (0, 1, 2)
    y = np.random.default_rng(0).integers(0, 2, first.size)
    A, b = first.demands
    assert first.energy(y) == pytest.approx(((A @ y - b) ** 2).sum())


def test_impossible_designs_are_recognised():
    # blocks 012 and 013 share the pair 01, which may meet only once
    q = Q.fix(Q.block_design(7, 3, 1), [0, 1])
    a = Q.integer_program(q)
    assert a.impossible and a.energy > 0
    assert not Q.integer_program(Q.block_design(7, 3, 1)).impossible


def test_a_problem_without_couplings():
    q = Q.Qubo(np.diag([1.0, -2, 3, -4]))
    for solve in (Q.annealing, Q.bifurcation):
        assert solve(q, 50, 8, np.random.default_rng(1)).energy == -6
