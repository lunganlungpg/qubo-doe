![qubo-doe](assets/banner.svg)

[![tests](https://github.com/lunganlungpg/qubo-doe/actions/workflows/tests.yml/badge.svg)](https://github.com/lunganlungpg/qubo-doe/actions/workflows/tests.yml)

Quantum annealers and Ising machines minimise one kind of function: a quadratic form in zeros and ones. This package writes balanced incomplete block designs, resolvable designs, orthogonal arrays, neighbour-balanced designs and maximin Latin hypercubes in that form, checks the translation, and solves it with simulated bifurcation, simulated annealing or parallel tempering. It also shows what the same problems cost without the translation.

**[Watch a design being solved in the browser](https://lunganlungpg.github.io/qubo-doe/)** · [Maths](docs/methods.md)

![The QUBO of a block design, and the time to the first correct design for four methods](assets/qubo.svg)

## Quick start

```bash
git clone https://github.com/lunganlungpg/qubo-doe
cd qubo-doe
pip install -e ".[dev]"
pytest
python examples/run.py      # rebuilds results/ and assets/
```

```python
import numpy as np
import quboform as Q

q = Q.block_design(9, 3, 1)  # 9 treatments, blocks of 3, every pair meets once
a = Q.tempering(q, rng=np.random.default_rng(0))
print(a.energy, q.solved(a.y))  # 0.0 True
print(q.decode(a.y))  # the 12 blocks

J, h, c = q.ising()  # spins -1/+1, for an Ising machine
terms = q.terms()  # {(i, j): coefficient}, the format that annealing software takes
print(q.size, f"{100 * q.density():.0f} %")  # 84 variables, share of coupled pairs

x = Q.orthogonal_array(12, (2, 2, 2, 2, 2), strength=2)
print(x.decode(Q.annealing(x, rng=np.random.default_rng(0)).y).shape)  # (12, 5)
```

## What came out

Median seconds to the first correct design on two processor cores, five attempts each, at most 10 seconds:

| Design | Variables | Simulated bifurcation | Simulated annealing | Parallel tempering | Integer program |
| --- | ---: | ---: | ---: | ---: | ---: |
| BIBD(7, 3, 1) | 35 | 0.036 | 0.043 | 0.001 | **0.005** |
| BIBD(9, 3, 1) | 84 | 0.093 | 0.14 | 0.005 | **0.005** |
| OA(12, 2×2×2×2×2, 2) | 32 | 0.035 | 0.033 | 0.005 | **0.007** |
| OA(16, 2×2×2×2×2×2, 3) | 64 | 0.067 | 0.065 | 0.011 | **0.008** |
| OA(9, 3×3×3×3, 2) | 81 | 0.090 | 0.088 | 0.007 | **0.006** |
| neighbours(5, 5) | 60 | 0.13 | 0.048 | 0.002 | **0.006** |
| neighbours(6, 3) | 360 | – | 0.41 | 0.039 | **0.012** |
| resolvable(9, 3, 4) | 336 | – | 0.48 | 0.027 | **0.012** |
| BIBD(10, 4, 2) | 210 | – | 0.34 | 0.090 | **0.006** |
| BIBD(13, 3, 1) | 286 | 3.03 | 0.69 | 0.22 | **0.009** |
| BIBD(15, 3, 1) | 455 | – | 1.21 | 0.65 | **0.010** |
| OA(20, 2×2×2×2×2×2×2, 2) | 128 | – | 5.98 | 6.89 | **0.015** |

“–” means not found within the time limit.

- **The translation is exact.** Energy 0 means that all demands are met, and nothing else has energy 0. The tests go through all $2^n$ states of the small problems and compare with an independent check of the design.
- **For these designs a QUBO is a detour.** The demands are linear equations. HiGHS, a free integer programming solver, takes them directly and needs 0.005 to 0.015 seconds for every design in the table. Squaring them hides the structure that such a solver uses.
- **Parallel tempering was the most reliable QUBO solver,** simulated bifurcation the least: it failed on five of the twelve problems. Bifurcation needs only matrix products, so it gains more from a graphics card than the others. That was not tested here.
- **The problems are dense.** Between 8 and 94 % of all pairs of variables are coupled, and only the block designs with many treatments are sparse. Annealers with sparse wiring need chains of physical bits for each variable, which uses up most of their size.
- **Latin hypercubes need a compromise.** The distances compete with the penalty for wrong slices. With annealing for 5 seconds, a penalty of 3 gave no valid design in two of seven cases, and 30 gave poor distances from 12 points on. The default of 10 was always valid. A plain exchange of levels within columns, with the same time, was as good in four cases and better in the other three (12 points in 2 factors, 6 and 7 points in 3), and it needs no penalty at all.

```mermaid
flowchart LR
  D[Demand: every pair meets once] --> L[Linear equations A y = b]
  L --> S["Squares: |A y - b|²"]
  S --> Q[QUBO matrix]
  Q --> I[Ising form, terms for annealers]
  Q --> C[Bifurcation, annealing, tempering]
  L --> M[Integer program]
  C --> V[Independent check of the design]
  M --> V
```

## When to use it

- You have access to an annealer or an Ising machine and want test problems with known answers and an exact checker.
- Your criterion is itself a sum over pairs (space-filling designs, distances between plots, similarity of blocks), so that no equations exist.
- You want to add soft wishes to a design as further quadratic terms.

For a plain balanced design, use a table, a construction or an integer program.

## Limits

- All candidate blocks or runs are variables. Their number grows quickly: blocks of 4 from 16 treatments are already 1820.
- No graphics card and no quantum hardware was used. `terms()` and `ising()` give the standard forms, but no vendor's software was called.
- Runs and blocks can occur only once, except with `block_design(..., repeat=True)`.
- An energy above 0 does not prove that no design exists.

## References

- Goto, H., Tatsumura, K. and Dixon, A. R. (2019). Combinatorial optimization by simulating adiabatic bifurcations in nonlinear Hamiltonian systems. *Science Advances* 5, eaav2372.
- Goto, H. et al. (2021). High-performance combinatorial optimization based on classical mechanics. *Science Advances* 7, eabe7953.
- Huangfu, Q. and Hall, J. A. J. (2018). Parallelizing the dual revised simplex method. *Mathematical Programming Computation* 10, 119–142.
- Hukushima, K. and Nemoto, K. (1996). Exchange Monte Carlo method and application to spin glass simulations. *Journal of the Physical Society of Japan* 65, 1604–1608.
- Lucas, A. (2014). Ising formulations of many NP problems. *Frontiers in Physics* 2, 5.
- Morris, M. D. and Mitchell, T. J. (1995). Exploratory designs for computational experiments. *Journal of Statistical Planning and Inference* 43, 381–402.

MIT licence. To cite, see [CITATION.cff](CITATION.cff).
