# Methods

## From demands to a quadratic form

List all candidates: all blocks, all runs, all orders of the treatments. The variable $y_j \in \lbrace 0, 1\rbrace $ says whether candidate $j$ is used. For the designs here every demand is a linear equation $a_i^\top y = b_i$. The energy is the sum of the squared misses,

$$E(y) = \sum_i w_i (a_i^\top y - b_i)^2 = y^\top Q y + c, \qquad Q = A^\top W A - 2\thinspace \mathrm{diag}(A^\top W b), \qquad c = b^\top W b,$$

where $y_j^2 = y_j$ moves the linear part to the diagonal. All weights are positive, so $E(y) \ge 0$, and $E(y) = 0$ if and only if $y$ is a correct design. The minimum is therefore known in advance, which is rare for problems of this kind and makes success easy to recognise.

| Design | Variables | Demands |
| --- | --- | --- |
| Balanced incomplete blocks $(v, k, \lambda)$ | all $\binom vk$ blocks | every pair of treatments in $\lambda$ blocks |
| Resolvable design | (block, class) | every treatment once in each class; two chosen blocks share at most one treatment |
| Orthogonal array | all level combinations | every combination of levels of any $t$ factors in $n / \prod s_j$ runs |
| Neighbour balance | orders of the treatments, mirror images counted once | every pair adjacent equally often |

**Replication needs no extra term.** If every pair meets $\lambda$ times, then a treatment with $r$ blocks satisfies $r(k-1) = \lambda(v-1)$, so $r$ is the same for all.

**Resolvable designs.** The second demand is not an equation but a ban on pairs of blocks. It goes directly into $Q$: two blocks with $m$ common pairs cost $m$ if both are chosen, and the same block in two classes costs its number of pairs. If the number of classes is $(v-1)/(k-1)$, counting shows that every pair must meet exactly once, and the ban becomes an equation again. `integer_program` uses this.

**Why whole blocks?** One variable for each (treatment, block) looks more natural and needs fewer variables. But then "a pair meets" is a product of two variables, its square has degree four, and extra variables and penalties are needed to bring it back to degree two.

## Latin hypercubes

The variables are the points of the $n^k$ grid. Every slice must hold one point (equations as above, with weight $\rho$), and close points cost energy (Morris and Mitchell 1995):

$$E(y) = \sum_{i<j} \left(\frac{s}{d_{ij}}\right)^{p} y_i y_j + \rho \sum_{\text{slices}} \Bigl(\sum_{i \in \text{slice}} y_i - 1\Bigr)^2 , \qquad s = n^{(k-1)/k} .$$

For large $p$ the first sum is ruled by the smallest distance. Here the minimum is not known, and $\rho$ matters: if it is too small, two points in one slice cost less than the distance they gain; if it is large, the solver sees mainly the penalty. Distances of points in the same slice are left out, since these pairs are banned anyway.

## Ising form

With spins $s_i = 2y_i - 1$ the energy is $s^\top J s + h^\top s + c'$ with

$$J = \tfrac14 (Q - \mathrm{diag}\thinspace Q), \qquad h = \tfrac12 Q \mathbf 1 , \qquad c' = c + \tfrac14 \mathbf 1^\top Q \mathbf 1 + \tfrac14 \mathrm{tr}\thinspace Q .$$

## Solvers

- **Simulated annealing.** Single flips, accepted with probability $\min(1, e^{-\Delta E / T})$, while $T$ falls geometrically. The change of energy for every flip is kept up to date, so a flip costs one row of $Q$. Many copies run at once.
- **Parallel tempering.** The copies stay at fixed temperatures and neighbouring copies are exchanged with probability $\min\bigl(1, e^{(1/T_a - 1/T_b)(E_a - E_b)}\bigr)$.
- **Simulated bifurcation.** Each spin is a particle with position $x_i$ and momentum $p_i$. A pump $a(t)$ rises from 0 to 1:

$$\dot p_i = -(1 - a(t))\thinspace  x_i - c_0 \frac{\partial E}{\partial x_i}, \qquad \dot x_i = p_i ,$$

  with walls at $\pm 1$ that absorb the momentum. The ballistic form uses $x$ in the gradient, the discrete form $\mathrm{sign}(x)$. The field $h$ enters as one more spin that is always 1. The ballistic form with step 1 worked best on these problems and is the default.
- **Integer program.** HiGHS gets $A y = b$, $y \in \lbrace 0,1\rbrace ^N$, and no objective.

**Time to solution.** If one attempt of duration $\tau$ succeeds with probability $p$, then $\tau \ln(0.01) / \ln(1 - p)$ is the time after which success is 99 % certain. `Answer.time_to_solution` reports it. The table in the README instead shows measured times with restarts.

## Checks

- $y^\top Q y + c$ equals the sum of squared misses for random equations and random $y$.
- The QUBO, the Ising form and the list of terms have the same energy.
- All $2^{n}$ states of the smaller problems (random states and the solution for the larger one): energy 0 if and only if the design passes the independent check.
- The Fano plane and the four classes of the affine plane of order 3 have energy 0; a change of one class does not.
- All solvers find small designs, and their energies agree with a full search on random matrices.
- The Latin hypercube energy equals the criterion computed from the coordinates.
