# Changelog

## Unreleased

- The live page is easier to read and to use: darker links, areas that scroll with the keyboard. It passes the axe-core check for WCAG 2.2 AA.

- `fix` keeps the linear demands, so the exact solver works after the first block is fixed.
- New: `integer_program(q).impossible` tells a design that provably does not exist from a search that ran out of time.
- Fixed: problems without couplings and without a target stopped the annealing solver.

## 0.1.0 (2026-12-26)

- First version: package, tests, worked examples, methods and interactive page.
