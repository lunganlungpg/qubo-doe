"""Write experimental designs as QUBO problems and solve them."""

from .designs import (
    block_design,
    latin_hypercube,
    neighbour_design,
    orthogonal_array,
    resolvable_design,
    smallest_distance,
)
from .problem import Qubo, fix, squares
from .solve import Answer, annealing, bifurcation, exhaustive, integer_program, tempering

__all__ = [
    "Answer",
    "Qubo",
    "annealing",
    "bifurcation",
    "block_design",
    "exhaustive",
    "fix",
    "integer_program",
    "latin_hypercube",
    "neighbour_design",
    "orthogonal_array",
    "resolvable_design",
    "smallest_distance",
    "squares",
    "tempering",
]
__version__ = "0.1.0"
