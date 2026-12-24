"""Stochastic dynamics: paths, densities, rare events, stability under noise.

A diffusion is written once, as a drift and a noise matrix. Paths of it are
simulated with schemes whose derivatives follow from the recording. For one and
two states most questions do not need paths at all: the generator on a grid gives
densities, exit times, transition probabilities and rates directly, also for
events that a simulation would never see.

Main entry points:
    ``DiffusionProcess``: drift, noise and calculus.
    ``simulate_paths``: many paths with schemes for paths or for mean values.
    ``DiffusionGrid``: equation of Fokker and Planck, backward equation, exit
        times, committors, transition rates.
    ``mean_square_rate``, ``almost_sure_rate``: stability of linear systems with
        noisy coefficients.
    ``TensorDiffusionGrid``: the same questions for more than two states.
    ``descend_free_energy``: nonlinear diffusion and interacting particles as a
        gradient flow in the space of densities.
    ``StochasticField``, ``simulate_reaction``: diffusion equations with noise in space
        and time, their laws and the likelihood of sensor readings.

Assumptions:
    Gaussian white noise and smooth coefficients, written with operators and
    :class:`~uncertis.numerics.admath`.

Common pitfalls:
    - Decide between the calculus of Ito and that of Stratonovich before anything
      else, if the noise depends on the state.
    - Scalar processes with known solutions are in ``uncertis.stats.processes``.

Guide: docs/foundations/stochastic-dynamics.md, for fields
docs/foundations/fields-with-noise.md

References:
    [EQ-SDE-VEC-001], [EQ-SDE-VEC-002], [EQ-SDE-VEC-003], [EQ-SDE-GRID-001],
    [EQ-SDE-STAB-001], [EQ-SDE-STAB-002], [EQ-SDE-JKO-001], [EQ-SPDE-MODE-001],
    [REF-KLOEDEN-PLATEN-1992], [REF-RISKEN-1996], [REF-PAVLIOTIS-2014].

"""

from uncertis.dynamics.stochastic.fields import (
    FieldLikelihood,
    FieldNoise,
    FieldPaths,
    ReactionPaths,
    StochasticField,
    TruncatedValue,
    simulate_reaction,
)
from uncertis.dynamics.stochastic.gradient_flow import (
    QuantileFlow,
    descend_free_energy,
)
from uncertis.dynamics.stochastic.grid import DiffusionGrid
from uncertis.dynamics.stochastic.process import (
    SCHEMES,
    DiffusionProcess,
    PathEnsemble,
    simulate_paths,
)
from uncertis.dynamics.stochastic.stability import almost_sure_rate, mean_square_rate
from uncertis.dynamics.stochastic.tensor_grid import (
    GridDensity,
    TensorDiffusionGrid,
    decorrelated,
)

__all__ = [
    "SCHEMES",
    "DiffusionGrid",
    "DiffusionProcess",
    "FieldLikelihood",
    "FieldNoise",
    "FieldPaths",
    "GridDensity",
    "PathEnsemble",
    "QuantileFlow",
    "ReactionPaths",
    "StochasticField",
    "TensorDiffusionGrid",
    "TruncatedValue",
    "almost_sure_rate",
    "decorrelated",
    "descend_free_energy",
    "mean_square_rate",
    "simulate_paths",
    "simulate_reaction",
]
