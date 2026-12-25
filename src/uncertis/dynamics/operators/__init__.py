"""Operators of dynamics: linear descriptions of nonlinear systems, with known errors.

A nonlinear system moves states in a complicated way, but it moves *functions* of the
state and *densities* linearly: ``(K g)(x) = g(F(x))`` for functions, its adjoint for
densities, and ``L f = b . grad f + ...`` for flows and diffusions. Decay rates, slow
processes, invariant densities and forecasts are statements about these operators. They
act on infinitely many dimensions, and a finite matrix can be wrong about all of them.
Every function here therefore returns, with its answer, what the finite matrix leaves
out.

Main entry points:
    ``koopman_operator``, ``generator_operator``: an operator on chosen functions, from
        data or from the equations, with residuals for its eigenvalues, forecasts with a
        bound, and spectral densities.
    ``rate_bounds``: rates of reversible processes from both sides.
    ``relaxation_rate``: the slowest rate of a diffusion on a line, proved.
    ``ExpandingMap``, ``invariant_density``: the long-time law of a chaotic map, its
        exponent of Lyapunov and the variance of its time averages, proved.
    ``metastable_sets``, ``coherent_sets``: sets that are left rarely or carried along,
        with a bound for all other divisions.
    ``carleman_system``: polynomial differential equations as linear ones, with a bound.
    ``lifted_predictor``, ``LiftedController``: predictions of controlled systems with
        a tube, and plans that keep limits.

Assumptions:
    Each module states its own. In short: the points represent the measure of the norms,
    and densities belong to processes with one stationary law.

Common pitfalls:
    - An eigenvalue of a matrix from data is not an eigenvalue of the system. Look at
      the residual.
    - Rates of decay of correlations and eigenvalues in ``L^2`` are different things for
      chaotic maps.

Guide: docs/foundations/koopman-and-transfer-operators.md

References:
    [EQ-OPER-GAL-001], [EQ-OPER-RES-001], [EQ-OPER-GAP-001], [EQ-OPER-ULAM-003],
    [EQ-OPER-SET-001], [EQ-CARL-002], [REF-KOOPMAN-1931], [REF-MEZIC-2005],
    [REF-COLBROOK-TOWNSEND-2024].

"""

from uncertis.dynamics.operators.carleman import (
    CarlemanMoments,
    CarlemanSolution,
    CarlemanSystem,
    carleman_system,
)
from uncertis.dynamics.operators.compression import (
    CompressedOperator,
    Forecast,
    OperatorMode,
    ResidualCheck,
    SpectralDensity,
    check_mode,
    delay_vectors,
    generator_operator,
    koopman_operator,
)
from uncertis.dynamics.operators.expanding import ExpandingMap
from uncertis.dynamics.operators.feedback import (
    LiftedAction,
    LiftedController,
    LiftedPlan,
)
from uncertis.dynamics.operators.invariant import InvariantDensity, invariant_density
from uncertis.dynamics.operators.partitions import (
    BoxTransitions,
    CoherentSets,
    MetastableSets,
    box_transitions,
    coherent_sets,
    metastable_sets,
)
from uncertis.dynamics.operators.predictor import (
    LiftedPredictor,
    PredictedTube,
    lifted_predictor,
)
from uncertis.dynamics.operators.rates import RateBound, rate_bounds
from uncertis.dynamics.operators.relaxation import RelaxationRate, relaxation_rate

__all__ = [
    "BoxTransitions",
    "CarlemanMoments",
    "CarlemanSolution",
    "CarlemanSystem",
    "CoherentSets",
    "CompressedOperator",
    "ExpandingMap",
    "Forecast",
    "InvariantDensity",
    "LiftedAction",
    "LiftedController",
    "LiftedPlan",
    "LiftedPredictor",
    "MetastableSets",
    "OperatorMode",
    "PredictedTube",
    "RateBound",
    "RelaxationRate",
    "ResidualCheck",
    "SpectralDensity",
    "box_transitions",
    "carleman_system",
    "check_mode",
    "coherent_sets",
    "delay_vectors",
    "generator_operator",
    "invariant_density",
    "koopman_operator",
    "lifted_predictor",
    "metastable_sets",
    "rate_bounds",
    "relaxation_rate",
]
