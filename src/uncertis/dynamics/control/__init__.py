"""Optimal control, and the structure of nonlinear control systems.

Four routes to an optimal control are provided, because each answers a different
question. Collocation finds a trajectory from a poor first guess and handles
limits. The conditions of Pontryagin give the same trajectory with twelve digits
and check it. Differential dynamic programming adds a feedback around the
trajectory. The equation of Hamilton, Jacobi and Bellman gives a control for every
state. For linear systems with noise the whole distribution can be planned.

Main entry points:
    ``OptimalControlProblem``, ``solve_by_collocation``, ``solve_extremal``: one
        statement, solved directly and by Pontryagin's conditions.
    ``optimize_trajectory``: a trajectory with linear feedback.
    ``solve_hjb``: feedback on a grid for one or two states, also with noise.
    ``solve_tensor_feedback``: feedback on a box for many states.
    ``steer_distribution``: chance constraints and covariance steering.
    ``solve_discrete_riccati``, ``solve_continuous_riccati``: the
        linear-quadratic regulator.
    ``ControlAffineSystem`` with ``accessibility``, ``small_time_controllability``,
        ``observability``, ``relative_degree`` and ``feedback_linearizability``: what a
        nonlinear system can reach and what its outputs show.
    ``LinearizingFeedback``: the feedback that makes the outputs linear.
    ``steer``: smooth inputs from one state to another, also for systems such as cars
        that move in some directions only by turning forth and back.
    ``SafetyFilter``: the smallest change of an input that keeps limits of the state.

Assumptions:
    Functions are written with operators and
    :class:`~uncertis.numerics.admath`; their derivatives are exact.

Common pitfalls:
    - Collocation, Pontryagin's conditions and dynamic programming along a
      trajectory find local minima. A second first guess is a cheap test.

Guide: docs/foundations/optimal-control.md; for the structure of nonlinear systems
docs/foundations/nonlinear-control-structure.md (ADR-0642, ADR-0666); for safety filters
docs/foundations/safe-sets.md (ADR-0659).

References:
    [EQ-CTL-LQR-001], [EQ-CTL-DDP-001], [EQ-CTL-COL-001], [EQ-CTL-PMP-001],
    [EQ-CTL-HJB-001], [EQ-CTL-STO-001], [EQ-CTRL-LIE-001], [REF-BRYSON-HO-1975],
    [REF-BETTS-2010], [REF-ISIDORI-1995].

"""

from uncertis.dynamics.control.direct import ControlSolution, solve_by_collocation
from uncertis.dynamics.control.dynamic_programming import FeedbackLaw, solve_hjb
from uncertis.dynamics.control.indirect import Extremal, solve_extremal
from uncertis.dynamics.control.problem import OptimalControlProblem
from uncertis.dynamics.control.riccati import (
    RiccatiSolution,
    solve_continuous_riccati,
    solve_discrete_riccati,
)
from uncertis.dynamics.control.safety_filter import SafeInput, SafetyFilter
from uncertis.dynamics.control.steering import SteeringPlan, steer
from uncertis.dynamics.control.stochastic import (
    ChanceConstraint,
    DistributionPlan,
    LinearStochasticSystem,
    steer_distribution,
)
from uncertis.dynamics.control.structure import (
    Accessibility,
    ControlAffineSystem,
    FeedbackLinearizability,
    LinearizingFeedback,
    LocalControllability,
    Observability,
    RelativeDegree,
    accessibility,
    feedback_linearizability,
    observability,
    relative_degree,
    small_time_controllability,
)
from uncertis.dynamics.control.tensor_feedback import (
    ClosedLoop,
    TensorFeedback,
    solve_tensor_feedback,
)
from uncertis.dynamics.control.trajectory import (
    OptimalTrajectory,
    optimize_trajectory,
    runge_kutta_step,
)

__all__ = [
    "Accessibility",
    "ChanceConstraint",
    "ClosedLoop",
    "ControlAffineSystem",
    "ControlSolution",
    "DistributionPlan",
    "Extremal",
    "FeedbackLaw",
    "FeedbackLinearizability",
    "LinearStochasticSystem",
    "LinearizingFeedback",
    "LocalControllability",
    "Observability",
    "OptimalControlProblem",
    "OptimalTrajectory",
    "RelativeDegree",
    "RiccatiSolution",
    "SafeInput",
    "SafetyFilter",
    "SteeringPlan",
    "TensorFeedback",
    "accessibility",
    "feedback_linearizability",
    "observability",
    "optimize_trajectory",
    "relative_degree",
    "runge_kutta_step",
    "small_time_controllability",
    "solve_by_collocation",
    "solve_continuous_riccati",
    "solve_discrete_riccati",
    "solve_extremal",
    "solve_hjb",
    "solve_tensor_feedback",
    "steer",
    "steer_distribution",
]
