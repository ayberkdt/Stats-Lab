"""Gain estimators, goal-oriented design and changeover costs for measurements.

The nested Monte Carlo, contrastive and Laplace estimators of
:mod:`uncertis.measurement.design.bayesian.nonlinear` score a scalar-observation model
with independent noise, and
:class:`uncertis.measurement.design.MeasurementAwareDesignProblem` declares candidates,
a regression basis and a condition-dependent noise variance. This module connects them
and adds two design criteria that the classical D-optimal search does not have.

Gain estimators for a design (EQ-MEAS-DES-012): for runs ``x_1, ..., x_n``
the readings are ``y_i = f(x_i)' theta + b + e_i`` with a prior
``theta ~ N(m, S)``, a shared offset ``b ~ N(0, s)`` and independent noise
``e_i ~ N(0, r_i)``, ``r_i = r(x_i)``. The *joint* gain treats ``(theta, b)``
as the unknown and uses the offset as one more parameter of the forward
model. The *physics-only* gain is the information about ``theta`` with the
offset marginalized: the data law given ``theta`` is
``N(F theta, C)``, ``C = R + s 1 1'``, and the data are whitened by the
Cholesky factor ``C = L L'`` so that the forward model becomes
``L^-1 F theta`` with unit independent noise. The expected information gain
does not change under an invertible linear map of the data, so the existing
estimators score the whitened model exactly. Both gains have the closed forms
already in the library, and every estimate is returned with its Monte Carlo
standard error and the declared direction of its bias.

Inner-budget study (EQ-MEAS-DES-013): the nested estimator with fresh inner
samples is biased upward by an amount of order ``1 / M`` in the inner size
``M``. A seeded study repeats the estimate with common random numbers for
several ``M`` and reports the mean, its standard error over replications and
the bias against the closed form.

Goal-oriented design (EQ-MEAS-DES-014, EQ-MEAS-DES-015): for a quantity of
interest ``g = c' theta`` (for example the prediction ``f(x0)' theta`` at an
untested condition) the posterior variance after the runs is
``c' (S^-1 + F' C^-1 F)^-1 c``, in closed form with the shared offset
marginalized. A flat prior (no ``S``) gives the c-optimal criterion. An
exchange search over the candidate grid minimizes it, and the same search
with the D criterion gives the reference that the goal-oriented design is
compared with.

Setup and changeover costs (EQ-MEAS-DES-016, EQ-MEAS-DES-017): the cost of a
run order is a setup cost, a cost per run, and a cost for every factor whose
level changes between consecutive runs. Identical runs are placed together
(the changeover cost is a weighted Hamming metric, so this never costs more)
and the order of the distinct points is the shortest open path, found exactly
by dynamic programming over subsets. The exchange search maximizes the D
criterion minus a trade-off times the total cost under an optional budget,
with the run order part of the answer and the cost reported; an exhaustive
search over all designs of the same size checks it on a tiny grid.

Main entry points:
    ``exact_design_information_gain``: closed-form joint and physics-only
        gain of a design.
    ``estimate_design_information_gain``: nested, contrastive or Laplace
        estimate of either gain with MCSE and the declared bias.
    ``inner_budget_study``: bias of the nested estimator against the inner
        sample size.
    ``goal_oriented_variance``, ``goal_oriented_exchange_design``: posterior
        variance of ``c' theta`` and the design that minimizes it.
    ``ChangeoverCosts``, ``run_order_cost``, ``best_run_order``,
    ``changeover_exchange_design``, ``enumerate_changeover_design``: run
        order, total cost and the exchange and exhaustive searches.

Assumptions:
    Linear-Gaussian regression readings with a Gaussian prior, a finite
    candidate set, independent noise except for the stated shared offset,
    and (for the cost model) a changeover cost that depends only on which
    factors change between consecutive runs.

Common pitfalls:
    - A joint gain credits information about the offset; use the
      physics-only gain when the offset is a nuisance.
    - The nested estimate is biased upward and the contrastive estimate
      downward; the reported standard error omits that bias.
    - A goal-oriented design can be singular in the full parameter vector
      while ``c' theta`` is still estimable; the flat-prior criterion
      reports an infinite variance for a singular information matrix, so
      pass a weak proper prior to search such designs.
    - The exchange search is a local search. Compare it with the exhaustive
      search on a small grid before trusting it on a large one.

References:
    [REF-LINDLEY-1956], [REF-RYAN-2003], [REF-RAINFORTH-ETAL-2018],
    [REF-HUAN-MARZOUK-2013], [REF-FOSTER-ETAL-2020],
    [REF-CHALONER-VERDINELLI-1995], [REF-ATTIA-ALEXANDERIAN-SAIBABA-2018],
    [REF-ATKINSON-DONEV-TOBIAS-2007], [REF-FEDOROV-1972],
    [REF-PUKELSHEIM-2006].

"""

from __future__ import annotations

import itertools
import math
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.core.validation import (
    require_finite_real,
    require_non_negative_integer,
)
from uncertis.measurement.design.bayesian.expected_gain import (
    linear_gaussian_information_gain,
)
from uncertis.measurement.design.bayesian.nonlinear import (
    EIGEstimate,
    NonlinearExperimentModel,
    contrastive_lower_bound_eig,
    laplace_eig,
    nested_monte_carlo_eig,
)
from uncertis.measurement.design.metrology._shared import point as _as_point
from uncertis.measurement.design.metrology.budgeted_sequential import (
    NuisanceInformationGain,
    nuisance_information_gain,
)
from uncertis.measurement.design.metrology.gain import MeasurementAwareDesignProblem
from uncertis.measurement.design.optimal.classical import ExactDesign
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    as_matrix,
    as_vector,
    cholesky,
    cholesky_solve,
    dot,
    inverse_spd,
    solve_lower,
)

__all__ = [
    "ChangeoverCostReport",
    "ChangeoverCosts",
    "ChangeoverDesignResult",
    "DesignGainEstimate",
    "GoalOrientedDesign",
    "InnerBudgetRow",
    "InnerBudgetStudy",
    "best_run_order",
    "changeover_exchange_design",
    "enumerate_changeover_design",
    "estimate_design_information_gain",
    "exact_design_information_gain",
    "goal_oriented_exchange_design",
    "goal_oriented_variance",
    "inner_budget_study",
    "run_order_cost",
]

_OBJECTIVES = ("physics-only", "joint")
_METHODS = ("nested", "lower-bound", "laplace")
_TOLERANCE = 1e-12
_PIVOT_FLOOR = 1e-10
_RIDGE = 1e-9
_MAX_ENUMERATION = 200_000
_MAX_DISTINCT_POINTS = 14


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


@_equation("EQ-MEAS-DES-012")
def _runs(
    problem: MeasurementAwareDesignProblem, design: Sequence[object] | ExactDesign
) -> tuple[Vector, ...]:
    """Return a design as a non-empty tuple of design-point vectors.

    References:
        [EQ-MEAS-DES-012]. No equation is evaluated.

    """
    if not isinstance(problem, MeasurementAwareDesignProblem):
        raise TypeError("problem must be a MeasurementAwareDesignProblem")
    if isinstance(design, ExactDesign):
        points = design.runs()
    else:
        points = tuple(_as_point(p) for p in design)
    if not points:
        raise ValueError("design must contain at least one run")
    return points


@_equation("EQ-MEAS-DES-003")
def _rows_and_variances(
    problem: MeasurementAwareDesignProblem, runs: Sequence[Vector]
) -> tuple[Matrix, Vector]:
    """Return the basis rows and the noise variances of the runs.

    References:
        [EQ-MEAS-DES-003]. No new equation is introduced.

    """
    rows = tuple(as_vector(problem.basis(p), name="basis value") for p in runs)
    width = len(rows[0])
    if width == 0 or any(len(r) != width for r in rows):
        raise ValueError("the basis must return the same positive length everywhere")
    return rows, tuple(problem.variance_at(p) for p in runs)


@_equation("EQ-MEAS-DES-012")
def _offset(value: float) -> float:
    """Validate a shared-offset variance ``s >= 0``.

    References:
        [EQ-MEAS-DES-012]. No equation is evaluated.

    """
    s = require_finite_real(value, name="offset_variance")
    if s < 0.0:
        raise ValueError("offset_variance must be non-negative")
    return s


@_equation("EQ-MEAS-DES-012")
def _prior(prior_covariance: Sequence[Sequence[float]], width: int) -> Matrix:
    """Return a symmetric positive-definite prior covariance of a given size.

    References:
        [EQ-MEAS-DES-012]. No equation is evaluated.

    """
    cov = as_matrix(prior_covariance, name="prior_covariance")
    if len(cov) != width or any(len(row) != width for row in cov):
        raise ValueError("prior_covariance must match the basis length")
    for i in range(width):
        for j in range(i):
            if abs(cov[i][j] - cov[j][i]) > 1e-12 * (
                1.0 + abs(cov[i][j]) + abs(cov[j][i])
            ):
                raise ValueError("prior_covariance must be symmetric")
    cholesky(cov)
    return cov


@_equation("EQ-MEAS-DES-012")
def _noise_covariance(variances: Sequence[float], offset: float) -> Matrix:
    """Return ``R + s 1 1'`` for independent variances and a shared offset.

    References:
        [EQ-MEAS-DES-012]. Evaluates ``R + s 1 1'``.

    """
    n = len(variances)
    return tuple(
        tuple(offset + (variances[i] if i == j else 0.0) for j in range(n))
        for i in range(n)
    )


# ---------------------------------------------------------------------------
# Gain adapters
# ---------------------------------------------------------------------------


@_equation("EQ-MEAS-DES-009")
@_equation("EQ-MEAS-DES-012")
@_source(
    "REF-CHALONER-VERDINELLI-1995",
    where="Sections 2.1-2.2, Eqs. (3)-(4), p. 277",
    review="locator_checked",
    relation="background",
    note=(
        "Gives Gaussian information and the linear-target variant. The joint "
        "and physics-only block calculations are specific to the design model."
    ),
)
@_source(
    "REF-LINDLEY-1956",
    where="Section 6, multivariate Gaussian example, p. 100 (1959 Russian translation)",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the Gaussian entropy log-determinant identity. The design "
        "operators, correlated calibration and joint-versus-physics "
        "decomposition are additional."
    ),
)
@_scientific_method(
    "uncertis.exact_design_information_gain",
    operation="measurement.design.information_gain",
)
def exact_design_information_gain(
    problem: MeasurementAwareDesignProblem,
    design: Sequence[object] | ExactDesign,
    prior_covariance: Sequence[Sequence[float]],
    *,
    offset_variance: float = 0.0,
) -> NuisanceInformationGain:
    """Return the closed-form joint and physics-only gain of a design.

    The runs are the design points (repeats allowed); the noise variance of
    run ``i`` is ``problem.variance_at(x_i)``. With a shared offset of
    variance ``s > 0`` the joint gain is over ``(theta, b)`` and the
    physics-only gain is over ``theta`` with the offset marginalized. With
    ``s = 0`` the two coincide.

    Args:
        problem: Candidates, basis and noise variance.
        design: Run points or an :class:`uncertis.measurement.design.ExactDesign`.
        prior_covariance: SPD prior covariance of the basis coefficients.
        offset_variance: Shared offset variance ``s >= 0``.

    Returns:
        Joint gain, physics-only gain and their difference, in nats.

    Raises:
        ValueError: If the design is empty or a shape or variance is invalid.

    Equation:
        [EQ-MEAS-DES-012], [EQ-MEAS-DES-009].

    References:
        [REF-LINDLEY-1956], [REF-CHALONER-VERDINELLI-1995].

    """
    runs = _runs(problem, design)
    rows, variances = _rows_and_variances(problem, runs)
    cov = _prior(prior_covariance, len(rows[0]))
    s = _offset(offset_variance)
    if s == 0.0:
        gain = linear_gaussian_information_gain(rows, cov, noise_variances=variances)
        return NuisanceInformationGain(
            joint=gain, physics_only=gain, nuisance_credit=0.0
        )
    ones = tuple((1.0,) for _ in rows)
    return nuisance_information_gain(rows, ones, cov, ((s,),), variances)


@dataclass(frozen=True, slots=True)
class DesignGainEstimate:
    """Estimate of the expected information gain of a measurement design.

    Args:
        value: Estimate in nats.
        standard_error: Monte Carlo standard error over the outer samples.
            It omits the bias and, for the contrastive bound, is optimistic
            because the terms share their contrast set.
        objective: ``"physics-only"`` (offset marginalized) or ``"joint"``.
        method: ``"nested"``, ``"lower-bound"`` or ``"laplace"``.
        bias: Declared direction of the bias: ``"upward"``, ``"downward"``
            or ``"approximation"`` (Laplace; exact for a linear model).
        exact: Closed-form gain of the same objective.
        runs: Number of runs scored.
        outer_samples: Outer (prior) samples.
        inner_samples: Inner samples per outer sample (0 if none).
        model_evaluations: Forward-model evaluations used.

    Equation:
        [EQ-MEAS-DES-012].

    References:
        [REF-RYAN-2003], [REF-RAINFORTH-ETAL-2018], [REF-FOSTER-ETAL-2020].

    """

    value: float
    standard_error: float
    objective: str
    method: str
    bias: str
    exact: float
    runs: int
    outer_samples: int
    inner_samples: int
    model_evaluations: int

    @property
    @_equation("EQ-MEAS-DES-013")
    def error(self) -> float:
        """Return ``value - exact``, the realized error of this run.

        References:
            [EQ-MEAS-DES-013]. No equation is evaluated beyond a difference.

        """
        return self.value - self.exact


@_equation("EQ-MEAS-DES-012")
def _whitened_rows(rows: Matrix, noise: Matrix) -> Matrix:
    """Return ``L^-1 F`` for ``C = L L'`` (whitened regression rows).

    References:
        [EQ-MEAS-DES-012]. Evaluates ``L^-1 F`` column by column.

    """
    lower = cholesky(noise)
    n, p = len(rows), len(rows[0])
    columns = tuple(
        solve_lower(lower, tuple(rows[i][k] for i in range(n))) for k in range(p)
    )
    return tuple(tuple(columns[k][i] for k in range(p)) for i in range(n))


@_equation("EQ-MEAS-DES-012")
def _gain_model(
    rows: Matrix,
    variances: Vector,
    cov: Matrix,
    mean: Vector,
    offset: float,
    objective: str,
) -> NonlinearExperimentModel:
    """Build the scalar-observation model whose EIG is the requested gain.

    Run ``i`` is addressed by the index ``i`` as its design point. The joint
    objective appends the offset to the parameters; the physics-only
    objective whitens the data with ``C = R + s 1 1'`` so that the offset is
    marginalized exactly.

    References:
        [EQ-MEAS-DES-012]. No equation is evaluated beyond the model set-up.

    """
    p = len(rows[0])
    if objective == "joint" and offset > 0.0:
        joint_cov = tuple(
            tuple(
                cov[i][j] if i < p and j < p else (offset if i == j else 0.0)
                for j in range(p + 1)
            )
            for i in range(p + 1)
        )
        sds = tuple(math.sqrt(v) for v in variances)

        def joint_forward(theta: Vector, index: float) -> float:
            """Return ``f(x)' theta + b`` for the run with this index.

            References:
                [EQ-MEAS-DES-012].

            """
            return dot(rows[int(index)], theta[:p]) + theta[p]

        def joint_noise(index: float) -> float:
            """Return the noise standard deviation of the run.

            References:
                [EQ-MEAS-DES-012]. No equation is evaluated.

            """
            return sds[int(index)]

        return NonlinearExperimentModel(
            joint_forward, (*mean, 0.0), joint_cov, joint_noise
        )
    white = _whitened_rows(rows, _noise_covariance(variances, offset))

    def physics_forward(theta: Vector, index: float) -> float:
        """Return the whitened mean ``(L^-1 F theta)_i`` of the run.

        References:
            [EQ-MEAS-DES-012].

        """
        return dot(white[int(index)], theta)

    return NonlinearExperimentModel(physics_forward, mean, cov, 1.0)


@_equation("EQ-MEAS-DES-012")
@_source("REF-FOSTER-ETAL-2020", where=None, relation="background")
@_source(
    "REF-HUAN-MARZOUK-2013",
    where="Section 2.3, Eqs. (8)-(10)",
    review="equation_read",
    relation="background",
    note=(
        "Supports the nested information-gain estimator called by the "
        "dispatcher. Model construction and the choice among estimators are "
        "outside this result."
    ),
)
@_source("REF-RAINFORTH-ETAL-2018", where=None, relation="background")
@_source("REF-RYAN-2003", where=None, relation="background")
@_scientific_method(
    "uncertis.estimate_design_information_gain",
    operation="measurement.design.information_gain",
)
def estimate_design_information_gain(
    problem: MeasurementAwareDesignProblem,
    design: Sequence[object] | ExactDesign,
    prior_covariance: Sequence[Sequence[float]],
    *,
    prior_mean: Sequence[float] | None = None,
    offset_variance: float = 0.0,
    objective: str = "physics-only",
    method: str = "nested",
    samples: int = 500,
    inner: int = 100,
    seed: int | RandomStream | None = None,
) -> DesignGainEstimate:
    """Score a measurement-aware design with an existing gain estimator.

    The design (runs with their condition-dependent noise and the shared
    offset) is turned into a
    :class:`uncertis.measurement.design.bayesian.nonlinear.NonlinearExperimentModel` and
    scored by nested Monte Carlo, the prior contrastive bound or the Laplace
    approximation. The joint objective adds the offset as a parameter; the
    physics-only objective marginalizes it by whitening the data. The closed
    form of the same objective is returned with the estimate.

    Args:
        problem: Candidates, basis and noise variance.
        design: Run points (repeats allowed) or an exact design.
        prior_covariance: SPD prior covariance of the coefficients.
        prior_mean: Prior mean (default zeros); the gain does not depend on
            it for a linear model.
        offset_variance: Shared offset variance ``s >= 0``.
        objective: ``"physics-only"`` or ``"joint"``.
        method: ``"nested"``, ``"lower-bound"`` or ``"laplace"``.
        samples: Outer (prior) samples.
        inner: Inner samples (``"nested"`` only).
        seed: Integer seed or stream.

    Returns:
        The estimate, its standard error, the declared bias direction and
        the closed form.

    Raises:
        ValueError: For an unknown objective or method or invalid inputs.

    Equation:
        [EQ-MEAS-DES-012].

    References:
        [REF-RYAN-2003], [REF-HUAN-MARZOUK-2013], [REF-FOSTER-ETAL-2020],
        [REF-RAINFORTH-ETAL-2018].

    """
    integer_at_least(inner, "inner", 0)
    if objective not in _OBJECTIVES:
        raise ValueError(f"objective must be one of {_OBJECTIVES}")
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}")
    runs = _runs(problem, design)
    rows, variances = _rows_and_variances(problem, runs)
    p = len(rows[0])
    cov = _prior(prior_covariance, p)
    s = _offset(offset_variance)
    mean = (0.0,) * p if prior_mean is None else as_vector(prior_mean, name="mean")
    if len(mean) != p:
        raise ValueError("prior_mean must match the basis length")
    exact = exact_design_information_gain(problem, runs, cov, offset_variance=s)
    reference = exact.joint if objective == "joint" else exact.physics_only
    model = _gain_model(rows, variances, cov, mean, s, objective)
    points = tuple(float(i) for i in range(len(runs)))
    estimate: EIGEstimate
    if method == "nested":
        estimate = nested_monte_carlo_eig(
            model, points, outer=samples, inner=inner, seed=seed
        )
    elif method == "lower-bound":
        estimate = contrastive_lower_bound_eig(
            model, points, samples=samples, seed=seed
        )
    else:
        estimate = laplace_eig(model, points, samples=samples, seed=seed)
    return DesignGainEstimate(
        value=estimate.value,
        standard_error=estimate.standard_error,
        objective=objective,
        method=method,
        bias=estimate.bias,
        exact=reference,
        runs=len(runs),
        outer_samples=estimate.outer_samples,
        inner_samples=estimate.inner_samples,
        model_evaluations=estimate.model_evaluations,
    )


@dataclass(frozen=True, slots=True)
class InnerBudgetRow:
    """Result of the nested estimator at one inner sample size.

    Args:
        inner: Inner sample size ``M``.
        mean: Mean of the estimates over the replications.
        mcse: Standard error of that mean over the replications.
        bias: ``mean - exact``.
        mean_reported_error: Mean of the per-run reported standard errors.
        model_evaluations: Forward-model evaluations of one replication.

    Equation:
        [EQ-MEAS-DES-013].

    References:
        [REF-RAINFORTH-ETAL-2018], [REF-RYAN-2003].

    """

    inner: int
    mean: float
    mcse: float
    bias: float
    mean_reported_error: float
    model_evaluations: int


@dataclass(frozen=True, slots=True)
class InnerBudgetStudy:
    """Seeded study of the nested-estimator bias against the inner size.

    Args:
        rows: One row per inner size, in the order given.
        exact: Closed-form gain of the scored objective.
        objective: ``"physics-only"`` or ``"joint"``.
        declared_bias: Declared direction of the bias (``"upward"``).
        outer: Outer samples per replication.
        replications: Independent replications (common random numbers across
            the inner sizes).

    Equation:
        [EQ-MEAS-DES-013].

    References:
        [REF-RAINFORTH-ETAL-2018].

    """

    rows: tuple[InnerBudgetRow, ...]
    exact: float
    objective: str
    declared_bias: str
    outer: int
    replications: int


@_equation("EQ-MEAS-DES-013")
@_source(
    "REF-RAINFORTH-ETAL-2018",
    where="Section 3",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (proceedings.mlr.press).",
)
@_source("REF-RYAN-2003", where=None, relation="background")
@_scientific_method(
    "uncertis.inner_budget_study", operation="measurement.design.nested_estimator_bias"
)
def inner_budget_study(
    problem: MeasurementAwareDesignProblem,
    design: Sequence[object] | ExactDesign,
    prior_covariance: Sequence[Sequence[float]],
    inner_sizes: Sequence[int],
    *,
    offset_variance: float = 0.0,
    objective: str = "physics-only",
    outer: int = 200,
    replications: int = 20,
    seed: int | RandomStream | None = 0,
) -> InnerBudgetStudy:
    """Study the nested-estimator bias as the inner sample grows.

    Replication ``r`` uses the stream ``seed / "replication" / r`` for every
    inner size, so the outer prior draws and the data are common across the
    sizes and the differences between sizes are precise. The bias of size
    ``M`` is the mean over replications minus the closed form
    (EQ-MEAS-DES-013); its standard error is the standard deviation of the
    estimates over the replications divided by ``sqrt(replications)``, which
    includes the outer sampling error.

    Args:
        problem: Candidates, basis and noise variance.
        design: Run points or an exact design.
        prior_covariance: SPD prior covariance.
        inner_sizes: Positive inner sample sizes.
        offset_variance: Shared offset variance.
        objective: ``"physics-only"`` or ``"joint"``.
        outer: Outer samples per replication (at least 2).
        replications: Replications (at least 2).
        seed: Integer seed or stream.

    Returns:
        The rows and the closed form.

    Raises:
        ValueError: If a size is not positive or fewer than two replications.

    Equation:
        [EQ-MEAS-DES-013].

    References:
        [REF-RAINFORTH-ETAL-2018, Section 3], [REF-RYAN-2003].

    """
    sizes = tuple(
        require_non_negative_integer(m, name="inner_sizes") for m in inner_sizes
    )
    if not sizes or min(sizes) < 1:
        raise ValueError("inner_sizes must be positive integers")
    reps = require_non_negative_integer(replications, name="replications")
    if reps < 2:
        raise ValueError("replications must be at least 2")
    root = resolve_stream(seed)
    rows: list[InnerBudgetRow] = []
    exact = math.nan
    for m in sizes:
        values: list[float] = []
        reported: list[float] = []
        evaluations = 0
        for r in range(reps):
            estimate = estimate_design_information_gain(
                problem,
                design,
                prior_covariance,
                offset_variance=offset_variance,
                objective=objective,
                method="nested",
                samples=outer,
                inner=m,
                seed=root.child("replication", r),
            )
            values.append(estimate.value)
            reported.append(estimate.standard_error)
            exact = estimate.exact
            evaluations = estimate.model_evaluations
        mean = math.fsum(values) / reps
        rows.append(
            InnerBudgetRow(
                inner=m,
                mean=mean,
                mcse=statistics.stdev(values) / math.sqrt(reps),
                bias=mean - exact,
                mean_reported_error=math.fsum(reported) / reps,
                model_evaluations=evaluations,
            )
        )
    return InnerBudgetStudy(
        rows=tuple(rows),
        exact=exact,
        objective=objective,
        declared_bias="upward",
        outer=outer,
        replications=reps,
    )


# ---------------------------------------------------------------------------
# Search helpers shared by the goal-oriented and the changeover designs
# ---------------------------------------------------------------------------

Score = tuple[int, float]
"""Search score: a tier (feasible and nonsingular is highest) and a value."""


@_equation("EQ-MEAS-DES-015")
def _better(new: Score, old: Score) -> bool:
    """Return whether ``new`` improves ``old`` by more than the tolerance.

    References:
        [EQ-MEAS-DES-015]. No equation is evaluated.

    """
    if new[0] != old[0]:
        return new[0] > old[0]
    return new[1] > old[1] + _TOLERANCE * max(1.0, abs(old[1]))


@_equation("EQ-MEAS-DES-015")
def _greedy_start(
    candidates: int, runs: int, score: Callable[[Sequence[int]], Score]
) -> list[int]:
    """Build ``runs`` indices by adding the run that raises the score most.

    References:
        [EQ-MEAS-DES-015]. No equation is evaluated.

    """
    chosen: list[int] = []
    for _ in range(runs):
        best_c = 0
        best_s: Score | None = None
        for c in range(candidates):
            value = score([*chosen, c])
            if best_s is None or _better(value, best_s):
                best_c, best_s = c, value
        chosen.append(best_c)
    return chosen


@_equation("EQ-MEAS-DES-015")
@_source("REF-FEDOROV-1972", where=None, relation="background")
def _exchange_search(
    candidates: int,
    start: Sequence[int],
    score: Callable[[Sequence[int]], Score],
    max_passes: int,
) -> tuple[list[int], Score, int, int, bool]:
    """Best-improvement exchange of single runs for other candidates.

    Each pass tries every distinct run of the current design against every
    other candidate and applies the best strict improvement; it stops when a
    pass finds none. The score never decreases along the search.

    Returns:
        The runs, their score, the passes, the accepted swaps and whether the
        search stopped because no exchange improved the score.

    References:
        [EQ-MEAS-DES-015], [REF-FEDOROV-1972].

    """
    current = list(start)
    value = score(current)
    passes = swaps = 0
    converged = False
    while passes < max_passes:
        passes += 1
        firsts: dict[int, int] = {}
        for position, c in enumerate(current):
            firsts.setdefault(c, position)
        best_move: tuple[int, int] | None = None
        best_value = value
        for position in firsts.values():
            for c in range(candidates):
                if c == current[position]:
                    continue
                trial = list(current)
                trial[position] = c
                trial_value = score(trial)
                if _better(trial_value, best_value):
                    best_move, best_value = (position, c), trial_value
        if best_move is None:
            converged = True
            break
        current[best_move[0]] = best_move[1]
        value = best_value
        swaps += 1
    return current, value, passes, swaps, converged


@_equation("EQ-MEAS-DES-015")
def _search(
    candidates: int,
    runs: int,
    score: Callable[[Sequence[int]], Score],
    start: Sequence[int] | None,
    max_passes: int,
    restarts: int,
    seed: int | RandomStream | None,
    fallback: Sequence[int] | None = None,
) -> tuple[list[int], Score, int, int, bool]:
    """Run the exchange from a start and from seeded random restarts.

    References:
        [EQ-MEAS-DES-015]. No equation is evaluated.

    """
    first = list(start) if start is not None else _greedy_start(candidates, runs, score)
    if start is None and fallback is not None and score(first)[0] < 0:
        first = list(fallback)
    best = _exchange_search(candidates, first, score, max_passes)
    passes, swaps = best[2], best[3]
    stream = resolve_stream(seed)
    for k in range(restarts):
        generator = stream.child("restart", k).generator()
        draw = [generator.randrange(candidates) for _ in range(runs)]
        trial = _exchange_search(candidates, draw, score, max_passes)
        passes += trial[2]
        swaps += trial[3]
        if _better(trial[1], best[1]):
            best = trial
    return best[0], best[1], passes, swaps, best[4]


@_source("REF-GOLUB-VANLOAN-2013", where="Section 4.2", relation="background")
def _spd_lower(matrix: Matrix) -> Matrix | None:
    """Return the Cholesky factor, or ``None`` for a numerically singular matrix.

    A pivot below ``1e-10`` times the largest diagonal entry counts as
    singular, so a rank-deficient information matrix is not accepted because of
    rounding.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 4.2]. No equation is evaluated.

    """
    try:
        lower = cholesky(matrix)
    except ValueError:
        return None
    scale = max((matrix[i][i] for i in range(len(matrix))), default=0.0)
    if min(lower[i][i] ** 2 for i in range(len(lower))) <= _PIVOT_FLOOR * scale:
        return None
    return lower


@_equation("EQ-LINALG-006")
def _log_det(matrix: Matrix) -> float:
    """Return ``log det`` of an SPD matrix, or minus infinity if singular.

    References:
        [EQ-LINALG-006]. Evaluates ``2 sum log L_ii``.

    """
    lower = _spd_lower(matrix)
    if lower is None:
        return -math.inf
    return 2.0 * math.fsum(math.log(lower[i][i]) for i in range(len(lower)))


@_equation("EQ-MEAS-DES-015")
def _ridged(matrix: Matrix) -> Matrix:
    """Return ``matrix + ridge I`` with the ridge scaled to the matrix.

    References:
        [EQ-MEAS-DES-015]. No equation is evaluated.

    """
    scale = max(1.0, max((matrix[i][i] for i in range(len(matrix))), default=1.0))
    ridge = _RIDGE * scale
    return tuple(
        tuple(matrix[i][j] + (ridge if i == j else 0.0) for j in range(len(matrix)))
        for i in range(len(matrix))
    )


@_equation("EQ-MEAS-DES-014")
def _information(
    rows: Sequence[Vector], weights: Sequence[float], offset: float
) -> Matrix:
    """Return ``F' C^-1 F`` for ``C = R + s 1 1'`` by the rank-one formula.

    With ``a_i = 1 / r_i``, ``g = sum_i a_i f_i`` and ``A = sum_i a_i`` the
    inverse is ``C^-1 = diag(a) - s a a' / (1 + s A)``, so
    ``F' C^-1 F = sum_i a_i f_i f_i' - s g g' / (1 + s A)``.

    References:
        [EQ-MEAS-DES-014]. Evaluates the Sherman-Morrison form.

    """
    p = len(rows[0])
    total = math.fsum(weights)
    g = tuple(
        math.fsum(w * r[k] for w, r in zip(weights, rows, strict=True))
        for k in range(p)
    )
    factor = offset / (1.0 + offset * total)
    return tuple(
        tuple(
            math.fsum(w * r[i] * r[j] for w, r in zip(weights, rows, strict=True))
            - factor * g[i] * g[j]
            for j in range(p)
        )
        for i in range(p)
    )


@_equation("EQ-MEAS-DES-014")
def _add_matrices(left: Matrix, right: Matrix | None) -> Matrix:
    """Return ``left + right`` (``left`` if ``right`` is ``None``).

    References:
        [EQ-MEAS-DES-014]. No equation is evaluated beyond a sum.

    """
    if right is None:
        return left
    return tuple(
        tuple(a + b for a, b in zip(row_l, row_r, strict=True))
        for row_l, row_r in zip(left, right, strict=True)
    )


@_equation("EQ-MEAS-DES-014")
def _contrast(values: Sequence[float], width: int) -> Vector:
    """Validate the contrast vector ``c`` of the quantity of interest.

    References:
        [EQ-MEAS-DES-014]. No equation is evaluated.

    """
    c = as_vector(values, name="contrast")
    if len(c) != width:
        raise ValueError("contrast must match the basis length")
    if all(v == 0.0 for v in c):
        raise ValueError("contrast must not be zero")
    return c


@_equation("EQ-MEAS-DES-014")
def _quadratic_form(precision: Matrix, c: Vector) -> float:
    """Return ``c' P^-1 c``, or infinity when ``P`` is singular.

    References:
        [EQ-MEAS-DES-014]. Evaluates ``c' P^-1 c`` by a Cholesky solve.

    """
    lower = _spd_lower(precision)
    if lower is None:
        return math.inf
    return dot(c, cholesky_solve(lower, c))


@_equation("EQ-MEAS-DES-014")
def _prior_precision(
    prior_covariance: Sequence[Sequence[float]] | None, width: int
) -> Matrix | None:
    """Return ``S^-1`` of a proper prior, or ``None`` for a flat prior.

    References:
        [EQ-MEAS-DES-014]. Evaluates ``S^-1``.

    """
    if prior_covariance is None:
        return None
    return inverse_spd(_prior(prior_covariance, width))


# ---------------------------------------------------------------------------
# Goal-oriented design
# ---------------------------------------------------------------------------


@_equation("EQ-MEAS-DES-014")
@_source(
    "REF-ATTIA-ALEXANDERIAN-SAIBABA-2018",
    where="arXiv:1802.06517, Section 3.1, Eq. (11)",
    review="equation_read",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
@_source("REF-PUKELSHEIM-2006", where=None, relation="background")
@_scientific_method(
    "uncertis.goal_oriented_variance", operation="measurement.design.goal_variance"
)
def goal_oriented_variance(
    problem: MeasurementAwareDesignProblem,
    design: Sequence[object] | ExactDesign,
    contrast: Sequence[float],
    *,
    prior_covariance: Sequence[Sequence[float]] | None = None,
    offset_variance: float = 0.0,
) -> float:
    """Return the posterior variance of ``c' theta`` after a design.

    For ``y = F theta + b 1 + e``, ``e ~ N(0, R)``, a shared offset
    ``b ~ N(0, s)`` and a prior ``theta ~ N(m, S)`` the posterior precision
    of ``theta`` with the offset marginalized is ``S^-1 + F' C^-1 F``,
    ``C = R + s 1 1'``, and the variance of the quantity of interest is
    ``c' (S^-1 + F' C^-1 F)^-1 c`` (EQ-MEAS-DES-014). Without a prior the
    precision is ``F' C^-1 F`` (the c-optimal criterion of one run per unit
    of noise) and a singular information matrix gives infinity.

    Args:
        problem: Candidates, basis and noise variance.
        design: Run points (repeats allowed) or an exact design.
        contrast: Vector ``c``, for example ``f(x0)`` for the prediction at
            an untested condition ``x0``.
        prior_covariance: SPD prior covariance, or ``None`` for a flat prior.
        offset_variance: Shared offset variance ``s >= 0``.

    Returns:
        The posterior variance of ``c' theta``.

    Raises:
        ValueError: If the design is empty or a shape or variance is invalid.

    Equation:
        [EQ-MEAS-DES-014].

    References:
        [REF-ATTIA-ALEXANDERIAN-SAIBABA-2018, arXiv:1802.06517, Section 3.1, Eq. (11)],
        [REF-PUKELSHEIM-2006].

    """
    runs = _runs(problem, design)
    rows, variances = _rows_and_variances(problem, runs)
    c = _contrast(contrast, len(rows[0]))
    precision = _add_matrices(
        _information(rows, tuple(1.0 / v for v in variances), _offset(offset_variance)),
        _prior_precision(prior_covariance, len(rows[0])),
    )
    return _quadratic_form(precision, c)


@dataclass(frozen=True)
class GoalOrientedDesign:
    """Goal-oriented exact design and its comparison with the D-optimal one.

    Args:
        design: Exact design minimizing the variance of ``c' theta``.
        variance: Posterior variance of ``c' theta`` under it.
        initial_variance: The same for the starting design.
        d_design: Exact design from the same search with the D criterion
            (``log det`` of the posterior precision).
        d_variance: Posterior variance of ``c' theta`` under ``d_design``.
        variance_ratio: ``d_variance / variance``, the factor by which the
            goal-oriented design shrinks the variance of the quantity of
            interest.
        d_efficiency: ``(det P / det P_D)^(1/p)`` of the goal-oriented design
            against the D design (at most one up to the search).
        same_design: Whether the two designs have the same support and counts.
        passes: Exchange passes of the goal-oriented search.
        swaps: Accepted exchanges of the goal-oriented search.
        converged: Whether the goal-oriented search stopped at a design no
            single exchange improves.

    Equation:
        [EQ-MEAS-DES-015].

    References:
        [REF-ATTIA-ALEXANDERIAN-SAIBABA-2018], [REF-FEDOROV-1972].

    """

    design: ExactDesign
    variance: float
    initial_variance: float
    d_design: ExactDesign
    d_variance: float
    variance_ratio: float
    d_efficiency: float
    same_design: bool
    passes: int
    swaps: int
    converged: bool


@_equation("EQ-MEAS-DES-015")
def _exact_from_indices(
    candidates: Sequence[Vector], chosen: Sequence[int]
) -> ExactDesign:
    """Return the exact design with the chosen candidate indices as runs.

    References:
        [EQ-MEAS-DES-015]. No equation is evaluated.

    """
    tally: dict[int, int] = {}
    for c in chosen:
        tally[c] = tally.get(c, 0) + 1
    order = sorted(tally)
    return ExactDesign(
        tuple(candidates[c] for c in order), tuple(tally[c] for c in order)
    )


@_equation("EQ-MEAS-DES-015")
def _start_indices(
    problem: MeasurementAwareDesignProblem, start: ExactDesign | None, runs: int
) -> list[int] | None:
    """Translate a starting design into candidate indices.

    References:
        [EQ-MEAS-DES-015]. No equation is evaluated.

    """
    if start is None:
        return None
    index = {point: i for i, point in enumerate(problem.candidates)}
    chosen: list[int] = []
    for point, count in zip(start.points, start.counts, strict=True):
        if point not in index:
            raise ValueError("the start design must lie on the candidates")
        chosen.extend([index[point]] * count)
    if len(chosen) != runs:
        raise ValueError("the start design must have the requested runs")
    return chosen


@_equation("EQ-MEAS-DES-014")
@_equation("EQ-MEAS-DES-015")
@_source("REF-ATKINSON-DONEV-TOBIAS-2007", where=None, relation="background")
@_source("REF-ATTIA-ALEXANDERIAN-SAIBABA-2018", where=None, relation="background")
@_source("REF-FEDOROV-1972", where=None, relation="background")
@_scientific_method(
    "uncertis.goal_oriented_exchange_design",
    operation="measurement.design.goal_oriented_design",
)
def goal_oriented_exchange_design(
    problem: MeasurementAwareDesignProblem,
    contrast: Sequence[float],
    runs: int,
    *,
    prior_covariance: Sequence[Sequence[float]] | None = None,
    offset_variance: float = 0.0,
    start: ExactDesign | None = None,
    max_passes: int = 100,
    restarts: int = 0,
    seed: int | RandomStream | None = 0,
) -> GoalOrientedDesign:
    """Choose ``runs`` points that minimize the variance of ``c' theta``.

    The criterion is :func:`goal_oriented_variance`. Without ``start`` a
    greedy forward construction (guided by a tiny ridge while the information
    is singular) is followed by best-improvement exchanges over the candidate
    grid; ``restarts`` adds seeded random starting designs. The same search
    with the D criterion on the posterior precision gives the reference
    design that the result is compared with (EQ-MEAS-DES-015). The search is
    local: check it against full enumeration on a small grid.

    Args:
        problem: Candidates (distinct), basis and noise variance.
        contrast: Vector ``c`` of the quantity of interest.
        runs: Number of runs, at least one.
        prior_covariance: SPD prior covariance, or ``None`` for a flat prior.
        offset_variance: Shared offset variance ``s >= 0``.
        start: Optional starting design on the candidates.
        max_passes: Positive pass limit.
        restarts: Extra random starts (seeded).
        seed: Integer seed or stream for the restarts.

    Returns:
        The goal-oriented design, its variance and the comparison with the
        D-optimal exchange design.

    Raises:
        ValueError: If the candidates are not distinct or an argument is
            invalid.

    Equation:
        [EQ-MEAS-DES-014], [EQ-MEAS-DES-015].

    References:
        [REF-ATTIA-ALEXANDERIAN-SAIBABA-2018], [REF-FEDOROV-1972],
        [REF-ATKINSON-DONEV-TOBIAS-2007].

    """
    pool = problem.candidates
    if len(set(pool)) != len(pool):
        raise ValueError("candidates must be distinct")
    n = require_non_negative_integer(runs, name="runs")
    limit = require_non_negative_integer(max_passes, name="max_passes")
    extra = require_non_negative_integer(restarts, name="restarts")
    if n == 0 or limit == 0:
        raise ValueError("runs and max_passes must be positive")
    rows, variances = _rows_and_variances(problem, pool)
    p = len(rows[0])
    c = _contrast(contrast, p)
    s = _offset(offset_variance)
    weights = tuple(1.0 / v for v in variances)
    prior = _prior_precision(prior_covariance, p)

    def precision(chosen: Sequence[int]) -> Matrix:
        """Return the posterior precision of the chosen candidate runs.

        References:
            [EQ-MEAS-DES-014].

        """
        return _add_matrices(
            _information(
                tuple(rows[i] for i in chosen), tuple(weights[i] for i in chosen), s
            ),
            prior,
        )

    def goal_score(chosen: Sequence[int]) -> Score:
        """Return the tiered score ``-Var(c' theta)`` of the chosen runs.

        References:
            [EQ-MEAS-DES-014].

        """
        matrix = precision(chosen)
        value = _quadratic_form(matrix, c)
        if math.isfinite(value):
            return (1, -value)
        return (0, -_quadratic_form(_ridged(matrix), c))

    def d_score(chosen: Sequence[int]) -> Score:
        """Return the tiered score ``log det`` of the posterior precision.

        References:
            [EQ-MEAS-DES-014].

        """
        matrix = precision(chosen)
        value = _log_det(matrix)
        if math.isfinite(value):
            return (1, value)
        return (0, _log_det(_ridged(matrix)))

    first = _start_indices(problem, start, n)
    initial = first if first is not None else _greedy_start(len(pool), n, goal_score)
    chosen, _, passes, swaps, converged = _search(
        len(pool), n, goal_score, initial, limit, extra, seed
    )
    d_start = first if first is not None else _greedy_start(len(pool), n, d_score)
    d_chosen, _, _, _, _ = _search(len(pool), n, d_score, d_start, limit, extra, seed)
    variance = _quadratic_form(precision(chosen), c)
    d_variance = _quadratic_form(precision(d_chosen), c)
    log_det_goal = _log_det(precision(chosen))
    log_det_d = _log_det(precision(d_chosen))
    efficiency = (
        math.exp((log_det_goal - log_det_d) / p)
        if math.isfinite(log_det_goal) and math.isfinite(log_det_d)
        else 0.0
    )
    design = _exact_from_indices(pool, chosen)
    d_design = _exact_from_indices(pool, d_chosen)
    return GoalOrientedDesign(
        design=design,
        variance=variance,
        initial_variance=_quadratic_form(precision(initial), c),
        d_design=d_design,
        d_variance=d_variance,
        variance_ratio=d_variance / variance,
        d_efficiency=efficiency,
        same_design=design == d_design,
        passes=passes,
        swaps=swaps,
        converged=converged,
    )


# ---------------------------------------------------------------------------
# Setup and changeover costs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChangeoverCosts:
    """Cost model of an ordered run sequence.

    The total cost of runs ``x_1, ..., x_n`` in this order is
    ``setup + sum_i u(x_i) + sum_i sum_k w_k [x_ik != x_(i-1)k]``: a fixed
    setup cost, a cost per run, and a cost ``w_k`` every time factor ``k``
    changes its level between consecutive runs. With ``initial_levels`` the
    first run also pays for the factors that differ from the apparatus
    state before the experiment; without it the first run pays no change.

    Args:
        change_costs: Non-negative cost ``w_k`` of changing factor ``k``
            (one per coordinate of a design point).
        run_costs: Non-negative cost of one run at each candidate of the
            problem (``None`` means zero).
        setup_cost: Non-negative fixed cost.
        initial_levels: Apparatus levels before the first run, or ``None``.

    Raises:
        ValueError: If a cost is negative or not finite.

    Equation:
        [EQ-MEAS-DES-016].

    References:
        [REF-ATKINSON-DONEV-TOBIAS-2007].

    """

    change_costs: tuple[float, ...]
    run_costs: tuple[float, ...] | None = None
    setup_cost: float = 0.0
    initial_levels: Vector | None = None

    @_equation("EQ-MEAS-DES-016")
    def __post_init__(self) -> None:
        """Validate and normalize the costs.

        References:
            [EQ-MEAS-DES-016]. No equation is evaluated.

        """
        changes = as_vector(self.change_costs, name="change_costs")
        if not changes or min(changes) < 0.0:
            raise ValueError("change_costs must be non-negative, one per factor")
        object.__setattr__(self, "change_costs", changes)
        if self.run_costs is not None:
            runs = as_vector(self.run_costs, name="run_costs")
            if min(runs) < 0.0:
                raise ValueError("run_costs must be non-negative")
            object.__setattr__(self, "run_costs", runs)
        setup = require_finite_real(self.setup_cost, name="setup_cost")
        if setup < 0.0:
            raise ValueError("setup_cost must be non-negative")
        if self.initial_levels is not None:
            levels = as_vector(self.initial_levels, name="initial_levels")
            if len(levels) != len(changes):
                raise ValueError("initial_levels needs one level per factor")
            object.__setattr__(self, "initial_levels", levels)


@dataclass(frozen=True, slots=True)
class ChangeoverCostReport:
    """Cost record of an ordered run sequence.

    Args:
        run_order: The runs in execution order.
        run_cost: Sum of the per-run costs.
        setup_cost: The fixed setup cost.
        changeover_cost: Sum of the factor change costs between runs.
        total_cost: ``setup_cost + run_cost + changeover_cost``.
        changes: Number of level changes of each factor along the order.

    Equation:
        [EQ-MEAS-DES-016].

    References:
        [REF-ATKINSON-DONEV-TOBIAS-2007].

    """

    run_order: tuple[Vector, ...]
    run_cost: float
    setup_cost: float
    changeover_cost: float
    total_cost: float
    changes: tuple[int, ...]


@dataclass(frozen=True)
class _CostTable:
    """Per-candidate costs and pairwise changeover costs of a problem.

    References:
        [EQ-MEAS-DES-016]. No equation is evaluated.

    """

    candidates: tuple[Vector, ...]
    unit: Vector
    distance: tuple[Vector, ...]
    from_start: Vector
    setup: float
    weights: Vector
    initial: Vector | None


@_equation("EQ-MEAS-DES-016")
def _cost_table(
    problem: MeasurementAwareDesignProblem, costs: ChangeoverCosts
) -> _CostTable:
    """Tabulate run and changeover costs on the candidates of a problem.

    References:
        [EQ-MEAS-DES-016]. Evaluates the weighted Hamming distances.

    """
    if not isinstance(problem, MeasurementAwareDesignProblem):
        raise TypeError("problem must be a MeasurementAwareDesignProblem")
    if not isinstance(costs, ChangeoverCosts):
        raise TypeError("costs must be ChangeoverCosts")
    pool = problem.candidates
    width = len(costs.change_costs)
    if any(len(point) != width for point in pool):
        raise ValueError("change_costs needs one entry per coordinate of a point")
    if costs.run_costs is not None and len(costs.run_costs) != len(pool):
        raise ValueError("run_costs needs one entry per candidate")
    unit = costs.run_costs if costs.run_costs is not None else (0.0,) * len(pool)
    weights = costs.change_costs

    def hamming(a: Vector, b: Vector) -> float:
        """Return ``sum_k w_k [a_k != b_k]``.

        References:
            [EQ-MEAS-DES-016].

        """
        return math.fsum(w for w, x, y in zip(weights, a, b, strict=True) if x != y)

    initial = costs.initial_levels
    return _CostTable(
        candidates=pool,
        unit=unit,
        distance=tuple(tuple(hamming(a, b) for b in pool) for a in pool),
        from_start=tuple(
            0.0 if initial is None else hamming(initial, point) for point in pool
        ),
        setup=costs.setup_cost,
        weights=weights,
        initial=initial,
    )


@_equation("EQ-MEAS-DES-016")
def _changes(table: _CostTable, order: Sequence[int]) -> tuple[int, ...]:
    """Count the level changes of every factor along an order of candidates.

    References:
        [EQ-MEAS-DES-016]. No equation is evaluated beyond counting.

    """
    counts = [0] * len(table.weights)
    previous = table.initial
    for c in order:
        point = table.candidates[c]
        if previous is not None:
            for k, (x, y) in enumerate(zip(previous, point, strict=True)):
                if x != y:
                    counts[k] += 1
        previous = point
    return tuple(counts)


@_equation("EQ-MEAS-DES-016")
def _report(table: _CostTable, order: Sequence[int]) -> ChangeoverCostReport:
    """Return the cost record of an order of candidate indices.

    References:
        [EQ-MEAS-DES-016]. Evaluates the total cost of the order.

    """
    changes = _changes(table, order)
    changeover = math.fsum(w * k for w, k in zip(table.weights, changes, strict=True))
    run = math.fsum(table.unit[c] for c in order)
    return ChangeoverCostReport(
        run_order=tuple(table.candidates[c] for c in order),
        run_cost=run,
        setup_cost=table.setup,
        changeover_cost=changeover,
        total_cost=table.setup + run + changeover,
        changes=changes,
    )


@_equation("EQ-MEAS-DES-016")
def _order_indices(
    problem: MeasurementAwareDesignProblem, order: Sequence[object]
) -> list[int]:
    """Map the points of a run order to indices of the candidates.

    References:
        [EQ-MEAS-DES-016]. No equation is evaluated.

    """
    index = {point: i for i, point in enumerate(problem.candidates)}
    out = []
    for item in order:
        point = _as_point(item)
        if point not in index:
            raise ValueError("every run must be a candidate of the problem")
        out.append(index[point])
    if not out:
        raise ValueError("the run order must not be empty")
    return out


@_equation("EQ-MEAS-DES-016")
@_source("REF-ATKINSON-DONEV-TOBIAS-2007", where=None, relation="background")
@_scientific_method(
    "uncertis.run_order_cost", operation="measurement.design.changeover_order_cost"
)
def run_order_cost(
    problem: MeasurementAwareDesignProblem,
    run_order: Sequence[object],
    costs: ChangeoverCosts,
) -> ChangeoverCostReport:
    """Return the cost record of a given run order.

    Args:
        problem: Candidates (the runs must be candidates).
        run_order: Runs in execution order.
        costs: Setup, run and changeover costs.

    Returns:
        The cost split into setup, runs and changeovers, with the number of
        level changes of each factor.

    Raises:
        ValueError: If a run is not a candidate or the order is empty.

    Equation:
        [EQ-MEAS-DES-016].

    References:
        [REF-ATKINSON-DONEV-TOBIAS-2007].

    """
    table = _cost_table(problem, costs)
    return _report(table, _order_indices(problem, run_order))


@_equation("EQ-MEAS-DES-016")
def _shortest_order(table: _CostTable, chosen: Sequence[int]) -> list[int]:
    """Return the cheapest order of a multiset of runs.

    Identical runs are placed consecutively (the changeover cost is a metric,
    so a detour between identical points never helps) and the distinct points
    are ordered by the exact subset dynamic program for the shortest open
    path, starting from the initial apparatus state when it is known. Ties
    keep the smallest candidate index first.

    References:
        [EQ-MEAS-DES-016]. Evaluates the shortest-path recursion.

    """
    counts: dict[int, int] = {}
    for c in chosen:
        counts[c] = counts.get(c, 0) + 1
    points = sorted(counts)
    k = len(points)
    if k > _MAX_DISTINCT_POINTS:
        raise ValueError(f"at most {_MAX_DISTINCT_POINTS} distinct points per design")
    full = (1 << k) - 1
    best = [[math.inf] * k for _ in range(full + 1)]
    parent = [[-1] * k for _ in range(full + 1)]
    for i, c in enumerate(points):
        best[1 << i][i] = table.from_start[c]
    for mask in range(1, full + 1):
        for last in range(k):
            here = best[mask][last]
            if here == math.inf or not mask & (1 << last):
                continue
            for nxt in range(k):
                if mask & (1 << nxt):
                    continue
                cost = here + table.distance[points[last]][points[nxt]]
                slot = mask | (1 << nxt)
                if cost < best[slot][nxt] - _TOLERANCE:
                    best[slot][nxt] = cost
                    parent[slot][nxt] = last
    end = min(range(k), key=lambda i: (best[full][i], i))
    path: list[int] = []
    mask, node = full, end
    while node >= 0:
        path.append(node)
        previous = parent[mask][node]
        mask ^= 1 << node
        node = previous
    path.reverse()
    return [points[i] for i in path for _ in range(counts[points[i]])]


@_equation("EQ-MEAS-DES-016")
@_source("REF-ATKINSON-DONEV-TOBIAS-2007", where=None, relation="background")
@_scientific_method(
    "uncertis.best_run_order", operation="measurement.design.changeover_order"
)
def best_run_order(
    problem: MeasurementAwareDesignProblem,
    runs: Sequence[object] | ExactDesign,
    costs: ChangeoverCosts,
) -> ChangeoverCostReport:
    """Return the cheapest order of a set of runs and its cost record.

    Args:
        problem: Candidates (the runs must be candidates).
        runs: Run points (repeats allowed) or an exact design.
        costs: Setup, run and changeover costs.

    Returns:
        The cost record of the order with the least changeover cost.

    Raises:
        ValueError: If a run is not a candidate, the design is empty or it
            has more than 14 distinct points.

    Equation:
        [EQ-MEAS-DES-016].

    References:
        [REF-ATKINSON-DONEV-TOBIAS-2007].

    """
    points = _runs(problem, runs)
    table = _cost_table(problem, costs)
    chosen = _order_indices(problem, points)
    return _report(table, _shortest_order(table, chosen))


@dataclass(frozen=True)
class ChangeoverDesignResult:
    """Exact design, its run order and its cost under changeover costs.

    Args:
        design: The exact design (support points and counts).
        cost: Cost record of the cheapest run order of the design; its
            ``run_order`` is the order to execute.
        log_det: ``log det`` of the normalized information matrix (minus
            infinity if singular).
        score: ``log_det - tradeoff * total_cost``, the maximized value.
        tradeoff: Weight of the total cost against ``log det``.
        budget: Budget on the total cost, or ``None``.
        passes: Exchange passes (zero for the exhaustive search).
        swaps: Accepted exchanges (zero for the exhaustive search).
        converged: Whether the exchange stopped at a design no single
            exchange improves.
        evaluations: Designs scored (the exhaustive search scores them all).
        method: ``"exchange"`` or ``"enumeration"``.

    Equation:
        [EQ-MEAS-DES-017].

    References:
        [REF-FEDOROV-1972], [REF-ATKINSON-DONEV-TOBIAS-2007].

    """

    design: ExactDesign
    cost: ChangeoverCostReport
    log_det: float
    score: float
    tradeoff: float
    budget: float | None
    passes: int
    swaps: int
    converged: bool
    evaluations: int
    method: str


@_equation("EQ-MEAS-DES-017")
def _changeover_scorer(
    problem: MeasurementAwareDesignProblem,
    table: _CostTable,
    budget: float | None,
    tradeoff: float,
) -> tuple[Callable[[Sequence[int]], Score], Callable[[], int]]:
    """Return the tiered score of a multiset of runs and an evaluation counter.

    The score is ``log det(M / m) - tradeoff * total_cost`` with the run order
    of least cost; a design over the budget ranks below every feasible one
    (by its cost), and a singular design ranks below every nonsingular one
    (by a ridged ``log det``).

    References:
        [EQ-MEAS-DES-017]. Evaluates the penalized criterion.

    """
    rows = tuple(as_vector(r, name="basis value") for r in _weighted_rows(problem))
    p = len(rows[0])
    slack = _TOLERANCE * max(1.0, abs(budget)) if budget is not None else 0.0
    cache: dict[tuple[int, ...], tuple[float, Score]] = {}
    counter = [0]

    def total_cost(key: tuple[int, ...]) -> float:
        """Return the total cost of the cheapest order of a sorted multiset.

        References:
            [EQ-MEAS-DES-016].

        """
        order = _shortest_order(table, key)
        return _report(table, order).total_cost

    def score(chosen: Sequence[int]) -> Score:
        """Return the tiered penalized criterion of the chosen runs.

        References:
            [EQ-MEAS-DES-017].

        """
        key = tuple(sorted(chosen))
        if key in cache:
            return cache[key][1]
        counter[0] += 1
        cost = total_cost(key)
        m = len(key)
        moment = tuple(
            tuple(math.fsum(rows[c][a] * rows[c][b] for c in key) / m for b in range(p))
            for a in range(p)
        )
        value = _log_det(moment)
        if budget is not None and cost > budget + slack:
            result: Score = (-1, -cost)
        elif math.isfinite(value):
            result = (1, value - tradeoff * cost)
        else:
            result = (0, _log_det(_ridged(moment)) - tradeoff * cost)
        cache[key] = (cost, result)
        return result

    def evaluations() -> int:
        """Return the number of distinct designs scored so far.

        References:
            [EQ-MEAS-DES-017]. No equation is evaluated.

        """
        return counter[0]

    return score, evaluations


@_equation("EQ-MEAS-DES-003")
def _weighted_rows(problem: MeasurementAwareDesignProblem) -> tuple[Vector, ...]:
    """Return ``f(x) / sqrt(s(x))`` on every candidate.

    References:
        [EQ-MEAS-DES-003]. No new equation is introduced.

    """
    scaled = problem.weighted_basis()
    return tuple(
        as_vector(scaled(point), name="basis value") for point in problem.candidates
    )


@_equation("EQ-MEAS-DES-017")
def _changeover_result(
    problem: MeasurementAwareDesignProblem,
    table: _CostTable,
    chosen: Sequence[int],
    *,
    tradeoff: float,
    budget: float | None,
    search: tuple[int, int, bool, int],
    method: str,
) -> ChangeoverDesignResult:
    """Assemble the result record of a chosen multiset of runs.

    References:
        [EQ-MEAS-DES-017]. Evaluates ``log det`` and the cost of the order.

    """
    rows = _weighted_rows(problem)
    p = len(rows[0])
    m = len(chosen)
    moment = tuple(
        tuple(math.fsum(rows[c][a] * rows[c][b] for c in chosen) / m for b in range(p))
        for a in range(p)
    )
    log_det = _log_det(moment)
    report = _report(table, _shortest_order(table, chosen))
    passes, swaps, converged, evaluations = search
    return ChangeoverDesignResult(
        design=_exact_from_indices(problem.candidates, chosen),
        cost=report,
        log_det=log_det,
        score=log_det - tradeoff * report.total_cost,
        tradeoff=tradeoff,
        budget=budget,
        passes=passes,
        swaps=swaps,
        converged=converged,
        evaluations=evaluations,
        method=method,
    )


@_equation("EQ-MEAS-DES-017")
def _changeover_settings(
    runs: int, budget: float | None, tradeoff: float
) -> tuple[int, float | None, float]:
    """Validate the run count, the budget and the trade-off.

    References:
        [EQ-MEAS-DES-017]. No equation is evaluated.

    """
    n = require_non_negative_integer(runs, name="runs")
    if n == 0:
        raise ValueError("runs must be positive")
    limit = None if budget is None else require_finite_real(budget, name="budget")
    weight = require_finite_real(tradeoff, name="tradeoff")
    if weight < 0.0:
        raise ValueError("tradeoff must be non-negative")
    return n, limit, weight


@_equation("EQ-MEAS-DES-016")
@_equation("EQ-MEAS-DES-017")
@_source("REF-ATKINSON-DONEV-TOBIAS-2007", where=None, relation="background")
@_source("REF-FEDOROV-1972", where=None, relation="background")
@_scientific_method(
    "uncertis.changeover_exchange_design",
    operation="measurement.design.changeover_optimal_design",
)
def changeover_exchange_design(
    problem: MeasurementAwareDesignProblem,
    runs: int,
    costs: ChangeoverCosts,
    *,
    budget: float | None = None,
    tradeoff: float = 0.0,
    start: ExactDesign | None = None,
    max_passes: int = 100,
    restarts: int = 0,
    seed: int | RandomStream | None = 0,
) -> ChangeoverDesignResult:
    """Find an exact D-efficient design whose run order has a stated cost.

    The maximized value is ``log det(M / n) - tradeoff * total_cost``, where
    ``M = sum_i f f' / s`` over the runs and ``total_cost`` is the cost of the
    cheapest run order of the design (EQ-MEAS-DES-016), subject to
    ``total_cost <= budget`` when a budget is given (EQ-MEAS-DES-017).
    Without ``start`` a greedy construction is followed by best-improvement
    exchanges; if the greedy design exceeds the budget the search starts from
    all runs at the cheapest single candidate. The search is local; compare it
    with :func:`enumerate_changeover_design` on a small grid.

    Args:
        problem: Candidates (distinct), basis and noise variance.
        runs: Number of runs, at least one.
        costs: Setup, run and changeover costs.
        budget: Optional limit on the total cost.
        tradeoff: Non-negative weight of the cost against ``log det``.
        start: Optional starting design on the candidates.
        max_passes: Positive pass limit.
        restarts: Extra random starts (seeded).
        seed: Integer seed or stream for the restarts.

    Returns:
        The design, the run order and the cost record.

    Raises:
        ValueError: If the budget cannot pay for the runs, the candidates are
            not distinct, or an argument is invalid.

    Equation:
        [EQ-MEAS-DES-016], [EQ-MEAS-DES-017].

    References:
        [REF-FEDOROV-1972], [REF-ATKINSON-DONEV-TOBIAS-2007].

    """
    n, limit, weight = _changeover_settings(runs, budget, tradeoff)
    passes_allowed = require_non_negative_integer(max_passes, name="max_passes")
    extra = require_non_negative_integer(restarts, name="restarts")
    if passes_allowed == 0:
        raise ValueError("max_passes must be positive")
    pool = problem.candidates
    if len(set(pool)) != len(pool):
        raise ValueError("candidates must be distinct")
    table = _cost_table(problem, costs)
    score, evaluations = _changeover_scorer(problem, table, limit, weight)
    first = _start_indices(problem, start, n)
    singles = [
        [c] * n
        for c in sorted(
            range(len(pool)),
            key=lambda c: (_report(table, [c] * n).total_cost, c),
        )
    ]
    chosen, value, passes, swaps, converged = _search(
        len(pool), n, score, first, passes_allowed, extra, seed, singles[0]
    )
    if value[0] < 0:
        raise ValueError("the budget cannot pay for the requested runs")
    return _changeover_result(
        problem,
        table,
        chosen,
        tradeoff=weight,
        budget=limit,
        search=(passes, swaps, converged, evaluations()),
        method="exchange",
    )


@_equation("EQ-MEAS-DES-017")
@_source("REF-ATKINSON-DONEV-TOBIAS-2007", where=None, relation="background")
@_scientific_method(
    "uncertis.enumerate_changeover_design",
    operation="measurement.design.changeover_optimal_design",
)
def enumerate_changeover_design(
    problem: MeasurementAwareDesignProblem,
    runs: int,
    costs: ChangeoverCosts,
    *,
    budget: float | None = None,
    tradeoff: float = 0.0,
) -> ChangeoverDesignResult:
    """Return the best design of ``runs`` runs by full enumeration.

    Every multiset of ``runs`` candidates is scored with the criterion of
    :func:`changeover_exchange_design` and the first best one in
    lexicographic order of the candidate indices is returned. It is the
    optimality check of the exchange search on a tiny grid.

    Args:
        problem: Candidates (distinct), basis and noise variance.
        runs: Number of runs, at least one.
        costs: Setup, run and changeover costs.
        budget: Optional limit on the total cost.
        tradeoff: Non-negative weight of the cost against ``log det``.

    Returns:
        The best design, its run order and cost, with ``evaluations`` equal to
        the number of multisets.

    Raises:
        ValueError: If more than 200000 multisets would be scored, no design
            fits the budget, or an argument is invalid.

    Equation:
        [EQ-MEAS-DES-017].

    References:
        [REF-ATKINSON-DONEV-TOBIAS-2007].

    """
    n, limit, weight = _changeover_settings(runs, budget, tradeoff)
    pool = problem.candidates
    if len(set(pool)) != len(pool):
        raise ValueError("candidates must be distinct")
    if math.comb(len(pool) + n - 1, n) > _MAX_ENUMERATION:
        raise ValueError(f"more than {_MAX_ENUMERATION} designs to enumerate")
    table = _cost_table(problem, costs)
    score, evaluations = _changeover_scorer(problem, table, limit, weight)
    best: tuple[int, ...] | None = None
    best_score: Score = (-2, -math.inf)
    for combo in itertools.combinations_with_replacement(range(len(pool)), n):
        value = score(combo)
        if best is None or _better(value, best_score):
            best, best_score = combo, value
    if best is None or best_score[0] < 0:
        raise ValueError("no design fits the budget")
    return _changeover_result(
        problem,
        table,
        best,
        tradeoff=weight,
        budget=limit,
        search=(0, 0, True, evaluations()),
        method="enumeration",
    )
