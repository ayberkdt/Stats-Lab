"""Nonlinear gain criteria, correlated noise and level-dependent changeovers.

The gain adapters of :mod:`uncertis.measurement.design.metrology.gain_estimators` score
a linear regression with independent noise and an optional shared offset, and
:mod:`uncertis.measurement.design.bayesian.nonlinear` scores a nonlinear scalar model
with independent noise. This module removes both restrictions in one criterion and adds
a cost model for the order of the runs in which the cost of changing a factor depends on
the levels it changes between.

Expected information gain with a general noise covariance (EQ-MEAS-DES-050).
For ``y = F theta + e`` with ``theta ~ N(m, S)`` and ``e ~ N(0, C)`` for any
symmetric positive-definite ``C`` the gain is
``1/2 ln det(I + S F' C^-1 F) = 1/2 [ln det(F S F' + C) - ln det C]``
(derived here; the two forms are the determinant identity applied to the
marginal covariance of the data). A shared offset is the special case
``C = R + s 1 1'``. The builder of EQ-MEAS-DES-051 assembles
``C = D P D + s 1 1'`` from standard deviations ``D``, a correlation matrix
``P`` and an offset variance.

Nonlinear forward model ``y_i = g(theta; x_i) + e_i`` (derived here, with
the same correlated noise ``e ~ N(0, C)``):

* *linearized* gain (EQ-MEAS-DES-052): replace ``g`` by its tangent at the
  prior mean, ``g(m) + J_m (theta - m)``, which makes the model linear and
  gives ``1/2 ln det(I + S J_m' C^-1 J_m)``. It is deterministic and exact
  for a model that is linear in ``theta``.
* *Laplace* gain (EQ-MEAS-DES-053): for each prior draw ``theta`` the
  Gauss-Newton posterior is ``N(theta, (S^-1 + J' C^-1 J)^-1)`` and its
  entropy difference to the prior is ``1/2 ln det(I + S J' C^-1 J)``; the
  estimate averages this over prior draws and reports the Monte Carlo
  standard error of the average. It is an approximation with no guaranteed
  sign of its error and is exact for a linear model.
* *nested* gain (EQ-MEAS-DES-054): the nested Monte Carlo estimator of the
  definition ``E[ln p(y | theta) - ln p(y)]``, with the correlated noise
  handled by the Cholesky factor of ``C``. It is biased upward by an amount
  of order ``1 / M`` in the inner size ``M``.

Level-dependent changeover costs (EQ-MEAS-DES-055): the cost of moving
factor ``k`` from level ``a`` to level ``b`` is a function ``c_k(a, b)`` that
need not be symmetric, need not be zero for ``a = b`` and need not obey the
triangle inequality (heating can cost more than cooling, a change can have a
fixed part, a repeat at the same level can need a re-zeroing). Identical runs
are then not necessarily best placed together, so the cheapest order of the
multiset of runs is found by dynamic programming over the counts of each
distinct point already run and the last point run. Brute-force enumeration
of all distinct orders checks it on small cases.

Main entry points:
    ``correlated_noise_covariance``: ``D P D + s 1 1'``.
    ``gaussian_information_gain_general_noise``: closed-form gain for a
        linear model with a general noise covariance.
    ``exact_correlated_design_gain``: the same for a
        :class:`uncertis.measurement.design.MeasurementAwareDesignProblem`.
    ``linearized_correlated_gain``, ``laplace_correlated_gain``,
    ``nested_correlated_gain``: the three estimates for a nonlinear model.
    ``LevelChangeoverCosts``, ``RampCost``, ``level_run_order_cost``,
    ``best_level_run_order``: costs and the exact cheapest run order.

Assumptions:
    A scalar reading per run, a Gaussian prior, Gaussian noise with a known
    covariance that does not depend on the parameters, a forward model
    that is differentiable in the parameters for the linearized and Laplace
    gains, and (for the order) costs that depend only on the pair of levels
    of each factor.

Common pitfalls:
    - The linearized gain is evaluated at one point; for a strongly
      nonlinear model, or a wide prior, it can be far from the Laplace and
      nested values. Compare them before trusting it.
    - The Laplace gain averages local information over the prior and is not
      a bound; the nested gain is biased upward and its reported standard
      error omits that bias.
    - A near-duplicate reading with correlation close to one adds almost no
      information; a covariance that is numerically singular is refused.
    - The dynamic programme is exact but its number of states is the product
      of one plus the replicate counts of the distinct points; the call
      refuses a design whose product exceeds 100000.

References:
    [REF-LINDLEY-1956], [REF-CHALONER-VERDINELLI-1995], [REF-RYAN-2003],
    [REF-TIERNEY-KADANE-1986], [REF-HUAN-MARZOUK-2013],
    [REF-ATKINSON-DONEV-TOBIAS-2007].

"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.core.validation import (
    require_finite_real,
    require_non_negative_integer,
)
from uncertis.measurement.design.metrology._shared import point as _as_run
from uncertis.measurement.design.metrology.gain import MeasurementAwareDesignProblem
from uncertis.measurement.design.metrology.gain_estimators import ChangeoverCostReport
from uncertis.measurement.design.optimal.classical import ExactDesign
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    as_matrix,
    as_vector,
    cholesky,
    log_det_spd,
    solve_lower,
)

__all__ = [
    "LevelChangeoverCosts",
    "NonlinearGainEstimate",
    "RampCost",
    "best_level_run_order",
    "correlated_noise_covariance",
    "exact_correlated_design_gain",
    "gaussian_information_gain_general_noise",
    "laplace_correlated_gain",
    "level_run_order_cost",
    "linearized_correlated_gain",
    "nested_correlated_gain",
]

Forward = Callable[[Vector, Vector], float]
RunJacobian = Callable[[Vector, Vector], Sequence[float]]
LevelCost = Callable[[float, float], float]

_METHODS = ("linearized", "laplace", "nested")
_SYMMETRY = 1e-12
_MAX_STATES = 100_000
_TOLERANCE = 1e-12


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


@_equation("EQ-MEAS-DES-050")
def _run_list(runs: Sequence[object] | ExactDesign) -> tuple[Vector, ...]:
    """Return a non-empty tuple of run vectors from runs or an exact design.

    References:
        [EQ-MEAS-DES-050]. No equation is evaluated.

    """
    points = (
        runs.runs()
        if isinstance(runs, ExactDesign)
        else tuple(_as_run(r) for r in runs)
    )
    if not points:
        raise ValueError("the design must contain at least one run")
    return points


@_equation("EQ-MEAS-DES-050")
def _symmetric_spd(matrix: Sequence[Sequence[float]], name: str, size: int) -> Matrix:
    """Return a validated symmetric positive-definite matrix of a given size.

    References:
        [EQ-MEAS-DES-050]. No equation is evaluated.

    """
    values = as_matrix(matrix, name=name)
    if len(values) != size or any(len(row) != size for row in values):
        raise ValueError(f"{name} must be {size} by {size}")
    for i in range(size):
        for j in range(i):
            scale = 1.0 + abs(values[i][j]) + abs(values[j][i])
            if abs(values[i][j] - values[j][i]) > _SYMMETRY * scale:
                raise ValueError(f"{name} must be symmetric")
    cholesky(values)
    return values


@_equation("EQ-MEAS-DES-050")
def _whiten_columns(lower: Matrix, rows: Matrix) -> Matrix:
    """Return ``L^-1 F`` for ``C = L L'`` and the matrix ``F`` given by rows.

    References:
        [EQ-MEAS-DES-050]. Evaluates ``L^-1 F`` column by column.

    """
    n, p = len(rows), len(rows[0])
    columns = tuple(
        solve_lower(lower, tuple(rows[i][k] for i in range(n))) for k in range(p)
    )
    return tuple(tuple(columns[k][i] for k in range(p)) for i in range(n))


@_equation("EQ-MEAS-DES-050")
def _gain_whitened(white: Matrix, prior_factor: Matrix) -> float:
    """Return ``1/2 ln det(I + B' B)`` with ``B = (L^-1 F) P`` and ``P P' = S``.

    References:
        [EQ-MEAS-DES-050]. Evaluates the determinant form of the gain.

    """
    n, p = len(white), len(prior_factor)
    b = tuple(
        tuple(
            math.fsum(white[j][k] * prior_factor[k][i] for k in range(p))
            for i in range(p)
        )
        for j in range(n)
    )
    gram = tuple(
        tuple(
            math.fsum(b[j][a] * b[j][c] for j in range(n)) + (1.0 if a == c else 0.0)
            for c in range(p)
        )
        for a in range(p)
    )
    return 0.5 * log_det_spd(gram)


# ---------------------------------------------------------------------------
# Correlated noise, linear model
# ---------------------------------------------------------------------------


@_equation("EQ-MEAS-DES-051")
@_source("REF-ATKINSON-DONEV-TOBIAS-2007", where=None, relation="background")
@_scientific_method(
    "uncertis.correlated_noise_covariance",
    operation="measurement.design.noise_covariance",
)
def correlated_noise_covariance(
    std_devs: Sequence[float],
    correlation: Sequence[Sequence[float]] | None = None,
    *,
    offset_variance: float = 0.0,
) -> Matrix:
    """Return the noise covariance ``D P D + s 1 1'``.

    Args:
        std_devs: Positive standard deviations ``d_i`` of the readings.
        correlation: Symmetric correlation matrix ``P`` with unit diagonal
            (identity when ``None``).
        offset_variance: Shared offset variance ``s >= 0``.

    Returns:
        The covariance with entries ``d_i d_j P_ij + s``.

    Raises:
        ValueError: If a standard deviation is not positive, the
            correlation is not a symmetric matrix with unit diagonal and
            entries in ``[-1, 1]``, the offset is negative, or the result
            is not positive definite.

    Equation:
        [EQ-MEAS-DES-051].

    References:
        [REF-ATKINSON-DONEV-TOBIAS-2007].

    """
    sds = as_vector(std_devs, name="std_devs")
    if min(sds) <= 0.0:
        raise ValueError("std_devs must be positive")
    n = len(sds)
    s = require_finite_real(offset_variance, name="offset_variance")
    if s < 0.0:
        raise ValueError("offset_variance must be non-negative")
    if correlation is None:
        corr: Matrix = tuple(
            tuple(1.0 if i == j else 0.0 for j in range(n)) for i in range(n)
        )
    else:
        corr = as_matrix(correlation, name="correlation")
        if len(corr) != n or any(len(row) != n for row in corr):
            raise ValueError("correlation must match std_devs")
        for i in range(n):
            if abs(corr[i][i] - 1.0) > _SYMMETRY:
                raise ValueError("correlation must have a unit diagonal")
            for j in range(i):
                if abs(corr[i][j] - corr[j][i]) > _SYMMETRY:
                    raise ValueError("correlation must be symmetric")
                if abs(corr[i][j]) > 1.0:
                    raise ValueError("correlations must lie in [-1, 1]")
    cov = tuple(
        tuple(sds[i] * sds[j] * corr[i][j] + s for j in range(n)) for i in range(n)
    )
    cholesky(cov)
    return cov


@_equation("EQ-MEAS-DES-050")
@_source(
    "REF-CHALONER-VERDINELLI-1995",
    where="Sections 2.1-2.2, Eqs. (3)-(4), p. 277",
    review="locator_checked",
    relation="background",
    note=(
        "Gives log determinant information in a Gaussian linear experiment with "
        "scalar noise variance. The library first accounts for general "
        "covariance."
    ),
)
@_source(
    "REF-LINDLEY-1956",
    where="Section 6, multivariate Gaussian example, p. 100 (1959 Russian translation)",
    review="equation_read",
    relation="background",
    note=(
        "The published half log-determinant ratio gives the implemented formula "
        "after pushing the prior covariance through F and applying the "
        "determinant identity."
    ),
)
@_scientific_method(
    "uncertis.gaussian_information_gain_general_noise",
    operation="measurement.design.information_gain",
)
def gaussian_information_gain_general_noise(
    rows: Sequence[Sequence[float]],
    prior_covariance: Sequence[Sequence[float]],
    noise_covariance: Sequence[Sequence[float]],
) -> float:
    """Return the gain ``1/2 ln det(I + S F' C^-1 F)`` for a general ``C``.

    Args:
        rows: The ``n`` by ``p`` matrix ``F`` of the linear model
            ``y = F theta + e``.
        prior_covariance: SPD prior covariance ``S`` of ``theta``.
        noise_covariance: SPD covariance ``C`` of the noise (any
            correlation between the readings).

    Returns:
        The expected information gain in nats.

    Raises:
        ValueError: If a shape is inconsistent or a covariance is not
            symmetric positive definite.

    Equation:
        [EQ-MEAS-DES-050].

    References:
        [REF-LINDLEY-1956], [REF-CHALONER-VERDINELLI-1995].

    """
    f = as_matrix(rows, name="rows")
    n, p = len(f), len(f[0])
    cov = _symmetric_spd(prior_covariance, "prior_covariance", p)
    noise = _symmetric_spd(noise_covariance, "noise_covariance", n)
    white = _whiten_columns(cholesky(noise), f)
    return _gain_whitened(white, cholesky(cov))


@_equation("EQ-MEAS-DES-050")
@_equation("EQ-MEAS-DES-051")
@_source(
    "REF-CHALONER-VERDINELLI-1995",
    where="Sections 2.1-2.2, Eqs. (3)-(4), p. 277",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the Gaussian precision and information formula for the "
        "independent-noise setting. The general covariance extension follows by "
        "whitening."
    ),
)
@_source(
    "REF-LINDLEY-1956",
    where="Section 6, multivariate Gaussian example, p. 100 (1959 Russian translation)",
    review="locator_checked",
    relation="background",
    note=(
        "Gives multivariate Gaussian gain for known full covariance. The "
        "general forward map, optional parameters and separation of goals are "
        "local."
    ),
)
@_scientific_method(
    "uncertis.exact_correlated_design_gain",
    operation="measurement.design.information_gain",
)
def exact_correlated_design_gain(
    problem: MeasurementAwareDesignProblem,
    design: Sequence[object] | ExactDesign,
    prior_covariance: Sequence[Sequence[float]],
    correlation: Sequence[Sequence[float]] | None = None,
    *,
    offset_variance: float = 0.0,
) -> float:
    """Return the gain of a design whose readings have correlated noise.

    The standard deviation of run ``i`` is ``sqrt(problem.variance_at(x_i))``,
    the readings are correlated by ``correlation`` and share an offset of
    variance ``s``; the physics-only gain (the offset marginalized) is
    returned. With the identity correlation it equals
    :func:`uncertis.measurement.design.exact_design_information_gain`.

    Args:
        problem: Candidates, basis and condition-dependent noise variance.
        design: Run points (repeats allowed) or an exact design.
        prior_covariance: SPD prior covariance of the basis coefficients.
        correlation: Correlation matrix of the readings in run order
            (identity when ``None``).
        offset_variance: Shared offset variance ``s >= 0``.

    Returns:
        The expected information gain about the coefficients, in nats.

    Raises:
        TypeError: If ``problem`` has the wrong type.
        ValueError: For an empty design or inconsistent shapes.

    Equation:
        [EQ-MEAS-DES-050], [EQ-MEAS-DES-051].

    References:
        [REF-LINDLEY-1956], [REF-CHALONER-VERDINELLI-1995].

    """
    if not isinstance(problem, MeasurementAwareDesignProblem):
        raise TypeError("problem must be a MeasurementAwareDesignProblem")
    runs = _run_list(design)
    rows = tuple(as_vector(problem.basis(x), name="basis value") for x in runs)
    if any(len(r) != len(rows[0]) for r in rows):
        raise ValueError("the basis must return the same length everywhere")
    sds = tuple(math.sqrt(problem.variance_at(x)) for x in runs)
    noise = correlated_noise_covariance(
        sds, correlation, offset_variance=offset_variance
    )
    return gaussian_information_gain_general_noise(rows, prior_covariance, noise)


# ---------------------------------------------------------------------------
# Nonlinear forward models
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NonlinearGainEstimate:
    """Estimate of the expected information gain of a nonlinear design.

    Args:
        value: Estimate in nats.
        standard_error: Monte Carlo standard error over the prior draws
            (zero for the deterministic linearized gain). It omits the bias.
        method: ``"linearized"``, ``"laplace"`` or ``"nested"``.
        bias: ``"approximation"`` (linearized and Laplace; exact for a
            linear model) or ``"upward"`` (nested).
        runs: Number of runs scored.
        outer_samples: Prior draws (0 for the linearized gain).
        inner_samples: Inner draws per outer draw (0 if none).
        model_evaluations: Forward-model evaluations used.

    Equation:
        [EQ-MEAS-DES-052], [EQ-MEAS-DES-053], [EQ-MEAS-DES-054].

    References:
        [REF-RYAN-2003], [REF-TIERNEY-KADANE-1986], [REF-HUAN-MARZOUK-2013].

    """

    value: float
    standard_error: float
    method: str
    bias: str
    runs: int
    outer_samples: int
    inner_samples: int
    model_evaluations: int


@dataclass(frozen=True)
class _Setup:
    """Validated prior, noise factor and runs of a nonlinear gain problem.

    References:
        [EQ-MEAS-DES-052]. No equation is evaluated.

    """

    forward: Forward
    runs: tuple[Vector, ...]
    mean: Vector
    prior_factor: Matrix
    noise_factor: Matrix


@_equation("EQ-MEAS-DES-052")
def _setup(
    forward: Forward,
    runs: Sequence[object] | ExactDesign,
    prior_mean: Sequence[float],
    prior_covariance: Sequence[Sequence[float]],
    noise_covariance: Sequence[Sequence[float]],
) -> _Setup:
    """Validate the inputs of a nonlinear gain problem.

    References:
        [EQ-MEAS-DES-052]. No equation is evaluated.

    """
    if not callable(forward):
        raise TypeError("forward must be callable")
    points = _run_list(runs)
    mean = as_vector(prior_mean, name="prior_mean")
    cov = _symmetric_spd(prior_covariance, "prior_covariance", len(mean))
    noise = _symmetric_spd(noise_covariance, "noise_covariance", len(points))
    return _Setup(forward, points, mean, cholesky(cov), cholesky(noise))


@_equation("EQ-MEAS-DES-052")
def _predict(setup: _Setup, theta: Vector) -> Vector:
    """Return the noise-free readings ``g(theta; x_i)`` of every run.

    References:
        [EQ-MEAS-DES-052]. Evaluates the forward model.

    """
    return tuple(
        require_finite_real(setup.forward(theta, x), name="forward value")
        for x in setup.runs
    )


@_equation("EQ-MEAS-DES-052")
def _jacobian(
    setup: _Setup,
    theta: Vector,
    step: float,
    analytic: RunJacobian | None,
) -> Matrix:
    """Return the ``n`` by ``p`` Jacobian of the readings at ``theta``.

    The analytic row derivative is used when given; otherwise central
    differences with step ``step * max(1, |theta_i|)`` are taken.

    References:
        [EQ-MEAS-DES-052]. Evaluates the Jacobian of the forward model.

    """
    p = len(theta)
    if analytic is not None:
        rows = tuple(
            as_vector(analytic(theta, x), name="jacobian row") for x in setup.runs
        )
        if any(len(r) != p for r in rows):
            raise ValueError("each jacobian row must have one entry per parameter")
        return rows
    columns = []
    for i in range(p):
        delta = step * max(1.0, abs(theta[i]))
        up = (*theta[:i], theta[i] + delta, *theta[i + 1 :])
        dn = (*theta[:i], theta[i] - delta, *theta[i + 1 :])
        g_up, g_dn = _predict(setup, up), _predict(setup, dn)
        columns.append(
            tuple((a - b) / (2.0 * delta) for a, b in zip(g_up, g_dn, strict=True))
        )
    return tuple(tuple(columns[i][j] for i in range(p)) for j in range(len(setup.runs)))


@_equation("EQ-MEAS-DES-052")
@_equation("EQ-MEAS-DES-053")
def _local_gain(
    setup: _Setup, theta: Vector, step: float, analytic: RunJacobian | None
) -> float:
    """Return ``1/2 ln det(I + S J' C^-1 J)`` for the Jacobian at ``theta``.

    References:
        [EQ-MEAS-DES-052], [EQ-MEAS-DES-053]. Evaluates the local gain.

    """
    jac = _jacobian(setup, theta, step, analytic)
    return _gain_whitened(_whiten_columns(setup.noise_factor, jac), setup.prior_factor)


@_equation("EQ-MEAS-DES-052")
def _check_step(step: float) -> float:
    """Validate a positive relative difference step.

    References:
        [EQ-MEAS-DES-052]. No equation is evaluated.

    """
    h = require_finite_real(step, name="step")
    if h <= 0.0:
        raise ValueError("step must be positive")
    return h


@_equation("EQ-MEAS-DES-053")
def _mean_error(values: Sequence[float]) -> tuple[float, float]:
    """Return the mean and the standard error of the mean.

    References:
        [EQ-MEAS-DES-053]. Evaluates ``mean`` and ``sd / sqrt(n)``.

    """
    return (
        math.fsum(values) / len(values),
        statistics.stdev(values) / math.sqrt(len(values)),
    )


@_equation("EQ-MEAS-DES-053")
def _draw(setup: _Setup, generator: random.Random) -> Vector:
    """Draw ``theta = m + P z`` from the prior with a ``random.Random``.

    References:
        [EQ-MEAS-DES-053]. Evaluates the prior sample.

    """
    z = [generator.gauss(0.0, 1.0) for _ in range(len(setup.mean))]
    factor = setup.prior_factor
    return tuple(
        setup.mean[i] + math.fsum(factor[i][j] * z[j] for j in range(i + 1))
        for i in range(len(factor))
    )


@_equation("EQ-MEAS-DES-052")
@_source(
    "REF-HUAN-MARZOUK-2013",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The EIG criterion is present, but no prior-mean Jacobian linearization "
        "with this covariance-based Gaussian gain was located."
    ),
)
@_source(
    "REF-LINDLEY-1956",
    where="Section 6, multivariate Gaussian example, p. 100 (1959 Russian translation)",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the Gaussian gain for the locally linear model. Selecting the "
        "prior mean and building the Jacobian approximation are outside this "
        "example."
    ),
)
@_scientific_method(
    "uncertis.linearized_correlated_gain",
    operation="measurement.design.information_gain",
)
def linearized_correlated_gain(
    forward: Forward,
    runs: Sequence[object] | ExactDesign,
    prior_mean: Sequence[float],
    prior_covariance: Sequence[Sequence[float]],
    noise_covariance: Sequence[Sequence[float]],
    *,
    jacobian: RunJacobian | None = None,
    step: float = 1e-5,
) -> NonlinearGainEstimate:
    """Return the gain of the model linearized at the prior mean.

    The forward model ``g(theta; x)`` is replaced by
    ``g(m; x) + J_m (theta - m)``; the gain of that linear model with the
    noise covariance ``C`` is ``1/2 ln det(I + S J_m' C^-1 J_m)``. It equals
    the closed form of a linear model when ``g`` is linear.

    Args:
        forward: ``(theta, run) -> float`` prediction of one reading.
        runs: Run points (repeats allowed) or an exact design.
        prior_mean: Prior mean ``m`` of the parameters.
        prior_covariance: SPD prior covariance ``S``.
        noise_covariance: SPD covariance ``C`` of the readings in run order.
        jacobian: Optional ``(theta, run) -> d g / d theta`` (length ``p``).
        step: Relative central-difference step when ``jacobian`` is absent.

    Returns:
        The estimate with ``standard_error = 0`` and bias
        ``"approximation"``.

    Raises:
        TypeError: If ``forward`` is not callable.
        ValueError: For inconsistent shapes, a covariance that is not SPD, a
            non-finite prediction or a non-positive step.

    Equation:
        [EQ-MEAS-DES-052].

    References:
        [REF-LINDLEY-1956], [REF-HUAN-MARZOUK-2013].

    """
    setup = _setup(forward, runs, prior_mean, prior_covariance, noise_covariance)
    h = _check_step(step)
    value = _local_gain(setup, setup.mean, h, jacobian)
    p = len(setup.mean)
    evaluations = len(setup.runs) * (1 if jacobian is not None else 2 * p)
    return NonlinearGainEstimate(
        value, 0.0, "linearized", "approximation", len(setup.runs), 0, 0, evaluations
    )


@_equation("EQ-MEAS-DES-053")
@_source(
    "REF-HUAN-MARZOUK-2013",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The nested estimator in Section 2.3 and the paper's examples do not "
        "derive the correlated-noise Gauss-Newton Laplace formula."
    ),
)
@_source("REF-TIERNEY-KADANE-1986", where=None, relation="background")
@_scientific_method(
    "uncertis.laplace_correlated_gain", operation="measurement.design.information_gain"
)
def laplace_correlated_gain(
    forward: Forward,
    runs: Sequence[object] | ExactDesign,
    prior_mean: Sequence[float],
    prior_covariance: Sequence[Sequence[float]],
    noise_covariance: Sequence[Sequence[float]],
    *,
    samples: int = 500,
    jacobian: RunJacobian | None = None,
    step: float = 1e-5,
    seed: int | RandomStream | None = None,
) -> NonlinearGainEstimate:
    """Estimate the gain by the Gauss-Newton Laplace approximation.

    For each prior draw ``theta_n`` the posterior is approximated by
    ``N(theta_n, (S^-1 + J_n' C^-1 J_n)^-1)`` with the Jacobian at the
    draw, and the information gain is the average over draws of
    ``1/2 ln det(I + S J_n' C^-1 J_n)``. The standard error is that of the
    average over draws. For a model linear in ``theta`` the Jacobian does
    not depend on the draw and the estimate equals the closed form with zero
    standard error.

    Args:
        forward: ``(theta, run) -> float`` prediction of one reading.
        runs: Run points (repeats allowed) or an exact design.
        prior_mean: Prior mean of the parameters.
        prior_covariance: SPD prior covariance.
        noise_covariance: SPD covariance of the readings in run order.
        samples: Number of prior draws (at least 2).
        jacobian: Optional ``(theta, run) -> d g / d theta``.
        step: Relative central-difference step when ``jacobian`` is absent.
        seed: Integer seed or stream.

    Returns:
        The estimate with bias ``"approximation"``.

    Raises:
        TypeError: If ``forward`` is not callable.
        ValueError: For invalid sizes, shapes or covariances.

    Equation:
        [EQ-MEAS-DES-053].

    References:
        [REF-TIERNEY-KADANE-1986], [REF-HUAN-MARZOUK-2013].

    """
    setup = _setup(forward, runs, prior_mean, prior_covariance, noise_covariance)
    h = _check_step(step)
    count = require_non_negative_integer(samples, name="samples")
    if count < 2:
        raise ValueError("samples must be at least 2")
    generator = resolve_stream(seed).child("theta").generator()
    terms = [
        _local_gain(setup, _draw(setup, generator), h, jacobian) for _ in range(count)
    ]
    value, error = _mean_error(terms)
    p = len(setup.mean)
    evaluations = count * len(setup.runs) * (1 if jacobian is not None else 2 * p)
    return NonlinearGainEstimate(
        value, error, "laplace", "approximation", len(setup.runs), count, 0, evaluations
    )


@_equation("EQ-MEAS-DES-054")
@_source(
    "REF-HUAN-MARZOUK-2013",
    where="Section 2.3, Eqs. (8)-(10)",
    review="equation_read",
    relation="background",
    note=(
        "The generic likelihood and prior averages admit a joint observation "
        "density. Substituting the code's correlated Gaussian likelihood yields "
        "the same estimator."
    ),
)
@_source("REF-RYAN-2003", where=None, relation="background")
@_scientific_method(
    "uncertis.nested_correlated_gain", operation="measurement.design.information_gain"
)
def nested_correlated_gain(
    forward: Forward,
    runs: Sequence[object] | ExactDesign,
    prior_mean: Sequence[float],
    prior_covariance: Sequence[Sequence[float]],
    noise_covariance: Sequence[Sequence[float]],
    *,
    samples: int = 500,
    inner: int = 100,
    seed: int | RandomStream | None = None,
) -> NonlinearGainEstimate:
    """Estimate the gain by nested Monte Carlo with correlated noise.

    ``EIG_hat = (1/N) sum_n [ln p(y_n | theta_n) - ln((1/M) sum_m
    p(y_n | theta_nm))]`` with ``y_n = g(theta_n) + L z_n``, ``C = L L'``.
    The normalizing constants of the two densities cancel, and the kernel of
    a prediction ``g`` is ``-1/2 |L^-1 (y - g)|^2``. The inner log-mean is
    biased low (Jensen), so the estimate is biased upward by an amount of
    order ``1 / M``.

    Args:
        forward: ``(theta, run) -> float`` prediction of one reading.
        runs: Run points (repeats allowed) or an exact design.
        prior_mean: Prior mean of the parameters.
        prior_covariance: SPD prior covariance.
        noise_covariance: SPD covariance of the readings in run order.
        samples: Outer draws ``N`` (at least 2).
        inner: Inner draws ``M`` (at least 1).
        seed: Integer seed or stream.

    Returns:
        The estimate with bias ``"upward"``.

    Raises:
        TypeError: If ``forward`` is not callable.
        ValueError: For invalid sizes, shapes or covariances.

    Equation:
        [EQ-MEAS-DES-054].

    References:
        [REF-RYAN-2003], [REF-HUAN-MARZOUK-2013].

    """
    setup = _setup(forward, runs, prior_mean, prior_covariance, noise_covariance)
    n_outer = require_non_negative_integer(samples, name="samples")
    n_inner = require_non_negative_integer(inner, name="inner")
    if n_outer < 2 or n_inner < 1:
        raise ValueError("samples must be at least 2 and inner at least 1")
    stream = resolve_stream(seed)
    theta_rng = stream.child("theta").generator()
    noise_rng = stream.child("noise").generator()
    lower = setup.noise_factor
    n = len(setup.runs)

    def kernel(y: Vector, g: Vector) -> float:
        """Return ``-1/2 |L^-1 (y - g)|^2`` for the data ``y`` and prediction.

        References:
            [EQ-MEAS-DES-054].

        """
        white = solve_lower(lower, tuple(a - b for a, b in zip(y, g, strict=True)))
        return -0.5 * math.fsum(w * w for w in white)

    terms = []
    for index in range(n_outer):
        theta = _draw(setup, theta_rng)
        center = _predict(setup, theta)
        z = [noise_rng.gauss(0.0, 1.0) for _ in range(n)]
        y = tuple(
            center[i] + math.fsum(lower[i][j] * z[j] for j in range(i + 1))
            for i in range(n)
        )
        inner_rng = stream.child("inner", index).generator()
        contrast = [
            kernel(y, _predict(setup, _draw(setup, inner_rng))) for _ in range(n_inner)
        ]
        top = max(contrast)
        log_evidence = top + math.log(
            math.fsum(math.exp(v - top) for v in contrast) / n_inner
        )
        terms.append(kernel(y, center) - log_evidence)
    value, error = _mean_error(terms)
    return NonlinearGainEstimate(
        value,
        error,
        "nested",
        "upward",
        n,
        n_outer,
        n_inner,
        n_outer * (1 + n_inner) * n,
    )


# ---------------------------------------------------------------------------
# Level-dependent changeover costs
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RampCost:
    """Cost of moving a factor between levels with a ramp and a fixed part.

    ``c(a, b) = 0`` for ``a = b`` and
    ``fixed + up * max(b - a, 0) + down * max(a - b, 0)`` otherwise, so that
    raising and lowering the level can cost differently.

    Args:
        up: Non-negative cost per unit of increase.
        down: Non-negative cost per unit of decrease.
        fixed: Non-negative cost of any change.

    Raises:
        ValueError: If a cost is negative or not finite.

    Equation:
        [EQ-MEAS-DES-055].

    References:
        [REF-ATKINSON-DONEV-TOBIAS-2007].

    """

    up: float
    down: float
    fixed: float = 0.0

    @_equation("EQ-MEAS-DES-055")
    def __post_init__(self) -> None:
        """Validate the three costs.

        References:
            [EQ-MEAS-DES-055]. No equation is evaluated.

        """
        for name in ("up", "down", "fixed"):
            value = require_finite_real(getattr(self, name), name=name)
            if value < 0.0:
                raise ValueError(f"{name} must be non-negative")

    @_equation("EQ-MEAS-DES-055")
    def __call__(self, start: float, stop: float) -> float:
        """Return the cost of moving from level ``start`` to level ``stop``.

        References:
            [EQ-MEAS-DES-055]. Evaluates the ramp cost.

        """
        if start == stop:
            return 0.0
        return (
            self.fixed
            + self.up * max(stop - start, 0.0)
            + self.down * max(start - stop, 0.0)
        )


@dataclass(frozen=True)
class LevelChangeoverCosts:
    """Cost model of an ordered run sequence with level-dependent changeovers.

    The total cost of runs ``x_1, ..., x_n`` in this order is
    ``setup + sum_i u(x_i) + sum_i sum_k c_k(x_(i-1),k, x_ik)``: a fixed
    setup cost, a cost per run and, for every factor ``k``, the cost
    ``c_k(a, b)`` of moving from the level of the previous run to the level
    of this one. With ``initial_levels`` the first run also pays for the move
    from the apparatus state; without it the first run pays no change.
    ``c_k`` may be asymmetric, may be positive for ``a = b`` and need not obey
    the triangle inequality.

    Args:
        level_costs: One function ``c_k(from_level, to_level) >= 0`` per
            factor, for example :class:`RampCost`.
        run_cost: Optional ``u(x) >= 0`` of one run (zero when ``None``).
        setup_cost: Non-negative fixed cost.
        initial_levels: Apparatus levels before the first run, or ``None``.

    Raises:
        ValueError: If there is no factor, a cost is negative or not
            finite, or ``initial_levels`` has the wrong length.

    Equation:
        [EQ-MEAS-DES-055].

    References:
        [REF-ATKINSON-DONEV-TOBIAS-2007].

    """

    level_costs: tuple[LevelCost, ...]
    run_cost: Callable[[Vector], float] | None = None
    setup_cost: float = 0.0
    initial_levels: Vector | None = None

    @_equation("EQ-MEAS-DES-055")
    def __post_init__(self) -> None:
        """Validate and normalize the cost model.

        References:
            [EQ-MEAS-DES-055]. No equation is evaluated.

        """
        costs = tuple(self.level_costs)
        if not costs or not all(callable(c) for c in costs):
            raise ValueError("level_costs needs one callable per factor")
        object.__setattr__(self, "level_costs", costs)
        if self.run_cost is not None and not callable(self.run_cost):
            raise TypeError("run_cost must be callable")
        setup = require_finite_real(self.setup_cost, name="setup_cost")
        if setup < 0.0:
            raise ValueError("setup_cost must be non-negative")
        if self.initial_levels is not None:
            levels = as_vector(self.initial_levels, name="initial_levels")
            if len(levels) != len(costs):
                raise ValueError("initial_levels needs one level per factor")
            object.__setattr__(self, "initial_levels", levels)

    @_equation("EQ-MEAS-DES-055")
    def move(self, start: Vector, stop: Vector) -> float:
        """Return ``sum_k c_k(start_k, stop_k)`` for two level vectors.

        Raises:
            ValueError: If a level vector has the wrong length or a cost is
                negative or not finite.

        References:
            [EQ-MEAS-DES-055]. Evaluates the changeover cost of one move.

        """
        if len(start) != len(self.level_costs) or len(stop) != len(self.level_costs):
            raise ValueError("a run needs one level per factor")
        parts = []
        for cost, a, b in zip(self.level_costs, start, stop, strict=True):
            value = require_finite_real(cost(a, b), name="level cost")
            if value < 0.0:
                raise ValueError("level costs must be non-negative")
            parts.append(value)
        return math.fsum(parts)

    @_equation("EQ-MEAS-DES-055")
    def run(self, point: Vector) -> float:
        """Return the cost ``u(x)`` of one run.

        References:
            [EQ-MEAS-DES-055]. Evaluates the per-run cost.

        """
        if self.run_cost is None:
            return 0.0
        value = require_finite_real(self.run_cost(point), name="run cost")
        if value < 0.0:
            raise ValueError("run costs must be non-negative")
        return value


@_equation("EQ-MEAS-DES-055")
def _record(
    costs: LevelChangeoverCosts, order: Sequence[Vector]
) -> ChangeoverCostReport:
    """Return the cost record of an ordered list of runs.

    References:
        [EQ-MEAS-DES-055]. Evaluates the total cost of the order.

    """
    width = len(costs.level_costs)
    changes = [0] * width
    moves = []
    previous = costs.initial_levels
    for point in order:
        if len(point) != width:
            raise ValueError("a run needs one level per factor")
        if previous is not None:
            moves.append(costs.move(previous, point))
            for k, (a, b) in enumerate(zip(previous, point, strict=True)):
                if a != b:
                    changes[k] += 1
        previous = point
    changeover = math.fsum(moves)
    run = math.fsum(costs.run(point) for point in order)
    return ChangeoverCostReport(
        run_order=tuple(order),
        run_cost=run,
        setup_cost=costs.setup_cost,
        changeover_cost=changeover,
        total_cost=costs.setup_cost + run + changeover,
        changes=tuple(changes),
    )


@_equation("EQ-MEAS-DES-055")
@_source("REF-ATKINSON-DONEV-TOBIAS-2007", where=None, relation="background")
@_scientific_method(
    "uncertis.level_run_order_cost", operation="measurement.design.run_order_plan"
)
def level_run_order_cost(
    run_order: Sequence[object], costs: LevelChangeoverCosts
) -> ChangeoverCostReport:
    """Return the cost record of a given run order.

    Args:
        run_order: Runs in execution order (one level per factor).
        costs: Level-dependent changeover costs.

    Returns:
        The cost split into setup, runs and changeovers, with the number of
        level changes of each factor.

    Raises:
        TypeError: If ``costs`` has the wrong type.
        ValueError: If the order is empty or a run has the wrong length.

    Equation:
        [EQ-MEAS-DES-055].

    References:
        [REF-ATKINSON-DONEV-TOBIAS-2007].

    """
    if not isinstance(costs, LevelChangeoverCosts):
        raise TypeError("costs must be LevelChangeoverCosts")
    order = tuple(_as_run(r) for r in run_order)
    if not order:
        raise ValueError("the run order must not be empty")
    return _record(costs, order)


@_equation("EQ-MEAS-DES-055")
@_source("REF-ATKINSON-DONEV-TOBIAS-2007", where=None, relation="background")
@_scientific_method(
    "uncertis.best_level_run_order", operation="measurement.design.run_order_plan"
)
def best_level_run_order(
    runs: Sequence[object] | ExactDesign, costs: LevelChangeoverCosts
) -> ChangeoverCostReport:
    """Return the cheapest order of a multiset of runs and its cost record.

    The state of the dynamic programme is the vector of counts of each
    distinct point already run and the point run last; the cost of a state
    is the least cost of any order that reaches it, and a step appends one
    more run of a point whose count is not exhausted. No symmetry or metric
    property of the costs is used, so repeats of a point may be separated
    when that is cheaper. Among orders of equal cost the one the programme
    reaches first is returned.

    Args:
        runs: Run points (repeats allowed) or an exact design.
        costs: Level-dependent changeover costs.

    Returns:
        The cost record of the cheapest order; its ``run_order`` is the
        order to execute.

    Raises:
        TypeError: If ``costs`` has the wrong type.
        ValueError: If a run has the wrong length, the design is empty or
            the product of one plus the replicate counts exceeds 100000.

    Equation:
        [EQ-MEAS-DES-055].

    References:
        [REF-ATKINSON-DONEV-TOBIAS-2007].

    """
    if not isinstance(costs, LevelChangeoverCosts):
        raise TypeError("costs must be LevelChangeoverCosts")
    points = _run_list(runs)
    counts_by_point: dict[Vector, int] = {}
    for point in points:
        counts_by_point[point] = counts_by_point.get(point, 0) + 1
    distinct = sorted(counts_by_point)
    k = len(distinct)
    counts = [counts_by_point[p] for p in distinct]
    radix = [1] * k
    for i in range(1, k):
        radix[i] = radix[i - 1] * (counts[i - 1] + 1)
    total_states = radix[-1] * (counts[-1] + 1)
    if total_states > _MAX_STATES:
        raise ValueError(f"at most {_MAX_STATES} states: reduce the design")
    step = [[costs.move(a, b) for b in distinct] for a in distinct]
    start = [
        0.0 if costs.initial_levels is None else costs.move(costs.initial_levels, p)
        for p in distinct
    ]
    best = [[math.inf] * k for _ in range(total_states)]
    parent = [[-1] * k for _ in range(total_states)]
    for j in range(k):
        best[radix[j]][j] = start[j]
    for state in range(1, total_states):
        used = [(state // radix[i]) % (counts[i] + 1) for i in range(k)]
        for last in range(k):
            here = best[state][last]
            if here == math.inf:
                continue
            for nxt in range(k):
                if used[nxt] >= counts[nxt]:
                    continue
                slot = state + radix[nxt]
                cost = here + step[last][nxt]
                if cost < best[slot][nxt] - _TOLERANCE:
                    best[slot][nxt] = cost
                    parent[slot][nxt] = last
    full = total_states - 1
    end = min(range(k), key=lambda i: (best[full][i], i))
    path: list[int] = []
    state, node = full, end
    while node >= 0:
        path.append(node)
        previous = parent[state][node]
        state -= radix[node]
        node = previous
    path.reverse()
    return _record(costs, [distinct[i] for i in path])
