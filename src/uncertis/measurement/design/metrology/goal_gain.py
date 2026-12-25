"""Goal-oriented gain for a nonlinear target of a linear Gaussian model.

The gain of :func:`~uncertis.measurement.design.linear_gaussian_information_gain`
is the information about all parameters. A mission quantity is often a
function ``tau = g(theta)`` of them, and a design that is good for ``theta``
need not be good for ``g`` (EQ-MEAS-DES-115, EQ-MEAS-DES-116, EQ-MEAS-DES-117).

The readings are ``y = F theta + e`` with ``e ~ N(0, R)``, ``R = diag(r)`` the
condition-dependent variances of the problem, and the prior is ``theta ~ N(m,
V)``. The target is observed through a smoothed copy ``tau_h = g(theta) + h
xi`` with ``xi ~ N(0, I)`` and a target noise ``h >= 0``; the goal-oriented
gain is the mutual information ``I(y; tau_h)`` (for ``h = 0`` the mutual
information of the target itself).

For a linear target ``g(theta) = G theta + c`` everything is Gaussian and
``I(y; tau_h) = 1/2 [ln det(G V G' + h^2 I) - ln det(G V_post G' + h^2 I)]``
with the posterior covariance ``V_post = (V^-1 + F' R^-1 F)^-1``, which does
not depend on the data. The linearised gain of a nonlinear target replaces
``G`` by the Jacobian of ``g`` at the prior mean, so it equals the
linear-target gain exactly when ``g`` is linear. The nested Monte Carlo gain
(for ``h > 0``) averages over prior draws the difference of the logarithms
of ``p(y | tau_h)`` and ``p(y)``, with ``p(y | tau_h)`` estimated by weighting
inner prior draws by the Gaussian density of the observed target given
``g(theta')`` (a self-normalised importance estimate) and ``p(y)`` by the
plain inner average; it needs no linearisation and converges to the gain of
the smoothed target as the inner sample grows. A design is chosen among
multisets of candidate points by exhaustive enumeration of the linearised gain
or by ranking given designs with either gain. Everything here is derived for
this module; the Gaussian mutual information is classical and was not read.
Goal-oriented criteria in the literature [REF-ATTIA-ALEXANDERIAN-SAIBABA-2018]
use other formulations; nothing here is taken from them.

Main entry points:
    ``linear_target_information_gain``: exact gain of a linear target.
    ``linearized_goal_gain``: gain of a nonlinear target through its Jacobian.
    ``nested_goal_gain``: nested Monte Carlo gain of the smoothed target.
    ``rank_goal_designs``: rank given designs by either gain.
    ``best_goal_design``: exhaustive best multiset of candidate points.
    ``numerical_target_jacobian``: five-point central-difference Jacobian.

Assumptions:
    Linear-Gaussian readings with known variances, a Gaussian prior, a smooth
    target (for the Jacobian), at most as many target components as
    parameters, and a target Jacobian of full row rank at the prior mean.

Common pitfalls:
    - The linearised gain is evaluated at the prior mean; a target that is
      flat there (``g = theta^2`` at ``m = 0``) has a singular Jacobian and
      the gain is not defined.
    - The nested estimate is of the gain of the smoothed target ``g + h xi``;
      a very small ``h`` makes the inner weights degenerate and the estimate
      biased upward unless ``inner`` is large.
    - The inner-sample bias of the logarithms is of order ``1 / inner`` of
      undetermined sign; the reported standard error omits it.
    - The best design for a target generally differs from the D-optimal design
      for ``theta``.

References:
    [REF-ATTIA-ALEXANDERIAN-SAIBABA-2018], [REF-LINDLEY-1956],
    [REF-CHALONER-VERDINELLI-1995], [REF-RYAN-2003].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.core.random_streams import RandomStream, check_seed, resolve_stream
from uncertis.core.validation import (
    require_finite_real,
    require_non_negative_integer,
)
from uncertis.measurement.design.metrology.gain import MeasurementAwareDesignProblem
from uncertis.measurement.design.optimal.classical import ExactDesign
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    as_matrix,
    as_vector,
    cholesky,
    inverse_spd,
    log_det_spd,
)

__all__ = [
    "GoalDesignResult",
    "GoalGain",
    "GoalGainEstimate",
    "RankedGoalDesign",
    "best_goal_design",
    "linear_target_information_gain",
    "linearized_goal_gain",
    "nested_goal_gain",
    "numerical_target_jacobian",
    "rank_goal_designs",
]

_MAX_ENUMERATION = 200_000
_STEP_FRACTION = 1.0 / 64.0
_LOG_2PI = math.log(2.0 * math.pi)

Target = Callable[[Vector], "float | Sequence[float]"]
JacobianFunction = Callable[[Vector], Sequence[Sequence[float]]]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@_equation("EQ-MEAS-DES-115")
def _run_points(design: Sequence[object] | ExactDesign) -> tuple[Vector, ...]:
    """Return the run points of a design as tuples of floats.

    References:
        [EQ-MEAS-DES-115]. No equation is evaluated.

    """
    if isinstance(design, ExactDesign):
        return design.runs()
    points = []
    for value in design:
        if isinstance(value, Sequence) and not isinstance(value, str):
            points.append(tuple(float(x) for x in value))
        else:
            points.append((float(value),))  # type: ignore[arg-type]
    return tuple(points)


@dataclass(frozen=True, slots=True)
class _Model:
    """Validated linear-Gaussian model of a design.

    References:
        [EQ-MEAS-DES-115]. No equation is evaluated.

    """

    rows: Matrix
    variances: Vector
    mean: Vector
    prior: Matrix


@_equation("EQ-MEAS-DES-115")
def _model(
    problem: MeasurementAwareDesignProblem,
    design: Sequence[object] | ExactDesign,
    prior_mean: Sequence[float],
    prior_covariance: Sequence[Sequence[float]],
) -> _Model:
    """Validate the problem, the design and the Gaussian prior.

    References:
        [EQ-MEAS-DES-115]. No equation is evaluated beyond validation.

    """
    if not isinstance(problem, MeasurementAwareDesignProblem):
        raise TypeError("problem must be a MeasurementAwareDesignProblem")
    points = _run_points(design)
    if not points:
        raise ValueError("design must contain at least one run")
    rows = tuple(as_vector(problem.basis(p), name="basis value") for p in points)
    width = len(rows[0])
    if width == 0 or any(len(r) != width for r in rows):
        raise ValueError("the basis must return the same positive length everywhere")
    variances = tuple(problem.variance_at(p) for p in points)
    mean = as_vector(prior_mean, name="prior_mean")
    prior = as_matrix(prior_covariance, name="prior_covariance")
    if len(mean) != width or len(prior) != width:
        raise ValueError("prior_mean and prior_covariance must match the basis length")
    if any(len(row) != width for row in prior):
        raise ValueError("prior_covariance must be square")
    for i in range(width):
        for j in range(i):
            tolerance = 1e-12 * (1.0 + abs(prior[i][j]) + abs(prior[j][i]))
            if abs(prior[i][j] - prior[j][i]) > tolerance:
                raise ValueError("prior_covariance must be symmetric")
    cholesky(prior)
    return _Model(rows, variances, mean, prior)


@_equation("EQ-MEAS-DES-115")
def _target_noise(value: float) -> float:
    """Validate the target noise ``h >= 0``.

    References:
        [EQ-MEAS-DES-115]. No equation is evaluated.

    """
    h = require_finite_real(value, name="target_noise")
    if h < 0.0:
        raise ValueError("target_noise must be non-negative")
    return h


@_equation("EQ-MEAS-DES-115")
def _values(target: Target, theta: Vector) -> Vector:
    """Return the target at a point as a vector.

    References:
        [EQ-MEAS-DES-115]. No equation is evaluated.

    """
    value = target(theta)
    if isinstance(value, Sequence) and not isinstance(value, str):
        return as_vector(value, name="target value")
    return (require_finite_real(value, name="target value"),)


# ---------------------------------------------------------------------------
# Linear and linearised gains
# ---------------------------------------------------------------------------


@_equation("EQ-MEAS-DES-115")
@_source("REF-ATTIA-ALEXANDERIAN-SAIBABA-2018", where=None, relation="background")
@_scientific_method(
    "uncertis.numerical_target_jacobian", operation="numerics.differentiation.jacobian"
)
def numerical_target_jacobian(
    target: Target,
    point: Sequence[float],
    steps: Sequence[float],
) -> Matrix:
    """Return the Jacobian of a target by five-point central differences.

    Column ``k`` is ``[g(x - 2 h e_k) - 8 g(x - h e_k) + 8 g(x + h e_k) -
    g(x + 2 h e_k)] / (12 h)`` with ``h = steps[k]``; the error is of order
    ``h^4`` and the formula is exact for a polynomial of degree four.

    Args:
        target: Function of a parameter tuple returning a number or a
            sequence.
        point: Point of evaluation.
        steps: Positive step for every coordinate.

    Returns:
        The ``q`` by ``p`` Jacobian.

    Raises:
        ValueError: If the sizes disagree or a step is not positive.

    Equation:
        [EQ-MEAS-DES-115].

    References:
        [REF-ATTIA-ALEXANDERIAN-SAIBABA-2018].

    """
    x = as_vector(point, name="point")
    h = as_vector(steps, name="steps")
    if len(h) != len(x) or any(not s > 0.0 for s in h):
        raise ValueError("steps must be positive, one per coordinate")
    columns = []
    for k, step in enumerate(h):

        def shifted(factor: float, k: int = k, step: float = step) -> Vector:
            """Return the target at ``x + factor * step * e_k``.

            References:
                [EQ-MEAS-DES-115].

            """
            moved = list(x)
            moved[k] += factor * step
            return _values(target, tuple(moved))

        lo2, lo1, hi1, hi2 = shifted(-2.0), shifted(-1.0), shifted(1.0), shifted(2.0)
        if not len(lo2) == len(lo1) == len(hi1) == len(hi2):
            raise ValueError("the target must return the same length everywhere")
        columns.append(
            tuple(
                (lo2[i] - 8.0 * lo1[i] + 8.0 * hi1[i] - hi2[i]) / (12.0 * step)
                for i in range(len(lo2))
            )
        )
    return tuple(
        tuple(columns[k][i] for k in range(len(x))) for i in range(len(columns[0]))
    )


@_equation("EQ-MEAS-DES-115")
def _jacobian(
    model: _Model,
    target: Target,
    jacobian: JacobianFunction | None,
    steps: Sequence[float] | None,
) -> Matrix:
    """Return the target Jacobian at the prior mean.

    References:
        [EQ-MEAS-DES-115]. Evaluates the Jacobian.

    """
    width = len(model.mean)
    if jacobian is not None:
        matrix = as_matrix(jacobian(model.mean), name="jacobian")
        if any(len(row) != width for row in matrix):
            raise ValueError("jacobian must have one column per parameter")
        return matrix
    if steps is None:
        steps = tuple(
            _STEP_FRACTION * math.sqrt(model.prior[k][k]) for k in range(width)
        )
    return numerical_target_jacobian(target, model.mean, steps)


@_equation("EQ-MEAS-DES-115")
def _posterior_covariance(model: _Model) -> Matrix:
    """Return ``V_post = (V^-1 + F' R^-1 F)^-1``.

    References:
        [EQ-MEAS-DES-115]. Evaluates the posterior covariance.

    """
    width = len(model.mean)
    precision = inverse_spd(model.prior)
    info = tuple(
        tuple(
            precision[a][b]
            + math.fsum(
                model.rows[i][a] * model.rows[i][b] / model.variances[i]
                for i in range(len(model.rows))
            )
            for b in range(width)
        )
        for a in range(width)
    )
    return inverse_spd(info)


@_equation("EQ-MEAS-DES-115")
def _sandwich(g: Matrix, cov: Matrix, noise: float) -> Matrix:
    """Return ``G C G' + noise^2 I``.

    References:
        [EQ-MEAS-DES-115]. Evaluates the target covariance.

    """
    q, p = len(g), len(cov)
    left = tuple(
        tuple(math.fsum(g[i][a] * cov[a][b] for a in range(p)) for b in range(p))
        for i in range(q)
    )
    return tuple(
        tuple(
            math.fsum(left[i][b] * g[j][b] for b in range(p))
            + (noise * noise if i == j else 0.0)
            for j in range(q)
        )
        for i in range(q)
    )


@_equation("EQ-MEAS-DES-115")
def _gain_from(model: _Model, g: Matrix, noise: float) -> tuple[float, Matrix, Matrix]:
    """Return the gain and the two target covariances of a target matrix.

    References:
        [EQ-MEAS-DES-115]. Evaluates the Gaussian mutual information.

    """
    if len(g) > len(model.mean):
        raise ValueError("the target must not have more components than parameters")
    prior_cov = _sandwich(g, model.prior, noise)
    post_cov = _sandwich(g, _posterior_covariance(model), noise)
    gain = 0.5 * (log_det_spd(prior_cov) - log_det_spd(post_cov))
    return gain, prior_cov, post_cov


@_equation("EQ-MEAS-DES-115")
@_source(
    "REF-ATTIA-ALEXANDERIAN-SAIBABA-2018",
    where="arXiv:1802.06517, Section 3.1, Theorem 3.3",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
@_source(
    "REF-CHALONER-VERDINELLI-1995",
    where="Sections 2.2 and 2.4, Eq. (9), pp. 277, 280",
    review="locator_checked",
    relation="background",
    note=(
        "Discusses linear targets and gives the posterior-predictive versus "
        "prior-predictive information utility. The target noise "
        "parameterization is local."
    ),
)
@_scientific_method(
    "uncertis.linear_target_information_gain",
    operation="measurement.design.target_information_gain",
)
def linear_target_information_gain(
    problem: MeasurementAwareDesignProblem,
    design: Sequence[object] | ExactDesign,
    prior_covariance: Sequence[Sequence[float]],
    target_matrix: Sequence[Sequence[float]],
    *,
    target_noise: float = 0.0,
) -> float:
    """Return the exact gain about the linear target ``G theta`` (plus noise).

    The gain is ``1/2 [ln det(G V G' + h^2 I) - ln det(G V_post G' + h^2 I)]``
    with ``V_post = (V^-1 + F' R^-1 F)^-1`` (derived here from the Gaussian
    mutual information). It does not depend on the prior mean or the offset of
    the target.

    Args:
        problem: Candidates, basis and noise variance.
        design: Run points (repeats allowed) or an exact design.
        prior_covariance: Prior covariance ``V``.
        target_matrix: The ``q`` by ``p`` matrix ``G`` with full row rank.
        target_noise: Standard deviation ``h >= 0`` of the observation noise
            of the target.

    Returns:
        The gain in nats.

    Raises:
        ValueError: If a shape disagrees, ``G`` has more rows than columns or
            is rank deficient with ``h = 0``.

    Equation:
        [EQ-MEAS-DES-115].

    References:
        [REF-ATTIA-ALEXANDERIAN-SAIBABA-2018], [REF-CHALONER-VERDINELLI-1995].

    """
    width = len(as_matrix(prior_covariance, name="prior_covariance"))
    model = _model(problem, design, (0.0,) * width, prior_covariance)
    g = as_matrix(target_matrix, name="target_matrix")
    if any(len(row) != width for row in g):
        raise ValueError("target_matrix must have one column per parameter")
    return _gain_from(model, g, _target_noise(target_noise))[0]


@dataclass(frozen=True, slots=True)
class GoalGain:
    """Linearised gain about a target and the quantities behind it.

    Args:
        gain: ``1/2 [ln det C_prior - ln det C_post]`` (nats).
        jacobian: The ``q`` by ``p`` Jacobian at the prior mean.
        prior_covariance: ``J V J' + h^2 I``.
        posterior_covariance: ``J V_post J' + h^2 I``.
        target_noise: The target noise ``h``.
        runs: Number of runs.

    Equation:
        [EQ-MEAS-DES-115].

    References:
        [REF-ATTIA-ALEXANDERIAN-SAIBABA-2018].

    """

    gain: float
    jacobian: Matrix
    prior_covariance: Matrix
    posterior_covariance: Matrix
    target_noise: float
    runs: int


@_equation("EQ-MEAS-DES-115")
@_source(
    "REF-ATTIA-ALEXANDERIAN-SAIBABA-2018",
    where="arXiv:1802.06517, Section 3.5",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
@_source(
    "REF-CHALONER-VERDINELLI-1995",
    where="Sections 2.4 and 4.4, Eq. (9)",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the target-oriented predictive utility and local design "
        "background. Linearization at the prior mean is a library choice."
    ),
)
@_scientific_method(
    "uncertis.linearized_goal_gain",
    operation="measurement.design.target_information_gain",
)
def linearized_goal_gain(
    problem: MeasurementAwareDesignProblem,
    design: Sequence[object] | ExactDesign,
    prior_mean: Sequence[float],
    prior_covariance: Sequence[Sequence[float]],
    target: Target,
    *,
    jacobian: JacobianFunction | None = None,
    steps: Sequence[float] | None = None,
    target_noise: float = 0.0,
) -> GoalGain:
    """Return the gain about ``g(theta)`` with ``g`` linearised at the prior mean.

    The Jacobian ``J`` of ``g`` at ``m`` replaces the matrix ``G`` of
    :func:`linear_target_information_gain` (derived here), so the two agree
    exactly when ``g`` is linear.

    Args:
        problem: Candidates, basis and noise variance.
        design: Run points or an exact design.
        prior_mean: Prior mean ``m`` (the point of linearisation).
        prior_covariance: Prior covariance ``V``.
        target: Function of a parameter tuple returning a number or a
            sequence of ``q <= p`` numbers.
        jacobian: Optional analytic Jacobian (``q`` by ``p``) of the target.
        steps: Steps of the central differences when no Jacobian is given;
            the default is ``sqrt(V_kk) / 64`` per coordinate.
        target_noise: Standard deviation ``h >= 0`` of the target noise.

    Returns:
        The gain with the Jacobian and the two target covariances.

    Raises:
        ValueError: If the target is flat at the prior mean (a singular
            target covariance with ``h = 0``) or a shape disagrees.

    Equation:
        [EQ-MEAS-DES-115].

    References:
        [REF-ATTIA-ALEXANDERIAN-SAIBABA-2018, arXiv:1802.06517, Section 3.5],
        [REF-CHALONER-VERDINELLI-1995].

    """
    model = _model(problem, design, prior_mean, prior_covariance)
    g = _jacobian(model, target, jacobian, steps)
    h = _target_noise(target_noise)
    gain, prior_cov, post_cov = _gain_from(model, g, h)
    return GoalGain(
        gain=gain,
        jacobian=g,
        prior_covariance=prior_cov,
        posterior_covariance=post_cov,
        target_noise=h,
        runs=len(model.rows),
    )


# ---------------------------------------------------------------------------
# Nested Monte Carlo
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GoalGainEstimate:
    """Nested Monte Carlo estimate of the gain about a smoothed target.

    Args:
        value: Mean over the outer draws of ``ln p(y | tau_h) - ln p(y)``.
        standard_error: Monte Carlo standard error over the outer draws.
        outer: Number of outer draws.
        inner: Number of inner draws.
        target_noise: The target noise ``h > 0``.

    Equation:
        [EQ-MEAS-DES-116].

    References:
        [REF-RYAN-2003], [REF-CHALONER-VERDINELLI-1995].

    """

    value: float
    standard_error: float
    outer: int
    inner: int
    target_noise: float


@_equation("EQ-MEAS-DES-116")
def _log_sum_exp(values: Sequence[float]) -> float:
    """Return ``ln(sum(exp(values)))`` without overflow.

    References:
        [EQ-MEAS-DES-116]. Evaluates the log-sum-exp.

    """
    top = max(values)
    return top + math.log(math.fsum(math.exp(v - top) for v in values))


@_equation("EQ-MEAS-DES-116")
@_source(
    "REF-CHALONER-VERDINELLI-1995",
    where="Section 2.4, Eq. (9), p. 280",
    review="locator_checked",
    relation="background",
    note=(
        "Gives predictive information about a target. The noisy target model "
        "and nested Monte Carlo estimator are separate."
    ),
)
@_source("REF-RYAN-2003", where=None, relation="background")
@_scientific_method(
    "uncertis.nested_goal_gain", operation="measurement.design.target_information_gain"
)
def nested_goal_gain(
    problem: MeasurementAwareDesignProblem,
    design: Sequence[object] | ExactDesign,
    prior_mean: Sequence[float],
    prior_covariance: Sequence[Sequence[float]],
    target: Target,
    *,
    target_noise: float,
    outer: int = 500,
    inner: int = 300,
    seed: int | RandomStream | None = 0,
) -> GoalGainEstimate:
    """Estimate the gain about ``g(theta) + h xi`` by nested Monte Carlo.

    Each outer draw simulates ``theta``, ``y`` and ``tau = g(theta) + h xi``.
    With ``L_j = N(y; F theta_j, R)`` and ``w_j = N(tau; g(theta_j), h^2 I)``
    for fresh inner prior draws ``theta_j``, the density of the data given the
    target is estimated by ``sum_j w_j L_j / sum_j w_j`` and the marginal by
    ``mean_j L_j`` (derived here); the outer term is the difference of the
    logarithms. Both estimates carry a bias of order ``1 / inner`` of
    undetermined sign; the standard error omits it.

    Args:
        problem: Candidates, basis and noise variance.
        design: Run points or an exact design.
        prior_mean: Prior mean ``m``.
        prior_covariance: Prior covariance ``V``.
        target: Function of a parameter tuple returning a number or a
            sequence of numbers.
        target_noise: Standard deviation ``h > 0`` of the target noise.
        outer: Number of outer draws, at least two.
        inner: Number of inner draws, at least one.
        seed: Integer seed or stream.

    Returns:
        The estimate and its standard error.

    Raises:
        ValueError: If a size or a value is invalid or ``h`` is not positive.

    Equation:
        [EQ-MEAS-DES-116].

    References:
        [REF-RYAN-2003], [REF-CHALONER-VERDINELLI-1995].

    """
    model = _model(problem, design, prior_mean, prior_covariance)
    h = _target_noise(target_noise)
    if not h > 0.0:
        raise ValueError("target_noise must be positive for the nested estimate")
    n_out = require_non_negative_integer(outer, name="outer")
    n_in = require_non_negative_integer(inner, name="inner")
    if n_out < 2 or n_in < 1:
        raise ValueError("outer must be at least two and inner at least one")
    n, p = len(model.rows), len(model.mean)
    lower = cholesky(model.prior)
    generator = resolve_stream(seed).child("nested-goal").generator()
    const = -0.5 * n * _LOG_2PI - 0.5 * math.fsum(math.log(v) for v in model.variances)

    def draw() -> Vector:
        """Return ``theta ~ N(m, V)``.

        References:
            [EQ-MEAS-DES-116].

        """
        z = [generator.gauss(0.0, 1.0) for _ in range(p)]
        return tuple(
            model.mean[i] + math.fsum(lower[i][j] * z[j] for j in range(i + 1))
            for i in range(p)
        )

    def log_likelihood(y: Vector, theta: Vector) -> float:
        """Return ``ln N(y; F theta, R)``.

        References:
            [EQ-MEAS-DES-116].

        """
        quad = math.fsum(
            (y[i] - math.fsum(model.rows[i][k] * theta[k] for k in range(p))) ** 2
            / model.variances[i]
            for i in range(n)
        )
        return const - 0.5 * quad

    terms: list[float] = []
    for _ in range(n_out):
        theta = draw()
        y = tuple(
            math.fsum(model.rows[i][k] * theta[k] for k in range(p))
            + math.sqrt(model.variances[i]) * generator.gauss(0.0, 1.0)
            for i in range(n)
        )
        tau = tuple(v + h * generator.gauss(0.0, 1.0) for v in _values(target, theta))
        log_l = []
        log_w = []
        for _ in range(n_in):
            inner_theta = draw()
            log_l.append(log_likelihood(y, inner_theta))
            moved = _values(target, inner_theta)
            if len(moved) != len(tau):
                raise ValueError("the target must return the same length everywhere")
            log_w.append(
                -0.5
                * math.fsum((tau[i] - moved[i]) ** 2 for i in range(len(tau)))
                / (h * h)
            )
        conditional = _log_sum_exp([a + b for a, b in zip(log_w, log_l, strict=True)])
        conditional -= _log_sum_exp(log_w)
        marginal = _log_sum_exp(log_l) - math.log(n_in)
        terms.append(conditional - marginal)
    mean = math.fsum(terms) / n_out
    variance = math.fsum((t - mean) ** 2 for t in terms) / (n_out - 1)
    return GoalGainEstimate(
        value=mean,
        standard_error=math.sqrt(variance / n_out),
        outer=n_out,
        inner=n_in,
        target_noise=h,
    )


# ---------------------------------------------------------------------------
# Choice of a design
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RankedGoalDesign:
    """One design of a ranking by the goal-oriented gain.

    Args:
        design: The run points.
        gain: The gain (nats), linearised or nested.
        method: ``"linearized"`` or ``"nested"``.
        standard_error: Monte Carlo standard error (``0.0`` for the
            linearised gain).

    Equation:
        [EQ-MEAS-DES-117].

    References:
        [REF-ATTIA-ALEXANDERIAN-SAIBABA-2018].

    """

    design: tuple[Vector, ...]
    gain: float
    method: str
    standard_error: float


@_equation("EQ-MEAS-DES-117")
@_source("REF-ATTIA-ALEXANDERIAN-SAIBABA-2018", where=None, relation="background")
@_scientific_method(
    "uncertis.rank_goal_designs", operation="measurement.design.goal_design_ranking"
)
def rank_goal_designs(
    problem: MeasurementAwareDesignProblem,
    designs: Sequence[Sequence[object] | ExactDesign],
    prior_mean: Sequence[float],
    prior_covariance: Sequence[Sequence[float]],
    target: Target,
    *,
    method: str = "linearized",
    jacobian: JacobianFunction | None = None,
    steps: Sequence[float] | None = None,
    target_noise: float = 0.0,
    outer: int = 300,
    inner: int = 300,
    seed: int | RandomStream | None = 0,
) -> tuple[RankedGoalDesign, ...]:
    """Rank given designs by the linearised or the nested goal-oriented gain.

    The nested method gives every design the same seed (common random
    numbers), so the differences between designs are less noisy than the
    gains. Ties keep the input order.

    Args:
        problem: Candidates, basis and noise variance.
        designs: The designs to rank.
        prior_mean: Prior mean ``m``.
        prior_covariance: Prior covariance ``V``.
        target: The target function.
        method: ``"linearized"`` or ``"nested"``.
        jacobian: Optional analytic Jacobian.
        steps: Steps of the central differences.
        target_noise: Target noise ``h`` (positive for ``"nested"``).
        outer: Outer draws of the nested method.
        inner: Inner draws of the nested method.
        seed: Seed of the nested method.

    Returns:
        The designs from the highest gain to the lowest.

    Raises:
        ValueError: If there are no designs or the method is unknown.

    Equation:
        [EQ-MEAS-DES-117].

    References:
        [REF-ATTIA-ALEXANDERIAN-SAIBABA-2018].

    """
    integer_at_least(outer, "outer", 0)
    integer_at_least(inner, "inner", 0)
    check_seed(seed)
    if method not in ("linearized", "nested"):
        raise ValueError("method must be 'linearized' or 'nested'")
    if not designs:
        raise ValueError("designs must not be empty")
    ranked = []
    for design in designs:
        points = _run_points(design)
        if method == "linearized":
            result = linearized_goal_gain(
                problem,
                points,
                prior_mean,
                prior_covariance,
                target,
                jacobian=jacobian,
                steps=steps,
                target_noise=target_noise,
            )
            ranked.append(RankedGoalDesign(points, result.gain, method, 0.0))
        else:
            estimate = nested_goal_gain(
                problem,
                points,
                prior_mean,
                prior_covariance,
                target,
                target_noise=target_noise,
                outer=outer,
                inner=inner,
                seed=seed,
            )
            ranked.append(
                RankedGoalDesign(
                    points, estimate.value, method, estimate.standard_error
                )
            )
    return tuple(sorted(ranked, key=lambda r: -r.gain))


@dataclass(frozen=True, slots=True)
class GoalDesignResult:
    """Best multiset of candidate points for the linearised goal gain.

    Args:
        design: The chosen run points in candidate order.
        gain: Its linearised gain (nats).
        evaluated: Number of multisets enumerated.
        indices: Candidate indices of the chosen runs.

    Equation:
        [EQ-MEAS-DES-117].

    References:
        [REF-ATTIA-ALEXANDERIAN-SAIBABA-2018].

    """

    design: tuple[Vector, ...]
    gain: float
    evaluated: int
    indices: tuple[int, ...]


@_equation("EQ-MEAS-DES-117")
@_source("REF-ATTIA-ALEXANDERIAN-SAIBABA-2018", where=None, relation="background")
@_scientific_method(
    "uncertis.best_goal_design", operation="measurement.design.goal_oriented_design"
)
def best_goal_design(
    problem: MeasurementAwareDesignProblem,
    runs: int,
    prior_mean: Sequence[float],
    prior_covariance: Sequence[Sequence[float]],
    target: Target,
    *,
    jacobian: JacobianFunction | None = None,
    steps: Sequence[float] | None = None,
    target_noise: float = 0.0,
) -> GoalDesignResult:
    """Return the multiset of candidate points with the largest goal gain.

    Every multiset of ``runs`` candidate points (repeats allowed) is scored
    by :func:`linearized_goal_gain`; the first multiset in index order wins a
    tie.

    Args:
        problem: Candidates, basis and noise variance.
        runs: Number of runs ``n >= 1``; ``comb(C + n - 1, n)`` must not
            exceed 200000.
        prior_mean: Prior mean ``m``.
        prior_covariance: Prior covariance ``V``.
        target: The target function.
        jacobian: Optional analytic Jacobian.
        steps: Steps of the central differences.
        target_noise: Target noise ``h >= 0``.

    Returns:
        The best design, its gain and the number of multisets enumerated.

    Raises:
        ValueError: If ``runs`` is not positive or the enumeration is too
            large.

    Equation:
        [EQ-MEAS-DES-117].

    References:
        [REF-ATTIA-ALEXANDERIAN-SAIBABA-2018].

    """
    n = require_non_negative_integer(runs, name="runs")
    if n < 1:
        raise ValueError("runs must be at least one")
    candidates = problem.candidates
    if math.comb(len(candidates) + n - 1, n) > _MAX_ENUMERATION:
        raise ValueError("too many multisets to enumerate")
    best: tuple[float, tuple[int, ...]] | None = None
    count = 0
    for indices in itertools.combinations_with_replacement(range(len(candidates)), n):
        count += 1
        points = tuple(candidates[i] for i in indices)
        gain = linearized_goal_gain(
            problem,
            points,
            prior_mean,
            prior_covariance,
            target,
            jacobian=jacobian,
            steps=steps,
            target_noise=target_noise,
        ).gain
        if best is None or gain > best[0]:
            best = (gain, indices)
    if best is None:  # pragma: no cover - the enumeration is never empty
        raise ValueError("no design to choose from")
    return GoalDesignResult(
        design=tuple(candidates[i] for i in best[1]),
        gain=best[0],
        evaluated=count,
        indices=best[1],
    )
