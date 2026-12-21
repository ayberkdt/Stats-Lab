"""Gain with an unknown noise scale and whole-plot changeover costs.

The gain adapters of :mod:`uncertis.measurement.design.metrology.gain_estimators` and
:mod:`uncertis.measurement.design.metrology.nonlinear_gain` assume that the noise
covariance of the readings is known, and the changeover search of
:mod:`uncertis.measurement.design.metrology.gain_estimators` weights every factor by a
cost per change and optimizes only the D criterion. This module covers two gaps.

Gain with an unknown noise scale (EQ-MEAS-DES-080, EQ-MEAS-DES-081). The
readings are ``y = F theta + e`` with ``e | s ~ N(0, s R)`` for a known
positive-definite matrix ``R`` (the condition-dependent variances of the
problem) and an unknown scale ``s``. The conjugate normal-inverse-gamma prior
is ``s ~ InvGamma(a, b)`` and ``theta | s ~ N(m, s V)``. Then the predictive
law of the data is a multivariate Student t law with ``2 a`` degrees of
freedom, and the law of the data given ``theta`` alone is a multivariate t law
with ``2 a + p`` degrees of freedom whose scale depends on ``theta`` only
through ``q = (theta - m)' V^-1 (theta - m)``, with ``q / (2 b)`` distributed
as a beta-prime variable with shape parameters ``p / 2`` and ``a``. The
expected information gain about ``theta`` (the noise scale is a nuisance) is
the entropy of the first law minus the average entropy of the second, and
the dependence on ``q`` is only a logarithm, so the average is a digamma
difference. All of this is derived here; the entropy of a multivariate t law
is a classical formula that was not read and is checked in the tests by
numerical integration and simulation. The same gain is also computed as a
one-dimensional quadrature over the beta-prime variable, which does not use
the digamma identity. The result is the known-noise gain
``1/2 ln det(I + V F' R^-1 F)`` plus a term that depends only on the number
of runs ``n``, the number of parameters ``p`` and the shape ``a`` (negative in
the examples tried, so the gain with an unknown scale is the larger one, as
the prior of ``theta`` has heavier tails): a design ranks the same as under
known noise when the run count is fixed, and the term vanishes as ``a``
grows. The gain about ``(theta, s)`` jointly is
also given. A Wishart prior for a covariance matrix is not covered here; see
:mod:`uncertis.measurement.design.metrology.unknown_covariance`.

A nested Monte Carlo estimate (EQ-MEAS-DES-082) simulates from the prior and
estimates both densities of the definition by inner simulation, using only the
Gaussian density given ``(theta, s)`` and the conditional law of ``s`` given
``theta``; it shares no step with the t-law route. A ranking of designs by
gain minus a cost per run is provided.

Whole-plot changeover costs (EQ-MEAS-DES-083, EQ-MEAS-DES-084). A subset of
the factors is hard to change. The runs that share the levels of all hard
factors form a whole plot, and the cost of an order is paid only when the
levels of a hard factor change between consecutive runs: a given amount for
each hard factor that changes (and, if the apparatus state before the first
run is known, for the first run as well). The easy factors cost nothing and
may be re-ordered inside a whole plot. Because the cost is a weighted Hamming
distance between the hard-factor settings, runs with the same setting are
placed together, the number of transitions is the number of distinct settings
minus one (plus one if the initial state differs from the first plot), and the
cheapest order of the settings is a shortest open path found by dynamic
programming over subsets (derived here). The exchange search maximizes the D
criterion ``ln det(M / n)`` or the A criterion ``-tr((M / n)^-1)`` minus a
trade-off times the total changeover cost, optionally under a budget on the
cost and a budget on the number of whole-plot transitions, and an exhaustive
search over all designs of the same size checks it on a small grid.

Main entry points:
    ``unknown_scale_information_gain``: closed-form gain with an unknown
        noise scale (about ``theta`` and about ``(theta, s)``).
    ``unknown_scale_gain_quadrature``: the gain about ``theta`` by
        one-dimensional quadrature.
    ``multivariate_t_entropy``: entropy of a multivariate t law.
    ``nested_unknown_scale_gain``: nested Monte Carlo estimate with its
        standard error.
    ``rank_unknown_scale_designs``: rank candidate designs by gain minus a
        cost per run.
    ``WholePlotCosts``, ``whole_plot_order_cost``, ``best_whole_plot_order``,
    ``whole_plot_exchange_design``, ``enumerate_whole_plot_design``:
        whole-plot changeover cost, cheapest order and the searches.

Assumptions:
    Linear-Gaussian readings with known relative noise variances, the
    conjugate normal-inverse-gamma prior, a finite candidate set with
    distinct points, and (for the cost model) a changeover cost that depends
    only on which hard factors change between consecutive runs.

Common pitfalls:
    - The prior covariance ``V`` here is relative to the noise scale: the
      covariance of ``theta`` given ``s`` is ``s V``. The prior covariance of
      the known-noise functions of this package is ``V`` times the known
      scale.
    - The unknown-scale gain about ``theta`` differs from the known-noise gain
      by a term that does not depend on the design for a fixed run count; do
      not expect a different ranking of designs of the same size.
    - The nested estimate has an inner-sample bias of order ``1 / M`` of
      undetermined sign; the reported standard error omits it.
    - The exchange search is a local search; compare it with the exhaustive
      search on a small grid before trusting it on a large one.
    - A budget on the number of transitions limits the number of distinct
      hard-factor settings of the design, not the number of level changes of
      each factor.

References:
    [REF-LINDLEY-1956], [REF-CHALONER-VERDINELLI-1995], [REF-RYAN-2003],
    [REF-FEDOROV-1972], [REF-ATKINSON-DONEV-TOBIAS-2007].

"""

from __future__ import annotations

import itertools
import math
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
from uncertis.measurement.design._shared import log_mean_exp as _log_mean_exp
from uncertis.measurement.design.bayesian.expected_gain import (
    linear_gaussian_information_gain,
)
from uncertis.measurement.design.metrology._shared import point as _point
from uncertis.measurement.design.metrology.gain import MeasurementAwareDesignProblem
from uncertis.measurement.design.optimal.classical import ExactDesign
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    as_matrix,
    as_vector,
    cholesky,
    inverse_spd,
)

__all__ = [
    "RankedScaleDesign",
    "UnknownScaleGain",
    "UnknownScaleGainEstimate",
    "WholePlotCostReport",
    "WholePlotCosts",
    "WholePlotDesignResult",
    "best_whole_plot_order",
    "enumerate_whole_plot_design",
    "multivariate_t_entropy",
    "nested_unknown_scale_gain",
    "rank_unknown_scale_designs",
    "unknown_scale_gain_quadrature",
    "unknown_scale_information_gain",
    "whole_plot_exchange_design",
    "whole_plot_order_cost",
]

_CRITERIA = ("D", "A")
_TOLERANCE = 1e-12
_PIVOT_FLOOR = 1e-10
_RIDGE = 1e-9
_MAX_ENUMERATION = 200_000
_MAX_PLOTS = 14
_QUADRATURE_STEP = 1.0 / 32.0
_QUADRATURE_SPAN = 5.0


# ---------------------------------------------------------------------------
# Special functions
# ---------------------------------------------------------------------------


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def require_positive_real(value: object, *, name: str) -> float:
    """Return a finite real number that is strictly positive.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    x = require_finite_real(value, name=name)
    if not x > 0.0:
        raise ValueError(f"{name} must be positive")
    return x


@_source(
    "REF-UNCERTIS-API",
    where="docs/references.md#ref-uncertis-api",
    relation="background",
)
def _digamma(x: float) -> float:
    """Return the digamma function ``psi(x)`` for ``x > 0``.

    The recurrence ``psi(x) = psi(x + 1) - 1 / x`` moves the argument above
    twelve and the asymptotic series with Bernoulli coefficients finishes it.
    Classical, not read; checked in the tests against ``psi(1)``,
    ``psi(1/2)``, the recurrence and a difference quotient of ``lgamma``.

    References:
        [REF-UNCERTIS-API]. Evaluates the digamma function, not a registered
        equation.

    """
    if not x > 0.0:
        raise ValueError("digamma needs a positive argument")
    shift = 0.0
    while x < 12.0:
        shift -= 1.0 / x
        x += 1.0
    inv = 1.0 / x
    inv2 = inv * inv
    series = inv2 * (
        1.0 / 12.0
        - inv2
        * (
            1.0 / 120.0
            - inv2
            * (
                1.0 / 252.0
                - inv2
                * (
                    1.0 / 240.0
                    - inv2 * (1.0 / 132.0 - inv2 * (691.0 / 32760.0 - inv2 / 12.0))
                )
            )
        )
    )
    return shift + math.log(x) - 0.5 * inv - series


@_equation("EQ-MEAS-DES-080")
@_source(
    "REF-UNCERTIS-API",
    where="docs/references.md#ref-uncertis-api",
    relation="background",
)
@_scientific_method(
    "uncertis.multivariate_t_entropy",
    operation="stats.distribution.differential_entropy",
)
def multivariate_t_entropy(
    degrees: float, dimension: int, log_det_scale: float
) -> float:
    """Return the differential entropy (nats) of a multivariate t law.

    For ``nu`` degrees of freedom, dimension ``n`` and scale matrix
    ``Sigma`` the entropy is ``1/2 ln det Sigma + K(nu, n)`` with
    ``K(nu, n) = n/2 ln(nu pi) + lnGamma(nu/2) - lnGamma((nu + n)/2)
    + (nu + n)/2 (psi((nu + n)/2) - psi(nu/2))``. The formula is classical
    and was not read; the tests check it for ``n = 1`` by numerical
    integration of ``-p ln p`` and for ``n = 2`` by simulation.

    Args:
        degrees: Degrees of freedom ``nu > 0``.
        dimension: Dimension ``n >= 1``.
        log_det_scale: ``ln det Sigma`` of the scale matrix.

    Returns:
        The entropy in nats.

    Raises:
        ValueError: If the degrees of freedom or the dimension is invalid.

    Equation:
        [EQ-MEAS-DES-080].

    References:
        [REF-UNCERTIS-API]. Classical formula, not read.

    """
    nu = require_positive_real(degrees, name="degrees")
    n = require_non_negative_integer(dimension, name="dimension")
    if n == 0:
        raise ValueError("dimension must be positive")
    log_scale = require_finite_real(log_det_scale, name="log_det_scale")
    return 0.5 * log_scale + _t_constant(nu, n)


@_equation("EQ-MEAS-DES-080")
def _t_constant(nu: float, n: int) -> float:
    """Return ``K(nu, n)``, the entropy of a standard t law with identity scale.

    References:
        [EQ-MEAS-DES-080]. Evaluates ``K(nu, n)``.

    """
    half = 0.5 * (nu + n)
    return (
        0.5 * n * math.log(nu * math.pi)
        + math.lgamma(0.5 * nu)
        - math.lgamma(half)
        + half * (_digamma(half) - _digamma(0.5 * nu))
    )


@_source(
    "REF-UNCERTIS-API",
    where="docs/references.md#ref-uncertis-api",
    relation="background",
)
def _exp_sinh(function: Callable[[float], float]) -> float:
    """Integrate ``function`` over ``(0, infinity)`` by the exp-sinh rule.

    The substitution ``u = exp(pi/2 sinh t)`` and the trapezoidal rule in ``t``
    (step 1/32 on ``[-5, 5]``) integrate algebraic end-point singularities and
    algebraic tails to near rounding accuracy.

    References:
        [REF-UNCERTIS-API]. Quadrature rule, not a registered equation.

    """
    count = int(round(_QUADRATURE_SPAN / _QUADRATURE_STEP))
    total = 0.0
    for k in range(-count, count + 1):
        t = k * _QUADRATURE_STEP
        u = math.exp(0.5 * math.pi * math.sinh(t))
        weight = u * 0.5 * math.pi * math.cosh(t)
        total += weight * function(u)
    return total * _QUADRATURE_STEP


# ---------------------------------------------------------------------------
# Gain with an unknown noise scale
# ---------------------------------------------------------------------------


@_equation("EQ-MEAS-DES-080")
def _scale_setup(
    problem: MeasurementAwareDesignProblem,
    design: Sequence[object] | ExactDesign,
    prior_covariance: Sequence[Sequence[float]],
    shape: float,
) -> tuple[Matrix, Vector, Matrix, float]:
    """Return the basis rows, noise variances, relative prior and shape.

    References:
        [EQ-MEAS-DES-080]. No equation is evaluated beyond validation.

    """
    if not isinstance(problem, MeasurementAwareDesignProblem):
        raise TypeError("problem must be a MeasurementAwareDesignProblem")
    if isinstance(design, ExactDesign):
        points = design.runs()
    else:
        points = tuple(_point(p) for p in design)
    if not points:
        raise ValueError("design must contain at least one run")
    rows = tuple(as_vector(problem.basis(p), name="basis value") for p in points)
    width = len(rows[0])
    if width == 0 or any(len(r) != width for r in rows):
        raise ValueError("the basis must return the same positive length everywhere")
    variances = tuple(problem.variance_at(p) for p in points)
    cov = as_matrix(prior_covariance, name="prior_covariance")
    if len(cov) != width or any(len(row) != width for row in cov):
        raise ValueError("prior_covariance must match the basis length")
    cholesky(cov)
    a = require_positive_real(shape, name="shape")
    return rows, variances, cov, a


@dataclass(frozen=True, slots=True)
class UnknownScaleGain:
    """Expected information gain of a design with an unknown noise scale.

    Args:
        theta: Gain about ``theta`` with the noise scale a nuisance (nats).
        joint: Gain about ``(theta, s)`` jointly (nats).
        known_noise: Gain when the noise scale is known,
            ``1/2 ln det(I + V F' R^-1 F)`` (nats).
        penalty: ``known_noise - theta`` (it can be negative); it depends only
            on ``runs``, ``parameters`` and ``shape``.
        runs: Number of runs ``n``.
        parameters: Number of parameters ``p``.
        shape: Inverse-gamma shape ``a``.

    Equation:
        [EQ-MEAS-DES-081].

    References:
        [REF-LINDLEY-1956], [REF-CHALONER-VERDINELLI-1995].

    """

    theta: float
    joint: float
    known_noise: float
    penalty: float
    runs: int
    parameters: int
    shape: float


@_equation("EQ-MEAS-DES-081")
@_source(
    "REF-CHALONER-VERDINELLI-1995",
    where="Sections 2.2 and 2.5, Eq. (3), pp. 277, 281",
    review="locator_checked",
    relation="background",
    note=(
        "Supports unknown-variance Gaussian design and information as a "
        "criterion. The function's closed-form specialization requires separate "
        "derivation."
    ),
)
@_source(
    "REF-LINDLEY-1956",
    where=(
        "Section 3, Definition 2 and Eq. (11); Section 6, p. 100 (1959 Russian "
        "translation)"
    ),
    review="locator_checked",
    relation="background",
    note=(
        "Gives the gain identity and a known-variance Gaussian baseline. The "
        "conjugate scale prior, target decomposition and digamma formula are "
        "separate."
    ),
)
@_scientific_method(
    "uncertis.unknown_scale_information_gain",
    operation="measurement.design.unknown_scale_gain",
)
def unknown_scale_information_gain(
    problem: MeasurementAwareDesignProblem,
    design: Sequence[object] | ExactDesign,
    prior_covariance: Sequence[Sequence[float]],
    shape: float,
) -> UnknownScaleGain:
    """Return the closed-form gain of a design with an unknown noise scale.

    The readings are ``y = F theta + e``, ``e | s ~ N(0, s R)`` with
    ``R = diag(problem.variance_at(x_i))``, and the prior is
    ``s ~ InvGamma(a, b)``, ``theta | s ~ N(m, s V)``. The gain about
    ``theta`` is
    ``G + n/2 [ln(1 + p/(2a)) - psi(a + p/2) + psi(a)]
    + K(2a, n) - K(2a + p, n)`` with ``G = 1/2 ln det(I + V F' R^-1 F)``, and
    the gain about ``(theta, s)`` is
    ``G + n/2 [psi(a) - ln a] + K(2a, n) - n/2 ln(2 pi e)``; neither depends
    on the scale ``b`` or the prior mean (derived here).

    Args:
        problem: Candidates, basis and noise variance (``R``).
        design: Run points (repeats allowed) or an exact design.
        prior_covariance: Relative prior covariance ``V`` of ``theta``.
        shape: Inverse-gamma shape ``a > 0``.

    Returns:
        The gains and the penalty against the known-noise gain.

    Raises:
        ValueError: If the design is empty or a shape or value is invalid.

    Equation:
        [EQ-MEAS-DES-081].

    References:
        [REF-LINDLEY-1956], [REF-CHALONER-VERDINELLI-1995].

    """
    rows, variances, cov, a = _scale_setup(problem, design, prior_covariance, shape)
    n, p = len(rows), len(rows[0])
    known = linear_gaussian_information_gain(rows, cov, noise_variances=variances)
    theta = (
        known
        + 0.5 * n * (math.log1p(p / (2.0 * a)) - _digamma(a + 0.5 * p) + _digamma(a))
        + _t_constant(2.0 * a, n)
        - _t_constant(2.0 * a + p, n)
    )
    joint = (
        known
        + 0.5 * n * (_digamma(a) - math.log(a))
        + _t_constant(2.0 * a, n)
        - 0.5 * n * math.log(2.0 * math.pi * math.e)
    )
    return UnknownScaleGain(
        theta=theta,
        joint=joint,
        known_noise=known,
        penalty=known - theta,
        runs=n,
        parameters=p,
        shape=a,
    )


@_equation("EQ-MEAS-DES-081")
@_source(
    "REF-CHALONER-VERDINELLI-1995",
    where="Sections 2.2 and 2.5, Eq. (3), pp. 277, 281",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the information utility and normal-inverse-gamma design setting. "
        "The beta-prime quadrature transformation is local."
    ),
)
@_source(
    "REF-LINDLEY-1956",
    where="Section 3, Definition 2 and Eq. (11) (1959 Russian translation)",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the entropy-difference objective. The beta-prime mixing measure "
        "and numerical quadrature for unknown scale are additional."
    ),
)
@_scientific_method(
    "uncertis.unknown_scale_gain_quadrature",
    operation="measurement.design.unknown_scale_gain",
)
def unknown_scale_gain_quadrature(
    problem: MeasurementAwareDesignProblem,
    design: Sequence[object] | ExactDesign,
    prior_covariance: Sequence[Sequence[float]],
    shape: float,
) -> float:
    """Return the gain about ``theta`` by quadrature over the beta-prime law.

    The entropy of the law of the data given ``theta`` depends on ``theta``
    only through ``u = q / (2 b)``, which has the beta-prime density
    ``u^(p/2 - 1) (1 + u)^-(p/2 + a) / B(p/2, a)``. The average of
    ``n/2 ln(1 + u)`` over that density is computed by the exp-sinh rule
    instead of the digamma difference of
    :func:`unknown_scale_information_gain` (derived here).

    Args:
        problem: Candidates, basis and noise variance.
        design: Run points or an exact design.
        prior_covariance: Relative prior covariance ``V``.
        shape: Inverse-gamma shape ``a > 0``.

    Returns:
        The gain about ``theta`` in nats.

    Raises:
        ValueError: If the design is empty or a value is invalid.

    Equation:
        [EQ-MEAS-DES-081].

    References:
        [REF-LINDLEY-1956], [REF-CHALONER-VERDINELLI-1995].

    """
    rows, variances, cov, a = _scale_setup(problem, design, prior_covariance, shape)
    n, p = len(rows), len(rows[0])
    known = linear_gaussian_information_gain(rows, cov, noise_variances=variances)
    half_p = 0.5 * p
    log_norm = math.lgamma(half_p + a) - math.lgamma(half_p) - math.lgamma(a)

    def integrand(u: float) -> float:
        """Return ``ln(1 + u)`` times the beta-prime density at ``u``.

        References:
            [EQ-MEAS-DES-081].

        """
        log_density = (
            log_norm + (half_p - 1.0) * math.log(u) - (half_p + a) * math.log1p(u)
        )
        return math.log1p(u) * math.exp(log_density)

    mean_log = _exp_sinh(integrand)
    return (
        known
        + 0.5 * n * (math.log1p(p / (2.0 * a)) - mean_log)
        + _t_constant(2.0 * a, n)
        - _t_constant(2.0 * a + p, n)
    )


@dataclass(frozen=True, slots=True)
class UnknownScaleGainEstimate:
    """Nested Monte Carlo estimate of the gain with an unknown noise scale.

    Args:
        value: Mean over the outer draws of ``ln p(y | theta) - ln p(y)``.
        standard_error: Monte Carlo standard error over the outer draws.
        outer: Number of outer draws.
        inner: Number of inner draws for each of the two densities.

    Equation:
        [EQ-MEAS-DES-082].

    References:
        [REF-RYAN-2003], [REF-CHALONER-VERDINELLI-1995].

    """

    value: float
    standard_error: float
    outer: int
    inner: int


@_equation("EQ-MEAS-DES-082")
@_source(
    "REF-CHALONER-VERDINELLI-1995",
    where="Sections 2.2 and 2.5, Eq. (3), pp. 277, 281",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the target information utility and discusses conjugate uncertain "
        "variance. The nested Monte Carlo procedure is separately sourced."
    ),
)
@_source("REF-RYAN-2003", where=None, relation="background")
@_scientific_method(
    "uncertis.nested_unknown_scale_gain",
    operation="measurement.design.information_gain",
)
def nested_unknown_scale_gain(
    problem: MeasurementAwareDesignProblem,
    design: Sequence[object] | ExactDesign,
    prior_covariance: Sequence[Sequence[float]],
    shape: float,
    *,
    outer: int = 2000,
    inner: int = 200,
    seed: int | RandomStream | None = 0,
) -> UnknownScaleGainEstimate:
    """Estimate the gain about ``theta`` by nested Monte Carlo.

    Each outer draw simulates ``s``, ``theta`` and ``y`` from the prior. The
    density ``p(y | theta)`` is estimated by averaging the Gaussian density
    ``N(y; F theta, s' R)`` over inner draws ``s' ~ InvGamma(a + p/2,
    b + q/2)`` (the conditional law of the scale given ``theta``), and
    ``p(y)`` by averaging the Gaussian density over inner draws of
    ``(theta', s')`` from the prior. No Student t density is used. Both log
    estimates are biased by an amount of order ``1 / inner`` of undetermined
    sign; the standard error omits that bias. The scale ``b`` is set to one
    (the gain does not depend on it).

    Args:
        problem: Candidates, basis and noise variance.
        design: Run points or an exact design.
        prior_covariance: Relative prior covariance ``V``.
        shape: Inverse-gamma shape ``a > 0``.
        outer: Number of outer draws, at least two.
        inner: Number of inner draws, at least one.
        seed: Integer seed or stream.

    Returns:
        The estimate and its standard error.

    Raises:
        ValueError: If a size or a value is invalid.

    Equation:
        [EQ-MEAS-DES-082].

    References:
        [REF-RYAN-2003], [REF-CHALONER-VERDINELLI-1995].

    """
    rows, variances, cov, a = _scale_setup(problem, design, prior_covariance, shape)
    n_out = require_non_negative_integer(outer, name="outer")
    n_in = require_non_negative_integer(inner, name="inner")
    if n_out < 2 or n_in < 1:
        raise ValueError("outer must be at least two and inner at least one")
    n, p = len(rows), len(rows[0])
    lower = cholesky(cov)
    stream = resolve_stream(seed)
    generator = stream.child("nested-scale").generator()
    log_r = math.fsum(math.log(v) for v in variances)
    const = -0.5 * n * math.log(2.0 * math.pi) - 0.5 * log_r

    def mean_rows(theta: Vector) -> Vector:
        """Return ``F theta``.

        References:
            [EQ-MEAS-DES-082].

        """
        return tuple(math.fsum(r[k] * theta[k] for k in range(p)) for r in rows)

    def log_density(y: Vector, mean: Vector, scale: float) -> float:
        """Return ``ln N(y; mean, scale R)``.

        References:
            [EQ-MEAS-DES-082].

        """
        quad = math.fsum((y[i] - mean[i]) ** 2 / variances[i] for i in range(n))
        return const - 0.5 * n * math.log(scale) - 0.5 * quad / scale

    def draw_theta(scale: float) -> tuple[Vector, float]:
        """Return ``theta | s ~ N(0, s V)`` and ``q = s |z|^2``.

        References:
            [EQ-MEAS-DES-082].

        """
        z = tuple(generator.gauss(0.0, 1.0) for _ in range(p))
        root = math.sqrt(scale)
        theta = tuple(
            root * math.fsum(lower[i][j] * z[j] for j in range(i + 1)) for i in range(p)
        )
        return theta, scale * math.fsum(v * v for v in z)

    terms: list[float] = []
    for _ in range(n_out):
        scale = 1.0 / generator.gammavariate(a, 1.0)
        theta, q = draw_theta(scale)
        mean = mean_rows(theta)
        y = tuple(
            mean[i] + math.sqrt(scale * variances[i]) * generator.gauss(0.0, 1.0)
            for i in range(n)
        )
        conditional = [
            log_density(
                y,
                mean,
                (1.0 + 0.5 * q) / generator.gammavariate(a + 0.5 * p, 1.0),
            )
            for _ in range(n_in)
        ]
        marginal = []
        for _ in range(n_in):
            s_in = 1.0 / generator.gammavariate(a, 1.0)
            t_in, _q = draw_theta(s_in)
            marginal.append(log_density(y, mean_rows(t_in), s_in))
        terms.append(_log_mean_exp(conditional) - _log_mean_exp(marginal))
    average = math.fsum(terms) / n_out
    variance = math.fsum((t - average) ** 2 for t in terms) / (n_out - 1)
    return UnknownScaleGainEstimate(
        value=average,
        standard_error=math.sqrt(variance / n_out),
        outer=n_out,
        inner=n_in,
    )


@dataclass(frozen=True, slots=True)
class RankedScaleDesign:
    """One design of a ranking by gain with an unknown noise scale.

    Args:
        design: The run points.
        gain: Gain about ``theta`` with an unknown scale (nats).
        known_noise_gain: Gain with a known scale (nats).
        score: ``gain - run_cost * runs``.

    Equation:
        [EQ-MEAS-DES-082].

    References:
        [REF-LINDLEY-1956].

    """

    design: tuple[Vector, ...]
    gain: float
    known_noise_gain: float
    score: float


@_equation("EQ-MEAS-DES-082")
@_source(
    "REF-LINDLEY-1956",
    where=(
        "Section 6, expected-information experiment selection, pp. 99-100 (1959 "
        "Russian translation)"
    ),
    review="locator_checked",
    relation="background",
    note=(
        "Supports comparing designs by expected information. The same section "
        "excludes experimental cost from its own rule, whereas the "
        "implementation subtracts a cost."
    ),
)
@_scientific_method(
    "uncertis.rank_unknown_scale_designs",
    operation="measurement.design.unknown_scale_ranking",
)
def rank_unknown_scale_designs(
    problem: MeasurementAwareDesignProblem,
    designs: Sequence[Sequence[object] | ExactDesign],
    prior_covariance: Sequence[Sequence[float]],
    shape: float,
    *,
    run_cost: float = 0.0,
) -> tuple[RankedScaleDesign, ...]:
    """Rank candidate designs by gain minus a cost per run.

    Designs of equal size rank as under known noise because the penalty of
    :class:`UnknownScaleGain` depends only on the run count; designs of
    different sizes can rank differently. Ties keep the input order.

    Args:
        problem: Candidates, basis and noise variance.
        designs: The designs to rank.
        prior_covariance: Relative prior covariance ``V``.
        shape: Inverse-gamma shape ``a > 0``.
        run_cost: Non-negative cost per run, in nats.

    Returns:
        The designs from the highest score to the lowest.

    Raises:
        ValueError: If there are no designs or a value is invalid.

    Equation:
        [EQ-MEAS-DES-082].

    References:
        [REF-LINDLEY-1956].

    """
    cost = require_finite_real(run_cost, name="run_cost")
    if cost < 0.0:
        raise ValueError("run_cost must be non-negative")
    if not designs:
        raise ValueError("designs must not be empty")
    ranked = []
    for design in designs:
        gain = unknown_scale_information_gain(problem, design, prior_covariance, shape)
        points = (
            design.runs()
            if isinstance(design, ExactDesign)
            else tuple(_point(p) for p in design)
        )
        ranked.append(
            RankedScaleDesign(
                design=points,
                gain=gain.theta,
                known_noise_gain=gain.known_noise,
                score=gain.theta - cost * gain.runs,
            )
        )
    return tuple(sorted(ranked, key=lambda r: -r.score))


# ---------------------------------------------------------------------------
# Whole-plot changeover costs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WholePlotCosts:
    """Cost model of the hard-to-change factors of a run order.

    The changeover cost of a run order is
    ``sum_i sum_k c_k [x_ik != x_(i-1)k]`` over the hard factors ``k``: the
    cost ``c_k`` is paid every time the level of hard factor ``k`` changes
    between consecutive runs. With ``initial_levels`` the first run also pays
    for the hard factors that differ from the apparatus state before the
    experiment. The easy factors cost nothing.

    Args:
        hard_factors: Distinct coordinates of a design point that are hard to
            change.
        change_costs: Non-negative cost ``c_k`` of changing each hard factor.
        initial_levels: Levels of the hard factors before the first run, or
            ``None``.

    Raises:
        ValueError: If a cost is negative or a factor index is invalid.

    Equation:
        [EQ-MEAS-DES-083].

    References:
        [REF-ATKINSON-DONEV-TOBIAS-2007].

    """

    hard_factors: tuple[int, ...]
    change_costs: tuple[float, ...]
    initial_levels: Vector | None = None

    @_equation("EQ-MEAS-DES-083")
    def __post_init__(self) -> None:
        """Validate and normalize the costs.

        References:
            [EQ-MEAS-DES-083]. No equation is evaluated.

        """
        factors = tuple(
            require_non_negative_integer(k, name="hard_factors")
            for k in self.hard_factors
        )
        if not factors or len(set(factors)) != len(factors):
            raise ValueError("hard_factors must be distinct and not empty")
        costs = as_vector(self.change_costs, name="change_costs")
        if len(costs) != len(factors) or min(costs) < 0.0:
            raise ValueError("change_costs must be non-negative, one per hard factor")
        object.__setattr__(self, "hard_factors", factors)
        object.__setattr__(self, "change_costs", costs)
        if self.initial_levels is not None:
            levels = as_vector(self.initial_levels, name="initial_levels")
            if len(levels) != len(factors):
                raise ValueError("initial_levels needs one level per hard factor")
            object.__setattr__(self, "initial_levels", levels)


@dataclass(frozen=True, slots=True)
class WholePlotCostReport:
    """Cost record of an ordered run sequence under whole-plot costs.

    Args:
        run_order: The runs in execution order.
        whole_plots: Hard-factor levels of each whole plot in order.
        plot_sizes: Number of runs in each whole plot.
        transitions: Number of transitions between whole plots (including the
            one from the initial state when it differs).
        factor_changes: Number of level changes of each hard factor.
        changeover_cost: Total changeover cost.

    Equation:
        [EQ-MEAS-DES-083].

    References:
        [REF-ATKINSON-DONEV-TOBIAS-2007].

    """

    run_order: tuple[Vector, ...]
    whole_plots: tuple[Vector, ...]
    plot_sizes: tuple[int, ...]
    transitions: int
    factor_changes: tuple[int, ...]
    changeover_cost: float


@dataclass(frozen=True)
class _PlotTable:
    """Hard keys of the candidates and the costs between distinct keys.

    References:
        [EQ-MEAS-DES-083]. No equation is evaluated.

    """

    candidates: tuple[Vector, ...]
    keys: tuple[Vector, ...]
    costs: Vector
    initial: Vector | None


@_equation("EQ-MEAS-DES-083")
def _plot_table(
    problem: MeasurementAwareDesignProblem, costs: WholePlotCosts
) -> _PlotTable:
    """Return the hard-factor keys of the candidates of a problem.

    References:
        [EQ-MEAS-DES-083]. No equation is evaluated.

    """
    if not isinstance(problem, MeasurementAwareDesignProblem):
        raise TypeError("problem must be a MeasurementAwareDesignProblem")
    if not isinstance(costs, WholePlotCosts):
        raise TypeError("costs must be WholePlotCosts")
    pool = problem.candidates
    width = len(pool[0])
    if any(len(point) != width for point in pool):
        raise ValueError("candidates must have one length")
    if max(costs.hard_factors) >= width:
        raise ValueError("a hard factor index is outside the design points")
    keys = tuple(tuple(point[k] for k in costs.hard_factors) for point in pool)
    return _PlotTable(
        candidates=pool,
        keys=keys,
        costs=costs.change_costs,
        initial=costs.initial_levels,
    )


@_equation("EQ-MEAS-DES-083")
def _step(table: _PlotTable, a: Vector, b: Vector) -> tuple[float, int]:
    """Return the cost and the transition indicator between two hard keys.

    References:
        [EQ-MEAS-DES-083]. Evaluates the weighted Hamming distance.

    """
    cost = math.fsum(c for c, x, y in zip(table.costs, a, b, strict=True) if x != y)
    return cost, int(a != b)


@_equation("EQ-MEAS-DES-083")
def _report(table: _PlotTable, order: Sequence[int]) -> WholePlotCostReport:
    """Return the cost record of an order of candidate indices.

    References:
        [EQ-MEAS-DES-083]. Evaluates the changeover cost of the order.

    """
    changes = [0] * len(table.costs)
    previous = table.initial
    plots: list[Vector] = []
    sizes: list[int] = []
    transitions = 0
    for c in order:
        key = table.keys[c]
        if previous is not None:
            for k, (x, y) in enumerate(zip(previous, key, strict=True)):
                if x != y:
                    changes[k] += 1
            if previous != key:
                transitions += 1
        if not plots or plots[-1] != key:
            plots.append(key)
            sizes.append(0)
        sizes[-1] += 1
        previous = key
    cost = math.fsum(w * k for w, k in zip(table.costs, changes, strict=True))
    return WholePlotCostReport(
        run_order=tuple(table.candidates[c] for c in order),
        whole_plots=tuple(plots),
        plot_sizes=tuple(sizes),
        transitions=transitions,
        factor_changes=tuple(changes),
        changeover_cost=cost,
    )


@_equation("EQ-MEAS-DES-083")
def _runs_to_indices(
    problem: MeasurementAwareDesignProblem, runs: Sequence[object] | ExactDesign
) -> list[int]:
    """Map run points to indices of the candidates of the problem.

    References:
        [EQ-MEAS-DES-083]. No equation is evaluated.

    """
    points = (
        runs.runs() if isinstance(runs, ExactDesign) else tuple(_point(r) for r in runs)
    )
    if not points:
        raise ValueError("the runs must not be empty")
    index = {point: i for i, point in enumerate(problem.candidates)}
    out = []
    for point in points:
        if point not in index:
            raise ValueError("every run must be a candidate of the problem")
        out.append(index[point])
    return out


@_equation("EQ-MEAS-DES-083")
@_source("REF-ATKINSON-DONEV-TOBIAS-2007", where=None, relation="background")
@_scientific_method(
    "uncertis.whole_plot_order_cost", operation="measurement.design.changeover_cost"
)
def whole_plot_order_cost(
    problem: MeasurementAwareDesignProblem,
    run_order: Sequence[object],
    costs: WholePlotCosts,
) -> WholePlotCostReport:
    """Return the cost record of a given run order.

    Args:
        problem: Candidates (the runs must be candidates).
        run_order: Runs in execution order.
        costs: Hard factors and their change costs.

    Returns:
        The whole plots, the transitions and the changeover cost.

    Raises:
        ValueError: If a run is not a candidate or the order is empty.

    Equation:
        [EQ-MEAS-DES-083].

    References:
        [REF-ATKINSON-DONEV-TOBIAS-2007].

    """
    table = _plot_table(problem, costs)
    return _report(table, _runs_to_indices(problem, run_order))


@_equation("EQ-MEAS-DES-083")
def _cheapest_order(table: _PlotTable, chosen: Sequence[int]) -> list[int]:
    """Return the cheapest order of a multiset of candidate indices.

    Runs with the same hard-factor key are placed together (the cost is a
    metric on the keys, so a detour never helps) and the distinct keys are
    ordered by the subset dynamic program for the shortest open path, minimizing
    the pair (cost, transitions) lexicographically and starting from the
    initial state when it is known. Ties keep the smallest key index first.

    References:
        [EQ-MEAS-DES-083]. Evaluates the shortest-path recursion.

    """
    groups: dict[Vector, list[int]] = {}
    for c in sorted(chosen):
        groups.setdefault(table.keys[c], []).append(c)
    keys = sorted(groups)
    k = len(keys)
    if k > _MAX_PLOTS:
        raise ValueError(f"at most {_MAX_PLOTS} distinct hard-factor settings")
    full = (1 << k) - 1
    inf = (math.inf, 0)
    best = [[inf] * k for _ in range(full + 1)]
    parent = [[-1] * k for _ in range(full + 1)]

    def smaller(x: tuple[float, int], y: tuple[float, int]) -> bool:
        """Return whether ``x`` is lexicographically below ``y``.

        References:
            [EQ-MEAS-DES-083]. No equation is evaluated.

        """
        if x[0] < y[0] - _TOLERANCE:
            return True
        return abs(x[0] - y[0]) <= _TOLERANCE and x[1] < y[1]

    for i, key in enumerate(keys):
        if table.initial is None:
            best[1 << i][i] = (0.0, 0)
        else:
            best[1 << i][i] = _step(table, table.initial, key)
    for mask in range(1, full + 1):
        for last in range(k):
            here = best[mask][last]
            if here[0] == math.inf or not mask & (1 << last):
                continue
            for nxt in range(k):
                if mask & (1 << nxt):
                    continue
                cost, count = _step(table, keys[last], keys[nxt])
                trial = (here[0] + cost, here[1] + count)
                slot = mask | (1 << nxt)
                if smaller(trial, best[slot][nxt]):
                    best[slot][nxt] = trial
                    parent[slot][nxt] = last
    end = 0
    for i in range(1, k):
        if smaller(best[full][i], best[full][end]):
            end = i
    path: list[int] = []
    mask, node = full, end
    while node >= 0:
        path.append(node)
        previous = parent[mask][node]
        mask ^= 1 << node
        node = previous
    path.reverse()
    return [c for i in path for c in groups[keys[i]]]


@_equation("EQ-MEAS-DES-083")
@_source("REF-ATKINSON-DONEV-TOBIAS-2007", where=None, relation="background")
@_scientific_method(
    "uncertis.best_whole_plot_order", operation="measurement.design.run_order_plan"
)
def best_whole_plot_order(
    problem: MeasurementAwareDesignProblem,
    runs: Sequence[object] | ExactDesign,
    costs: WholePlotCosts,
) -> WholePlotCostReport:
    """Return the cheapest order of a set of runs and its cost record.

    Args:
        problem: Candidates (the runs must be candidates).
        runs: Run points (repeats allowed) or an exact design.
        costs: Hard factors and their change costs.

    Returns:
        The record of the order with the least changeover cost; among equal
        costs, the one with the fewest transitions.

    Raises:
        ValueError: If a run is not a candidate, the design is empty or it has
            more than 14 distinct hard-factor settings.

    Equation:
        [EQ-MEAS-DES-083].

    References:
        [REF-ATKINSON-DONEV-TOBIAS-2007].

    """
    table = _plot_table(problem, costs)
    chosen = _runs_to_indices(problem, runs)
    return _report(table, _cheapest_order(table, chosen))


@dataclass(frozen=True)
class WholePlotDesignResult:
    """Exact design, its run order and its cost under whole-plot costs.

    Args:
        design: The exact design (support points and counts).
        cost: Cost record of the cheapest run order of the design.
        criterion_name: ``"D"`` or ``"A"``.
        criterion: ``ln det(M / n)`` for D (larger is better) or
            ``-tr((M / n)^-1)`` for A (larger is better); minus infinity when
            the information is singular.
        score: ``criterion - tradeoff * changeover_cost``, the maximized value.
        tradeoff: Weight of the changeover cost against the criterion.
        budget: Budget on the changeover cost, or ``None``.
        max_changes: Budget on the whole-plot transitions, or ``None``.
        passes: Exchange passes (zero for the exhaustive search).
        swaps: Accepted exchanges (zero for the exhaustive search).
        converged: Whether the exchange stopped at a design no single
            exchange improves.
        evaluations: Designs scored.
        method: ``"exchange"`` or ``"enumeration"``.

    Equation:
        [EQ-MEAS-DES-084].

    References:
        [REF-FEDOROV-1972], [REF-ATKINSON-DONEV-TOBIAS-2007].

    """

    design: ExactDesign
    cost: WholePlotCostReport
    criterion_name: str
    criterion: float
    score: float
    tradeoff: float
    budget: float | None
    max_changes: int | None
    passes: int
    swaps: int
    converged: bool
    evaluations: int
    method: str


Score = tuple[int, float]
"""Search score: a tier (feasible and nonsingular is highest) and a value."""


@_equation("EQ-MEAS-DES-084")
def _better(new: Score, old: Score) -> bool:
    """Return whether ``new`` improves ``old`` by more than the tolerance.

    References:
        [EQ-MEAS-DES-084]. No equation is evaluated.

    """
    if new[0] != old[0]:
        return new[0] > old[0]
    return new[1] > old[1] + _TOLERANCE * max(1.0, abs(old[1]))


@_equation("EQ-MEAS-DES-084")
def _criterion_value(moment: Matrix, name: str) -> float:
    """Return the D or A criterion of a normalized information matrix.

    A pivot below ``1e-10`` times the largest diagonal entry counts as
    singular, which gives minus infinity for both criteria.

    References:
        [EQ-MEAS-DES-084]. Evaluates ``ln det`` or ``-tr`` of the inverse.

    """
    try:
        lower = cholesky(moment)
    except ValueError:
        return -math.inf
    scale = max(moment[i][i] for i in range(len(moment)))
    if min(lower[i][i] ** 2 for i in range(len(lower))) <= _PIVOT_FLOOR * scale:
        return -math.inf
    if name == "D":
        return 2.0 * math.fsum(math.log(lower[i][i]) for i in range(len(lower)))
    inverse = inverse_spd(moment)
    return -math.fsum(inverse[i][i] for i in range(len(inverse)))


@_equation("EQ-MEAS-DES-084")
def _ridged_value(moment: Matrix, name: str) -> float:
    """Return the criterion of the moment matrix plus a small ridge.

    References:
        [EQ-MEAS-DES-084]. No new equation is introduced.

    """
    size = len(moment)
    scale = max(1.0, max(moment[i][i] for i in range(size)))
    ridge = _RIDGE * scale
    ridged = tuple(
        tuple(moment[i][j] + (ridge if i == j else 0.0) for j in range(size))
        for i in range(size)
    )
    return _criterion_value(ridged, name)


@_equation("EQ-MEAS-DES-084")
def _scorer(
    problem: MeasurementAwareDesignProblem,
    table: _PlotTable,
    *,
    criterion: str,
    tradeoff: float,
    budget: float | None,
    max_changes: int | None,
) -> tuple[Callable[[Sequence[int]], Score], Callable[[], int]]:
    """Return the tiered score of a multiset of runs and an evaluation counter.

    The score is the criterion minus ``tradeoff`` times the changeover cost of
    the cheapest order. A design over a budget ranks below every feasible one
    (by its excess), and a singular design ranks below every nonsingular
    feasible one (by a ridged criterion).

    References:
        [EQ-MEAS-DES-084]. Evaluates the penalized criterion.

    """
    scaled = problem.weighted_basis()
    rows = tuple(
        as_vector(scaled(point), name="basis value") for point in problem.candidates
    )
    p = len(rows[0])
    cache: dict[tuple[int, ...], Score] = {}
    counter = [0]

    def score(chosen: Sequence[int]) -> Score:
        """Return the tiered penalized criterion of the chosen runs.

        References:
            [EQ-MEAS-DES-084].

        """
        key = tuple(sorted(chosen))
        if key in cache:
            return cache[key]
        counter[0] += 1
        report = _report(table, _cheapest_order(table, key))
        cost, count = report.changeover_cost, report.transitions
        excess = 0.0
        if budget is not None and cost > budget + _TOLERANCE * max(1.0, abs(budget)):
            excess += (cost - budget) / max(1.0, abs(budget))
        if max_changes is not None and count > max_changes:
            excess += float(count - max_changes)
        m = len(key)
        moment = tuple(
            tuple(math.fsum(rows[c][a] * rows[c][b] for c in key) / m for b in range(p))
            for a in range(p)
        )
        value = _criterion_value(moment, criterion)
        if excess > 0.0:
            result: Score = (-1, -excess)
        elif math.isfinite(value):
            result = (1, value - tradeoff * cost)
        else:
            result = (0, _ridged_value(moment, criterion) - tradeoff * cost)
        cache[key] = result
        return result

    def evaluations() -> int:
        """Return the number of distinct designs scored so far.

        References:
            [EQ-MEAS-DES-084]. No equation is evaluated.

        """
        return counter[0]

    return score, evaluations


@_equation("EQ-MEAS-DES-084")
def _greedy_start(
    candidates: int, runs: int, score: Callable[[Sequence[int]], Score]
) -> list[int]:
    """Build ``runs`` indices by adding the run that raises the score most.

    References:
        [EQ-MEAS-DES-084]. No equation is evaluated.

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


@_equation("EQ-MEAS-DES-084")
@_source("REF-FEDOROV-1972", where=None, relation="background")
def _exchange(
    candidates: int,
    start: Sequence[int],
    score: Callable[[Sequence[int]], Score],
    max_passes: int,
) -> tuple[list[int], Score, int, int, bool]:
    """Best-improvement exchange of single runs for other candidates.

    References:
        [EQ-MEAS-DES-084], [REF-FEDOROV-1972].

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


@_equation("EQ-MEAS-DES-084")
def _settings(
    runs: int,
    criterion: str,
    budget: float | None,
    max_changes: int | None,
    tradeoff: float,
) -> tuple[int, float | None, int | None, float]:
    """Validate the run count, the criterion, the budgets and the trade-off.

    References:
        [EQ-MEAS-DES-084]. No equation is evaluated.

    """
    n = require_non_negative_integer(runs, name="runs")
    if n == 0:
        raise ValueError("runs must be positive")
    if criterion not in _CRITERIA:
        raise ValueError("criterion must be 'D' or 'A'")
    limit = None if budget is None else require_finite_real(budget, name="budget")
    changes = (
        None
        if max_changes is None
        else require_non_negative_integer(max_changes, name="max_changes")
    )
    weight = require_finite_real(tradeoff, name="tradeoff")
    if weight < 0.0:
        raise ValueError("tradeoff must be non-negative")
    return n, limit, changes, weight


@_equation("EQ-MEAS-DES-084")
def _result(
    problem: MeasurementAwareDesignProblem,
    table: _PlotTable,
    chosen: Sequence[int],
    *,
    criterion: str,
    tradeoff: float,
    budget: float | None,
    max_changes: int | None,
    search: tuple[int, int, bool, int],
    method: str,
) -> WholePlotDesignResult:
    """Assemble the result record of a chosen multiset of runs.

    References:
        [EQ-MEAS-DES-084]. Evaluates the criterion and the cost of the order.

    """
    scaled = problem.weighted_basis()
    rows = tuple(
        as_vector(scaled(point), name="basis value") for point in problem.candidates
    )
    p = len(rows[0])
    m = len(chosen)
    moment = tuple(
        tuple(math.fsum(rows[c][a] * rows[c][b] for c in chosen) / m for b in range(p))
        for a in range(p)
    )
    value = _criterion_value(moment, criterion)
    report = _report(table, _cheapest_order(table, chosen))
    tally: dict[int, int] = {}
    for c in chosen:
        tally[c] = tally.get(c, 0) + 1
    order = sorted(tally)
    passes, swaps, converged, evaluations = search
    return WholePlotDesignResult(
        design=ExactDesign(
            tuple(table.candidates[c] for c in order), tuple(tally[c] for c in order)
        ),
        cost=report,
        criterion_name=criterion,
        criterion=value,
        score=value - tradeoff * report.changeover_cost,
        tradeoff=tradeoff,
        budget=budget,
        max_changes=max_changes,
        passes=passes,
        swaps=swaps,
        converged=converged,
        evaluations=evaluations,
        method=method,
    )


@_equation("EQ-MEAS-DES-083")
@_equation("EQ-MEAS-DES-084")
@_source("REF-ATKINSON-DONEV-TOBIAS-2007", where=None, relation="background")
@_source("REF-FEDOROV-1972", where=None, relation="background")
@_scientific_method(
    "uncertis.whole_plot_exchange_design",
    operation="measurement.design.whole_plot_design",
)
def whole_plot_exchange_design(
    problem: MeasurementAwareDesignProblem,
    runs: int,
    costs: WholePlotCosts,
    *,
    criterion: str = "D",
    tradeoff: float = 0.0,
    budget: float | None = None,
    max_changes: int | None = None,
    start: ExactDesign | None = None,
    max_passes: int = 100,
    restarts: int = 0,
    seed: int | RandomStream | None = 0,
) -> WholePlotDesignResult:
    """Find an exact design maximizing a criterion minus the changeover cost.

    The maximized value is ``phi(M / n) - tradeoff * cost``, where ``phi`` is
    ``ln det`` (``criterion="D"``) or ``-tr`` of the inverse (``"A"``),
    ``M = sum_i f f' / s`` over the runs and ``cost`` is the changeover cost
    of the cheapest run order (EQ-MEAS-DES-083), subject to ``cost <= budget``
    and to at most ``max_changes`` whole-plot transitions when those are given
    (EQ-MEAS-DES-084). Without ``start`` a greedy construction is followed by
    best-improvement exchanges, and from all runs at the cheapest single
    candidate if the greedy design violates a budget. The search is local;
    compare it with :func:`enumerate_whole_plot_design` on a small grid.

    Args:
        problem: Candidates (distinct), basis and noise variance.
        runs: Number of runs, at least one.
        costs: Hard factors and their change costs.
        criterion: ``"D"`` or ``"A"``.
        tradeoff: Non-negative weight of the cost against the criterion.
        budget: Optional limit on the changeover cost.
        max_changes: Optional limit on the whole-plot transitions.
        start: Optional starting design on the candidates.
        max_passes: Positive pass limit.
        restarts: Extra random starts (seeded).
        seed: Integer seed or stream for the restarts.

    Returns:
        The design, the run order and the cost record.

    Raises:
        ValueError: If the budgets cannot be met, the candidates are not
            distinct, or an argument is invalid.

    Equation:
        [EQ-MEAS-DES-083], [EQ-MEAS-DES-084].

    References:
        [REF-FEDOROV-1972], [REF-ATKINSON-DONEV-TOBIAS-2007].

    """
    n, limit, changes, weight = _settings(
        runs, criterion, budget, max_changes, tradeoff
    )
    passes_allowed = require_non_negative_integer(max_passes, name="max_passes")
    extra = require_non_negative_integer(restarts, name="restarts")
    if passes_allowed == 0:
        raise ValueError("max_passes must be positive")
    pool = problem.candidates
    if len(set(pool)) != len(pool):
        raise ValueError("candidates must be distinct")
    table = _plot_table(problem, costs)
    score, evaluations = _scorer(
        problem,
        table,
        criterion=criterion,
        tradeoff=weight,
        budget=limit,
        max_changes=changes,
    )
    first: list[int] | None = None
    if start is not None:
        index = {point: i for i, point in enumerate(pool)}
        first = []
        for point, count in zip(start.points, start.counts, strict=True):
            if point not in index:
                raise ValueError("the start design must lie on the candidates")
            first.extend([index[point]] * count)
        if len(first) != n:
            raise ValueError("the start design must have the requested runs")
    else:
        first = _greedy_start(len(pool), n, score)
        if score(first)[0] < 0:
            first = [
                min(
                    range(len(pool)),
                    key=lambda c: (_report(table, [c] * n).changeover_cost, c),
                )
            ] * n
    best = _exchange(len(pool), first, score, passes_allowed)
    passes, swaps = best[2], best[3]
    stream = resolve_stream(seed)
    for k in range(extra):
        generator = stream.child("restart", k).generator()
        draw = [generator.randrange(len(pool)) for _ in range(n)]
        trial = _exchange(len(pool), draw, score, passes_allowed)
        passes += trial[2]
        swaps += trial[3]
        if _better(trial[1], best[1]):
            best = trial
    if best[1][0] < 0:
        raise ValueError("the budgets cannot be met by the requested runs")
    return _result(
        problem,
        table,
        best[0],
        criterion=criterion,
        tradeoff=weight,
        budget=limit,
        max_changes=changes,
        search=(passes, swaps, best[4], evaluations()),
        method="exchange",
    )


@_equation("EQ-MEAS-DES-084")
@_source("REF-ATKINSON-DONEV-TOBIAS-2007", where=None, relation="background")
@_scientific_method(
    "uncertis.enumerate_whole_plot_design",
    operation="measurement.design.whole_plot_design",
)
def enumerate_whole_plot_design(
    problem: MeasurementAwareDesignProblem,
    runs: int,
    costs: WholePlotCosts,
    *,
    criterion: str = "D",
    tradeoff: float = 0.0,
    budget: float | None = None,
    max_changes: int | None = None,
) -> WholePlotDesignResult:
    """Return the best design of ``runs`` runs by full enumeration.

    Every multiset of ``runs`` candidates is scored with the criterion of
    :func:`whole_plot_exchange_design` and the first best one in lexicographic
    order of the candidate indices is returned. It is the optimality check of
    the exchange search on a tiny grid.

    Args:
        problem: Candidates (distinct), basis and noise variance.
        runs: Number of runs, at least one.
        costs: Hard factors and their change costs.
        criterion: ``"D"`` or ``"A"``.
        tradeoff: Non-negative weight of the cost against the criterion.
        budget: Optional limit on the changeover cost.
        max_changes: Optional limit on the whole-plot transitions.

    Returns:
        The best design, its run order and cost, with ``evaluations`` equal to
        the number of multisets.

    Raises:
        ValueError: If more than 200000 multisets would be scored, no design
            meets the budgets, or an argument is invalid.

    Equation:
        [EQ-MEAS-DES-084].

    References:
        [REF-ATKINSON-DONEV-TOBIAS-2007].

    """
    n, limit, changes, weight = _settings(
        runs, criterion, budget, max_changes, tradeoff
    )
    pool = problem.candidates
    if len(set(pool)) != len(pool):
        raise ValueError("candidates must be distinct")
    if math.comb(len(pool) + n - 1, n) > _MAX_ENUMERATION:
        raise ValueError(f"more than {_MAX_ENUMERATION} designs to enumerate")
    table = _plot_table(problem, costs)
    score, evaluations = _scorer(
        problem,
        table,
        criterion=criterion,
        tradeoff=weight,
        budget=limit,
        max_changes=changes,
    )
    best: tuple[int, ...] | None = None
    best_score: Score = (-2, -math.inf)
    for combo in itertools.combinations_with_replacement(range(len(pool)), n):
        value = score(combo)
        if best is None or _better(value, best_score):
            best, best_score = combo, value
    if best is None or best_score[0] < 0:
        raise ValueError("no design meets the budgets")
    return _result(
        problem,
        table,
        best,
        criterion=criterion,
        tradeoff=weight,
        budget=limit,
        max_changes=changes,
        search=(0, 0, True, evaluations()),
        method="enumeration",
    )
