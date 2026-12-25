"""Gain about a tail event and exchange search for a nonlinear forward model.

Two extensions of the measurement-aware design search of
:mod:`uncertis.measurement.design.metrology.gain_estimators` and
:mod:`uncertis.measurement.design.metrology.goal_gain`.

**Tail event.** A mission quantity is often a yes-or-no question, "does
``g(theta)`` exceed ``c``?". For the linear-Gaussian readings ``y = F theta +
e``, ``e ~ N(0, R)``, ``theta ~ N(m, V)`` and a linear quantity ``g(theta) =
a' theta + b`` the posterior of ``g`` is normal with the data-independent
variance ``s^2 = a' V_post a`` and a mean ``mu_y`` that is normal over the
data with variance ``tau^2 = a' V a - s^2``. The event ``Z = 1{g > c}`` has
``P(Z = 1 | y) = Phi((mu_y - c) / s)``, so the expected information gain about
the binary variable is ``H(p0) - E H(Phi((mu_y - c) / s))``, a
one-dimensional integral whatever the number of parameters (EQ-MEAS-DES-120).
For a target of any shape a nested Monte Carlo estimator averages the log of
the ratio of two inner averages of the likelihood (EQ-MEAS-DES-121), and a
design is chosen among multisets of candidate points by enumeration
(EQ-MEAS-DES-122).

**Nonlinear forward model.** For readings ``y_i = eta(x_i, theta) + e_i`` the
information matrix is ``M(theta) = sum_i J_i J_i' / s_i`` with ``J_i`` the gradient of
``eta`` in ``theta``. The locally optimal criterion is ``ln det(M(theta_0) + V^-1)`` at
a guess ``theta_0`` and the pseudo-Bayesian criterion is its average over prior draws
(EQ-MEAS-DES-123). Both are searched by the best-improvement exchange of
:mod:`uncertis.measurement.design.metrology.gain_estimators` and, for a linear model,
equal the posterior log-determinant criterion of its goal-oriented exchange search (same
designs, same values). Everything here is derived for this module; the binary-entropy
and information-matrix formulas are classical and were not read.

Main entry points:
    ``tail_event_information_gain``: exact gain about ``1{a' theta + b > c}``.
    ``nested_tail_event_gain``: nested Monte Carlo gain for any target.
    ``best_tail_event_design``: enumerated best multiset for the tail gain.
    ``local_design_criterion``: ``ln det(M(theta_0) + V^-1)`` of a design.
    ``pseudo_bayesian_design_criterion``: the same averaged over prior draws.
    ``nonlinear_exchange_design``: exchange search under either criterion.
    ``enumerate_nonlinear_design``: exhaustive search under either criterion.

Assumptions:
    Gaussian readings with known variances and a Gaussian prior; for the
    exact tail gain a linear quantity with a nonzero coefficient vector; for
    the nonlinear search a response that is differentiable in the parameters.

Common pitfalls:
    - The tail gain depends on the threshold only through its distance from
      the prior mean of the quantity; a threshold far in the tail gives a gain
      near zero for every design and the ranking is then decided by rounding.
    - The nested estimate includes the outer draw in its inner sample so that
      the conditional probability is positive; this and the logarithm of an
      average give a bias of order ``1 / inner`` that the standard error omits.
    - The locally optimal criterion depends on the guess and the exchange
      search is local; the pseudo-Bayesian criterion uses a fixed set of prior
      draws, so its value is reproducible but only as accurate as that set.

References:
    [REF-LINDLEY-1956], [REF-CHALONER-VERDINELLI-1995], [REF-RYAN-2003],
    [REF-ATTIA-ALEXANDERIAN-SAIBABA-2018], [REF-FEDOROV-1972].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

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
from uncertis.measurement.design.metrology.gain_estimators import (
    Score,
    _exact_from_indices,
    _greedy_start,
    _log_det,
    _ridged,
    _search,
)
from uncertis.measurement.design.metrology.goal_gain import (
    _log_sum_exp,
    _model,
    _posterior_covariance,
)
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
    "NonlinearExchangeResult",
    "NonlinearForwardProblem",
    "TailDesignResult",
    "TailEventGain",
    "TailGainEstimate",
    "best_tail_event_design",
    "enumerate_nonlinear_design",
    "local_design_criterion",
    "nested_tail_event_gain",
    "nonlinear_exchange_design",
    "pseudo_bayesian_design_criterion",
    "tail_event_information_gain",
]

_MAX_ENUMERATION = 200_000
_PANELS = 2000
_WINDOW = 10.0
_STEP = 1.0 / 64.0
_LOG_2PI = math.log(2.0 * math.pi)

Target = Callable[[Vector], float]
Response = Callable[[Vector, Vector], float]
Gradient = Callable[[Vector, Vector], Sequence[float]]
Criterion = Literal["local", "pseudo_bayesian"]


# ---------------------------------------------------------------------------
# Tail event of a linear quantity
# ---------------------------------------------------------------------------


@_equation("EQ-MEAS-DES-120")
def _entropy_of_normal_tail(u: float) -> float:
    """Return the binary entropy of ``p = Phi(u)`` in nats.

    References:
        [EQ-MEAS-DES-120]. Evaluates ``-p ln p - (1 - p) ln(1 - p)``.

    """
    p = 0.5 * math.erfc(-u / math.sqrt(2.0))
    q = 0.5 * math.erfc(u / math.sqrt(2.0))
    total = 0.0
    for value in (p, q):
        if value > 0.0:
            total -= value * math.log(value)
    return total


@_equation("EQ-MEAS-DES-120")
def _simpson(function: Callable[[float], float], lower: float, upper: float) -> float:
    """Return the composite Simpson integral over ``[lower, upper]``.

    References:
        [EQ-MEAS-DES-120]. Evaluates a one-dimensional quadrature.

    """
    if not upper > lower:
        return 0.0
    width = (upper - lower) / _PANELS
    total = function(lower) + function(upper)
    for k in range(1, _PANELS):
        total += (4.0 if k % 2 else 2.0) * function(lower + k * width)
    return total * width / 3.0


@dataclass(frozen=True, slots=True)
class TailEventGain:
    """Information gain about a tail event of a linear quantity.

    Args:
        gain: ``I(y; Z)`` in nats for ``Z = 1{a' theta + b > c}``.
        prior_probability: ``P(Z = 1)`` under the prior.
        prior_entropy: ``H(Z)``.
        expected_posterior_entropy: ``E H(Z | y)``.
        prior_sd: Prior standard deviation of the quantity.
        posterior_sd: Posterior standard deviation ``s`` of the quantity.
        preposterior_sd: Standard deviation ``tau`` of the posterior mean.

    Equation:
        [EQ-MEAS-DES-120].

    References:
        [REF-LINDLEY-1956].

    """

    gain: float
    prior_probability: float
    prior_entropy: float
    expected_posterior_entropy: float
    prior_sd: float
    posterior_sd: float
    preposterior_sd: float


@_equation("EQ-MEAS-DES-120")
def _functional(coefficients: Sequence[float], width: int) -> Vector:
    """Validate the coefficient vector of the linear quantity.

    References:
        [EQ-MEAS-DES-120]. No equation is evaluated.

    """
    a = as_vector(coefficients, name="coefficients")
    if len(a) != width:
        raise ValueError("coefficients must match the basis length")
    if all(v == 0.0 for v in a):
        raise ValueError("coefficients must not be zero")
    return a


@_equation("EQ-MEAS-DES-120")
def _quadratic(matrix: Matrix, a: Vector) -> float:
    """Return ``a' M a``.

    References:
        [EQ-MEAS-DES-120]. Evaluates a quadratic form.

    """
    return math.fsum(
        a[i] * matrix[i][j] * a[j] for i in range(len(a)) for j in range(len(a))
    )


@_equation("EQ-MEAS-DES-120")
@_source(
    "REF-CHALONER-VERDINELLI-1995",
    where="Section 2.4, Eq. (9); Section 6.7, p. 294",
    review="locator_checked",
    relation="background",
    note=(
        "Supports applying information to a predictive target. The closed-form "
        "construction for this binary threshold model is separate."
    ),
)
@_source(
    "REF-LINDLEY-1956",
    where="Section 3, Definition 2 and Eqs. (7)-(10) (1959 Russian translation)",
    review="locator_checked",
    relation="background",
    note=(
        "Gives mutual information for an arbitrary target, which here is the "
        "threshold indicator. Conditional Gaussian event probabilities and the "
        "numerical integral are local."
    ),
)
@_scientific_method(
    "uncertis.tail_event_information_gain",
    operation="measurement.design.tail_event_gain",
)
def tail_event_information_gain(
    problem: MeasurementAwareDesignProblem,
    design: Sequence[object] | ExactDesign,
    prior_mean: Sequence[float],
    prior_covariance: Sequence[Sequence[float]],
    coefficients: Sequence[float],
    threshold: float,
    *,
    offset: float = 0.0,
) -> TailEventGain:
    """Return the expected information gain about ``1{a' theta + b > c}``.

    With ``mu_0 = a' m + b``, ``sigma_0^2 = a' V a``, ``s^2 = a' V_post a`` and
    ``tau^2 = sigma_0^2 - s^2`` the gain is ``H(p0) - E H(Phi((mu - c) / s))``
    with ``p0 = Phi((mu_0 - c) / sigma_0)`` and ``mu ~ N(mu_0, tau^2)``; the
    expectation is a composite Simpson quadrature over the range where the
    integrand is not negligible (derived here).

    Args:
        problem: Candidates, basis and noise variance.
        design: Run points or an exact design.
        prior_mean: Prior mean ``m``.
        prior_covariance: Prior covariance ``V``.
        coefficients: Coefficient vector ``a`` of the quantity.
        threshold: The threshold ``c``.
        offset: The constant ``b`` of the quantity.

    Returns:
        The gain and its parts.

    Raises:
        ValueError: If the model, the coefficients or a number is invalid.

    Equation:
        [EQ-MEAS-DES-120].

    References:
        [REF-LINDLEY-1956], [REF-CHALONER-VERDINELLI-1995].

    """
    model = _model(problem, design, prior_mean, prior_covariance)
    a = _functional(coefficients, len(model.mean))
    c = require_finite_real(threshold, name="threshold")
    b = require_finite_real(offset, name="offset")
    mu0 = math.fsum(a[i] * model.mean[i] for i in range(len(a))) + b
    var0 = _quadratic(model.prior, a)
    var_post = _quadratic(_posterior_covariance(model), a)
    sigma0 = math.sqrt(var0)
    s = math.sqrt(var_post)
    tau2 = max(var0 - var_post, 0.0)
    tau = math.sqrt(tau2)
    p0 = 0.5 * math.erfc(-(mu0 - c) / (sigma0 * math.sqrt(2.0)))
    h0 = _entropy_of_normal_tail((mu0 - c) / sigma0)
    if tau <= 1e-12 * sigma0:
        return TailEventGain(0.0, p0, h0, h0, sigma0, s, tau)

    def integrand(mu: float) -> float:
        """Return the posterior-mean density times the posterior entropy.

        References:
            [EQ-MEAS-DES-120].

        """
        z = (mu - mu0) / tau
        density = math.exp(-0.5 * z * z) / (tau * math.sqrt(2.0 * math.pi))
        return density * _entropy_of_normal_tail((mu - c) / s)

    lower = max(mu0 - _WINDOW * tau, c - _WINDOW * s)
    upper = min(mu0 + _WINDOW * tau, c + _WINDOW * s)
    expected = _simpson(integrand, lower, upper)
    return TailEventGain(h0 - expected, p0, h0, expected, sigma0, s, tau)


@dataclass(frozen=True, slots=True)
class TailGainEstimate:
    """Nested Monte Carlo estimate of the gain about a tail event.

    Args:
        value: The estimate in nats.
        standard_error: Standard error over the outer draws.
        outer: Number of outer draws.
        inner: Number of fresh inner draws per outer draw.
        event_rate: Fraction of outer draws with the event.

    Equation:
        [EQ-MEAS-DES-121].

    References:
        [REF-RYAN-2003].

    """

    value: float
    standard_error: float
    outer: int
    inner: int
    event_rate: float


@_equation("EQ-MEAS-DES-121")
@_source(
    "REF-CHALONER-VERDINELLI-1995",
    where="Section 2.4, Eq. (9); Section 6.7, p. 294",
    review="locator_checked",
    relation="background",
    note=(
        "Gives expected predictive relative entropy and related reliability "
        "design context. The binary event and nested estimator are separate."
    ),
)
@_source("REF-RYAN-2003", where=None, relation="background")
@_scientific_method(
    "uncertis.nested_tail_event_gain", operation="measurement.design.tail_event_gain"
)
def nested_tail_event_gain(
    problem: MeasurementAwareDesignProblem,
    design: Sequence[object] | ExactDesign,
    prior_mean: Sequence[float],
    prior_covariance: Sequence[Sequence[float]],
    target: Target,
    threshold: float,
    *,
    outer: int = 500,
    inner: int = 300,
    seed: int | RandomStream | None = 0,
) -> TailGainEstimate:
    """Estimate the gain about ``1{g(theta) > c}`` by nested Monte Carlo.

    Each outer draw simulates ``theta``, ``y`` and ``Z = 1{g(theta) > c}``.
    With ``L_j = N(y; F theta_j, R)`` over a sample made of the outer draw and
    ``inner`` fresh prior draws, the outer term is the log of ``mean_(j: Z_j =
    Z) L_j / mean_j L_j``, the estimate of ``ln P(Z | y) / P(Z)`` (derived
    here). The outer draw is part of its inner sample so that the class of the
    event is never empty; the estimate has a bias of order ``1 / inner`` that
    the standard error omits.

    Args:
        problem: Candidates, basis and noise variance.
        design: Run points or an exact design.
        prior_mean: Prior mean ``m``.
        prior_covariance: Prior covariance ``V``.
        target: Function of a parameter tuple returning a number.
        threshold: The threshold ``c``.
        outer: Number of outer draws, at least two.
        inner: Number of fresh inner draws, at least one.
        seed: Integer seed or stream.

    Returns:
        The estimate and its standard error.

    Raises:
        ValueError: If a size or a value is invalid.

    Equation:
        [EQ-MEAS-DES-121].

    References:
        [REF-RYAN-2003], [REF-CHALONER-VERDINELLI-1995].

    """
    model = _model(problem, design, prior_mean, prior_covariance)
    c = require_finite_real(threshold, name="threshold")
    n_out = require_non_negative_integer(outer, name="outer")
    n_in = require_non_negative_integer(inner, name="inner")
    if n_out < 2 or n_in < 1:
        raise ValueError("outer must be at least two and inner at least one")
    n, p = len(model.rows), len(model.mean)
    lower = cholesky(model.prior)
    generator = resolve_stream(seed).child("nested-tail").generator()
    const = -0.5 * n * _LOG_2PI - 0.5 * math.fsum(math.log(v) for v in model.variances)

    def draw() -> Vector:
        """Return ``theta ~ N(m, V)``.

        References:
            [EQ-MEAS-DES-121].

        """
        z = [generator.gauss(0.0, 1.0) for _ in range(p)]
        return tuple(
            model.mean[i] + math.fsum(lower[i][j] * z[j] for j in range(i + 1))
            for i in range(p)
        )

    def log_likelihood(y: Vector, theta: Vector) -> float:
        """Return ``ln N(y; F theta, R)``.

        References:
            [EQ-MEAS-DES-121].

        """
        quad = math.fsum(
            (y[i] - math.fsum(model.rows[i][k] * theta[k] for k in range(p))) ** 2
            / model.variances[i]
            for i in range(n)
        )
        return const - 0.5 * quad

    def event(theta: Vector) -> bool:
        """Return whether the target exceeds the threshold.

        References:
            [EQ-MEAS-DES-121]. No equation is evaluated.

        """
        return require_finite_real(target(theta), name="target value") > c

    terms: list[float] = []
    hits = 0
    for _ in range(n_out):
        theta = draw()
        y = tuple(
            math.fsum(model.rows[i][k] * theta[k] for k in range(p))
            + math.sqrt(model.variances[i]) * generator.gauss(0.0, 1.0)
            for i in range(n)
        )
        flag = event(theta)
        hits += int(flag)
        sample = [theta] + [draw() for _ in range(n_in)]
        logs = [log_likelihood(y, t) for t in sample]
        same = [v for v, t in zip(logs, sample, strict=True) if event(t) == flag]
        conditional = _log_sum_exp(same) - math.log(len(same))
        marginal = _log_sum_exp(logs) - math.log(len(logs))
        terms.append(conditional - marginal)
    mean = math.fsum(terms) / n_out
    variance = math.fsum((t - mean) ** 2 for t in terms) / (n_out - 1)
    return TailGainEstimate(
        value=mean,
        standard_error=math.sqrt(variance / n_out),
        outer=n_out,
        inner=n_in,
        event_rate=hits / n_out,
    )


@dataclass(frozen=True, slots=True)
class TailDesignResult:
    """Best multiset of candidate points for the tail gain.

    Args:
        design: The chosen run points.
        gain: Its tail gain.
        evaluated: Number of multisets enumerated.
        indices: Candidate indices of the runs.

    Equation:
        [EQ-MEAS-DES-122].

    References:
        [REF-ATTIA-ALEXANDERIAN-SAIBABA-2018].

    """

    design: tuple[Vector, ...]
    gain: float
    evaluated: int
    indices: tuple[int, ...]


@_equation("EQ-MEAS-DES-122")
@_source("REF-ATTIA-ALEXANDERIAN-SAIBABA-2018", where=None, relation="background")
@_scientific_method(
    "uncertis.best_tail_event_design", operation="measurement.design.tail_event_design"
)
def best_tail_event_design(
    problem: MeasurementAwareDesignProblem,
    runs: int,
    prior_mean: Sequence[float],
    prior_covariance: Sequence[Sequence[float]],
    coefficients: Sequence[float],
    threshold: float,
    *,
    offset: float = 0.0,
) -> TailDesignResult:
    """Return the multiset of candidate points with the largest tail gain.

    Every multiset of ``runs`` candidate points (repeats allowed) is scored by
    :func:`tail_event_information_gain`; the first multiset in index order
    wins a tie.

    Args:
        problem: Candidates, basis and noise variance.
        runs: Number of runs ``n >= 1``; ``comb(C + n - 1, n)`` must not
            exceed 200000.
        prior_mean: Prior mean ``m``.
        prior_covariance: Prior covariance ``V``.
        coefficients: Coefficient vector ``a`` of the quantity.
        threshold: The threshold ``c``.
        offset: The constant ``b`` of the quantity.

    Returns:
        The best design, its gain and the number of multisets enumerated.

    Raises:
        ValueError: If ``runs`` is not positive or the enumeration is too
            large.

    Equation:
        [EQ-MEAS-DES-122].

    References:
        [REF-ATTIA-ALEXANDERIAN-SAIBABA-2018].

    """
    n = require_non_negative_integer(runs, name="runs")
    if n < 1:
        raise ValueError("runs must be at least one")
    pool = problem.candidates
    if math.comb(len(pool) + n - 1, n) > _MAX_ENUMERATION:
        raise ValueError("too many multisets to enumerate")
    best: tuple[float, tuple[int, ...]] | None = None
    count = 0
    for indices in itertools.combinations_with_replacement(range(len(pool)), n):
        count += 1
        gain = tail_event_information_gain(
            problem,
            tuple(pool[i] for i in indices),
            prior_mean,
            prior_covariance,
            coefficients,
            threshold,
            offset=offset,
        ).gain
        if best is None or gain > best[0] + 1e-12 * max(1.0, abs(best[0])):
            best = (gain, indices)
    if best is None:  # pragma: no cover - the enumeration is never empty
        raise ValueError("no design to choose from")
    return TailDesignResult(
        design=tuple(pool[i] for i in best[1]),
        gain=best[0],
        evaluated=count,
        indices=best[1],
    )


# ---------------------------------------------------------------------------
# Nonlinear forward model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NonlinearForwardProblem:
    """Candidates, a nonlinear response and a noise variance.

    The reading at a point ``x`` is ``eta(x, theta) + e`` with ``e ~ N(0,
    s(x))``. The gradient of ``eta`` in ``theta`` is the analytic ``gradient``
    when given and otherwise the five-point central difference with the step
    ``max(1, |theta_k|) / 64``.

    Args:
        candidates: Finite design space (numbers or sequences, distinct).
        response: ``eta(x, theta)`` for a point tuple and a parameter tuple.
        noise_variance: ``s(x) > 0`` as a function of the point tuple, or
            ``None`` for unit variance.
        gradient: Optional analytic ``d eta / d theta`` at a point.

    Raises:
        ValueError: If there are no candidates, they are not distinct or a
            variance is not positive.

    Equation:
        [EQ-MEAS-DES-123].

    References:
        [REF-FEDOROV-1972].

    """

    candidates: tuple[Vector, ...]
    response: Response
    noise_variance: Callable[[Vector], float] | None = None
    gradient: Gradient | None = None

    @_equation("EQ-MEAS-DES-123")
    def __post_init__(self) -> None:
        """Normalize the candidates and check the variance on them.

        References:
            [EQ-MEAS-DES-123]. No equation is evaluated.

        """
        points = tuple(
            tuple(float(x) for x in c)
            if isinstance(c, Sequence) and not isinstance(c, str)
            else (float(c),)
            for c in self.candidates
        )
        if not points:
            raise ValueError("candidates must not be empty")
        if len(set(points)) != len(points):
            raise ValueError("candidates must be distinct")
        object.__setattr__(self, "candidates", points)
        for point in points:
            self.variance_at(point)

    @_equation("EQ-MEAS-DES-123")
    def variance_at(self, point: Vector) -> float:
        """Return the noise variance at a point.

        Args:
            point: Design point.

        Returns:
            The positive variance.

        Raises:
            ValueError: If the variance is not positive and finite.

        References:
            [EQ-MEAS-DES-123]. No equation is evaluated.

        """
        if self.noise_variance is None:
            return 1.0
        value = float(self.noise_variance(point))
        if not (math.isfinite(value) and value > 0.0):
            raise ValueError("the noise variance must be positive and finite")
        return value

    @_equation("EQ-MEAS-DES-123")
    def gradient_at(self, point: Vector, theta: Vector) -> Vector:
        """Return the gradient of the response in the parameters.

        Args:
            point: Design point.
            theta: Parameter tuple.

        Returns:
            The gradient vector.

        Raises:
            ValueError: If the gradient has the wrong length or is not finite.

        References:
            [EQ-MEAS-DES-123]. Evaluates the five-point stencil
            ``[f(x - 2s) - 8 f(x - s) + 8 f(x + s) - f(x + 2s)] / (12 s)``
            when no analytic gradient is given.

        """
        if self.gradient is not None:
            grad = as_vector(self.gradient(point, theta), name="gradient")
            if len(grad) != len(theta):
                raise ValueError("the gradient must match the parameter length")
            return grad
        out = []
        for k in range(len(theta)):
            step = _STEP * max(1.0, abs(theta[k]))

            def at(shift: float, k: int = k) -> float:
                """Return the response with ``theta_k`` moved by a shift.

                References:
                    [EQ-MEAS-DES-123]. No equation is evaluated.

                """
                moved = tuple(
                    v + (shift if i == k else 0.0) for i, v in enumerate(theta)
                )
                return require_finite_real(self.response(point, moved), name="response")

            out.append(
                (at(-2.0 * step) - 8.0 * at(-step) + 8.0 * at(step) - at(2.0 * step))
                / (12.0 * step)
            )
        return tuple(out)


@dataclass(frozen=True)
class _Context:
    """Gradient tables of the chosen parameter points and the prior precision.

    References:
        [EQ-MEAS-DES-123]. No equation is evaluated.

    """

    gradients: tuple[tuple[Vector, ...], ...]
    weights: Vector
    precision: Matrix | None
    width: int


@_equation("EQ-MEAS-DES-123")
def _context(
    problem: NonlinearForwardProblem,
    thetas: Sequence[Vector],
    prior_covariance: Sequence[Sequence[float]] | None,
) -> _Context:
    """Tabulate ``J_i(theta_k)`` for every parameter point and candidate.

    References:
        [EQ-MEAS-DES-123]. Evaluates the gradients of the response.

    """
    if not isinstance(problem, NonlinearForwardProblem):
        raise TypeError("problem must be a NonlinearForwardProblem")
    width = len(thetas[0])
    precision: Matrix | None = None
    if prior_covariance is not None:
        cov = as_matrix(prior_covariance, name="prior_covariance")
        if len(cov) != width or any(len(r) != width for r in cov):
            raise ValueError("prior_covariance must match the parameter length")
        for i in range(width):
            for j in range(i):
                if abs(cov[i][j] - cov[j][i]) > 1e-12 * (
                    1.0 + abs(cov[i][j]) + abs(cov[j][i])
                ):
                    raise ValueError("prior_covariance must be symmetric")
        cholesky(cov)
        precision = inverse_spd(cov)
    tables = tuple(
        tuple(problem.gradient_at(x, theta) for x in problem.candidates)
        for theta in thetas
    )
    weights = tuple(1.0 / problem.variance_at(x) for x in problem.candidates)
    return _Context(tables, weights, precision, width)


@_equation("EQ-MEAS-DES-123")
def _criterion_value(context: _Context, chosen: Sequence[int]) -> Score:
    """Return the tiered mean log-determinant of the chosen runs.

    References:
        [EQ-MEAS-DES-123]. Evaluates ``mean_k ln det(M(theta_k) + V^-1)``.

    """
    p = context.width
    values = []
    ridged = []
    for table in context.gradients:
        matrix = tuple(
            tuple(
                math.fsum(
                    context.weights[i] * table[i][a] * table[i][b] for i in chosen
                )
                + (context.precision[a][b] if context.precision is not None else 0.0)
                for b in range(p)
            )
            for a in range(p)
        )
        values.append(_log_det(matrix))
        ridged.append(_log_det(_ridged(matrix)))
    if all(math.isfinite(v) for v in values):
        return (1, math.fsum(values) / len(values))
    return (0, math.fsum(ridged) / len(ridged))


@_equation("EQ-MEAS-DES-123")
def _indices(problem: NonlinearForwardProblem, design: object) -> list[int]:
    """Return the candidate indices of the runs of a design.

    References:
        [EQ-MEAS-DES-123]. No equation is evaluated.

    """
    if isinstance(design, ExactDesign):
        points = design.runs()
    else:
        points = tuple(
            tuple(float(x) for x in p) if isinstance(p, Sequence) else (float(p),)
            for p in design  # type: ignore[attr-defined]
        )
    if not points:
        raise ValueError("design must contain at least one run")
    lookup = {point: i for i, point in enumerate(problem.candidates)}
    if any(point not in lookup for point in points):
        raise ValueError("the design must lie on the candidates")
    return [lookup[point] for point in points]


@_equation("EQ-MEAS-DES-123")
@_source("REF-FEDOROV-1972", where=None, relation="background")
@_scientific_method(
    "uncertis.local_design_criterion",
    operation="measurement.design.nonlinear_criterion",
)
def local_design_criterion(
    problem: NonlinearForwardProblem,
    design: Sequence[object] | ExactDesign,
    guess: Sequence[float],
    prior_covariance: Sequence[Sequence[float]] | None = None,
) -> float:
    """Return ``ln det(M(theta_0) + V^-1)`` of a design at a guess.

    Without a prior covariance the matrix is ``M(theta_0)`` alone. A singular
    matrix gives minus infinity.

    Args:
        problem: Candidates, response and noise variance.
        design: Run points (on the candidates) or an exact design.
        guess: The parameter guess ``theta_0``.
        prior_covariance: Prior covariance ``V`` or ``None`` for a flat prior.

    Returns:
        The locally optimal criterion.

    Raises:
        ValueError: If the design is off the candidates or an input is
            invalid.

    Equation:
        [EQ-MEAS-DES-123].

    References:
        [REF-FEDOROV-1972].

    """
    theta = as_vector(guess, name="guess")
    context = _context(problem, (theta,), prior_covariance)
    tier, value = _criterion_value(context, _indices(problem, design))
    return value if tier == 1 else -math.inf


@_equation("EQ-MEAS-DES-123")
def _prior_draws(
    mean: Vector,
    prior_covariance: Sequence[Sequence[float]],
    draws: int,
    seed: int | RandomStream | None,
) -> tuple[Vector, ...]:
    """Return fixed prior draws ``theta ~ N(m, V)``.

    References:
        [EQ-MEAS-DES-123]. No equation is evaluated.

    """
    count = require_non_negative_integer(draws, name="draws")
    if count < 1:
        raise ValueError("draws must be at least one")
    cov = as_matrix(prior_covariance, name="prior_covariance")
    if len(cov) != len(mean):
        raise ValueError("prior_covariance must match prior_mean")
    lower = cholesky(cov)
    generator = resolve_stream(seed).child("pseudo-bayes").generator()
    out = []
    for _ in range(count):
        z = [generator.gauss(0.0, 1.0) for _ in mean]
        out.append(
            tuple(
                mean[i] + math.fsum(lower[i][j] * z[j] for j in range(i + 1))
                for i in range(len(mean))
            )
        )
    return tuple(out)


@_equation("EQ-MEAS-DES-123")
@_source(
    "REF-CHALONER-VERDINELLI-1995",
    where="Section 4.2, Eq. (16), p. 286",
    review="equation_read",
    relation="background",
    note=(
        "Gives the prior expectation of the log determinant of local "
        "information plus prior precision."
    ),
)
@_source("REF-FEDOROV-1972", where=None, relation="background")
@_scientific_method(
    "uncertis.pseudo_bayesian_design_criterion",
    operation="measurement.design.nonlinear_criterion",
)
def pseudo_bayesian_design_criterion(
    problem: NonlinearForwardProblem,
    design: Sequence[object] | ExactDesign,
    prior_mean: Sequence[float],
    prior_covariance: Sequence[Sequence[float]],
    *,
    draws: int = 64,
    seed: int | RandomStream | None = 0,
) -> float:
    """Return the mean of ``ln det(M(theta_k) + V^-1)`` over prior draws.

    The ``draws`` parameter points are fixed by the seed and shared by every
    design, so two designs are compared on the same points.

    Args:
        problem: Candidates, response and noise variance.
        design: Run points (on the candidates) or an exact design.
        prior_mean: Prior mean ``m``.
        prior_covariance: Prior covariance ``V``.
        draws: Number of prior draws, at least one.
        seed: Integer seed or stream.

    Returns:
        The pseudo-Bayesian criterion, or minus infinity if any matrix is
        singular.

    Raises:
        ValueError: If the design is off the candidates or an input is
            invalid.

    Equation:
        [EQ-MEAS-DES-123].

    References:
        [REF-CHALONER-VERDINELLI-1995], [REF-FEDOROV-1972].

    """
    mean = as_vector(prior_mean, name="prior_mean")
    thetas = _prior_draws(mean, prior_covariance, draws, seed)
    context = _context(problem, thetas, prior_covariance)
    tier, value = _criterion_value(context, _indices(problem, design))
    return value if tier == 1 else -math.inf


@dataclass(frozen=True, slots=True)
class NonlinearExchangeResult:
    """Design chosen under a locally optimal or pseudo-Bayesian criterion.

    Args:
        design: The exact design.
        criterion: Its criterion value.
        kind: ``"local"`` or ``"pseudo_bayesian"``.
        indices: Candidate indices of the runs in order.
        passes: Exchange passes (zero for the enumeration).
        swaps: Accepted exchanges (zero for the enumeration).
        converged: Whether no single exchange improves the design (true for
            the enumeration).
        evaluated: Multisets enumerated (zero for the exchange search).

    Equation:
        [EQ-MEAS-DES-123].

    References:
        [REF-FEDOROV-1972].

    """

    design: ExactDesign
    criterion: float
    kind: str
    indices: tuple[int, ...]
    passes: int
    swaps: int
    converged: bool
    evaluated: int


@_equation("EQ-MEAS-DES-123")
def _build_context(
    problem: NonlinearForwardProblem,
    kind: Criterion,
    guess: Sequence[float] | None,
    prior_mean: Sequence[float] | None,
    prior_covariance: Sequence[Sequence[float]] | None,
    draws: int,
    seed: int | RandomStream | None,
) -> _Context:
    """Choose the parameter points of the criterion and tabulate them.

    References:
        [EQ-MEAS-DES-123]. No equation is evaluated.

    """
    if kind == "local":
        if guess is None:
            raise ValueError("the local criterion needs a guess")
        return _context(problem, (as_vector(guess, name="guess"),), prior_covariance)
    if kind == "pseudo_bayesian":
        if prior_mean is None or prior_covariance is None:
            raise ValueError("the pseudo-Bayesian criterion needs a proper prior")
        mean = as_vector(prior_mean, name="prior_mean")
        thetas = _prior_draws(mean, prior_covariance, draws, seed)
        return _context(problem, thetas, prior_covariance)
    raise ValueError("criterion must be 'local' or 'pseudo_bayesian'")


@_equation("EQ-MEAS-DES-015")
@_equation("EQ-MEAS-DES-123")
@_source(
    "REF-CHALONER-VERDINELLI-1995",
    where="Sections 4.2 and 5.4",
    review="locator_checked",
    relation="background",
    note=(
        "Provides nonlinear design criteria and computational design context. "
        "The library's finite candidate exchange policy is local."
    ),
)
@_source("REF-FEDOROV-1972", where=None, relation="background")
@_scientific_method(
    "uncertis.nonlinear_exchange_design",
    operation="measurement.design.nonlinear_exchange",
)
def nonlinear_exchange_design(
    problem: NonlinearForwardProblem,
    runs: int,
    *,
    criterion: Criterion = "local",
    guess: Sequence[float] | None = None,
    prior_mean: Sequence[float] | None = None,
    prior_covariance: Sequence[Sequence[float]] | None = None,
    draws: int = 64,
    start: ExactDesign | None = None,
    max_passes: int = 100,
    restarts: int = 0,
    seed: int | RandomStream | None = 0,
) -> NonlinearExchangeResult:
    """Choose ``runs`` points by exchange under a nonlinear-model criterion.

    The criterion is :func:`local_design_criterion` at ``guess`` or
    :func:`pseudo_bayesian_design_criterion` over ``draws`` prior draws. The search is
    the greedy start and best-improvement exchange of
    :func:`~uncertis.measurement.design.goal_oriented_exchange_design`
    (EQ-MEAS-DES-015), so for a response linear in the parameters it returns the same
    design as that function's D-criterion reference. The search is local: check it
    against :func:`enumerate_nonlinear_design` on a small grid.

    Args:
        problem: Candidates, response and noise variance.
        runs: Number of runs, at least one.
        criterion: ``"local"`` or ``"pseudo_bayesian"``.
        guess: Parameter guess for the local criterion.
        prior_mean: Prior mean for the pseudo-Bayesian criterion.
        prior_covariance: Prior covariance; ``None`` is a flat prior for the
            local criterion only.
        draws: Number of prior draws of the pseudo-Bayesian criterion.
        start: Optional starting design on the candidates.
        max_passes: Positive pass limit.
        restarts: Extra random starts (seeded).
        seed: Integer seed or stream for the draws and the restarts.

    Returns:
        The design, its criterion and the search record.

    Raises:
        ValueError: If an argument is invalid.

    Equation:
        [EQ-MEAS-DES-123].

    References:
        [REF-FEDOROV-1972], [REF-CHALONER-VERDINELLI-1995].

    """
    integer_at_least(draws, "draws", 0)
    n = require_non_negative_integer(runs, name="runs")
    limit = require_non_negative_integer(max_passes, name="max_passes")
    extra = require_non_negative_integer(restarts, name="restarts")
    if n == 0 or limit == 0:
        raise ValueError("runs and max_passes must be positive")
    context = _build_context(
        problem, criterion, guess, prior_mean, prior_covariance, draws, seed
    )
    pool = problem.candidates

    def score(chosen: Sequence[int]) -> Score:
        """Return the tiered criterion of the chosen candidate indices.

        References:
            [EQ-MEAS-DES-123].

        """
        return _criterion_value(context, chosen)

    first: list[int] | None = None
    if start is not None:
        first = _indices(problem, start)
        if len(first) != n:
            raise ValueError("the start design must have the requested runs")
    initial = first if first is not None else _greedy_start(len(pool), n, score)
    chosen, value, passes, swaps, converged = _search(
        len(pool), n, score, initial, limit, extra, seed
    )
    return NonlinearExchangeResult(
        design=_exact_from_indices(pool, chosen),
        criterion=value[1] if value[0] == 1 else -math.inf,
        kind=criterion,
        indices=tuple(chosen),
        passes=passes,
        swaps=swaps,
        converged=converged,
        evaluated=0,
    )


@_equation("EQ-MEAS-DES-123")
@_source("REF-FEDOROV-1972", where=None, relation="background")
@_scientific_method(
    "uncertis.enumerate_nonlinear_design",
    operation="measurement.design.nonlinear_exchange",
)
def enumerate_nonlinear_design(
    problem: NonlinearForwardProblem,
    runs: int,
    *,
    criterion: Criterion = "local",
    guess: Sequence[float] | None = None,
    prior_mean: Sequence[float] | None = None,
    prior_covariance: Sequence[Sequence[float]] | None = None,
    draws: int = 64,
    seed: int | RandomStream | None = 0,
) -> NonlinearExchangeResult:
    """Return the best multiset of candidate points under the criterion.

    Every multiset of ``runs`` candidate points is scored; the first multiset
    in index order wins a tie.

    Args:
        problem: Candidates, response and noise variance.
        runs: Number of runs ``n >= 1``; ``comb(C + n - 1, n)`` must not
            exceed 200000.
        criterion: ``"local"`` or ``"pseudo_bayesian"``.
        guess: Parameter guess for the local criterion.
        prior_mean: Prior mean for the pseudo-Bayesian criterion.
        prior_covariance: Prior covariance; ``None`` is a flat prior for the
            local criterion only.
        draws: Number of prior draws of the pseudo-Bayesian criterion.
        seed: Integer seed or stream for the draws.

    Returns:
        The best design and the number of multisets enumerated.

    Raises:
        ValueError: If ``runs`` is not positive, the enumeration is too large
            or an argument is invalid.

    Equation:
        [EQ-MEAS-DES-123].

    References:
        [REF-FEDOROV-1972].

    """
    integer_at_least(draws, "draws", 0)
    check_seed(seed)
    n = require_non_negative_integer(runs, name="runs")
    if n < 1:
        raise ValueError("runs must be at least one")
    pool = problem.candidates
    if math.comb(len(pool) + n - 1, n) > _MAX_ENUMERATION:
        raise ValueError("too many multisets to enumerate")
    context = _build_context(
        problem, criterion, guess, prior_mean, prior_covariance, draws, seed
    )
    best: tuple[Score, tuple[int, ...]] | None = None
    count = 0
    for indices in itertools.combinations_with_replacement(range(len(pool)), n):
        count += 1
        value = _criterion_value(context, indices)
        if best is None or value[0] > best[0][0]:
            best = (value, indices)
        elif value[0] == best[0][0] and value[1] > best[0][1] + 1e-12 * max(
            1.0, abs(best[0][1])
        ):
            best = (value, indices)
    if best is None:  # pragma: no cover - the enumeration is never empty
        raise ValueError("no design to choose from")
    return NonlinearExchangeResult(
        design=_exact_from_indices(pool, best[1]),
        criterion=best[0][1] if best[0][0] == 1 else -math.inf,
        kind=criterion,
        indices=best[1],
        passes=0,
        swaps=0,
        converged=True,
        evaluated=count,
    )
