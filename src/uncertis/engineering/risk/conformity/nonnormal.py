"""Conformity beyond the normal pair: other error laws, many items, vectors.

Four groups of results extend :mod:`uncertis.engineering.risk.conformity.two_sided`.

*Non-normal measurement error (derived here).* A reading is the true value
plus an error that is Student-t, uniform (rectangular) or a scale mixture of
normals, each fixed by its standard deviation ``u``. The true value has a
normal prior. The specific risks follow from the posterior
``p(q | y) ~ g0(q) f_e(y - q)`` and the global risks integrate
``g0(q) P(accept | q)`` over the conforming and nonconforming sets, each a
one-dimensional integral [EQ-MEAS-CONF-020], [EQ-MEAS-CONF-021]. A Student-t
error with many degrees of freedom gives the normal results.

*Several items with correlated errors (derived here).* The posterior of
``k`` true values is multivariate normal. The probability that all conform
is a one-dimensional integral over a common factor when the posterior
correlation is exchangeable and non-negative, and a seeded simulation with
its standard error otherwise [EQ-MEAS-CONF-022]. At ``k = 2`` it equals the
bivariate result of :func:`pair_conformance_probabilities`.

*Retest of a vector specification (derived here).* A product of tolerance
intervals, independent components, one reading of each and then, optionally,
a second reading of the components that are worth it. The expected cost of
this policy, with the retest chosen at each state by the exact expected
loss, uses closed-form bivariate normal pieces and nested quadrature
[EQ-MEAS-CONF-023].

*A cost-based stopping rule (derived here).* For a scalar two-sided
decision the one-step look-ahead rule continues while one more reading lowers
the expected total cost; it is compared with exhaustive backward induction
on a grid of posterior means [EQ-MEAS-CONF-024].

References:
    [REF-JCGM-106-2012, Sections 7.6, 9.5.2 to 9.5.4],
    [REF-RAIFFA-SCHLAIFER-1961].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import combinations, product
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._checks import (
    finite_entries,
    integer_at_least,
    integer_seed,
    known_number,
    seeded_generator,
)
from uncertis.engineering.reliability import bivariate_normal_cdf
from uncertis.engineering.risk.conformity._shared import after_sd as _after_sd
from uncertis.engineering.risk.conformity.scalar import (
    GlobalConformityRisks,
    _legendre_rule,
)
from uncertis.engineering.risk.conformity.two_sided import (
    TwoSidedSpec,
    two_sided_retest_gain,
)
from uncertis.numerics import integrate
from uncertis.numerics.optimize import brent_root
from uncertis.stats.distributions import StudentT

__all__ = [
    "AllConformance",
    "GaussianItems",
    "LookaheadDecision",
    "MeasurementErrorLaw",
    "NonNormalSpecificRisks",
    "SequentialConformityPlan",
    "SimulatedProbability",
    "VectorDecision",
    "VectorRetestChoice",
    "VectorRetestValue",
    "VectorSpec",
    "all_conform_probability",
    "equicorrelated_all_conform_probability",
    "global_risks_nonnormal",
    "items_common_correlation",
    "items_posterior",
    "lookahead_decision",
    "normal_error",
    "scale_mixture_error",
    "sequential_conformity_plan",
    "simulate_all_conform_probability",
    "specific_risks_nonnormal",
    "student_t_error",
    "uniform_error",
    "vector_best_retest",
    "vector_decision",
    "vector_retest_gain",
    "vector_retest_value",
]

_STANDARD = NormalDist()
_SQRT3 = math.sqrt(3.0)
_KINDS = ("normal", "student_t", "uniform", "scale_mixture")


# ------------------------------------------------------------- error laws


@dataclass(frozen=True)
class MeasurementErrorLaw:
    """A symmetric measurement-error law with a stated standard deviation.

    Build one with :func:`normal_error`, :func:`student_t_error`,
    :func:`uniform_error` or :func:`scale_mixture_error`. Every law has mean
    zero and standard deviation ``sd``, so laws with the same ``sd`` are
    comparable and a Student-t law with many degrees of freedom is close to
    the normal law.

    Args:
        kind: ``"normal"``, ``"student_t"``, ``"uniform"`` or
            ``"scale_mixture"``.
        sd: Positive standard deviation of the error.
        dof: Degrees of freedom, above 2, for ``"student_t"``.
        weights: Mixture weights summing to one, for ``"scale_mixture"``.
        relative_sds: Positive relative standard deviations of the mixture
            components; only their ratios matter, the overall level is fixed
            by ``sd``.

    Raises:
        ValueError: If a field is out of range for its kind.

    References:
        [EQ-MEAS-CONF-020], [REF-JKB-1995, Chapter 28].

    """

    kind: str
    sd: float
    dof: float | None = None
    weights: tuple[float, ...] = ()
    relative_sds: tuple[float, ...] = ()

    @_equation("EQ-MEAS-CONF-020")
    def __post_init__(self) -> None:
        """Validate the fields.

        Raises:
            ValueError: If a field is out of range for its kind.

        References:
            [EQ-MEAS-CONF-020]. No mathematical equation is evaluated.

        """
        if self.kind not in _KINDS:
            raise ValueError(f"kind must be one of {_KINDS}")
        sd = require_finite_real(self.sd, name="sd")
        if sd <= 0.0:
            raise ValueError("sd must be positive")
        if self.kind == "student_t":
            if self.dof is None:
                raise ValueError("student_t needs dof")
            if not require_finite_real(self.dof, name="dof") > 2.0:
                raise ValueError("dof must exceed 2 for a finite variance")
        if self.kind == "scale_mixture":
            if not self.weights or len(self.weights) != len(self.relative_sds):
                raise ValueError("weights and relative_sds must match and be non-empty")
            if min(self.weights) <= 0.0 or min(self.relative_sds) <= 0.0:
                raise ValueError("weights and relative_sds must be positive")
            if abs(sum(self.weights) - 1.0) > 1e-12:
                raise ValueError("weights must sum to one")

    @_equation("EQ-MEAS-CONF-020")
    def _components(self) -> tuple[tuple[float, float], ...]:
        """Return ``(weight, sd)`` of the normal components of a mixture.

        Returns:
            The components, scaled so that the mixture has standard
            deviation ``sd``.

        References:
            [EQ-MEAS-CONF-020].

        """
        total = sum(
            w * r * r for w, r in zip(self.weights, self.relative_sds, strict=True)
        )
        level = self.sd / math.sqrt(total)
        return tuple(
            (w, level * r) for w, r in zip(self.weights, self.relative_sds, strict=True)
        )

    @_equation("EQ-MEAS-CONF-020")
    @_source("REF-JKB-1995", where="Chapter 28", relation="background")
    def _t_law(self) -> StudentT:
        """Return the Student-t law with the stated standard deviation.

        Returns:
            ``StudentT(dof, 0, sd sqrt((dof - 2) / dof))``.

        References:
            [EQ-MEAS-CONF-020], [REF-JKB-1995, Chapter 28].

        """
        nu = float(self.dof or 0.0)
        return StudentT(nu, 0.0, self.sd * math.sqrt((nu - 2.0) / nu))

    @property
    @_equation("EQ-MEAS-CONF-020")
    def half_width(self) -> float | None:
        """Return the half-width ``u sqrt(3)`` of a uniform law, else ``None``.

        Returns:
            The half-width of the support of a rectangular error.

        References:
            [EQ-MEAS-CONF-020]. No mathematical equation is evaluated.

        """
        return self.sd * _SQRT3 if self.kind == "uniform" else None

    @_equation("EQ-MEAS-CONF-020")
    def cdf(self, x: float) -> float:
        """Return ``P(e <= x)``.

        Args:
            x: Evaluation point; infinite values give 0 or 1.

        Returns:
            The distribution function of the error.

        References:
            [EQ-MEAS-CONF-020].

        """
        if math.isinf(x):
            return 0.0 if x < 0.0 else 1.0
        if self.kind == "normal":
            return _STANDARD.cdf(x / self.sd)
        if self.kind == "student_t":
            return float(self._t_law().cdf(x))
        if self.kind == "uniform":
            a = self.sd * _SQRT3
            return min(max((x + a) / (2.0 * a), 0.0), 1.0)
        return sum(w * _STANDARD.cdf(x / s) for w, s in self._components())

    @_equation("EQ-MEAS-CONF-020")
    def pdf(self, x: float) -> float:
        """Return the density of the error at ``x``.

        Args:
            x: Evaluation point.

        Returns:
            The density; zero outside the support of a uniform error.

        References:
            [EQ-MEAS-CONF-020].

        """
        if self.kind == "normal":
            return _STANDARD.pdf(x / self.sd) / self.sd
        if self.kind == "student_t":
            return float(self._t_law().pdf(x))
        if self.kind == "uniform":
            a = self.sd * _SQRT3
            return 1.0 / (2.0 * a) if abs(x) <= a else 0.0
        return sum(w * _STANDARD.pdf(x / s) / s for w, s in self._components())

    @_equation("EQ-MEAS-CONF-020")
    def kinks(self) -> tuple[float, ...]:
        """Return the points where the density is not smooth.

        Returns:
            The two ends of the support of a uniform error, else nothing.

        References:
            [EQ-MEAS-CONF-020]. No mathematical equation is evaluated.

        """
        a = self.half_width
        return () if a is None else (-a, a)


@_equation("EQ-MEAS-CONF-020")
def normal_error(sd: float) -> MeasurementErrorLaw:
    """Return the normal error law with standard deviation ``sd``.

    Args:
        sd: Positive standard deviation.

    Returns:
        The law.

    References:
        [EQ-MEAS-CONF-020]. No mathematical equation is evaluated.

    """
    return MeasurementErrorLaw("normal", sd)


@_equation("EQ-MEAS-CONF-020")
@_source("REF-JKB-1995", where="Chapter 28", relation="background")
def student_t_error(sd: float, dof: float) -> MeasurementErrorLaw:
    """Return the Student-t error law with standard deviation ``sd``.

    The scale is ``sd sqrt((dof - 2) / dof)``; ``dof > 2`` is needed for a
    finite variance [EQ-MEAS-CONF-020].

    Args:
        sd: Positive standard deviation.
        dof: Degrees of freedom above 2.

    Returns:
        The law.

    References:
        [EQ-MEAS-CONF-020], [REF-JKB-1995, Chapter 28].

    """
    return MeasurementErrorLaw("student_t", sd, dof=dof)


@_equation("EQ-MEAS-CONF-020")
def uniform_error(sd: float) -> MeasurementErrorLaw:
    """Return the rectangular error law on ``[-u sqrt(3), u sqrt(3)]``.

    Args:
        sd: Positive standard deviation ``u``; the half-width is
            ``u sqrt(3)``.

    Returns:
        The law.

    References:
        [EQ-MEAS-CONF-020]. No mathematical equation is evaluated.

    """
    return MeasurementErrorLaw("uniform", sd)


@_equation("EQ-MEAS-CONF-020")
def scale_mixture_error(
    sd: float, weights: Sequence[float], relative_sds: Sequence[float]
) -> MeasurementErrorLaw:
    """Return a zero-mean scale mixture of normal errors.

    The error is ``N(0, s_i^2)`` with probability ``w_i``; the ``s_i`` are
    proportional to ``relative_sds`` and scaled so that the mixture has
    standard deviation ``sd`` [EQ-MEAS-CONF-020].

    Args:
        sd: Positive standard deviation of the mixture.
        weights: Positive weights summing to one.
        relative_sds: Positive relative standard deviations.

    Returns:
        The law.

    References:
        [EQ-MEAS-CONF-020].

    """
    return MeasurementErrorLaw(
        "scale_mixture", sd, weights=tuple(weights), relative_sds=tuple(relative_sds)
    )


@_equation("EQ-MEAS-CONF-021")
def _integrate_cut(
    f: Callable[[float], float], a: float, b: float, cuts: Sequence[float]
) -> float:
    """Integrate ``f`` over ``(a, b)`` split at the given interior points.

    Args:
        f: Integrand.
        a: Lower end, possibly ``-inf``.
        b: Upper end, possibly ``inf``.
        cuts: Candidate split points; those outside ``(a, b)`` are ignored.

    Returns:
        The sum of the adaptive integrals over the pieces.

    References:
        [EQ-MEAS-CONF-021]. No mathematical equation of the registry is
        evaluated; the pieces keep narrow peaks inside one panel.

    """
    if not a < b:
        return 0.0
    edges = [a, *sorted({c for c in cuts if a < c < b}), b]
    total = 0.0
    for x, y in zip(edges[:-1], edges[1:], strict=True):
        total += integrate(f, x, y, abs_tol=1e-16, rel_tol=1e-12).value
    return total


# --------------------------------------------------------- specific risks


@dataclass(frozen=True)
class NonNormalSpecificRisks:
    """Specific risks after one reading with a non-normal error.

    Args:
        conformance_probability: ``P(q in [T_L, T_U] | y)``.
        consumer_risk_if_accepted: ``P(q not in [T_L, T_U] | y)``.
        producer_risk_if_rejected: ``P(q in [T_L, T_U] | y)``.
        marginal_density: Density of the reading ``y`` under the prior.

    References:
        [EQ-MEAS-CONF-020].

    """

    conformance_probability: float
    consumer_risk_if_accepted: float
    producer_risk_if_rejected: float
    marginal_density: float


@_equation("EQ-MEAS-CONF-020")
@_source(
    "REF-JCGM-106-2012",
    where="Sections 7.1.1 and 9.3.2, Eq. (4)",
    review="equation_read",
    relation="background",
    note=(
        "Posterior tolerance mass and its complement; the chosen nonnormal "
        "error law is local."
    ),
)
@_scientific_method(
    "uncertis.specific_risks_nonnormal", operation="engineering.risk.specific_risks"
)
def specific_risks_nonnormal(
    reading: float,
    prior_mean: float,
    prior_sd: float,
    error: MeasurementErrorLaw,
    *,
    lower: float | None = None,
    upper: float | None = None,
) -> NonNormalSpecificRisks:
    """Return the specific risks for a normal prior and a given error law.

    The posterior of the true value is proportional to
    ``phi((q - mu) / s) f_e(y - q)``. Its mass inside the tolerance interval
    is the ratio of two one-dimensional integrals, split where the
    integrand is not smooth or has its peak [EQ-MEAS-CONF-020]. For a normal
    error and a wide prior this is the conformance probability of a normal
    state of knowledge centred on the reading.

    Args:
        reading: The measured value ``y``.
        prior_mean: Prior mean of the true value.
        prior_sd: Positive prior standard deviation.
        error: Error law of the reading.
        lower: Lower tolerance limit or ``None``.
        upper: Upper tolerance limit or ``None``.

    Returns:
        The posterior conformance probability, the two specific risks and
        the density of the reading.

    Raises:
        ValueError: If no limit is given, the limits are reversed, or the
            reading has zero density (a uniform error cannot reach the
            reading from the prior's support).

    References:
        [EQ-MEAS-CONF-020], [REF-JCGM-106-2012, Sections 7.1.1 and 9.3.2, Eq. (4)].

    """
    y = require_finite_real(reading, name="reading")
    mu = require_finite_real(prior_mean, name="prior_mean")
    s = require_finite_real(prior_sd, name="prior_sd")
    if s <= 0.0:
        raise ValueError("prior_sd must be positive")
    if lower is None and upper is None:
        raise ValueError("at least one tolerance limit is required")
    lo = -math.inf if lower is None else require_finite_real(lower, name="lower")
    hi = math.inf if upper is None else require_finite_real(upper, name="upper")
    if lo >= hi:
        raise ValueError("lower must be below upper")

    def weight(q: float) -> float:
        """Return prior density times the error density of ``y - q``.

        References:
            [EQ-MEAS-CONF-020].

        """
        return _STANDARD.pdf((q - mu) / s) / s * error.pdf(y - q)

    u = error.sd
    cuts = [y - 10 * u, y, y + 10 * u, mu - 10 * s, mu, mu + 10 * s]
    cuts.extend(y - k for k in error.kinks())
    a = error.half_width
    support = (y - a, y + a) if a is not None else (-math.inf, math.inf)
    total = _integrate_cut(weight, support[0], support[1], cuts)
    if total <= 0.0:
        raise ValueError("the reading has zero density under this model")
    inside = _integrate_cut(weight, max(lo, support[0]), min(hi, support[1]), cuts)
    pc = min(max(inside / total, 0.0), 1.0)
    return NonNormalSpecificRisks(pc, 1.0 - pc, pc, total)


# ---------------------------------------------------------- global risks


@_equation("EQ-MEAS-CONF-021")
@_source(
    "REF-JCGM-106-2012",
    where="Section 9.5.2.2, Eqs. (17)-(18)",
    review="equation_read",
    relation="background",
    note=(
        "The risk integrates the two error events under a prior and a "
        "conditional measurement law."
    ),
)
@_scientific_method(
    "uncertis.global_risks_nonnormal",
    operation="engineering.risk.global_conformity_risks",
)
def global_risks_nonnormal(
    process_mean: float,
    process_sd: float,
    error: MeasurementErrorLaw,
    *,
    lower: float | None = None,
    upper: float | None = None,
    accept_lower: float | None = None,
    accept_upper: float | None = None,
) -> GlobalConformityRisks:
    """Return the global risks of an acceptance rule for a given error law.

    Items have ``q ~ N(mu_p, s_p^2)``; the reading is ``q + e`` with the
    given error law, and an item is accepted when the reading lies in the
    acceptance interval, so ``P(accept | q) = F_e(A_U - q) - F_e(A_L - q)``.
    The consumer's risk is ``int_{q not in T} g0 P(accept | q) dq`` and the
    producer's risk ``int_{q in T} g0 (1 - P(accept | q)) dq``
    [EQ-MEAS-CONF-021]. With a normal error this is
    :func:`uncertis.engineering.risk.global_conformity_risks`.

    Args:
        process_mean: ``mu_p``.
        process_sd: Positive ``s_p``.
        error: Error law of the reading.
        lower: Lower tolerance limit or ``None``.
        upper: Upper tolerance limit or ``None``.
        accept_lower: Lower acceptance limit; defaults to ``lower``.
        accept_upper: Upper acceptance limit; defaults to ``upper``.

    Returns:
        The joint risks, the acceptance and conformance probabilities and the
        conditional consumer's risk.

    Raises:
        ValueError: If no tolerance limit is given, a limit pair is reversed,
            or ``process_sd`` is not positive.

    References:
        [EQ-MEAS-CONF-021], [REF-JCGM-106-2012, Section 9.5.2].

    """
    mu = require_finite_real(process_mean, name="process_mean")
    sp = require_finite_real(process_sd, name="process_sd")
    if sp <= 0.0:
        raise ValueError("process_sd must be positive")
    if lower is None and upper is None:
        raise ValueError("at least one tolerance limit is required")
    lo = -math.inf if lower is None else require_finite_real(lower, name="lower")
    hi = math.inf if upper is None else require_finite_real(upper, name="upper")
    alo = lo if accept_lower is None else float(accept_lower)
    ahi = hi if accept_upper is None else float(accept_upper)
    if lo >= hi or alo >= ahi:
        raise ValueError("limits must satisfy lower < upper")

    def accept(q: float) -> float:
        """Return ``P(accept | q)`` for the error law.

        References:
            [EQ-MEAS-CONF-021].

        """
        return max(error.cdf(ahi - q) - error.cdf(alo - q), 0.0)

    cuts = [mu - 10 * sp, mu, mu + 10 * sp]
    for edge in (alo, ahi):
        cuts.extend(edge - k for k in error.kinks())

    def joint(a: float, b: float, reject: bool) -> float:
        """Return the joint probability of a decision and ``q`` in ``(a, b)``.

        References:
            [EQ-MEAS-CONF-021].

        """

        def f(q: float) -> float:
            """Return the integrand of the joint probability.

            References:
                [EQ-MEAS-CONF-021].

            """
            p = accept(q)
            return _STANDARD.pdf((q - mu) / sp) / sp * ((1.0 - p) if reject else p)

        return _integrate_cut(f, a, b, cuts)

    consumer = joint(-math.inf, lo, False) + joint(hi, math.inf, False)
    producer = joint(lo, hi, True)
    p_conf = (1.0 if math.isinf(hi) else _STANDARD.cdf((hi - mu) / sp)) - (
        0.0 if math.isinf(lo) else _STANDARD.cdf((lo - mu) / sp)
    )
    p_acc = consumer + (p_conf - producer)
    conditional = consumer / p_acc if p_acc > 0.0 else math.nan
    return GlobalConformityRisks(consumer, producer, p_acc, p_conf, conditional)


# ----------------------------------------- several items, correlated errors


@_equation("EQ-MEAS-CONF-022")
def _cholesky(matrix: Sequence[Sequence[float]]) -> list[list[float]]:
    """Return the lower Cholesky factor of a symmetric positive definite matrix.

    Args:
        matrix: Square matrix.

    Returns:
        ``L`` with ``L L^T = matrix``.

    Raises:
        ValueError: If the matrix is not square, symmetric or positive
            definite.

    References:
        [EQ-MEAS-CONF-022]. No mathematical equation of the registry is
        evaluated; standard Cholesky recursion.

    """
    n = len(matrix)
    if any(len(row) != n for row in matrix):
        raise ValueError("the matrix must be square")
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            if not abs(matrix[i][j] - matrix[j][i]) <= 1e-9 * (
                1.0 + abs(matrix[i][j]) + abs(matrix[j][i])
            ):
                raise ValueError("the matrix must be symmetric")
            acc = matrix[i][j] - sum(lower[i][t] * lower[j][t] for t in range(j))
            if i == j:
                if not acc > 0.0:
                    raise ValueError("the matrix must be positive definite")
                lower[i][i] = math.sqrt(acc)
            else:
                lower[i][j] = acc / lower[j][j]
    return lower


@_equation("EQ-MEAS-CONF-022")
def _cholesky_solve(lower: list[list[float]], rhs: Sequence[float]) -> list[float]:
    """Solve ``L L^T x = rhs`` by forward and back substitution.

    Args:
        lower: Lower Cholesky factor.
        rhs: Right-hand side.

    Returns:
        The solution ``x``.

    References:
        [EQ-MEAS-CONF-022]. No mathematical equation of the registry is
        evaluated.

    """
    n = len(lower)
    z = [0.0] * n
    for i in range(n):
        z[i] = (rhs[i] - sum(lower[i][t] * z[t] for t in range(i))) / lower[i][i]
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = (z[i] - sum(lower[t][i] * x[t] for t in range(i + 1, n))) / lower[i][i]
    return x


@dataclass(frozen=True)
class GaussianItems:
    """Joint normal state of knowledge of ``k`` true values.

    Args:
        mean: Means of the ``k`` items.
        covariance: Symmetric positive definite ``k x k`` covariance.

    Raises:
        ValueError: If the sizes do not match or the covariance is not
            symmetric and positive definite.

    References:
        [EQ-MEAS-CONF-022].

    """

    mean: tuple[float, ...]
    covariance: tuple[tuple[float, ...], ...]

    @_equation("EQ-MEAS-CONF-022")
    def __post_init__(self) -> None:
        """Validate the covariance.

        Raises:
            ValueError: If the sizes do not match or the covariance is not
                symmetric and positive definite.

        References:
            [EQ-MEAS-CONF-022]. No mathematical equation is evaluated.

        """
        if len(self.mean) < 1 or len(self.covariance) != len(self.mean):
            raise ValueError("mean and covariance sizes must match")
        for v in self.mean:
            require_finite_real(v, name="mean")
        _cholesky(self.covariance)

    @property
    @_equation("EQ-MEAS-CONF-022")
    def sd(self) -> tuple[float, ...]:
        """Return the standard deviations of the items.

        Returns:
            The square roots of the diagonal.

        References:
            [EQ-MEAS-CONF-022]. No mathematical equation is evaluated.

        """
        return tuple(math.sqrt(self.covariance[i][i]) for i in range(len(self.mean)))


@_equation("EQ-MEAS-CONF-022")
@_scientific_method(
    "uncertis.items_posterior",
    operation="measurement.uncertainty.multivariate_posterior",
)
def items_posterior(
    prior_mean: Sequence[float],
    prior_covariance: Sequence[Sequence[float]],
    error_covariance: Sequence[Sequence[float]],
    readings: Sequence[float],
) -> GaussianItems:
    """Return the joint posterior of ``k`` true values given all readings.

    With ``q ~ N(mu, Sigma_q)``, ``y = q + e`` and ``e ~ N(0, Sigma_e)``, the
    posterior is normal with mean ``mu + Sigma_q S^{-1} (y - mu)`` and
    covariance ``Sigma_q - Sigma_q S^{-1} Sigma_q``, ``S = Sigma_q + Sigma_e``
    [EQ-MEAS-CONF-022].

    Args:
        prior_mean: Prior means.
        prior_covariance: Prior covariance ``Sigma_q``.
        error_covariance: Error covariance ``Sigma_e``, for example from a
            shared calibration.
        readings: The ``k`` readings.

    Returns:
        The posterior means and covariance.

    Raises:
        ValueError: If the sizes disagree or a covariance is not symmetric
            positive definite.

    References:
        [EQ-MEAS-CONF-022].

    """
    finite_entries(prior_covariance, "prior_covariance")
    finite_entries(error_covariance, "error_covariance")
    k = len(prior_mean)
    if not (
        len(prior_covariance) == k and len(error_covariance) == k and len(readings) == k
    ):
        raise ValueError("all inputs must have the same number of items")
    for v in (*prior_mean, *readings):
        require_finite_real(v, name="input")
    _cholesky(prior_covariance)
    _cholesky(error_covariance)
    total = [
        [prior_covariance[i][j] + error_covariance[i][j] for j in range(k)]
        for i in range(k)
    ]
    lower = _cholesky(total)
    resid = _cholesky_solve(lower, [readings[i] - prior_mean[i] for i in range(k)])
    mean = tuple(
        prior_mean[i] + sum(prior_covariance[i][j] * resid[j] for j in range(k))
        for i in range(k)
    )
    cols = [
        _cholesky_solve(lower, [prior_covariance[r][c] for r in range(k)])
        for c in range(k)
    ]
    cov = [
        [
            prior_covariance[i][j]
            - sum(prior_covariance[i][r] * cols[j][r] for r in range(k))
            for j in range(k)
        ]
        for i in range(k)
    ]
    sym = tuple(
        tuple(0.5 * (cov[i][j] + cov[j][i]) for j in range(k)) for i in range(k)
    )
    return GaussianItems(mean, sym)


@_equation("EQ-MEAS-CONF-022")
@_scientific_method(
    "uncertis.items_common_correlation",
    operation="engineering.risk.common_correlation_detection",
)
def items_common_correlation(
    items: GaussianItems, *, tolerance: float = 1e-9
) -> float | None:
    """Return the common correlation when all pairs share one, else ``None``.

    Args:
        items: Joint normal state of knowledge.
        tolerance: Allowed spread of the pairwise correlations.

    Returns:
        The common correlation of an exchangeable correlation matrix, or
        ``None`` for a general one; ``None`` also for a single item.

    References:
        [EQ-MEAS-CONF-022]. No mathematical equation of the registry is
        evaluated.

    """
    k = len(items.mean)
    sd = items.sd
    rhos = [
        items.covariance[i][j] / (sd[i] * sd[j])
        for i in range(k)
        for j in range(i + 1, k)
    ]
    if not rhos or max(rhos) - min(rhos) > tolerance:
        return None
    return sum(rhos) / len(rhos)


@_equation("EQ-MEAS-CONF-022")
def _per_item(
    value: float | Sequence[float] | None, k: int, default: float, name: str
) -> list[float]:
    """Return a per-item limit list from a scalar, a sequence or ``None``.

    Args:
        value: One limit for all items, one per item, or ``None``.
        k: Number of items.
        default: The limit used for ``None``.
        name: Name for error messages.

    Returns:
        The ``k`` limits.

    Raises:
        ValueError: If a sequence has the wrong length.

    References:
        [EQ-MEAS-CONF-022]. No mathematical equation is evaluated.

    """
    if value is None:
        return [default] * k
    if isinstance(value, (int, float)):
        return [known_number(value, name)] * k
    if len(value) != k:
        raise ValueError(f"{name} must have one value per item")
    return [known_number(v, name) for v in value]


@_equation("EQ-MEAS-CONF-001")
def _cdf(z: float) -> float:
    """Return the standard normal distribution function, with infinities.

    Args:
        z: Argument, possibly infinite.

    Returns:
        ``Phi(z)``.

    References:
        [EQ-MEAS-CONF-001]. No mathematical equation of the registry beyond
        the normal distribution function is evaluated.

    """
    if math.isinf(z):
        return 0.0 if z < 0.0 else 1.0
    return _STANDARD.cdf(z)


@_equation("EQ-MEAS-CONF-022")
@_scientific_method(
    "uncertis.equicorrelated_all_conform_probability",
    operation="engineering.risk.all_conform_probability",
)
def equicorrelated_all_conform_probability(
    mean: Sequence[float],
    sd: Sequence[float],
    correlation: float,
    *,
    lower: float | Sequence[float] | None = None,
    upper: float | Sequence[float] | None = None,
) -> float:
    """Return ``P(all items conform)`` for an exchangeable correlation.

    With a common correlation ``rho >= 0`` write
    ``X_i = m_i + s_i (sqrt(rho) Z_0 + sqrt(1 - rho) Z_i)`` with independent
    standard normal ``Z``. Given ``Z_0 = z`` the items are independent, so
    ``P = int phi(z) prod_i [Phi(b_i(z)) - Phi(a_i(z))] dz`` with
    ``b_i(z) = (U_i - m_i - s_i sqrt(rho) z) / (s_i sqrt(1 - rho))``; this
    is one-dimensional whatever ``k`` is [EQ-MEAS-CONF-022]. At ``rho = 0``
    it is the product of the single-item probabilities and at ``rho = 1``
    an intersection of intervals.

    Args:
        mean: Means of the items.
        sd: Positive standard deviations.
        correlation: Common correlation in ``[0, 1]``.
        lower: Lower tolerance limit, one value, one per item, or ``None``.
        upper: Upper tolerance limit, one value, one per item, or ``None``.

    Returns:
        The probability that every item lies in its tolerance interval.

    Raises:
        ValueError: If no limit is given, the sizes disagree, a limit pair is
            reversed, a standard deviation is not positive, or the
            correlation lies outside ``[0, 1]``.

    References:
        [EQ-MEAS-CONF-022].

    """
    finite_entries((mean, sd), "mean and sd")
    k = len(mean)
    if k < 1 or len(sd) != k:
        raise ValueError("mean and sd must have the same positive length")
    if lower is None and upper is None:
        raise ValueError("at least one tolerance limit is required")
    rho = require_finite_real(correlation, name="correlation")
    if not 0.0 <= rho <= 1.0:
        raise ValueError("the quadrature needs a correlation in [0, 1]")
    if min(sd) <= 0.0:
        raise ValueError("the standard deviations must be positive")
    lo = _per_item(lower, k, -math.inf, "lower")
    hi = _per_item(upper, k, math.inf, "upper")
    if any(a >= b for a, b in zip(lo, hi, strict=True)):
        raise ValueError("each lower limit must be below its upper limit")
    m = [float(v) for v in mean]
    s = [float(v) for v in sd]
    if rho == 1.0:
        z_hi = min((hi[i] - m[i]) / s[i] for i in range(k))
        z_lo = max((lo[i] - m[i]) / s[i] for i in range(k))
        return max(_cdf(z_hi) - _cdf(z_lo), 0.0)
    root = math.sqrt(rho)
    rest = math.sqrt(1.0 - rho)

    def conditional(z: float) -> float:
        """Return ``phi(z) prod_i P(item i conforms | Z_0 = z)``.

        References:
            [EQ-MEAS-CONF-022].

        """
        prod = 1.0
        for i in range(k):
            shift = m[i] + s[i] * root * z
            scale = s[i] * rest
            top = _cdf((hi[i] - shift) / scale) if rest > 0.0 else 0.0
            bottom = _cdf((lo[i] - shift) / scale) if rest > 0.0 else 0.0
            prod *= max(top - bottom, 0.0)
            if prod == 0.0:
                return 0.0
        return _STANDARD.pdf(z) * prod

    value = _integrate_cut(conditional, -math.inf, math.inf, (-8.0, 0.0, 8.0))
    return min(max(value, 0.0), 1.0)


@dataclass(frozen=True)
class SimulatedProbability:
    """A probability estimated by simulation, with its standard error.

    Args:
        probability: The simulated frequency.
        standard_error: ``sqrt(p (1 - p) / n)``.
        samples: Number of draws.

    References:
        [EQ-MEAS-CONF-022].

    """

    probability: float
    standard_error: float
    samples: int


@_equation("EQ-MEAS-CONF-022")
@_scientific_method(
    "uncertis.simulate_all_conform_probability",
    operation="engineering.risk.all_conform_probability",
)
def simulate_all_conform_probability(
    mean: Sequence[float],
    covariance: Sequence[Sequence[float]],
    *,
    lower: float | Sequence[float] | None = None,
    upper: float | Sequence[float] | None = None,
    samples: int = 100_000,
    seed: int = 0,
) -> SimulatedProbability:
    """Estimate ``P(all items conform)`` for any covariance by simulation.

    Draws ``X = mean + L Z`` with the Cholesky factor ``L`` of the
    covariance and a seeded generator, and counts the draws with every item
    in its tolerance interval [EQ-MEAS-CONF-022].

    Args:
        mean: Means of the items.
        covariance: Symmetric positive definite covariance.
        lower: Lower tolerance limit, one value, one per item, or ``None``.
        upper: Upper tolerance limit, one value, one per item, or ``None``.
        samples: Number of draws, at least 100.
        seed: Seed of the generator.

    Returns:
        The frequency, its standard error and the number of draws.

    Raises:
        ValueError: If no limit is given, sizes disagree, a limit pair is
            reversed, or the covariance is not symmetric positive definite.

    References:
        [EQ-MEAS-CONF-022].

    """
    finite_entries(mean, "mean")
    k = len(mean)
    if lower is None and upper is None:
        raise ValueError("at least one tolerance limit is required")
    if samples < 100:
        raise ValueError("samples must be at least 100")
    lo = _per_item(lower, k, -math.inf, "lower")
    hi = _per_item(upper, k, math.inf, "upper")
    if any(a >= b for a, b in zip(lo, hi, strict=True)):
        raise ValueError("each lower limit must be below its upper limit")
    chol = _cholesky(covariance)
    if len(chol) != k:
        raise ValueError("mean and covariance sizes must match")
    rng = seeded_generator(seed)
    hits = 0
    for _ in range(samples):
        z = [rng.gauss(0.0, 1.0) for _ in range(k)]
        ok = True
        for i in range(k):
            x = mean[i] + sum(chol[i][t] * z[t] for t in range(i + 1))
            if not lo[i] <= x <= hi[i]:
                ok = False
                break
        hits += ok
    p = hits / samples
    return SimulatedProbability(p, math.sqrt(p * (1.0 - p) / samples), samples)


@dataclass(frozen=True)
class AllConformance:
    """Probability that every item conforms, with its marginals.

    Args:
        probability: ``P(all conform)``.
        standard_error: Zero for the quadrature, the simulation standard
            error otherwise.
        method: ``"quadrature"`` or ``"simulation"``.
        marginals: ``P(item i conforms)`` for each item.
        independent_product: The product of the marginals, what independence
            would give.

    References:
        [EQ-MEAS-CONF-022].

    """

    probability: float
    standard_error: float
    method: str
    marginals: tuple[float, ...]
    independent_product: float


@_equation("EQ-MEAS-CONF-022")
@_source(
    "REF-JCGM-106-2012",
    where="Sections 7.1 and 7.4, Eqs. (4), (11)",
    review="equation_read",
    relation="background",
    note=(
        "The source supplies scalar tolerance probability; the joint-normal "
        "intersection is an extension."
    ),
)
@_scientific_method(
    "uncertis.all_conform_probability",
    operation="engineering.risk.conformance_probability",
)
def all_conform_probability(
    items: GaussianItems,
    *,
    lower: float | Sequence[float] | None = None,
    upper: float | Sequence[float] | None = None,
    samples: int = 200_000,
    seed: int = 0,
) -> AllConformance:
    """Return ``P(all conform)`` for a joint normal state of knowledge.

    An exchangeable non-negative correlation uses the one-dimensional
    quadrature of :func:`equicorrelated_all_conform_probability`; any other
    correlation uses :func:`simulate_all_conform_probability`
    [EQ-MEAS-CONF-022]. The marginal probabilities are exact normal
    interval probabilities.

    Args:
        items: Joint normal state of knowledge, for example from
            :func:`items_posterior`.
        lower: Lower tolerance limit, one value, one per item, or ``None``.
        upper: Upper tolerance limit, one value, one per item, or ``None``.
        samples: Draws for the simulation branch.
        seed: Seed for the simulation branch.

    Returns:
        The joint probability, its standard error, the method and the
        marginals.

    Raises:
        ValueError: If no limit is given or a limit pair is reversed.

    References:
        [EQ-MEAS-CONF-022], [REF-JCGM-106-2012, Section 7.4].

    """
    integer_seed(seed)
    integer_at_least(samples, "samples", 100)
    k = len(items.mean)
    if lower is None and upper is None:
        raise ValueError("at least one tolerance limit is required")
    lo = _per_item(lower, k, -math.inf, "lower")
    hi = _per_item(upper, k, math.inf, "upper")
    if any(a >= b for a, b in zip(lo, hi, strict=True)):
        raise ValueError("each lower limit must be below its upper limit")
    sd = items.sd
    marginals = tuple(
        max(
            _cdf((hi[i] - items.mean[i]) / sd[i])
            - _cdf((lo[i] - items.mean[i]) / sd[i]),
            0.0,
        )
        for i in range(k)
    )
    product_of_marginals = math.prod(marginals)
    rho = items_common_correlation(items)
    if k == 1:
        return AllConformance(marginals[0], 0.0, "quadrature", marginals, marginals[0])
    if rho is not None and rho >= 0.0:
        p = equicorrelated_all_conform_probability(
            items.mean, sd, min(rho, 1.0), lower=lo, upper=hi
        )
        return AllConformance(p, 0.0, "quadrature", marginals, product_of_marginals)
    sim = simulate_all_conform_probability(
        items.mean, items.covariance, lower=lo, upper=hi, samples=samples, seed=seed
    )
    return AllConformance(
        sim.probability,
        sim.standard_error,
        "simulation",
        marginals,
        product_of_marginals,
    )


# ------------------------------------------------- retest of a vector spec


@dataclass(frozen=True)
class VectorSpec:
    """Box tolerance, decision losses and the cost of one extra reading.

    The vector conforms when every component lies in its interval.
    Accepting a nonconforming vector costs ``false_accept_loss``; rejecting
    a conforming one costs ``false_reject_loss``; each extra reading of one
    component costs ``retest_cost``.

    Args:
        lower: Lower limit of each component.
        upper: Upper limit of each component, above ``lower``.
        false_accept_loss: Positive loss of a false accept.
        false_reject_loss: Positive loss of a false reject.
        retest_cost: Non-negative cost of one extra component reading.

    Raises:
        ValueError: If a value is out of range or the sizes disagree.

    References:
        [EQ-MEAS-CONF-023], [REF-RAIFFA-SCHLAIFER-1961].

    """

    lower: tuple[float, ...]
    upper: tuple[float, ...]
    false_accept_loss: float
    false_reject_loss: float
    retest_cost: float = 0.0

    @_equation("EQ-MEAS-CONF-023")
    def __post_init__(self) -> None:
        """Validate the fields.

        Raises:
            ValueError: If a value is out of range or the sizes disagree.

        References:
            [EQ-MEAS-CONF-023]. No mathematical equation is evaluated.

        """
        if not self.lower or len(self.lower) != len(self.upper):
            raise ValueError("lower and upper must have the same positive length")
        for v in (*self.lower, *self.upper):
            require_finite_real(v, name="limit")
        if any(a >= b for a, b in zip(self.lower, self.upper, strict=True)):
            raise ValueError("each lower limit must be below its upper limit")
        require_finite_real(self.false_accept_loss, name="false_accept_loss")
        require_finite_real(self.false_reject_loss, name="false_reject_loss")
        require_finite_real(self.retest_cost, name="retest_cost")
        if self.false_accept_loss <= 0.0 or self.false_reject_loss <= 0.0:
            raise ValueError("the losses must be positive")
        if self.retest_cost < 0.0:
            raise ValueError("retest_cost must be non-negative")

    @property
    @_equation("EQ-MEAS-CONF-023")
    def size(self) -> int:
        """Return the number of components.

        Returns:
            The length of the limit tuples.

        References:
            [EQ-MEAS-CONF-023]. No mathematical equation is evaluated.

        """
        return len(self.lower)

    @property
    @_equation("EQ-MEAS-CONF-023")
    def threshold(self) -> float:
        """Return ``c_A / (c_A + c_R)``, the conformance level to accept.

        Returns:
            The smallest conformance probability at which accepting is not
            worse than rejecting.

        References:
            [EQ-MEAS-CONF-023].

        """
        return self.false_accept_loss / (
            self.false_accept_loss + self.false_reject_loss
        )


@_equation("EQ-MEAS-CONF-001")
def _band(mean: float, sd: float, lo: float, hi: float) -> float:
    """Return ``P(lo <= X <= hi)`` for ``X ~ N(mean, sd^2)``.

    Args:
        mean: Mean.
        sd: Positive standard deviation.
        lo: Lower limit.
        hi: Upper limit.

    Returns:
        The interval probability.

    References:
        [EQ-MEAS-CONF-001].

    """
    return max(_STANDARD.cdf((hi - mean) / sd) - _STANDARD.cdf((lo - mean) / sd), 0.0)


@_equation("EQ-MEAS-CONF-023")
def _loss(p_all: float, spec: VectorSpec) -> tuple[str, float]:
    """Return the Bayes action and loss for a joint conformance probability.

    Args:
        p_all: ``P(all components conform)``.
        spec: Losses.

    Returns:
        ``("accept", c_A (1 - p))`` or ``("reject", c_R p)``, whichever is
        smaller; a tie accepts.

    References:
        [EQ-MEAS-CONF-023].

    """
    accept = spec.false_accept_loss * (1.0 - p_all)
    reject = spec.false_reject_loss * p_all
    return ("accept", accept) if accept <= reject else ("reject", reject)


@dataclass(frozen=True)
class VectorDecision:
    """The Bayes decision for a vector at independent normal posteriors.

    Args:
        action: ``"accept"`` or ``"reject"``.
        expected_loss: Posterior expected loss of that action.
        conformance_probability: ``P(all components conform)``.

    References:
        [EQ-MEAS-CONF-023].

    """

    action: str
    expected_loss: float
    conformance_probability: float


@_equation("EQ-MEAS-CONF-023")
def _check_vector(
    means: Sequence[float], sds: Sequence[float], spec: VectorSpec
) -> None:
    """Check sizes and positivity of posterior means and standard deviations.

    Args:
        means: Posterior means.
        sds: Posterior standard deviations.
        spec: Specification.

    Raises:
        ValueError: If a size is wrong or a standard deviation not positive.

    References:
        [EQ-MEAS-CONF-023]. No mathematical equation is evaluated.

    """
    if len(means) != spec.size or len(sds) != spec.size:
        raise ValueError("means and sds must have one value per component")
    for m in means:
        require_finite_real(m, name="mean")
    if min(require_finite_real(s, name="sd") for s in sds) <= 0.0:
        raise ValueError("the standard deviations must be positive")


@_equation("EQ-MEAS-CONF-013")
@_equation("EQ-MEAS-CONF-023")
@_scientific_method(
    "uncertis.vector_decision", operation="engineering.risk.conformity_decision"
)
def vector_decision(
    means: Sequence[float], sds: Sequence[float], spec: VectorSpec
) -> VectorDecision:
    """Return the accept or reject action for independent normal posteriors.

    The vector conforms with probability ``prod_i p_i``,
    ``p_i = Phi((U_i - m_i) / s_i) - Phi((L_i - m_i) / s_i)``; accepting costs
    ``c_A (1 - P)`` and rejecting ``c_R P`` [EQ-MEAS-CONF-023].

    Args:
        means: Posterior mean of each component.
        sds: Positive posterior standard deviations.
        spec: Limits and losses.

    Returns:
        The action, its expected loss and ``P(all conform)``.

    Raises:
        ValueError: If a size is wrong or a standard deviation is not
            positive.

    References:
        [EQ-MEAS-CONF-023], [EQ-MEAS-CONF-013].

    """
    _check_vector(means, sds, spec)
    p_all = math.prod(
        _band(means[i], sds[i], spec.lower[i], spec.upper[i]) for i in range(spec.size)
    )
    action, loss = _loss(p_all, spec)
    return VectorDecision(action, loss, p_all)


@_equation("EQ-MEAS-CONF-023")
def _accept_half_width(
    sd_after: float, lo: float, hi: float, level: float
) -> float | None:
    """Return ``h`` with ``p(centre + h; sd_after) = level``.

    The conformance probability of a component is largest at the centre of
    its interval and falls symmetrically with the distance of the mean from
    it.

    Args:
        sd_after: Positive posterior standard deviation.
        lo: Lower limit.
        hi: Upper limit.
        level: Conformance probability to match.

    Returns:
        The half-width of the set of means with at least that conformance
        probability, or ``None`` when even the centre is below ``level``.

    References:
        [EQ-MEAS-CONF-023].

    """
    centre = 0.5 * (lo + hi)
    if _band(centre, sd_after, lo, hi) < level:
        return None
    if level <= 0.0:
        return math.inf

    def gap(h: float) -> float:
        """Return the conformance probability at ``centre + h`` minus level.

        References:
            [EQ-MEAS-CONF-023].

        """
        return _band(centre + h, sd_after, lo, hi) - level

    if gap(0.0) <= 0.0:
        return 0.0
    reach = 0.5 * (hi - lo) + 12.0 * sd_after
    return brent_root(gap, 0.0, reach, tolerance=1e-14).root


@_equation("EQ-MEAS-CONF-023")
def _single_after_loss(
    mean: float,
    sd_now: float,
    sd_after: float,
    lo: float,
    hi: float,
    other: float,
    spec: VectorSpec,
) -> float:
    """Return the expected Bayes loss after one more reading of one component.

    The component has posterior ``N(mean, sd_now^2)`` and ``other`` is the
    product of the conformance probabilities of the remaining components. A
    reading moves its posterior mean to ``m' ~ N(mean, tau^2)`` with
    ``tau^2 = sd_now^2 - sd_after^2``; the vector is accepted exactly when
    ``other p(m') >= c_A / (c_A + c_R)``, a centred interval ``I`` of ``m'``.
    The expected loss is ``c_A (P(m' in I) - other E[p; I]) +
    c_R other (E p - E[p; I])`` with ``E[p; I]`` a difference of bivariate
    normal probabilities of correlation ``tau / sd_now`` [EQ-MEAS-CONF-023].

    Args:
        mean: Current posterior mean of the component.
        sd_now: Current posterior standard deviation.
        sd_after: Posterior standard deviation after the reading.
        lo: Lower limit of the component.
        hi: Upper limit of the component.
        other: Product of the other components' conformance probabilities.
        spec: Losses.

    Returns:
        The expected loss over the new posterior mean.

    References:
        [EQ-MEAS-CONF-023].

    """
    pc_now = _band(mean, sd_now, lo, hi)
    if sd_after >= sd_now:
        return _loss(other * pc_now, spec)[1]
    ca, cr = spec.false_accept_loss, spec.false_reject_loss
    if other <= 0.0:
        return 0.0
    half = _accept_half_width(sd_after, lo, hi, spec.threshold / other)
    if half is None:
        return cr * other * pc_now
    tau = math.sqrt(sd_now * sd_now - sd_after * sd_after)
    rho = tau / sd_now
    centre = 0.5 * (lo + hi)
    za, zb = (centre - half - mean) / tau, (centre + half - mean) / tau
    z_up, z_lo = (hi - mean) / sd_now, (lo - mean) / sd_now

    def accepted_part(z: float) -> float:
        """Return ``P(q <= mean + z sd_now, m' in I)``.

        References:
            [EQ-MEAS-CONF-023].

        """
        return bivariate_normal_cdf(
            z, zb, rho, relative_tail=False
        ) - bivariate_normal_cdf(z, za, rho, relative_tail=False)

    pc_i = accepted_part(z_up) - accepted_part(z_lo)
    p_i = _STANDARD.cdf(zb) - _STANDARD.cdf(za)
    return ca * (p_i - other * pc_i) + cr * other * (pc_now - pc_i)


@_equation("EQ-MEAS-CONF-023")
def _pair_after_loss(
    comps: Sequence[tuple[float, float, float, float, float]],
    other: float,
    spec: VectorSpec,
    order: int,
) -> float:
    """Return the expected loss after one more reading of two components.

    Condition on the new mean ``m_a'`` of the first component: the second is
    then the closed form of :func:`_single_after_loss` with
    ``other * p_a(m_a')``. The outer integral over ``m_a'`` is split where
    the second reading stops being able to change the decision, and each
    piece uses a Gauss-Legendre rule [EQ-MEAS-CONF-023].

    Args:
        comps: ``(mean, sd_now, sd_after, lo, hi)`` of the two components.
        other: Product of the conformance probabilities of the remaining
            components.
        spec: Losses.
        order: Gauss-Legendre nodes per piece.

    Returns:
        The expected loss over both new posterior means.

    References:
        [EQ-MEAS-CONF-023].

    """
    (ma, sa, sa2, loa, hia), (mb, sb, sb2, lob, hib) = comps
    ta = math.sqrt(max(sa * sa - sa2 * sa2, 0.0))
    if ta == 0.0:
        return _single_after_loss(
            mb, sb, sb2, lob, hib, other * _band(ma, sa, loa, hia), spec
        )
    centre = 0.5 * (loa + hia)
    pmax_b = _band(0.5 * (lob + hib), sb2, lob, hib)
    cuts = [ma]
    if other > 0.0:
        h = _accept_half_width(sa2, loa, hia, spec.threshold / (other * pmax_b))
        if h is not None and math.isfinite(h):
            cuts.extend((centre - h, centre + h))
    lo_w, hi_w = ma - 9.0 * ta, ma + 9.0 * ta
    edges = [lo_w, *sorted(c for c in set(cuts) if lo_w < c < hi_w), hi_w]
    nodes, weights = _legendre_rule(order)

    def inner(m_new: float) -> float:
        """Return the density of ``m_a'`` times the loss given ``m_a'``.

        References:
            [EQ-MEAS-CONF-023].

        """
        dens = _STANDARD.pdf((m_new - ma) / ta) / ta
        p_a = _band(m_new, sa2, loa, hia)
        return dens * _single_after_loss(mb, sb, sb2, lob, hib, other * p_a, spec)

    total = 0.0
    for x, y in zip(edges[:-1], edges[1:], strict=True):
        half, mid = 0.5 * (y - x), 0.5 * (y + x)
        total += half * sum(
            w * inner(mid + half * t) for t, w in zip(nodes, weights, strict=True)
        )
    return total


@dataclass(frozen=True)
class VectorRetestChoice:
    """The best second reading for a given first-stage state.

    Args:
        components: Indices of the components to read again, empty when no
            retest pays.
        gain: Reduction in total expected cost, ``0`` when nothing is bought.
        loss_now: Expected loss of deciding now.
        total_cost_after: Expected loss plus retest cost of the best choice.

    References:
        [EQ-MEAS-CONF-023].

    """

    components: tuple[int, ...]
    gain: float
    loss_now: float
    total_cost_after: float


@_equation("EQ-MEAS-CONF-023")
def _subset_after_loss(
    means: Sequence[float],
    sds: Sequence[float],
    afters: Sequence[float],
    spec: VectorSpec,
    subset: tuple[int, ...],
    inner_order: int,
) -> float:
    """Return the expected loss after reading the components of ``subset``.

    Args:
        means: Posterior means.
        sds: Posterior standard deviations.
        afters: Posterior standard deviations after a second reading of
            each component.
        spec: Limits and losses.
        subset: One or two component indices.
        inner_order: Nodes per piece of the nested rule.

    Returns:
        The expected loss.

    Raises:
        ValueError: If the subset has more than two components.

    References:
        [EQ-MEAS-CONF-023].

    """
    rest = [i for i in range(spec.size) if i not in subset]
    other = math.prod(
        _band(means[i], sds[i], spec.lower[i], spec.upper[i]) for i in rest
    )
    comps = [
        (means[i], sds[i], afters[i], spec.lower[i], spec.upper[i]) for i in subset
    ]
    if len(subset) == 1:
        return _single_after_loss(*comps[0], other, spec)
    if len(subset) == 2:
        return _pair_after_loss(comps, other, spec, inner_order)
    raise ValueError("at most two components can be read again together")


@_equation("EQ-MEAS-CONF-023")
def _best_choice(
    means: Sequence[float],
    sds: Sequence[float],
    afters: Sequence[float],
    spec: VectorSpec,
    max_components: int,
    inner_order: int,
) -> VectorRetestChoice:
    """Return the cheapest of deciding now and every allowed second reading.

    Args:
        means: Posterior means.
        sds: Posterior standard deviations.
        afters: Posterior standard deviations after a second reading.
        spec: Limits and losses.
        max_components: Largest number of components read again, 1 or 2.
        inner_order: Nodes per piece of the nested rule.

    Returns:
        The best choice; ties keep the decision without a retest.

    References:
        [EQ-MEAS-CONF-023].

    """
    p_all = math.prod(
        _band(means[i], sds[i], spec.lower[i], spec.upper[i]) for i in range(spec.size)
    )
    now = _loss(p_all, spec)[1]
    best: tuple[int, ...] = ()
    best_total = now
    for size in range(1, min(max_components, spec.size) + 1):
        if size * spec.retest_cost >= best_total:
            break
        for subset in combinations(range(spec.size), size):
            total = size * spec.retest_cost + _subset_after_loss(
                means, sds, afters, spec, subset, inner_order
            )
            if total < best_total - 1e-15:
                best, best_total = subset, total
    return VectorRetestChoice(best, now - best_total, now, best_total)


@_equation("EQ-MEAS-CONF-023")
@_scientific_method(
    "uncertis.vector_best_retest", operation="engineering.risk.retest_decision"
)
def vector_best_retest(
    means: Sequence[float],
    sds: Sequence[float],
    retest_noise_sds: Sequence[float],
    spec: VectorSpec,
    *,
    max_components: int = 2,
    inner_order: int = 16,
) -> VectorRetestChoice:
    """Return the components whose second reading lowers the cost most.

    Every subset of at most ``max_components`` components is valued by its
    exact expected loss plus ``retest_cost`` per reading; the cheapest
    subset is chosen if it beats deciding now [EQ-MEAS-CONF-023]. The
    components worth reading are those near a limit and with a large
    reduction of their posterior spread.

    Args:
        means: Posterior mean of each component after the first reading.
        sds: Positive posterior standard deviations.
        retest_noise_sds: Positive noise standard deviation of a second
            reading of each component. Any positive value is admitted: a
            noise far below the posterior spread gains what a perfect
            reading would, one far above it gains nothing.
        spec: Limits, losses and the cost per extra reading.
        max_components: 1 or 2, the largest subset read together.
        inner_order: Gauss-Legendre nodes per piece of the nested rule used
            for two components.

    Returns:
        The best subset, its gain and the expected losses.

    Raises:
        ValueError: If a size is wrong, a standard deviation is not positive
            or ``max_components`` is outside ``{1, 2}``.

    References:
        [EQ-MEAS-CONF-023].

    """
    integer_at_least(inner_order, "inner_order", 0)
    _check_vector(means, sds, spec)
    if max_components not in (1, 2):
        raise ValueError("max_components must be 1 or 2")
    if any(not 0.0 < v < math.inf for v in retest_noise_sds):
        raise ValueError("retest_noise_sds must be positive, one per component")
    if len(retest_noise_sds) != spec.size or min(retest_noise_sds) <= 0.0:
        raise ValueError("retest_noise_sds must be positive, one per component")
    afters = [_after_sd(sds[i], retest_noise_sds[i]) for i in range(spec.size)]
    return _best_choice(means, sds, afters, spec, max_components, inner_order)


@_equation("EQ-MEAS-CONF-023")
@_scientific_method(
    "uncertis.vector_retest_gain", operation="engineering.risk.retest_decision"
)
def vector_retest_gain(
    means: Sequence[float],
    sds: Sequence[float],
    retest_noise_sds: Sequence[float],
    spec: VectorSpec,
    components: Sequence[int],
    *,
    inner_order: int = 16,
) -> float:
    """Return the gain of reading a given set of components again.

    ``gain = loss_now - (E loss after + retest_cost * number of readings)``
    [EQ-MEAS-CONF-023].

    Args:
        means: Posterior means after the first reading.
        sds: Positive posterior standard deviations.
        retest_noise_sds: Positive noise standard deviation of a second
            reading of each component.
        spec: Limits, losses and the cost per extra reading.
        components: One or two distinct component indices.
        inner_order: Nodes per piece of the nested rule for two components.

    Returns:
        The expected reduction in total cost; positive when buying pays.

    Raises:
        ValueError: If the sizes are wrong or the indices are invalid.

    References:
        [EQ-MEAS-CONF-023].

    """
    integer_at_least(inner_order, "inner_order", 0)
    _check_vector(means, sds, spec)
    subset = tuple(sorted(set(components)))
    if (
        not subset
        or len(subset) != len(tuple(components))
        or subset[0] < 0
        or subset[-1] >= spec.size
    ):
        raise ValueError("components must be distinct valid indices")
    if any(not 0.0 < v < math.inf for v in retest_noise_sds):
        raise ValueError("retest_noise_sds must be positive, one per component")
    if len(retest_noise_sds) != spec.size or min(retest_noise_sds) <= 0.0:
        raise ValueError("retest_noise_sds must be positive, one per component")
    afters = [_after_sd(sds[i], retest_noise_sds[i]) for i in range(spec.size)]
    now = vector_decision(means, sds, spec).expected_loss
    after = _subset_after_loss(means, sds, afters, spec, subset, inner_order)
    return now - after - spec.retest_cost * len(subset)


@dataclass(frozen=True)
class VectorRetestValue:
    """Expected cost of deciding after one reading and with an optional retest.

    Args:
        expected_cost_one_reading: Expected loss of deciding after one
            reading of every component.
        expected_cost_optional_retest: Expected loss plus retest cost when a
            second reading is bought wherever it pays.
        value_of_option: The difference, never negative.
        probability_retest: Probability that at least one component is read
            again.
        expected_readings_bought: Expected number of extra readings.
        retest_probability_by_component: Probability that each component is
            among those read again.
        first_posterior_sds: Posterior standard deviation of each component
            after one reading.
        second_posterior_sds: The same after a second reading.

    References:
        [EQ-MEAS-CONF-023].

    """

    expected_cost_one_reading: float
    expected_cost_optional_retest: float
    value_of_option: float
    probability_retest: float
    expected_readings_bought: float
    retest_probability_by_component: tuple[float, ...]
    first_posterior_sds: tuple[float, ...]
    second_posterior_sds: tuple[float, ...]


@_equation("EQ-MEAS-CONF-023")
@_source("REF-RAIFFA-SCHLAIFER-1961", where=None, relation="background")
@_scientific_method(
    "uncertis.vector_retest_value", operation="engineering.risk.retest_value"
)
def vector_retest_value(
    prior_means: Sequence[float],
    prior_sds: Sequence[float],
    first_noise_sds: Sequence[float],
    retest_noise_sds: Sequence[float],
    spec: VectorSpec,
    *,
    order: int = 8,
    max_components: int = 2,
    inner_order: int = 12,
) -> VectorRetestValue:
    """Value an optional second reading of some components of a vector.

    Component ``i`` has the independent prior ``N(mu_i, sigma_i^2)``. One
    reading of every component is always taken; the posterior means are then
    independent ``N(mu_i, sigma_i^2 - s_i^2)`` and the better of accept,
    reject and every allowed second reading is chosen by exact expected
    loss (:func:`vector_best_retest`). The expected cost over the first
    readings is a tensor Gauss-Legendre rule with ``order`` nodes on each of
    six panels per component [EQ-MEAS-CONF-023]. The decision surface has
    kinks, so the rule converges algebraically; raise ``order`` to check.

    Args:
        prior_means: Prior means.
        prior_sds: Positive prior standard deviations.
        first_noise_sds: Positive noise standard deviation of the first
            reading of each component.
        retest_noise_sds: Positive noise standard deviation of a second
            reading of each component.
        spec: Limits, losses and the cost per extra reading.
        order: Gauss-Legendre nodes per panel and axis, at least 4.
        max_components: 1 or 2, the largest subset read again together.
        inner_order: Nodes per piece of the nested rule for two components.

    Returns:
        The two expected costs, their difference and how often and which
        components are read again.

    Raises:
        ValueError: If a size is wrong, a standard deviation is not positive
            or ``order`` is too small.

    References:
        [EQ-MEAS-CONF-023], [REF-RAIFFA-SCHLAIFER-1961].

    """
    integer_at_least(inner_order, "inner_order", 0)
    k = spec.size
    for seq in (prior_means, prior_sds, first_noise_sds, retest_noise_sds):
        if len(seq) != k:
            raise ValueError("all inputs must have one value per component")
    sizes = (*prior_sds, *first_noise_sds, *retest_noise_sds)
    if any(not 0.0 < v < math.inf for v in sizes):
        raise ValueError("the standard deviations must be positive")
    for v in prior_means:
        require_finite_real(v, name="prior mean")
    if order < 4 or max_components not in (1, 2):
        raise ValueError("order must be at least 4 and max_components 1 or 2")
    firsts = [_after_sd(prior_sds[i], first_noise_sds[i]) for i in range(k)]
    seconds = [_after_sd(firsts[i], retest_noise_sds[i]) for i in range(k)]
    spreads = [math.sqrt(prior_sds[i] ** 2 - firsts[i] ** 2) for i in range(k)]
    nodes, weights = _legendre_rule(order)
    edges = (-8.0, -4.0, -2.0, 0.0, 2.0, 4.0, 8.0)
    axes: list[list[tuple[float, float]]] = []
    for i in range(k):
        points: list[tuple[float, float]] = []
        for a, b in zip(edges[:-1], edges[1:], strict=True):
            half, mid = 0.5 * (b - a), 0.5 * (b + a)
            for t, w in zip(nodes, weights, strict=True):
                z = mid + half * t
                points.append(
                    (prior_means[i] + spreads[i] * z, w * half * _STANDARD.pdf(z))
                )
        axes.append(points)
    # one reading: the last component is integrated in closed form
    last = k - 1
    one = 0.0
    for combo in product(*axes[:last]):
        w = math.prod(c[1] for c in combo)
        other = math.prod(
            _band(combo[i][0], firsts[i], spec.lower[i], spec.upper[i])
            for i in range(last)
        )
        one += w * _single_after_loss(
            prior_means[last],
            prior_sds[last],
            firsts[last],
            spec.lower[last],
            spec.upper[last],
            other,
            spec,
        )
    value = 0.0
    p_any = 0.0
    readings = 0.0
    by_component = [0.0] * k
    for combo in product(*axes):
        w = math.prod(c[1] for c in combo)
        means = [c[0] for c in combo]
        choice = _best_choice(means, firsts, seconds, spec, max_components, inner_order)
        value += w * choice.gain
        if choice.components:
            p_any += w
            readings += w * len(choice.components)
            for i in choice.components:
                by_component[i] += w
    return VectorRetestValue(
        one,
        one - value,
        value,
        p_any,
        readings,
        tuple(by_component),
        tuple(firsts),
        tuple(seconds),
    )


# ------------------------------------------------ sequential stopping rule


@dataclass(frozen=True)
class LookaheadDecision:
    """The one-step look-ahead decision at a posterior.

    Args:
        action: ``"continue"``, ``"accept"`` or ``"reject"``.
        gain: Reduction in expected total cost from one more reading.
        stop_loss: Expected loss of the better of accept and reject.
        stop_action: The better of ``"accept"`` and ``"reject"``.

    References:
        [EQ-MEAS-CONF-024].

    """

    action: str
    gain: float
    stop_loss: float
    stop_action: str


@_equation("EQ-MEAS-CONF-013")
@_equation("EQ-MEAS-CONF-024")
@_scientific_method(
    "uncertis.lookahead_decision", operation="engineering.risk.one_step_retest_decision"
)
def lookahead_decision(
    posterior_mean: float,
    posterior_sd: float,
    noise_sd: float,
    spec: TwoSidedSpec,
) -> LookaheadDecision:
    """Return whether one more reading pays for a scalar conformity decision.

    The rule continues exactly when
    ``gain = loss_now - (E loss after one reading + cost) > 0``, the exact
    gain of :func:`two_sided_retest_gain` [EQ-MEAS-CONF-024]. It is myopic:
    it ignores that several readings together can pay when one alone does not.

    Args:
        posterior_mean: Current posterior mean of the measurand.
        posterior_sd: Positive posterior standard deviation.
        noise_sd: Positive noise standard deviation of one more reading.
        spec: Limits, losses and the cost of one reading.

    Returns:
        The action and the quantities behind it.

    Raises:
        ValueError: If a standard deviation is not positive.

    References:
        [EQ-MEAS-CONF-024], [EQ-MEAS-CONF-013].

    """
    gain = two_sided_retest_gain(posterior_mean, posterior_sd, noise_sd, spec)
    p_c = _band(posterior_mean, posterior_sd, spec.lower, spec.upper)
    accept = spec.false_accept_loss * (1.0 - p_c)
    reject = spec.false_reject_loss * p_c
    stop_action, stop_loss = (
        ("accept", accept) if accept <= reject else ("reject", reject)
    )
    action = "continue" if gain > 0.0 else stop_action
    return LookaheadDecision(action, gain, stop_loss, stop_action)


@dataclass(frozen=True)
class SequentialConformityPlan:
    """Optimal and look-ahead costs of a sequential scalar decision.

    Args:
        optimal_cost: Expected total cost of the optimal stopping policy.
        lookahead_cost: Expected total cost of the one-step look-ahead rule.
        no_reading_cost: Expected loss of deciding with no reading.
        optimal_readings: Expected number of readings of the optimal policy.
        lookahead_readings: Expected number of readings of the look-ahead
            rule.
        max_readings: Largest number of readings allowed.
        posterior_sds: Posterior standard deviation after ``0, 1, ...``
            readings.
        grid: The grid of posterior means.
        optimal_continue: For each stage ``0 .. max_readings - 1`` the flags
            of the grid points where the optimal policy reads again.
        lookahead_continue: The same for the look-ahead rule.

    References:
        [EQ-MEAS-CONF-024].

    """

    optimal_cost: float
    lookahead_cost: float
    no_reading_cost: float
    optimal_readings: float
    lookahead_readings: float
    max_readings: int
    posterior_sds: tuple[float, ...]
    grid: tuple[float, ...]
    optimal_continue: tuple[tuple[bool, ...], ...]
    lookahead_continue: tuple[tuple[bool, ...], ...]


@_equation("EQ-MEAS-CONF-024")
@_equation("EQ-MEAS-VOI-009")
@_scientific_method(
    "uncertis.sequential_conformity_plan",
    operation="engineering.risk.sequential_retest_plan",
)
def sequential_conformity_plan(
    prior_mean: float,
    prior_sd: float,
    noise_sd: float,
    spec: TwoSidedSpec,
    max_readings: int,
    *,
    grid_points: int = 401,
) -> SequentialConformityPlan:
    """Compare the look-ahead rule with exhaustive backward induction.

    The state after ``n`` readings is the posterior mean ``m``, whose
    posterior standard deviation ``s_n`` depends only on ``n``. The next mean
    is ``N(m, s_n^2 - s_{n+1}^2)``; it is moved onto a uniform grid of
    ``grid_points`` means by exact cell probabilities, the end cells taking
    the tails, so the chain is a finite Markov chain. With ``l_n(m)`` the
    loss of the better of accept and reject at stage ``n`` and ``c`` the
    cost of a reading, backward induction gives
    ``V_N = l_N`` and ``V_n(m) = min(l_n(m), c + E V_{n+1})``. The look-ahead
    rule reads again at ``(n, m)`` exactly when
    ``l_n(m) > c + E l_{n+1}`` and its cost ``W`` is evaluated on the same
    chain, so ``V <= W`` holds exactly and the two agree when
    ``max_readings = 1`` [EQ-MEAS-CONF-024].

    Args:
        prior_mean: Prior mean of the measurand.
        prior_sd: Positive prior standard deviation.
        noise_sd: Positive noise standard deviation of every reading.
        spec: Limits, losses and the cost of one reading.
        max_readings: Largest number of readings, at least 1.
        grid_points: Number of grid points, at least 51.

    Returns:
        The optimal and look-ahead expected costs and readings, the
        continuation regions and the grid.

    Raises:
        ValueError: If a standard deviation is not positive, ``max_readings``
            is below 1 or the grid is too small.

    References:
        [EQ-MEAS-CONF-024], [EQ-MEAS-VOI-009].

    """
    mu = require_finite_real(prior_mean, name="prior_mean")
    s0 = require_finite_real(prior_sd, name="prior_sd")
    sn = require_finite_real(noise_sd, name="noise_sd")
    if s0 <= 0.0 or sn <= 0.0:
        raise ValueError("prior_sd and noise_sd must be positive")
    if max_readings < 1 or grid_points < 51:
        raise ValueError("max_readings must be at least 1 and grid_points 51")
    big_n = max_readings
    sds = [s0]
    for _ in range(big_n):
        sds.append(_after_sd(sds[-1], sn))
    span = 8.0 * math.sqrt(s0 * s0 - sds[-1] * sds[-1])
    size = grid_points
    step = 2.0 * span / (size - 1)
    xs = [mu - span + j * step for j in range(size)]
    c = spec.retest_cost
    ca, cr = spec.false_accept_loss, spec.false_reject_loss

    def stop_loss(m: float, n: int) -> float:
        """Return the loss of the better of accept and reject at ``(n, m)``.

        References:
            [EQ-MEAS-CONF-024].

        """
        p = _band(m, sds[n], spec.lower, spec.upper)
        return min(ca * (1.0 - p), cr * p)

    def row(m: float, n: int) -> tuple[int, list[float]]:
        """Return the first grid index and cell probabilities of ``m'``.

        References:
            [EQ-MEAS-CONF-024].

        """
        tau = math.sqrt(sds[n] ** 2 - sds[n + 1] ** 2)
        centre = round((m - xs[0]) / step)
        reach = int(math.ceil(9.0 * tau / step)) + 1
        first, last = max(0, centre - reach), min(size - 1, centre + reach)
        edges = [
            _STANDARD.cdf((xs[j] + 0.5 * step - m) / tau) for j in range(first, last)
        ]
        cum = [0.0, *edges, 1.0]
        return first, [cum[i + 1] - cum[i] for i in range(len(cum) - 1)]

    rows = [[row(x, n) for x in xs] for n in range(big_n)]
    stops = [[stop_loss(x, n) for x in xs] for n in range(big_n + 1)]

    def expect(values: list[float], n: int, j: int) -> float:
        """Return ``E[values(m')]`` for a transition from node ``j`` at ``n``.

        References:
            [EQ-MEAS-CONF-024].

        """
        first, probs = rows[n][j]
        return sum(p * values[first + i] for i, p in enumerate(probs))

    v_by = [list(stops[big_n])]
    w_by = [list(stops[big_n])]
    ro_by = [[0.0] * size]
    rl_by = [[0.0] * size]
    opt_flags: list[tuple[bool, ...]] = [()] * big_n
    look_flags: list[tuple[bool, ...]] = [()] * big_n
    for n in reversed(range(big_n)):
        v_now, w_now = [0.0] * size, [0.0] * size
        r_opt, r_look = [0.0] * size, [0.0] * size
        flags_opt: list[bool] = []
        flags_look: list[bool] = []
        for j in range(size):
            stop = stops[n][j]
            go = c + expect(v_by[-1], n, j)
            cont_opt = go < stop
            v_now[j] = go if cont_opt else stop
            r_opt[j] = 1.0 + expect(ro_by[-1], n, j) if cont_opt else 0.0
            flags_opt.append(cont_opt)
            ahead = c + expect(stops[n + 1], n, j)
            cont_look = ahead < stop
            w_now[j] = c + expect(w_by[-1], n, j) if cont_look else stop
            r_look[j] = 1.0 + expect(rl_by[-1], n, j) if cont_look else 0.0
            flags_look.append(cont_look)
        opt_flags[n], look_flags[n] = tuple(flags_opt), tuple(flags_look)
        v_by.append(v_now)
        w_by.append(w_now)
        ro_by.append(r_opt)
        rl_by.append(r_look)
    # the start state is the exact prior mean, not a grid node; stage 1 of
    # the recursion is the second-last array computed (the last one is stage 0)
    v1, w1, ro1, rl1 = v_by[-2], w_by[-2], ro_by[-2], rl_by[-2]
    first, probs = row(mu, 0)

    def over_row(values: list[float]) -> float:
        """Return ``E[values(m_1)]`` from the exact prior mean.

        References:
            [EQ-MEAS-CONF-024].

        """
        return sum(p * values[first + i] for i, p in enumerate(probs))

    stop0 = stop_loss(mu, 0)
    go_opt = c + over_row(v1)
    opt_go = go_opt < stop0
    look_go = c + over_row(stops[1]) < stop0
    return SequentialConformityPlan(
        go_opt if opt_go else stop0,
        c + over_row(w1) if look_go else stop0,
        stop0,
        1.0 + over_row(ro1) if opt_go else 0.0,
        1.0 + over_row(rl1) if look_go else 0.0,
        big_n,
        tuple(sds),
        tuple(xs),
        tuple(opt_flags),
        tuple(look_flags),
    )
