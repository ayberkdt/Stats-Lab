"""Bayesian Type A evaluation of a series of independent indications.

The GUM evaluates the mean of ``n`` indications with ``s / sqrt(n)``. JCGM 101
clause 6.4.9 assigns the same information a scaled and shifted ``t`` law with
``n - 1`` degrees of freedom, whose standard deviation is larger by
``sqrt((n - 1) / (n - 3))`` and does not exist for ``n <= 3``. This module
makes the Bayesian reading explicit:

* the posterior of the mean under the reference prior
  ``p(mu, sigma) ~ 1 / sigma`` [EQ-MEAS-GUM-020];
* the conjugate normal-inverse-gamma update with an informative prior, which
  contains the reference posterior as the limit ``kappa = 0``, ``alpha = -1/2``,
  ``beta = 0`` [EQ-MEAS-GUM-021];
* the comparison of the two standard uncertainties for small ``n``
  [EQ-MEAS-GUM-022].

Every result names the evaluation it uses, and a variance that does not exist
is reported as ``None`` or refused, never returned as a number.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real, require_probability
from uncertis.stats.distributions import StudentT

__all__ = [
    "BayesianTypeA",
    "MeanPosterior",
    "NormalInverseGamma",
    "TypeAComparisonRow",
    "bayesian_standard_uncertainty",
    "bayesian_type_a",
    "credible_interval",
    "mean_posterior",
    "normal_inverse_gamma_prior",
    "normal_inverse_gamma_update",
    "reference_prior",
    "type_a_comparison_table",
]

_REFERENCE_NAME = "reference prior p(mu, sigma) ~ 1/sigma"
_INFORMATIVE_NAME = "normal-inverse-gamma conjugate prior"


@dataclass(frozen=True)
class NormalInverseGamma:
    """Normal-inverse-gamma law for a mean and a variance.

    ``mu | sigma^2 ~ N(mean, sigma^2 / kappa)`` and
    ``sigma^2 ~ InvGamma(alpha, beta)`` (shape ``alpha``, scale ``beta``).

    Args:
        mean: Location of the mean.
        kappa: Non-negative prior weight of the location, in readings.
        alpha: Shape, at least ``-1/2``.
        beta: Non-negative scale.

    References:
        [EQ-MEAS-GUM-021], [REF-JCGM-101-2008, Section 6.4.9].

    """

    mean: float
    kappa: float
    alpha: float
    beta: float

    @_equation("EQ-MEAS-GUM-021")
    def __post_init__(self) -> None:
        """Validate the four parameters.

        Raises:
            ValueError: If a parameter is non-finite or out of range.

        References:
            [EQ-MEAS-GUM-021].

        """
        require_finite_real(self.mean, name="mean")
        if require_finite_real(self.kappa, name="kappa") < 0.0:
            raise ValueError("kappa must be non-negative")
        if require_finite_real(self.alpha, name="alpha") < -0.5:
            raise ValueError("alpha must be at least -1/2")
        if require_finite_real(self.beta, name="beta") < 0.0:
            raise ValueError("beta must be non-negative")

    @property
    @_equation("EQ-MEAS-GUM-021")
    def proper(self) -> bool:
        """Whether the law is a probability distribution.

        Returns:
            ``True`` when ``kappa``, ``alpha`` and ``beta`` are all positive.

        References:
            [EQ-MEAS-GUM-021].

        """
        return self.kappa > 0.0 and self.alpha > 0.0 and self.beta > 0.0


@dataclass(frozen=True)
class MeanPosterior:
    """Marginal posterior of the mean: ``t`` with location, scale, dof.

    Args:
        location: Location (the best estimate).
        scale: Scale of the ``t`` law, ``sqrt(beta / (alpha kappa))``.
        dof: Degrees of freedom ``2 alpha``.
        standard_deviation: ``scale sqrt(dof / (dof - 2))``; ``None`` when
            ``dof <= 2`` and the variance does not exist.

    References:
        [EQ-MEAS-GUM-020], [EQ-MEAS-GUM-021].

    """

    location: float
    scale: float
    dof: float
    standard_deviation: float | None

    @_equation("EQ-MEAS-GUM-021")
    def law(self) -> StudentT:
        """Return the posterior as a Student-t distribution.

        Returns:
            ``StudentT(dof, location, scale)``.

        References:
            [EQ-MEAS-GUM-021].

        """
        return StudentT(self.dof, self.location, self.scale)


@_equation("EQ-MEAS-GUM-020")
@_source(
    "REF-JCGM-101-2008",
    where="Section 6.4.9.2",
    review="locator_checked",
    relation="background",
    note=(
        "The supplement gives the resulting t distribution. The exact improper prior "
        "density used by this function was not located. Locator read in the archived "
        "open-access copy (www.bipm.org). Earlier locator: Section 6.4.9."
    ),
)
@_scientific_method("uncertis.reference_prior", operation="uq.bayesian.conjugate_prior")
def reference_prior() -> NormalInverseGamma:
    """Return the improper reference prior ``p(mu, sigma) ~ 1 / sigma``.

    It is the limit ``kappa = 0``, ``alpha = -1/2``, ``beta = 0`` of the
    conjugate family; after ``n >= 2`` readings it gives ``t`` with ``n - 1``
    degrees of freedom, scale ``s / sqrt(n)`` and the mean as location.

    Returns:
        The improper limit law (``proper`` is ``False``).

    References:
        [EQ-MEAS-GUM-020], [REF-JCGM-101-2008, Section 6.4.9.2].

    """
    return NormalInverseGamma(0.0, 0.0, -0.5, 0.0)


@_equation("EQ-MEAS-GUM-021")
def normal_inverse_gamma_prior(
    mean: float, weight: float, prior_sd: float, prior_dof: float
) -> NormalInverseGamma:
    """Build an informative prior from a pseudo-sample.

    The prior behaves as ``prior_dof`` degrees of freedom of information about
    the variance with typical standard deviation ``prior_sd``
    (``alpha = prior_dof / 2``, ``beta = prior_dof prior_sd^2 / 2``) and as
    ``weight`` readings about the mean.

    Args:
        mean: Prior location of the mean.
        weight: Positive prior weight of the location, in readings.
        prior_sd: Positive prior standard deviation of one reading.
        prior_dof: Positive prior degrees of freedom of the variance.

    Returns:
        A proper normal-inverse-gamma law.

    Raises:
        ValueError: If a weight, deviation or degrees of freedom is not
            positive.

    References:
        [EQ-MEAS-GUM-021].

    """
    for name, value in (
        ("weight", weight),
        ("prior_sd", prior_sd),
        ("prior_dof", prior_dof),
    ):
        if require_finite_real(value, name=name) <= 0.0:
            raise ValueError(f"{name} must be positive")
    return NormalInverseGamma(
        mean, weight, prior_dof / 2.0, prior_dof * prior_sd**2 / 2.0
    )


@_equation("EQ-MEAS-GUM-001")
def _summary(readings: Sequence[float]) -> tuple[int, float, float]:
    """Return the count, mean and sum of squared deviations of readings.

    Args:
        readings: At least two finite indications.

    Returns:
        ``(n, mean, S)`` with ``S = sum (x - mean)^2``.

    Raises:
        ValueError: If fewer than two readings are given.

    References:
        [EQ-MEAS-GUM-001]. The sums are those of the Type A evaluation.

    """
    values = [require_finite_real(v, name="reading") for v in readings]
    n = len(values)
    if n < 2:
        raise ValueError("a Type A evaluation needs at least two readings")
    mean = math.fsum(values) / n
    return n, mean, math.fsum((v - mean) ** 2 for v in values)


@_equation("EQ-MEAS-GUM-001")
def _centred_sums(readings: Sequence[float]) -> tuple[int, float, list[float], float]:
    """Return the count, a centre, the deviations from it and their square sum.

    The deviations ``d_i = x_i - c`` from the rounded mean ``c`` are exact for
    readings close to each other, and the sum of squares about the exact mean
    is ``S = sum d_i^2 - (sum d_i)^2 / n``, which removes the error of the
    rounded centre even for readings far from the origin.

    Args:
        readings: At least two finite indications.

    Returns:
        ``(n, c, deviations, S)``.

    Raises:
        ValueError: If fewer than two readings are given.

    References:
        [EQ-MEAS-GUM-001]. The sums are those of the Type A evaluation.

    """
    values = [require_finite_real(v, name="reading") for v in readings]
    n = len(values)
    if n < 2:
        raise ValueError("a Type A evaluation needs at least two readings")
    centre = math.fsum(values) / n
    deviations = [v - centre for v in values]
    total = math.fsum(deviations)
    ss = math.fsum(d * d for d in deviations) - total * total / n
    return n, centre, deviations, max(ss, 0.0)


@_equation("EQ-MEAS-GUM-021")
@_source(
    "REF-JCGM-101-2008",
    where="Section 6.4.9",
    review="pending",
    relation="background",
    note=(
        "Section 6.4.9 does not give the implementation's proper-prior"
        " normal-inverse-gamma update."
    ),
)
@_scientific_method(
    "uncertis.normal_inverse_gamma_update", operation="stats.inference.conjugate_update"
)
def normal_inverse_gamma_update(
    prior: NormalInverseGamma, readings: Sequence[float]
) -> NormalInverseGamma:
    """Update a normal-inverse-gamma law with independent normal readings.

    With ``n`` readings of mean ``xbar`` and ``S = sum (x - xbar)^2``:
    ``kappa' = kappa + n``, ``mean' = (kappa mean + n xbar) / kappa'``,
    ``alpha' = alpha + n / 2`` and
    ``beta' = beta + S / 2 + kappa n (xbar - mean)^2 / (2 kappa')``
    [EQ-MEAS-GUM-021]. The sum of squares and the difference ``xbar - mean`` are
    formed from deviations about one float centre, so readings far from the
    origin keep the full relative accuracy of the posterior scale.

    Args:
        prior: Prior law, possibly the improper reference prior.
        readings: At least two finite indications.

    Returns:
        The posterior law (conjugacy keeps it in the family).

    Raises:
        ValueError: If fewer than two readings are given.

    References:
        [EQ-MEAS-GUM-021], [REF-JCGM-101-2008, Section 6.4.9].

    """
    n, centre, deviations, ss = _centred_sums(readings)
    kappa = prior.kappa + n
    # xbar - prior.mean from exact differences: c - m0 and the small offset.
    offset = math.fsum(deviations) / n
    gap = math.fsum((centre, -prior.mean, offset))
    mean = (prior.kappa * prior.mean + n * math.fsum((centre, offset))) / kappa
    alpha = prior.alpha + 0.5 * n
    beta = prior.beta + 0.5 * ss + 0.5 * prior.kappa * n * gap**2 / kappa
    return NormalInverseGamma(mean, kappa, alpha, beta)


@_equation("EQ-MEAS-GUM-021")
@_source(
    "REF-JCGM-101-2008",
    where="Section 6.4.9",
    review="locator_checked",
    relation="background",
    note=(
        "The repeated-indication t-law was found, but the proper normal-inverse-gamma "
        "prior parameterization used here was not established. Locator read in the "
        "archived open-access copy (www.bipm.org)."
    ),
)
@_scientific_method(
    "uncertis.mean_posterior", operation="stats.inference.posterior_of_mean"
)
def mean_posterior(posterior: NormalInverseGamma) -> MeanPosterior:
    """Return the marginal posterior of the mean of a proper law.

    Args:
        posterior: A proper normal-inverse-gamma law.

    Returns:
        ``t`` with ``2 alpha`` degrees of freedom, location ``mean`` and
        scale ``sqrt(beta / (alpha kappa))``. The standard deviation is
        ``None`` when ``2 alpha <= 2``.

    Raises:
        ValueError: If the law is improper.

    References:
        [EQ-MEAS-GUM-021], [REF-JCGM-101-2008, Section 6.4.9].

    """
    if not posterior.proper:
        raise ValueError("the law is improper; update it with data first")
    dof = 2.0 * posterior.alpha
    scale = math.sqrt(posterior.beta / (posterior.alpha * posterior.kappa))
    sd = scale * math.sqrt(dof / (dof - 2.0)) if dof > 2.0 else None
    return MeanPosterior(posterior.mean, scale, dof, sd)


@_equation("EQ-MEAS-GUM-020")
def _open_probability(probability: float) -> float:
    """Validate a coverage probability strictly between 0 and 1.

    Args:
        probability: Candidate probability.

    Returns:
        The probability as a float.

    Raises:
        ValueError: If it is 0 or 1.

    References:
        [EQ-MEAS-GUM-020]. No mathematical equation is evaluated.

    """
    p = require_probability(probability, name="probability")
    if p in (0.0, 1.0):
        raise ValueError("probability must lie strictly between 0 and 1")
    return p


@_equation("EQ-MEAS-GUM-020")
@_source(
    "REF-JCGM-101-2008",
    where="Sections 5.3.3 and 6.4.9.2-6.4.9.4",
    review="locator_checked",
    relation="background",
    note="Uses symmetric interval quantiles of the assigned Student-t law.",
)
@_scientific_method(
    "uncertis.credible_interval", operation="stats.inference.posterior_interval"
)
def credible_interval(
    posterior: MeanPosterior, probability: float
) -> tuple[float, float]:
    """Return the probabilistically symmetric credible interval of the mean.

    Args:
        posterior: Marginal posterior of the mean.
        probability: Coverage probability in ``(0, 1)``.

    Returns:
        ``(lower, upper)`` with equal posterior tails.

    References:
        [EQ-MEAS-GUM-020], [REF-JCGM-101-2008, Section 6.4.9].

    """
    p = _open_probability(probability)
    law = posterior.law()
    return law.quantile((1.0 - p) / 2.0), law.quantile((1.0 + p) / 2.0)


@dataclass(frozen=True)
class BayesianTypeA:
    """A Bayesian Type A evaluation next to the GUM one.

    Args:
        evaluation: Name of the prior used.
        n: Number of indications.
        mean: Arithmetic mean of the indications.
        u_gum: ``s / sqrt(n)``, the GUM standard uncertainty.
        posterior: Marginal posterior of the mean.
        u_bayes: Posterior standard deviation; ``None`` when it does not
            exist.
        ratio: ``u_bayes / u_gum``; ``None`` when ``u_bayes`` is ``None``.

    References:
        [EQ-MEAS-GUM-020], [EQ-MEAS-GUM-021].

    """

    evaluation: str
    n: int
    mean: float
    u_gum: float
    posterior: MeanPosterior
    u_bayes: float | None
    ratio: float | None


@_equation("EQ-MEAS-GUM-020")
@_equation("EQ-MEAS-GUM-021")
@_source(
    "REF-JCGM-101-2008",
    where="Sections 6.4.9.2-6.4.9.4",
    review="equation_read",
    relation="background",
    note=(
        "Repeated independent normal indications lead to a t-law assigned to "
        "the measurand."
    ),
)
@_scientific_method(
    "uncertis.bayesian_type_a", operation="stats.inference.posterior_of_mean"
)
def bayesian_type_a(
    readings: Sequence[float], prior: NormalInverseGamma | None = None
) -> BayesianTypeA:
    """Evaluate indications with a Bayesian posterior of the mean.

    Args:
        readings: At least two finite indications.
        prior: Informative prior, or ``None`` for the reference prior.

    Returns:
        The evaluation, with the GUM standard uncertainty for comparison.

    Raises:
        ValueError: If fewer than two readings are given.

    References:
        [EQ-MEAS-GUM-020], [EQ-MEAS-GUM-021],
        [REF-JCGM-101-2008, Section 6.4.9].

    """
    n, xbar, ss = _summary(readings)
    u_gum = math.sqrt(ss / (n - 1) / n)
    chosen = reference_prior() if prior is None else prior
    post = mean_posterior(normal_inverse_gamma_update(chosen, readings))
    sd = post.standard_deviation
    ratio = None if sd is None or u_gum == 0.0 else sd / u_gum
    name = _REFERENCE_NAME if prior is None else _INFORMATIVE_NAME
    return BayesianTypeA(name, n, xbar, u_gum, post, sd, ratio)


@_equation("EQ-MEAS-GUM-020")
@_source(
    "REF-JCGM-101-2008",
    where="Section 6.4.9.4",
    review="equation_read",
    relation="background",
    note=(
        "Shows the Student-t variance and why it requires more than two degrees "
        "of freedom."
    ),
)
@_scientific_method(
    "uncertis.bayesian_standard_uncertainty",
    operation="uq.bayesian.standard_uncertainty",
)
def bayesian_standard_uncertainty(
    readings: Sequence[float], prior: NormalInverseGamma | None = None
) -> float:
    """Return the posterior standard deviation or refuse when it is undefined.

    Args:
        readings: At least two finite indications.
        prior: Informative prior, or ``None`` for the reference prior.

    Returns:
        The standard deviation of the posterior of the mean.

    Raises:
        ValueError: If the posterior has two or fewer degrees of freedom, so
            that its variance does not exist (reference prior: ``n <= 3``).

    References:
        [EQ-MEAS-GUM-020], [REF-JCGM-101-2008, Section 6.4.9].

    """
    result = bayesian_type_a(readings, prior)
    if result.u_bayes is None:
        raise ValueError(
            f"the posterior has {result.posterior.dof:g} degrees of freedom; "
            "its variance does not exist"
        )
    return result.u_bayes


@dataclass(frozen=True)
class TypeAComparisonRow:
    """One row of the GUM versus Bayesian Type A comparison.

    Args:
        n: Number of indications.
        dof: ``n - 1``.
        u_gum: ``s / sqrt(n)``.
        u_bayes: ``sqrt((n - 1) / (n - 3)) s / sqrt(n)``; ``None`` for
            ``n <= 3``.
        ratio: ``sqrt((n - 1) / (n - 3))``; ``None`` for ``n <= 3``.
        half_width: Half-width of the credible interval, equal to
            ``t_{(1 + p)/2, n-1} u_gum`` and also the GUM expanded
            uncertainty with that coverage factor.
        coverage_factor: ``half_width / u_bayes``, the factor that multiplies
            the posterior standard deviation to reach the interval;
            ``None`` for ``n <= 3``.

    References:
        [EQ-MEAS-GUM-022].

    """

    n: int
    dof: int
    u_gum: float
    u_bayes: float | None
    ratio: float | None
    half_width: float
    coverage_factor: float | None


@_equation("EQ-MEAS-GUM-022")
@_source(
    "REF-JCGM-100-2008",
    where="Sections 4.2.1-4.2.3, Eqs. (3)-(5)",
    review="equation_read",
    relation="background",
    note=(
        "Supplies the GUM Type A arithmetic mean and standard uncertainty "
        "columns."
    ),
)
@_source(
    "REF-JCGM-101-2008",
    where="Sections 6.4.9.2-6.4.9.4",
    review="locator_checked",
    relation="background",
    note=(
        "Supports the assigned t-law column; the comparison table and GUM "
        "column are local."
    ),
)
@_scientific_method(
    "uncertis.type_a_comparison_table",
    operation="stats.inference.type_a_uncertainty_comparison",
)
def type_a_comparison_table(
    sample_sizes: Sequence[int] = (2, 3, 4, 5, 6, 8, 10, 15, 20, 30),
    *,
    s: float = 1.0,
    probability: float = 0.95,
) -> tuple[TypeAComparisonRow, ...]:
    """Tabulate GUM and reference-prior Bayesian Type A uncertainties.

    The credible interval of the reference posterior and the GUM interval
    ``mean +- t u_gum`` are the same set, so only the standard deviation
    differs, by ``sqrt((n - 1) / (n - 3))``.

    Args:
        sample_sizes: Sample sizes of at least two.
        s: Positive experimental standard deviation of one indication.
        probability: Coverage probability of the interval in ``(0, 1)``.

    Returns:
        One row per sample size.

    Raises:
        ValueError: If a sample size is below two or ``s`` is not positive.

    References:
        [EQ-MEAS-GUM-022], [REF-JCGM-101-2008, Section 6.4.9],
        [REF-JCGM-100-2008].

    """
    if require_finite_real(s, name="s") <= 0.0:
        raise ValueError("s must be positive")
    p = _open_probability(probability)
    rows = []
    for n in sample_sizes:
        if isinstance(n, bool) or not isinstance(n, int) or n < 2:
            raise ValueError("sample sizes must be integers of at least 2")
        u_gum = s / math.sqrt(n)
        half = StudentT(float(n - 1)).quantile((1.0 + p) / 2.0) * u_gum
        if n > 3:
            ratio = math.sqrt((n - 1) / (n - 3))
            u_bayes = ratio * u_gum
            rows.append(
                TypeAComparisonRow(
                    n, n - 1, u_gum, u_bayes, ratio, half, half / u_bayes
                )
            )
        else:
            rows.append(TypeAComparisonRow(n, n - 1, u_gum, None, None, half, None))
    return tuple(rows)
