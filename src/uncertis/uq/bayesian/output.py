"""Bayesian propagation of an output posterior for a linear model.

For a linear measurement model ``Y = c^T X`` whose inputs carry normal-
inverse-gamma posteriors (:mod:`uncertis.uq.bayesian.type_a`) two situations have
a closed form:

* **Common variance.** If the input vector has the joint law
  ``X | s^2 ~ N(m, s^2 V)`` and ``s^2 ~ InvGamma(alpha, beta)``, then the
  output is a Student ``t`` law with ``2 alpha`` degrees of freedom,
  location ``c^T m`` and scale ``sqrt(beta c^T V c / alpha)``
  [EQ-MEAS-GUM-025]. The single-input case is the posterior of the mean of
  :func:`uncertis.uq.bayesian.type_a.mean_posterior`.
* **Independent inputs, each with its own variance.** The output is a linear
  combination of independent ``t`` laws; it is not a ``t`` law. Its mean
  ``sum c_i m_i`` and variance ``sum c_i^2 s_i^2 nu_i / (nu_i - 2)`` follow
  from the components, the variance exists only if every input with a
  nonzero coefficient has more than two degrees of freedom, and its quantiles
  come from seeded draws with a Monte Carlo standard error
  [EQ-MEAS-GUM-026].

A variance that does not exist is returned as ``None``, never as a number.

References:
    [EQ-MEAS-GUM-025], [EQ-MEAS-GUM-026], [EQ-MEAS-GUM-021],
    [REF-JCGM-101-2008].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import (
    RandomStream,
    require_finite_real,
    require_probability,
    resolve_stream,
)
from uncertis.numerics.linalg import cholesky_semidefinite
from uncertis.numerics.linalg.dense import Matrix
from uncertis.uq.bayesian.type_a import MeanPosterior, NormalInverseGamma
from uncertis.uq.gum.monte_carlo import draw_independent

__all__ = [
    "DrawSummary",
    "IndependentTCombination",
    "JointNormalInverseGamma",
    "common_variance_inputs",
    "linear_output_independent",
    "linear_output_posterior",
    "sample_common_variance_output",
    "sample_independent_output",
    "summarize_draws",
]


@dataclass(frozen=True)
class JointNormalInverseGamma:
    """Joint normal-inverse-gamma law of an input vector.

    ``X | s^2 ~ N(mean, s^2 scale)`` and ``s^2 ~ InvGamma(alpha, beta)``.

    Args:
        mean: Location vector ``m``.
        scale: Positive-semidefinite matrix ``V`` (covariance up to ``s^2``).
        alpha: Positive shape.
        beta: Positive scale.

    References:
        [EQ-MEAS-GUM-025], [EQ-MEAS-GUM-021].

    """

    mean: tuple[float, ...]
    scale: Matrix
    alpha: float
    beta: float

    @_equation("EQ-MEAS-GUM-025")
    def __post_init__(self) -> None:
        """Validate the parameters.

        Raises:
            ValueError: If a parameter is non-finite, ``alpha`` or ``beta``
                is not positive, or ``scale`` is not a positive-semidefinite
                matrix of the size of ``mean``.

        References:
            [EQ-MEAS-GUM-025]. No mathematical equation is evaluated.

        """
        for v in self.mean:
            require_finite_real(v, name="mean")
        if require_finite_real(self.alpha, name="alpha") <= 0.0:
            raise ValueError("alpha must be positive")
        if require_finite_real(self.beta, name="beta") <= 0.0:
            raise ValueError("beta must be positive")
        n = len(self.mean)
        if n == 0 or len(self.scale) != n or any(len(r) != n for r in self.scale):
            raise ValueError("scale must be a square matrix matching mean")
        cholesky_semidefinite(tuple(tuple(r) for r in self.scale))


@_equation("EQ-MEAS-GUM-021")
@_equation("EQ-MEAS-GUM-025")
@_scientific_method(
    "uncertis.common_variance_inputs", operation="uq.bayesian.common_variance_joint_law"
)
def common_variance_inputs(
    inputs: Sequence[NormalInverseGamma],
) -> JointNormalInverseGamma:
    """Join normal-inverse-gamma inputs that share one variance parameter.

    Input ``i`` has ``mu_i | s^2 ~ N(m_i, s^2 / kappa_i)``. They are joined
    as independent given ``s^2``, which is a declaration that all inputs are
    scaled by the same ``s^2``; the shapes and scales must therefore be
    equal.

    Args:
        inputs: Proper laws with identical ``alpha`` and ``beta``.

    Returns:
        The joint law with ``V = diag(1 / kappa_i)``.

    Raises:
        ValueError: If a law is improper, no law is given, or the shapes or
            scales differ.

    Equation:
        [EQ-MEAS-GUM-025].

    References:
        [EQ-MEAS-GUM-021].

    """
    if not inputs:
        raise ValueError("at least one input is required")
    first = inputs[0]
    for law in inputs:
        if not law.proper:
            raise ValueError("every input must be a proper law")
        if law.alpha != first.alpha or law.beta != first.beta:
            raise ValueError(
                "inputs share one variance only if alpha and beta are equal"
            )
    n = len(inputs)
    return JointNormalInverseGamma(
        mean=tuple(law.mean for law in inputs),
        scale=tuple(
            tuple(1.0 / inputs[i].kappa if i == j else 0.0 for j in range(n))
            for i in range(n)
        ),
        alpha=first.alpha,
        beta=first.beta,
    )


@_equation("EQ-MEAS-GUM-025")
def _coefficients(coefficients: Sequence[float], size: int) -> tuple[float, ...]:
    """Validate the coefficient vector of a linear model.

    Args:
        coefficients: Finite sensitivities ``c_i``.
        size: Expected length.

    Returns:
        The coefficients as a tuple.

    Raises:
        ValueError: If the length is wrong.

    References:
        [EQ-MEAS-GUM-025]. No mathematical equation is evaluated.

    """
    c = tuple(require_finite_real(v, name="coefficients") for v in coefficients)
    if len(c) != size:
        raise ValueError("coefficients must match the number of inputs")
    return c


@_equation("EQ-MEAS-GUM-021")
@_equation("EQ-MEAS-GUM-025")
@_source(
    "REF-JCGM-101-2008",
    where="Section 6.4.9",
    review="pending",
    relation="background",
    note=(
        "Section 6.4.9 gives a single input t-law, while the"
        " common-variance linear predictive law here has a different"
        " derivation."
    ),
)
@_scientific_method(
    "uncertis.linear_output_posterior", operation="uq.bayesian.linear_combination_law"
)
def linear_output_posterior(
    coefficients: Sequence[float], joint: JointNormalInverseGamma
) -> MeanPosterior:
    """Return the predictive ``t`` law of ``Y = c^T X`` (common variance).

    Args:
        coefficients: Sensitivities ``c``.
        joint: Joint normal-inverse-gamma law of ``X``.

    Returns:
        ``t`` with location ``c^T m``, scale ``sqrt(beta c^T V c / alpha)``
        and ``2 alpha`` degrees of freedom; the standard deviation is
        ``None`` when ``2 alpha <= 2``.

    Raises:
        ValueError: If the coefficients do not match, or ``c^T V c`` is not
            positive.

    Equation:
        [EQ-MEAS-GUM-025].

    References:
        [EQ-MEAS-GUM-021], [REF-JCGM-101-2008, Section 6.4.9].

    """
    c = _coefficients(coefficients, len(joint.mean))
    n = len(c)
    q = math.fsum(c[i] * joint.scale[i][j] * c[j] for i in range(n) for j in range(n))
    if not q > 0.0:
        raise ValueError("c' V c must be positive")
    dof = 2.0 * joint.alpha
    scale = math.sqrt(joint.beta * q / joint.alpha)
    sd = scale * math.sqrt(dof / (dof - 2.0)) if dof > 2.0 else None
    location = math.fsum(c[i] * joint.mean[i] for i in range(n))
    return MeanPosterior(location, scale, dof, sd)


@dataclass(frozen=True)
class IndependentTCombination:
    """Moments of a linear combination of independent ``t`` inputs.

    Args:
        coefficients: Sensitivities ``c_i``.
        components: The marginal ``t`` posterior of each input.
        mean: ``sum c_i location_i``; it exists when every input with a
            nonzero coefficient has more than one degree of freedom, and is
            ``None`` otherwise.
        variance: ``sum c_i^2 sd_i^2``; ``None`` unless every input with a
            nonzero coefficient has more than two degrees of freedom.
        standard_deviation: Square root of the variance, or ``None``.

    References:
        [EQ-MEAS-GUM-026].

    """

    coefficients: tuple[float, ...]
    components: tuple[MeanPosterior, ...]
    mean: float | None
    variance: float | None
    standard_deviation: float | None


@_equation("EQ-MEAS-GUM-026")
@_source(
    "REF-JCGM-101-2008",
    where="Sections 6.4.9.4 and 9.2.1",
    review="locator_checked",
    relation="background",
    note=(
        "Gives Student-t input moments and an additive model; the "
        "coefficient-weighted extension is local."
    ),
)
@_scientific_method(
    "uncertis.linear_output_independent",
    operation="uq.bayesian.linear_combination_moments",
)
def linear_output_independent(
    coefficients: Sequence[float], components: Sequence[MeanPosterior]
) -> IndependentTCombination:
    """Return mean and variance of ``Y = sum c_i X_i`` for independent ``t``.

    Args:
        coefficients: Sensitivities ``c_i``.
        components: Marginal ``t`` posteriors of the inputs.

    Returns:
        The moments that exist; the others are ``None``.

    Raises:
        ValueError: If the lengths differ or nothing is given.

    Equation:
        [EQ-MEAS-GUM-026].

    References:
        [REF-JCGM-101-2008, Section 6.4.9].

    """
    c = _coefficients(coefficients, len(components))
    if not c:
        raise ValueError("at least one input is required")
    active = [(ci, comp) for ci, comp in zip(c, components, strict=True) if ci != 0.0]
    mean = None
    if all(comp.dof > 1.0 for _, comp in active):
        mean = math.fsum(ci * comp.location for ci, comp in active)
    variance = None
    sd = None
    if all(comp.standard_deviation is not None for _, comp in active):
        variance = math.fsum(
            (ci * (comp.standard_deviation or 0.0)) ** 2 for ci, comp in active
        )
        sd = math.sqrt(variance)
    return IndependentTCombination(c, tuple(components), mean, variance, sd)


@_equation("EQ-MEAS-GUM-026")
@_source(
    "REF-JCGM-101-2008",
    where="Sections 6.4.9.5 and 7.3-7.4",
    review="equation_read",
    relation="background",
    note=(
        "Sample independent t-valued inputs and evaluate the measurement model "
        "on each draw."
    ),
)
@_scientific_method(
    "uncertis.sample_independent_output",
    operation="uq.bayesian.linear_combination_draws",
)
def sample_independent_output(
    coefficients: Sequence[float],
    components: Sequence[MeanPosterior],
    size: int,
    seed: int | RandomStream,
) -> tuple[float, ...]:
    """Draw ``Y = sum c_i X_i`` for independent ``t`` inputs.

    Args:
        coefficients: Sensitivities ``c_i``.
        components: Marginal ``t`` posteriors of the inputs.
        size: Number of draws.
        seed: Root seed or stream.

    Returns:
        ``size`` draws of the output.

    Raises:
        ValueError: If the lengths differ or ``size`` is not positive.

    Equation:
        [EQ-MEAS-GUM-026].

    References:
        [REF-JCGM-101-2008, Section 7].

    """
    c = _coefficients(coefficients, len(components))
    rows = draw_independent([comp.law() for comp in components], size, seed)
    return tuple(
        math.fsum(ci * x for ci, x in zip(c, row, strict=True)) for row in rows
    )


@_equation("EQ-MEAS-GUM-021")
@_equation("EQ-MEAS-GUM-025")
@_scientific_method(
    "uncertis.sample_common_variance_output",
    operation="uq.bayesian.linear_combination_draws",
)
def sample_common_variance_output(
    coefficients: Sequence[float],
    joint: JointNormalInverseGamma,
    size: int,
    seed: int | RandomStream,
) -> tuple[float, ...]:
    """Draw ``Y = c^T X`` by sampling ``s^2`` and then ``X | s^2``.

    This is an independent route to the closed form of
    :func:`linear_output_posterior`.

    Args:
        coefficients: Sensitivities ``c``.
        joint: Joint normal-inverse-gamma law of ``X``.
        size: Number of draws.
        seed: Root seed or stream.

    Returns:
        ``size`` draws of the output.

    Raises:
        ValueError: If the coefficients do not match or ``size`` is not a
            positive integer.

    Equation:
        [EQ-MEAS-GUM-025].

    References:
        [EQ-MEAS-GUM-021].

    """
    c = _coefficients(coefficients, len(joint.mean))
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise ValueError("size must be a positive integer")
    n = len(c)
    factor = cholesky_semidefinite(tuple(tuple(r) for r in joint.scale))
    gen = resolve_stream(seed).child("nig").generator()
    # c' L: the draw is c'm + sqrt(s2) (c'L) z.
    cl = tuple(math.fsum(c[i] * factor[i][j] for i in range(n)) for j in range(n))
    centre = math.fsum(c[i] * joint.mean[i] for i in range(n))
    out = []
    for _ in range(size):
        precision = gen.gammavariate(joint.alpha, 1.0 / joint.beta)
        sigma = math.sqrt(1.0 / precision)
        out.append(
            centre + sigma * math.fsum(cl[j] * gen.gauss(0.0, 1.0) for j in range(n))
        )
    return tuple(out)


@dataclass(frozen=True)
class DrawSummary:
    """Summary of draws with Monte Carlo standard errors.

    Args:
        size: Number of draws.
        mean: Sample mean.
        mean_mcse: ``s / sqrt(N)``.
        standard_deviation: Sample standard deviation (divisor ``N - 1``).
        probabilities: The requested probabilities.
        quantiles: The ``ceil(p N)``-th order statistic for each.
        quantile_mcse: Half the spread of the order statistics one binomial
            standard deviation either side of each quantile.

    References:
        [EQ-MEAS-GUM-026].

    """

    size: int
    mean: float
    mean_mcse: float
    standard_deviation: float
    probabilities: tuple[float, ...]
    quantiles: tuple[float, ...]
    quantile_mcse: tuple[float, ...]


@_equation("EQ-MEAS-GUM-026")
@_source(
    "REF-JCGM-101-2008",
    where="Sections 7.6 and 7.7.2",
    review="locator_checked",
    relation="background",
    note=(
        "Supports the sample estimate, standard uncertainty and coverage "
        "interval; Monte Carlo error estimates are local."
    ),
)
@_scientific_method(
    "uncertis.output.summarize_draws", operation="uq.bayesian.draw_summary"
)
def summarize_draws(
    values: Sequence[float], probabilities: Sequence[float] = (0.025, 0.5, 0.975)
) -> DrawSummary:
    """Summarize draws of an output with Monte Carlo standard errors.

    The mean and standard deviation of a heavy-tailed output may not exist;
    the caller must not read them as properties of the law when the law has
    at most two degrees of freedom.

    Args:
        values: At least two finite draws.
        probabilities: Probabilities in ``(0, 1)`` for the quantiles.

    Returns:
        The summary.

    Raises:
        ValueError: If fewer than two draws are given or a probability is
            outside ``(0, 1)``.

    Equation:
        [EQ-MEAS-GUM-026].

    References:
        [REF-JCGM-101-2008, Section 7.7].

    """
    ordered = sorted(require_finite_real(v, name="values") for v in values)
    n = len(ordered)
    if n < 2:
        raise ValueError("at least two draws are required")
    ps = tuple(require_probability(p, name="probability") for p in probabilities)
    mean = math.fsum(ordered) / n
    sd = math.sqrt(math.fsum((v - mean) ** 2 for v in ordered) / (n - 1))
    quantiles = []
    errors = []
    for p in ps:
        pos = min(n - 1, max(0, math.ceil(p * n) - 1))
        half = math.sqrt(n * p * (1.0 - p))
        lo = min(n - 1, max(0, math.floor(p * n - half) - 1))
        hi = min(n - 1, max(0, math.ceil(p * n + half) - 1))
        quantiles.append(ordered[pos])
        errors.append(0.5 * (ordered[hi] - ordered[lo]))
    return DrawSummary(
        n, mean, sd / math.sqrt(n), sd, ps, tuple(quantiles), tuple(errors)
    )
