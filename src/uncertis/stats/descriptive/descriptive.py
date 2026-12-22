"""Auditable descriptive statistics implemented with the standard library."""

from __future__ import annotations

import math
from collections.abc import Iterable

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.validation import coerce_finite_sample


@_source("REF-NIST-EDA", where="Section 1.3.5.1", relation="background")
def _sample_mean(sample: tuple[float, ...]) -> float:
    """Return the mean of a validated sample, avoiding intermediate overflow.

    The exactly rounded sum is divided by ``n``. If the sum itself exceeds the
    float range, the observations are scaled by a power of two that keeps the
    sum finite and the mean is scaled back, which is exact except for the
    lowest bits of observations far below the largest one.

    Args:
        sample: Non-empty tuple of finite floats.

    Returns:
        The arithmetic mean.

    References:
        [REF-NIST-EDA, Section 1.3.5.1]. No equation is evaluated.

    """
    size = len(sample)
    try:
        return math.fsum(sample) / size
    except OverflowError:
        shift = size.bit_length()
        scaled = math.fsum(math.ldexp(value, -shift) for value in sample)
        return math.ldexp(scaled / size, shift)


@_source("REF-CHAN-GOLUB-LEVEQUE-1983", where=None, relation="background")
def _refined_center(sample: tuple[float, ...]) -> float:
    """Return the sample mean corrected once for its own rounding error.

    With ``m`` the rounded mean, ``m + sum(x - m) / n`` is the mean to within
    a rounding of the final addition; for constant data it is the constant
    exactly, so zero spread is detected reliably.

    Args:
        sample: Non-empty tuple of finite floats.

    Returns:
        The refined arithmetic mean.

    References:
        [REF-CHAN-GOLUB-LEVEQUE-1983]. No equation is evaluated.

    """
    first = _sample_mean(sample)
    try:
        residual = math.fsum(value - first for value in sample)
    except (OverflowError, ValueError):
        return first
    if not math.isfinite(residual):
        return first
    return first + residual / len(sample)


@_source("REF-CHAN-GOLUB-LEVEQUE-1983", where=None, relation="background")
def _scaled_deviations(
    sample: tuple[float, ...], center: float
) -> tuple[tuple[float, ...], int]:
    """Return deviations from ``center`` divided by a power of two.

    The exponent ``k`` is chosen so that the largest scaled magnitude lies in
    ``[0.5, 1)``; the true deviations are the returned values times ``2**k``.
    Scaling by a power of two is exact, so sums of squares of the scaled
    values can neither overflow nor lose their leading terms to underflow.

    Args:
        sample: Non-empty tuple of finite floats.
        center: Finite centre of the deviations.

    Returns:
        The scaled deviations and the exponent ``k`` (zero when all vanish).

    References:
        [REF-CHAN-GOLUB-LEVEQUE-1983]. No equation is evaluated.

    """
    deviations = [value - center for value in sample]
    extra = 0
    if math.isinf(max(abs(dev) for dev in deviations)):
        deviations = [0.5 * value - 0.5 * center for value in sample]
        extra = 1
    peak = max(abs(dev) for dev in deviations)
    if peak == 0.0:
        return tuple(deviations), 0
    exponent = math.frexp(peak)[1]
    scaled = tuple(math.ldexp(dev, -exponent) for dev in deviations)
    return scaled, exponent + extra


@_equation("EQ-STAT-002")
@_source("REF-CHAN-GOLUB-LEVEQUE-1983", where=None, relation="background")
def _corrected_cross_sum(
    first: tuple[float, ...] | list[float], second: tuple[float, ...] | list[float]
) -> float:
    """Return ``sum(a b) - sum(a) sum(b) / n`` for centred deviations.

    Both sums use ``math.fsum``. The second term corrects for the rounding
    error of the centre, which makes the first term not exactly a sum of
    deviations from the true mean [EQ-STAT-002].

    Args:
        first: Deviations ``a_i`` from a centre.
        second: Deviations ``b_i`` from a centre, same length.

    Returns:
        The corrected sum of cross products.

    References:
        [REF-CHAN-GOLUB-LEVEQUE-1983].

    """
    cross = math.fsum(a * b for a, b in zip(first, second, strict=True))
    return cross - math.fsum(first) * math.fsum(second) / len(first)


@_source("REF-NIST-EDA", where=None, relation="background")
def _check_ddof(ddof: int, size: int, noun: str) -> None:
    """Validate a delta-degrees-of-freedom argument.

    Args:
        ddof: Candidate offset.
        size: Number of observations or pairs.
        noun: ``"observations"`` or ``"pairs"``, used in the message.

    Raises:
        TypeError: If ``ddof`` is not an integer.
        ValueError: If ``ddof`` is outside ``[0, size)``.

    References:
        [REF-NIST-EDA]. This helper validates a domain and evaluates no equation.

    """
    if isinstance(ddof, bool) or not isinstance(ddof, int):
        raise TypeError("ddof must be an integer")
    if not 0 <= ddof < size:
        raise ValueError(f"ddof must satisfy 0 <= ddof < number of {noun}")


@_source("REF-CHAN-GOLUB-LEVEQUE-1983", where=None, relation="background")
@_source("REF-NIST-EDA", where="Section 1.3.5.2", relation="background")
def _scaled_moments(
    sample: tuple[float, ...],
) -> tuple[tuple[float, ...], float, int]:
    """Return scaled deviations, their corrected sum of squares, and the exponent.

    The true centred sum of squares is ``total * 4**k`` for the returned
    ``total`` and exponent ``k``.

    Args:
        sample: Validated non-empty tuple of finite floats.

    Returns:
        The scaled deviations from the refined mean, the non-negative
        corrected sum of their squares (``0.0`` for constant data) and ``k``.

    References:
        [REF-CHAN-GOLUB-LEVEQUE-1983], [REF-NIST-EDA, Section 1.3.5.2].

    """
    scaled, exponent = _scaled_deviations(sample, _refined_center(sample))
    return scaled, max(0.0, _corrected_cross_sum(scaled, scaled)), exponent


@_equation("EQ-STAT-001")
@_source(
    "REF-NIST-EDA",
    where="Section 1.3.5.1, Definition of Location, item 1",
    review="equation_read",
    relation="background",
    note=(
        "Explicitly defines the sample mean as sum of observations divided by "
        "count. Finite-input validation and rounding refinements are local."
    ),
)
@_scientific_method("uncertis.mean", operation="stats.descriptive.location_estimate")
def mean(values: Iterable[float]) -> float:
    """Return the arithmetic mean of a non-empty finite sample.

    Args:
        values: Finite real observations.

    Returns:
        The arithmetic mean. ``math.fsum`` reduces avoidable summation error.
        The mean is finite whenever it is representable, even when the sum of
        the observations exceeds the largest float.

    Raises:
        TypeError: If an observation is not real.
        ValueError: If the sample is empty or contains a non-finite value.

    Equation:
        [EQ-STAT-001].

    References:
        [REF-NIST-EDA, Section 1.3.5.1].

    """
    sample = coerce_finite_sample(values)
    return _sample_mean(sample)


@_equation("EQ-STAT-002")
@_source("REF-CHAN-GOLUB-LEVEQUE-1983", where=None, relation="background")
@_source(
    "REF-NIST-EDA",
    where="Section 1.3.5.6, Measures of Scale, item 1",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the centered sum of squares with the N-minus-one denominator. "
        "The routine accepts alternative offsets and defaults to N."
    ),
)
@_scientific_method(
    "uncertis.descriptive.variance", operation="stats.descriptive.dispersion"
)
def variance(values: Iterable[float], *, ddof: int = 0) -> float:
    """Return finite-sample variance with an explicit degrees-of-freedom offset.

    The corrected two-pass computation ``sum((x - m)^2) - (sum(x - m))^2 / n``
    removes the error of the rounded mean ``m`` (Chan, Golub and LeVeque),
    with both sums formed by ``math.fsum``. The deviations are scaled by a
    power of two before squaring, so intermediate squares never overflow or
    underflow: the result is accurate whenever the true variance is
    representable. A variance below the smallest double is returned rounded
    (a subnormal or ``0.0``), which is the correctly rounded result and has
    fewer significant digits than a normal double; one above the largest
    double raises ``OverflowError`` naming the variance. Use ``ddof=0`` for
    population variance and ``ddof=1`` for the conventional unbiased
    sample-variance estimator.

    Args:
        values: Finite real observations.
        ddof: Delta degrees of freedom in the denominator ``n - ddof``.

    Returns:
        The non-negative variance.

    Raises:
        TypeError: If observations or ``ddof`` have invalid types.
        ValueError: If data are invalid or ``ddof`` is outside ``[0, n)``.
        OverflowError: If the true variance exceeds the largest double.

    Equation:
        [EQ-STAT-002].

    References:
        [REF-NIST-EDA, Sections 1.3.5.1 and 1.3.5.2],
        [REF-CHAN-GOLUB-LEVEQUE-1983].

    """
    sample = coerce_finite_sample(values)
    _check_ddof(ddof, len(sample), "observations")
    _, total, exponent = _scaled_moments(sample)
    try:
        return math.ldexp(total / (len(sample) - ddof), 2 * exponent)
    except OverflowError:
        raise OverflowError("the variance exceeds the largest double") from None


@_equation("EQ-STAT-003")
@_source("REF-CHAN-GOLUB-LEVEQUE-1983", where=None, relation="background")
@_source(
    "REF-NIST-EDA",
    where="Section 1.3.5.6, Measures of Scale, item 2",
    review="equation_read",
    relation="background",
    note=(
        "Defines standard deviation as square root of variance, with sample "
        "variance normalized by N minus one. The offset parameter generalizes "
        "this convention."
    ),
)
@_scientific_method(
    "uncertis.descriptive.standard_deviation", operation="stats.descriptive.dispersion"
)
def standard_deviation(values: Iterable[float], *, ddof: int = 0) -> float:
    """Return the non-negative square root of finite-sample variance.

    The deviations are scaled by a power of two before squaring and the root
    is scaled back, so the result is accurate to within a few ulps whenever
    the standard deviation is representable, even when the variance is not
    (for example data of size ``1e-170`` or ``1e160``).

    Args:
        values: Finite real observations.
        ddof: Delta degrees of freedom passed to :func:`variance`.

    Returns:
        Standard deviation in the observations' original units.

    Raises:
        TypeError: If observations or ``ddof`` have invalid types.
        ValueError: If data are invalid or ``ddof`` is outside ``[0, n)``.
        OverflowError: If the true standard deviation exceeds the largest
            double.

    Equation:
        [EQ-STAT-003].

    References:
        [REF-NIST-EDA, Section 1.3.5.6, Measures of Scale, item 2],
        [REF-CHAN-GOLUB-LEVEQUE-1983].

    """
    sample = coerce_finite_sample(values)
    _check_ddof(ddof, len(sample), "observations")
    _, total, exponent = _scaled_moments(sample)
    try:
        return math.ldexp(math.sqrt(total / (len(sample) - ddof)), exponent)
    except OverflowError:
        raise OverflowError(
            "the standard deviation exceeds the largest double"
        ) from None


@_equation("EQ-STAT-004")
@_source("REF-CHAN-GOLUB-LEVEQUE-1983", where=None, relation="background")
@_source(
    "REF-NIST-EDA",
    where="Section 1.3.5.17, Z-Scores and Modified Z-Scores",
    review="equation_read",
    relation="background",
    note=(
        "Gives the centered observation divided by sample standard deviation. "
        "The selectable offset and constant-sample behavior are local."
    ),
)
@_scientific_method(
    "uncertis.descriptive.z_scores", operation="stats.descriptive.standardization"
)
def z_scores(values: Iterable[float], *, ddof: int = 0) -> tuple[float, ...]:
    """Standardize observations relative to their sample center and spread.

    The centre is the mean, with the rounding error of its float value removed
    from every deviation, and the spread is computed from power-of-two-scaled
    deviations, so the scores of data of any magnitude (``1e-170``, ``1e160``)
    are accurate to a few ulps and do not depend on a common power-of-two
    scale factor.

    Args:
        values: Finite real observations.
        ddof: Delta degrees of freedom used for the standard deviation.

    Returns:
        One z-score per observation, in original order.

    Raises:
        TypeError: If observations or ``ddof`` have invalid types.
        ValueError: If data are invalid, ``ddof`` is invalid, or the sample has
            zero standard deviation.

    Equation:
        [EQ-STAT-004].

    References:
        [REF-NIST-EDA, Section 1.3.5.17], [REF-CHAN-GOLUB-LEVEQUE-1983].

    """
    sample = coerce_finite_sample(values)
    _check_ddof(ddof, len(sample), "observations")
    scaled, total, _ = _scaled_moments(sample)
    spread = math.sqrt(total / (len(sample) - ddof))
    if spread == 0.0:
        raise ValueError("z-scores are undefined for zero-variance data")
    offset = math.fsum(scaled) / len(scaled)
    return tuple((value - offset) / spread for value in scaled)


@_equation("EQ-STAT-005")
@_source("REF-WASSERMAN-2004", where="Section 7.3", relation="background")
@_scientific_method(
    "uncertis.empirical_cdf", operation="stats.descriptive.distribution_function"
)
def empirical_cdf(values: Iterable[float], x: float) -> float:
    """Evaluate the empirical cumulative distribution function at ``x``.

    Args:
        values: Finite real observations.
        x: Finite evaluation point.

    Returns:
        The fraction of observations less than or equal to ``x``.

    Raises:
        TypeError: If an observation or ``x`` is not real.
        ValueError: If the sample is empty or any input is non-finite.

    Equation:
        [EQ-STAT-005].

    References:
        [REF-WASSERMAN-2004, Section 7.3].

    """
    sample = coerce_finite_sample(values)
    point = coerce_finite_sample((x,), name="x")[0]
    return math.fsum(value <= point for value in sample) / len(sample)


@_source("REF-NIST-EDA", where=None, relation="background")
def _paired_samples(
    x_values: Iterable[float], y_values: Iterable[float]
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Validate two finite samples and require equal lengths.

    Args:
        x_values: First sequence of paired observations.
        y_values: Second sequence of paired observations.

    Returns:
        Two validated tuples with equal, non-zero lengths.

    Raises:
        TypeError: If an observation is not real.
        ValueError: If either sample is invalid or their lengths differ.

    References:
        [REF-NIST-EDA]. This helper validates domains and evaluates no equation.

    """
    x_sample = coerce_finite_sample(x_values, name="x_values")
    y_sample = coerce_finite_sample(y_values, name="y_values")
    if len(x_sample) != len(y_sample):
        raise ValueError("paired samples must have equal lengths")
    return x_sample, y_sample


@_equation("EQ-STAT-006")
@_source("REF-CHAN-GOLUB-LEVEQUE-1983", where=None, relation="background")
@_source(
    "REF-NIST-EDA",
    where="Section 1.3.5.12",
    review="pending",
    relation="background",
    note=(
        "The cited Section 1.3.5.12 is a single-series lag"
        " autocorrelation. It does not give the centered sample"
        " cross-product with a selectable denominator used here."
    ),
)
@_scientific_method(
    "uncertis.descriptive.covariance",
    operation="stats.descriptive.pairwise_second_moment",
)
def covariance(
    x_values: Iterable[float], y_values: Iterable[float], *, ddof: int = 0
) -> float:
    """Return covariance for two equally sized finite samples.

    Uses ``sum((x - mx)(y - my)) - sum(x - mx) sum(y - my) / n`` with
    ``math.fsum``, which removes the error of the rounded means. The
    deviations are scaled by powers of two before the products are formed, so
    the result is accurate whenever the true covariance is representable. A
    covariance below the smallest double is returned rounded (a subnormal or
    ``0.0``); one above the largest double is refused.

    Args:
        x_values: First sequence of paired observations.
        y_values: Second sequence of paired observations.
        ddof: Delta degrees of freedom in the denominator ``n - ddof``.

    Returns:
        Covariance in the product of the input units.

    Raises:
        TypeError: If observations or ``ddof`` have invalid types.
        ValueError: If data are invalid, ``ddof`` is outside ``[0, n)``, or
            the true covariance exceeds the largest double (the message
            says so).

    Equation:
        [EQ-STAT-006].

    References:
        [REF-NIST-EDA, Section 1.3.5.12], [REF-CHAN-GOLUB-LEVEQUE-1983].

    """
    x_sample, y_sample = _paired_samples(x_values, y_values)
    _check_ddof(ddof, len(x_sample), "pairs")
    x_dev, x_exponent = _scaled_deviations(x_sample, _refined_center(x_sample))
    y_dev, y_exponent = _scaled_deviations(y_sample, _refined_center(y_sample))
    unit = _corrected_cross_sum(x_dev, y_dev) / (len(x_sample) - ddof)
    try:
        return math.ldexp(unit, x_exponent + y_exponent)
    except OverflowError:
        raise ValueError("the covariance exceeds the largest double") from None


@_equation("EQ-STAT-007")
@_source("REF-CHAN-GOLUB-LEVEQUE-1983", where=None, relation="background")
@_source(
    "REF-NIST-EDA",
    where="Section 1.3.3.16, Linear Correlation Plot; Handbook Glossary, correlation",
    review="locator_checked",
    relation="background",
    note=(
        "Uses group-wise linear correlations and identifies the coefficient as "
        "Pearson. The exact product-moment formula is in NIST's separate "
        "Dataplot manual."
    ),
)
@_scientific_method(
    "uncertis.descriptive.pearson_correlation", operation="stats.dependence.correlation"
)
def pearson_correlation(x_values: Iterable[float], y_values: Iterable[float]) -> float:
    """Return the Pearson product-moment correlation coefficient.

    Each sample is centred on its refined mean and scaled by a power of two
    before the corrected sums of squares and cross products are formed, so the
    coefficient is accurate for data of any magnitude (``1e-170``, ``1e160``,
    or one sample of each) and does not depend on the scale of either sample.

    Args:
        x_values: First sequence of paired observations.
        y_values: Second sequence of paired observations.

    Returns:
        Dimensionless linear association in ``[-1, 1]``, up to floating-point
        roundoff.

    Raises:
        TypeError: If an observation is not real.
        ValueError: If samples are invalid, lengths differ, or either sample
            has zero variance.

    Equation:
        [EQ-STAT-007].

    References:
        [REF-NIST-EDA, Section 1.3.3.16, Linear Correlation Plot; Handbook Glossary,
        correlation], [REF-CHAN-GOLUB-LEVEQUE-1983].

    """
    x_sample, y_sample = _paired_samples(x_values, y_values)
    x_scaled, x_total, _ = _scaled_moments(x_sample)
    y_scaled, y_total, _ = _scaled_moments(y_sample)
    if x_total == 0.0 or y_total == 0.0:
        raise ValueError("correlation is undefined for zero-variance data")
    cross = _corrected_cross_sum(x_scaled, y_scaled)
    result = cross / (math.sqrt(x_total) * math.sqrt(y_total))
    return max(-1.0, min(1.0, result))
