"""The Theo1 deviation of frequency stability, as printed in NIST SP 1065.

Theo1 is a two-sample variance that mimics the Allan variance while using
every phase triple of the record up to an averaging factor close to the
record length. For phase data ``x_1 .. x_N`` taken every ``tau0``, an even
averaging factor ``m`` and ``s = m / 2 - delta``, the estimate is

``Theo1 = sum_(i=1..N-m) sum_(delta=0..m/2-1) (1 / s)
{(x_i - x_(i+s)) + (x_(i+m) - x_(i+m-s))}^2 / (0.75 (N - m) (m tau0)^2)``

with the effective averaging time ``tau = 0.75 m tau0``. Section 5.2.15 of
the handbook (pp. 29 to 30) prints the number of outer sums ``N - m``, the
number of inner sums ``m / 2``, the scaling of every term by its span
``m / 2 - delta``, the averaging time ``0.75 m tau0`` and the statement that
Theo1 has the same expected value as the Allan variance for white frequency
noise; the extraction of the printed equation is not legible, so the
normalization ``0.75 (N - m) (m tau0)^2`` is the one that makes the last
statement exact (see [EQ-MEAS-SIG-028]) and is checked that way, not read.

Every term is invariant to a linear phase, so a constant frequency offset
does not change the result.

The bias factor ``AVAR / Theo1 = a + b / m^c`` with the constants of Table
12 (p. 50) and the equivalent degrees of freedom of Table 3 (p. 31) were read
from page images of the handbook and are given by :func:`theo1_bias` and
:func:`theo1_edf` [EQ-MEAS-SIG-032], [EQ-MEAS-SIG-033]. The Table 9 (p. 42)
restatement of the degrees of freedom was not read from an image.

Not provided here: the bias-removed TheoBR and NewTheo1 and the hybrid
TheoH (they need Allan variances over a range of averaging factors);
Greenhall's algorithm.

Complexity: ``O(N m)`` time, ``O(N)`` memory.

References:
    [REF-RILEY-2008], [REF-ALLAN-1966].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real

__all__ = [
    "THEO1_MIN_PRINTED_M",
    "THEO1_TAU_FACTOR",
    "Theo1Estimate",
    "theo1_bias",
    "theo1_bias_corrected",
    "theo1_edf",
    "theo1_estimate",
    "theo1_from_frequency",
    "theo1_tau",
]

THEO1_TAU_FACTOR = 0.75
THEO1_MIN_PRINTED_M = 10

# Table 12 (p. 50): alpha -> (a, b, c); bias = AVAR / Theo1 = a + b / m^c.
_BIAS_TABLE = {
    -2: (2.70, -1.53, 0.85),
    -1: (1.87, -1.05, 0.79),
    0: (1.00, 0.00, 0.00),
    1: (0.14, 0.82, 0.30),
    2: (0.09, 0.74, 0.40),
}
_NOISE = {-2: "RW FM", -1: "F FM", 0: "W FM", 1: "F PM", 2: "W PM"}


@dataclass(frozen=True)
class Theo1Estimate:
    """One Theo1 estimate.

    Attributes:
        m: Averaging factor (even).
        tau: Effective averaging time ``0.75 m tau0``.
        variance: The Theo1 variance.
        deviation: Its square root.
        n_phase: Number of phase points ``N``.
        n_terms: Number of squared combinations summed, ``(N - m) m / 2``;
            they overlap, so this is not a degrees-of-freedom count.
        within_printed_range: Whether ``m`` is at least 10, the lower limit
            printed in Section 5.2.15; smaller even ``m`` are computed but
            flagged.

    References:
        [EQ-MEAS-SIG-028].

    """

    m: int
    tau: float
    variance: float
    deviation: float
    n_phase: int
    n_terms: int
    within_printed_range: bool


@_equation("EQ-MEAS-SIG-028")
@_source(
    "REF-RILEY-2008",
    where="Section 5.2.15",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (doi.org).",
)
@_scientific_method(
    "uncertis.theo1_tau", operation="measurement.signal.theo1_averaging_time"
)
def theo1_tau(m: int, tau0: float) -> float:
    """Return the effective averaging time ``0.75 m tau0`` of a Theo1 value.

    Args:
        m: Averaging factor.
        tau0: Measurement interval.

    Returns:
        ``0.75 m tau0``.

    Raises:
        ValueError: If ``m`` is not a positive integer or ``tau0`` is not
            positive and finite.

    References:
        [EQ-MEAS-SIG-028], [REF-RILEY-2008].

    """
    if isinstance(m, bool) or not isinstance(m, int) or m < 1:
        raise ValueError("m must be a positive integer")
    step = require_finite_real(tau0, name="tau0")
    if step <= 0.0:
        raise ValueError("tau0 must be positive")
    return THEO1_TAU_FACTOR * m * step


@_equation("EQ-MEAS-SIG-028")
@_source(
    "REF-RILEY-2008",
    where="Section 5.2.15",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (doi.org).",
)
@_scientific_method(
    "uncertis.theo1_estimate", operation="measurement.signal.theo1_variance"
)
def theo1_estimate(x: Sequence[float], tau0: float, m: int) -> Theo1Estimate:
    """Return the Theo1 variance and deviation of a phase record.

    Args:
        x: Phase (time-error) data ``x_1 .. x_N``, equally spaced by ``tau0``.
        tau0: Measurement interval, positive.
        m: Even averaging factor with ``2 <= m <= N - 1``.

    Returns:
        A :class:`Theo1Estimate`.

    Raises:
        ValueError: If ``m`` is odd or outside ``[2, N - 1]``, ``tau0`` is not
            positive, or a value is not finite.

    Equation:
        [EQ-MEAS-SIG-028].

    References:
        [REF-RILEY-2008, Section 5.2.15].

    """
    step = require_finite_real(tau0, name="tau0")
    if step <= 0.0:
        raise ValueError("tau0 must be positive")
    phase = [require_finite_real(v, name="x") for v in x]
    n = len(phase)
    if isinstance(m, bool) or not isinstance(m, int) or m < 2 or m % 2 != 0:
        raise ValueError("m must be an even integer of at least 2")
    if m > n - 1:
        raise ValueError("m must not exceed N - 1")
    half = m // 2
    terms = []
    for i in range(n - m):
        left, right = phase[i], phase[i + m]
        inner = []
        for delta in range(half):
            span = half - delta
            combo = (left - phase[i + span]) + (right - phase[i + m - span])
            inner.append(combo * combo / span)
        terms.append(math.fsum(inner))
    scale = THEO1_TAU_FACTOR * (n - m) * (m * step) ** 2
    variance = math.fsum(terms) / scale
    return Theo1Estimate(
        m=m,
        tau=theo1_tau(m, step),
        variance=variance,
        deviation=math.sqrt(variance),
        n_phase=n,
        n_terms=(n - m) * half,
        within_printed_range=m >= THEO1_MIN_PRINTED_M,
    )


@_equation("EQ-MEAS-SIG-028")
@_source(
    "REF-RILEY-2008",
    where="Section 5.2.15",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (doi.org).",
)
@_scientific_method(
    "uncertis.theo1_from_frequency", operation="measurement.allan.theo1_estimate"
)
def theo1_from_frequency(y: Sequence[float], tau0: float, m: int) -> Theo1Estimate:
    """Return the Theo1 estimate of fractional frequency data.

    The phase series is ``x_0 = 0``, ``x_(k+1) = x_k + tau0 y_k`` without
    removing the mean frequency, which Theo1 does not need.

    Args:
        y: Fractional frequency values averaged over ``tau0``.
        tau0: Measurement interval, positive.
        m: Even averaging factor with ``2 <= m <= N - 1``, ``N = len(y) + 1``.

    Returns:
        A :class:`Theo1Estimate`.

    Raises:
        ValueError: As :func:`theo1_estimate`.

    Equation:
        [EQ-MEAS-SIG-028].

    References:
        [REF-RILEY-2008, Section 5.2.15].

    """
    step = require_finite_real(tau0, name="tau0")
    if step <= 0.0:
        raise ValueError("tau0 must be positive")
    phase = [0.0]
    for value in y:
        phase.append(phase[-1] + step * require_finite_real(value, name="y"))
    return theo1_estimate(phase, step, m)


@_equation("EQ-MEAS-SIG-032")
def _check_alpha(alpha: int) -> int:
    """Return ``alpha`` after checking it is one of the five noise exponents.

    Args:
        alpha: Power-law exponent of the frequency noise.

    Returns:
        ``alpha`` unchanged.

    Raises:
        ValueError: If ``alpha`` is not an integer in ``-2 .. 2``.

    References:
        [EQ-MEAS-SIG-032]. No mathematical equation is evaluated.

    """
    if isinstance(alpha, bool) or not isinstance(alpha, int) or alpha not in _NOISE:
        raise ValueError("alpha must be one of -2, -1, 0, 1, 2")
    return alpha


@_equation("EQ-MEAS-SIG-032")
@_source(
    "REF-RILEY-2008",
    where="Section 5.13, Table 12",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (doi.org).",
)
@_scientific_method(
    "uncertis.theo1_bias", operation="measurement.signal.theo1_bias_factor"
)
def theo1_bias(alpha: int, m: int) -> float:
    """Return the Theo1 bias factor ``AVAR / Theo1 = a + b / m^c``.

    Args:
        alpha: Power-law exponent of the frequency noise: 2 W PM, 1 F PM,
            0 W FM, -1 F FM, -2 RW FM.
        m: Averaging factor, a positive integer; the Allan variance is that
            at ``tau = 0.75 m tau0``.

    Returns:
        The factor by which Theo1 is multiplied to estimate the Allan
        variance; exactly 1 for white FM (``b = 0``).

    Raises:
        ValueError: If ``alpha`` or ``m`` is invalid.

    Equation:
        [EQ-MEAS-SIG-032].

    References:
        [REF-RILEY-2008, Section 5.13, Table 12].

    """
    _check_alpha(alpha)
    if isinstance(m, bool) or not isinstance(m, int) or m < 1:
        raise ValueError("m must be a positive integer")
    a, b, c = _BIAS_TABLE[alpha]
    return a + b / math.pow(m, c)


@_equation("EQ-MEAS-SIG-032")
@_source(
    "REF-RILEY-2008",
    where="Section 5.13",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (doi.org).",
)
@_scientific_method(
    "uncertis.theo1_bias_corrected",
    operation="measurement.allan.bias_corrected_variance",
)
def theo1_bias_corrected(estimate: Theo1Estimate, alpha: int) -> float:
    """Return the Theo1 variance multiplied by its bias factor.

    Args:
        estimate: A Theo1 estimate.
        alpha: Power-law exponent of the frequency noise, known to the
            caller; the handbook's factor depends on it.

    Returns:
        ``estimate.variance * theo1_bias(alpha, estimate.m)``, an estimate of
        the Allan variance at ``estimate.tau``.

    Raises:
        ValueError: If ``alpha`` is invalid.

    Equation:
        [EQ-MEAS-SIG-032].

    References:
        [REF-RILEY-2008, Section 5.13].

    """
    return estimate.variance * theo1_bias(alpha, estimate.m)


@_equation("EQ-MEAS-SIG-033")
@_source(
    "REF-RILEY-2008",
    where="Table 3",
    review="locator_checked",
    relation="background",
    note=(
        "Locator read in the archived open-access copy (doi.org). Earlier locator: "
        "Section 5.2.15, Table 3."
    ),
)
@_scientific_method(
    "uncertis.theo1_edf", operation="measurement.signal.theo1_equivalent_dof"
)
def theo1_edf(alpha: int, n_phase: int, m: int) -> float:
    """Return the SP 1065 equivalent degrees of freedom of Theo1.

    With ``r = 0.75 m`` and ``N`` phase points (Table 3, p. 31):

    - RW FM: ``(4.4N - 2) / (2.9 r) * ((4.4N - 1)^2 - 8.6 r (4.4N - 1) +
      11.4 r^2) / (4.4N - 3)^2``;
    - F FM: ``(2N^2 - 1.3 N r - 3.5 r) / (N r) * r^3 / (r^3 + 2.3)``;
    - W FM: ``((4.1N + 0.8) / r - (3.1N + 6.5) / N) * r^1.5 / (r^1.5 + 5.2)``;
    - F PM: ``(4.798 N^2 - 6.374 N r + 12.387 r) / ((r + 36.6)^0.5 (N - r))
      * r / (r + 0.3)``;
    - W PM: ``0.86 (N + 1) (N - 4r/3) / (N - r) * r / (r + 1.14)``.

    The handbook states the condition ``tau0 <= T / 10`` without defining
    ``T``; it is not enforced here.

    Args:
        alpha: Power-law exponent, one of 2, 1, 0, -1, -2.
        n_phase: Number of phase data ``N``.
        m: Averaging factor, a positive integer.

    Returns:
        The degrees of freedom.

    Raises:
        ValueError: If an argument is invalid, ``r >= N`` or the formula is
            not positive.

    Equation:
        [EQ-MEAS-SIG-033].

    References:
        [REF-RILEY-2008, Table 3].

    """
    _check_alpha(alpha)
    if isinstance(m, bool) or not isinstance(m, int) or m < 1:
        raise ValueError("m must be a positive integer")
    if isinstance(n_phase, bool) or not isinstance(n_phase, int) or n_phase < 2:
        raise ValueError("n_phase must be an integer of at least 2")
    n = float(n_phase)
    r = THEO1_TAU_FACTOR * m
    if r >= n:
        raise ValueError("0.75 m must be smaller than N")
    if alpha == -2:
        k = 4.4 * n
        edf = ((k - 2.0) / (2.9 * r)) * (
            ((k - 1.0) ** 2 - 8.6 * r * (k - 1.0) + 11.4 * r * r) / (k - 3.0) ** 2
        )
    elif alpha == -1:
        edf = ((2.0 * n * n - 1.3 * n * r - 3.5 * r) / (n * r)) * (r**3 / (r**3 + 2.3))
    elif alpha == 0:
        edf = ((4.1 * n + 0.8) / r - (3.1 * n + 6.5) / n) * (r**1.5 / (r**1.5 + 5.2))
    elif alpha == 1:
        edf = (
            (4.798 * n * n - 6.374 * n * r + 12.387 * r) / ((r + 36.6) ** 0.5 * (n - r))
        ) * (r / (r + 0.3))
    else:
        edf = (0.86 * (n + 1.0) * (n - 4.0 * r / 3.0) / (n - r)) * (r / (r + 1.14))
    if not edf > 0.0:
        raise ValueError("the printed formula is not positive for these arguments")
    return edf
