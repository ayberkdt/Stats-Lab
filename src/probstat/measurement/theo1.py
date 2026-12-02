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

Not provided here: the Theo1 bias factor of Table 12 (p. 50) and the
degrees of freedom of Table 9 (p. 42), because the printed tables are not
legible in the text extraction used and the row assignment of their
constants cannot be recovered; the bias-removed TheoBR and the hybrid TheoH;
Greenhall's algorithm. The caller who needs a confidence interval must
supply the degrees of freedom.

Complexity: ``O(N m)`` time, ``O(N)`` memory.

References:
    [REF-RILEY-2008], [REF-ALLAN-1966].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from probstat.foundations import require_finite_real

__all__ = [
    "THEO1_MIN_PRINTED_M",
    "THEO1_TAU_FACTOR",
    "Theo1Estimate",
    "theo1_estimate",
    "theo1_from_frequency",
    "theo1_tau",
]

THEO1_TAU_FACTOR = 0.75
THEO1_MIN_PRINTED_M = 10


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
