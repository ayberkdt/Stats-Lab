"""CUSUM and EWMA monitors for telemetry with their average run length.

A monitor watches observations that were standardized against a held-out
nominal baseline, ``z_t = (x_t - target) / scale``, and signals a shift of
the mean. Page's CUSUM keeps ``C+_t = max(0, C+_{t-1} + z_t - k)`` and
``C-_t = max(0, C-_{t-1} - z_t - k)`` and signals when one reaches ``h``; the
EWMA of Roberts keeps ``y_t = lambda z_t + (1 - lambda) y_{t-1}`` and signals
when ``|y_t|`` reaches ``L sqrt(lambda / (2 - lambda))`` [EQ-MEAS-QC-011].

The average run length (ARL, the mean number of observations up to and
including the first signal) of independent ``N(delta, 1)`` observations is
computed by the Markov-chain approximation of Brook and Evans: the monitored
statistic is discretized into ``N`` cells, the transition probabilities
between cells follow from the normal distribution, and the ARL solves
``(I - P) L = 1`` [EQ-MEAS-QC-012]. The approximation converges to the exact
ARL as ``N`` grows; it assumes independent standardized observations, and an
autocorrelated stream has other run-length behaviour, so the false-alarm
rate should be checked on a held-out baseline.

References:
    [REF-PAGE-1954], [REF-ROBERTS-1959], [REF-BROOK-EVANS-1972].
    Equations [EQ-MEAS-QC-011], [EQ-MEAS-QC-012].

"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from itertools import pairwise

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.core._scalar import normal_cdf as _phi
from uncertis.numerics.linalg.dense import lu_solve_probability_scale

__all__ = ["CusumMonitor", "EwmaMonitor", "cusum_arl", "ewma_arl"]


class CusumMonitor:
    """Page's CUSUM on standardized observations.

    Args:
        k: Reference value (allowance), usually half the shift to detect.
        h: Decision threshold; a signal when a statistic reaches ``h``.
        target: Nominal mean of the baseline.
        scale: Baseline standard deviation, positive.
        two_sided: Also monitor decreases.

    Attributes:
        upper: Current ``C+``.
        lower: Current ``C-`` (always zero when one-sided).
        count: Observations processed.

    References:
        [EQ-MEAS-QC-011].

    """

    @_equation("EQ-MEAS-QC-011")
    def __init__(
        self,
        k: float,
        h: float,
        *,
        target: float = 0.0,
        scale: float = 1.0,
        two_sided: bool = True,
    ) -> None:
        """Validate and store the design.

        References:
            [EQ-MEAS-QC-011]. No mathematical equation is evaluated.

        """
        self.k = require_finite_real(k, name="k")
        self.h = require_finite_real(h, name="h")
        self.target = require_finite_real(target, name="target")
        self.scale = require_finite_real(scale, name="scale")
        if self.k < 0.0 or self.h <= 0.0 or self.scale <= 0.0:
            raise ValueError("need k >= 0, h > 0 and scale > 0")
        self.two_sided = two_sided
        self.reset()

    @_equation("EQ-MEAS-QC-011")
    def reset(self) -> None:
        """Return to the zero state.

        References:
            [EQ-MEAS-QC-011]. No mathematical equation is evaluated.

        """
        self.upper = 0.0
        self.lower = 0.0
        self.count = 0

    @_equation("EQ-MEAS-QC-011")
    def update(self, value: float) -> bool:
        """Process one observation.

        Args:
            value: Raw observation.

        Returns:
            ``True`` if a statistic is at or above ``h`` after this
            observation.

        References:
            [EQ-MEAS-QC-011].

        """
        z = (require_finite_real(value, name="value") - self.target) / self.scale
        self.upper = max(0.0, self.upper + z - self.k)
        if self.two_sided:
            self.lower = max(0.0, self.lower - z - self.k)
        self.count += 1
        return self.upper >= self.h or self.lower >= self.h

    @_equation("EQ-MEAS-QC-011")
    def run_length(self, values: Iterable[float]) -> int | None:
        """Return the number of observations up to the first signal.

        Args:
            values: Observations, consumed from the current state.

        Returns:
            The observation count at the first signal, or ``None``.

        References:
            [EQ-MEAS-QC-011].

        """
        for value in values:
            if self.update(value):
                return self.count
        return None


class EwmaMonitor:
    """Exponentially weighted moving average chart on standardized data.

    Args:
        smoothing: Weight ``lambda`` in ``(0, 1]`` of the newest observation.
        width: Limit width ``L`` in asymptotic standard deviations of the
            statistic, ``sqrt(lambda / (2 - lambda))``.
        target: Nominal mean of the baseline.
        scale: Baseline standard deviation, positive.

    Attributes:
        value: Current statistic ``y_t`` (starts at zero).
        count: Observations processed.

    References:
        [EQ-MEAS-QC-011].

    """

    @_equation("EQ-MEAS-QC-011")
    def __init__(
        self,
        smoothing: float,
        width: float,
        *,
        target: float = 0.0,
        scale: float = 1.0,
    ) -> None:
        """Validate and store the design.

        References:
            [EQ-MEAS-QC-011]. No mathematical equation is evaluated.

        """
        self.smoothing = require_finite_real(smoothing, name="smoothing")
        self.width = require_finite_real(width, name="width")
        self.target = require_finite_real(target, name="target")
        self.scale = require_finite_real(scale, name="scale")
        if not 0.0 < self.smoothing <= 1.0 or self.width <= 0.0 or self.scale <= 0.0:
            raise ValueError("need 0 < smoothing <= 1, width > 0 and scale > 0")
        self.limit = self.width * math.sqrt(self.smoothing / (2.0 - self.smoothing))
        self.reset()

    @_equation("EQ-MEAS-QC-011")
    def reset(self) -> None:
        """Return to the zero state.

        References:
            [EQ-MEAS-QC-011]. No mathematical equation is evaluated.

        """
        self.value = 0.0
        self.count = 0

    @_equation("EQ-MEAS-QC-011")
    def update(self, value: float) -> bool:
        """Process one observation.

        Args:
            value: Raw observation.

        Returns:
            ``True`` if ``|y_t|`` is at or above the limit.

        References:
            [EQ-MEAS-QC-011].

        """
        z = (require_finite_real(value, name="value") - self.target) / self.scale
        lam = self.smoothing
        self.value = lam * z + (1.0 - lam) * self.value
        self.count += 1
        return abs(self.value) >= self.limit

    @_equation("EQ-MEAS-QC-011")
    def run_length(self, values: Iterable[float]) -> int | None:
        """Return the number of observations up to the first signal.

        Args:
            values: Observations, consumed from the current state.

        Returns:
            The observation count at the first signal, or ``None``.

        References:
            [EQ-MEAS-QC-011].

        """
        for value in values:
            if self.update(value):
                return self.count
        return None


@_equation("EQ-MEAS-QC-012")
def _solve_arl(matrix: Sequence[Sequence[float]]) -> float:
    """Solve ``(I - P) L = 1`` and return the first component.

    Args:
        matrix: Substochastic transition matrix ``P`` among the cells.

    Returns:
        ``L[0]``; for the CUSUM state 0 is the zero state.

    References:
        [EQ-MEAS-QC-012]. Evaluates ``L = (I - P)^{-1} 1``.

    """
    size = len(matrix)
    system = tuple(
        tuple((1.0 if i == j else 0.0) - matrix[i][j] for j in range(size))
        for i in range(size)
    )
    return float(lu_solve_probability_scale(system, (1.0,) * size)[0])


@_equation("EQ-MEAS-QC-012")
def _cusum_cell(value: float, width: float, cells: int) -> int:
    """Return the cell of a nonnegative CUSUM value, clipping below at zero.

    Args:
        value: Statistic value strictly below ``h``.
        width: Cell width ``w``.
        cells: Number of cells ``N``.

    Returns:
        Index ``j`` with ``(j - 1/2) w <= value < (j + 1/2) w``.

    References:
        [EQ-MEAS-QC-012]. No mathematical equation is evaluated.

    """
    if value < 0.5 * width:
        return 0
    return min(cells - 1, int(math.floor(value / width + 0.5)))


@_equation("EQ-MEAS-QC-012")
@_scientific_method(
    "uncertis.cusum_arl", operation="measurement.quality_control.average_run_length"
)
def cusum_arl(
    k: float,
    h: float,
    *,
    shift: float = 0.0,
    n_states: int | None = None,
    two_sided: bool = False,
) -> float:
    """Average run length of the CUSUM by the Brook-Evans Markov chain.

    The interval ``[0, h)`` is cut into ``N`` cells of width
    ``w = 2 h / (2 N - 1)``, cell 0 being ``[0, w/2)`` and cell ``j`` being
    ``[(j - 1/2) w, (j + 1/2) w)``; every cell is represented by ``j w`` and
    the signal is an absorbing state. The one-sided chain has ``N`` states;
    the two-sided chain tracks ``(C+, C-)`` jointly with ``N^2`` states, so
    keep ``n_states`` modest there (the cost grows as ``N^6``).

    Args:
        k: Reference value, ``>= 0``.
        h: Threshold, ``> 0``.
        shift: Mean ``delta`` of the independent unit-variance standardized
            observations; for the one-sided chain a positive shift moves
            towards the signal.
        n_states: Cells per statistic; default 100 one-sided, 16 two-sided.
        two_sided: Use the joint two-sided chain.

    Returns:
        The ARL starting from zero statistics.

    Raises:
        ValueError: If a parameter is out of range or the system is singular.

    References:
        [EQ-MEAS-QC-012].

    """
    k = require_finite_real(k, name="k")
    h = require_finite_real(h, name="h")
    delta = require_finite_real(shift, name="shift")
    if k < 0.0 or h <= 0.0:
        raise ValueError("need k >= 0 and h > 0")
    n = (16 if two_sided else 100) if n_states is None else n_states
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n_states must be a positive integer")
    w = 2.0 * h / (2 * n - 1)
    if not two_sided:
        rows = []
        for i in range(n):
            upper = [_phi((j + 0.5) * w - i * w + k - delta) for j in range(n)]
            rows.append([upper[0], *(upper[j] - upper[j - 1] for j in range(1, n))])
        return _solve_arl(rows)
    edges = [(c - 0.5) * w for c in range(1, n + 1)]
    size = n * n
    rows2 = [[0.0] * size for _ in range(size)]
    for i in range(n):
        for j in range(n):
            a, b = i * w, j * w
            cuts = sorted([e - a + k for e in edges] + [b - k - e for e in edges])
            bounds = [-math.inf, *cuts, math.inf]
            row = rows2[i * n + j]
            for lo, hi in pairwise(bounds):
                if hi - lo <= 0.0:
                    continue
                mid = _interval_point(lo, hi)
                up = a + mid - k
                down = b - mid - k
                if up >= h or down >= h:
                    continue
                ci = _cusum_cell(up, w, n)
                cj = _cusum_cell(down, w, n)
                prob = _phi(hi - delta) - _phi(lo - delta)
                row[ci * n + cj] += prob
    return _solve_arl(rows2)


@_equation("EQ-MEAS-QC-012")
def _interval_point(lo: float, hi: float) -> float:
    """Return a point strictly inside an interval with possibly infinite ends.

    Args:
        lo: Lower end, possibly ``-inf``.
        hi: Upper end, possibly ``inf``.

    Returns:
        The midpoint, or one unit beyond the finite end.

    References:
        [EQ-MEAS-QC-012]. No mathematical equation is evaluated.

    """
    if math.isinf(lo):
        return hi - 1.0
    if math.isinf(hi):
        return lo + 1.0
    return 0.5 * (lo + hi)


@_equation("EQ-MEAS-QC-012")
@_scientific_method(
    "uncertis.ewma_arl", operation="measurement.quality_control.average_run_length"
)
def ewma_arl(
    smoothing: float,
    width: float,
    *,
    shift: float = 0.0,
    n_states: int = 101,
) -> float:
    """Average run length of the EWMA chart by the Brook-Evans Markov chain.

    The in-control band ``(-H, H)`` with ``H = L sqrt(lambda / (2 - lambda))``
    is cut into an odd number ``N`` of cells of width ``2 H / N``, every cell
    represented by its centre, and the chain starts in the middle cell
    (``y_0 = 0``). For ``lambda = 1`` the chart is a Shewhart chart and the
    result equals ``1 / P(|z| >= L)`` for any ``N``.

    Args:
        smoothing: ``lambda`` in ``(0, 1]``.
        width: ``L > 0``.
        shift: Mean of the independent unit-variance standardized
            observations (either sign; the chart is symmetric).
        n_states: Odd number of cells.

    Returns:
        The ARL.

    Raises:
        ValueError: If a parameter is out of range or ``n_states`` is even.

    References:
        [EQ-MEAS-QC-012].

    """
    lam = require_finite_real(smoothing, name="smoothing")
    big_l = require_finite_real(width, name="width")
    delta = require_finite_real(shift, name="shift")
    if not 0.0 < lam <= 1.0 or big_l <= 0.0:
        raise ValueError("need 0 < smoothing <= 1 and width > 0")
    n = n_states
    if isinstance(n, bool) or not isinstance(n, int) or n < 1 or n % 2 == 0:
        raise ValueError("n_states must be an odd positive integer")
    half = big_l * math.sqrt(lam / (2.0 - lam))
    w = 2.0 * half / n
    centres = [-half + (j + 0.5) * w for j in range(n)]
    rows = []
    for c in centres:
        base = (1.0 - lam) * c
        cdf = [_phi((-half + j * w - base) / lam - delta) for j in range(n + 1)]
        rows.append([cdf[j + 1] - cdf[j] for j in range(n)])
    size = len(rows)
    system = tuple(
        tuple((1.0 if i == j else 0.0) - rows[i][j] for j in range(size))
        for i in range(size)
    )
    return float(lu_solve_probability_scale(system, (1.0,) * size)[(n - 1) // 2])
