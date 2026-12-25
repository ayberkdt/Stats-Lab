"""Betting and empirical-Bernstein confidence sequences, and a t e-process.

Two families of anytime-valid constructions that
:mod:`uncertis.measurement.design.sequential.confidence_sequences` leaves out:

- **confidence sequences for the mean of observations in [0, 1]** of
  [REF-WAUDBY-SMITH-RAMDAS-2024]: the predictable plug-in Hoeffding
  sequence (Proposition 1), the predictable plug-in empirical-Bernstein
  sequence (Theorem 2, closed form) with its fixed-time interval
  (Remark 1), and the hedged capital (betting) sequence (Theorem 3), whose
  set ``{m : K_t(m) < 1/alpha}`` is found on a grid of candidate means
  [EQ-MEAS-PLAN-030], [EQ-MEAS-PLAN-031], [EQ-MEAS-PLAN-032];
- **the scale-invariant t-test martingale** for a Gaussian mean with
  unknown variance of [REF-WANG-RAMDAS-2024-TTEST] (Theorem 4.9) and its
  closed-form confidence sequence, equations (36) and (37)
  [EQ-MEAS-PLAN-033], [EQ-MEAS-PLAN-034], with the tuning scale of
  equations (38) and (39) [EQ-MEAS-PLAN-035].

Every result is a path: the interval after one, two, ... observations. A
running intersection is taken by default because the intersection of
sequences that are all valid at once is again valid.

Not implemented: the derandomisation by permutation, the one-sided and
universal-inference t e-processes of Theorems 3.2 and 3.4 of the t-test paper (related
e-processes are in :mod:`uncertis.measurement.design.universal_inference.normal_mean`
and :mod:`uncertis.measurement.design.universal_inference.one_sided`) and the exact
minimiser of the radius over the mixing scale ``c`` (equation (38) is only an
approximation). Sampling without replacement (Theorem 4) is in
:mod:`uncertis.measurement.design.sequential.betting_without_replacement`; the
grid-Kelly and GRAPA bets of the paper's appendix are in
:mod:`uncertis.measurement.design.sequential.betting_variants` and
:mod:`uncertis.measurement.design.sequential.betting_without_replacement`.

References:
    [REF-WAUDBY-SMITH-RAMDAS-2024], [REF-WANG-RAMDAS-2024-TTEST],
    [REF-HOWARD-ETAL-2021].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._checks import count_at_least as _count
from uncertis.core._checks import known_number
from uncertis.measurement.design.sequential.confidence_sequences import _open_alpha

__all__ = [
    "BettingSequence",
    "empirical_bernstein_bets",
    "empirical_bernstein_confidence_sequence",
    "empirical_bernstein_log_supermartingale",
    "gaussian_t_confidence_sequence",
    "gaussian_t_log_e_process",
    "gaussian_t_tuned_radius_factor",
    "gaussian_t_tuning_scale",
    "hedged_capital_confidence_sequence",
    "hedged_capital_log_process",
    "hoeffding_bets",
    "hoeffding_confidence_sequence",
]

_MAX_GRID = 100_000
_NEG_INF = float("-inf")


# ------------------------------------------------------------ validation


@_source("REF-WAUDBY-SMITH-RAMDAS-2024", where=None, relation="background")
def _unit_sample(observations: Sequence[float]) -> tuple[float, ...]:
    """Return the observations as floats, each checked to lie in ``[0, 1]``.

    Args:
        observations: Candidate readings.

    Returns:
        The readings as a tuple.

    Raises:
        ValueError: If there are none or one lies outside ``[0, 1]``.

    References:
        [REF-WAUDBY-SMITH-RAMDAS-2024]. No mathematical equation is
        evaluated.

    """
    if len(observations) < 1:
        raise ValueError("at least one observation is required")
    out = tuple(require_finite_real(x, name="observation") for x in observations)
    if any(not 0.0 <= x <= 1.0 for x in out):
        raise ValueError("observations must lie in [0, 1]")
    return out


@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv:2010.09686, Section 3, Eq. (15)",
    review="equation_read",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
def _truncation(value: float) -> float:
    """Return the bet truncation level ``c`` checked to lie in ``(0, 1)``.

    Args:
        value: Candidate level (the paper suggests 1/2 or 3/4).

    Returns:
        The level.

    Raises:
        ValueError: If it is not strictly between 0 and 1.

    References:
        [REF-WAUDBY-SMITH-RAMDAS-2024, arXiv:2010.09686, Section 3, Eq. (15)]. No
        mathematical equation is evaluated.

    """
    level = require_finite_real(value, name="c")
    if not 0.0 < level < 1.0:
        raise ValueError("c must lie strictly between 0 and 1")
    return level


# ------------------------------------------------------------ result type


@dataclass(frozen=True)
class BettingSequence:
    """A confidence sequence: the interval after each observation.

    Args:
        method: Name of the construction.
        alpha: Miscoverage level.
        lower: Lower end after ``t = 1, ..., n`` observations.
        upper: Upper end after ``t = 1, ..., n`` observations.
        bets: The predictable bet ``lambda_t`` used at each step, or an
            empty tuple when the construction has none.
        grid_size: Number ``g`` of grid cells for a grid inversion
            (candidates ``j / g``), or ``None`` for a closed form.
        running_intersection: Whether the ends are running intersections.

    References:
        [EQ-MEAS-PLAN-031], [EQ-MEAS-PLAN-032], [EQ-MEAS-PLAN-034].

    """

    method: str
    alpha: float
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    bets: tuple[float, ...]
    grid_size: int | None
    running_intersection: bool

    @property
    @_equation("EQ-MEAS-PLAN-031")
    def n(self) -> int:
        """Return the number of observations.

        Returns:
            The length of the path.

        References:
            [EQ-MEAS-PLAN-031]. No mathematical equation is evaluated.

        """
        return len(self.lower)

    @property
    @_equation("EQ-MEAS-PLAN-031")
    def widths(self) -> tuple[float, ...]:
        """Return the interval width after each observation.

        Returns:
            ``upper_t - lower_t`` for each ``t`` (infinite when an end is
            infinite).

        References:
            [EQ-MEAS-PLAN-031].

        """
        return tuple(u - lo for lo, u in zip(self.lower, self.upper, strict=True))

    @_equation("EQ-MEAS-PLAN-031")
    def interval(self, t: int | None = None) -> tuple[float, float]:
        """Return the interval after ``t`` observations (default: the last).

        Args:
            t: One-based index, or ``None`` for the last observation.

        Returns:
            ``(lower_t, upper_t)``.

        Raises:
            ValueError: If ``t`` is outside ``1..n``.

        References:
            [EQ-MEAS-PLAN-031]. No mathematical equation is evaluated.

        """
        k = self.n if t is None else _count(t, "t", 1)
        if k > self.n:
            raise ValueError("t exceeds the number of observations")
        return self.lower[k - 1], self.upper[k - 1]

    @_equation("EQ-MEAS-PLAN-031")
    def covers(self, value: float) -> bool:
        """Return whether ``value`` lies in the interval at every time.

        Args:
            value: Candidate mean.

        Returns:
            ``True`` when ``lower_t <= value <= upper_t`` for all ``t``.

        Raises:
            ValueError: If a number is missing.

        References:
            [EQ-MEAS-PLAN-031]. No mathematical equation is evaluated.

        """
        known_number(value, "value")
        return all(
            lo <= value <= u for lo, u in zip(self.lower, self.upper, strict=True)
        )


# ------------------------------------------------------------ predictable bets


@_equation("EQ-MEAS-PLAN-030")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv v7, Section 3.1, Proposition 1",
    review="equation_read",
    relation="background",
    note="The source gives the predictable plug-in Hoeffding tuning schedule.",
)
@_scientific_method(
    "uncertis.hoeffding_bets", operation="stats.inference.predictable_bet_schedule"
)
def hoeffding_bets(n: int, alpha: float = 0.05) -> tuple[float, ...]:
    """Return the predictable Hoeffding plug-in ``lambda_t``, ``t = 1..n``.

    ``lambda_t = min(sqrt(8 log(2/alpha) / (t log(t + 1))), 1)``, equation
    (12) of [REF-WAUDBY-SMITH-RAMDAS-2024]. It does not depend on the data.

    Args:
        n: Number of steps, at least one.
        alpha: Level in ``(0, 1)``.

    Returns:
        The bets ``lambda_1, ..., lambda_n``.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-030], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    count = _count(n, "n", 1)
    level = _open_alpha(alpha)
    top = 8.0 * math.log(2.0 / level)
    return tuple(
        min(math.sqrt(top / (t * math.log(t + 1.0))), 1.0) for t in range(1, count + 1)
    )


@_equation("EQ-MEAS-PLAN-030")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv:2010.09686, Eq. (26)",
    review="locator_checked",
    relation="background",
    note=(
        "Locator read in the archived arXiv copy. Earlier locator: Equations (12), "
        "(15), (16), (26) and (27)."
    ),
)
def _regularised_moments(x: tuple[float, ...]) -> tuple[list[float], list[float]]:
    """Return the predictable ``mu_hat_{t-1}`` and ``sigma2_hat_{t-1}``.

    ``mu_hat_t = (1/2 + sum_{i<=t} X_i) / (t + 1)`` and
    ``sigma2_hat_t = (1/4 + sum_{i<=t} (X_i - mu_hat_i)^2) / (t + 1)``, with
    ``mu_hat_0 = 1/2`` and ``sigma2_hat_0 = 1/4`` (equations (15) and (26)).

    Args:
        x: Observations in ``[0, 1]``.

    Returns:
        Two lists of length ``n``: the values at index ``t - 1`` are
        ``mu_hat_{t-1}`` and ``sigma2_hat_{t-1}``.

    References:
        [EQ-MEAS-PLAN-030], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    mu_prev = 0.5
    var_prev = 0.25
    mus: list[float] = []
    variances: list[float] = []
    total = 0.5
    sq = 0.25
    for t, v in enumerate(x, start=1):
        mus.append(mu_prev)
        variances.append(var_prev)
        total += v
        mu_prev = total / (t + 1.0)
        sq += (v - mu_prev) ** 2
        var_prev = sq / (t + 1.0)
    return mus, variances


@_equation("EQ-MEAS-PLAN-030")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="Equations (12), (15), (16), (26) and (27)",
    relation="background",
)
def _plugin_bets(
    x: tuple[float, ...], alpha: float, horizon: int | None
) -> list[float]:
    """Return the untruncated bets of equation (15), or (16) with a horizon.

    Args:
        x: Observations in ``[0, 1]``.
        alpha: Level in ``(0, 1)``.
        horizon: Planned sample size ``n``, or ``None`` for time-uniform.

    Returns:
        ``sqrt(2 log(2/alpha) / (sigma2_hat_{t-1} t log(1+t)))``, or with a
        horizon ``sqrt(2 log(2/alpha) / (n sigma2_hat_{t-1}))``, for each
        ``t``.

    References:
        [EQ-MEAS-PLAN-030], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    n_plan = None if horizon is None else _count(horizon, "horizon", 1)
    _, variances = _regularised_moments(x)
    top = 2.0 * math.log(2.0 / alpha)
    out: list[float] = []
    for t, var in enumerate(variances, start=1):
        if n_plan is None:
            out.append(math.sqrt(top / (var * t * math.log(1.0 + t))))
        else:
            out.append(math.sqrt(top / (n_plan * var)))
    return out


@_equation("EQ-MEAS-PLAN-030")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv v7, Section 3.2, Theorem 2",
    review="equation_read",
    relation="background",
    note="Gives the predictable variance-based plug-in bet.",
)
@_scientific_method(
    "uncertis.empirical_bernstein_bets",
    operation="stats.inference.betting_bet_sequence",
)
def empirical_bernstein_bets(
    observations: Sequence[float],
    alpha: float = 0.05,
    *,
    c: float = 0.5,
    horizon: int | None = None,
) -> tuple[float, ...]:
    """Return the recommended empirical-Bernstein plug-in bets ``lambda_t``.

    Time-uniform (equation (15)):
    ``lambda_t = min(sqrt(2 log(2/alpha) / (sigma2_hat_{t-1} t log(1+t))), c)``.
    With a ``horizon`` ``n`` (fixed-time interval, equation (16)):
    ``lambda_t = min(sqrt(2 log(2/alpha) / (n sigma2_hat_{t-1})), c)``. The
    bet at step ``t`` uses only ``X_1, ..., X_{t-1}``, so it is predictable.

    Args:
        observations: Readings in ``[0, 1]``, in time order.
        alpha: Level in ``(0, 1)``.
        c: Truncation level in ``(0, 1)``; the paper suggests 1/2 or 3/4.
        horizon: Planned sample size ``n`` for the fixed-time bets, or
            ``None`` for the time-uniform bets.

    Returns:
        The bets ``lambda_1, ..., lambda_n``.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-030], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    x = _unit_sample(observations)
    level = _open_alpha(alpha)
    cap = _truncation(c)
    raw = _plugin_bets(x, level, horizon)
    return tuple(min(b, cap) for b in raw)


# ------------------------------------------------------------ closed forms


@_equation("EQ-MEAS-PLAN-031")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv:2010.09686, Eq. (14)",
    review="locator_checked",
    relation="background",
    note=(
        "Locator read in the archived arXiv copy. Earlier locator: Equations (11) to "
        "(16) and Remark 1."
    ),
)
def _psi_e(lam: float) -> float:
    """Return ``psi_E(lambda) = (-log(1 - lambda) - lambda) / 4``.

    Args:
        lam: Value in ``[0, 1)``.

    Returns:
        ``psi_E(lambda)``, equation (14) of the paper.

    References:
        [EQ-MEAS-PLAN-031], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    return (-math.log1p(-lam) - lam) / 4.0


@_equation("EQ-MEAS-PLAN-031")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv:2010.09686, Theorem 2",
    review="locator_checked",
    relation="background",
    note=(
        "Locator read in the archived arXiv copy. Earlier locator: Equations (11) to "
        "(16) and Remark 1."
    ),
)
def _closed_form_path(
    x: tuple[float, ...],
    bets: Sequence[float],
    penalties: Sequence[float],
    alpha: float,
    method: str,
    intersect: bool,
) -> BettingSequence:
    """Assemble ``sum(lam X) / sum(lam) +- (log(2/alpha) + sum(pen)) / sum(lam)``.

    Args:
        x: Observations in ``[0, 1]``.
        bets: Predictable bets ``lambda_i``.
        penalties: Per-step penalties (``lambda^2/8`` for Hoeffding,
            ``v_i psi_E(lambda_i)`` for empirical Bernstein).
        alpha: Level.
        method: Name stored in the result.
        intersect: Whether to take running intersections (with ``[0, 1]``).

    Returns:
        The confidence sequence.

    References:
        [EQ-MEAS-PLAN-031], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    log_term = math.log(2.0 / alpha)
    sum_lam = 0.0
    sum_lx = 0.0
    sum_pen = 0.0
    lows: list[float] = []
    ups: list[float] = []
    lo_run = 0.0
    up_run = 1.0
    for v, lam, pen in zip(x, bets, penalties, strict=True):
        sum_lam += lam
        sum_lx += lam * v
        sum_pen += pen
        centre = sum_lx / sum_lam
        half = (log_term + sum_pen) / sum_lam
        lo, up = centre - half, centre + half
        if intersect:
            lo_run = max(lo_run, lo)
            up_run = min(up_run, up)
            lo, up = lo_run, up_run
        lows.append(lo)
        ups.append(up)
    return BettingSequence(
        method, alpha, tuple(lows), tuple(ups), tuple(bets), None, intersect
    )


@_equation("EQ-MEAS-PLAN-031")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv v7, Section 3.1, Proposition 1",
    review="equation_read",
    relation="background",
    note="States the predictable plug-in Hoeffding sequence.",
)
@_scientific_method(
    "uncertis.hoeffding_confidence_sequence",
    operation="stats.inference.confidence_sequence",
)
def hoeffding_confidence_sequence(
    observations: Sequence[float],
    alpha: float = 0.05,
    *,
    running_intersection: bool = True,
) -> BettingSequence:
    """Return the predictable plug-in Hoeffding confidence sequence (PrPl-H).

    With the bets of :func:`hoeffding_bets`, the interval after ``t``
    observations is
    ``sum lambda_i X_i / sum lambda_i +- (log(2/alpha) + sum lambda_i^2/8) /
    sum lambda_i``, a ``(1 - alpha)`` confidence sequence for the mean of
    observations in ``[0, 1]`` (Proposition 1 of
    [REF-WAUDBY-SMITH-RAMDAS-2024]). Ends are clipped to ``[0, 1]`` through
    the running intersection, because the mean lies in ``[0, 1]``.

    Args:
        observations: Readings in ``[0, 1]``, in time order.
        alpha: Level in ``(0, 1)``.
        running_intersection: Intersect the sets over time (valid, tighter).

    Returns:
        The confidence sequence.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-031], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    x = _unit_sample(observations)
    level = _open_alpha(alpha)
    bets = hoeffding_bets(len(x), level)
    penalties = [lam * lam / 8.0 for lam in bets]
    return _closed_form_path(x, bets, penalties, level, "prpl-h", running_intersection)


@_equation("EQ-MEAS-PLAN-030")
@_equation("EQ-MEAS-PLAN-031")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv v7, Section 3.2, Theorem 2",
    review="equation_read",
    relation="background",
    note=(
        "States the predictable plug-in empirical-Bernstein confidence "
        "sequence."
    ),
)
@_scientific_method(
    "uncertis.empirical_bernstein_confidence_sequence",
    operation="stats.inference.confidence_sequence",
)
def empirical_bernstein_confidence_sequence(
    observations: Sequence[float],
    alpha: float = 0.05,
    *,
    c: float = 0.5,
    horizon: int | None = None,
    running_intersection: bool = True,
) -> BettingSequence:
    """Return the predictable plug-in empirical-Bernstein sequence (PrPl-EB).

    With ``v_i = 4 (X_i - mu_hat_{i-1})^2`` and ``psi_E`` of
    :func:`empirical_bernstein_bets`'s family, the interval after ``t``
    observations is ``sum lambda_i X_i / sum lambda_i +- (log(2/alpha) +
    sum v_i psi_E(lambda_i)) / sum lambda_i`` (Theorem 2 of
    [REF-WAUDBY-SMITH-RAMDAS-2024]). With ``horizon = n`` the bets are those
    of equation (16) and the last interval is the fixed-time interval
    PrPl-EB-CI of Remark 1, valid at the single time ``n``.

    Args:
        observations: Readings in ``[0, 1]``, in time order.
        alpha: Level in ``(0, 1)``.
        c: Bet truncation level in ``(0, 1)``.
        horizon: Planned sample size for the fixed-time interval, or
            ``None`` for the time-uniform sequence.
        running_intersection: Intersect the sets over time.

    Returns:
        The confidence sequence.

    Raises:
        ValueError: If an argument is out of range, or ``horizon`` is
            smaller than the number of observations.

    References:
        [EQ-MEAS-PLAN-030], [EQ-MEAS-PLAN-031],
        [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    x = _unit_sample(observations)
    level = _open_alpha(alpha)
    if horizon is not None and _count(horizon, "horizon", 1) < len(x):
        raise ValueError("horizon must be at least the number of observations")
    bets = empirical_bernstein_bets(x, level, c=c, horizon=horizon)
    mus, _ = _regularised_moments(x)
    penalties = [
        4.0 * (v - mu) ** 2 * _psi_e(lam)
        for v, mu, lam in zip(x, mus, bets, strict=True)
    ]
    name = "prpl-eb" if horizon is None else "prpl-eb-ci"
    return _closed_form_path(x, bets, penalties, level, name, running_intersection)


@_equation("EQ-MEAS-PLAN-031")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv v7, Section 3.2, Eq. (13) and Theorem 2",
    review="equation_read",
    relation="background",
    note=(
        "The implementation sums the logarithmic increments of the predictable "
        "plug-in process."
    ),
)
@_scientific_method(
    "uncertis.empirical_bernstein_log_supermartingale",
    operation="stats.inference.log_test_supermartingale",
)
def empirical_bernstein_log_supermartingale(
    observations: Sequence[float],
    m: float,
    alpha: float = 0.05,
    *,
    c: float = 0.5,
    horizon: int | None = None,
) -> tuple[float, ...]:
    """Return ``log M_t^{PrPl-EB}(m)`` after each observation.

    ``M_t(m) = exp(sum_i lambda_i (X_i - m) - v_i psi_E(lambda_i))`` of
    equation (13); under a mean ``m`` it is a test supermartingale, so
    ``P(M_t(m) >= 1/alpha for some t) <= alpha``.

    Args:
        observations: Readings in ``[0, 1]``.
        m: Candidate mean in ``[0, 1]``.
        alpha: Level used only to set the bets.
        c: Bet truncation level in ``(0, 1)``.
        horizon: Planned sample size for the fixed-time bets, or ``None``.

    Returns:
        ``log M_1(m), ..., log M_n(m)``.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-031], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    x = _unit_sample(observations)
    mean = require_finite_real(m, name="m")
    if not 0.0 <= mean <= 1.0:
        raise ValueError("m must lie in [0, 1]")
    bets = empirical_bernstein_bets(x, alpha, c=c, horizon=horizon)
    mus, _ = _regularised_moments(x)
    total = 0.0
    out: list[float] = []
    for v, mu, lam in zip(x, mus, bets, strict=True):
        total += lam * (v - mean) - 4.0 * (v - mu) ** 2 * _psi_e(lam)
        out.append(total)
    return tuple(out)


# ------------------------------------------------------------ hedged capital


@_equation("EQ-MEAS-PLAN-032")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="Equations (23) to (27), Theorem 3, Remark 3 and Lemma 2",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
def _hedged_setup(
    observations: Sequence[float],
    alpha: float,
    theta: float,
    c: float,
    horizon: int | None,
) -> tuple[tuple[float, ...], float, float, float, tuple[float, ...]]:
    """Validate the arguments of the hedged capital process and draw the bets.

    The bet ``lambda_tilde_t`` is that of equation (26), or (27) with a
    horizon; the side-specific bets ``min(lambda_tilde, c/m)`` and
    ``min(lambda_tilde, c/(1-m))`` are formed in the callers.

    Args:
        observations: Readings in ``[0, 1]``.
        alpha: Level.
        theta: Capital split in ``(0, 1)``.
        c: Truncation level in ``(0, 1)``.
        horizon: Planned sample size or ``None``.

    Returns:
        The readings, the level, ``theta``, ``c`` and the bets.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-032], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    x = _unit_sample(observations)
    level = _open_alpha(alpha)
    split = require_finite_real(theta, name="theta")
    if not 0.0 < split < 1.0:
        raise ValueError("theta must lie strictly between 0 and 1")
    cap = _truncation(c)
    if horizon is not None and _count(horizon, "horizon", 1) < len(x):
        raise ValueError("horizon must be at least the number of observations")
    # The cap c/m is applied per candidate m by the callers.
    return x, level, split, cap, tuple(_plugin_bets(x, level, horizon))


@_equation("EQ-MEAS-PLAN-032")
def _log_mix(a: float, b: float) -> float:
    """Return ``log(exp(a) + exp(b))`` without overflow.

    Args:
        a: First log value.
        b: Second log value.

    Returns:
        The log of the sum.

    References:
        [EQ-MEAS-PLAN-032]. No mathematical equation is evaluated.

    """
    top = max(a, b)
    if top == _NEG_INF:
        return _NEG_INF
    return top + math.log(math.exp(a - top) + math.exp(b - top))


@_equation("EQ-MEAS-PLAN-032")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv v7, Section 4, Theorem 3",
    review="equation_read",
    relation="background",
    note=(
        "The source defines the hedged positive and negative betting capitals "
        "and their combination."
    ),
)
@_scientific_method(
    "uncertis.hedged_capital_log_process",
    operation="stats.inference.bounded_mean_betting_process",
)
def hedged_capital_log_process(
    observations: Sequence[float],
    m: float,
    alpha: float = 0.05,
    *,
    theta: float = 0.5,
    c: float = 0.5,
    horizon: int | None = None,
    combine: str = "max",
) -> tuple[float, ...]:
    """Return ``log K_t^{+-}(m)`` of the hedged capital process.

    ``K_t^+(m) = prod (1 + lambda_i^+(m) (X_i - m))`` bets that the mean
    exceeds ``m``, ``K_t^-(m) = prod (1 - lambda_i^-(m) (X_i - m))`` that it
    is below, with ``lambda_i^+(m) = min(lambda_tilde_i, c/m)`` and
    ``lambda_i^-(m) = min(lambda_tilde_i, c/(1-m))`` (equation (25)) and
    ``lambda_tilde_i`` from equation (26) or (27). The hedged process is
    ``max(theta K^+, (1 - theta) K^-)`` (equation (24), ``combine="max"``)
    or the convex combination ``theta K^+ + (1 - theta) K^-``
    (``combine="mixture"``, which Theorem 3 states is tighter). Under mean
    ``m`` both are bounded by a test martingale.

    Args:
        observations: Readings in ``[0, 1]``.
        m: Candidate mean in ``[0, 1]``.
        alpha: Level used only to set the bets.
        theta: Capital split in ``(0, 1)`` (the paper's default is 1/2).
        c: Truncation level in ``(0, 1)``.
        horizon: Planned sample size for the fixed-time bets, or ``None``.
        combine: ``"max"`` or ``"mixture"``.

    Returns:
        The log of the hedged process after each observation.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-032], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    if combine not in ("max", "mixture"):
        raise ValueError("combine must be 'max' or 'mixture'")
    x, _, split, cap, bets = _hedged_setup(observations, alpha, theta, c, horizon)
    mean = require_finite_real(m, name="m")
    if not 0.0 <= mean <= 1.0:
        raise ValueError("m must lie in [0, 1]")
    cap_up = cap / mean if mean > 0.0 else math.inf
    cap_dn = cap / (1.0 - mean) if mean < 1.0 else math.inf
    log_p = 0.0
    log_n = 0.0
    log_th = math.log(split)
    log_rest = math.log1p(-split)
    out: list[float] = []
    for v, lam in zip(x, bets, strict=True):
        log_p += math.log1p(min(lam, cap_up) * (v - mean))
        log_n += math.log1p(-min(lam, cap_dn) * (v - mean))
        a, b = log_th + log_p, log_rest + log_n
        out.append(max(a, b) if combine == "max" else _log_mix(a, b))
    return tuple(out)


@_equation("EQ-MEAS-PLAN-032")
@_source(
    "REF-WAUDBY-SMITH-RAMDAS-2024",
    where="arXiv v7, Section 4, Theorem 3",
    review="equation_read",
    relation="background",
    note="Inverts the hedged capital process at the reciprocal alpha threshold.",
)
@_scientific_method(
    "uncertis.hedged_capital_confidence_sequence",
    operation="stats.inference.bounded_mean_confidence_sequence",
)
def hedged_capital_confidence_sequence(
    observations: Sequence[float],
    alpha: float = 0.05,
    *,
    theta: float = 0.5,
    c: float = 0.5,
    grid_size: int = 1000,
    horizon: int | None = None,
    combine: str = "max",
    running_intersection: bool = True,
) -> BettingSequence:
    """Return the hedged capital (betting) confidence sequence.

    The set ``B_t = {m in [0, 1] : K_t(m) < 1/alpha}`` of Theorem 3 of
    [REF-WAUDBY-SMITH-RAMDAS-2024] is an interval for each ``t`` and a
    ``(1 - alpha)`` confidence sequence. It has no closed form and is found
    on the grid ``m_j = j / g`` (``g = grid_size``, ``j = 0, ..., g``): the
    capital of every grid point is updated with each observation, and the
    set is the hull of the grid points with ``K_t(m_j) < 1/alpha``. A true
    endpoint may lie between grid points, so the hull is widened by one
    grid cell on each side (and clipped to ``[0, 1]``); the reported
    interval therefore contains ``B_t`` and its coverage is at least
    ``1 - alpha``, at the cost of at most ``2 / g`` of extra width. If no
    grid point passes, the cell around the grid point with the smallest
    capital is reported, by the quasiconvexity of ``K_t`` in ``m`` (Lemma
    2).

    Args:
        observations: Readings in ``[0, 1]``, in time order.
        alpha: Level in ``(0, 1)``.
        theta: Capital split in ``(0, 1)``.
        c: Truncation level in ``(0, 1)``.
        grid_size: Number of grid cells ``g``, at least 2 and at most
            100000. The cost is ``O(n g)``.
        horizon: Planned sample size for the fixed-time interval (the last
            interval is the hedged CI of Remark 3), or ``None``.
        combine: ``"max"`` (equation (24)) or ``"mixture"``.
        running_intersection: Intersect the sets over time.

    Returns:
        The confidence sequence; ``bets`` holds ``lambda_tilde_t``.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-032], [REF-WAUDBY-SMITH-RAMDAS-2024].

    """
    if combine not in ("max", "mixture"):
        raise ValueError("combine must be 'max' or 'mixture'")
    g = _count(grid_size, "grid_size", 2)
    if g > _MAX_GRID:
        raise ValueError("grid_size must not exceed 100000")
    x, level, split, cap, bets = _hedged_setup(observations, alpha, theta, c, horizon)
    grid = [j / g for j in range(g + 1)]
    cap_up = [cap / m if m > 0.0 else math.inf for m in grid]
    cap_dn = [cap / (1.0 - m) if m < 1.0 else math.inf for m in grid]
    log_p = [0.0] * (g + 1)
    log_n = [0.0] * (g + 1)
    log_th = math.log(split)
    log_rest = math.log1p(-split)
    threshold = math.log(1.0 / level)
    lows: list[float] = []
    ups: list[float] = []
    lo_run = 0.0
    up_run = 1.0
    for v, lam in zip(x, bets, strict=True):
        first = -1
        last = -1
        best = 0
        best_val = math.inf
        for j in range(g + 1):
            d = v - grid[j]
            log_p[j] += math.log1p(min(lam, cap_up[j]) * d)
            log_n[j] += math.log1p(-min(lam, cap_dn[j]) * d)
            a, b = log_th + log_p[j], log_rest + log_n[j]
            val = max(a, b) if combine == "max" else _log_mix(a, b)
            if val < best_val:
                best_val, best = val, j
            if val < threshold:
                if first < 0:
                    first = j
                last = j
        if first < 0:
            first = last = best
        lo = max(0.0, (first - 1) / g)
        up = min(1.0, (last + 1) / g)
        if running_intersection:
            lo_run = max(lo_run, lo)
            up_run = min(up_run, up)
            lo, up = lo_run, up_run
        lows.append(lo)
        ups.append(up)
    name = "hedged-" + combine if horizon is None else "hedged-ci-" + combine
    return BettingSequence(
        name, level, tuple(lows), tuple(ups), bets, g, running_intersection
    )


# ------------------------------------------------------------ Gaussian t


@_equation("EQ-MEAS-PLAN-033")
def _scaled_deviations(
    values: Sequence[float], centre: float
) -> tuple[list[float], int]:
    """Return the deviations from ``centre`` divided by a power of two.

    The exponent ``k`` makes the largest scaled magnitude lie in
    ``[0.5, 1)``; the deviations are the returned values times ``2**k``.
    Scaling by a power of two is exact, so sums of squares of the scaled
    values neither overflow nor lose their leading terms to underflow.

    Args:
        values: Finite readings.
        centre: Finite centre.

    Returns:
        The scaled deviations and ``k`` (zero when every deviation vanishes).

    Raises:
        ValueError: If a deviation overflows.

    References:
        [EQ-MEAS-PLAN-033]. No mathematical equation is evaluated.

    """
    deviations = [v - centre for v in values]
    if not all(math.isfinite(d) for d in deviations):
        raise ValueError("the readings are further apart than the largest float")
    peak = max(abs(d) for d in deviations)
    if peak == 0.0:
        return deviations, 0
    exponent = math.frexp(peak)[1]
    return [math.ldexp(d, -exponent) for d in deviations], exponent


@_equation("EQ-MEAS-PLAN-033")
@_source(
    "REF-WANG-RAMDAS-2024-TTEST",
    where="Theorem 4.9, equation (35)",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
def _shifted_sums(
    observations: Sequence[float], mu0: float
) -> list[tuple[int, float, float]]:
    """Return ``(n, S_n, V_n)`` of the readings shifted by ``mu0``, scaled.

    ``S_n = sum (X_i - mu0) / 2**k`` and ``V_n = sum (X_i - mu0)^2 / 4**k``
    for one power of two ``2**k`` near the largest deviation; both sums enter
    the e-process only through the ratio ``S_n^2 / V_n``, which does not
    depend on ``k``.

    Args:
        observations: Readings.
        mu0: Null mean.

    Returns:
        One triple per observation.

    Raises:
        ValueError: If there are no readings, the first reading equals
            ``mu0``, a deviation overflows, or the first deviation is smaller
            than the largest one by more than the range of a float.

    References:
        [EQ-MEAS-PLAN-033], [REF-WANG-RAMDAS-2024-TTEST].

    """
    if len(observations) < 1:
        raise ValueError("at least one observation is required")
    values = [require_finite_real(x, name="observation") for x in observations]
    if values[0] == mu0:
        raise ValueError("the first observation must differ from mu0")
    scaled, _ = _scaled_deviations(values, mu0)
    if scaled[0] == 0.0:
        raise ValueError(
            "the first observation is too close to mu0 compared with the later "
            "readings to be scaled together with them"
        )
    s = 0.0
    v = 0.0
    out: list[tuple[int, float, float]] = []
    for n, d in enumerate(scaled, start=1):
        s += d
        v += d * d
        out.append((n, s, v))
    return out


@_equation("EQ-MEAS-PLAN-033")
@_source(
    "REF-WANG-RAMDAS-2024-TTEST",
    where="Equation (35); Theorem 4.9",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
@_scientific_method(
    "uncertis.gaussian_t_log_e_process",
    operation="stats.inference.log_test_supermartingale",
)
def gaussian_t_log_e_process(
    observations: Sequence[float],
    mu0: float = 0.0,
    *,
    c: float = 1.0,
) -> tuple[float, ...]:
    """Return ``log G_n(c)``, the scale-invariant t-test martingale.

    With ``S_n = sum (X_i - mu0)`` and ``V_n = sum (X_i - mu0)^2``,
    ``G_n(c) = sqrt(c^2 / (n + c^2)) *
    ((n + c^2) V_n / ((n + c^2) V_n - S_n^2))^(n/2)``, equation (35) of
    [REF-WANG-RAMDAS-2024-TTEST] (Theorem 4.9; read from the text
    extraction). It is a test martingale with ``G_1 = 1`` for the null
    ``N(mu0, sigma^2)`` for every ``sigma > 0`` on the scale-invariant
    filtration generated by ``X_i - mu0`` up to the scale of the first
    reading, so ``P(G_n >= 1/alpha for some n) <= alpha``. This is an
    e-process for that reduced filtration, not for the filtration of the
    readings themselves. The sums are formed from the deviations
    ``X_i - mu0`` divided by a power of two, so the result is the same for
    readings and ``mu0`` of any magnitude and for a common shift of both.

    Args:
        observations: Readings in time order; the first must differ from
            ``mu0`` (a null event under a Gaussian law).
        mu0: Null mean.
        c: Prior-precision scale ``c > 0`` of the Gaussian mixture over the
            standardised mean; it does not affect validity.

    Returns:
        ``log G_1(c), ..., log G_n(c)``.

    Raises:
        ValueError: If an argument is out of range, the first reading equals
            ``mu0``, or the deviations from ``mu0`` cannot be scaled together
            (their range exceeds that of a float).

    References:
        [EQ-MEAS-PLAN-033], [REF-WANG-RAMDAS-2024-TTEST].

    """
    centre = require_finite_real(mu0, name="mu0")
    scale = require_finite_real(c, name="c")
    if scale <= 0.0:
        raise ValueError("c must be positive")
    sums = _shifted_sums(observations, centre)
    c2 = scale * scale
    out: list[float] = []
    for n, s, v in sums:
        a = (n + c2) * v
        out.append(0.5 * math.log(c2 / (n + c2)) + 0.5 * n * math.log(a / (a - s * s)))
    return tuple(out)


@_equation("EQ-MEAS-PLAN-034")
@_source(
    "REF-WANG-RAMDAS-2024-TTEST",
    where="Equations (36) and (37); Theorem 4.9",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
@_scientific_method(
    "uncertis.gaussian_t_confidence_sequence",
    operation="stats.inference.confidence_sequence",
)
def gaussian_t_confidence_sequence(
    observations: Sequence[float],
    alpha: float = 0.05,
    *,
    c: float = 1.0,
    running_intersection: bool = True,
) -> BettingSequence:
    """Return the closed-form confidence sequence for a Gaussian mean.

    ``mean_n +- radius_n`` with, writing ``u = (alpha^2 c^2 / (n + c^2))^(1/n)``,
    ``radius_n^2 = (n + c^2)(1 - u) / ((n + c^2) u - c^2) * (mean of X^2 -
    mean_n^2)``, equations (36) and (37) of [REF-WANG-RAMDAS-2024-TTEST]
    (Theorem 4.9). It is the set of ``mu0`` for which ``G_n(c) < 1/alpha``
    and covers the mean with probability at least ``1 - alpha`` at all
    times, for any unknown variance. When the denominator is not positive
    the interval is the whole line (for example at ``n = 1``). The running
    mean and variance are updated from the deviations of the readings about
    the first reading, divided by a power of two, so the bounds follow a
    common offset or unit of the readings to the rounding of the bounds
    themselves.

    Args:
        observations: Readings in time order.
        alpha: Level in ``(0, 1)``.
        c: Prior-precision scale ``c > 0``.
        running_intersection: Intersect the intervals over time.

    Returns:
        The confidence sequence (infinite ends where uninformative, and where
        the radius exceeds the largest float).

    Raises:
        ValueError: If an argument is out of range, there is no observation,
            or the readings are further apart than the largest float.

    References:
        [EQ-MEAS-PLAN-034], [REF-WANG-RAMDAS-2024-TTEST].

    """
    level = _open_alpha(alpha)
    scale = require_finite_real(c, name="c")
    if scale <= 0.0:
        raise ValueError("c must be positive")
    c2 = scale * scale
    values = [require_finite_real(x, name="observation") for x in observations]
    if not values:
        raise ValueError("at least one observation is required")
    reference = values[0]
    deviations, exponent = _scaled_deviations(values, reference)
    lows: list[float] = []
    ups: list[float] = []
    lo_run = -math.inf
    up_run = math.inf
    mean_dev = 0.0
    sum_sq = 0.0
    for n, dev in enumerate(deviations, start=1):
        step = dev - mean_dev
        mean_dev += step / n
        sum_sq += step * (dev - mean_dev)
        mean = reference + math.ldexp(mean_dev, exponent)
        spread = max(sum_sq / n, 0.0)
        u = (level * level * c2 / (n + c2)) ** (1.0 / n)
        den = (n + c2) * u - c2
        radius = math.inf
        if den > 0.0:
            try:
                radius = math.ldexp(
                    math.sqrt((n + c2) * (1.0 - u) / den * spread), exponent
                )
            except OverflowError:
                radius = math.inf
        lo, up = mean - radius, mean + radius
        if running_intersection:
            lo_run = max(lo_run, lo)
            up_run = min(up_run, up)
            lo, up = lo_run, up_run
        lows.append(lo)
        ups.append(up)
    return BettingSequence(
        "scale-invariant-t",
        level,
        tuple(lows),
        tuple(ups),
        (),
        None,
        running_intersection,
    )


@_equation("EQ-MEAS-PLAN-035")
@_source(
    "REF-WANG-RAMDAS-2024-TTEST",
    where="arXiv:2310.03722, Section 4.5, Eq. (38)",
    review="locator_checked",
    relation="background",
    note=(
        "Locator read in the archived arXiv copy. Earlier locator: Section 4.5, page "
        "15."
    ),
)
@_scientific_method(
    "uncertis.gaussian_t_tuning_scale",
    operation="stats.inference.confidence_sequence_tuning",
)
def gaussian_t_tuning_scale(n: int, alpha: float = 0.05) -> float:
    """Return the scale ``c`` of equation (38) for a planned sample size ``n``.

    ``c^2 / (n + c^2) = alpha^(2/(n-1)) 2^(-n/(n-1))``, which the paper gives
    as a choice that approximately minimises the radius at ``n``
    (Section 4.5, page 15 of [REF-WANG-RAMDAS-2024-TTEST]). It is not the
    exact minimiser: a numerical search over ``c^2`` finds a smaller radius
    (about 18 to 35 percent smaller squared radius for ``n`` from 5 to 200 at
    the levels tried in the tests). The scale does not affect validity.

    Args:
        n: Planned sample size, at least two.
        alpha: Level in ``(0, 1)``.

    Returns:
        The scale ``c > 0``.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-035], [REF-WANG-RAMDAS-2024-TTEST].

    """
    count = _count(n, "n", 2)
    level = _open_alpha(alpha)
    ratio = level ** (2.0 / (count - 1)) * 2.0 ** (-count / (count - 1.0))
    return math.sqrt(ratio * count / (1.0 - ratio))


@_equation("EQ-MEAS-PLAN-035")
@_source(
    "REF-WANG-RAMDAS-2024-TTEST",
    where="arXiv:2310.03722, Section 4.5, Eq. (39)",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy. Earlier locator: Page 15.",
)
@_scientific_method(
    "uncertis.gaussian_t_tuned_radius_factor",
    operation="stats.inference.confidence_sequence_tuning",
)
def gaussian_t_tuned_radius_factor(n: int, alpha: float = 0.05) -> float:
    """Return the factor of equation (39): ``radius_n^2 = factor * spread``.

    ``alpha^(-2/(n-1)) 2^(n/(n-1)) - 2``, the squared radius of the sequence
    per unit of ``mean(X^2) - Xbar_n^2`` when ``c`` is the scale of
    :func:`gaussian_t_tuning_scale` (page 15 of
    [REF-WANG-RAMDAS-2024-TTEST]). It is always finite.

    Args:
        n: Planned sample size, at least two.
        alpha: Level in ``(0, 1)``.

    Returns:
        The factor.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MEAS-PLAN-035], [REF-WANG-RAMDAS-2024-TTEST].

    """
    count = _count(n, "n", 2)
    level = _open_alpha(alpha)
    return float(level ** (-2.0 / (count - 1)) * 2.0 ** (count / (count - 1.0)) - 2.0)
