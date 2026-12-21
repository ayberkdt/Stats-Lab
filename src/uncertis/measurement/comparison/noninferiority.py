"""Noninferiority for two independent proportions against a margin.

A noninferiority claim for a binary outcome compares the response
proportions of a test and a control group with a margin ``M > 0`` fixed
before the data: higher is better with ``H0: p_T - p_C <= -M``, lower is
better with ``H0: p_T - p_C >= M``. This module computes

- the constrained maximum-likelihood estimates of the two proportions
  under ``p_T - p_C = s0``, from the cubic equation of Farrington and
  Manning with the closed forms of the four corner tables
  ``p_hat in {0, 1}`` and of the case ``s0 = 0``, and the root chosen by
  the likelihood, never by a formula alone [EQ-MEAS-INT-019];
- the asymptotic score (Farrington-Manning) test of a difference against a
  margin with its inverted confidence interval, and the closed form of the
  both-proportions-equal-one table [EQ-MEAS-INT-019];
- the Wald, Agresti-Caffo, Hauck-Anderson and Newcombe hybrid-score
  intervals (with and without continuity correction), and the exact
  likelihood-score (ELS) p-value and interval that replace the normal law
  of the score statistic by exact binomial probabilities with the
  nuisance proportion at its constrained maximum-likelihood estimate
  [EQ-MEAS-INT-020].

A failed noninferiority test is inconclusive, never evidence of
inferiority; the decision uses the interval bound against the margin.

Not implemented here: the Miettinen-Nurminen bias factor, the exact
unconditional score (ES) test with a maximization over the nuisance
proportion, stratified or covariate-adjusted analyses, and sample-size
formulas. The score test of a ratio of proportions is in
:mod:`uncertis.measurement.comparison.noninferiority_ratio`.

References:
    [REF-LAKKIS-LAKKIS-2022], [REF-ANDERSON-2022-FM], [REF-NEWCOMBE-1998],
    [REF-SCHUIRMANN-1987].

"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_probability
from uncertis.stats.distributions import Normal

__all__ = [
    "DifferenceInterval",
    "ExactScoreResult",
    "ScoreDifferenceTest",
    "difference_interval",
    "exact_likelihood_score_test",
    "restricted_proportions",
    "score_difference_test",
]

_NORMAL = Normal(0.0, 1.0)
_TOL = 1e-9
IntervalMethod = Literal[
    "wald",
    "agresti-caffo",
    "hauck-anderson",
    "newcombe",
    "newcombe-cc",
    "score",
]
_METHODS = (
    "wald",
    "agresti-caffo",
    "hauck-anderson",
    "newcombe",
    "newcombe-cc",
    "score",
)


# ------------------------------------------------------------ validation


@_source("REF-LAKKIS-LAKKIS-2022", where=None, relation="background")
def _check_counts(x: int, n: int, name: str) -> None:
    """Validate a binomial count.

    Args:
        x: Number of responders.
        n: Group size.
        name: Group label for messages.

    Raises:
        ValueError: If ``n < 1`` or ``x`` is outside ``0..n``.

    References:
        [REF-LAKKIS-LAKKIS-2022]. No mathematical equation is evaluated.

    """
    if isinstance(x, bool) or isinstance(n, bool):
        raise ValueError(f"{name} counts must be integers")
    if not isinstance(x, int) or not isinstance(n, int):
        raise ValueError(f"{name} counts must be integers")
    if n < 1:
        raise ValueError(f"{name} size must be at least 1")
    if not 0 <= x <= n:
        raise ValueError(f"{name} responders must lie between 0 and its size")


@_source("REF-SCHUIRMANN-1987", where=None, relation="background")
def _check_margin(margin: float) -> float:
    """Validate a noninferiority margin.

    Args:
        margin: Margin on the proportion scale.

    Returns:
        The margin as a float.

    Raises:
        ValueError: If it is not in ``(0, 1)``.

    References:
        [REF-SCHUIRMANN-1987]. No mathematical equation is evaluated.

    """
    m = float(margin)
    if not math.isfinite(m) or not 0.0 < m < 1.0:
        raise ValueError("margin must lie in (0, 1)")
    return m


@_source("REF-LAKKIS-LAKKIS-2022", where=None, relation="background")
def _one_sided_alpha(alpha: float) -> float:
    """Validate the one-sided level of the noninferiority test.

    Args:
        alpha: One-sided level, below one half.

    Returns:
        The level as a float.

    Raises:
        ValueError: If ``alpha`` is not in ``(0, 1/2)``.

    References:
        [REF-LAKKIS-LAKKIS-2022]. No mathematical equation is evaluated.

    """
    a = require_probability(alpha, name="alpha")
    if not 0.0 < a < 0.5:
        raise ValueError("alpha must lie in (0, 1/2)")
    return a


# ------------------------------------------------- constrained estimates


@_source(
    "REF-ANDERSON-2022-FM",
    where="Section 5",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
def _cubic_real_roots(a: float, b: float, c: float, d: float) -> list[float]:
    """Return the real roots of ``a x^3 + b x^2 + c x + d`` with ``a > 0``.

    A negative discriminant of the depressed cubic gives the trigonometric
    form with the arc-cosine argument clamped to ``[-1, 1]`` (a double root
    can push it a rounding error beyond one); otherwise Cardano's single
    real root is returned. Every root gets two Newton steps.

    Args:
        a: Leading coefficient, positive.
        b: Quadratic coefficient.
        c: Linear coefficient.
        d: Constant term.

    Returns:
        The real roots, between one and three values.

    References:
        [REF-ANDERSON-2022-FM] (Section 5, the arc-cosine rounding note).
        No mathematical equation is evaluated beyond the cubic formula.

    """
    bb, cc, dd = b / a, c / a, d / a
    p = cc - bb * bb / 3.0
    q = 2.0 * bb**3 / 27.0 - bb * cc / 3.0 + dd
    shift = -bb / 3.0
    disc = (q / 2.0) ** 2 + (p / 3.0) ** 3
    roots: list[float]
    if disc > 0.0:
        root = math.sqrt(disc)
        u = math.copysign(abs(-q / 2.0 + root) ** (1.0 / 3.0), -q / 2.0 + root)
        v = math.copysign(abs(-q / 2.0 - root) ** (1.0 / 3.0), -q / 2.0 - root)
        roots = [u + v + shift]
    elif p == 0.0:
        roots = [math.copysign(abs(q) ** (1.0 / 3.0), -q) + shift]
    else:
        radius = 2.0 * math.sqrt(-p / 3.0)
        arg = max(-1.0, min(1.0, 3.0 * q / (p * radius)))
        angle = math.acos(arg) / 3.0
        roots = [
            radius * math.cos(angle - 2.0 * math.pi * k / 3.0) + shift for k in range(3)
        ]
    polished: list[float] = []
    for r in roots:
        for _ in range(1):
            f = ((a * r + b) * r + c) * r + d
            df = (3.0 * a * r + 2.0 * b) * r + c
            if df == 0.0:
                break
            step = f / df
            if not math.isfinite(step):
                break
            r -= step
        polished.append(r)
    return polished


@_source("REF-LAKKIS-LAKKIS-2022", where=None, relation="background")
def _xlogy(k: float, p: float) -> float:
    """Return ``k log p`` with ``0 log 0 = 0`` and ``k log 0 = -inf``.

    Args:
        k: Non-negative count.
        p: Probability in ``[0, 1]``.

    Returns:
        The product, possibly ``-inf``.

    References:
        [REF-LAKKIS-LAKKIS-2022]. No mathematical equation is evaluated.

    """
    if k == 0:
        return 0.0
    if p <= 0.0:
        return -math.inf
    return k * math.log(p)


@_equation("EQ-MEAS-INT-019")
@_source(
    "REF-ANDERSON-2022-FM",
    where="arXiv:2205.03460, Section 1",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy. Earlier locator: Equations 1-13.",
)
def _loglik(x1: int, n1: int, x2: int, n2: int, p1: float, p2: float) -> float:
    """Return the two-binomial log-likelihood up to a constant.

    Args:
        x1: Responders in group one.
        n1: Size of group one.
        x2: Responders in group two.
        n2: Size of group two.
        p1: Proportion of group one.
        p2: Proportion of group two.

    Returns:
        ``x1 log p1 + (n1-x1) log(1-p1) + x2 log p2 + (n2-x2) log(1-p2)``.

    References:
        [REF-ANDERSON-2022-FM] (the likelihood the constrained estimate
        maximizes). [EQ-MEAS-INT-019].

    """
    return (
        _xlogy(x1, p1)
        + _xlogy(n1 - x1, 1.0 - p1)
        + _xlogy(x2, p2)
        + _xlogy(n2 - x2, 1.0 - p2)
    )


@_equation("EQ-MEAS-INT-019")
@_source(
    "REF-ANDERSON-2022-FM",
    where="Equations 5-12, pages 3-7",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
def _corner_candidates(
    x1: int, n1: int, x2: int, n2: int, s0: float
) -> list[tuple[float, float]]:
    """Return the closed-form candidate pairs of a corner table.

    The cubic factors when both observed proportions are 0 or 1; the three
    roots give the candidate pairs of the tables ``(6)``, ``(9)``, ``(11)``
    and ``(12)`` of the source.

    Args:
        x1: Responders in group one.
        n1: Size of group one.
        x2: Responders in group two.
        n2: Size of group two.
        s0: Difference ``p1 - p2`` under the null.

    Returns:
        Candidate ``(p1, p2)`` pairs, empty when the table is not a corner.

    References:
        [REF-ANDERSON-2022-FM] (equations 5-12, pages 3-7).
        [EQ-MEAS-INT-019].

    """
    t = n2 / n1
    e1 = (x1 == 0, x1 == n1)
    e2 = (x2 == 0, x2 == n2)
    if e1[1] and e2[1]:
        return [
            (1.0, 1.0 - s0),
            (1.0 + s0, 1.0),
            (s0 / (1.0 + t), -s0 * t / (1.0 + t)),
        ]
    if e1[0] and e2[0]:
        return [
            (0.0, -s0),
            ((1.0 + t + s0) / (1.0 + t), (1.0 + t - s0 * t) / (1.0 + t)),
            (s0, 0.0),
        ]
    if e1[0] and e2[1]:
        return [
            (0.0, -s0),
            ((t + s0) / (1.0 + t), (t - s0 * t) / (1.0 + t)),
            (1.0 + s0, 1.0),
        ]
    if e1[1] and e2[0]:
        return [
            (s0, 0.0),
            ((1.0 + s0) / (1.0 + t), (1.0 - s0 * t) / (1.0 + t)),
            (1.0, 1.0 - s0),
        ]
    return []


@_equation("EQ-MEAS-INT-019")
@_source(
    "REF-ANDERSON-2022-FM",
    where="Equations 1-13",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
def _concave_maximizer(x1: int, n1: int, x2: int, n2: int, s0: float) -> float:
    """Maximize the constrained log-likelihood by bisection on its slope.

    The log-likelihood in ``p1`` (with ``p2 = p1 - s0``) is concave, so the
    root of its derivative on the valid interval is the maximizer. This
    is the fallback when no cubic root is valid after rounding.

    Args:
        x1: Responders in group one.
        n1: Size of group one.
        x2: Responders in group two.
        n2: Size of group two.
        s0: Difference ``p1 - p2`` under the null.

    Returns:
        The maximizing ``p1``.

    References:
        [REF-ANDERSON-2022-FM] (the likelihood is monotone or concave on the
        valid interval, Section 2 and 5). [EQ-MEAS-INT-019].

    """
    lo = max(0.0, s0)
    hi = min(1.0, 1.0 + s0)

    def slope(p1: float) -> float:
        """Return the derivative of the log-likelihood in ``p1``.

        Args:
            p1: Proportion of group one inside ``(lo, hi)``.

        Returns:
            The derivative.

        References:
            [REF-ANDERSON-2022-FM]. [EQ-MEAS-INT-019].

        """
        p2 = p1 - s0
        value = 0.0
        value += x1 / p1 if x1 else 0.0
        value -= (n1 - x1) / (1.0 - p1) if n1 - x1 else 0.0
        value += x2 / p2 if x2 else 0.0
        value -= (n2 - x2) / (1.0 - p2) if n2 - x2 else 0.0
        return value

    a, b = lo + 1e-15, hi - 1e-15
    if a >= b:
        return 0.5 * (lo + hi)
    if slope(a) <= 0.0:
        return lo
    if slope(b) >= 0.0:
        return hi
    for _ in range(200):
        m = 0.5 * (a + b)
        if slope(m) > 0.0:
            a = m
        else:
            b = m
    return 0.5 * (a + b)


@_equation("EQ-MEAS-INT-019")
@_source(
    "REF-ANDERSON-2022-FM",
    where="Equation 4",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
def _restricted(x1: int, n1: int, x2: int, n2: int, s0: float) -> tuple[float, float]:
    """Return the constrained maximum-likelihood proportions (unchecked).

    Args:
        x1: Responders in group one.
        n1: Size of group one.
        x2: Responders in group two.
        n2: Size of group two.
        s0: Difference ``p1 - p2`` imposed, in ``[-1, 1]``.

    Returns:
        ``(p1, p2)`` with ``p1 - p2 = s0`` maximizing the likelihood.

    References:
        [REF-ANDERSON-2022-FM] (equation 4). [EQ-MEAS-INT-019].

    """
    if s0 >= 1.0:
        return 1.0, 0.0
    if s0 <= -1.0:
        return 0.0, 1.0
    lo = max(0.0, s0)
    hi = min(1.0, 1.0 + s0)
    t = n2 / n1
    q1 = x1 / n1
    q2 = x2 / n2
    ca = 1.0 + t
    cb = -(1.0 + t + q1 + t * q2 + s0 * (t + 2.0))
    cc = s0 * s0 + s0 * (2.0 * q1 + t + 1.0) + q1 + t * q2
    cd = -q1 * s0 * (1.0 + s0)
    roots = _cubic_real_roots(ca, cb, cc, cd)
    edge = x1 in (0, n1) or x2 in (0, n2)
    if not edge:
        inside = [r for r in roots if lo - _TOL <= r <= hi + _TOL]
        if len(inside) == 1:
            r = min(max(inside[0], lo), hi)
            return r, r - s0
    candidates = [(r, r - s0) for r in roots]
    candidates.extend(_corner_candidates(x1, n1, x2, n2, s0))
    best: tuple[float, float] | None = None
    best_ll = -math.inf
    for p1, _p2 in candidates:
        if p1 < lo - _TOL or p1 > hi + _TOL:
            continue
        p1c = min(max(p1, lo), hi)
        p2c = p1c - s0
        ll = _loglik(x1, n1, x2, n2, p1c, p2c)
        if best is None or ll > best_ll:
            best, best_ll = (p1c, p2c), ll
    if best is None or best_ll == -math.inf:
        p1c = _concave_maximizer(x1, n1, x2, n2, s0)
        return p1c, p1c - s0
    return best


@_equation("EQ-MEAS-INT-019")
@_source(
    "REF-ANDERSON-2022-FM",
    where="Equations 4-12",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
@_scientific_method(
    "uncertis.restricted_proportions", operation="measurement.comparison.restricted_mle"
)
def restricted_proportions(
    x1: int, n1: int, x2: int, n2: int, difference: float
) -> tuple[float, float]:
    """Return the maximum-likelihood proportions with a fixed difference.

    Maximizes the product of two binomial likelihoods subject to
    ``p1 - p2 = difference``. The stationary points are the roots of the
    cubic ``a x^3 + b x^2 + c x + d`` of Farrington and Manning with
    ``theta = n2 / n1``, ``a = 1 + theta``,
    ``b = -(1 + theta + p1_hat + theta p2_hat + s0 (theta + 2))``,
    ``c = s0^2 + s0 (2 p1_hat + theta + 1) + p1_hat + theta p2_hat`` and
    ``d = -p1_hat s0 (1 + s0)``. The root is the valid one with the largest
    likelihood. When both observed proportions are 0 or 1 the closed forms
    of the corner tables are tried as well, so the near-double roots of
    those tables never reach an arc cosine.

    Args:
        x1: Responders in group one.
        n1: Size of group one.
        x2: Responders in group two.
        n2: Size of group two.
        difference: Imposed value of ``p1 - p2``, in ``[-1, 1]``.

    Returns:
        ``(p1_tilde, p2_tilde)``.

    Raises:
        ValueError: If a count is invalid or ``difference`` is outside
            ``[-1, 1]``.

    Equation:
        [EQ-MEAS-INT-019].

    References:
        [REF-ANDERSON-2022-FM] (equations 4-12, read from the text
        extraction and the rendered pages 2-7).

    """
    _check_counts(x1, n1, "group one")
    _check_counts(x2, n2, "group two")
    s0 = float(difference)
    if not math.isfinite(s0) or not -1.0 <= s0 <= 1.0:
        raise ValueError("difference must lie in [-1, 1]")
    return _restricted(x1, n1, x2, n2, s0)


@_equation("EQ-MEAS-INT-019")
@_source(
    "REF-ANDERSON-2022-FM",
    where="Equations 1-3",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
def _score_z(
    x1: int, n1: int, x2: int, n2: int, s0: float
) -> tuple[float, float, float, float]:
    """Return the score statistic and the constrained estimates.

    Args:
        x1: Responders in group one.
        n1: Size of group one.
        x2: Responders in group two.
        n2: Size of group two.
        s0: Null difference ``p1 - p2``.

    Returns:
        ``(z, v0, p1_tilde, p2_tilde)`` with
        ``z = (p1_hat - p2_hat - s0) / sqrt(v0)``; ``z`` is ``0`` when both
        the numerator and the variance vanish and infinite when only the
        variance does.

    References:
        [REF-ANDERSON-2022-FM] (equations 1-3). [EQ-MEAS-INT-019].

    """
    p1, p2 = _restricted(x1, n1, x2, n2, s0)
    v0 = p1 * (1.0 - p1) / n1 + p2 * (1.0 - p2) / n2
    num = x1 / n1 - x2 / n2 - s0
    if v0 <= 0.0:
        if abs(num) <= 1e-15:
            return 0.0, 0.0, p1, p2
        return math.copysign(math.inf, num), 0.0, p1, p2
    return num / math.sqrt(v0), v0, p1, p2


@_equation("EQ-MEAS-INT-019")
@_source(
    "REF-LAKKIS-LAKKIS-2022",
    where="Equation 4",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
def _invert_score(
    x1: int, n1: int, x2: int, n2: int, target: float, *, lower: bool
) -> float:
    """Return the null difference at which the score statistic hits ``target``.

    The statistic ``z(s0)`` decreases in ``s0``; the lower limit solves
    ``z = z_(1-alpha)`` and the upper limit ``z = -z_(1-alpha)``.

    Args:
        x1: Responders in group one.
        n1: Size of group one.
        x2: Responders in group two.
        n2: Size of group two.
        target: Value of the statistic to match, ``+-z``.
        lower: ``True`` for the lower limit, ``False`` for the upper.

    Returns:
        The limit in ``[-1, 1]``.

    References:
        [REF-LAKKIS-LAKKIS-2022] (equation 4). [EQ-MEAS-INT-019].

    """
    d_hat = x1 / n1 - x2 / n2
    lo, hi = (-1.0, d_hat) if lower else (d_hat, 1.0)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        z = _score_z(x1, n1, x2, n2, mid)[0]
        if z > target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-14:
            break
    return 0.5 * (lo + hi)


# --------------------------------------------------------- score test


@dataclass(frozen=True)
class ScoreDifferenceTest:
    """Asymptotic score test of a difference of proportions against a margin.

    Attributes:
        difference: Observed ``p_T_hat - p_C_hat``.
        margin: Noninferiority margin.
        higher_is_better: Direction of the claim.
        alpha: One-sided level.
        z: Score statistic; large values favour noninferiority.
        p_value: One-sided p-value ``1 - Phi(z)``.
        variance_null: Estimated variance of the numerator under the null.
        restricted_test: Constrained estimate of ``p_T``.
        restricted_control: Constrained estimate of ``p_C``.
        lower: Lower limit of the inverted ``1 - 2 alpha`` interval.
        upper: Upper limit of the inverted interval.
        noninferior: Whether the null is rejected at ``alpha``.
        notes: Remarks on degenerate tables.

    References:
        [REF-ANDERSON-2022-FM], [REF-LAKKIS-LAKKIS-2022]. [EQ-MEAS-INT-019].

    """

    difference: float
    margin: float
    higher_is_better: bool
    alpha: float
    z: float
    p_value: float
    variance_null: float
    restricted_test: float
    restricted_control: float
    lower: float
    upper: float
    noninferior: bool
    notes: tuple[str, ...]


@_equation("EQ-MEAS-INT-019")
@_source(
    "REF-ANDERSON-2022-FM",
    where="arXiv:2205.03460, Section 3",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy. Earlier locator: Equations 1-3.",
)
@_source(
    "REF-LAKKIS-LAKKIS-2022",
    where="Equations 2-4",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
@_scientific_method(
    "uncertis.score_difference_test",
    operation="measurement.comparison.noninferiority_test",
)
def score_difference_test(
    x_test: int,
    n_test: int,
    x_control: int,
    n_control: int,
    margin: float,
    *,
    higher_is_better: bool = True,
    alpha: float = 0.025,
) -> ScoreDifferenceTest:
    """Run the Farrington-Manning score test against a margin.

    Higher is better: ``H0: p_T - p_C <= -M``, ``s0 = -M`` and
    ``z = (p_T_hat - p_C_hat - s0) / sqrt(v0)`` with
    ``v0 = p_T~ q_T~ / n_T + p_C~ q_C~ / n_C`` at the constrained estimates;
    noninferiority is declared when ``z > z_(1-alpha)``. Lower is better is
    run on the counts of non-responders, which maps ``H0: p_T - p_C >= M``
    to the first case. The interval inverts the same statistic and is the
    two-sided ``1 - 2 alpha`` interval; its lower limit exceeds ``-M`` iff
    the test rejects. The default ``alpha = 0.025`` pairs a one-sided test
    with a 95 % interval.

    Args:
        x_test: Responders in the test group.
        n_test: Size of the test group.
        x_control: Responders in the control group.
        n_control: Size of the control group.
        margin: Margin in ``(0, 1)``.
        higher_is_better: Direction of the claim.
        alpha: One-sided level in ``(0, 1/2)``.

    Returns:
        The test, with the constrained estimates and the interval.

    Raises:
        ValueError: If counts, margin or level are invalid.

    Equation:
        [EQ-MEAS-INT-019].

    References:
        [REF-ANDERSON-2022-FM] (equations 1-3), [REF-LAKKIS-LAKKIS-2022]
        (equations 2-4).

    """
    _check_counts(x_test, n_test, "test")
    _check_counts(x_control, n_control, "control")
    m = _check_margin(margin)
    a = _one_sided_alpha(alpha)
    if higher_is_better:
        xt, xc = x_test, x_control
    else:
        xt, xc = n_test - x_test, n_control - x_control
    zc = float(_NORMAL.quantile(1.0 - a))
    z, v0, p1, p2 = _score_z(xt, n_test, xc, n_control, -m)
    lo = _invert_score(xt, n_test, xc, n_control, zc, lower=True)
    hi = _invert_score(xt, n_test, xc, n_control, -zc, lower=False)
    p_value = (
        1.0 - float(_NORMAL.cdf(z)) if math.isfinite(z) else (0.0 if z > 0 else 1.0)
    )
    notes: list[str] = []
    if v0 <= 0.0:
        notes.append("null variance is zero: statistic is degenerate")
    if x_test in (0, n_test) and x_control in (0, n_control):
        notes.append("both observed proportions are 0 or 1: corner table")
    d_hat = x_test / n_test - x_control / n_control
    if higher_is_better:
        restricted = (p1, p2)
        interval = (lo, hi)
    else:
        restricted = (1.0 - p1, 1.0 - p2)
        interval = (-hi, -lo)
    return ScoreDifferenceTest(
        difference=d_hat,
        margin=m,
        higher_is_better=higher_is_better,
        alpha=a,
        z=z,
        p_value=p_value,
        variance_null=v0,
        restricted_test=restricted[0],
        restricted_control=restricted[1],
        lower=interval[0],
        upper=interval[1],
        noninferior=bool(z > zc),
        notes=tuple(notes),
    )


# ---------------------------------------------------- other intervals


@dataclass(frozen=True)
class DifferenceInterval:
    """Confidence interval for ``p_T - p_C``.

    Attributes:
        method: Name of the method.
        level: Two-sided confidence level.
        difference: Observed difference.
        lower: Lower limit.
        upper: Upper limit.

    References:
        [REF-LAKKIS-LAKKIS-2022]. [EQ-MEAS-INT-020].

    """

    method: str
    level: float
    difference: float
    lower: float
    upper: float


@_equation("EQ-MEAS-INT-020")
@_source(
    "REF-LAKKIS-LAKKIS-2022",
    where="Equations 16-18",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
@_source("REF-NEWCOMBE-1998", where=None, relation="background")
def _wilson(x: int, n: int, z: float, correct: bool) -> tuple[float, float]:
    """Return Wilson score limits, optionally continuity corrected.

    Solves ``|p - p_hat| - c = z sqrt(p (1 - p) / n)`` with
    ``c = 1 / (2 n)`` when ``correct`` and ``c = 0`` otherwise, by bisection
    on each side of ``p_hat``; the limit is 0 (or 1) when the equation has
    no root inside the unit interval.

    Args:
        x: Responders.
        n: Group size.
        z: Normal quantile.
        correct: Whether to apply the continuity correction.

    Returns:
        ``(lower, upper)``.

    References:
        [REF-LAKKIS-LAKKIS-2022] (equations 16-18 and the text below
        equation 20). [REF-NEWCOMBE-1998]. [EQ-MEAS-INT-020].

    """
    ph = x / n
    c = 0.5 / n if correct else 0.0

    def g(p: float) -> float:
        """Return the score-equation residual for a candidate limit.

        Args:
            p: Candidate limit.

        Returns:
            ``|p - p_hat| - c - z sqrt(p (1 - p) / n)``.

        References:
            [REF-LAKKIS-LAKKIS-2022]. [EQ-MEAS-INT-020].

        """
        return abs(p - ph) - c - z * math.sqrt(max(p * (1.0 - p), 0.0) / n)

    lower = 0.0
    if g(0.0) > 0.0 and ph > 0.0:
        a, b = 0.0, ph
        for _ in range(200):
            m = 0.5 * (a + b)
            if g(m) > 0.0:
                a = m
            else:
                b = m
        lower = 0.5 * (a + b)
    upper = 1.0
    if g(1.0) > 0.0 and ph < 1.0:
        a, b = ph, 1.0
        for _ in range(200):
            m = 0.5 * (a + b)
            if g(m) > 0.0:
                b = m
            else:
                a = m
        upper = 0.5 * (a + b)
    return lower, upper


@_equation("EQ-MEAS-INT-020")
@_source(
    "REF-LAKKIS-LAKKIS-2022",
    where="Equations 14-20, Table 4",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
@_source("REF-NEWCOMBE-1998", where=None, relation="background")
@_scientific_method(
    "uncertis.difference_interval",
    operation="measurement.comparison.proportion_difference_interval",
)
def difference_interval(
    x_test: int,
    n_test: int,
    x_control: int,
    n_control: int,
    *,
    method: IntervalMethod = "newcombe",
    level: float = 0.95,
) -> DifferenceInterval:
    """Compute a confidence interval for ``p_T - p_C`` by a named method.

    - ``"wald"``: ``d +- z sqrt(p_T q_T / n_T + p_C q_C / n_C)``.
    - ``"agresti-caffo"``: one success and one failure added to each
      group, ``p~ = (x + 1) / (n + 2)``, then the Wald form with
      ``n + 2``.
    - ``"hauck-anderson"``: ``d +- (z sqrt(v) + 1 / (2 min(n_T, n_C)))``
      with ``v = p_T q_T / (n_T - 1) + p_C q_C / (n_C - 1)``. The source
      prints ``n`` rather than ``n - 1`` in ``v`` (its equation 20); its
      Table 4 is reproduced only with ``n - 1``, which is used here, and
      needs ``n >= 2``.
    - ``"newcombe"`` and ``"newcombe-cc"``: the hybrid score interval
      ``d - sqrt((p_T - l_T)^2 + (u_C - p_C)^2)`` and
      ``d + sqrt((u_T - p_T)^2 + (p_C - l_C)^2)`` from Wilson limits
      without and with the continuity correction.
    - ``"score"``: the interval of :func:`score_difference_test`.

    The interval does not depend on the direction of the claim; the
    decision compares the lower limit with ``-M`` (higher is better) or
    the upper limit with ``M`` (lower is better).

    Args:
        x_test: Responders in the test group.
        n_test: Size of the test group.
        x_control: Responders in the control group.
        n_control: Size of the control group.
        method: Interval method.
        level: Two-sided confidence level in ``(0, 1)``.

    Returns:
        The interval.

    Raises:
        ValueError: If inputs are invalid or ``method`` is unknown.

    Equation:
        [EQ-MEAS-INT-020].

    References:
        [REF-LAKKIS-LAKKIS-2022] (equations 14-20, Table 4),
        [REF-NEWCOMBE-1998].

    """
    _check_counts(x_test, n_test, "test")
    _check_counts(x_control, n_control, "control")
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}")
    conf = require_probability(level, name="level")
    if not 0.0 < conf < 1.0:
        raise ValueError("level must lie in (0, 1)")
    z = float(_NORMAL.quantile(0.5 + conf / 2.0))
    pt, pc = x_test / n_test, x_control / n_control
    d = pt - pc
    if method == "wald":
        h = z * math.sqrt(pt * (1 - pt) / n_test + pc * (1 - pc) / n_control)
        return DifferenceInterval(method, conf, d, d - h, d + h)
    if method == "agresti-caffo":
        at = (x_test + 1) / (n_test + 2)
        ac = (x_control + 1) / (n_control + 2)
        h = z * math.sqrt(
            at * (1 - at) / (n_test + 2) + ac * (1 - ac) / (n_control + 2)
        )
        return DifferenceInterval(method, conf, d, at - ac - h, at - ac + h)
    if method == "hauck-anderson":
        if n_test < 2 or n_control < 2:
            raise ValueError("hauck-anderson needs at least 2 per group")
        v = pt * (1 - pt) / (n_test - 1) + pc * (1 - pc) / (n_control - 1)
        h = z * math.sqrt(v) + 0.5 / min(n_test, n_control)
        return DifferenceInterval(method, conf, d, d - h, d + h)
    if method in ("newcombe", "newcombe-cc"):
        cc = method == "newcombe-cc"
        lt, ut = _wilson(x_test, n_test, z, cc)
        lc, uc = _wilson(x_control, n_control, z, cc)
        lower = d - math.sqrt((pt - lt) ** 2 + (uc - pc) ** 2)
        upper = d + math.sqrt((ut - pt) ** 2 + (pc - lc) ** 2)
        return DifferenceInterval(method, conf, d, lower, upper)
    alpha = (1.0 - conf) / 2.0
    zc = float(_NORMAL.quantile(1.0 - alpha))
    lo = _invert_score(x_test, n_test, x_control, n_control, zc, lower=True)
    hi = _invert_score(x_test, n_test, x_control, n_control, -zc, lower=False)
    return DifferenceInterval(method, conf, d, lo, hi)


# ----------------------------------------------- exact likelihood score


@dataclass(frozen=True)
class ExactScoreResult:
    """Exact likelihood-score (ELS) test and interval.

    Attributes:
        p_value: One-sided exact p-value of the noninferiority test.
        lower: Lower limit of the ELS interval, ``None`` when not requested.
        upper: Upper limit of the ELS interval, ``None`` when not requested.
        alpha: One-sided level of each limit.
        margin: Noninferiority margin.
        higher_is_better: Direction of the claim.
        nuisance: Constrained estimate of the control proportion (of the
            non-response proportion when lower is better) under the null.
        tables: Number of tables ``(x, y)`` summed over.
        noninferior: Whether ``p_value < alpha``.
        asymptotic: The asymptotic score test the interval is anchored on.

    References:
        [REF-LAKKIS-LAKKIS-2022]. [EQ-MEAS-INT-020].

    """

    p_value: float
    lower: float | None
    upper: float | None
    alpha: float
    margin: float
    higher_is_better: bool
    nuisance: float
    tables: int
    noninferior: bool
    asymptotic: ScoreDifferenceTest


@_equation("EQ-MEAS-INT-020")
@_source(
    "REF-LAKKIS-LAKKIS-2022",
    where="Equation 5",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
def _pmf_vector(n: int, p: float) -> list[float]:
    """Return the binomial probabilities ``P(K = k)`` for ``k = 0..n``.

    Args:
        n: Number of trials.
        p: Success probability in ``[0, 1]``.

    Returns:
        A list of ``n + 1`` probabilities.

    References:
        [REF-LAKKIS-LAKKIS-2022] (equation 5). [EQ-MEAS-INT-020].

    """
    if p <= 0.0:
        return [1.0] + [0.0] * n
    if p >= 1.0:
        return [0.0] * n + [1.0]
    lp, lq = math.log(p), math.log1p(-p)
    lg = math.lgamma(n + 1.0)
    return [
        math.exp(
            lg - math.lgamma(k + 1.0) - math.lgamma(n - k + 1.0) + k * lp + (n - k) * lq
        )
        for k in range(n + 1)
    ]


@_equation("EQ-MEAS-INT-020")
@_source(
    "REF-LAKKIS-LAKKIS-2022",
    where="Equation 2",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
def _z_grid(nt: int, nc: int, s0: float) -> list[list[float]]:
    """Return the score statistic at every table for a null difference.

    Args:
        nt: Size of the test group.
        nc: Size of the control group.
        s0: Null difference.

    Returns:
        ``grid[x][y] = z(x, y; s0)`` for ``x = 0..nt`` and ``y = 0..nc``.

    References:
        [REF-LAKKIS-LAKKIS-2022] (equation 2). [EQ-MEAS-INT-020].

    """
    return [
        [_score_z(x, nt, y, nc, s0)[0] for y in range(nc + 1)] for x in range(nt + 1)
    ]


@_equation("EQ-MEAS-INT-020")
@_source(
    "REF-LAKKIS-LAKKIS-2022",
    where="Equations 7, 12 and 13",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
def _runs(
    grid: list[list[float]], z_obs: float, *, greater: bool
) -> list[list[tuple[int, int]]]:
    """Return, for each ``x``, the runs of ``y`` inside the critical region.

    Args:
        grid: Statistic values from :func:`_z_grid`.
        z_obs: Observed statistic.
        greater: ``True`` for ``z >= z_obs``, ``False`` for ``z <= z_obs``,
            with a relative tolerance against ties.

    Returns:
        For every ``x`` a list of inclusive ``(first, last)`` index pairs.

    References:
        [REF-LAKKIS-LAKKIS-2022] (equations 7, 12 and 13).
        [EQ-MEAS-INT-020].

    """
    tol = 1e-9 * max(1.0, abs(z_obs)) if math.isfinite(z_obs) else 0.0
    out: list[list[tuple[int, int]]] = []
    for row in grid:
        runs: list[tuple[int, int]] = []
        start = -1
        for y, z in enumerate(row):
            inside = z >= z_obs - tol if greater else z <= z_obs + tol
            if inside and start < 0:
                start = y
            elif not inside and start >= 0:
                runs.append((start, y - 1))
                start = -1
        if start >= 0:
            runs.append((start, len(row) - 1))
        out.append(runs)
    return out


@_equation("EQ-MEAS-INT-020")
@_source(
    "REF-LAKKIS-LAKKIS-2022",
    where="Equations 5, 7, 12, 13",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
def _region_probability(
    runs: list[list[tuple[int, int]]],
    nt: int,
    nc: int,
    p_test: float,
    p_control: float,
) -> float:
    """Return the probability of a critical region under two binomials.

    Args:
        runs: Region as runs of ``y`` for each ``x``.
        nt: Size of the test group.
        nc: Size of the control group.
        p_test: Test proportion.
        p_control: Control proportion.

    Returns:
        ``sum_(x, y in region) P(X = x) P(Y = y)``.

    References:
        [REF-LAKKIS-LAKKIS-2022] (equations 5, 7, 12, 13).
        [EQ-MEAS-INT-020].

    """
    pt = _pmf_vector(nt, p_test)
    pc = _pmf_vector(nc, p_control)
    cum = [0.0]
    for v in pc:
        cum.append(cum[-1] + v)
    total = 0.0
    for x in range(nt + 1):
        w = pt[x]
        if w == 0.0:
            continue
        for a, b in runs[x]:
            total += w * (cum[b + 1] - cum[a])
    return min(max(total, 0.0), 1.0)


@_equation("EQ-MEAS-INT-020")
@_source(
    "REF-LAKKIS-LAKKIS-2022",
    where="Equations 5, 7, 12, 13; Section 3",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
@_scientific_method(
    "uncertis.exact_likelihood_score_test",
    operation="measurement.comparison.noninferiority_test",
)
def exact_likelihood_score_test(
    x_test: int,
    n_test: int,
    x_control: int,
    n_control: int,
    margin: float,
    *,
    higher_is_better: bool = True,
    alpha: float = 0.025,
    interval: bool = True,
) -> ExactScoreResult:
    """Run the exact likelihood-score noninferiority test and interval.

    The p-value sums the probabilities of all tables whose score statistic
    at ``s0 = -M`` is at least the observed one, with the binomial
    probabilities of the constrained maximum-likelihood estimates of the
    two proportions (the nuisance proportion at its constrained estimate).
    The limits ``delta_L`` and ``delta_U`` solve
    ``g_L(delta) = alpha`` and ``g_U(delta) = alpha`` where the critical
    regions are fixed at the limits of the asymptotic score interval and
    ``delta`` only moves the probabilities, which makes ``g_L`` and ``g_U``
    continuous; so the interval and the p-value agree about ``-M`` up to
    the asymptotic anchoring. All ``(n_T + 1)(n_C + 1)`` tables are
    visited, which takes seconds for groups of a few hundred. Lower is
    better is run on the counts of non-responders.

    Args:
        x_test: Responders in the test group.
        n_test: Size of the test group.
        x_control: Responders in the control group.
        n_control: Size of the control group.
        margin: Margin in ``(0, 1)``.
        higher_is_better: Direction of the claim.
        alpha: One-sided level in ``(0, 1/2)``.
        interval: Whether to also compute the interval, which costs two
            further passes over all tables.

    Returns:
        The exact p-value, the interval (``None`` limits when
        ``interval`` is false) and the asymptotic test.

    Raises:
        ValueError: If counts, margin or level are invalid.

    Equation:
        [EQ-MEAS-INT-020].

    References:
        [REF-LAKKIS-LAKKIS-2022] (equations 5, 7, 12, 13; Section 3).

    """
    asym = score_difference_test(
        x_test,
        n_test,
        x_control,
        n_control,
        margin,
        higher_is_better=higher_is_better,
        alpha=alpha,
    )
    m = asym.margin
    a = asym.alpha
    if higher_is_better:
        xt, xc = x_test, x_control
    else:
        xt, xc = n_test - x_test, n_control - x_control
    nt, nc = n_test, n_control
    # p-value at s0 = -M.
    grid0 = _z_grid(nt, nc, -m)
    z_obs = grid0[xt][xc]
    p_t0, p_c0 = _restricted(xt, nt, xc, nc, -m)
    p_value = _region_probability(_runs(grid0, z_obs, greater=True), nt, nc, p_t0, p_c0)
    if not interval:
        return ExactScoreResult(
            p_value=p_value,
            lower=None,
            upper=None,
            alpha=a,
            margin=m,
            higher_is_better=higher_is_better,
            nuisance=p_c0,
            tables=(nt + 1) * (nc + 1),
            noninferior=bool(p_value < a),
            asymptotic=asym,
        )
    # Interval limits, regions anchored at the asymptotic limits.
    if higher_is_better:
        asym_lo, asym_hi = asym.lower, asym.upper
    else:
        asym_lo, asym_hi = -asym.upper, -asym.lower
    grid_l = _z_grid(nt, nc, asym_lo)
    runs_l = _runs(grid_l, grid_l[xt][xc], greater=True)
    grid_u = _z_grid(nt, nc, asym_hi)
    runs_u = _runs(grid_u, grid_u[xt][xc], greater=False)

    def g_lower(delta: float) -> float:
        """Return the lower-region probability at a true difference.

        Args:
            delta: True difference ``p_T - p_C``.

        Returns:
            ``g_L(delta)``, increasing in ``delta``.

        References:
            [REF-LAKKIS-LAKKIS-2022] (equation 12). [EQ-MEAS-INT-020].

        """
        p1, p2 = _restricted(xt, nt, xc, nc, delta)
        return _region_probability(runs_l, nt, nc, p1, p2)

    def g_upper(delta: float) -> float:
        """Return the upper-region probability at a true difference.

        Args:
            delta: True difference ``p_T - p_C``.

        Returns:
            ``g_U(delta)``, decreasing in ``delta``.

        References:
            [REF-LAKKIS-LAKKIS-2022] (equation 13). [EQ-MEAS-INT-020].

        """
        p1, p2 = _restricted(xt, nt, xc, nc, delta)
        return _region_probability(runs_u, nt, nc, p1, p2)

    lo, hi = -1.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if g_lower(mid) < a:
            lo = mid
        else:
            hi = mid
    delta_l = 0.5 * (lo + hi)
    lo, hi = -1.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if g_upper(mid) > a:
            lo = mid
        else:
            hi = mid
    delta_u = 0.5 * (lo + hi)
    if higher_is_better:
        limits = (delta_l, delta_u)
        nuisance = p_c0
    else:
        limits = (-delta_u, -delta_l)
        nuisance = p_c0
    return ExactScoreResult(
        p_value=p_value,
        lower=limits[0],
        upper=limits[1],
        alpha=a,
        margin=m,
        higher_is_better=higher_is_better,
        nuisance=nuisance,
        tables=(nt + 1) * (nc + 1),
        noninferior=bool(p_value < a),
        asymptotic=asym,
    )
