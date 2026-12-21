"""Greenhall-Riley degrees of freedom of Allan and Hadamard variances.

Implements the algorithm of Greenhall and Riley, "Uncertainty of stability
variances based on finite differences" (35th PTTI Meeting, 2003, published
2004), Sections 2 and 3, for the equivalent degrees of freedom (edf) of the
overlapped (OE) and nonoverlapped (NOE) estimators of the first-difference,
Allan, Hadamard, modified Allan (and, with the same edf, time) and modified
Hadamard variances under one of the seven power-law phase-noise types
(frequency-noise exponent ``alpha`` = 2, 1, 0, -1, -2, -3, -4). The page and
equation numbers below are those printed in the paper (pp. 267 to 275).

Definitions (paper notation, ``tau = 1``, ``tau_0 = 1 / m``):

- ``edf = 2 (E V)^2 / var V`` (Eq. (1)); for the estimator ``V = (1 / M)
  sum z^2(n delta)`` the reciprocal is ``(1 / M) [1 + 2 sum_{j=1}^{M-1}
  (1 - j / M) s_z^2(j delta) / s_z^2(0)]`` (Eq. (6));
- the autocovariance ``s_z`` of the d-th finite difference is built from the
  generalized autocovariance ``s_w(t, alpha)`` of Eq. (7) through Eq. (8) and
  Eq. (9) (functions :func:`greenhall_sw`, :func:`greenhall_sx` and
  :func:`greenhall_sz`);
- ``BasicSum`` of Eq. (10) is the trapezoid-type sum of Eq. (6) and
  ``M``, ``J`` come from Eq. (11) and Eq. (12);
- the *simplified* version is Eq. (13); the *full* version is Section 3.6 with
  its four cases and the coefficient Tables 1 to 3, with ``J_max = 100`` as
  suggested (p. 270).

Inputs follow Section 3.1: the filter factor ``F`` is 1 for a modified
variance and ``m`` for an unmodified one, the stride factor ``S`` is ``m``
for the overlapped and 1 for the nonoverlapped estimator, and ``N`` is the
number of phase data. The restriction ``alpha + 2 d > 1`` of the paper is
enforced.

Reading notes. The text extraction of the paper loses Greek letters and
some fractions; pages 4 to 9 of the PDF were read as images to confirm every
equation and table entry used here. The caption of Table 3 reads "FLFM
(alpha = 1)"; the case it serves (Section 3.6.3) and the exponent are flicker
PM, so the table is applied to ``alpha = 1`` (the numerical check in the test
module agrees with the asymptote ``s_z(0) ~ b0 + b1 ln m``). The paper
states a general accuracy of "a few percent" (p. 275) for the truncations and
tables of the full version; the simplified version is the plain truncated
sum.

Complexity. At most ``O(J_max)`` evaluations of ``s_z`` for the full
version, ``O(d S)`` for the simplified one.

References:
    [EQ-MEAS-SIG-040], [EQ-MEAS-SIG-041], [EQ-MEAS-SIG-042],
    [EQ-MEAS-SIG-043], [EQ-MEAS-SIG-044], [REF-GREENHALL-RILEY-2004],
    [REF-WEISS-NIST1436].

"""

from __future__ import annotations

import math
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source

__all__ = [
    "GREENHALL_ALPHAS",
    "GREENHALL_KINDS",
    "GreenhallEdf",
    "greenhall_riley_edf",
    "greenhall_sw",
    "greenhall_sx",
    "greenhall_sz",
    "stability_variance_edf",
]

GREENHALL_ALPHAS = (2, 1, 0, -1, -2, -3, -4)
GREENHALL_KINDS = ("d1var", "avar", "hvar", "mvar", "tvar", "mhvar")

_NOISE_NAMES = {
    2: "WHPM",
    1: "FLPM",
    0: "WHFM",
    -1: "FLFM",
    -2: "RWFM",
    -3: "FWFM",
    -4: "RRFM",
}
# kind -> (d, modified); TVAR = tau^2 MVAR / 3 has the edf of MVAR.
_KINDS = {
    "d1var": (1, False),
    "avar": (2, False),
    "hvar": (3, False),
    "mvar": (2, True),
    "tvar": (2, True),
    "mhvar": (3, True),
}
# Eq. (9): coefficients of s_x(t + k) for k = 0, +-1, ... printed for d = 1..3.
_DIFF_WEIGHTS = {
    1: ((0, 2.0), (1, -1.0), (-1, -1.0)),
    2: ((0, 6.0), (1, -4.0), (-1, -4.0), (2, 1.0), (-2, 1.0)),
    3: (
        (0, 20.0),
        (1, -15.0),
        (-1, -15.0),
        (2, 6.0),
        (-2, 6.0),
        (3, -1.0),
        (-3, -1.0),
    ),
}

# Table 1 (p. 273), modified variances: (alpha, d) -> (a0, a1).
_TABLE_1: dict[tuple[int, int], tuple[float, float]] = {
    (2, 1): (2.0 / 3.0, 1.0 / 3.0),
    (2, 2): (7.0 / 9.0, 1.0 / 2.0),
    (2, 3): (22.0 / 25.0, 2.0 / 3.0),
    (1, 1): (0.840, 0.345),
    (1, 2): (0.997, 0.616),
    (1, 3): (1.141, 0.843),
    (0, 1): (1.079, 0.368),
    (0, 2): (1.033, 0.607),
    (0, 3): (1.184, 0.848),
    (-1, 2): (1.048, 0.534),
    (-1, 3): (1.180, 0.816),
    (-2, 2): (1.302, 0.535),
    (-2, 3): (1.175, 0.777),
    (-3, 3): (1.194, 0.703),
    (-4, 3): (1.489, 0.702),
}
# Table 2 (p. 274), unmodified variances: (alpha, d) -> (a0, a1).
_TABLE_2: dict[tuple[int, int], tuple[float, float]] = {
    (2, 1): (3.0 / 2.0, 1.0 / 2.0),
    (2, 2): (35.0 / 18.0, 1.0),
    (2, 3): (231.0 / 100.0, 3.0 / 2.0),
    (1, 1): (78.6, 25.2),
    (1, 2): (790.0, 410.0),
    (1, 3): (9950.0, 6520.0),
    (0, 1): (2.0 / 3.0, 1.0 / 6.0),
    (0, 2): (2.0 / 3.0, 1.0 / 3.0),
    (0, 3): (7.0 / 9.0, 1.0 / 2.0),
    (-1, 2): (0.852, 0.375),
    (-1, 3): (0.997, 0.617),
    (-2, 2): (1.079, 0.368),
    (-2, 3): (1.033, 0.607),
    (-3, 3): (1.053, 0.553),
    (-4, 3): (1.302, 0.535),
}
# Table 3 (p. 274), logarithmic denominator for alpha = 1: d -> (b0, b1).
_TABLE_3: dict[int, tuple[float, float]] = {
    1: (6.0, 4.0),
    2: (15.23, 12.0),
    3: (47.8, 40.0),
}


@dataclass(frozen=True)
class GreenhallEdf:
    """Degrees of freedom with the inputs and the branch that produced them.

    Attributes:
        edf: The equivalent degrees of freedom.
        alpha: Frequency-noise exponent (2 WHPM ... -4 RRFM).
        noise: Its name, for example ``"WHFM"``.
        d: Order of the phase difference (1, 2 or 3).
        m: Averaging factor ``tau / tau_0``.
        n_phase: Number of phase data ``N``.
        modified: ``True`` for the modified variance (``F = 1``).
        overlapped: ``True`` for the overlapped estimator (``S = m``).
        n_terms: ``M`` of Eq. (11), the number of summands.
        j_terms: ``J`` of Eq. (12).
        version: ``"full"`` or ``"simplified"``.
        branch: The case of Section 3.6 and its sub-branch, for example
            ``"case 2: table"`` (``"eq. (13)"`` for the simplified version).

    References:
        [EQ-MEAS-SIG-041], [EQ-MEAS-SIG-042], [REF-GREENHALL-RILEY-2004].

    """

    edf: float
    alpha: int
    noise: str
    d: int
    m: int
    n_phase: int
    modified: bool
    overlapped: bool
    n_terms: int
    j_terms: int
    version: str
    branch: str


@_equation("EQ-MEAS-SIG-040")
@_source("REF-GREENHALL-RILEY-2004", where="Eq. (7)", relation="background")
@_scientific_method(
    "uncertis.greenhall_sw", operation="measurement.signal.difference_autocovariance"
)
def greenhall_sw(t: float, alpha: int) -> float:
    """Return the generalized autocovariance ``s_w(t, alpha)`` of Eq. (7).

    The values are ``-|t|``, ``t^2 ln|t|``, ``|t|^3``, ``-t^4 ln|t|``,
    ``-|t|^5``, ``t^6 ln|t|`` and ``|t|^7`` for ``alpha`` = 2, 1, 0, -1, -2,
    -3, -4; the entries with a logarithm are 0 at ``t = 0``.

    Args:
        t: Lag (any finite real).
        alpha: One of 2, 1, 0, -1, -2, -3, -4.

    Returns:
        ``s_w(t, alpha)``.

    Raises:
        ValueError: If ``alpha`` is not one of the seven exponents.

    Equation:
        [EQ-MEAS-SIG-040].

    References:
        [EQ-MEAS-SIG-040], [REF-GREENHALL-RILEY-2004].

    """
    a = abs(t)
    if alpha == 2:
        return -a
    if alpha == 1:
        return 0.0 if a == 0.0 else t * t * math.log(a)
    if alpha == 0:
        return a**3
    if alpha == -1:
        return 0.0 if a == 0.0 else -(t**4) * math.log(a)
    if alpha == -2:
        return -(a**5)
    if alpha == -3:
        return 0.0 if a == 0.0 else t**6 * math.log(a)
    if alpha == -4:
        return a**7
    raise ValueError(f"alpha must be one of {GREENHALL_ALPHAS}")


@_equation("EQ-MEAS-SIG-040")
@_source("REF-GREENHALL-RILEY-2004", where="Eq. (7)", relation="background")
@_scientific_method(
    "uncertis.greenhall_sx", operation="measurement.signal.difference_autocovariance"
)
def greenhall_sx(t: float, f: float, alpha: int) -> float:
    """Return ``s_x(t, F, alpha)`` of Eq. (8).

    ``F^2 [2 s_w(t) - s_w(t - 1/F) - s_w(t + 1/F)]`` for finite ``F``, and
    ``s_w(t, alpha + 2)`` for ``F = inf`` (the limit, valid for
    ``-4 <= alpha <= 0``).

    Args:
        t: Lag.
        f: Filter factor ``F``, positive (``math.inf`` allowed).
        alpha: Frequency-noise exponent.

    Returns:
        ``s_x(t, F, alpha)``.

    Raises:
        ValueError: If ``F`` is not positive, or ``F`` is infinite with
            ``alpha`` outside ``-4 .. 0``.

    Equation:
        [EQ-MEAS-SIG-040].

    References:
        [EQ-MEAS-SIG-040], [REF-GREENHALL-RILEY-2004].

    """
    if not f > 0.0:
        raise ValueError("F must be positive")
    if math.isinf(f):
        if not -4 <= alpha <= 0:
            raise ValueError("F = inf needs -4 <= alpha <= 0")
        return greenhall_sw(t, alpha + 2)
    eps = 1.0 / f
    return (
        f
        * f
        * (
            2.0 * greenhall_sw(t, alpha)
            - greenhall_sw(t - eps, alpha)
            - greenhall_sw(t + eps, alpha)
        )
    )


@_equation("EQ-MEAS-SIG-040")
@_source("REF-GREENHALL-RILEY-2004", where="Eq. (7)", relation="background")
@_scientific_method(
    "uncertis.greenhall_sz", operation="measurement.stability.greenhall_autocovariance"
)
def greenhall_sz(t: float, f: float, alpha: int, d: int) -> float:
    """Return ``s_z(t, F, alpha, d)`` of Eq. (9).

    The autocovariance of the d-th difference ``z``, from the printed
    expansions for ``d = 1, 2, 3``, for example ``6 s_x(t) - 4 s_x(t - 1) -
    4 s_x(t + 1) + s_x(t - 2) + s_x(t + 2)`` for ``d = 2``.

    Args:
        t: Lag in units of ``tau``.
        f: Filter factor ``F``.
        alpha: Frequency-noise exponent.
        d: Order of the difference, 1, 2 or 3.

    Returns:
        ``s_z(t, F, alpha, d)``.

    Raises:
        ValueError: If ``d`` is not 1, 2 or 3 or the other arguments are
            invalid.

    Equation:
        [EQ-MEAS-SIG-040].

    References:
        [EQ-MEAS-SIG-040], [REF-GREENHALL-RILEY-2004].

    """
    if d not in _DIFF_WEIGHTS:
        raise ValueError("d must be 1, 2 or 3")
    return sum(w * greenhall_sx(t + k, f, alpha) for k, w in _DIFF_WEIGHTS[d])


@_equation("EQ-MEAS-SIG-041")
@_source("REF-GREENHALL-RILEY-2004", where="Eqs. (1), (6)", relation="background")
def _basic_sum(
    j_terms: int, m_terms: float, s: float, f: float, alpha: int, d: int
) -> tuple[float, float]:
    """Return ``BasicSum`` of Eq. (10) and ``s_z^2(0)``.

    Args:
        j_terms: ``J``, the number of lags (at least 1).
        m_terms: ``M`` (a real number in the third sub-branches).
        s: Stride factor ``S`` (real).
        f: Filter factor ``F``.
        alpha: Frequency-noise exponent.
        d: Order of the difference.

    Returns:
        ``(BasicSum, s_z^2(0, F, alpha, d))``.

    Equation:
        [EQ-MEAS-SIG-041].

    References:
        [EQ-MEAS-SIG-041], [REF-GREENHALL-RILEY-2004].

    """
    s0 = greenhall_sz(0.0, f, alpha, d) ** 2
    total = s0
    total += (1.0 - j_terms / m_terms) * greenhall_sz(j_terms / s, f, alpha, d) ** 2
    for j in range(1, j_terms):
        total += 2.0 * (1.0 - j / m_terms) * greenhall_sz(j / s, f, alpha, d) ** 2
    return total, s0


@_equation("EQ-MEAS-SIG-041")
@_source("REF-GREENHALL-RILEY-2004", where="Eqs. (1), (6)", relation="background")
def _edf_from_sum(
    j_terms: int,
    m_terms: float,
    s: float,
    f: float,
    alpha: int,
    d: int,
    norm_terms: float,
    s0_override: float | None = None,
) -> float:
    """Return ``s_z^2(0) * norm_terms / BasicSum``, the degrees of freedom.

    Args:
        j_terms: ``J`` for :func:`_basic_sum`.
        m_terms: ``M`` for :func:`_basic_sum`.
        s: Stride factor passed to the sum.
        f: Filter factor passed to the sum.
        alpha: Frequency-noise exponent.
        d: Order of the difference.
        norm_terms: The count that multiplies ``s_z^2(0)`` in the
            denominator (``M`` or ``J_max``).
        s0_override: Replacement for ``s_z^2(0)`` in the denominator (the
            ``(b0 + b1 ln m)^2`` of Case 3), or ``None``.

    Returns:
        The degrees of freedom.

    Equation:
        [EQ-MEAS-SIG-041].

    References:
        [EQ-MEAS-SIG-041], [REF-GREENHALL-RILEY-2004].

    """
    total, s0 = _basic_sum(j_terms, m_terms, s, f, alpha, d)
    denominator = (s0 if s0_override is None else s0_override) * norm_terms
    return denominator / total


@_equation("EQ-MEAS-SIG-042")
def _table_pair(
    table: dict[tuple[int, int], tuple[float, float]], alpha: int, d: int, name: str
) -> tuple[float, float]:
    """Return ``(a0, a1)`` from a printed table or refuse an empty cell.

    Args:
        table: Table 1 or Table 2.
        alpha: Frequency-noise exponent.
        d: Order of the difference.
        name: Table name for the message.

    Returns:
        The coefficient pair.

    Raises:
        ValueError: If the paper prints no entry for ``(alpha, d)``.

    References:
        [EQ-MEAS-SIG-042]. No mathematical equation is evaluated.

    """
    if (alpha, d) not in table:
        raise ValueError(f"{name} prints no entry for alpha={alpha}, d={d}")
    return table[(alpha, d)]


@_equation("EQ-MEAS-SIG-043")
@_source("REF-GREENHALL-RILEY-2004", where="Section 3.6.4", relation="background")
def _whpm_edf(d: int, m_terms: int, r: float) -> tuple[float, str]:
    """Return the closed-form degrees of freedom of Case 4 (WHPM).

    Args:
        d: Order of the difference.
        m_terms: ``M``.
        r: ``M / S``.

    Returns:
        ``(edf, branch)``.

    Equation:
        [EQ-MEAS-SIG-043].

    References:
        [EQ-MEAS-SIG-043], [REF-GREENHALL-RILEY-2004].

    """
    k_top = math.ceil(r)
    c2 = math.comb(2 * d, d) ** 2
    if k_top <= d:
        acc = sum((1.0 - k / r) * math.comb(2 * d, d - k) ** 2 for k in range(1, k_top))
        return m_terms / (1.0 + 2.0 / c2 * acc), "case 4: closed form"
    a0 = math.comb(4 * d, 2 * d) / c2
    a1 = d / 2.0
    return m_terms / (a0 - a1 / r), "case 4: a0, a1"


@_equation("EQ-MEAS-SIG-041")
@_equation("EQ-MEAS-SIG-042")
@_equation("EQ-MEAS-SIG-043")
@_source("REF-GREENHALL-RILEY-2004", where=None, relation="background")
@_scientific_method(
    "uncertis.greenhall_riley_edf",
    operation="measurement.signal.stability_variance_edf",
)
def greenhall_riley_edf(
    alpha: int,
    d: int,
    m: int,
    n_phase: int,
    *,
    modified: bool = False,
    overlapped: bool = True,
    version: str = "full",
    j_max: int = 100,
) -> GreenhallEdf:
    """Return the degrees of freedom of a stability-variance estimator.

    ``version="full"`` follows Section 3.6 of the paper (four cases, Tables
    1 to 3, summation limited to ``j_max`` terms); ``version="simplified"``
    is Eq. (13), the sum truncated at ``J = min(M, (d + 1) S)``. A modified
    variance is ``F = 1``, an unmodified one ``F = m``; the overlapped
    estimator has ``S = m``, the nonoverlapped one ``S = 1``.

    Args:
        alpha: Frequency-noise exponent, one of 2, 1, 0, -1, -2, -3, -4
            (WHPM, FLPM, WHFM, FLFM, RWFM, FWFM, RRFM), with
            ``alpha + 2 d > 1``.
        d: Order of the phase difference: 1 (first difference), 2 (Allan)
            or 3 (Hadamard).
        m: Averaging factor ``tau / tau_0``, a positive integer.
        n_phase: Number of phase data ``N``; must be at least
            ``L = m / F + m d`` (Eq. (11)).
        modified: ``True`` for the modified variance.
        overlapped: ``True`` for the overlapped estimator.
        version: ``"full"`` or ``"simplified"``.
        j_max: ``J_max`` of the full version (paper suggestion 100), at
            least 10.

    Returns:
        A :class:`GreenhallEdf`.

    Raises:
        ValueError: If an argument is out of range, ``alpha + 2 d <= 1``,
            there are too few data, or the paper prints no table entry for
            the combination.

    Equation:
        [EQ-MEAS-SIG-041], [EQ-MEAS-SIG-042], [EQ-MEAS-SIG-043].

    References:
        [EQ-MEAS-SIG-041], [EQ-MEAS-SIG-042], [EQ-MEAS-SIG-043],
        [REF-GREENHALL-RILEY-2004].

    """
    for name, value in (("m", m), ("n_phase", n_phase), ("j_max", j_max)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if alpha not in GREENHALL_ALPHAS:
        raise ValueError(f"alpha must be one of {GREENHALL_ALPHAS}")
    if d not in _DIFF_WEIGHTS:
        raise ValueError("d must be 1, 2 or 3")
    if alpha + 2 * d <= 1:
        raise ValueError("the algorithm needs alpha + 2 d > 1")
    if version not in ("full", "simplified"):
        raise ValueError("version must be 'full' or 'simplified'")
    if j_max < 10:
        raise ValueError("j_max must be at least 10")
    f = 1 if modified else m
    s = m if overlapped else 1
    length = m // f + m * d
    if n_phase < length:
        raise ValueError(f"not enough data: N = {n_phase} < L = {length}")
    m_terms = 1 + (s * (n_phase - length)) // m
    j_terms = min(m_terms, (d + 1) * s)
    r = m_terms / s

    def result(edf: float, branch: str) -> GreenhallEdf:
        """Wrap a value with its inputs.

        Args:
            edf: The degrees of freedom.
            branch: Branch label.

        Returns:
            The record.

        References:
            [EQ-MEAS-SIG-041]. No mathematical equation is evaluated.

        """
        return GreenhallEdf(
            edf,
            alpha,
            _NOISE_NAMES[alpha],
            d,
            m,
            n_phase,
            modified,
            overlapped,
            m_terms,
            j_terms,
            version,
            branch,
        )

    if version == "simplified":
        edf = _edf_from_sum(j_terms, m_terms, s, float(f), alpha, d, m_terms)
        return result(edf, "eq. (13)")
    if f == 1:
        # Case 1 (Section 3.6.1): modified variances and F = m = 1.
        if j_terms <= j_max:
            edf = _edf_from_sum(j_terms, m_terms, s, 1.0, alpha, d, m_terms)
            return result(edf, "case 1: sum")
        if r >= d + 1:
            a0, a1 = _table_pair(_TABLE_1, alpha, d, "Table 1")
            return result(r / (a0 - a1 / r), "case 1: table")
        mp = j_max / r
        edf = _edf_from_sum(j_max, j_max, mp, 1.0, alpha, d, j_max)
        return result(edf, "case 1: reduced sum")
    if alpha <= 0:
        # Case 2 (Section 3.6.2): unmodified, WHFM to RRFM.
        if j_terms <= j_max:
            fp = float(m) if m * (d + 1) <= j_max else math.inf
            edf = _edf_from_sum(j_terms, m_terms, s, fp, alpha, d, m_terms)
            return result(edf, "case 2: sum")
        if r >= d + 1:
            a0, a1 = _table_pair(_TABLE_2, alpha, d, "Table 2")
            return result(r / (a0 - a1 / r), "case 2: table")
        mp = j_max / r
        edf = _edf_from_sum(j_max, j_max, mp, math.inf, alpha, d, j_max)
        return result(edf, "case 2: reduced sum")
    if alpha == 1:
        # Case 3 (Section 3.6.3): unmodified, flicker PM.
        if j_terms <= j_max:
            edf = _edf_from_sum(j_terms, m_terms, s, float(m), 1, d, m_terms)
            return result(edf, "case 3: sum")
        b0, b1 = _TABLE_3[d]
        denominator = (b0 + b1 * math.log(m)) ** 2
        if r >= d + 1:
            a0, a1 = _table_pair(_TABLE_2, 1, d, "Table 2")
            return result(denominator * r / (a0 - a1 / r), "case 3: table")
        mp = j_max / r
        edf = _edf_from_sum(j_max, j_max, mp, mp, 1, d, j_max, denominator)
        return result(edf, "case 3: reduced sum")
    # Case 4 (Section 3.6.4): unmodified, white PM.
    edf, branch = _whpm_edf(d, m_terms, r)
    return result(edf, branch)


@_equation("EQ-MEAS-SIG-041")
@_equation("EQ-MEAS-SIG-044")
@_source("REF-GREENHALL-RILEY-2004", where=None, relation="background")
@_source("REF-WEISS-NIST1436", where="P. 5", relation="background")
@_scientific_method(
    "uncertis.stability_variance_edf", operation="measurement.stability.equivalent_dof"
)
def stability_variance_edf(
    kind: str,
    alpha: int,
    m: int,
    n_phase: int,
    *,
    overlapped: bool = True,
    version: str = "full",
    j_max: int = 100,
) -> GreenhallEdf:
    """Return the degrees of freedom for a named stability variance.

    ``"avar"`` is the Allan variance (``d = 2``), ``"hvar"`` the Hadamard
    variance (``d = 3``), ``"mvar"`` the modified Allan variance (``d = 2``,
    ``F = 1``), ``"mhvar"`` the modified Hadamard variance, ``"d1var"`` the
    first-difference variance and ``"tvar"`` the time variance
    ``tau^2 MVAR / 3``, which has the degrees of freedom of ``"mvar"``
    because the quotient ``2 (E V)^2 / var V`` of Eq. (1) is unchanged by a
    constant factor (NIST 1436 gives MDEV and TDEV the same factors).

    Args:
        kind: One of ``GREENHALL_KINDS``.
        alpha: Frequency-noise exponent.
        m: Averaging factor.
        n_phase: Number of phase data.
        overlapped: ``True`` for the overlapped estimator.
        version: ``"full"`` or ``"simplified"``.
        j_max: ``J_max`` of the full version.

    Returns:
        A :class:`GreenhallEdf`.

    Raises:
        ValueError: If ``kind`` is unknown or an argument is out of range.

    Equation:
        [EQ-MEAS-SIG-044].

    References:
        [EQ-MEAS-SIG-044], [EQ-MEAS-SIG-041], [REF-GREENHALL-RILEY-2004],
        [REF-WEISS-NIST1436].

    """
    if kind not in _KINDS:
        raise ValueError(f"kind must be one of {GREENHALL_KINDS}")
    d, modified = _KINDS[kind]
    return greenhall_riley_edf(
        alpha,
        d,
        m,
        n_phase,
        modified=modified,
        overlapped=overlapped,
        version=version,
        j_max=j_max,
    )
