"""Equivalent degrees of freedom of stability variances from NIST SP 1065.

An additional, named option next to the moment-matched degrees of freedom of
:func:`uncertis.measurement.signal.multitaper.deviation_edf`. The caller chooses
which one to use and passes the value on to
:func:`uncertis.measurement.signal.spectral.allan_confidence_interval` or to
:func:`uncertis.measurement.signal.multitaper.deviation_interval` through its
``edf`` argument; nothing is substituted silently.

Implemented, each exactly as printed in the handbook (page numbers are those
printed on the pages):

- overlapping Allan variance, Table 5 (p. 40), by delegation to
  :func:`uncertis.measurement.signal.spectral.allan_edf`;
- total variance, ``edf = b (T / tau) - c`` with the coefficients of Table 7
  (p. 41) or those printed with three decimals in the text of Section 5.2.11
  (p. 24), and for white and flicker PM noise the overlapping Allan value
  plus 2 (p. 24) [EQ-MEAS-SIG-026];
- modified total variance, ``edf = b (T / tau) - c`` with Table 8 (p. 41)
  [EQ-MEAS-SIG-027].

Greenhall's full algorithm for the Allan, modified Allan, time and Hadamard
variances (p. 38 names it and plots results, p. 41 refers to its source; no
steps are printed) and the ``MVAR`` rule of p. 41, which reuses it, are not
computed from the handbook here; they are in
:mod:`uncertis.measurement.signal.greenhall_edf`. Also not implemented here,
because the handbook does not give enough to compute them: the Hadamard
limiting form ``1 / edf = (1 / p) (a0 - a1 / p)`` of Table 6 (p. 41),
because the text defines neither ``p`` nor how the small-``m`` summation is
evaluated; and Theo1, whose Table 3 formulae are in
``measurement.theo1.theo1_edf``. Requesting any of them here raises
``ValueError``.

Conventions. ``alpha`` is the power-law exponent of the frequency noise
(2 W PM, 1 F PM, 0 W FM, -1 F FM, -2 RW FM). ``record_over_tau`` is the ratio
``T / tau`` of the record length to the averaging time; the handbook says
only "the length of the data record", so the caller supplies the ratio in
the sense they use and the module does not derive it from ``N``. The
formula ``b (T / tau) - c`` can be non-positive for a short record; that is
refused.

Complexity. All functions are ``O(1)``.

References:
    [EQ-MEAS-SIG-013], [EQ-MEAS-SIG-026], [EQ-MEAS-SIG-027],
    [REF-RILEY-2008].

"""

from __future__ import annotations

from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._checks import integer_at_least, known_number
from uncertis.measurement.signal.spectral import allan_edf

__all__ = [
    "SP1065_EDF_ESTIMATORS",
    "Sp1065Edf",
    "modified_total_variance_edf",
    "sp1065_edf",
    "total_variance_edf",
]

SP1065_EDF_ESTIMATORS = ("oavar", "totvar", "mtot")

_NOISE_NAMES = {2: "W PM", 1: "F PM", 0: "W FM", -1: "F FM", -2: "RW FM"}

# Table 7 of SP 1065 (p. 41): total variance, frequency-noise types only.
_TOTVAR_TABLE = {0: (1.50, 0.0), -1: (1.17, 0.22), -2: (0.93, 0.36)}
# Section 5.2.11 of SP 1065 (p. 24): the same coefficients to three decimals.
_TOTVAR_TEXT = {0: (1.500, 0.0), -1: (1.168, 0.222), -2: (0.927, 0.358)}
# Table 8 of SP 1065 (p. 41): modified total variance.
_MTOT_TABLE = {
    2: (1.90, 2.10),
    1: (1.20, 1.40),
    0: (1.10, 1.20),
    -1: (0.85, 0.50),
    -2: (0.75, 0.31),
}
_TOTVAR_SOURCES = {"table7": _TOTVAR_TABLE, "text": _TOTVAR_TEXT}


@dataclass(frozen=True)
class Sp1065Edf:
    """Equivalent degrees of freedom with the formula that produced them.

    Attributes:
        edf: The equivalent chi-square degrees of freedom.
        estimator: ``"oavar"``, ``"totvar"`` or ``"mtot"``.
        alpha: Power-law exponent of the frequency noise.
        noise: Its name, for example ``"F FM"``.
        formula: Short description of the rule used, with the SP 1065 table
            or page.

    References:
        [EQ-MEAS-SIG-026], [EQ-MEAS-SIG-027], [REF-RILEY-2008].

    """

    edf: float
    estimator: str
    alpha: int
    noise: str
    formula: str


@_equation("EQ-MEAS-SIG-026")
def _check_alpha(alpha: int, allowed: tuple[int, ...]) -> int:
    """Return ``alpha`` after checking it against the allowed exponents.

    Args:
        alpha: Candidate power-law exponent.
        allowed: The exponents the formula covers.

    Returns:
        ``alpha`` unchanged.

    Raises:
        ValueError: If ``alpha`` is not an integer in ``allowed``.

    References:
        [EQ-MEAS-SIG-026]. No mathematical equation is evaluated.

    """
    if isinstance(alpha, bool) or not isinstance(alpha, int) or alpha not in allowed:
        raise ValueError(f"alpha must be one of {allowed}")
    return alpha


@_equation("EQ-MEAS-SIG-026")
@_source(
    "REF-RILEY-2008",
    where="Table 7",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (doi.org).",
)
def _linear_edf(b: float, c: float, record_over_tau: float) -> float:
    """Return ``b (T / tau) - c`` after checking the ratio and the result.

    Args:
        b: Slope coefficient.
        c: Offset coefficient.
        record_over_tau: The ratio ``T / tau``, finite and positive.

    Returns:
        The degrees of freedom.

    Raises:
        ValueError: If the ratio is not finite and positive or the result is
            not positive.

    Equation:
        [EQ-MEAS-SIG-026].

    References:
        [EQ-MEAS-SIG-026], [REF-RILEY-2008].

    """
    ratio = require_finite_real(record_over_tau, name="record_over_tau")
    if not ratio > 0.0:
        raise ValueError("record_over_tau must be positive")
    edf = b * ratio - c
    if not edf > 0.0:
        raise ValueError("b (T / tau) - c is not positive: the record is too short")
    return edf


@_equation("EQ-MEAS-SIG-013")
@_equation("EQ-MEAS-SIG-026")
@_source(
    "REF-RILEY-2008",
    where="Section 5.4.2, Table 7",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (doi.org).",
)
@_scientific_method(
    "uncertis.total_variance_edf", operation="measurement.signal.stability_variance_edf"
)
def total_variance_edf(
    alpha: int,
    *,
    coefficients: str = "table7",
    record_over_tau: float | None = None,
    n_phase: int | None = None,
    m: int | None = None,
) -> float:
    """Return the SP 1065 degrees of freedom of the total variance.

    For white, flicker and random-walk FM noise (``alpha`` 0, -1, -2) the
    value is ``b (T / tau) - c`` with ``record_over_tau = T / tau``. For
    white and flicker PM noise (``alpha`` 2, 1) SP 1065 (p. 24) states that
    the degrees of freedom are those of the overlapping Allan variance of
    Table 5 plus 2; that needs ``n_phase`` and ``m``.

    Args:
        alpha: Power-law exponent, one of 2, 1, 0, -1, -2.
        coefficients: ``"table7"`` for the two-decimal coefficients of
            Table 7 (p. 41) or ``"text"`` for the three-decimal ones of
            Section 5.2.11 (p. 24); ignored for PM noise.
        record_over_tau: ``T / tau``, required for FM noise.
        n_phase: Number of phase data ``N``, required for PM noise.
        m: Averaging factor, required for PM noise.

    Returns:
        The equivalent degrees of freedom.

    Raises:
        ValueError: If ``alpha`` or ``coefficients`` is unknown, a required
            argument is missing, or the result is not positive.

    Equation:
        [EQ-MEAS-SIG-026].

    References:
        [EQ-MEAS-SIG-026], [EQ-MEAS-SIG-013], [REF-RILEY-2008, Section 5.4.2, Table 7].

    """
    if record_over_tau is not None:
        known_number(record_over_tau, "record_over_tau")
    if n_phase is not None:
        integer_at_least(n_phase, "n_phase", 0)
    if m is not None:
        integer_at_least(m, "m", 0)
    _check_alpha(alpha, (2, 1, 0, -1, -2))
    if coefficients not in _TOTVAR_SOURCES:
        raise ValueError(f"coefficients must be one of {tuple(_TOTVAR_SOURCES)}")
    if alpha in (2, 1):
        if n_phase is None or m is None:
            raise ValueError("PM noise needs n_phase and m (Allan value plus 2)")
        return allan_edf(n_phase, m, alpha) + 2.0
    if record_over_tau is None:
        raise ValueError("FM noise needs record_over_tau")
    b, c = _TOTVAR_SOURCES[coefficients][alpha]
    return _linear_edf(b, c, record_over_tau)


@_equation("EQ-MEAS-SIG-027")
@_source(
    "REF-RILEY-2008",
    where="Table 8",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (doi.org).",
)
@_scientific_method(
    "uncertis.modified_total_variance_edf",
    operation="measurement.stability.equivalent_dof",
)
def modified_total_variance_edf(alpha: int, record_over_tau: float) -> float:
    """Return the SP 1065 degrees of freedom of the modified total variance.

    ``b (T / tau) - c`` with the coefficients of Table 8 (p. 41) for white
    and flicker PM and for white, flicker and random-walk FM noise.

    Args:
        alpha: Power-law exponent, one of 2, 1, 0, -1, -2.
        record_over_tau: The ratio ``T / tau``.

    Returns:
        The equivalent degrees of freedom.

    Raises:
        ValueError: If ``alpha`` is unknown, the ratio is not finite and
            positive, or the result is not positive.

    Equation:
        [EQ-MEAS-SIG-027].

    References:
        [EQ-MEAS-SIG-027], [REF-RILEY-2008].

    """
    _check_alpha(alpha, (2, 1, 0, -1, -2))
    b, c = _MTOT_TABLE[alpha]
    return _linear_edf(b, c, record_over_tau)


@_equation("EQ-MEAS-SIG-013")
@_equation("EQ-MEAS-SIG-026")
@_equation("EQ-MEAS-SIG-027")
@_source(
    "REF-RILEY-2008",
    where="Section 5.4.1",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (doi.org).",
)
@_scientific_method(
    "uncertis.sp1065_edf", operation="measurement.stability.equivalent_dof"
)
def sp1065_edf(
    estimator: str,
    alpha: int,
    *,
    n_phase: int | None = None,
    m: int | None = None,
    record_over_tau: float | None = None,
    coefficients: str = "table7",
) -> Sp1065Edf:
    """Return SP 1065 degrees of freedom for a named estimator.

    The caller names the estimator and the noise type; the result records
    which printed rule produced the number.

    Args:
        estimator: ``"oavar"`` (Table 5), ``"totvar"`` (Table 7 or the
            PM rule of p. 24) or ``"mtot"`` (Table 8). ``"avar"``,
            ``"mvar"``, ``"tvar"``, ``"hvar"`` and ``"theo1"`` are refused
            here (Theo1 is ``measurement.theo1.theo1_edf``).
        alpha: Power-law exponent, one of 2, 1, 0, -1, -2.
        n_phase: Number of phase data ``N``; needed for ``oavar`` and for
            ``totvar`` with PM noise.
        m: Averaging factor; needed with ``n_phase``.
        record_over_tau: ``T / tau``; needed for ``totvar`` with FM noise
            and for ``mtot``.
        coefficients: ``"table7"`` or ``"text"``, for ``totvar`` only.

    Returns:
        An :class:`Sp1065Edf`.

    Raises:
        ValueError: If the estimator is not supported or an argument is
            missing or out of range.

    Equation:
        [EQ-MEAS-SIG-026], [EQ-MEAS-SIG-027].

    References:
        [EQ-MEAS-SIG-013], [EQ-MEAS-SIG-026], [EQ-MEAS-SIG-027],
        [REF-RILEY-2008, Section 5.4.1].

    """
    if record_over_tau is not None:
        known_number(record_over_tau, "record_over_tau")
    if n_phase is not None:
        integer_at_least(n_phase, "n_phase", 0)
    if m is not None:
        integer_at_least(m, "m", 0)
    if estimator not in SP1065_EDF_ESTIMATORS:
        raise ValueError(
            f"estimator must be one of {SP1065_EDF_ESTIMATORS}; Greenhall's "
            "algorithm is in uncertis.measurement.signal.greenhall_edf and the "
            "Hadamard form is not implemented"
        )
    _check_alpha(alpha, (2, 1, 0, -1, -2))
    noise = _NOISE_NAMES[alpha]
    if estimator == "oavar":
        if n_phase is None or m is None:
            raise ValueError("oavar needs n_phase and m")
        return Sp1065Edf(
            allan_edf(n_phase, m, alpha), estimator, alpha, noise, "Table 5, p. 40"
        )
    if estimator == "totvar":
        value = total_variance_edf(
            alpha,
            coefficients=coefficients,
            record_over_tau=record_over_tau,
            n_phase=n_phase,
            m=m,
        )
        if alpha in (2, 1):
            rule = "overlapping Allan Table 5 plus 2, p. 24"
        else:
            page = "Table 7, p. 41" if coefficients == "table7" else "text, p. 24"
            rule = f"b (T / tau) - c, {page}"
        return Sp1065Edf(value, estimator, alpha, noise, rule)
    if record_over_tau is None:
        raise ValueError("mtot needs record_over_tau")
    return Sp1065Edf(
        modified_total_variance_edf(alpha, record_over_tau),
        estimator,
        alpha,
        noise,
        "b (T / tau) - c, Table 8, p. 41",
    )
