"""Independent producer of the acceptance fixtures AF-01 .. AF-15.

This module computes the expected value of every fixture it covers from the
definitions alone: exact ``fractions.Fraction`` arithmetic, closed forms,
enumeration, and (for irrational numbers) 60-digit ``decimal`` evaluation
that is rounded once to a float. It imports nothing from ``probstat``; a
meta-test in ``tests/test_engineering_acceptance_fixtures.py`` checks that by
syntax tree and by a clean interpreter. The consumer test compares the
existing public APIs with the plain data returned here.

Fixtures covered: AF-01, AF-02, AF-03, AF-05, AF-06, AF-09, AF-10, AF-11,
AF-14 and AF-15. The remaining identifiers (AF-04, AF-07, AF-08, AF-12 and
AF-13) belong to derivative, implicit-solve, ODE-event, rare-event and
two-phase work and are deliberately absent.

Data conventions:
    * an exact rational is a ``Fraction``; a vector is a ``tuple`` and a
      matrix a ``tuple`` of row ``tuple`` objects;
    * an irrational target is a ``float`` obtained from a 60-digit decimal
      evaluation (rounded once), under a key whose name ends in the quantity
      it names (``logdet``, ``log_likelihood``, ...);
    * every fixture function returns a fresh ``dict`` whose ``"id"`` entry is
      the fixture identifier.

Each fixture function also verifies its own algebra (a determinant against
its closed form, an inverse against the identity, and so on) and raises
``AssertionError`` if the producer disagrees with itself.

References:
    [REF-GOLUB-VANLOAN-2013, Section 4.2], [REF-LINDLEY-1956],
    [REF-JCGM-100-2008], [REF-NASA-CARA-HANDBOOK, Appendix N].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from decimal import Decimal, localcontext
from fractions import Fraction
from typing import Any

Q = Fraction
Vec = tuple[Fraction, ...]
Mat = tuple[tuple[Fraction, ...], ...]

_PRECISION = 60


# ---------------------------------------------------------------------------
# Exact helpers: no dependence on any library under test
# ---------------------------------------------------------------------------


def frac_matrix(rows: Sequence[Sequence[Any]]) -> Mat:
    """Return a matrix of ``Fraction`` entries from row sequences.

    Args:
        rows: Rows of ints, ``Fraction`` objects or strings such as ``"1/4"``.

    Returns:
        The matrix as nested tuples.

    References:
        No mathematical equation is evaluated.

    """
    return tuple(tuple(Fraction(v) for v in row) for row in rows)


def mat_mul(a: Mat, b: Mat) -> Mat:
    """Return the exact product ``A B``.

    Args:
        a: Left matrix.
        b: Right matrix with as many rows as ``a`` has columns.

    Returns:
        The product.

    References:
        Definition of the matrix product.

    """
    cols = tuple(zip(*b, strict=True))
    return tuple(
        tuple(sum((x * y for x, y in zip(row, col, strict=True)), Q(0)) for col in cols)
        for row in a
    )


def mat_vec(a: Mat, v: Vec) -> Vec:
    """Return the exact product ``A v``.

    Args:
        a: Matrix.
        v: Vector with as many entries as ``a`` has columns.

    Returns:
        The product.

    References:
        Definition of the matrix-vector product.

    """
    return tuple(sum((x * y for x, y in zip(row, v, strict=True)), Q(0)) for row in a)


def transpose(a: Mat) -> Mat:
    """Return the transpose of a matrix.

    Args:
        a: Matrix.

    Returns:
        ``A'``.

    References:
        Definition of the transpose.

    """
    return tuple(tuple(col) for col in zip(*a, strict=True))


def identity(n: int) -> Mat:
    """Return the ``n`` by ``n`` identity.

    Args:
        n: Order.

    Returns:
        The identity matrix.

    References:
        Definition of the identity.

    """
    return tuple(tuple(Q(int(i == j)) for j in range(n)) for i in range(n))


def inverse(a: Mat) -> Mat:
    """Return the exact inverse by Gauss-Jordan elimination with pivoting.

    Args:
        a: Invertible square matrix.

    Returns:
        ``A^-1``.

    Raises:
        ZeroDivisionError: If the matrix is singular.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 3.2].

    """
    n = len(a)
    work = [list(row) + list(ident) for row, ident in zip(a, identity(n), strict=True)]
    for col in range(n):
        pivot = next((r for r in range(col, n) if work[r][col] != 0), None)
        if pivot is None:
            raise ZeroDivisionError("singular matrix")
        work[col], work[pivot] = work[pivot], work[col]
        scale = work[col][col]
        work[col] = [v / scale for v in work[col]]
        for r in range(n):
            if r != col and work[r][col] != 0:
                factor = work[r][col]
                work[r] = [
                    x - factor * y for x, y in zip(work[r], work[col], strict=True)
                ]
    return tuple(tuple(row[n:]) for row in work)


def determinant(a: Mat) -> Fraction:
    """Return the exact determinant by elimination.

    Args:
        a: Square matrix.

    Returns:
        ``det A``.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 3.2].

    """
    n = len(a)
    work = [list(row) for row in a]
    det = Q(1)
    for col in range(n):
        pivot = next((r for r in range(col, n) if work[r][col] != 0), None)
        if pivot is None:
            return Q(0)
        if pivot != col:
            work[col], work[pivot] = work[pivot], work[col]
            det = -det
        det *= work[col][col]
        for r in range(col + 1, n):
            factor = work[r][col] / work[col][col]
            work[r] = [x - factor * y for x, y in zip(work[r], work[col], strict=True)]
    return det


def _decimal_ln(value: Fraction) -> Decimal:
    """Return ``ln(value)`` of a positive rational at 60 digits.

    Args:
        value: Positive rational.

    Returns:
        The natural logarithm as a ``Decimal``.

    References:
        Definition of the logarithm; ``decimal`` arithmetic is exact to the
        working precision.

    """
    with localcontext() as context:
        context.prec = _PRECISION
        return Decimal(value.numerator).ln() - Decimal(value.denominator).ln()


def log_fraction(value: Fraction) -> float:
    """Return ``ln(value)`` for a positive rational, rounded once to a float.

    Args:
        value: Positive rational.

    Returns:
        The correctly rounded natural logarithm.

    References:
        Definition of the logarithm.

    """
    return float(_decimal_ln(value))


def sqrt_fraction(value: Fraction) -> float:
    """Return the square root of a non-negative rational as a float.

    Args:
        value: Non-negative rational.

    Returns:
        The square root rounded once from a 60-digit evaluation.

    References:
        Definition of the square root.

    """
    with localcontext() as context:
        context.prec = _PRECISION
        return float((Decimal(value.numerator) / Decimal(value.denominator)).sqrt())


def half_log_two_pi() -> Decimal:
    """Return ``ln(2 pi) / 2`` at 60 digits.

    Returns:
        The constant as a ``Decimal``.

    References:
        Definition of the Gaussian normalisation.

    """
    with localcontext() as context:
        context.prec = _PRECISION
        pi = _decimal_pi()
        return (2 * pi).ln() / 2


def _decimal_pi() -> Decimal:
    """Return pi at 60 digits by the Gauss-Legendre iteration (classical, not read).

    Returns:
        The constant as a ``Decimal``.

    References:
        Gauss-Legendre algorithm; the producer checks the derived log-likelihood
        against the float formula in :func:`af_05`.

    """
    with localcontext() as context:
        context.prec = _PRECISION + 10
        a, b, t, p = (
            Decimal(1),
            Decimal(1) / Decimal(2).sqrt(),
            Decimal(1) / 4,
            Decimal(1),
        )
        for _ in range(8):
            a_next = (a + b) / 2
            b = (a * b).sqrt()
            t -= p * (a - a_next) ** 2
            a = a_next
            p *= 2
        return (a + b) ** 2 / (4 * t)


def gaussian_log_density(
    dimension: int, quadratic: Fraction, log_det: Fraction | float
) -> float:
    """Return ``-1/2 (d ln 2pi + ln det + q)`` from exact pieces.

    Args:
        dimension: Dimension ``d``.
        quadratic: Exact Mahalanobis form ``q``.
        log_det: Either an exact positive determinant (``Fraction``, its
            logarithm is taken at 60 digits) or a float ``ln det``.

    Returns:
        The log-density rounded once to a float.

    References:
        [REF-MARDIA-KENT-BIBBY-1979, Chapter 1].

    """
    with localcontext() as context:
        context.prec = _PRECISION
        ln_det = (
            _decimal_ln(log_det) if isinstance(log_det, Fraction) else Decimal(log_det)
        )
        value = (
            -(
                dimension * 2 * half_log_two_pi()
                + ln_det
                + Decimal(quadratic.numerator) / Decimal(quadratic.denominator)
            )
            / 2
        )
        return float(value)


# ---------------------------------------------------------------------------
# AF-01: SPD factorisation and solve
# ---------------------------------------------------------------------------


def af_01() -> dict[str, object]:
    """Return the AF-01 targets: a 2 by 2 SPD factorisation and its refusals.

    Derivation. For ``A = [[4, 1], [1, 3]]`` the Cholesky recursion gives
    ``L00 = 2``, ``L10 = 1 / L00 = 1/2`` and ``L11^2 = 3 - L10^2 = 11/4``;
    the product ``L L'`` is checked entry by entry. ``det A = 12 - 1 = 11``
    and ``A^-1 = [[3, -1], [-1, 4]] / 11`` from the adjugate formula. The
    right-hand side ``b = (1, 2)`` gives ``x = A^-1 b = (1/11, 7/11)``.
    The three refusal matrices are asymmetric (``A12 = 1``, ``A21 = 2``),
    indefinite (eigenvalues ``1 +- 2``, that is 3 and -1) and singular
    positive semi-definite (eigenvalues 2 and 0). A routine that reads only
    the lower triangle sees the asymmetric matrix as ``[[4, 2], [2, 3]]``
    whose factor is ``L00 = 2``, ``L10 = 1``, ``L11^2 = 2``.

    Returns:
        The fixture data.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 4.2], [EQ-LINALG-001].

    """
    a = frac_matrix([[4, 1], [1, 3]])
    b: Vec = (Q(1), Q(2))
    l00, l10 = Q(2), Q(1, 2)
    l11_squared = Q(3) - l10 * l10
    assert l00 * l00 == a[0][0] and l10 * l00 == a[1][0]
    assert l10 * l10 + l11_squared == a[1][1] and l11_squared == Q(11, 4)
    det = determinant(a)
    assert det == Q(11) == l00 * l00 * l11_squared
    inv = inverse(a)
    assert inv == frac_matrix([[Q(3, 11), Q(-1, 11)], [Q(-1, 11), Q(4, 11)]])
    assert mat_mul(a, inv) == identity(2)
    x = mat_vec(inv, b)
    assert x == (Q(1, 11), Q(7, 11)) and mat_vec(a, x) == b
    return {
        "id": "AF-01",
        "matrix": a,
        "rhs": b,
        "determinant": det,
        "solution": x,
        "inverse": inv,
        "logdet": log_fraction(det),
        "cholesky_exact": {"l00": l00, "l10": l10, "l11_squared": l11_squared},
        "cholesky_lower": (
            (2.0, 0.0),
            (0.5, sqrt_fraction(l11_squared)),
        ),
        "asymmetric": frac_matrix([[4, 1], [2, 3]]),
        "indefinite": frac_matrix([[1, 2], [2, 1]]),
        "singular": frac_matrix([[1, 1], [1, 1]]),
        "lower_triangle_reading": {
            "l00": Q(2),
            "l10": Q(1),
            "l11_squared": Q(2),
            "cholesky_lower": ((2.0, 0.0), (1.0, sqrt_fraction(Q(2)))),
            "determinant": Q(8),
            "logdet": log_fraction(Q(8)),
        },
    }


# ---------------------------------------------------------------------------
# AF-02: shared calibration covariance
# ---------------------------------------------------------------------------


def _shared_offset_covariance(
    size: int, offset_variance: Fraction, noise_variance: Fraction
) -> Mat:
    """Return ``noise * I + offset * 1 1'`` as an exact matrix.

    Args:
        size: Number of readings.
        offset_variance: Variance of the shared offset.
        noise_variance: Variance of each independent error.

    Returns:
        The covariance of ``b + e_i``.

    References:
        [REF-JCGM-100-2008]; the covariance of ``b 1 + e`` is the sum of the
        covariances of its independent parts.

    """
    return tuple(
        tuple(
            offset_variance + (noise_variance if i == j else Q(0)) for j in range(size)
        )
        for i in range(size)
    )


def af_02() -> dict[str, object]:
    """Return the AF-02 targets: four readings that share one offset.

    Derivation. With ``b ~ N(0, 4)`` shared and ``e_i ~ N(0, 1)`` independent,
    ``R = I + 4 1 1'``: diagonal 5, off-diagonal 4. The all-ones vector is an
    eigenvector with eigenvalue ``1 + 4 * 4 = 17`` and the other three
    eigenvalues are 1, so ``det R = 17``. Sherman-Morrison gives
    ``R^-1 = I - (4 / (1 + 4 * 4)) 1 1' = I - (4/17) 1 1'``, hence
    ``R^-1 1 = (1 - 16/17) 1 = 1/17`` per entry. The variance of the mean is
    ``1' R 1 / 16 = (4 * 5 + 12 * 4) / 16 = 17/4``; keeping only the diagonal
    (the wrong independent model) gives ``4 * 5 / 16 = 5/4``. Rows ``[3, 0]``
    of ``R`` form ``[[5, 4], [4, 5]]``; with loadings ``c = (1, 2, 3, 4)`` of the
    offset the covariance is ``4 c c' + I`` and rows ``[3, 0]`` give
    ``[[65, 16], [16, 5]]``, which is not symmetric under the swap of its two
    indices, so it detects a wrong order. Two sessions with a session-scope
    offset and no campaign offset give ``blockdiag(B, B)`` with
    ``B = [[5, 4], [4, 5]]``: the readings of different sessions share
    nothing.

    Returns:
        The fixture data.

    References:
        [REF-JCGM-100-2008], [EQ-MEAS-SRC-001].

    """
    n = 4
    r = _shared_offset_covariance(n, Q(4), Q(1))
    ones: Vec = (Q(1),) * n
    det = determinant(r)
    assert det == Q(17) == 1 + 4 * 4
    inv = inverse(r)
    sherman_morrison = tuple(
        tuple(Q(int(i == j)) - Q(4, 17) for j in range(n)) for i in range(n)
    )
    assert inv == sherman_morrison
    solve_ones = mat_vec(inv, ones)
    assert solve_ones == (Q(1, 17),) * n
    quad = sum(mat_vec(r, ones), Q(0))
    variance_of_mean = quad / (n * n)
    assert variance_of_mean == Q(17, 4)
    diagonal_only = sum((r[i][i] for i in range(n)), Q(0)) / (n * n)
    assert diagonal_only == Q(5, 4)
    block = frac_matrix([[5, 4], [4, 5]])
    two_sessions = tuple(
        tuple(block[i % 2][j % 2] if i // 2 == j // 2 else Q(0) for j in range(n))
        for i in range(n)
    )
    loadings: Vec = (Q(1), Q(2), Q(3), Q(4))
    loaded_cov = tuple(
        tuple(
            Q(4) * loadings[i] * loadings[j] + (Q(1) if i == j else Q(0))
            for j in range(n)
        )
        for i in range(n)
    )
    loaded = {
        "loadings": loadings,
        "covariance": loaded_cov,
        "subset_covariance": frac_matrix(
            [[loaded_cov[3][3], loaded_cov[3][0]], [loaded_cov[0][3], loaded_cov[0][0]]]
        ),
    }
    assert loaded["subset_covariance"] == frac_matrix([[65, 16], [16, 5]])
    return {
        "id": "AF-02",
        "size": n,
        "covariance": r,
        "determinant": det,
        "logdet": log_fraction(det),
        "inverse": inv,
        "solve_ones": solve_ones,
        "variance_of_mean": variance_of_mean,
        "diagonal_only_variance_of_mean": diagonal_only,
        "eigenvalues": (Q(17), Q(1), Q(1), Q(1)),
        "subset_indices": (3, 0),
        "subset_covariance": frac_matrix([[r[3][3], r[3][0]], [r[0][3], r[0][0]]]),
        "two_sessions_covariance": two_sessions,
        "two_sessions_logdet": 2 * log_fraction(Q(9)),
        "loaded": loaded,
        "offset_standard_uncertainty": 2.0,
        "noise_standard_uncertainty": 1.0,
    }


# ---------------------------------------------------------------------------
# AF-03 and AF-10: repeated measurements, calibration and allocation
# ---------------------------------------------------------------------------

#: The shared model of AF-03 and AF-10: ``theta ~ N(0, V)``, shared offset
#: ``b ~ N(0, S)``, readings ``y_i = theta + b + e_i`` with variance ``r`` and
#: calibration readings ``c_j = b + d_j`` with variance ``rc``.
DESIGN_MODEL: dict[str, Fraction] = {
    "prior_variance": Q(1),
    "offset_variance": Q(1, 4),
    "noise_variance": Q(1),
    "calibration_variance": Q(1, 4),
}


def posterior_variance_by_precision(n: int, k: int) -> Fraction:
    """Return ``Var(theta | data)`` from the joint precision of ``(theta, b)``.

    Derivation. With ``n`` readings and ``k`` calibration readings the
    posterior precision of ``(theta, b)`` is
    ``[[1/V + n/r, n/r], [n/r, 1/S + n/r + k/rc]]`` (sum of the prior
    precisions and of ``h h' / variance`` for each reading's loading ``h``).
    The posterior variance of ``theta`` is the first diagonal entry of the
    inverse of that matrix, computed here by exact elimination.

    Args:
        n: Number of science readings.
        k: Number of calibration readings.

    Returns:
        The exact posterior variance of ``theta``.

    References:
        [REF-LINDLEY-1956]; the Gaussian posterior precision is the sum of
        the prior precision and the information of the data.

    """
    v, s, r, rc = (
        DESIGN_MODEL["prior_variance"],
        DESIGN_MODEL["offset_variance"],
        DESIGN_MODEL["noise_variance"],
        DESIGN_MODEL["calibration_variance"],
    )
    precision = (
        (1 / v + n / r, n / r),
        (n / r, 1 / s + n / r + k / rc),
    )
    return inverse(precision)[0][0]


def effective_variance(n: int, k: int) -> Fraction:
    """Return ``r / n + 1 / (1/S + k/rc)``, the variance of the corrected mean.

    Derivation. Calibration readings alone leave the offset with posterior
    variance ``1 / (1/S + k/rc)`` (precision adds); the mean of ``n`` readings
    minus the calibrated offset has noise variance ``r / n`` plus that offset
    variance. This is the second, independent route to the same posterior; the
    function ``posterior_variance_by_precision`` is the first.

    Args:
        n: Number of science readings, at least 1.
        k: Number of calibration readings.

    Returns:
        The exact effective variance.

    References:
        [REF-LINDLEY-1956].

    """
    r, s, rc = (
        DESIGN_MODEL["noise_variance"],
        DESIGN_MODEL["offset_variance"],
        DESIGN_MODEL["calibration_variance"],
    )
    return r / n + 1 / (1 / s + k / rc)


def information_ratio(n: int, k: int) -> Fraction:
    """Return ``V / Var(theta | data) = 1 + V / r_eff`` (``exp(2 EIG)``).

    The expected information gain about ``theta`` is
    ``1/2 ln(prior variance / posterior variance)`` for a Gaussian model;
    this function returns the exact argument of the logarithm. For ``n = 0``
    there is no science reading, ``theta`` is not updated and the ratio is 1.

    Args:
        n: Number of science readings.
        k: Number of calibration readings.

    Returns:
        The exact variance ratio.

    References:
        [REF-LINDLEY-1956].

    """
    if n == 0:
        return Q(1)
    post = posterior_variance_by_precision(n, k)
    assert post == DESIGN_MODEL["prior_variance"] / information_ratio_from_effective(
        n, k
    )
    return DESIGN_MODEL["prior_variance"] / post


def information_ratio_from_effective(n: int, k: int) -> Fraction:
    """Return ``1 + V / r_eff`` from the effective variance.

    Args:
        n: Number of science readings, at least 1.
        k: Number of calibration readings.

    Returns:
        The exact ratio.

    References:
        [REF-LINDLEY-1956].

    """
    return 1 + DESIGN_MODEL["prior_variance"] / effective_variance(n, k)


def expected_information_gain(n: int, k: int) -> float:
    """Return ``1/2 ln`` of :func:`information_ratio` in nats.

    Args:
        n: Number of science readings.
        k: Number of calibration readings.

    Returns:
        The gain rounded once from a 60-digit evaluation.

    References:
        [REF-LINDLEY-1956].

    """
    return 0.5 * log_fraction(information_ratio(n, k)) if n else 0.0


def af_03() -> dict[str, object]:
    """Return the AF-03 targets: the information floor of repeated readings.

    Derivation (``V = 1``, ``S = 1/4``, ``r = 1``, ``rc = 1/4``). Four
    readings without calibration: ``r_eff = 1/4 + 1/4 = 1/2``, posterior
    variance ``1 / (1 + 2) = 1/3``, gain ``1/2 ln 3``. As ``n`` grows
    ``r_eff -> 1/4``: posterior variance ``1/5`` and gain ``1/2 ln 5``. One
    calibration reading leaves the offset at ``1 / (4 + 4) = 1/8``, so for
    ``n = 4`` the effective variance is ``1/4 + 1/8 = 3/8``, the posterior
    variance ``3/11`` and the gain ``1/2 ln (11/3)``. Calibration readings
    alone carry no information about ``theta`` because ``theta`` and ``b`` are
    independent a priori: the gain is exactly zero. The set function ``f``
    (gain of a multiset of readings) is not submodular: the calibration
    reading ``C`` has marginal gain 0 on the empty set, ``f({C}) - f({}) = 0``,
    but a positive marginal gain after a science reading ``S``,
    ``f({S, C}) - f({S}) = 1/2 ln (17/9) - 1/2 ln (9/5) > 0`` because
    ``17/9 > 9/5``. A smaller set has the smaller marginal gain, the opposite
    of diminishing returns.

    Returns:
        The fixture data.

    References:
        [REF-LINDLEY-1956].

    """
    assert effective_variance(4, 0) == Q(1, 2)
    assert posterior_variance_by_precision(4, 0) == Q(1, 3)
    assert effective_variance(4, 1) == Q(3, 8)
    assert posterior_variance_by_precision(4, 1) == Q(3, 11)
    limit_ratio = 1 + DESIGN_MODEL["prior_variance"] / DESIGN_MODEL["offset_variance"]
    assert limit_ratio == Q(5)
    ratio_s = information_ratio(1, 0)
    ratio_sc = information_ratio(1, 1)
    assert ratio_s == Q(9, 5) and ratio_sc == Q(17, 9) and ratio_sc > ratio_s
    return {
        "id": "AF-03",
        "model": dict(DESIGN_MODEL),
        "n4_k0": {
            "effective_variance": Q(1, 2),
            "posterior_variance": Q(1, 3),
            "information_ratio": Q(3),
            "gain": expected_information_gain(4, 0),
        },
        "limit": {
            "effective_variance": Q(1, 4),
            "posterior_variance": Q(1, 5),
            "information_ratio": Q(5),
            "gain": 0.5 * log_fraction(Q(5)),
        },
        "n4_k1": {
            "offset_posterior_variance": Q(1, 8),
            "effective_variance": Q(3, 8),
            "posterior_variance": Q(3, 11),
            "information_ratio": Q(11, 3),
            "gain": expected_information_gain(4, 1),
        },
        "calibration_alone_gain": 0.0,
        "submodularity_counterexample": {
            "marginal_gain_of_calibration_on_empty_set": 0.0,
            "ratio_after_science_only": ratio_s,
            "ratio_after_science_and_calibration": ratio_sc,
            "marginal_gain_after_science_reading": 0.5
            * log_fraction(ratio_sc / ratio_s),
        },
    }


def af_10() -> dict[str, object]:
    """Return the AF-10 targets: exhaustive allocation of a budget of 4.

    Derivation. Costs are 1 per science reading and 1 per calibration
    reading; every pair ``(n, k)`` with ``n >= 1`` and ``n + k <= 4`` is
    feasible (the pair with ``n = 0`` has zero gain and is not a design). The
    effective variance is ``1/n + 1 / (4 + 4k)``. On the full budget,
    ``(4, 0)``: 1/2; ``(3, 1)``: 11/24; ``(2, 2)``: 7/12; ``(1, 3)``: 17/16.
    The minimum is ``11/24``, posterior variance ``11 / 35`` and gain
    ``1/2 ln (35/11)``. The designs ``(3, 0)`` (cost 3) and ``(2, 2)`` (cost 4)
    have the same effective variance 7/12: an exact utility tie at different
    costs. The tolerance rule used by the allocation search (among scores
    within a tolerance of the best, take the cheapest, then the one with fewer
    calibration readings) is applied here to the exact gains for two
    tolerances.

    Returns:
        The fixture data; ``table`` is sorted by decreasing gain, then cost,
        then calibrations.

    References:
        [REF-LINDLEY-1956], [REF-NEMHAUSER-WOLSEY-FISHER-1978].

    """
    budget = 4
    table: list[dict[str, Any]] = []
    for n in range(1, budget + 1):
        for k in range(0, budget - n + 1):
            ratio = information_ratio(n, k)
            table.append(
                {
                    "readings": n,
                    "calibrations": k,
                    "cost": n + k,
                    "effective_variance": effective_variance(n, k),
                    "posterior_variance": posterior_variance_by_precision(n, k),
                    "information_ratio": ratio,
                    "gain": 0.5 * log_fraction(ratio),
                }
            )
    table.sort(
        key=lambda row: (-row["information_ratio"], row["cost"], row["calibrations"])
    )
    best = table[0]
    assert (best["readings"], best["calibrations"]) == (3, 1)
    assert best["effective_variance"] == Q(11, 24)
    assert best["information_ratio"] == Q(35, 11)
    assert effective_variance(2, 2) == Q(7, 12) == effective_variance(3, 0)
    assert effective_variance(1, 3) == Q(17, 16)

    def tie_set(tolerance: float) -> dict[str, object]:
        """Return the tied designs and the pick for a tolerance on the gain.

        Args:
            tolerance: Absolute tolerance on the gain.

        Returns:
            The designs within ``tolerance`` of the best and the chosen one.

        References:
            Selection rule stated in the enclosing function.

        """
        top = table[0]["gain"]
        tied = [row for row in table if top - row["gain"] <= tolerance]
        pick = min(tied, key=lambda row: (row["cost"], row["calibrations"]))
        return {
            "tied": tuple((row["readings"], row["calibrations"]) for row in tied),
            "pick": (pick["readings"], pick["calibrations"]),
        }

    # Search space of the allocation search as documented: every pair with
    # n >= 1 and k >= 0 up to the per-item caps floor(budget / cost), each
    # pair priced n * c_reading + k * c_calibration; a pair above the budget is
    # rejected. Here both costs are 1, so the caps are 4 and 4.
    grid = [(n, k) for n in range(1, budget + 1) for k in range(0, budget + 1)]
    rejected = sum(1 for n, k in grid if n * 1 + k * 1 > budget)
    assert len(grid) - rejected == len(table)
    return {
        "id": "AF-10",
        "budget": budget,
        "model": dict(DESIGN_MODEL),
        "table": tuple(table),
        "best": (3, 1),
        "best_gain": 0.5 * log_fraction(Q(35, 11)),
        "full_budget_effective_variance": {
            (4, 0): Q(1, 2),
            (3, 1): Q(11, 24),
            (2, 2): Q(7, 12),
            (1, 3): Q(17, 16),
        },
        "exact_tie": ((3, 0), (2, 2), Q(7, 12)),
        "ties_tolerance_tiny": tie_set(1e-9),
        "ties_tolerance_0_1": tie_set(0.1),
        "infeasible_budget": 0.5,
        "feasible_count": len(table),
        "search_grid": grid,
        "rejected_count": rejected,
    }


# ---------------------------------------------------------------------------
# AF-05: linear Gaussian posterior with a shared source
# ---------------------------------------------------------------------------


def af_05() -> dict[str, object]:
    """Return the AF-05 targets: a linear Gaussian model with a shared error.

    Derivation. ``A = [[1, 0], [1, 0]]``, ``y = (1, 2)``,
    ``R = I + 1 1' = [[2, 1], [1, 2]]`` with ``det R = 3`` and
    ``R^-1 = [[2, -1], [-1, 2]] / 3``. The posterior precision for a standard
    normal prior is ``I + A' R^-1 A = diag(1 + 2/3, 1) = diag(5/3, 1)``
    because ``1' R^-1 1 = (2 - 1 - 1 + 2) / 3 = 2/3`` and the second column of
    ``A`` is zero; the covariance is ``diag(3/5, 1)``. With
    ``A' R^-1 y = (1, 0)`` (``R^-1 y = (0, 1)``) the posterior mean is
    ``(3/5, 0)``. The second parameter does not enter the data, so it keeps
    its prior variance 1. Goal variances are ``c' C c``: 3/5 for
    ``theta1``, 1 for ``theta2``, ``3/5 + 1 = 8/5`` for ``theta1 + theta2``,
    and the Gaussian information gain of a goal is
    ``1/2 ln (prior variance / posterior variance)``: ``1/2 ln (5/3)`` for
    ``theta1`` and 0 for ``theta2``. At ``theta = 0`` the data vector has
    mean 0 and ``q = y' R^-1 y = (2 - 4 + 8) / 3 = 2``, so the log-likelihood
    is ``-1/2 (q + ln 3 + 2 ln 2pi)``. The marginal (evidence) covariance is
    ``S = A A' + R = [[3, 2], [2, 3]]`` with ``det S = 5`` and
    ``y' S^-1 y = 7/5``. The score ``A' R^-1 (y - A theta)`` at
    ``theta = (1/2, -1)`` has residual ``(1/2, 3/2)``, ``R^-1 r = (-1/6, 5/6)``
    and score ``(2/3, 0)``; the information ``A' R^-1 A`` is ``diag(2/3, 0)``.

    Returns:
        The fixture data.

    References:
        [REF-KAIPIO-SOMERSALO-2007], [REF-MARDIA-KENT-BIBBY-1979, Chapter 1],
        [EQ-INV-LG-001].

    """
    a = frac_matrix([[1, 0], [1, 0]])
    y: Vec = (Q(1), Q(2))
    r = frac_matrix([[2, 1], [1, 2]])
    r_inv = inverse(r)
    assert r_inv == frac_matrix([[Q(2, 3), Q(-1, 3)], [Q(-1, 3), Q(2, 3)]])
    assert determinant(r) == Q(3)
    information = mat_mul(mat_mul(transpose(a), r_inv), a)
    assert information == frac_matrix([[Q(2, 3), 0], [0, 0]])
    precision = tuple(
        tuple(information[i][j] + Q(int(i == j)) for j in range(2)) for i in range(2)
    )
    covariance = inverse(precision)
    assert covariance == frac_matrix([[Q(3, 5), 0], [0, 1]])
    rhs = mat_vec(mat_mul(transpose(a), r_inv), y)
    assert rhs == (Q(1), Q(0))
    mean = mat_vec(covariance, rhs)
    assert mean == (Q(3, 5), Q(0))

    def quad(residual: Vec, matrix: Mat) -> Fraction:
        """Return the exact form ``r' M r``.

        Args:
            residual: Vector ``r``.
            matrix: Matrix ``M``.

        Returns:
            The quadratic form.

        References:
            Definition of a quadratic form.

        """
        return sum(
            (x * w for x, w in zip(residual, mat_vec(matrix, residual), strict=True)),
            Q(0),
        )

    q0 = quad(y, r_inv)
    assert q0 == Q(2)
    ell0 = gaussian_log_density(2, q0, determinant(r))
    assert abs(ell0 - (-0.5 * (2 + math.log(3) + 2 * math.log(2 * math.pi)))) < 1e-14
    evidence_cov = frac_matrix([[3, 2], [2, 3]])
    assert evidence_cov == tuple(
        tuple(
            mat_mul(mat_mul(a, identity(2)), transpose(a))[i][j] + r[i][j]
            for j in range(2)
        )
        for i in range(2)
    )
    q_evidence = quad(y, inverse(evidence_cov))
    assert q_evidence == Q(7, 5) and determinant(evidence_cov) == Q(5)
    theta_b: Vec = (Q(1, 2), Q(-1))
    residual_b = tuple(yi - ai for yi, ai in zip(y, mat_vec(a, theta_b), strict=True))
    assert residual_b == (Q(1, 2), Q(3, 2))
    score_b = mat_vec(mat_mul(transpose(a), r_inv), residual_b)
    assert score_b == (Q(2, 3), Q(0))
    q_b = quad(residual_b, r_inv)
    prior_variances = {"theta1": Q(1), "theta2": Q(1), "sum": Q(2)}
    goal_variances = {"theta1": Q(3, 5), "theta2": Q(1), "sum": Q(8, 5)}
    return {
        "id": "AF-05",
        "design": a,
        "data": y,
        "noise_covariance": r,
        "noise_precision": r_inv,
        "posterior_precision": precision,
        "posterior_covariance": covariance,
        "posterior_mean": mean,
        "goal_variances": goal_variances,
        "goal_prior_variances": prior_variances,
        "goal_information_gain": {
            "theta1": 0.5 * log_fraction(Q(5, 3)),
            "theta2": 0.0,
            "sum": 0.5 * log_fraction(prior_variances["sum"] / goal_variances["sum"]),
        },
        "quadratic_at_zero": q0,
        "log_likelihood_at_zero": ell0,
        "fisher_information": information,
        "score_at_zero": mat_vec(mat_mul(transpose(a), r_inv), y),
        "second_point": {
            "theta": theta_b,
            "score": score_b,
            "log_likelihood": gaussian_log_density(2, q_b, determinant(r)),
        },
        "evidence_covariance": evidence_cov,
        "log_evidence": gaussian_log_density(2, q_evidence, determinant(evidence_cov)),
        "shared_source_standard_uncertainty": 1.0,
        "independent_source_standard_uncertainty": 1.0,
    }


# ---------------------------------------------------------------------------
# AF-06: streaming moments with a large offset
# ---------------------------------------------------------------------------


def compositions(total: int) -> tuple[tuple[int, ...], ...]:
    """Return every split of ``total`` items into consecutive non-empty blocks.

    A split is a choice of cut points among the ``total - 1`` gaps, so there
    are ``2 ** (total - 1)`` of them.

    Args:
        total: Number of items, positive.

    Returns:
        Tuples of block sizes in order.

    References:
        Enumeration of the subsets of the gaps.

    """
    splits = []
    for cuts in itertools.product((False, True), repeat=total - 1):
        sizes, run = [], 1
        for cut in cuts:
            if cut:
                sizes.append(run)
                run = 1
            else:
                run += 1
        sizes.append(run)
        splits.append(tuple(sizes))
    return tuple(splits)


def af_06() -> dict[str, object]:
    """Return the AF-06 targets: moments of data far from the origin.

    Derivation. ``x = (N + 1, N + 2, N + 3, N + 4)`` with ``N = 10^12``. The
    mean is ``N + 5/2`` and the deviations are ``(-3/2, -1/2, 1/2, 3/2)``,
    so ``M2 = 9/4 + 1/4 + 1/4 + 9/4 = 5``: sample variance ``5/3``,
    population variance ``5/4``. The second series is ``y = 2 x - 2 N =
    (2, 4, 6, 8)``; its deviations are twice those of ``x``, so the
    co-moment is ``sum 2 (x - mean)^2 = 10`` and the sample covariance
    ``10/3`` (population ``5/2``); ``var(y) = 4 * 5/3 = 20/3``. With integer
    frequency weights ``(1, 2, 3, 4)`` the weighted mean is
    ``N + (1 + 4 + 9 + 16) / 10 = N + 3``, ``sum w (x - mean)^2 = 4 + 2 + 0 +
    4 = 10`` so the population variance is ``10 / 10 = 1`` and the frequency
    (replicated-sample) variance ``10 / 9``. The naive formula
    ``E[x^2] - E[x]^2`` is the negative control of the consumer: in binary64 the
    squares are near ``10^24``, where one unit in the last place is
    ``2^27``, so the subtraction of two ``10^24`` quantities has no digit of
    the variance.

    Returns:
        The fixture data, including every consecutive split of the four
        values.

    References:
        [REF-CHAN-GOLUB-LEVEQUE-1983], [REF-WELFORD-1962].

    """
    big = 10**12
    xs = tuple(Q(big + i) for i in (1, 2, 3, 4))
    ys = tuple(2 * x - 2 * big for x in xs)
    assert ys == (Q(2), Q(4), Q(6), Q(8))
    n = len(xs)
    mean = sum(xs, Q(0)) / n
    assert mean == big + Q(5, 2)
    m2 = sum(((x - mean) ** 2 for x in xs), Q(0))
    assert m2 == 5
    mean_y = sum(ys, Q(0)) / n
    comoment = sum(
        ((x - mean) * (y - mean_y) for x, y in zip(xs, ys, strict=True)), Q(0)
    )
    assert comoment == 10
    m2_y = sum(((y - mean_y) ** 2 for y in ys), Q(0))
    weights = (1, 2, 3, 4)
    total_weight = sum(weights)
    weighted_mean = (
        sum((w * x for w, x in zip(weights, xs, strict=True)), Q(0)) / total_weight
    )
    assert weighted_mean == big + 3
    weighted_s = sum(
        (w * (x - weighted_mean) ** 2 for w, x in zip(weights, xs, strict=True)), Q(0)
    )
    assert weighted_s == 10
    replicated = tuple(x for w, x in zip(weights, xs, strict=True) for _ in range(w))
    assert len(replicated) == total_weight
    return {
        "id": "AF-06",
        "offset": big,
        "x": tuple(float(x) for x in xs),
        "y": tuple(float(y) for y in ys),
        "count": n,
        "mean_x": mean,
        "mean_y": mean_y,
        "m2_x": m2,
        "variance_sample": m2 / (n - 1),
        "variance_population": m2 / n,
        "m2_y": m2_y,
        "variance_y_sample": m2_y / (n - 1),
        "comoment": comoment,
        "covariance_sample": comoment / (n - 1),
        "covariance_population": comoment / n,
        "splits": compositions(n),
        "weights": weights,
        "weighted_mean": weighted_mean,
        "weighted_s": weighted_s,
        "weighted_population_variance": weighted_s / total_weight,
        "weighted_frequency_variance": weighted_s / (total_weight - 1),
        "weighted_total": Q(total_weight),
        "weighted_effective_sample_size": Q(
            total_weight**2, sum(w * w for w in weights)
        ),
        "replicated_x": tuple(float(x) for x in replicated),
    }


# ---------------------------------------------------------------------------
# AF-09: second-order Gaussian quantity of interest
# ---------------------------------------------------------------------------


def _standard_normal_moment(power: int) -> Fraction:
    """Return ``E[X^p]`` for ``X ~ N(0, 1)`` by the double factorial.

    Odd moments vanish; the even moment is ``(p - 1)!!``, the number of
    pairings of ``p`` factors (Isserlis' theorem for one variable).

    Args:
        power: Non-negative power.

    Returns:
        The exact moment.

    References:
        Isserlis (Wick) pairing count (classical, not read); the number of
        perfect matchings of
        ``p`` points is ``(p - 1)!!``.

    """
    if power % 2:
        return Q(0)
    count = 1
    for odd in range(power - 1, 0, -2):
        count *= odd
    return Q(count)


def _polynomial_expectation(coefficients: Sequence[Fraction]) -> Fraction:
    """Return ``E[p(X)]`` for a polynomial ``p`` and ``X ~ N(0, 1)``.

    Args:
        coefficients: ``p(x) = sum c_i x^i`` in increasing order.

    Returns:
        The exact expectation.

    References:
        Linearity of expectation and :func:`_standard_normal_moment`.

    """
    return sum(
        (c * _standard_normal_moment(i) for i, c in enumerate(coefficients)), Q(0)
    )


def _polynomial_square(coefficients: Sequence[Fraction]) -> tuple[Fraction, ...]:
    """Return the coefficients of ``p(x)^2``.

    Args:
        coefficients: ``p`` in increasing order.

    Returns:
        The coefficients of the square.

    References:
        Polynomial multiplication.

    """
    out = [Q(0)] * (2 * len(coefficients) - 1)
    for i, a in enumerate(coefficients):
        for j, b in enumerate(coefficients):
            out[i + j] += a * b
    return tuple(out)


def _quadratic_moments_by_pairings(sigma: Mat) -> tuple[Fraction, Fraction]:
    """Return the mean and variance of ``x' x`` for ``x ~ N(0, Sigma)``.

    Derivation. ``Q = sum_i x_i^2``. Isserlis' theorem gives
    ``E[x_i x_j x_k x_l] = S_ij S_kl + S_ik S_jl + S_il S_jk``; with
    ``j = i`` and ``l = k`` this is ``S_ii S_kk + 2 S_ik^2``. Hence
    ``E[Q] = sum S_ii`` and ``E[Q^2] - E[Q]^2 = sum_(i,k) 2 S_ik^2``. The
    sum is carried out entry by entry without the trace formula.

    Args:
        sigma: Covariance matrix.

    Returns:
        The exact mean and variance.

    References:
        Isserlis pairing identity (classical, not read), stated in this
        docstring.

    """
    n = len(sigma)
    mean = sum((sigma[i][i] for i in range(n)), Q(0))
    second = Q(0)
    for i in range(n):
        for k in range(n):
            second += sigma[i][i] * sigma[k][k] + 2 * sigma[i][k] * sigma[i][k]
    return mean, second - mean * mean


def af_09() -> dict[str, object]:
    """Return the AF-09 targets: moments of a quadratic of a normal variable.

    Derivation. For ``X ~ N(0, 1)`` the moments are ``E[X^p] = (p - 1)!!`` for
    even ``p`` and 0 for odd ``p``. ``Q = X^2``: ``E Q = 1``,
    ``E Q^2 = 3``, ``Var Q = 2``. At the mean ``x = 0`` the gradient is 0 and
    the Hessian 2, so first-order propagation gives variance
    ``g^2 u^2 = 0`` and estimate ``f(0) = 0``, while the true mean is
    ``f(0) + H u^2 / 2 = 1``. ``Q = (X + 2)^2 = X^2 + 4 X + 4``: the mean is
    ``1 + 4 = 5`` and ``E Q^2`` follows from the square of the polynomial
    (coefficients 16, 32, 24, 8, 1), giving ``Var Q = 18``; at the mean the
    gradient is 4 and the Hessian 2, so first order gives estimate 4 and
    variance 16 (the true variance is ``g^2 u^2 + H^2 u^4 / 2 = 16 + 2``).
    For a vector ``x ~ N(0, [[2, 1], [1, 3]])`` the quadratic ``x' x`` has
    mean 5 and variance ``2 * (4 + 1 + 1 + 9) = 30`` by pairings; with mean
    ``(1, 0)`` added to ``x`` the mean is ``5 + 1 = 6`` and the variance
    ``30 + 4 mu' S mu = 30 + 4 * 2 = 38``.

    Returns:
        The fixture data.

    References:
        [REF-JCGM-102-2011], [EQ-MEAS-GUM-006].

    """
    results: dict[str, dict[str, Any]] = {}
    for name, poly in (
        ("x_squared", (Q(0), Q(0), Q(1))),
        ("x_plus_2_squared", (Q(4), Q(4), Q(1))),
    ):
        mean = _polynomial_expectation(poly)
        second = _polynomial_expectation(_polynomial_square(poly))
        results[name] = {
            "mean": mean,
            "variance": second - mean * mean,
            "value_at_mean": sum((c * 0**i for i, c in enumerate(poly)), Q(0)),
            "gradient_at_mean": poly[1],
            "hessian": 2 * poly[2],
        }
    assert results["x_squared"]["mean"] == 1 and results["x_squared"]["variance"] == 2
    assert results["x_plus_2_squared"]["mean"] == 5
    assert results["x_plus_2_squared"]["variance"] == 18
    for entry in results.values():
        g, h = entry["gradient_at_mean"], entry["hessian"]
        entry["first_order_mean"] = entry["value_at_mean"]
        entry["first_order_variance"] = g * g
        entry["second_order_variance"] = g * g + h * h / 2
    assert results["x_squared"]["first_order_variance"] == 0
    assert results["x_plus_2_squared"]["first_order_variance"] == 16
    assert results["x_plus_2_squared"]["second_order_variance"] == 18
    sigma = frac_matrix([[2, 1], [1, 3]])
    mean_v, var_v = _quadratic_moments_by_pairings(sigma)
    assert mean_v == 5 and var_v == 30
    mu = (Q(1), Q(0))
    shifted_mean = mean_v + sum((m * m for m in mu), Q(0))
    shifted_var = var_v + 4 * sum(
        (mu[i] * sigma[i][j] * mu[j] for i in range(2) for j in range(2)), Q(0)
    )
    return {
        "id": "AF-09",
        "scalar": results,
        "vector_covariance": sigma,
        "vector_zero_mean": {"mean": mean_v, "variance": var_v},
        "vector_shifted_mean": mu,
        "vector_shifted": {"mean": shifted_mean, "variance": shifted_var},
    }


# ---------------------------------------------------------------------------
# AF-11: centred isotropic collision probability
# ---------------------------------------------------------------------------


def _bessel_i0(x: float) -> float:
    """Return the modified Bessel function ``I_0(x)`` by its power series.

    Args:
        x: Real argument of moderate size.

    Returns:
        ``sum_k (x / 2)^(2 k) / (k!)^2``.

    References:
        Power series of the modified Bessel function of order zero.

    """
    term = total = 1.0
    quarter = x * x / 4.0
    k = 0
    while term > 1e-18 * total:
        k += 1
        term *= quarter / (k * k)
        total += term
    return total


def offset_disc_probability(
    miss: float, sigma: float, radius: float, panels: int = 4000
) -> float:
    """Return ``P(|X| <= R)`` for ``X ~ N((d, 0), sigma^2 I_2)`` by quadrature.

    Derivation. In polar coordinates the radial density of ``|X|`` is
    ``(r / s^2) exp(-(r^2 + d^2) / (2 s^2)) I_0(r d / s^2)`` (the Rice law);
    the probability is its integral over ``[0, R]``, computed here by the
    composite Simpson rule with an even number of panels. This route shares
    no formula with a Poisson-mixture series.

    Args:
        miss: Miss distance ``d >= 0``.
        sigma: Common standard deviation.
        radius: Disc radius.
        panels: Even number of Simpson panels.

    Returns:
        The probability.

    References:
        Rice distribution density; [REF-NASA-CARA-HANDBOOK, Appendix N].

    """

    def density(r: float) -> float:
        """Return the Rice radial density at ``r``.

        Args:
            r: Radius.

        Returns:
            The density value.

        References:
            Rice distribution density.

        """
        return (
            r
            / sigma**2
            * math.exp(-((r * r + miss * miss) / (2.0 * sigma**2)))
            * _bessel_i0(r * miss / sigma**2)
        )

    h = radius / panels
    total = density(0.0) + density(radius)
    for i in range(1, panels):
        total += (4.0 if i % 2 else 2.0) * density(i * h)
    return total * h / 3.0


def af_11() -> dict[str, object]:
    """Return the AF-11 targets: a centred isotropic Gaussian and a disc.

    Derivation. For ``X ~ N(0, sigma^2 I_2)`` the squared radius
    ``|X|^2 / sigma^2`` is chi-square with two degrees of freedom, with
    survival function ``exp(-t / 2)``. Hence ``P(|X| <= R) = 1 - exp(-R^2 /
    (2 sigma^2))``; for ``sigma = 10`` and ``R = 1`` this is
    ``1 - exp(-1/200)``, evaluated at 60 digits (the library routine must
    keep the relative accuracy of the small result, as ``-expm1`` does).
    The probability depends on ``R / sigma`` only, so scaling both by one
    factor leaves it unchanged, and a rotation of the plane leaves a centred
    isotropic law unchanged. A second target (off-centre, ``sigma = 10``,
    ``d = 12``, ``R = 5``) comes from Simpson quadrature of the Rice density,
    an algorithm independent of the series and polar integrals of the
    library.

    Returns:
        The fixture data.

    References:
        [REF-NASA-CARA-HANDBOOK, Appendix N].

    """
    with localcontext() as context:
        context.prec = _PRECISION
        argument = -Decimal(1) / Decimal(200)
        one_minus = Decimal(1) - argument.exp()
        small_argument = -Decimal(1) / Decimal(2_000_000)
        small = Decimal(1) - small_argument.exp()
        centred = float(one_minus)
        tiny = float(small)
    assert abs(centred - (-math.expm1(-0.005))) < 1e-17
    return {
        "id": "AF-11",
        "sigma": 10.0,
        "hard_body_radius": 1.0,
        "probability": centred,
        "tiny_case": {"sigma": 1000.0, "hard_body_radius": 1.0, "probability": tiny},
        "scale_factors": (0.25, 3.7, 1000.0),
        "rotation_angles": (0.3, 1.1, 2.9),
        "offset_case": {
            "sigma": 10.0,
            "miss_distance": 12.0,
            "hard_body_radius": 5.0,
            "probability": offset_disc_probability(12.0, 10.0, 5.0),
        },
    }


# ---------------------------------------------------------------------------
# AF-14: parameter-dependent Gaussian likelihood
# ---------------------------------------------------------------------------


def log_density_af_14(theta: float, y: float) -> float:
    """Return ``ln N(y; theta, exp(2 theta))``, written out from the density.

    ``-1/2 ln 2pi - theta - 1/2 (y - theta)^2 exp(-2 theta)``: the standard
    deviation is ``exp(theta)``, so the log-determinant term is ``-theta``.

    Args:
        theta: Parameter.
        y: Observation.

    Returns:
        The log-density.

    References:
        [REF-MARDIA-KENT-BIBBY-1979, Chapter 1].

    """
    return (
        -0.5 * math.log(2.0 * math.pi)
        - theta
        - 0.5 * (y - theta) ** 2 * math.exp(-2.0 * theta)
    )


def central_difference_score(theta: float, y: float, step: float = 1e-5) -> float:
    """Return the central difference of :func:`log_density_af_14` in ``theta``.

    Args:
        theta: Parameter.
        y: Observation.
        step: Half-width of the difference.

    Returns:
        ``(l(theta + h) - l(theta - h)) / (2 h)``.

    References:
        Central difference formula, error ``O(h^2)``.

    """
    return (log_density_af_14(theta + step, y) - log_density_af_14(theta - step, y)) / (
        2.0 * step
    )


def af_14() -> dict[str, object]:
    """Return the AF-14 targets: ``Y ~ N(theta, exp(2 theta))`` at ``theta = 0``.

    Derivation. With ``r = y - theta`` the log-density derivative is
    ``d/dtheta [-theta - r^2 exp(-2 theta) / 2] = -1 + r exp(-2 theta) +
    r^2 exp(-2 theta)``, which at ``theta = 0`` and ``y = 2`` is
    ``-1 + 2 + 4 = 5``. Under the model at ``theta = 0`` the residual ``r`` is
    standard normal and the score is ``s = -1 + r + r^2``; the moments
    ``E[r^k] = (k - 1)!!`` give ``E s = -1 + 0 + 1 = 0`` and
    ``E s^2 = 1 + E r^2 + E r^4 + 2 (-E r - ... )`` expanded exactly below,
    equal to 3. The Fisher information is therefore 3: the mean term is
    ``mu'^2 / R = 1`` and the variance term ``(1/2) (R' / R)^2 = (1/2) 4 = 2``.
    Omitting the derivative of the covariance would leave 1 for the
    information and ``mu' r / R = 2`` for the score.

    Returns:
        The fixture data.

    References:
        [REF-MARDIA-KENT-BIBBY-1979, Chapter 1], [EQ-MEAS-DES-002].

    """
    score_polynomial = (Q(-1), Q(1), Q(1))
    expected_score = _polynomial_expectation(score_polynomial)
    expected_score_square = _polynomial_expectation(
        _polynomial_square(score_polynomial)
    )
    assert expected_score == 0 and expected_score_square == 3
    score_at_two = sum((c * 2**i for i, c in enumerate(score_polynomial)), Q(0))
    assert score_at_two == 5
    numeric = central_difference_score(0.0, 2.0)
    assert abs(numeric - 5.0) < 1e-8
    return {
        "id": "AF-14",
        "theta": 0.0,
        "observation": 2.0,
        "mean": Q(0),
        "variance": Q(1),
        "score": score_at_two,
        "negative_log_likelihood_gradient": -score_at_two,
        "fisher": Q(3),
        "fisher_mean_term": Q(1),
        "fisher_variance_term": Q(2),
        "expected_score": expected_score,
        "expected_score_square": expected_score_square,
        "log_likelihood": log_density_af_14(0.0, 2.0),
        "score_without_covariance_derivative": Q(2),
        "fisher_without_covariance_derivative": Q(1),
    }


# ---------------------------------------------------------------------------
# AF-15: FIR propagation
# ---------------------------------------------------------------------------


def af_15() -> dict[str, object]:
    """Return the AF-15 targets: a valid-output FIR map of three inputs.

    Derivation. ``y = H x`` with ``H = [[1, 1/2, 0], [0, 1, 1/2]]``. For
    independent unit-variance inputs ``H H' = [[1 + 1/4, 1/2], [1/2, 1 +
    1/4]]``. If the inputs also share a common offset of variance 1 the
    covariance is ``I + 1 1'``; ``H 1 = (3/2, 3/2)``, so every entry gains
    ``(3/2)^2 = 9/4``. A causal FIR routine with taps ``(1, 1/2)`` computes
    ``y_n = u_n + u_(n-1)/2``; fed the reversed input ``u = (x2, x1, x0)`` its
    valid outputs are ``(u_1 + u_0/2, u_2 + u_1/2) = (x1 + x2/2, x0 + x1/2)``,
    that is the fixture outputs in the opposite order. The covariance of
    the causal route is therefore the fixture covariance with its rows and
    columns swapped. For inputs of variance ``(1, 2, 4)`` the fixture
    covariance is ``[[1 + 2/4, 1], [1, 2 + 4/4]] = [[3/2, 1], [1, 3]]``
    (the swap of it is ``[[3, 1], [1, 3/2]]``): unlike the unit case this
    separates the two orders.

    Returns:
        The fixture data.

    References:
        [REF-ELSTER-LINK-2008], [EQ-LINALG-007].

    """
    h = frac_matrix([[1, Q(1, 2), 0], [0, 1, Q(1, 2)]])
    unit = identity(3)
    shared = tuple(tuple(unit[i][j] + 1 for j in range(3)) for i in range(3))
    heterogeneous = frac_matrix([[1, 0, 0], [0, 2, 0], [0, 0, 4]])

    def propagate(cov: Mat) -> Mat:
        """Return ``H C H'`` exactly.

        Args:
            cov: Input covariance.

        Returns:
            The output covariance.

        References:
            [EQ-LINALG-007].

        """
        return mat_mul(mat_mul(h, cov), transpose(h))

    independent = propagate(unit)
    assert independent == frac_matrix([[Q(5, 4), Q(1, 2)], [Q(1, 2), Q(5, 4)]])
    with_offset = propagate(shared)
    assert with_offset == tuple(
        tuple(independent[i][j] + Q(9, 4) for j in range(2)) for i in range(2)
    )
    hetero = propagate(heterogeneous)
    assert hetero == frac_matrix([[Q(3, 2), 1], [1, 3]])
    swapped = tuple(tuple(hetero[1 - i][1 - j] for j in range(2)) for i in range(2))
    assert swapped == frac_matrix([[3, 1], [1, Q(3, 2)]])
    return {
        "id": "AF-15",
        "design": h,
        "taps": (1.0, 0.5),
        "independent": independent,
        "shared_offset": with_offset,
        "shared_offset_increment": Q(9, 4),
        "heterogeneous_variances": (Q(1), Q(2), Q(4)),
        "heterogeneous": hetero,
        "heterogeneous_causal_order": swapped,
    }


#: Identifier to producer function. The identifiers not present here are
#: handled by other work packages.
FIXTURES: dict[str, Callable[[], dict[str, object]]] = {
    "AF-01": af_01,
    "AF-02": af_02,
    "AF-03": af_03,
    "AF-05": af_05,
    "AF-06": af_06,
    "AF-09": af_09,
    "AF-10": af_10,
    "AF-11": af_11,
    "AF-14": af_14,
    "AF-15": af_15,
}


def fixture(identifier: str) -> dict[str, object]:
    """Return a fresh copy of the data of one fixture.

    Args:
        identifier: Fixture identifier such as ``"AF-02"``.

    Returns:
        The fixture data.

    Raises:
        KeyError: If the identifier is not covered by this producer.

    References:
        No mathematical equation is evaluated.

    """
    return FIXTURES[identifier]()
