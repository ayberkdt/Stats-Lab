"""Tests for ellipsoidal conformity regions in k components and for a retest.

Stored values come from fixtures of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``,
``FX-14-SPECIFIC-RISK`` and ``FX-14-JCGM106``) and are compared within half a
unit of the last stored digit. The probability of an ellipsoid and the value
of a retest have no stored value beyond those: each is checked against a
formula recomputed here by a different route (the two-dimensional ellipse
integral of ``uncertis.engineering.risk.region_probability``, closed forms of the
chi-square law, a Poisson mixture for a shifted sphere, a one-dimensional
integral over the first coordinate with a section ellipsoid of one dimension
less, the bivariate-normal closed form of
``uncertis.engineering.risk.two_sided_retest_gain``, nested numerical integration and
seeded simulation within four standard errors), never used as an expected
value.

References:
    [EQ-MEAS-CONF-060], [EQ-MEAS-CONF-061], [EQ-MEAS-CONF-062],
    [EQ-MEAS-CONF-063], [REF-JCGM-106-2012].

"""

from __future__ import annotations

import math
import random
import unittest
from statistics import NormalDist

from uncertis.engineering.risk import (
    Ellipse,
    Ellipsoid,
    RetestProblem,
    TwoSidedSpec,
    ellipsoid_probability,
    ellipsoid_specific_risk,
    region_probability,
    retest_costs,
    retest_region,
    retest_value,
    two_sided_retest_gain,
    two_sided_retest_value,
)
from uncertis.engineering.risk.conformity.scalar import _legendre_rule
from uncertis.stats.distributions import ChiSquare

_STANDARD = NormalDist()
_PHI = _STANDARD.cdf


def half_unit(text: str) -> float:
    """Return half a unit of the last digit of a stored decimal.

    Args:
        text: The decimal as written.

    Returns:
        ``0.5 * 10^-decimals``.

    References:
        [REF-JCGM-106-2012]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


# ---------------------------------------------------------- dense helpers


def inverse(a: list[list[float]]) -> list[list[float]]:
    """Invert a matrix by Gauss-Jordan elimination with partial pivoting.

    Args:
        a: Square matrix.

    Returns:
        The inverse.

    References:
        [EQ-MEAS-CONF-060]. No mathematical equation of the registry is
        evaluated.

    """
    n = len(a)
    m = [list(a[i]) + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        piv = m[c][c]
        m[c] = [v / piv for v in m[c]]
        for r in range(n):
            if r != c:
                f = m[r][c]
                m[r] = [v - f * w for v, w in zip(m[r], m[c], strict=True)]
    return [row[n:] for row in m]


def mat_vec(a: list[list[float]], x: list[float]) -> list[float]:
    """Return the product of a matrix and a vector.

    Args:
        a: Matrix.
        x: Vector.

    Returns:
        ``a x``.

    References:
        [EQ-MEAS-CONF-060]. No mathematical equation of the registry is
        evaluated.

    """
    return [math.fsum(r * v for r, v in zip(row, x, strict=True)) for row in a]


def mat_mul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Return the product of two matrices.

    Args:
        a: Left factor.
        b: Right factor.

    Returns:
        ``a b``.

    References:
        [EQ-MEAS-CONF-060]. No mathematical equation of the registry is
        evaluated.

    """
    cols = list(zip(*b, strict=True))
    return [
        [math.fsum(x * y for x, y in zip(r, c, strict=True)) for c in cols] for r in a
    ]


def chol(a: list[list[float]]) -> list[list[float]]:
    """Return the lower Cholesky factor.

    Args:
        a: Symmetric positive definite matrix.

    Returns:
        ``L`` with ``L L' = a``.

    References:
        [EQ-MEAS-CONF-060]. No mathematical equation of the registry is
        evaluated.

    """
    n = len(a)
    lo = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = a[i][j] - math.fsum(lo[i][k] * lo[j][k] for k in range(j))
            lo[i][j] = math.sqrt(s) if i == j else s / lo[j][j]
    return lo


def make_spd(k: int, seed: int, shift: float, scale: float = 1.0) -> list[list[float]]:
    """Return a deterministic symmetric positive definite matrix.

    Args:
        k: Order.
        seed: Seed of the generator.
        shift: Multiple of the identity added to ``A A'``.
        scale: Overall factor.

    Returns:
        ``scale * (A A' + shift I)`` for a fixed random ``A``.

    References:
        [EQ-MEAS-CONF-060]. No mathematical equation of the registry is
        evaluated.

    """
    rng = random.Random(seed)
    a = [[rng.uniform(-0.7, 0.7) for _ in range(k)] for _ in range(k)]
    out = mat_mul(a, [list(r) for r in zip(*a, strict=True)])
    return [
        [scale * (out[i][j] + (shift if i == j else 0.0)) for j in range(k)]
        for i in range(k)
    ]


def tup(m: list[list[float]]) -> tuple[tuple[float, ...], ...]:
    """Convert a nested list to nested tuples.

    Args:
        m: Matrix.

    Returns:
        The same matrix as tuples.

    References:
        [EQ-MEAS-CONF-060]. No mathematical equation of the registry is
        evaluated.

    """
    return tuple(tuple(r) for r in m)


def composite(f, a: float, b: float, panels: int, order: int = 16) -> float:  # type: ignore[no-untyped-def]
    """Integrate by composite Gauss-Legendre panels.

    Args:
        f: Integrand.
        a: Lower end.
        b: Upper end.
        panels: Number of equal panels.
        order: Nodes per panel.

    Returns:
        The integral.

    References:
        [REF-DAVIS-RABINOWITZ-1984, Section 2.7]. No mathematical equation of
        the registry is evaluated.

    """
    nodes, weights = _legendre_rule(order)
    h = (b - a) / panels
    total = 0.0
    for p in range(panels):
        mid = a + (p + 0.5) * h
        total += sum(
            w * f(mid + 0.5 * h * x) for x, w in zip(nodes, weights, strict=True)
        )
    return 0.5 * h * total


# ------------------------------------------------------ ellipsoid problems


def problem(k: int, seed: int) -> tuple[Ellipsoid, list[float], list[list[float]]]:
    """Return an ellipsoid and a normal law of moderate overlap in ``k`` dimensions.

    Args:
        k: Dimension.
        seed: Seed of the generator.

    Returns:
        The ellipsoid, the mean and the covariance.

    References:
        [EQ-MEAS-CONF-060]. No mathematical equation of the registry is
        evaluated.

    """
    rng = random.Random(1000 + seed)
    cov = make_spd(k, seed, 0.4)
    shape = make_spd(k, seed + 50, 0.5, 0.8)
    centre = [rng.uniform(-0.5, 0.5) for _ in range(k)]
    mean = [rng.uniform(-0.6, 0.6) for _ in range(k)]
    return Ellipsoid(tuple(centre), tup(shape), 0.9 * k), mean, cov


def section_probability(
    ell: Ellipsoid, mean: list[float], cov: list[list[float]], x1: float
) -> float:
    """Return the probability of the section of an ellipsoid at a first coordinate.

    The section of ``(x - c)' M (x - c) <= h`` at ``x_1`` is the ellipsoid
    ``(w - w0)' M_ww (w - w0) <= rho`` of one dimension less with
    ``w0 = c_w - M_ww^-1 m_1w (x_1 - c_1)`` and
    ``rho = h - (x_1 - c_1)^2 / (M^-1)_11`` (the Schur complement); the
    other components are normal given ``x_1`` with mean
    ``m_w + S_w1 (x_1 - m_1) / S_11`` and covariance
    ``S_ww - S_w1 S_1w / S_11``. Dimension two uses the ellipse integral of
    ``uncertis.engineering.risk.region_probability``, higher dimensions the series.

    Args:
        ell: The ellipsoid.
        mean: Mean of the law.
        cov: Covariance of the law.
        x1: First coordinate.

    Returns:
        ``P(w in section | x_1)``.

    References:
        [EQ-MEAS-CONF-060]. No mathematical equation of the registry is
        evaluated.

    """
    k = len(mean)
    m = [list(r) for r in ell.matrix]
    mww = [r[1:] for r in m[1:]]
    m1w = [r[0] for r in m[1:]]
    minv = inverse(m)
    d1 = x1 - ell.center[0]
    w0 = [
        c - v * d1
        for c, v in zip(ell.center[1:], mat_vec(inverse(mww), m1w), strict=True)
    ]
    rho = ell.level - d1 * d1 / minv[0][0]
    cond_mean = [mean[i] + cov[i][0] / cov[0][0] * (x1 - mean[0]) for i in range(1, k)]
    cond_cov = [
        [cov[i][j] - cov[i][0] * cov[0][j] / cov[0][0] for j in range(1, k)]
        for i in range(1, k)
    ]
    if k == 3:
        n = [[v / rho for v in row] for row in mww]
        tr, det = n[0][0] + n[1][1], n[0][0] * n[1][1] - n[0][1] ** 2
        gap = math.sqrt(max(0.25 * tr * tr - det, 0.0))
        lam_min, lam_max = 0.5 * tr - gap, 0.5 * tr + gap
        angle = 0.5 * math.atan2(2.0 * n[0][1], n[0][0] - n[1][1]) + 0.5 * math.pi
        ellipse = Ellipse(
            (w0[0], w0[1]), 1.0 / math.sqrt(lam_min), 1.0 / math.sqrt(lam_max), angle
        )
        return region_probability(ellipse, cond_mean, cond_cov)
    return ellipsoid_probability(
        Ellipsoid(tuple(w0), tup(mww), rho), cond_mean, cond_cov
    ).probability


def nested_probability(
    ell: Ellipsoid, mean: list[float], cov: list[list[float]]
) -> float:
    """Return ``P(X in ell)`` as an integral over the first coordinate.

    With ``x_1 = c_1 + a sin(theta)``, ``a^2 = h (M^-1)_11``, the section
    ellipsoid shrinks to a point at both ends without a square-root
    singularity in ``theta``.

    Args:
        ell: The ellipsoid.
        mean: Mean of the law.
        cov: Covariance of the law.

    Returns:
        The probability.

    References:
        [EQ-MEAS-CONF-060]. No mathematical equation of the registry is
        evaluated.

    """
    minv = inverse([list(r) for r in ell.matrix])
    a = math.sqrt(ell.level * minv[0][0])
    sd = math.sqrt(cov[0][0])
    c0 = ell.center[0]
    lo = max(-1.0, (mean[0] - 8.0 * sd - c0) / a)
    hi = min(1.0, (mean[0] + 8.0 * sd - c0) / a)

    def f(t: float) -> float:
        """Return the integrand in the angle.

        References:
            [EQ-MEAS-CONF-060].

        """
        x1 = c0 + a * math.sin(t)
        z = (x1 - mean[0]) / sd
        return (
            math.exp(-0.5 * z * z)
            / (sd * math.sqrt(2.0 * math.pi))
            * a
            * math.cos(t)
            * section_probability(ell, mean, cov, x1)
        )

    return composite(f, math.asin(lo), math.asin(hi), 12, 16)


def chi_square_closed(k: int, x: float) -> float:
    """Return the chi-square distribution function by its closed form.

    Args:
        k: Degrees of freedom, 3 to 6.
        x: Argument.

    Returns:
        ``P(chi2_k <= x)`` from the elementary formulas (odd ``k`` with the
        error function, even ``k`` with a finite exponential sum).

    References:
        Classical closed forms of the chi-square law, not read; checked
        against ``uncertis.stats.distributions.ChiSquare`` in this file.

    """
    h = 0.5 * x
    if k == 4:
        return 1.0 - math.exp(-h) * (1.0 + h)
    if k == 6:
        return 1.0 - math.exp(-h) * (1.0 + h + 0.5 * h * h)
    base = math.erf(math.sqrt(h)) - 2.0 * math.sqrt(h / math.pi) * math.exp(-h)
    if k == 3:
        return base
    # k = 5: F5 = F3 - (x/2)^(3/2) e^(-x/2) / Gamma(5/2)
    return base - h**1.5 * math.exp(-h) / math.gamma(2.5)


class EllipsoidProbabilityTests(unittest.TestCase):
    """The probability that a normal vector lies in an ellipsoid."""

    def test_fx_14_specific_risk_one_dimension(self) -> None:
        """FX-14-SPECIFIC-RISK: N(505, 5^2) against the lower limit 500.

        A one-dimensional ellipsoid is an interval; ``[500, 600]`` leaves the
        upper side below 1e-22, so the consumer's risk is the printed scalar.
        """
        region = Ellipsoid.ball((550.0,), 50.0)
        out = ellipsoid_specific_risk((505.0,), region, ((25.0,),))
        text = "0.1586552539"
        self.assertLessEqual(abs(out.consumer_risk - float(text)), half_unit(text))
        self.assertAlmostEqual(out.producer_risk + out.consumer_risk, 1.0, delta=1e-15)

    def test_fx_14_jcgm106_container_one_dimension(self) -> None:
        """FX-14-JCGM106: the container example, y = 509.7, u = 8.6, limit 490.

        The interval ``[490, 590]`` leaves the upper side below 1e-20.
        """
        region = Ellipsoid.ball((540.0,), 50.0)
        out = ellipsoid_specific_risk((509.7,), region, ((8.6**2,),))
        text = "0.98901"
        self.assertLessEqual(
            abs(out.conform_probability - float(text)), half_unit(text)
        )

    def test_two_dimensional_ellipse_equals_the_plane_result(self) -> None:
        """The series equals the ellipse integral of region_probability at k = 2."""
        cases = [
            ((0.2, -0.1), (1.6, 0.9, 0.5), (0.4, 0.3), ((0.7, 0.25), (0.25, 0.5))),
            ((0.0, 0.0), (1.0, 1.0, 0.0), (0.3, -0.2), ((1.0, 0.0), (0.0, 1.0))),
            ((-0.3, 0.4), (2.0, 0.6, -1.1), (0.0, 0.5), ((0.5, -0.3), (-0.3, 0.9))),
        ]
        for centre, (a, b, angle), mean, cov in cases:
            ellipse = Ellipse(centre, a, b, angle)
            c, s = math.cos(angle), math.sin(angle)
            p, q = 1.0 / a**2, 1.0 / b**2
            shape = (
                (p * c * c + q * s * s, (p - q) * c * s),
                ((p - q) * c * s, p * s * s + q * c * c),
            )
            ours = ellipsoid_probability(Ellipsoid(centre, shape, 1.0), mean, cov)
            plane = region_probability(ellipse, mean, cov)
            self.assertAlmostEqual(ours.probability, plane, delta=1e-10)
            self.assertTrue(ours.converged)

    def test_sphere_and_isotropic_law_is_chi_square(self) -> None:
        """A centred sphere and a centred isotropic law give the chi-square law."""
        for k in (3, 4, 5, 6):
            for radius, sigma in ((1.7, 1.0), (2.4, 0.8), (0.6, 0.5)):
                eye = tuple(
                    tuple(1.0 if i == j else 0.0 for j in range(k)) for i in range(k)
                )
                cov = tuple(tuple(sigma**2 * v for v in row) for row in eye)
                x = (radius / sigma) ** 2
                out = ellipsoid_probability(
                    Ellipsoid.ball((0.0,) * k, radius), (0.0,) * k, cov
                )
                self.assertAlmostEqual(
                    out.probability, chi_square_closed(k, x), delta=1e-13
                )
                self.assertAlmostEqual(
                    out.probability, ChiSquare(float(k)).cdf(x), delta=1e-13
                )
                self.assertLess(out.error_bound, 1e-12)

    def test_shifted_isotropic_law_is_a_poisson_mixture(self) -> None:
        """A sphere and an isotropic law about another point: noncentral chi-square."""
        for k in (3, 4, 5, 6):
            centre = tuple(0.3 * (i + 1) for i in range(k))
            mean = tuple(0.1 * i - 0.2 for i in range(k))
            sigma, radius = 0.9, 2.2
            lam = (
                math.fsum((a - b) ** 2 for a, b in zip(mean, centre, strict=True))
                / sigma**2
            )
            x = (radius / sigma) ** 2
            ref = math.fsum(
                math.exp(-0.5 * lam + j * math.log(0.5 * lam) - math.lgamma(j + 1.0))
                * ChiSquare(float(k + 2 * j)).cdf(x)
                for j in range(80)
            )
            cov = tuple(
                tuple(sigma**2 if i == j else 0.0 for j in range(k)) for i in range(k)
            )
            out = ellipsoid_probability(Ellipsoid.ball(centre, radius), mean, cov)
            self.assertAlmostEqual(out.probability, ref, delta=1e-12)

    def test_general_ellipsoid_against_the_first_coordinate_integral(self) -> None:
        """A tilted ellipsoid and a correlated law, k = 3 to 6, by a section integral.

        For k = 3 the inner probability is the plane ellipse integral, for
        k >= 4 it is the series one dimension lower, which was checked above.
        """
        for k in (3, 4, 5, 6):
            ell, mean, cov = problem(k, k)
            ours = ellipsoid_probability(ell, mean, tup(cov))
            ref = nested_probability(ell, mean, cov)
            self.assertGreater(ours.probability, 0.02)
            self.assertLess(ours.probability, 0.98)
            self.assertAlmostEqual(ours.probability, ref, delta=1e-9, msg=f"k={k}")
            self.assertTrue(ours.converged)
            self.assertLess(ours.error_bound, 1e-10)

    def test_seeded_simulation_within_four_standard_errors(self) -> None:
        """40,000 seeded draws in 3 and 5 dimensions agree within four errors."""
        n = 40_000
        for k in (3, 5):
            ell, mean, cov = problem(k, 10 + k)
            lower = chol(cov)
            rng = random.Random(20261203 + k)
            hits = 0
            for _ in range(n):
                z = [rng.gauss(0.0, 1.0) for _ in range(k)]
                x = [m + v for m, v in zip(mean, mat_vec(lower, z), strict=True)]
                hits += ell.contains(x)
            p = ellipsoid_probability(ell, mean, tup(cov)).probability
            se = math.sqrt(p * (1.0 - p) / n)
            self.assertLess(abs(hits / n - p), 4.0 * se, msg=f"k={k}")

    def test_rotation_and_translation_invariance(self) -> None:
        """Shifting region and mean together, or swapping two axes, changes nothing."""
        k = 4
        ell, mean, cov = problem(k, 7)
        base = ellipsoid_probability(ell, mean, tup(cov)).probability
        shift = [0.8, -0.4, 0.3, 1.1]
        moved = Ellipsoid(
            tuple(c + s for c, s in zip(ell.center, shift, strict=True)),
            ell.matrix,
            ell.level,
        )
        p2 = ellipsoid_probability(
            moved, [m + s for m, s in zip(mean, shift, strict=True)], tup(cov)
        ).probability
        self.assertAlmostEqual(p2, base, delta=1e-12)
        perm = [2, 0, 3, 1]
        pm = Ellipsoid(
            tuple(ell.center[i] for i in perm),
            tuple(tuple(ell.matrix[i][j] for j in perm) for i in perm),
            ell.level,
        )
        p3 = ellipsoid_probability(
            pm,
            [mean[i] for i in perm],
            tuple(tuple(cov[i][j] for j in perm) for i in perm),
        ).probability
        self.assertAlmostEqual(p3, base, delta=1e-12)

    def test_far_region_is_reported_as_not_converged(self) -> None:
        """A region at a huge Mahalanobis offset is flagged, not returned silently.

        The interval ``[490, 20490]`` lies 1,200 standard deviations from the
        reading; the series cannot reach it in 4,000 terms, so ``converged``
        is false and the bound is the whole unit interval.
        """
        out = ellipsoid_probability(
            Ellipsoid.ball((10490.0,), 1.0e4), (509.7,), ((8.6**2,),), max_terms=300
        )
        self.assertFalse(out.converged)
        self.assertGreater(out.error_bound, 0.5)

    def test_contains_and_validation(self) -> None:
        """Membership is the quadratic form and bad inputs are rejected."""
        ell = Ellipsoid(
            (1.0, 2.0, 3.0), ((4.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 9.0))
        )
        self.assertTrue(ell.contains((1.5, 2.0, 3.0)))
        self.assertFalse(ell.contains((1.6, 2.0, 3.0)))
        self.assertEqual(ell.dimension, 3)
        eye3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        with self.assertRaises(ValueError):
            Ellipsoid((0.0, 0.0), ((1.0, 2.0), (2.0, 1.0)))
        with self.assertRaises(ValueError):
            Ellipsoid((0.0, 0.0), ((1.0, 0.0), (0.0, 1.0)), 0.0)
        with self.assertRaises(ValueError):
            Ellipsoid((0.0, 0.0, 0.0), ((1.0, 0.0), (0.0, 1.0)))
        with self.assertRaises(ValueError):
            Ellipsoid.ball((0.0, 0.0), -1.0)
        with self.assertRaises(ValueError):
            ellipsoid_probability(ell, (0.0, 0.0), eye3)
        with self.assertRaises(ValueError):
            ellipsoid_probability(ell, (0.0, 0.0, 0.0), ((1.0, 0.0), (0.0, 1.0)))
        with self.assertRaises(ValueError):
            ellipsoid_specific_risk(
                (0.0, 0.0, 0.0), ell, eye3, prior_mean=(0.0, 0.0, 0.0)
            )


class EllipsoidSpecificRiskTests(unittest.TestCase):
    """Specific risks of a reading with an ellipsoidal tolerance region."""

    def test_posterior_equals_the_conditional_law(self) -> None:
        """The posterior equals the conditional law of the true value."""
        k = 3
        ell, _, _ = problem(k, 3)
        sq = make_spd(k, 31, 0.6)
        se = make_spd(k, 32, 0.3, 0.5)
        mu = [0.2, -0.1, 0.4]
        y = (0.9, -0.3, 0.5)
        out = ellipsoid_specific_risk(
            y, ell, tup(se), prior_mean=tuple(mu), prior_covariance=tup(sq)
        )
        total = [[sq[i][j] + se[i][j] for j in range(k)] for i in range(k)]
        gain = mat_mul(sq, inverse(total))
        m = [
            mu[i] + v
            for i, v in enumerate(
                mat_vec(gain, [a - b for a, b in zip(y, mu, strict=True)])
            )
        ]
        s = mat_mul(gain, se)
        for i in range(k):
            self.assertAlmostEqual(out.posterior_mean[i], m[i], delta=1e-12)
            for j in range(k):
                self.assertAlmostEqual(
                    out.posterior_covariance[i][j], s[i][j], delta=1e-12
                )
        ref = ellipsoid_probability(ell, m, tup(s)).probability
        self.assertAlmostEqual(out.conform_probability, ref, delta=1e-13)
        self.assertAlmostEqual(out.consumer_risk, 1.0 - ref, delta=1e-13)
        self.assertAlmostEqual(out.producer_risk, ref, delta=1e-13)
        self.assertLess(out.error_bound, 1e-10)

    def test_flat_prior_and_accepted_flag(self) -> None:
        """A flat prior gives the posterior ``N(y, Sigma_e)``."""
        ell, _, _ = problem(4, 5)
        se = make_spd(4, 41, 0.3, 0.5)
        y = (0.1, 0.2, -0.1, 0.3)
        accept = Ellipsoid.ball((0.0,) * 4, 1.0)
        out = ellipsoid_specific_risk(y, ell, tup(se), acceptance=accept)
        self.assertEqual(out.posterior_mean, y)
        self.assertTrue(out.accepted)
        far = ellipsoid_specific_risk(
            (5.0, 5.0, 5.0, 5.0), ell, tup(se), acceptance=accept
        )
        self.assertFalse(far.accepted)
        self.assertIsNone(ellipsoid_specific_risk(y, ell, tup(se)).accepted)
        ref = ellipsoid_probability(ell, y, tup(se)).probability
        self.assertAlmostEqual(out.conform_probability, ref, delta=1e-15)

    def test_total_probability_by_seeded_simulation(self) -> None:
        """P(accept and conform) from draws equals the mean of the specific probability.

        ``1[y in A] 1[q in T] - 1[y in A] p(y)`` has mean zero because
        ``p(y) = P(q in T | y)``; the standardised mean of 1,500 seeded
        draws in three components stays within four.
        """
        k = 3
        sq = make_spd(k, 61, 0.6)
        se = make_spd(k, 62, 0.3, 0.4)
        mu = [0.1, 0.0, -0.2]
        tolerance = Ellipsoid((0.2, -0.1, 0.0), tup(make_spd(k, 63, 0.5, 0.9)), 2.0)
        accept = Ellipsoid((0.2, -0.1, 0.0), tup(make_spd(k, 63, 0.5, 0.9)), 1.4)
        lq, le = chol(sq), chol(se)
        rng = random.Random(77_031)
        diffs: list[float] = []
        for _ in range(1_500):
            q = [
                m + v
                for m, v in zip(
                    mu,
                    mat_vec(lq, [rng.gauss(0.0, 1.0) for _ in range(k)]),
                    strict=True,
                )
            ]
            y = tuple(
                a + b
                for a, b in zip(
                    q, mat_vec(le, [rng.gauss(0.0, 1.0) for _ in range(k)]), strict=True
                )
            )
            if not accept.contains(y):
                diffs.append(0.0)
                continue
            risk = ellipsoid_specific_risk(
                y, tolerance, tup(se), prior_mean=tuple(mu), prior_covariance=tup(sq)
            )
            diffs.append(float(tolerance.contains(q)) - risk.conform_probability)
        n = len(diffs)
        mean = math.fsum(diffs) / n
        sd = math.sqrt(math.fsum((d - mean) ** 2 for d in diffs) / (n - 1))
        self.assertLess(abs(mean) / (sd / math.sqrt(n)), 4.0)
        self.assertGreater(sd, 0.0)


# ------------------------------------------------------------------ retest


def lim_prob(m: float, sd: float, lower: float | None, upper: float | None) -> float:
    """Return the conformance probability by integrating the normal density.

    Args:
        m: Posterior mean.
        sd: Posterior standard deviation.
        lower: Lower limit or ``None``.
        upper: Upper limit or ``None``.

    Returns:
        ``P(lower <= q <= upper)`` from a Gauss-Legendre integral of the
        density (not the distribution function), truncated at 12 sd.

    References:
        [EQ-MEAS-CONF-001]. No mathematical equation of the registry is
        evaluated.

    """
    lo = m - 12.0 * sd if lower is None else max(lower, m - 12.0 * sd)
    hi = m + 12.0 * sd if upper is None else min(upper, m + 12.0 * sd)
    if hi <= lo:
        return 0.0

    def pdf(x: float) -> float:
        """Return the normal density.

        References:
            [EQ-MEAS-CONF-001].

        """
        return math.exp(-0.5 * ((x - m) / sd) ** 2) / (sd * math.sqrt(2.0 * math.pi))

    return composite(pdf, lo, hi, max(1, math.ceil((hi - lo) / sd)), 16)


def action_loss(m: float, sd: float, pr: RetestProblem) -> float:
    """Return the smaller posterior expected loss at ``N(m, sd^2)``.

    Args:
        m: Posterior mean.
        sd: Posterior standard deviation.
        pr: The problem.

    Returns:
        ``min(c_A (1 - p), c_R p)`` with ``p`` from the density integral.

    References:
        [EQ-MEAS-CONF-062]. No mathematical equation of the registry is
        evaluated.

    """
    p = lim_prob(m, sd, pr.lower, pr.upper)
    return min(pr.false_accept_loss * (1.0 - p), pr.false_reject_loss * p)


def brute_after(m1: float, v1: float, pr: RetestProblem) -> float:
    """Return the expected loss after the second reading by nested integration.

    The outer integral is over the second reading ``y_2 ~ N(m_1, v_1 + s_2^2)``
    and the inner one over the true value; the integrand is cut where the
    action changes, found by bisection on the conformance probability.

    Args:
        m1: First posterior mean.
        v1: First posterior variance.
        pr: The problem.

    Returns:
        The expected loss (without the retest cost).

    References:
        [EQ-MEAS-CONF-062]. No mathematical equation of the registry is
        evaluated.

    """
    s2 = pr.second_noise_sd**2
    v2 = 1.0 / (1.0 / v1 + 1.0 / s2)
    sd2 = math.sqrt(v2)
    pred_sd = math.sqrt(v1 + s2)

    def post_mean(y2: float) -> float:
        """Return the posterior mean after the second reading.

        References:
            [EQ-MEAS-CONF-062].

        """
        return v2 * (m1 / v1 + y2 / s2)

    def integrand(y2: float) -> float:
        """Return the Bayes loss times the predictive density.

        References:
            [EQ-MEAS-CONF-062].

        """
        z = (y2 - m1) / pred_sd
        return (
            action_loss(post_mean(y2), sd2, pr)
            * math.exp(-0.5 * z * z)
            / (pred_sd * math.sqrt(2.0 * math.pi))
        )

    lo, hi = m1 - 12.0 * pred_sd, m1 + 12.0 * pred_sd
    theta = pr.false_accept_loss / (pr.false_accept_loss + pr.false_reject_loss)
    grid = [lo + (hi - lo) * i / 600 for i in range(601)]
    flags = [lim_prob(post_mean(y), sd2, pr.lower, pr.upper) >= theta for y in grid]
    cuts = [lo]
    for i in range(600):
        if flags[i] != flags[i + 1]:
            a, b = grid[i], grid[i + 1]
            for _ in range(60):
                mid = 0.5 * (a + b)
                if (
                    lim_prob(post_mean(mid), sd2, pr.lower, pr.upper) >= theta
                ) == flags[i]:
                    a = mid
                else:
                    b = mid
            cuts.append(0.5 * (a + b))
    cuts.append(hi)
    return math.fsum(
        composite(integrand, x, y, max(1, math.ceil((y - x) / pred_sd)), 16)
        for x, y in zip(cuts[:-1], cuts[1:], strict=True)
    )


def first_posterior(y1: float, pr: RetestProblem) -> tuple[float, float]:
    """Return the first posterior mean and variance written out.

    Args:
        y1: The reading.
        pr: The problem.

    Returns:
        ``(m_1, v_1)``.

    References:
        [EQ-MEAS-CONF-062]. No mathematical equation of the registry is
        evaluated.

    """
    s1 = pr.first_noise_sd**2
    if pr.prior_sd is None or pr.prior_mean is None:
        return y1, s1
    prec = 1.0 / pr.prior_sd**2 + 1.0 / s1
    return (pr.prior_mean / pr.prior_sd**2 + y1 / s1) / prec, 1.0 / prec


PROBLEMS = {
    "two_sided_flat": RetestProblem(9.0, 11.0, 5.0, 1.0, 0.6, 0.4, 0.02),
    "upper_only_flat": RetestProblem(None, 11.0, 5.0, 1.0, 0.6, 0.4, 0.02),
    "lower_only_prior": RetestProblem(
        9.0, None, 2.0, 3.0, 0.5, 0.7, 0.05, prior_mean=10.2, prior_sd=0.9
    ),
    "two_sided_prior": RetestProblem(
        9.0, 11.0, 5.0, 1.0, 0.6, 0.4, 0.02, prior_mean=10.2, prior_sd=0.9
    ),
}


class RetestCostTests(unittest.TestCase):
    """Deciding now against buying one more reading."""

    def test_fx_14_jcgm106_decision_now(self) -> None:
        """FX-14-JCGM106: with unit losses the cost of deciding now is 1 - p_c.

        The oil example (y = 13.6, u = 1.8, limits [12.5, 16.3], printed
        0.66263) and the zener example (y = -5.47, u = 0.05, upper limit
        -5.4, printed 0.91924); both accept because p_c exceeds one half.
        """
        oil = retest_costs(13.6, RetestProblem(12.5, 16.3, 1.0, 1.0, 1.8, 1.0))
        text = "0.66263"
        self.assertLessEqual(abs(oil.cost_now - (1.0 - float(text))), half_unit(text))
        self.assertEqual(oil.action_now, "accept")
        zener = retest_costs(-5.47, RetestProblem(None, -5.4, 1.0, 1.0, 0.05, 0.05))
        text = "0.91924"
        self.assertLessEqual(abs(zener.cost_now - (1.0 - float(text))), half_unit(text))
        self.assertEqual(zener.action_now, "accept")

    def test_two_sided_cost_equals_the_bivariate_normal_closed_form(self) -> None:
        """For a two-sided interval the gain equals two_sided_retest_gain (1e-9)."""
        spec = TwoSidedSpec(9.0, 11.0, 5.0, 1.0, 0.02)
        pr = PROBLEMS["two_sided_flat"]
        for y in (8.2, 9.0, 9.3, 9.9, 10.4, 10.9, 11.6):
            ours = retest_costs(y, pr)
            ref = two_sided_retest_gain(y, 0.6, 0.4, spec)
            self.assertAlmostEqual(ours.gain, ref, delta=1e-9, msg=f"y={y}")
        spec0 = TwoSidedSpec(9.0, 11.0, 2.0, 3.0, 0.0)
        pr0 = RetestProblem(9.0, 11.0, 2.0, 3.0, 0.7, 0.3, 0.0)
        for y in (8.7, 9.5, 10.0, 11.4):
            self.assertAlmostEqual(
                retest_costs(y, pr0).gain,
                two_sided_retest_gain(y, 0.7, 0.3, spec0),
                delta=1e-9,
            )

    def test_cost_after_equals_nested_numerical_integration(self) -> None:
        """The expected loss after the retest equals a nested integral (1e-9).

        Open-ended, one-sided and two-sided specifications, a flat and a normal
        prior, asymmetric losses and unequal noise levels.
        """
        for name, pr in PROBLEMS.items():
            for y in (8.4, 9.9, 11.7):
                ours = retest_costs(y, pr)
                m1, v1 = first_posterior(y, pr)
                ref = brute_after(m1, v1, pr)
                self.assertAlmostEqual(
                    ours.cost_after, ref, delta=1e-9, msg=f"{name} y={y}"
                )
                self.assertAlmostEqual(ours.posterior_mean, m1, delta=1e-13)
                self.assertAlmostEqual(
                    ours.cost_now, action_loss(m1, math.sqrt(v1), pr), delta=1e-12
                )
                self.assertAlmostEqual(
                    ours.cost_with_retest, ours.cost_after + pr.retest_cost, delta=1e-15
                )

    def test_seeded_simulation_of_the_cost_after(self) -> None:
        """The expected loss after the retest agrees with 100,000 seeded trials.

        The true value is drawn from the first posterior, the second reading
        from it, and the decision taken on the posterior after both. With a
        flat prior and equal noise the posterior mean is the mean of the two
        readings and the posterior sd is ``s / sqrt(2)`` (checked literally in
        the first case).
        """
        n = 100_000
        cases = [
            (
                "flat equal noise",
                RetestProblem(9.0, 11.0, 5.0, 1.0, 0.5, 0.5, 0.0),
                9.4,
            ),
            ("upper only", PROBLEMS["upper_only_flat"], 10.7),
            ("lower only prior", PROBLEMS["lower_only_prior"], 9.2),
        ]
        for name, pr, y1 in cases:
            m1, v1 = first_posterior(y1, pr)
            s2 = pr.second_noise_sd**2
            v2 = 1.0 / (1.0 / v1 + 1.0 / s2)
            theta = pr.false_accept_loss / (pr.false_accept_loss + pr.false_reject_loss)
            rng = random.Random(4_271 + len(name))
            losses = []
            for _ in range(n):
                q = rng.gauss(m1, math.sqrt(v1))
                y2 = q + rng.gauss(0.0, pr.second_noise_sd)
                if name == "flat equal noise":
                    m2, sd2 = 0.5 * (y1 + y2), pr.first_noise_sd / math.sqrt(2.0)
                else:
                    m2, sd2 = v2 * (m1 / v1 + y2 / s2), math.sqrt(v2)
                lo = -math.inf if pr.lower is None else (pr.lower - m2) / sd2
                hi = math.inf if pr.upper is None else (pr.upper - m2) / sd2
                p = (
                    _PHI(hi) - _PHI(lo)
                    if math.isfinite(hi) and math.isfinite(lo)
                    else (_PHI(hi) if math.isfinite(hi) else 1.0 - _PHI(lo))
                )
                inside = (pr.lower is None or q >= pr.lower) and (
                    pr.upper is None or q <= pr.upper
                )
                if p >= theta:
                    losses.append(0.0 if inside else pr.false_accept_loss)
                else:
                    losses.append(pr.false_reject_loss if inside else 0.0)
            mean = math.fsum(losses) / n
            se = math.sqrt(math.fsum((x - mean) ** 2 for x in losses) / (n - 1) / n)
            ours = retest_costs(y1, pr).cost_after
            self.assertLess(abs(mean - ours), 4.0 * se, msg=name)

    def test_limits_of_the_second_reading(self) -> None:
        """A useless second reading buys nothing; an exact one removes the loss."""
        base = PROBLEMS["two_sided_flat"]
        for y in (9.2, 10.0, 11.3):
            dull = retest_costs(y, RetestProblem(9.0, 11.0, 5.0, 1.0, 0.6, 1.0e5, 0.02))
            self.assertAlmostEqual(dull.cost_after, dull.cost_now, delta=1e-6)
            self.assertLess(dull.gain, 0.0)
            exact = retest_costs(
                y, RetestProblem(9.0, 11.0, 5.0, 1.0, 0.6, 1.0e-4, 0.02)
            )
            self.assertLess(exact.cost_after, 5.0e-4)
        self.assertEqual(base.threshold, 5.0 / 6.0)

    def test_validation(self) -> None:
        """Bad arguments are rejected."""
        with self.assertRaises(ValueError):
            RetestProblem(None, None, 1.0, 1.0, 0.5, 0.5)
        with self.assertRaises(ValueError):
            RetestProblem(2.0, 1.0, 1.0, 1.0, 0.5, 0.5)
        with self.assertRaises(ValueError):
            RetestProblem(0.0, 1.0, 0.0, 1.0, 0.5, 0.5)
        with self.assertRaises(ValueError):
            RetestProblem(0.0, 1.0, 1.0, 1.0, 0.0, 0.5)
        with self.assertRaises(ValueError):
            RetestProblem(0.0, 1.0, 1.0, 1.0, 0.5, 0.5, -0.1)
        with self.assertRaises(ValueError):
            RetestProblem(0.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.0, 0.5, None)
        with self.assertRaises(ValueError):
            RetestProblem(0.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.0, 0.5, -1.0)
        with self.assertRaises(ValueError):
            retest_costs(math.inf, PROBLEMS["two_sided_flat"])
        with self.assertRaises(ValueError):
            retest_region(PROBLEMS["two_sided_flat"], grid_points=5)
        with self.assertRaises(ValueError):
            retest_region(PROBLEMS["two_sided_flat"], half_width=0.0)
        with self.assertRaises(ValueError):
            retest_value(PROBLEMS["two_sided_flat"])
        with self.assertRaises(ValueError):
            retest_value(PROBLEMS["two_sided_prior"], grid_points=3)


def realised_loss(
    prec: float, weighted: float, inside: bool, pr: RetestProblem
) -> float:
    """Return the realised loss of the Bayes action at a posterior.

    Args:
        prec: Posterior precision.
        weighted: Precision-weighted sum of prior mean and readings.
        inside: Whether the simulated true value conforms.
        pr: The problem.

    Returns:
        ``c_A`` for a false accept, ``c_R`` for a false reject, else zero.

    References:
        [EQ-MEAS-CONF-062]. No mathematical equation of the registry is
        evaluated.

    """
    theta = pr.false_accept_loss / (pr.false_accept_loss + pr.false_reject_loss)
    p = lim_prob_fast(weighted / prec, math.sqrt(1.0 / prec), pr)
    if p >= theta:
        return 0.0 if inside else pr.false_accept_loss
    return pr.false_reject_loss if inside else 0.0


class RetestRegionTests(unittest.TestCase):
    """The region of first readings where a retest pays and its value."""

    def test_region_ends_are_zeros_of_the_gain(self) -> None:
        """The gain is zero at each finite end, positive inside, negative outside."""
        for name, pr in PROBLEMS.items():
            region = retest_region(pr)
            self.assertGreaterEqual(len(region.intervals), 1, name)
            for a, b in region.intervals:
                for end in (a, b):
                    if math.isinf(end) or end in region.window:
                        continue
                    self.assertAlmostEqual(
                        retest_costs(end, pr).gain, 0.0, delta=1e-9, msg=name
                    )
                if math.isfinite(a) and math.isfinite(b):
                    self.assertGreater(retest_costs(0.5 * (a + b), pr).gain, 0.0, name)
                    self.assertLess(retest_costs(a - 1e-3, pr).gain, 0.0, name)
                    self.assertLess(retest_costs(b + 1e-3, pr).gain, 0.0, name)

    def test_two_sided_region_maps_to_the_closed_form_region(self) -> None:
        """The region equals that of two_sided_retest_value, as readings (1e-8)."""
        pr = PROBLEMS["two_sided_prior"]
        spec = TwoSidedSpec(9.0, 11.0, 5.0, 1.0, 0.02)
        ref = two_sided_retest_value(10.2, 0.9, 0.6, 0.4, spec)
        t, s1 = 0.9**2, 0.6**2
        v1 = 1.0 / (1.0 / t + 1.0 / s1)
        ours = retest_region(pr).intervals
        self.assertEqual(len(ours), len(ref.retest_intervals))
        for (a, b), (ra, rb) in zip(ours, ref.retest_intervals, strict=True):
            self.assertAlmostEqual(a, (ra / v1 - 10.2 / t) * s1, delta=1e-8)
            self.assertAlmostEqual(b, (rb / v1 - 10.2 / t) * s1, delta=1e-8)

    def test_two_sided_value_equals_the_closed_form_value(self) -> None:
        """The three expected costs equal two_sided_retest_value (1e-9)."""
        pr = PROBLEMS["two_sided_prior"]
        ours = retest_value(pr)
        ref = two_sided_retest_value(
            10.2, 0.9, 0.6, 0.4, TwoSidedSpec(9.0, 11.0, 5.0, 1.0, 0.02)
        )
        self.assertAlmostEqual(
            ours.expected_cost_one_reading, ref.expected_cost_one_reading, delta=1e-9
        )
        self.assertAlmostEqual(
            ours.expected_cost_optional_retest,
            ref.expected_cost_optional_retest,
            delta=1e-9,
        )
        self.assertAlmostEqual(ours.value_of_option, ref.value_of_option, delta=1e-9)
        self.assertAlmostEqual(
            ours.probability_retest, ref.probability_retest, delta=1e-9
        )
        self.assertGreaterEqual(ours.value_of_option, 0.0)
        self.assertLessEqual(
            ours.expected_cost_optional_retest, ours.expected_cost_always_retest + 1e-15
        )

    def test_value_by_seeded_simulation_of_the_policy(self) -> None:
        """The costs of one, two and optional readings agree with seeded trials.

        The measurand is drawn from the prior, both readings from it; the
        policy buys the second reading when the first reading is in the
        returned region. One-sided and two-sided problems.
        """
        n = 80_000
        for name in ("lower_only_prior", "two_sided_prior"):
            pr = PROBLEMS[name]
            assert pr.prior_mean is not None and pr.prior_sd is not None
            val = retest_value(pr)
            t, s1, s2 = pr.prior_sd**2, pr.first_noise_sd**2, pr.second_noise_sd**2
            rng = random.Random(9_901 + len(name))
            totals = {"one": [], "always": [], "optional": []}
            for _ in range(n):
                q = rng.gauss(pr.prior_mean, pr.prior_sd)
                y1 = q + rng.gauss(0.0, pr.first_noise_sd)
                y2 = q + rng.gauss(0.0, pr.second_noise_sd)
                inside = (pr.lower is None or q >= pr.lower) and (
                    pr.upper is None or q <= pr.upper
                )

                p1 = 1.0 / t + 1.0 / s1
                one = realised_loss(p1, pr.prior_mean / t + y1 / s1, inside, pr)
                p2 = p1 + 1.0 / s2
                two = (
                    realised_loss(p2, pr.prior_mean / t + y1 / s1 + y2 / s2, inside, pr)
                    + pr.retest_cost
                )
                bought = any(a <= y1 <= b for a, b in val.retest_intervals)
                totals["one"].append(one)
                totals["always"].append(two)
                totals["optional"].append(two if bought else one)
            for key, ref in (
                ("one", val.expected_cost_one_reading),
                ("always", val.expected_cost_always_retest),
                ("optional", val.expected_cost_optional_retest),
            ):
                xs = totals[key]
                mean = math.fsum(xs) / n
                se = math.sqrt(math.fsum((x - mean) ** 2 for x in xs) / (n - 1) / n)
                self.assertLess(abs(mean - ref), 4.0 * se, msg=f"{name} {key}")

    def test_zero_cost_and_prohibitive_cost(self) -> None:
        """A free retest always pays; an expensive one never does."""
        free = RetestProblem(9.0, 11.0, 5.0, 1.0, 0.6, 0.4, 0.0, 10.2, 0.9)
        self.assertEqual(retest_region(free).intervals, ((-math.inf, math.inf),))
        value = retest_value(free)
        self.assertAlmostEqual(
            value.expected_cost_optional_retest,
            value.expected_cost_always_retest,
            delta=1e-12,
        )
        dear = RetestProblem(9.0, 11.0, 5.0, 1.0, 0.6, 0.4, 5.0, 10.2, 0.9)
        self.assertEqual(retest_region(dear).intervals, ())
        v = retest_value(dear)
        self.assertEqual(v.probability_retest, 0.0)
        self.assertAlmostEqual(v.value_of_option, 0.0, delta=1e-15)
        self.assertAlmostEqual(
            v.expected_cost_optional_retest, v.expected_cost_one_reading, delta=1e-15
        )
        self.assertLess(v.value_of_always, 0.0)


def lim_prob_fast(m: float, sd: float, pr: RetestProblem) -> float:
    """Return the conformance probability by the normal distribution function.

    Args:
        m: Posterior mean.
        sd: Posterior standard deviation.
        pr: The problem.

    Returns:
        ``P(lower <= q <= upper)``.

    References:
        [EQ-MEAS-CONF-001].

    """
    hi = 1.0 if pr.upper is None else _PHI((pr.upper - m) / sd)
    lo = 0.0 if pr.lower is None else _PHI((pr.lower - m) / sd)
    return hi - lo


if __name__ == "__main__":
    unittest.main()
