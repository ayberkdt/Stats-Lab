"""Accuracy assurance for the regularized incomplete gamma and beta kernels.

References come from ``mpmath`` at 50 and 80 digits (the two must agree before a
value is used). The upper gamma value ``Q(a, x)`` and both members of the beta
pair ``(I_x(a, b), 1 - I_x(a, b))`` are compared in relative terms: the small
member of a pair is taken from an integral over its own side, never from one
minus a number close to one.

Fixed tolerances (chosen before the fix): ``GAMMA_RTOL`` for ``Q``,
``BETA_RTOL`` for both beta members.
"""

from __future__ import annotations

import math
import unittest

from uncertis.stats.distributions import (
    Beta,
    Binomial,
    FisherF,
    Gamma,
    NegativeBinomial,
    _special,
)
from uncertis.stats.distributions._special import (
    regularized_beta_pair,
    regularized_gamma_p,
    regularized_gamma_q,
)

try:
    import mpmath
except ImportError as error:  # the high-precision references need mpmath
    raise unittest.SkipTest("mpmath is not installed") from error

GAMMA_RTOL = 1e-13
BETA_RTOL = 1e-12
DIGITS = (50, 80)
EPSILON = 2.0**-52


def _bound(total: float, z: float) -> float:
    """Return the accepted relative error ``64 sqrt(a + b) eps max(1, |z|)``.

    A relative perturbation ``eps`` of ``x`` moves the standardized argument by
    about ``sqrt(a + b) eps``, so no backward-stable evaluation can do better;
    ``1e-12`` is the floor where that bound is smaller.
    """
    return max(1e-12, 64.0 * math.sqrt(total) * EPSILON * max(1.0, abs(z)))


def _agree(function):
    """Evaluate ``function`` at both precisions and require agreement."""
    values = []
    for digits in DIGITS:
        mpmath.mp.dps = digits
        values.append(function())
    mpmath.mp.dps = 30
    if abs(values[0] - values[1]) > abs(values[1]) * mpmath.mpf(10) ** -30:
        raise AssertionError("reference precisions disagree")
    return values[1]


def _gamma_upper(a: float, x: float):
    """Return ``Q(a, x)`` by ``mpmath`` at two precisions."""
    return _agree(
        lambda: mpmath.gammainc(
            mpmath.mpf(a), mpmath.mpf(x), mpmath.inf, regularized=True
        )
    )


def _series_member(a: float, b: float, x: float, own: bool):
    """Return ``I_x(a, b)`` (``own``) or ``I_(1-x)(b, a)`` from the positive series.

    ``I_x(a, b) = x^a (1-x)^b / (a B(a, b)) 2F1(a + b, 1; a + 1; x)`` has only
    positive terms, so each member is relatively accurate on its own side.
    """
    p, q, t = mpmath.mpf(a), mpmath.mpf(b), mpmath.mpf(x)
    if not own:
        p, q, t = q, p, 1 - t
    log_front = (
        p * mpmath.log(t)
        + q * mpmath.log1p(-t)
        - (mpmath.loggamma(p) + mpmath.loggamma(q) - mpmath.loggamma(p + q))
        - mpmath.log(p)
    )
    return mpmath.exp(log_front) * mpmath.hyp2f1(p + q, 1, p + 1, t)


def _pair_at(x: float, a: float, b: float, digits: int):
    """Return ``(I_x, 1 - I_x)`` at one precision.

    The member on ``x``'s own side comes from its series, the other as a
    complement (``None`` if it keeps under 30 digits).
    """
    mpmath.mp.dps = digits
    cut = mpmath.mpf(10) ** -(digits - 30)
    if x <= 0.5:
        lower = _series_member(a, b, x, True)
        upper = 1 - lower
        return lower, (upper if upper >= cut else None)
    upper = _series_member(a, b, x, False)
    lower = 1 - upper
    return (lower if lower >= cut else None), upper


def _beta_pair(x: float, a: float, b: float):
    """Return ``(I_x(a, b), 1 - I_x(a, b))``, each certified by two precisions.

    The precision is raised until both members keep 30 digits and two
    precisions agree; ``None`` marks a member that cannot be certified.
    """
    digits = 120
    while digits <= 1700:
        first = _pair_at(x, a, b, digits)
        second = _pair_at(x, a, b, digits + 80)
        mpmath.mp.dps = 30
        if None not in first + second:
            for one, two in zip(first, second, strict=True):
                if abs(one - two) > abs(two) * mpmath.mpf(10) ** -25:
                    raise AssertionError("reference precisions disagree")
            return second
        digits *= 2
    return None, None


def _relative(value: float, reference) -> float:
    """Return ``|value - reference| / |reference|`` as a float."""
    mpmath.mp.dps = 50
    return float(abs(mpmath.mpf(value) - reference) / abs(reference))


class UpperIncompleteGammaTinyShapeTests(unittest.TestCase):
    """``Q(a, x)`` keeps its digits for small shapes below the branch point."""

    SHAPES = (
        1e-300,
        1e-100,
        1e-20,
        1e-10,
        1e-6,
        1e-3,
        1e-2,
        math.nextafter(0.05, 0.0),
        0.05,
        math.nextafter(0.05, 1.0),
        0.1,
        0.5,
        1.0,
    )

    def test_upper_value_relative_error(self) -> None:
        """Q(a, x) over shapes 1e-300..1 and points up to a + 1 keeps 13 digits."""
        worst = (0.0, None)
        for a in self.SHAPES:
            points = [1e-300, 1e-20, 1e-5, 0.3, 0.9, 1.0]
            top = a + 1.0
            points += [math.nextafter(top, 0.0), top, math.nextafter(top, 9.0)]
            for x in points:
                if x > math.nextafter(top, 9.0):
                    continue
                error = _relative(regularized_gamma_q(a, x), _gamma_upper(a, x))
                if error > worst[0]:
                    worst = (error, (a, x))
        self.assertLessEqual(worst[0], GAMMA_RTOL, msg=str(worst))

    def test_issue_values_through_the_class(self) -> None:
        """The reported Gamma survival values keep their digits."""
        for a, x in ((1e-10, 0.5), (1e-10, 1.0), (1e-8, 1.0), (1e-6, 1.0)):
            with self.subTest(a=a, x=x):
                error = _relative(Gamma(a, 1.0).sf(x), _gamma_upper(a, x))
                self.assertLessEqual(error, GAMMA_RTOL)

    def test_pair_sums_to_one_and_cdf_unchanged(self) -> None:
        """P + Q is one to rounding where the complement is formed directly."""
        for a, x in ((1e-10, 0.5), (1e-3, 0.7), (0.05, 1.04)):
            total = regularized_gamma_p(a, x) + regularized_gamma_q(a, x)
            self.assertAlmostEqual(total, 1.0, delta=4e-16)


class IncompleteBetaSmallMemberTests(unittest.TestCase):
    """Both members of ``(I_x(a, b), 1 - I_x(a, b))`` keep relative accuracy."""

    SHAPES = (1e-300, 1e-10, 1e-3, 1.0, 1e4)

    @staticmethod
    def _points(a: float, b: float) -> list[float]:
        split = (a + 1.0) / (a + b + 2.0)
        points = [
            1e-300,
            1e-12,
            0.5,
            0.9,
            1.0 - 2.0**-53,
            math.nextafter(split, 0.0),
            math.nextafter(split, 1.0),
        ]
        return sorted({p for p in points if 0.0 < p < 1.0})

    def test_both_members_over_the_shape_grid(self) -> None:
        """Both pair members stay accurate over shapes 1e-300..1e4."""
        worst = (0.0, None)
        checked = 0
        for a in self.SHAPES:
            for b in self.SHAPES:
                for x in self._points(a, b):
                    lower, upper = _beta_pair(x, a, b)
                    # Members below the double range are not representable.
                    first = regularized_beta_pair(x, 1.0 - x, a, b)
                    second = regularized_beta_pair(1.0 - x, x, b, a)
                    for value, reference in ((first, lower), (second, upper)):
                        if reference is None or reference < mpmath.mpf(10) ** -290:
                            continue
                        error = _relative(value, reference)
                        checked += 1
                        if error > worst[0]:
                            worst = (error, (a, b, x))
        self.assertGreater(checked, 250)
        self.assertLessEqual(worst[0], BETA_RTOL, msg=str(worst))

    def test_issue_values_through_the_classes(self) -> None:
        """The reported Beta survival and cdf values keep their digits."""
        cases = (
            (Beta(1e-10, 5.0).sf, 0.1, 1e-10, 5.0, False),
            (Beta(1e-10, 5.0).sf, 1e-12, 1e-10, 5.0, False),
            (Beta(5.0, 1e-10).cdf, 0.9, 5.0, 1e-10, True),
            (Beta(1e-10, 5.0).sf, 0.14285714286938772, 1e-10, 5.0, False),
            (Beta(1e-3, 1e3).cdf, 0.999, 1e-3, 1e3, True),
        )
        for function, x, a, b, lower_member in cases:
            with self.subTest(a=a, b=b, x=x):
                lower, upper = _beta_pair(x, a, b)
                reference = lower if lower_member else upper
                self.assertLessEqual(_relative(function(x), reference), BETA_RTOL)

    def test_fisher_f_small_degrees_of_freedom(self) -> None:
        """F(1000, 0.001).cdf(0.001) keeps its digits."""
        # F(1000, 0.001).cdf(0.001) = I_x(500, 0.0005), x = d1 f / (d1 f + d2).
        d1, d2, f = 1000.0, 0.001, 0.001
        mpmath.mp.dps = 400
        x = (
            mpmath.mpf(d1)
            * mpmath.mpf(f)
            / (mpmath.mpf(d1) * mpmath.mpf(f) + mpmath.mpf(d2))
        )
        lower, _ = _beta_pair(x, d1 / 2.0, d2 / 2.0)
        self.assertLessEqual(_relative(FisherF(d1, d2).cdf(f), lower), BETA_RTOL)


def _density_tail(x: float, a: float, b: float, digits: int, step: float, span: float):
    """Return ``(tail, z)``: the smaller tail of ``Beta(a, b)`` at the float ``x``.

    The density is integrated by ``mpmath.quad`` in the standardized variable
    ``w = (t - mean)/sd`` outward from ``x`` over ``span`` standard
    deviations in panels of width ``step``; ``z`` is the standardized ``x``.
    """
    mpmath.mp.dps = digits
    p, q, point = mpmath.mpf(a), mpmath.mpf(b), mpmath.mpf(x)
    total = p + q
    mean = p / total
    sd = mpmath.sqrt(mean * (1 - mean) / total)
    z = (point - mean) / sd
    log_beta = mpmath.loggamma(p) + mpmath.loggamma(q) - mpmath.loggamma(total)

    def density(w):
        t = mean + sd * w
        return (
            mpmath.exp((p - 1) * mpmath.log(t) + (q - 1) * mpmath.log1p(-t) - log_beta)
            * sd
        )

    count = int(round(span / step))
    sign = -1 if z <= 0 else 1
    nodes = sorted(z + sign * k * step for k in range(count + 1))
    return mpmath.quad(density, nodes), z


def _large_shape_pair(x: float, a: float, b: float):
    """Return ``(I_x, 1 - I_x, z)`` from direct tail integrals at two precisions."""
    first, z = _density_tail(x, a, b, 40, 1.0, 10.0)
    second, _ = _density_tail(x, a, b, 55, 0.5, 12.0)
    if abs(first - second) > abs(second) * mpmath.mpf(10) ** -18:
        raise AssertionError("reference quadratures disagree")
    mpmath.mp.dps = 50
    if z <= 0:
        return second, 1 - second, float(z)
    return 1 - second, second, float(z)


class IncompleteBetaLargeShapeTests(unittest.TestCase):
    """The continued fraction's refusal at the centre of a large-shape beta is gone."""

    def test_equal_shapes_centre(self) -> None:
        """The centre of an equal-shape beta is one half within the bound."""
        for shape in (1e10, 1e12, 1e15):
            with self.subTest(shape=shape):
                bound = _bound(2.0 * shape, 0.0)
                law = Beta(shape, shape)
                self.assertLessEqual(abs(law.cdf(0.5) - 0.5), bound * 0.5)
                self.assertLessEqual(abs(law.sf(0.5) - 0.5), bound * 0.5)

    def test_unequal_shapes_against_quadrature(self) -> None:
        """Large-shape values agree with direct density integration to the bound."""
        pairs = ((1e10, 1e10), (1e10, 1e12), (1e12, 1e10), (1e15, 1e15), (1e11, 1e15))
        for a, b in pairs:
            total = a + b
            mean = a / total
            sd = math.sqrt(mean * (1.0 - mean) / total)
            for z in (-8.0, -4.0, 0.0, 4.0, 8.0):
                x = mean + z * sd
                with self.subTest(a=a, b=b, z=z):
                    lower, upper, exact_z = _large_shape_pair(x, a, b)
                    bound = _bound(total, exact_z)
                    first = regularized_beta_pair(x, 1.0 - x, a, b)
                    second = regularized_beta_pair(1.0 - x, x, b, a)
                    self.assertLessEqual(_relative(first, lower), bound)
                    self.assertLessEqual(_relative(second, upper), bound)

    def test_moderate_and_large_shapes_meet_the_conditioning_bound(self) -> None:
        """Shapes 1e4..1e11, equal and with ratio 1e6, meet the bound on a z grid."""
        for a, b in ((1e4, 1e4), (1e8, 1e8), (1e5, 1e11)):
            total = a + b
            mean = a / total
            sd = math.sqrt(mean * (1.0 - mean) / total)
            for z in (-8.0, -4.0, -1.0, 0.0, 1.0, 4.0, 8.0):
                x = mean + z * sd
                with self.subTest(a=a, b=b, z=z):
                    lower, upper, exact_z = _large_shape_pair(x, a, b)
                    bound = _bound(total, exact_z)
                    first = regularized_beta_pair(x, 1.0 - x, a, b)
                    second = regularized_beta_pair(1.0 - x, x, b, a)
                    self.assertLessEqual(_relative(first, lower), bound)
                    self.assertLessEqual(_relative(second, upper), bound)

    def test_other_classes_no_longer_raise(self) -> None:
        """Binomial, F and negative binomial at the centre no longer refuse."""
        # Binomial(n, 1/2) at n/2: 1/2 + pmf(n/2)/2 by symmetry.
        n = 10**11
        mpmath.mp.dps = 50
        log_pmf = (
            mpmath.loggamma(n + 1) - 2 * mpmath.loggamma(n // 2 + 1) - n * mpmath.log(2)
        )
        expected = mpmath.mpf(1) / 2 + mpmath.exp(log_pmf) / 2
        value = Binomial(n, 0.5).cdf(n // 2)
        self.assertLessEqual(_relative(value, expected), _bound(float(n), 0.0))
        # F(d, d) is symmetric about 1.
        value = FisherF(1e11, 1e11).cdf(1.0)
        self.assertLessEqual(abs(value - 0.5), _bound(1e11, 0.0))
        # NegativeBinomial(r, 1/2).cdf(r) = I_(1/2)(r, r + 1).
        r = 10**12
        lower, _, z = _large_shape_pair(0.5, float(r), float(r + 1))
        value = NegativeBinomial(r, 0.5).cdf(r)
        self.assertLessEqual(_relative(value, lower), _bound(2.0 * r, z))

    def test_overflowing_shape_sum_is_a_value_error(self) -> None:
        """A shape sum beyond the float range is refused with a ValueError."""
        with self.assertRaisesRegex(ValueError, "overflows"):
            regularized_beta_pair(0.5, 0.5, 1.5e308, 1.5e308)

    def test_extreme_equal_shapes_are_finite(self) -> None:
        """Equal shapes of 1e300 no longer leak an fsum error."""
        self.assertAlmostEqual(Beta(1e300, 1e300).cdf(0.5), 0.5, delta=1e-12)


class QuadratureRuleTests(unittest.TestCase):
    """The 20-point Gauss-Legendre rule of the fallback matches ``mpmath``."""

    def test_nodes_and_weights(self) -> None:
        """The nodes and weights match the Legendre roots at 30 digits."""
        nodes, weights = _special._gauss_legendre_rule(20)
        mpmath.mp.dps = 30
        for node, weight in zip(nodes, weights, strict=True):
            root = mpmath.findroot(lambda t: mpmath.legendre(20, t), mpmath.mpf(node))
            slope = (
                20
                * (root * mpmath.legendre(20, root) - mpmath.legendre(19, root))
                / (root * root - 1)
            )
            reference = 2 / ((1 - root * root) * slope * slope)
            self.assertLessEqual(abs(node - root), 1e-15)
            self.assertLessEqual(abs(weight - reference) / reference, 1e-14)
        self.assertAlmostEqual(math.fsum(weights), 2.0, delta=1e-14)
