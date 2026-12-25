"""Polynomial optimization, probability bounds and stability with exact proofs."""

from __future__ import annotations

import math
import unittest
from dataclasses import replace
from fractions import Fraction

from uncertis.dynamics import find_lyapunov_function, region_of_attraction
from uncertis.numerics import admath
from uncertis.numerics.optimize.convex.conic import solve_linear_program
from uncertis.numerics.optimize.polynomial import (
    CertificateError,
    Polynomial,
    bound_exceedance,
    bound_probability,
    certify_nonnegative,
    minimize_polynomial,
    monomials,
)
from uncertis.numerics.optimize.polynomial.probability_bounds import _proved
from uncertis.numerics.optimize.polynomial.sums_of_squares import semidefinite_exactly
from uncertis.numerics.verified import Interval


def camel(x):
    """Return the six-hump camel function."""
    return (
        4 * x[0] ** 2
        - 2.1 * x[0] ** 4
        + x[0] ** 6 / 3
        + x[0] * x[1]
        - 4 * x[1] ** 2
        + 4 * x[1] ** 4
    )


def motzkin(x):
    """Return the polynomial of Motzkin, nonnegative but no sum of squares."""
    return x[0] ** 4 * x[1] ** 2 + x[0] ** 2 * x[1] ** 4 - 3 * x[0] ** 2 * x[1] ** 2 + 1


class PolynomialTests(unittest.TestCase):
    """Exact arithmetic."""

    def test_operations_against_values(self) -> None:
        """Sums, products, powers and derivatives at a rational point."""
        p = Polynomial.from_function(lambda x: (x[0] - 2 * x[1]) ** 3 + x[1] / 4, 2)
        point = (Fraction(3, 7), Fraction(-2, 5))
        a, b = point
        self.assertEqual(p(point), (a - 2 * b) ** 3 + b / 4)
        self.assertEqual(p.derivative(0)(point), 3 * (a - 2 * b) ** 2)
        self.assertEqual(p.derivative(1)(point), -6 * (a - 2 * b) ** 2 + Fraction(1, 4))
        q = Polynomial.from_function(lambda x: x[0] * x[1] - 1, 2)
        self.assertEqual((p * q - 3)(point), p(point) * q(point) - 3)
        self.assertEqual((2 - q)(point), 2 - q(point))
        self.assertEqual(p.degree, 3)
        inner = [q, Polynomial.variable(2, 0)]
        self.assertEqual(p.composed(inner)(point), p((q(point), a)))
        self.assertAlmostEqual(p([0.5, 0.25]), 0.0625, delta=1e-15)

    def test_only_polynomials_are_accepted(self) -> None:
        """Other functions raise an error that says so."""
        for function in (
            lambda x: 1 / x[0],
            lambda x: admath.sin(x[0]),
            lambda x: x[0] ** 0.5,
        ):
            with self.assertRaises(TypeError):
                Polynomial.from_function(function, 1)

    def test_monomials_are_counted(self) -> None:
        """There are ``(n + d)!/(n! d!)`` monomials up to degree ``d``."""
        for n, d in ((1, 5), (2, 4), (3, 3), (4, 2)):
            found = monomials(n, d)
            self.assertEqual(len(found), math.comb(n + d, d))
            self.assertEqual(len(set(found)), len(found))


class CertificateTests(unittest.TestCase):
    """Sums of squares in rational arithmetic."""

    def test_definiteness_is_decided_exactly(self) -> None:
        """A singular matrix passes, one that is negative by 1e-30 does not."""
        one, tiny = Fraction(1), Fraction(1, 10**30)
        self.assertTrue(semidefinite_exactly([[one, one], [one, one]]))
        self.assertFalse(semidefinite_exactly([[one, one], [one, one - tiny]]))
        self.assertFalse(semidefinite_exactly([[Fraction(0), one], [one, one]]))
        self.assertTrue(semidefinite_exactly([[Fraction(0)] * 2, [Fraction(0), one]]))

    def test_a_proof_holds_and_a_changed_one_does_not(self) -> None:
        """``verify`` uses nothing but the data of the certificate."""
        proof = certify_nonnegative(camel, 2, bound=-1.031629)
        self.assertTrue(proof.verify())
        square = proof.square_sum(0)
        self.assertEqual(square, Polynomial.from_function(camel, 2) + 1.031629)
        self.assertFalse(replace(proof, bound=proof.bound + 1).verify())
        gram = [list(row) for row in proof.grams[0]]
        gram[0][0] += Fraction(1, 10**20)
        changed = replace(proof, grams=(tuple(map(tuple, gram)),))
        self.assertFalse(changed.verify())

    def test_a_false_inequality_has_no_proof(self) -> None:
        """The minimum of the camel function is -1.0316284..."""
        with self.assertRaises(CertificateError):
            certify_nonnegative(camel, 2, bound=-1.0316)
        with self.assertRaises(CertificateError):
            certify_nonnegative(lambda x: x[0] ** 3 + 1, 1)

    def test_nonnegative_is_weaker_than_a_sum_of_squares(self) -> None:
        """The polynomial of Motzkin needs the constraint of a ball."""
        with self.assertRaises(CertificateError):
            certify_nonnegative(motzkin, 2, bound=Fraction(-1, 100))
        proof = certify_nonnegative(
            motzkin,
            2,
            bound=Fraction(-1, 1000),
            inequalities=[lambda x: 4 - x[0] ** 2 - x[1] ** 2],
            order=4,
        )
        self.assertTrue(proof.verify())

    def test_equalities_and_linear_inequalities(self) -> None:
        """A bound on the circle and one on a half line."""
        circle = [lambda x: x[0] ** 2 + x[1] ** 2 - 1]
        proof = certify_nonnegative(
            lambda x: x[0] + x[1], 2, equalities=circle, bound=-1.41422
        )
        self.assertTrue(proof.verify())
        with self.assertRaises(CertificateError):
            certify_nonnegative(
                lambda x: x[0] + x[1], 2, equalities=circle, bound=-1.4142
            )
        line = certify_nonnegative(
            lambda x: x[0] - 1, 1, inequalities=[lambda x: x[0] - Fraction(3, 2)]
        )
        self.assertTrue(line.verify())

    def test_a_zero_at_the_origin_is_no_obstacle(self) -> None:
        """Monomials that cannot occur are recognized."""
        proof = certify_nonnegative(
            lambda x: 2 * x[0] ** 2 - 2 * x[0] ** 4,
            1,
            inequalities=[lambda x: Fraction(9, 10) - x[0] ** 2],
            order=2,
        )
        self.assertTrue(proof.verify())
        self.assertNotIn((0,), proof.bases[0])


class MinimumTests(unittest.TestCase):
    """Global minima."""

    def test_both_minimizers_of_the_camel_function(self) -> None:
        """Bounds that agree, two symmetric points and a proof."""
        found = minimize_polynomial(camel, 2)
        self.assertLess(found.gap, 1e-6)
        self.assertLessEqual(found.lower_bound, -1.0316284534898774)
        self.assertAlmostEqual(found.upper_bound, -1.0316284534898774, delta=1e-12)
        self.assertEqual(len(found.minimizers), 2)
        for x in found.minimizers:
            self.assertAlmostEqual(abs(x[0]), 0.0898420131, delta=1e-8)
            self.assertAlmostEqual(abs(x[1]), 0.7126564030, delta=1e-8)
        assert found.certificate is not None
        self.assertTrue(found.certificate.verify())

    def test_a_concave_problem_with_three_solutions(self) -> None:
        """The example of Lasserre: the minimum -2 at three corners."""
        found = minimize_polynomial(
            lambda x: -((x[0] - 1) ** 2) - (x[0] - x[1]) ** 2 - (x[1] - 3) ** 2,
            2,
            inequalities=[
                lambda x: 1 - (x[0] - 1) ** 2,
                lambda x: 1 - (x[0] - x[1]) ** 2,
                lambda x: 1 - (x[1] - 3) ** 2,
            ],
        )
        self.assertEqual(found.order, 2)
        self.assertAlmostEqual(found.lower_bound, -2.0, delta=1e-5)
        points = sorted(tuple(round(v, 4) for v in x) for x in found.minimizers)
        self.assertEqual(points, [(1.0, 2.0), (2.0, 2.0), (2.0, 3.0)])

    def test_a_nonconvex_region(self) -> None:
        """A standard problem with quartic constraints, minimum -5.5080."""
        found = minimize_polynomial(
            lambda x: -x[0] - x[1],
            2,
            inequalities=[
                lambda x: 2 * x[0] ** 4 - 8 * x[0] ** 3 + 8 * x[0] ** 2 + 2 - x[1],
                lambda x: (
                    4 * x[0] ** 4
                    - 32 * x[0] ** 3
                    + 88 * x[0] ** 2
                    - 96 * x[0]
                    + 36
                    - x[1]
                ),
                lambda x: x[0] * (3 - x[0]),
                lambda x: x[1] * (4 - x[1]),
            ],
            scale=[2.0, 4.0],
            highest_order=4,
        )
        self.assertAlmostEqual(found.lower_bound, -5.508013, delta=1e-5)
        x, y = found.minimizers[0]
        self.assertAlmostEqual(x, 2.3295, delta=1e-3)
        self.assertAlmostEqual(y, 3.1785, delta=1e-3)
        assert found.certificate is not None
        self.assertTrue(found.certificate.verify())

    def test_large_variables_are_scaled(self) -> None:
        """The certificate belongs to the original variable."""

        def well(x):
            return (x[0] - 1000) ** 2 * (x[0] + 500) ** 2 / 2**33 + x[0] / 1024

        found = minimize_polynomial(well, 1, scale=[1000.0])
        self.assertAlmostEqual(
            found.upper_bound,
            min(well([-502.0 + 1e-3 * k]) for k in range(1000)),
            delta=1e-6,
        )
        assert found.certificate is not None
        self.assertEqual(
            found.certificate.polynomial, Polynomial.from_function(well, 1)
        )
        self.assertTrue(found.certificate.verify())

    def test_unbounded_and_empty_problems(self) -> None:
        """Neither gives a number."""
        with self.assertRaises(CertificateError):
            minimize_polynomial(lambda x: x[0] ** 3, 1)
        with self.assertRaisesRegex(ValueError, "empty"):
            minimize_polynomial(
                lambda x: x[0], 1, inequalities=[lambda x: -1 - x[0] ** 2]
            )


class ProbabilityTests(unittest.TestCase):
    """Bounds from moments against the classical inequalities."""

    def test_classical_inequalities_are_recovered(self) -> None:
        """Markov, Chebyshev, Cantelli and the bound with a fourth moment."""
        cases = (
            ({(1,): 0, (2,): 1}, lambda x: x[0] ** 2 - 9, (), 1 / 9),
            ({(1,): 0, (2,): 1}, lambda x: x[0] - 3, (), 1 / 10),
            ({(1,): 100, (2,): 10025}, lambda x: x[0] - 110, (), 1 / 5),
            ({(1,): 1, (2,): 1000}, lambda x: x[0] - 4, (lambda x: x[0],), 1 / 4),
            (
                {(1,): 0, (2,): 1, (3,): 0, (4,): 3},
                lambda x: x[0] ** 2 - 9,
                (),
                2 / 66,
            ),
        )
        for moments, event, support, exact in cases:
            with self.subTest(exact=exact):
                bound = bound_probability(moments, [event], support=support)
                self.assertGreaterEqual(bound.value, exact)
                self.assertAlmostEqual(bound.value, exact, delta=1e-6)
                self.assertTrue(bound.verify())

    def test_the_bound_holds_for_actual_distributions(self) -> None:
        """A normal, a uniform and a two-point law with the same moments."""
        bound = bound_probability(
            {(1,): 0, (2,): 1, (3,): 0, (4,): 3}, [lambda x: x[0] - 2]
        )
        normal = 0.5 * math.erfc(2 / math.sqrt(2))
        self.assertGreater(bound.value, normal)
        # The polynomial majorizes the indicator function of the event.
        for k in range(-60, 61):
            x = Fraction(k, 10)
            self.assertGreaterEqual(bound.polynomial([x]), 1 if x >= 2 else 0)

    def test_more_moments_give_a_smaller_bound(self) -> None:
        """Two, four, six and eight moments of the normal law."""
        moments = {(1,): 0, (2,): 1, (3,): 0, (4,): 3, (5,): 0, (6,): 15, (7,): 0}
        moments[(8,)] = 105
        values = [
            bound_probability(moments, [lambda x: x[0] - 4], order=k).value
            for k in (1, 2, 3, 4)
        ]
        self.assertEqual(values, sorted(values, reverse=True))
        self.assertAlmostEqual(values[0], 1 / 17, delta=1e-6)
        self.assertLess(values[3], 1e-3)

    def test_a_known_range_is_used_completely(self) -> None:
        """Mean 100, deviation 5, never below 98 or above 130.

        The worst law has the points 98, 110 and 130, and ``59/384`` lies above 110.
        Proofs of the degree of the moments do not see that.
        """
        moments = {(1,): 100, (2,): 10025}
        known = [lambda x: x[0] - 98, lambda x: 130 - x[0]]
        event = [lambda x: x[0] - 110]
        bound = bound_probability(moments, event, support=known)
        self.assertGreaterEqual(bound.exact, Fraction(59, 384))
        self.assertAlmostEqual(bound.value, 59 / 384, delta=1e-6)
        self.assertTrue(bound.verify())
        self.assertLessEqual(bound.polynomial.degree, 2)
        coarse = bound_probability(moments, event, support=known, certificate_order=1)
        self.assertGreater(coarse.value, 0.166)
        self.assertTrue(coarse.verify())
        with self.assertRaisesRegex(ValueError, "at least 2"):
            bound_probability(
                moments, [lambda x: (x[0] - 110) ** 4 - 1], certificate_order=1
            )

    def test_two_dimensional_events(self) -> None:
        """A ball: ``P(|X| >= r) <= trace/r^2``."""
        moments = {(1, 0): 0, (0, 1): 0, (2, 0): 1, (1, 1): 0.5, (0, 2): 1}
        bound = bound_probability(moments, [lambda x: x[0] ** 2 + x[1] ** 2 - 9])
        self.assertAlmostEqual(bound.value, 2 / 9, delta=1e-6)
        self.assertTrue(bound.verify())

    def test_impossible_moments_are_refused(self) -> None:
        """A second moment below the square of the mean."""
        with self.assertRaisesRegex(ValueError, "no distribution"):
            bound_probability({(1,): 1, (2,): 0.5}, [lambda x: x[0]])
        with self.assertRaisesRegex(ValueError, "twice the order"):
            bound_probability({(1,): 0}, [lambda x: x[0]])


def chebyshev_means(moments) -> list[Interval]:
    """Return mean values of Chebyshev polynomials from exact raw moments."""
    last, now = [Fraction(0)], [Fraction(1)]
    rows = [now, [Fraction(0), Fraction(1)]]
    while len(rows) < len(moments):
        last, now = rows[-2], rows[-1]
        fresh = [Fraction(0), *(2 * v for v in now)]
        for k, v in enumerate(last):
            fresh[k] -= v
        rows.append(fresh)
    return [
        Interval(sum(c * Fraction(m) for c, m in zip(row, moments, strict=False)))
        for row in rows[: len(moments)]
    ]


def least_bound(means, level):
    """Return a number that no bound from these moments can fall below.

    A linear program for the polynomial, whose conditions hold at finitely many points
    only. The points where the last polynomial fails are added.
    """
    n = len(means) - 1

    def waves(y):
        angle = math.acos(max(-1.0, min(1.0, y)))
        return [math.cos(k * angle) for k in range(n + 1)]

    points = {math.cos(math.pi * i / (4 * n)) for i in range(4 * n + 1)} | {level}
    fine = [-1.0 + 2.0 * i / 1000 for i in range(1001)]
    middle = [v.midpoint for v in means]
    doubt = [v.radius for v in means[1:]]
    for _ in range(8):
        rows, limits = [], []
        for y in sorted(points):
            rows.append([-v for v in waves(y)] + [0.0] * n)
            limits.append(-1.0 if y >= level else 0.0)
        for k in range(n):
            for sign in (1.0, -1.0):
                row = [0.0] * (2 * n + 1)
                row[k + 1], row[n + 1 + k] = sign, -1.0
                rows.append(row)
                limits.append(0.0)
        found = solve_linear_program(
            middle + doubt, upper=rows, upper_level=limits, tolerance=1e-9
        )
        numbers = found.x[: n + 1]
        gaps = [
            math.fsum(c * w for c, w in zip(numbers, waves(y), strict=True))
            - (y >= level)
            for y in fine
        ]
        if min(gaps) > -1e-7:
            break
        points |= {
            y
            for i, y in enumerate(fine)
            if gaps[i] < 0.0 and gaps[i] == min(gaps[max(0, i - 1) : i + 2])
        }
    return found.value


class ExceedanceTests(unittest.TestCase):
    """The bound from intervals of moments."""

    def test_one_and_two_moments(self) -> None:
        """Markov's bound on (-1, 1), and Cantelli's if its law fits."""
        for mean, level in ((Fraction(-1, 2), 0.25), (Fraction(0), 0.5)):
            found = bound_exceedance(chebyshev_means([1, mean]), level)
            exact = float(mean + 1) / (level + 1)
            self.assertGreaterEqual(found, exact)
            self.assertAlmostEqual(found, exact, delta=1e-9)
        # Mean 0 and variance 1/25: the points 1/2 and -2/25 lie in the interval.
        found = bound_exceedance(chebyshev_means([1, 0, Fraction(1, 25)]), 0.5)
        exact = 0.04 / (0.04 + 0.25)
        self.assertGreaterEqual(found, exact)
        self.assertAlmostEqual(found, exact, delta=1e-9)

    def test_the_other_method_gives_the_same_bound(self) -> None:
        """Moments of three laws, up to the order six, with squares of polynomials."""
        laws = {
            "uniform": [Fraction(1, k + 1) if k % 2 == 0 else 0 for k in range(7)],
            # Density 3/4 (1 - y^2) and the law of (2 u^3 - 1) with uniform u.
            "bell": [
                Fraction(3, (k + 1) * (k + 3)) if k % 2 == 0 else 0 for k in range(7)
            ],
            "skewed": [
                sum(
                    Fraction(math.comb(k, j) * 2**j * (-1) ** (k - j), 3 * j + 1)
                    for j in range(k + 1)
                )
                for k in range(7)
            ],
        }
        inside = [lambda x: 1 - x[0] ** 2]
        for name, moments in laws.items():
            for level in (0.5, 0.875):
                found = bound_exceedance(chebyshev_means(moments), level)
                other = bound_probability(
                    {(k,): m for k, m in enumerate(moments) if k},
                    [lambda x, level=level: x[0] - Fraction(level)],
                    support=inside,
                )
                with self.subTest(name=name, level=level):
                    self.assertAlmostEqual(found, other.value, delta=5e-6)

    def test_no_other_polynomial_is_better(self) -> None:
        """The program at finitely many points, for even and odd numbers of moments."""
        for n, error in ((1, 0.0), (2, 0.0), (3, 0.0), (7, 0.0), (10, 0.0), (10, 1e-3)):
            # The law of a sum of two uniform quantities, scaled to (-1, 1).
            exact = chebyshev_means(
                [
                    Fraction(2, (k + 1) * (k + 2)) if k % 2 == 0 else 0
                    for k in range(n + 1)
                ]
            )
            means = [
                v + Interval(-error, error) if k else v for k, v in enumerate(exact)
            ]
            for level in (-0.4, 0.3, 0.9):
                found, least = (
                    bound_exceedance(means, level),
                    least_bound(means, level),
                )
                chance = (
                    0.5 * (1 - level) ** 2 if level > 0 else 1 - 0.5 * (1 + level) ** 2
                )
                with self.subTest(n=n, error=error, level=level):
                    self.assertGreater(found, chance)
                    self.assertGreaterEqual(found, least - 1e-7)
                    room = 0.1 if error else 1e-3
                    self.assertLessEqual(found, (1.0 + room) * least + 1e-6)

    def test_laws_with_few_values(self) -> None:
        """Their moments leave no other law, so that the bound is the chance itself."""
        for values, chances in (
            ((-1.0, 1.0), (0.5, 0.5)),
            ((-0.5, 0.1, 0.8), (0.5, 0.3, 0.2)),
        ):
            means = [
                Interval(
                    math.fsum(
                        p * math.cos(k * math.acos(v))
                        for v, p in zip(values, chances, strict=True)
                    )
                )
                + Interval(-1e-15, 1e-15)
                for k in range(13)
            ]
            for level in (-0.3, 0.3, 0.9):
                chance = math.fsum(
                    p for v, p in zip(values, chances, strict=True) if v >= level
                )
                with self.subTest(values=values, level=level):
                    found = bound_exceedance(means, level)
                    self.assertGreaterEqual(found, chance)
                    self.assertAlmostEqual(found, chance, delta=1e-6)

    def test_a_polynomial_below_the_indicator_proves_less(self) -> None:
        """What is missing is added: a constant, and the variable itself."""
        means = chebyshev_means([1, Fraction(1, 4), Fraction(1, 8)])
        for numbers, bound in (
            ([0.0, 0.0, 0.0], 1.0),
            ([0.5, 0.0, 0.0], 1.0),
            ([0.0, 1.0, 0.0], 1.25),
            ([0.5, 0.5, 0.0], 0.625 + 0.25),
        ):
            with self.subTest(numbers=numbers):
                self.assertGreaterEqual(_proved(numbers, means, 0.5), bound)
                self.assertAlmostEqual(_proved(numbers, means, 0.5), bound, delta=1e-12)

    def test_more_moments_and_errors_of_moments(self) -> None:
        """The bound falls with their number and grows with their errors."""
        means = [
            Interval(Fraction(1, 1 - k * k)) if k % 2 == 0 else Interval(0.0)
            for k in range(41)
        ]
        values = [bound_exceedance(means[: n + 1], 0.8) for n in (2, 6, 12, 20, 40)]
        self.assertEqual(values, sorted(values, reverse=True))
        self.assertGreater(values[-1], 0.1)
        self.assertLess(values[-1], 0.125)
        wider = [
            means[0],
            *(Interval(v.midpoint - 1e-3, v.midpoint + 1e-3) for v in means[1:13]),
        ]
        rough = bound_exceedance(wider, 0.8)
        self.assertGreater(rough, values[2])
        # Every law with moments in the intervals has the bound: here other moments.
        shifted = [
            means[0],
            *(v + 0.9e-3 * (-1) ** k for k, v in enumerate(means[1:13])),
        ]
        self.assertGreaterEqual(rough, bound_exceedance(shifted, 0.8) - 1e-6)

    def test_levels_at_the_ends(self) -> None:
        """Outside of the interval nothing has to be solved."""
        means = [Interval(1.0), Interval(0.0)]
        self.assertEqual(bound_exceedance(means, -1.0), 1.0)
        self.assertEqual(bound_exceedance(means, 1.5), 0.0)
        with self.assertRaises(ValueError):
            bound_exceedance([Interval(1.0)], 0.0)


class StabilityTests(unittest.TestCase):
    """Lyapunov functions and regions of attraction."""

    def test_a_linear_system(self) -> None:
        """A stable matrix that is not normal."""
        found = find_lyapunov_function(lambda x: [-x[0] + 4 * x[1], -x[1]], 2)
        self.assertTrue(found.is_global)
        self.assertTrue(found.verify())
        with self.assertRaises(CertificateError):
            find_lyapunov_function(lambda x: [x[1], -x[0]], 2)

    def test_nonlinear_systems(self) -> None:
        """A critical cubic system and one that needs degree four."""
        cubic = find_lyapunov_function(
            lambda x: [
                -(x[0] ** 3) - x[0] * x[2] ** 2,
                -x[1] - x[0] ** 2 * x[1],
                -4 * x[2] + 3 * x[0] ** 2 * x[2],
            ],
            3,
        )
        self.assertTrue(cubic.verify())
        moore = find_lyapunov_function(
            lambda x: [
                -x[1] - Fraction(3, 2) * x[0] ** 2 - Fraction(1, 2) * x[0] ** 3,
                3 * x[0] - x[1],
            ],
            2,
            degree=4,
        )
        self.assertEqual(moore.function.degree, 4)
        self.assertTrue(moore.verify())
        # The proof belongs to its equations and to no others.
        other = (moore.rates[0], moore.rates[1] * 2)
        self.assertFalse(replace(moore, rates=other).verify())

    def test_a_stable_system_without_a_polynomial_function(self) -> None:
        """``x' = -x + x y``, ``y' = -y`` is stable but has none."""
        for degree in (2, 4):
            with self.assertRaises(CertificateError):
                find_lyapunov_function(
                    lambda x: [-x[0] + x[0] * x[1], -x[1]], 2, degree=degree
                )

    def test_region_of_attraction_of_an_oscillator(self) -> None:
        """The reversed equation of van der Pol with its usual quadratic form."""

        def field(x):
            return [-x[1], x[0] + (x[0] ** 2 - 1) * x[1]]

        region = region_of_attraction(field, 2)
        self.assertEqual(
            region.certificate.function,
            Polynomial.from_function(
                lambda x: 1.5 * x[0] ** 2 - x[0] * x[1] + x[1] ** 2, 2
            ),
        )
        # The best level is the smallest value of V where its rate vanishes.
        self.assertGreater(region.level, 2.25)
        self.assertTrue(region.verify())
        rate = -region.certificate.decreasing.polynomial
        lowest = math.inf
        for k in range(720):
            angle = math.pi * k / 720
            c, s = math.cos(angle), math.sin(angle)
            second = math.fsum(
                float(v) * c ** a[0] * s ** a[1]
                for a, v in rate.coefficients.items()
                if sum(a) == 2
            )
            fourth = math.fsum(
                float(v) * c ** a[0] * s ** a[1]
                for a, v in rate.coefficients.items()
                if sum(a) == 4
            )
            if fourth > 0.0:
                square = -second / fourth
                form = 1.5 * c * c - c * s + s * s
                lowest = min(lowest, square * form)
        self.assertLess(float(region.level), lowest)
        self.assertGreater(float(region.excluded), lowest * (1 - 1e-4))
        self.assertTrue(region.contains([1.0, 0.5]))
        self.assertFalse(region.contains([2.0, 0.0]))

    def test_a_region_in_one_dimension(self) -> None:
        """``x' = -x + x^3`` returns from every state between -1 and 1."""
        region = region_of_attraction(
            lambda x: [-x[0] + x[0] ** 3], 1, function=lambda x: x[0] ** 2
        )
        self.assertGreater(region.level, 0.999)
        self.assertLessEqual(region.level, 1)
        with self.assertRaisesRegex(ValueError, "not stable"):
            region_of_attraction(lambda x: [x[0]], 1)
        with self.assertRaisesRegex(ValueError, "equilibrium"):
            find_lyapunov_function(lambda x: [1 - x[0]], 1)


if __name__ == "__main__":
    unittest.main()
