"""Tests for non-normal curve inputs, interval propagation and p-boxes.

Fixture FX-03-TYPEB supplies the stored standard uncertainties of the three
Type B laws for half-width 0.5 (within half a unit of the last stored digit).
The roadmap stores no fixture for the other results, so their expected
numbers are analytic closed forms recomputed here at relative 1e-12 (moments
of linear functionals, the sum and the product of two uniform variables, the
Frechet and Makarov bounds of uniform marginals, a hand-computed range of a
smooth function) or an enumeration of cell pairs written independently of
the library. Seeded simulations are independent checks within a few Monte
Carlo standard errors, never expected values.

References:
    [EQ-MEAS-GUM-040], [EQ-MEAS-GUM-041], [EQ-MEAS-GUM-042],
    [EQ-MEAS-GUM-043], [EQ-MEAS-GUM-044], [EQ-MEAS-GUM-045],
    [REF-JCGM-101-2008].

"""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

from uncertis.distributions import Normal, Triangular, Uniform
from uncertis.foundations import RandomStream
from uncertis.uq import (
    ArcsineLaw,
    Interval,
    PBox,
    check_against_moments,
    frechet_cdf_bounds,
    integral_of_curve,
    interval_abs,
    interval_cos,
    interval_exp,
    interval_log,
    interval_sin,
    interval_sqrt,
    law_moments,
    linear_curve_moments,
    monotone_range,
    monotonicity_violations,
    natural_extension,
    pbox_condense,
    pbox_envelope,
    pbox_from_interval,
    pbox_from_law,
    pbox_from_quantile_bounds,
    pbox_negate,
    pbox_product,
    pbox_sum,
    propagate_functional_laws,
    rectangular_law,
    refine_range,
    student_t_law,
    trapezoid_weights,
    triangular_law,
    uniform_sum_cdf,
)

REL = 1e-12


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal number as stored or printed.

    Returns:
        ``0.5 * 10**(-decimals)``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


def sum_cdf_two_uniforms(x: float) -> float:
    """Return ``P(U1 + U2 <= x)`` for independent uniforms on ``[0, 1]``.

    Args:
        x: Point.

    Returns:
        ``x^2 / 2`` on ``[0, 1]`` and ``1 - (2 - x)^2 / 2`` on ``[1, 2]``.

    References:
        [EQ-MEAS-GUM-044]. The triangular distribution function is evaluated.

    """
    if x <= 0.0:
        return 0.0
    if x >= 2.0:
        return 1.0
    return x * x / 2.0 if x <= 1.0 else 1.0 - (2.0 - x) ** 2 / 2.0


def product_cdf_two_uniforms(s: float) -> float:
    """Return ``P(U1 U2 <= s)`` for independent uniforms on ``[0, 1]``.

    Args:
        s: Point.

    Returns:
        ``s - s ln s`` on ``(0, 1]``.

    References:
        [EQ-MEAS-GUM-044]. The product distribution function is evaluated.

    """
    if s <= 0.0:
        return 0.0
    return 1.0 if s >= 1.0 else s - s * math.log(s)


# ------------------------------------------------------ non-normal inputs


class NonNormalInputTests(unittest.TestCase):
    """Rectangular, triangular, arcsine and Student-t inputs of a curve."""

    def test_fx_03_typeb_laws_reproduce_stored_standard_uncertainties(self) -> None:
        """FX-03-TYPEB: half-width 0.5 gives 0.288675, 0.204124, 0.353553."""
        stored = {"rect": "0.288675", "tri": "0.204124", "arc": "0.353553"}
        sd = {
            "rect": math.sqrt(law_moments(rectangular_law(0.0, 0.5))[1]),
            "tri": math.sqrt(law_moments(triangular_law(0.0, 0.5))[1]),
            "arc": math.sqrt(law_moments(ArcsineLaw(0.0, 0.5))[1]),
        }
        for key, text in stored.items():
            self.assertLessEqual(abs(sd[key] - float(text)), half_unit(text), key)

    def test_law_moments_equal_closed_forms(self) -> None:
        """Variances a^2/3, a^2/6, a^2/2 and s^2 for the scaled t law."""
        a = 1.7
        self.assertAlmostEqual(
            law_moments(rectangular_law(2.0, a))[1] / (a * a / 3.0), 1.0, delta=REL
        )
        self.assertAlmostEqual(
            law_moments(triangular_law(2.0, a))[1] / (a * a / 6.0), 1.0, delta=REL
        )
        self.assertAlmostEqual(
            law_moments(ArcsineLaw(2.0, a))[1] / (a * a / 2.0), 1.0, delta=REL
        )
        mean, var = law_moments(student_t_law(8.0, 2.0, 0.3))
        self.assertAlmostEqual(mean, 2.0, delta=1e-15)
        self.assertAlmostEqual(var / 0.09, 1.0, delta=REL)

    def test_law_without_variance_is_refused(self) -> None:
        """A t law on 2 degrees of freedom has no variance."""
        with self.assertRaises(ValueError):
            student_t_law(2.0, 0.0, 1.0)
        with self.assertRaises(TypeError):
            law_moments(object())

    def test_linear_curve_moments_match_hand_computation(self) -> None:
        """Mean and covariance of y_j = c_j . X recomputed entry by entry."""
        laws = [rectangular_law(1.0, 0.5), triangular_law(2.0, 1.0)]
        rows = [[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]]
        got = linear_curve_moments(rows, laws, offset=[0.5, 0.0, -1.0])
        v = (0.25 / 3.0, 1.0 / 6.0)
        m = (1.0, 2.0)
        for j, row in enumerate(rows):
            off = (0.5, 0.0, -1.0)[j]
            self.assertAlmostEqual(
                got.mean[j], off + row[0] * m[0] + row[1] * m[1], delta=1e-14
            )
            for k, other in enumerate(rows):
                want = row[0] * other[0] * v[0] + row[1] * other[1] * v[1]
                self.assertAlmostEqual(got.covariance[j][k], want, delta=1e-14)

    def test_curve_monte_carlo_matches_closed_form_for_mixed_laws(self) -> None:
        """Four different laws, a curve linear in them: mean and u within 4 se."""
        laws = [
            rectangular_law(1.0, 0.5),
            triangular_law(2.0, 1.0),
            ArcsineLaw(-1.0, 0.8),
            student_t_law(9.0, 0.5, 0.3),
        ]
        grid = (0.0, 0.5, 1.0, 1.5, 2.0)

        def curve(x: list[float] | tuple[float, ...], t: float) -> float:
            """Return ``x0 + x1 t + x2 t^2 + x3 (t - 1)``.

            References:
                [EQ-MEAS-GUM-040]. The linear curve is evaluated.

            """
            return x[0] + x[1] * t + x[2] * t * t + x[3] * (t - 1.0)

        rows = [[1.0, t, t * t, t - 1.0] for t in grid]
        exact = linear_curve_moments(rows, laws)
        run = propagate_functional_laws(curve, laws, grid, 40000, 20261203)
        check = check_against_moments(run, exact)
        self.assertLess(check.max_abs_z_mean, 4.0)
        self.assertLess(check.max_abs_z_u, 4.0)
        self.assertEqual(run.size, 40000)
        self.assertEqual(len(run.draws or ()), 40000)

    def test_integral_of_non_normal_curve_matches_w_s_w(self) -> None:
        """The trapezoid integral of the draws has mean w.m and variance w^T C w."""
        laws = [rectangular_law(1.0, 0.5), triangular_law(2.0, 1.0)]
        grid = (0.0, 0.5, 1.0, 1.5, 2.0)
        rows = [[1.0, t] for t in grid]
        exact = linear_curve_moments(rows, laws)
        w = trapezoid_weights(grid)
        direct_var = math.fsum(
            w[j] * exact.covariance[j][k] * w[k] for j in range(5) for k in range(5)
        )
        lib = integral_of_curve(grid, exact.mean, exact.covariance)
        self.assertAlmostEqual(lib.variance / direct_var, 1.0, delta=REL)
        # closed form of this integral: 2 X0 + 2 X1
        self.assertAlmostEqual(direct_var, 4.0 * (0.25 / 3.0 + 1.0 / 6.0), delta=1e-13)
        run = propagate_functional_laws(
            lambda x, t: x[0] + x[1] * t, laws, grid, 40000, 77
        )
        values = [
            math.fsum(a * b for a, b in zip(w, row, strict=True))
            for row in run.draws or ()
        ]
        n = len(values)
        mean = math.fsum(values) / n
        var = math.fsum((v - mean) ** 2 for v in values) / (n - 1)
        self.assertLess(abs(mean - lib.value) / math.sqrt(var / n), 4.0)
        # standard error of the variance for a distribution with kurtosis k
        kurt = math.fsum((v - mean) ** 4 for v in values) / n / var**2
        se_var = var * math.sqrt((kurt - 1.0) / n)
        self.assertLess(abs(var - direct_var) / se_var, 4.0)

    def test_stream_is_reproducible_and_seed_dependent(self) -> None:
        """The same seed gives identical draws, another seed does not."""
        laws = [rectangular_law(0.0, 1.0)]
        a = propagate_functional_laws(lambda x, t: x[0] * t, laws, (1.0,), 50, 1)
        b = propagate_functional_laws(lambda x, t: x[0] * t, laws, (1.0,), 50, 1)
        c = propagate_functional_laws(lambda x, t: x[0] * t, laws, (1.0,), 50, 2)
        self.assertEqual(a.draws, b.draws)
        self.assertNotEqual(a.draws, c.draws)

    def test_invalid_inputs_are_refused(self) -> None:
        """Too few draws, an empty grid and a non-finite curve are refused."""
        laws = [rectangular_law(0.0, 1.0)]
        with self.assertRaises(ValueError):
            propagate_functional_laws(lambda x, t: x[0], laws, (0.0,), 1, 0)
        with self.assertRaises(ValueError):
            propagate_functional_laws(lambda x, t: x[0], laws, (), 10, 0)
        with self.assertRaises(ValueError):
            propagate_functional_laws(lambda x, t: math.nan, laws, (0.0,), 10, 0)
        with self.assertRaises(ValueError):
            linear_curve_moments([[1.0, 2.0]], laws)


# ------------------------------------------------------- interval tools


class IntervalArithmeticTests(unittest.TestCase):
    """Outward rounding and the inclusion property."""

    def test_point_operations_enclose_the_exact_rational_result(self) -> None:
        """Fractions of the float inputs lie inside the computed interval."""
        x, y = 0.1, 0.2
        fx, fy = Fraction(x), Fraction(y)
        ix, iy = Interval(x, x), Interval(y, y)
        for got, exact in (
            (ix + iy, fx + fy),
            (ix - iy, fx - fy),
            (ix * iy, fx * fy),
            (ix / iy, fx / fy),
            (ix**3, fx**3),
        ):
            self.assertLessEqual(Fraction(got.lo), exact)
            self.assertGreaterEqual(Fraction(got.hi), exact)
            self.assertLess(got.width, 1e-15)

    def test_mixed_float_operands_and_reflected_operators(self) -> None:
        """Numbers are promoted to point intervals on either side."""
        v = Interval(1.0, 2.0)
        self.assertTrue((2.0 * v).contains(4.0))
        self.assertTrue((1.0 - v).contains(-1.0))
        self.assertTrue((1.0 / v).contains(0.5))
        self.assertTrue((3 + v).contains(5.0))
        self.assertTrue((-v).contains(-1.5))

    def test_powers_and_division_rules(self) -> None:
        """An even power across zero starts at 0; a divisor with 0 is refused."""
        v = Interval(-2.0, 3.0)
        sq = v**2
        self.assertEqual(sq.lo, 0.0)
        self.assertGreaterEqual(sq.hi, 9.0)
        cube = v**3
        self.assertLessEqual(cube.lo, -8.0)
        self.assertGreaterEqual(cube.hi, 27.0)
        self.assertEqual((v**0), Interval(1.0, 1.0))
        with self.assertRaises(ValueError):
            Interval(1.0, 2.0) / v
        with self.assertRaises(ValueError):
            v**-2
        with self.assertRaises(TypeError):
            v**0.5  # type: ignore[operator]
        inv = Interval(2.0, 4.0) ** -2
        self.assertLessEqual(inv.lo, 1.0 / 16.0)
        self.assertGreaterEqual(inv.hi, 0.25)

    def test_elementary_functions_enclose_dense_samples(self) -> None:
        """sin, cos, exp, log, sqrt, abs contain every sampled value."""
        cases = (
            (interval_sin, math.sin, (0.0, 4.0)),
            (interval_sin, math.sin, (-1.0, 0.5)),
            (interval_sin, math.sin, (2.0, 8.0)),
            (interval_cos, math.cos, (0.5, 3.5)),
            (interval_cos, math.cos, (-0.3, 0.2)),
            (interval_exp, math.exp, (-2.0, 1.5)),
            (interval_log, math.log, (0.2, 9.0)),
            (interval_sqrt, math.sqrt, (0.0, 7.0)),
            (interval_abs, abs, (-3.0, 2.0)),
        )
        for fi, f, (lo, hi) in cases:
            out = fi(Interval(lo, hi))
            for i in range(2001):
                x = lo + (hi - lo) * i / 2000
                self.assertTrue(out.contains(f(x)), (fi.__name__, x))

    def test_sine_extremum_is_captured_and_wide_input_gives_unit_range(self) -> None:
        """The interior maximum of sin on [0, 4] is 1; a long input gives [-1, 1]."""
        out = interval_sin(Interval(0.0, 4.0))
        self.assertGreaterEqual(out.hi, 1.0 - 1e-15)
        self.assertLessEqual(out.hi, 1.0)
        self.assertLessEqual(out.lo, math.sin(4.0))
        self.assertEqual(interval_cos(Interval(0.0, 7.0)), Interval(-1.0, 1.0))
        # the maximum of cos at 0 lies inside [-0.3, 0.2]
        self.assertEqual(interval_cos(Interval(-0.3, 0.2)).hi, 1.0)

    def test_domain_errors(self) -> None:
        """Log of a non-positive and sqrt of a negative interval are refused."""
        with self.assertRaises(ValueError):
            interval_log(Interval(0.0, 1.0))
        with self.assertRaises(ValueError):
            interval_sqrt(Interval(-1.0, 1.0))
        with self.assertRaises(TypeError):
            interval_abs("x")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Interval(2.0, 1.0)


class IntervalPropagationTests(unittest.TestCase):
    """Natural extension, exact monotone range and branch-and-bound refinement."""

    @staticmethod
    def _g(b: list[Interval] | tuple[Interval, ...]) -> Interval:
        """Return ``y x (1 - x) + sin y`` for ``x = b[0]``, ``y = b[1]``.

        References:
            [EQ-MEAS-GUM-041]. The test function is evaluated.

        """
        x, y = b[0], b[1]
        return y * x * (1.0 - x) + interval_sin(y)

    def test_natural_extension_encloses_dense_sampling(self) -> None:
        """Every sampled value of a rational function lies in the enclosure."""

        def f(b: list[Interval] | tuple[Interval, ...]) -> Interval:
            """Return ``x y - x / (y + 3) + (x - y)^2``.

            References:
                [EQ-MEAS-GUM-041]. The test function is evaluated.

            """
            x, y = b[0], b[1]
            return x * y - x / (y + 3.0) + (x - y) ** 2

        enc = natural_extension(f, [(-1.0, 2.0), (0.0, 1.5)])
        self.assertEqual(enc.method, "natural")
        lo = hi = None
        for i in range(61):
            for j in range(61):
                x = -1.0 + 3.0 * i / 60
                y = 1.5 * j / 60
                v = x * y - x / (y + 3.0) + (x - y) ** 2
                lo = v if lo is None else min(lo, v)
                hi = v if hi is None else max(hi, v)
                self.assertGreaterEqual(v, enc.lower)
                self.assertLessEqual(v, enc.upper)
        assert lo is not None and hi is not None
        self.assertLess(enc.lower, lo)
        self.assertGreater(enc.upper, hi)

    def test_monotone_range_is_exact_at_two_corners(self) -> None:
        """F = x exp(-y) + 3 z: range [e^-1 - 3, 5] on the box, two evaluations."""

        def f(p: list[float] | tuple[float, ...]) -> float:
            """Return ``x exp(-y) + 3 z``.

            References:
                [EQ-MEAS-GUM-042]. The test function is evaluated.

            """
            return p[0] * math.exp(-p[1]) + 3.0 * p[2]

        box = [(1.0, 2.0), (0.0, 1.0), (-1.0, 1.0)]
        enc = monotone_range(f, box, [1, -1, 1])
        self.assertAlmostEqual(enc.lower / (math.exp(-1.0) - 3.0), 1.0, delta=REL)
        self.assertAlmostEqual(enc.upper / 5.0, 1.0, delta=REL)
        self.assertEqual(enc.evaluations, 2)
        self.assertEqual(monotonicity_violations(f, box, [1, -1, 1]), ())
        for i in range(21):
            for j in range(21):
                for k in range(21):
                    v = f([1.0 + i / 20, j / 20, -1.0 + k / 10])
                    self.assertGreaterEqual(v, enc.lower - 1e-15)
                    self.assertLessEqual(v, enc.upper + 1e-15)

    def test_monotonicity_search_finds_a_wrong_claim(self) -> None:
        """(x - 0.5)^2 is not increasing on [0, 1]; y is not claimed."""

        def f(p: list[float] | tuple[float, ...]) -> float:
            """Return ``(x - 0.5)^2 + y``.

            References:
                [EQ-MEAS-GUM-042]. The test function is evaluated.

            """
            return (p[0] - 0.5) ** 2 + p[1]

        found = monotonicity_violations(f, [(0.0, 1.0), (0.0, 1.0)], [1, 0])
        self.assertEqual(found, (0,))
        self.assertEqual(
            monotonicity_violations(f, [(0.5, 1.0), (0.0, 1.0)], [1, 1]), ()
        )
        with self.assertRaises(ValueError):
            monotone_range(f, [(0.0, 1.0), (0.0, 1.0)], [1])
        with self.assertRaises(ValueError):
            monotone_range(f, [(0.0, 1.0), (0.0, 1.0)], [1, 2])

    def test_refinement_removes_the_dependency_overestimate(self) -> None:
        """X - x^2 on [0, 1]: natural [-1, 1]; refined to [0, 0.25] within 1e-6."""

        def f(b: list[Interval] | tuple[Interval, ...]) -> Interval:
            """Return ``x - x * x`` written with two occurrences of ``x``.

            References:
                [EQ-MEAS-GUM-042]. The test function is evaluated.

            """
            return b[0] - b[0] * b[0]

        natural = natural_extension(f, [(0.0, 1.0)])
        self.assertLessEqual(natural.lower, -1.0)
        self.assertGreaterEqual(natural.upper, 1.0)
        refined = refine_range(f, [(0.0, 1.0)], tolerance=1e-6)
        self.assertTrue(refined.converged)
        self.assertLessEqual(refined.lower, 0.0)
        self.assertGreaterEqual(refined.upper, 0.25)
        self.assertGreater(refined.lower, -2e-6)
        self.assertLess(refined.upper, 0.25 + 2e-6)
        assert refined.inner_upper is not None and refined.inner_lower is not None
        self.assertLessEqual(refined.inner_upper, 0.25)
        self.assertGreaterEqual(refined.inner_lower, 0.0 - 1e-12)

    def test_refinement_range_equals_closed_form_in_two_variables(self) -> None:
        """Y x (1-x) + sin y on [0,1] x [0,2] has range [0, y* / 4 + sin y*]."""
        y_star = math.acos(-0.25)
        true_max = 0.25 * y_star + math.sqrt(1.0 - 0.0625)
        tol = 1e-3
        enc = refine_range(
            self._g, [(0.0, 1.0), (0.0, 2.0)], tolerance=tol, max_evaluations=100000
        )
        self.assertTrue(enc.converged)
        self.assertLessEqual(enc.lower, 0.0)
        self.assertGreaterEqual(enc.upper, true_max)
        self.assertLess(enc.lower, 0.0 + 2 * tol)
        self.assertLess(enc.upper - true_max, 2 * tol)
        natural = natural_extension(self._g, [(0.0, 1.0), (0.0, 2.0)])
        self.assertLess(enc.width, natural.width)

    def test_enclosure_stays_valid_when_the_budget_is_small(self) -> None:
        """An early stop is flagged and the enclosure still holds dense samples."""
        enc = refine_range(
            self._g, [(0.0, 1.0), (0.0, 2.0)], tolerance=1e-9, max_evaluations=60
        )
        self.assertFalse(enc.converged)
        for i in range(81):
            for j in range(81):
                x, y = i / 80, 2.0 * j / 80
                v = y * x * (1.0 - x) + math.sin(y)
                self.assertGreaterEqual(v, enc.lower)
                self.assertLessEqual(v, enc.upper)

    def test_invalid_refinement_arguments(self) -> None:
        """A negative tolerance and a tiny budget are refused."""
        with self.assertRaises(ValueError):
            refine_range(self._g, [(0.0, 1.0), (0.0, 1.0)], tolerance=-1.0)
        with self.assertRaises(ValueError):
            refine_range(self._g, [(0.0, 1.0), (0.0, 1.0)], max_evaluations=2)
        with self.assertRaises(ValueError):
            natural_extension(self._g, [])


# ------------------------------------------------------------- p-boxes


class PBoxConstructionTests(unittest.TestCase):
    """Cells, validity and condensing."""

    def test_precise_uniform_bounds_are_the_floor_counts(self) -> None:
        """F bounds of U(0,1) with n cells are floor(n x)/n and (floor(n x)+1)/n."""
        n = 40
        box = pbox_from_law(Uniform(0.0, 1.0), n)
        for x in (0.013, 0.2512, 0.5, 0.7777, 0.999):
            lo, up = box.cdf_bounds(x)
            self.assertAlmostEqual(lo, math.floor(n * x) / n, delta=1e-15)
            self.assertAlmostEqual(up, (math.floor(n * x) + 1) / n, delta=1e-15)
            self.assertLessEqual(lo, x)
            self.assertGreaterEqual(up, x)
        self.assertEqual(box.cdf_bounds(-0.5), (0.0, 0.0))
        self.assertEqual(box.cdf_bounds(1.5), (1.0, 1.0))

    def test_interval_pbox_and_dirac_like_cases(self) -> None:
        """A bounds-only input has all cells equal to the interval."""
        box = pbox_from_interval(2.0, 5.0, 8)
        self.assertEqual(box.cdf_bounds(1.9), (0.0, 0.0))
        self.assertEqual(box.cdf_bounds(2.0), (0.0, 1.0))
        self.assertEqual(box.cdf_bounds(4.9), (0.0, 1.0))
        self.assertEqual(box.cdf_bounds(5.0), (1.0, 1.0))
        self.assertEqual(box.mean_bounds(), (2.0, 5.0))
        self.assertEqual(box.quantile_bounds(0.5), (2.0, 5.0))

    def test_envelope_of_a_family_contains_each_member(self) -> None:
        """Shifted uniforms: every member's CDF lies between the bounds."""
        family = [Uniform(a, a + 1.0) for a in (0.0, 0.25, 0.5)]
        n = 60
        box = pbox_envelope(family, n)
        for x in [i / 40 for i in range(-4, 66)]:
            lo, up = box.cdf_bounds(x)
            for law in family:
                self.assertLessEqual(lo, law.cdf(x) + 1e-12)
                self.assertGreaterEqual(up, law.cdf(x) - 1e-12)

    def test_quantile_bounds_contain_the_quantile(self) -> None:
        """The interval holds the exact quantile of a precise law."""
        law = Uniform(0.0, 1.0)
        box = pbox_from_law(law, 25)
        for p in (0.0, 0.1, 0.3, 0.5, 0.77, 1.0):
            lo, hi = box.quantile_bounds(p)
            self.assertLessEqual(lo, law.quantile(p) + 1e-15)
            self.assertGreaterEqual(hi, law.quantile(p) - 1e-15)
        with self.assertRaises(ValueError):
            box.quantile_bounds(1.5)

    def test_condense_is_outward_and_keeps_the_count(self) -> None:
        """Condensing 120 cells to 30 widens the bounds and never narrows them."""
        fine = pbox_from_law(Uniform(0.0, 1.0), 120)
        coarse = pbox_condense(fine, 30)
        self.assertEqual(coarse.n, 30)
        for x in [i / 77 for i in range(78)]:
            f_lo, f_up = fine.cdf_bounds(x)
            c_lo, c_up = coarse.cdf_bounds(x)
            self.assertLessEqual(c_lo, f_lo + 1e-15)
            self.assertGreaterEqual(c_up, f_up - 1e-15)
        with self.assertRaises(ValueError):
            pbox_condense(fine, 121)

    def test_negation_swaps_and_reverses(self) -> None:
        """-X of a uniform p-box has the bounds of 1 - F reflected."""
        box = pbox_from_law(Uniform(0.0, 1.0), 20)
        neg = pbox_negate(box)
        self.assertEqual(neg.lower[0], -box.upper[-1])
        self.assertEqual(neg.upper[-1], -box.lower[0])
        self.assertEqual(pbox_negate(neg), box)

    def test_invalid_cells_are_refused(self) -> None:
        """Unsorted, mismatched or crossed cells and a bad count are refused."""
        with self.assertRaises(ValueError):
            PBox((1.0, 0.0), (2.0, 3.0))
        with self.assertRaises(ValueError):
            PBox((0.0,), (1.0, 2.0))
        with self.assertRaises(ValueError):
            PBox((2.0,), (1.0,))
        with self.assertRaises(ValueError):
            pbox_from_quantile_bounds(lambda p: -p, lambda p: -p, 4)
        with self.assertRaises(ValueError):
            pbox_from_law(Uniform(0.0, 1.0), 0)
        with self.assertRaises(ValueError):
            pbox_envelope([], 4)


class PBoxIndependenceTests(unittest.TestCase):
    """Sum and product of independent inputs."""

    def test_sum_of_two_uniforms_equals_the_discrete_triangular_counts(self) -> None:
        """At s = (k + 1/2)/n the bounds are (k-1)k/2n^2 and (k+1)(k+2)/2n^2."""
        n = 50
        u = pbox_from_law(Uniform(0.0, 1.0), n)
        total = pbox_sum(u, u)
        self.assertEqual(total.n, n * n)
        for k in range(2, n):
            s = (k + 0.5) / n
            lo, up = total.cdf_bounds(s)
            self.assertAlmostEqual(lo, (k - 1) * k / 2.0 / n**2, delta=1e-13)
            self.assertAlmostEqual(up, (k + 1) * (k + 2) / 2.0 / n**2, delta=1e-13)

    def test_sum_of_two_uniforms_encloses_the_exact_law_with_a_1_over_n_gap(
        self,
    ) -> None:
        """Exact F (two formulas) lies inside; the gap shrinks like 1/n."""
        gaps = {}
        for n in (25, 100):
            u = pbox_from_law(Uniform(0.0, 1.0), n)
            total = pbox_sum(u, u, cells=n * n // 4)
            worst = 0.0
            for i in range(0, 201):
                s = 2.0 * i / 200
                lo, up = total.cdf_bounds(s)
                exact = sum_cdf_two_uniforms(s)
                library = uniform_sum_cdf((0.5, 0.5), s - 1.0)
                self.assertAlmostEqual(exact, library, delta=1e-12)
                self.assertLessEqual(lo, exact + 1e-12)
                self.assertGreaterEqual(up, exact - 1e-12)
                worst = max(worst, up - lo)
            gaps[n] = worst
        self.assertLess(gaps[100], gaps[25] / 3.0)
        self.assertLess(gaps[100], 0.05)

    def test_sum_means_add_and_contain_the_true_mean(self) -> None:
        """Mean bounds are additive: (n-1)/n and (n+1)/n around the true mean 1."""
        n = 40
        u = pbox_from_law(Uniform(0.0, 1.0), n)
        lo, hi = pbox_sum(u, u, cells=n).mean_bounds()
        self.assertLessEqual(lo, 1.0)
        self.assertGreaterEqual(hi, 1.0)
        exact_lo, exact_hi = pbox_sum(u, u).mean_bounds()
        self.assertAlmostEqual(exact_lo, (n - 1) / n, delta=1e-13)
        self.assertAlmostEqual(exact_hi, (n + 1) / n, delta=1e-13)

    def test_product_equals_brute_force_pairs_and_contains_the_exact_law(self) -> None:
        """Pairwise enumeration of cell pairs, then s - s ln s inside the bounds."""
        n = 30
        u = pbox_from_law(Uniform(0.0, 1.0), n)
        prod = pbox_product(u, u)
        for s in (0.0213, 0.1017, 0.3011, 0.5009, 0.8003, 0.9511):
            lower_count = upper_count = 0
            for i in range(n):
                for j in range(n):
                    if (i + 1) * (j + 1) / n**2 <= s:
                        lower_count += 1
                    if i * j / n**2 <= s:
                        upper_count += 1
            lo, up = prod.cdf_bounds(s)
            self.assertAlmostEqual(lo, lower_count / n**2, delta=1e-12)
            self.assertAlmostEqual(up, upper_count / n**2, delta=1e-12)
            exact = product_cdf_two_uniforms(s)
            self.assertLessEqual(lo, exact + 1e-12)
            self.assertGreaterEqual(up, exact - 1e-12)

    def test_interval_inputs_give_the_interval_result(self) -> None:
        """[1,2] + [3,5] is [4,7]; [1,2] x [3,5] is [3,10]; every cell the same."""
        a = pbox_from_interval(1.0, 2.0, 5)
        b = pbox_from_interval(3.0, 5.0, 4)
        s = pbox_sum(a, b)
        self.assertEqual(s.n, 20)
        self.assertEqual(s.cdf_bounds(3.9), (0.0, 0.0))
        self.assertEqual(s.cdf_bounds(4.0), (0.0, 1.0))
        self.assertEqual(s.cdf_bounds(7.0), (1.0, 1.0))
        p = pbox_product(a, b)
        self.assertEqual((p.lower[0], p.upper[-1]), (3.0, 10.0))
        mixed = pbox_product(pbox_from_interval(-2.0, 3.0, 3), b)
        self.assertEqual((mixed.lower[0], mixed.upper[-1]), (-10.0, 15.0))

    def test_unbounded_sum_keeps_infinite_ends_and_product_refuses_them(self) -> None:
        """Normal p-boxes have infinite outer cells; sums work, products refuse."""
        a = pbox_envelope([Normal(-0.3, 1.0), Normal(0.3, 1.0)], 40)
        total = pbox_sum(a, a, cells=100)
        lo, up = total.cdf_bounds(0.0)
        self.assertLessEqual(lo, 0.5)
        self.assertGreaterEqual(up, 0.5)
        self.assertEqual(total.mean_bounds(), (-math.inf, math.inf))
        with self.assertRaises(ValueError):
            pbox_product(a, a)

    def test_pair_limit_is_enforced(self) -> None:
        """More than a million pairs asks the caller to condense first."""
        big = pbox_from_law(Uniform(0.0, 1.0), 1100)
        with self.assertRaises(ValueError):
            pbox_sum(big, big)
        with self.assertRaises(ValueError):
            pbox_sum(big, pbox_from_law(Uniform(0.0, 1.0), 10), cells=0)

    def test_sum_bounds_hold_in_a_seeded_simulation_of_family_members(self) -> None:
        """Parameters in a family: simulated sums stay inside the bounds."""
        xs = [Uniform(a, a + 1.0) for a in (0.0, 0.25, 0.5)]
        ys = [Normal(m, 1.0) for m in (-0.3, 0.0, 0.3)]
        bx = pbox_envelope(xs, 60)
        by = pbox_envelope(ys, 60)
        total = pbox_sum(bx, by, cells=600)
        points = [-1.5, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
        stream = RandomStream(20261203)
        n_draws = 20000
        for ix, lx in enumerate(xs):
            for iy, ly in enumerate(ys):
                dx = lx.sample(n_draws, seed=stream.child("x", ix, iy))
                dy = ly.sample(n_draws, seed=stream.child("y", ix, iy))
                sums = sorted(a + b for a, b in zip(dx, dy, strict=True))
                for s in points:
                    freq = sum(1 for v in sums if v <= s) / n_draws
                    lo, up = total.cdf_bounds(s)
                    mcse = math.sqrt(max(freq * (1.0 - freq), 1e-4) / n_draws)
                    self.assertGreaterEqual(freq, lo - 4.0 * mcse, (ix, iy, s))
                    self.assertLessEqual(freq, up + 4.0 * mcse, (ix, iy, s))

    def test_product_bounds_hold_in_a_seeded_simulation_of_family_members(self) -> None:
        """Positive inputs with unknown shifts: simulated products stay inside."""
        xs = [Uniform(1.0, 2.0), Uniform(1.2, 2.2)]
        ys = [Triangular(0.5, 1.0, 1.5), Triangular(0.7, 1.1, 1.7)]
        bx = pbox_envelope(xs, 50)
        by = pbox_envelope(ys, 50)
        prod = pbox_product(bx, by, cells=500)
        points = [0.6, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
        stream = RandomStream(4242)
        n_draws = 20000
        for ix, lx in enumerate(xs):
            for iy, ly in enumerate(ys):
                dx = lx.sample(n_draws, seed=stream.child("x", ix, iy))
                dy = ly.sample(n_draws, seed=stream.child("y", ix, iy))
                products = [a * b for a, b in zip(dx, dy, strict=True)]
                for s in points:
                    freq = sum(1 for v in products if v <= s) / n_draws
                    lo, up = prod.cdf_bounds(s)
                    mcse = math.sqrt(max(freq * (1.0 - freq), 1e-4) / n_draws)
                    self.assertGreaterEqual(freq, lo - 4.0 * mcse, (ix, iy, s))
                    self.assertLessEqual(freq, up + 4.0 * mcse, (ix, iy, s))


class FrechetBoundTests(unittest.TestCase):
    """Bounds that hold for any dependence."""

    def test_sum_of_uniforms_follows_the_makarov_closed_form(self) -> None:
        """Exact bounds max(0, s-1) and min(1, s), within 3/n of the cells."""
        n = 60
        u = pbox_from_law(Uniform(0.0, 1.0), n)
        grid = [i / 20 for i in range(0, 41)]
        table = frechet_cdf_bounds(u, u, grid, operation="sum")
        for s, lo, up in zip(table.points, table.lower, table.upper, strict=True):
            exact_lo = max(0.0, s - 1.0)
            exact_up = min(1.0, s)
            self.assertLessEqual(lo, exact_lo + 1e-12)
            self.assertGreaterEqual(up, exact_up - 1e-12)
            self.assertLess(exact_lo - lo, 3.0 / n)
            self.assertLess(up - exact_up, 3.0 / n)

    def test_sum_bounds_enclose_three_couplings_and_the_independent_bounds(
        self,
    ) -> None:
        """Comonotone 2X, countermonotone 1, independent triangular, all inside."""
        n = 80
        u = pbox_from_law(Uniform(0.0, 1.0), n)
        indep = pbox_sum(u, u, cells=n * 8)
        grid = [i / 25 for i in range(0, 51)]
        table = frechet_cdf_bounds(u, u, grid, operation="sum")
        for s, lo, up in zip(table.points, table.lower, table.upper, strict=True):
            coupled = {
                "comonotone": min(1.0, s / 2.0),
                "countermonotone": 1.0 if s >= 1.0 else 0.0,
                "independent": sum_cdf_two_uniforms(s),
            }
            for name, value in coupled.items():
                self.assertLessEqual(lo, value + 1e-12, (name, s))
                self.assertGreaterEqual(up, value - 1e-12, (name, s))
            i_lo, i_up = indep.cdf_bounds(s)
            self.assertLessEqual(lo, i_lo + 1e-12, s)
            self.assertGreaterEqual(up, i_up - 1e-12, s)

    def test_product_bounds_enclose_three_couplings_and_the_independent_bounds(
        self,
    ) -> None:
        """X^2, X(1-X) and the independent s - s ln s are all inside."""
        n = 80
        u = pbox_from_law(Uniform(0.0, 1.0), n)
        indep = pbox_product(u, u, cells=n * 8)
        grid = [0.0, 0.01, 0.05, 0.1, 0.2, 0.25, 0.3, 0.5, 0.75, 1.0, 1.2]
        table = frechet_cdf_bounds(u, u, grid, operation="product")
        for s, lo, up in zip(table.points, table.lower, table.upper, strict=True):
            counter = 1.0 if s >= 0.25 else 1.0 - math.sqrt(1.0 - 4.0 * s)
            coupled = {
                "comonotone": 1.0 if s >= 1.0 else math.sqrt(s),
                "countermonotone": counter,
                "independent": product_cdf_two_uniforms(s),
            }
            for name, value in coupled.items():
                self.assertLessEqual(lo, value + 1e-12, (name, s))
                self.assertGreaterEqual(up, value - 1e-12, (name, s))
            i_lo, i_up = indep.cdf_bounds(s)
            self.assertLessEqual(lo, i_lo + 1e-12, s)
            self.assertGreaterEqual(up, i_up - 1e-12, s)
        self.assertEqual(
            frechet_cdf_bounds(u, u, [-1.0], operation="product").upper, (0.0,)
        )

    def test_vacuous_intervals_give_vacuous_but_ordered_bounds(self) -> None:
        """Two intervals: sum below 0 is impossible, at 2 it is certain."""
        a = pbox_from_interval(0.0, 1.0, 6)
        table = frechet_cdf_bounds(a, a, [-0.5, 0.0, 1.0, 1.99, 2.0], operation="sum")
        self.assertEqual(table.lower, (0.0, 0.0, 0.0, 0.0, 1.0))
        self.assertEqual(table.upper, (0.0, 1.0, 1.0, 1.0, 1.0))

    def test_simulated_dependence_stays_inside_the_sum_bounds(self) -> None:
        """A seeded Gaussian copula with correlation -0.9 and +0.9, normal marginals."""
        n = 50
        law = Normal(0.0, 1.0)
        box = pbox_from_law(law, n)
        points = [-2.0, -1.0, 0.0, 1.0, 2.0]
        table = frechet_cdf_bounds(box, box, points, operation="sum")
        stream = RandomStream(99)
        n_draws = 20000
        for idx, rho in enumerate((-0.9, 0.9)):
            z1 = Normal(0.0, 1.0).sample(n_draws, seed=stream.child("a", idx))
            z2 = Normal(0.0, 1.0).sample(n_draws, seed=stream.child("b", idx))
            root = math.sqrt(1.0 - rho * rho)
            sums = [a + (rho * a + root * b) for a, b in zip(z1, z2, strict=True)]
            for s, lo, up in zip(table.points, table.lower, table.upper, strict=True):
                freq = sum(1 for v in sums if v <= s) / n_draws
                mcse = math.sqrt(max(freq * (1.0 - freq), 1e-4) / n_draws)
                self.assertGreaterEqual(freq, lo - 4.0 * mcse, (rho, s))
                self.assertLessEqual(freq, up + 4.0 * mcse, (rho, s))

    def test_invalid_requests_are_refused(self) -> None:
        """Unknown operation and negative product operands raise."""
        u = pbox_from_law(Uniform(0.0, 1.0), 10)
        neg = pbox_from_law(Uniform(-1.0, 1.0), 10)
        with self.assertRaises(ValueError):
            frechet_cdf_bounds(u, u, [0.5], operation="difference")
        with self.assertRaises(ValueError):
            frechet_cdf_bounds(neg, u, [0.5], operation="product")


if __name__ == "__main__":
    unittest.main()
