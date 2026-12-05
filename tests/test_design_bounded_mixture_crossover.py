"""Tests for bounded mixtures, composite-order Graeco-Latin squares and crossover.

The roadmap names no stored fixture for these tools, so no test name carries
an ``FX-`` identifier. Every expected number is recomputed here by a route
independent of the code under test:

* the pseudo-component transformation is recomputed in rational arithmetic,
  and the coefficient map of the linear model is compared with its closed form
  ``(delta_ik - L_k) / (1 - L)`` (derived here by expanding the model); the
  map of every model is checked by exact evaluation at points that are not on
  the lattice used to build it, and the fit in pseudo-components is compared
  with an exact rational least-squares solve in the original components;
* the extreme vertices are compared with a brute-force enumeration that is
  written again in this file (every choice of ``q - 1`` active constraints,
  solved by exact elimination), and with hand-counted regions;
* the Graeco-Latin squares are checked by counting every (Latin, Greek)
  symbol pair with ``collections.Counter``;
* the crossover identity is compared with the exact rational least-squares
  fit of :func:`uncertis.measurement.design.analyze_crossover_carryover` and with a
  dense generalized least-squares solve ``(X' V^-1 X)^-1 X' V^-1 y`` built from the
  fitted variance components; the subject-mean spread of a Williams design with
  carryover is ``2 / t`` by hand; the type I error is a seeded simulation judged against
  its Monte Carlo standard error, never an expected value.

References:
    [EQ-MEAS-DOE-060], [EQ-MEAS-DOE-061], [EQ-MEAS-DOE-062],
    [EQ-MEAS-DOE-063], [EQ-MEAS-DOE-064].

"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from collections import Counter
from fractions import Fraction

from uncertis.measurement.design import (
    CrossoverDesign,
    analyze_crossover_carryover,
    analyze_crossover_random_subjects,
    bounded_mixture_candidates,
    compare_with_fixed_subject_ls,
    count_graeco_latin_pairs,
    enumerate_vertices_bruteforce,
    extreme_vertices,
    fit_scheffe_bounded,
    from_pseudo_components,
    graeco_latin_direct_product,
    graeco_latin_pair,
    graeco_latin_square,
    prime_power_factors,
    pseudo_coefficient_map,
    subject_mean_spread,
    to_pseudo_components,
    williams_design,
)
from uncertis.numerics.linalg import inverse_spd, matmul, transpose
from uncertis.stats.inference.testing.sampling_distributions import (
    student_t_two_sided_p,
)

# ----------------------------------------------------------------- helpers


def frac(x: float | int | str) -> Fraction:
    """Return the exact value of a decimal written as a float or string.

    Args:
        x: A number.

    Returns:
        ``Fraction(str(x))``, so ``0.1`` is one tenth.

    References:
        [EQ-MEAS-DOE-060]. No mathematical equation is evaluated.

    """
    return Fraction(str(x))


def exact_terms(point: list[Fraction], model: str) -> list[Fraction]:
    """Evaluate a Scheffe model in exact arithmetic, written again here.

    Args:
        point: Exact proportions.
        model: Model name.

    Returns:
        The terms in the order x_i, x_i x_j, x_i x_j x_k, x_i x_j (x_i - x_j).

    References:
        [EQ-MEAS-DOE-009], [EQ-MEAS-DOE-061].

    """
    q = len(point)
    out = list(point)
    pairs = [(i, j) for i in range(q) for j in range(i + 1, q)]
    if model in ("quadratic", "special_cubic", "cubic"):
        out += [point[i] * point[j] for i, j in pairs]
    if model == "special_cubic":
        out += [
            point[i] * point[j] * point[k]
            for i in range(q)
            for j in range(i + 1, q)
            for k in range(j + 1, q)
        ]
    if model == "cubic":
        out += [point[i] * point[j] * (point[i] - point[j]) for i, j in pairs]
    return out


def solve_exact(a: list[list[Fraction]], b: list[Fraction]) -> list[Fraction]:
    """Solve a square rational system by Gauss-Jordan elimination.

    Args:
        a: Square matrix.
        b: Right-hand side.

    Returns:
        The exact solution.

    References:
        [EQ-MEAS-DOE-061]. No mathematical equation is evaluated beyond the
        elimination.

    """
    n = len(a)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        piv = next(r for r in range(c, n) if m[r][c] != 0)
        m[c], m[piv] = m[piv], m[c]
        m[c] = [v / m[c][c] for v in m[c]]
        for r in range(n):
            if r != c and m[r][c] != 0:
                f = m[r][c]
                m[r] = [x - f * y for x, y in zip(m[r], m[c], strict=True)]
    return [m[i][n] for i in range(n)]


def brute_vertices(lo: list[Fraction], hi: list[Fraction]) -> set[tuple[Fraction, ...]]:
    """Enumerate vertices again: choose q - 1 active constraints and solve.

    Args:
        lo: Lower bounds.
        hi: Upper bounds.

    Returns:
        The feasible solutions.

    References:
        [EQ-MEAS-DOE-062].

    """
    q = len(lo)
    cons = [(i, s) for i in range(q) for s in (0, 1)]
    out: set[tuple[Fraction, ...]] = set()
    for chosen in itertools.combinations(cons, q - 1):
        a = [[Fraction(int(c == i)) for c in range(q)] for i, _ in chosen]
        a.append([Fraction(1)] * q)
        b = [hi[i] if s else lo[i] for i, s in chosen] + [Fraction(1)]
        try:
            x = solve_exact(a, b)
        except StopIteration:
            continue
        if all(lo[i] <= x[i] <= hi[i] for i in range(q)):
            out.add(tuple(x))
    return out


class TestPseudoComponents(unittest.TestCase):
    """Transformation, inverse and exact coefficient map."""

    lower = (0.1, 0.2, 0.15)

    def test_round_trip_and_rational_recomputation(self) -> None:
        """EQ-MEAS-DOE-060: x' = (x - L)/(1 - L) and its inverse."""
        rng = random.Random(11)
        rows = []
        for _ in range(20):
            w = [rng.random() for _ in range(3)]
            s = sum(w)
            span = 1 - sum(frac(v) for v in self.lower)
            rows.append(
                [
                    float(frac(v) + span * Fraction(x / s))
                    for v, x in zip(self.lower, w, strict=True)
                ]
            )
        pseudo = to_pseudo_components(rows, self.lower)
        for row, p in zip(rows, pseudo, strict=True):
            self.assertAlmostEqual(sum(p), 1.0, places=14)
            self.assertGreaterEqual(min(p), 0.0)
            span = 1 - sum(frac(v) for v in self.lower)
            for xi, li, pi in zip(row, self.lower, p, strict=True):
                expected = (Fraction(xi) - frac(li)) / span
                self.assertLess(abs(float(expected) - pi), 1e-12 * max(1.0, abs(pi)))
        back = from_pseudo_components(pseudo, self.lower)
        for row, b in zip(rows, back, strict=True):
            for u, v in zip(row, b, strict=True):
                self.assertLess(abs(u - v), 1e-14)

    def test_row_below_a_bound_is_refused(self) -> None:
        """EQ-MEAS-DOE-060: a row below a lower bound or bounds summing to 1."""
        with self.assertRaises(ValueError):
            to_pseudo_components([[0.05, 0.5, 0.45]], self.lower)
        with self.assertRaises(ValueError):
            to_pseudo_components([[0.5, 0.5]], [0.5, 0.5])

    def test_linear_map_equals_closed_form(self) -> None:
        """EQ-MEAS-DOE-061: M[i][k] = (delta_ik - L_k) / (1 - L), expanded by hand."""
        for lower in ([0.1, 0.2], [0.1, 0.2, 0.15], [0.05, 0.1, 0.2, 0.25]):
            cmap = pseudo_coefficient_map(lower, "linear")
            bounds = [frac(v) for v in lower]
            span = 1 - sum(bounds)
            for i in range(len(lower)):
                for k in range(len(lower)):
                    expected = (Fraction(int(i == k)) - bounds[k]) / span
                    self.assertEqual(cmap.forward[i][k], expected)

    def test_map_is_exact_at_points_off_the_lattice(self) -> None:
        """EQ-MEAS-DOE-061: pseudo model at x'(x) equals mapped model at x, exactly."""
        rng = random.Random(23)
        for model, q in (
            ("linear", 3),
            ("quadratic", 3),
            ("quadratic", 4),
            ("special_cubic", 3),
            ("special_cubic", 4),
            ("cubic", 3),
            ("cubic", 4),
        ):
            lower = [0.05 + 0.04 * i for i in range(q)]
            bounds = [frac(v) for v in lower]
            span = 1 - sum(bounds)
            cmap = pseudo_coefficient_map(lower, model)
            p = len(cmap.terms)
            beta_pseudo = [
                Fraction(rng.randint(-9, 9), rng.randint(1, 5)) for _ in range(p)
            ]
            beta_actual = [
                sum(
                    (cmap.forward[s][t] * beta_pseudo[t] for t in range(p)), Fraction(0)
                )
                for s in range(p)
            ]
            for _ in range(6):
                w = [Fraction(rng.randint(1, 20)) for _ in range(q)]
                total = sum(w)
                xp = [v / total for v in w]
                x = [b + span * v for b, v in zip(bounds, xp, strict=True)]
                lhs = sum(
                    (
                        b * f
                        for b, f in zip(
                            beta_pseudo, exact_terms(xp, model), strict=True
                        )
                    ),
                    Fraction(0),
                )
                rhs = sum(
                    (
                        b * f
                        for b, f in zip(beta_actual, exact_terms(x, model), strict=True)
                    ),
                    Fraction(0),
                )
                self.assertEqual(lhs, rhs, f"{model} q={q}")
            # the inverse map returns the pseudo coefficients exactly
            for s in range(p):
                got = sum(
                    (cmap.inverse[s][t] * beta_actual[t] for t in range(p)), Fraction(0)
                )
                self.assertEqual(got, beta_pseudo[s])

    def test_unsupported_arguments_are_refused(self) -> None:
        """EQ-MEAS-DOE-061: too many components, bad model, special cubic with two."""
        with self.assertRaises(ValueError):
            pseudo_coefficient_map([0.01] * 7, "linear")
        with self.assertRaises(ValueError):
            pseudo_coefficient_map([0.1, 0.1], "special_cubic")
        with self.assertRaises(ValueError):
            pseudo_coefficient_map([0.1, 0.1, 0.1], "quartic")


class TestBoundedScheffeFit(unittest.TestCase):
    """The fit in pseudo-components equals the fit in the original components."""

    lower = (0.1, 0.2, 0.1)
    upper = (0.6, 0.7, 0.5)

    def design(self) -> list[tuple[float, ...]]:
        """Return the candidate points of the region.

        Returns:
            Vertices, facet centroids and the overall centroid.

        References:
            [EQ-MEAS-DOE-062]. No mathematical equation is evaluated.

        """
        return list(bounded_mixture_candidates(self.lower, self.upper).candidate_points)

    def test_noise_free_recovery_and_coefficient_map(self) -> None:
        """EQ-MEAS-DOE-061: coefficients recovered in x' and mapped to x at 1e-8."""
        rows = self.design()
        cmap = pseudo_coefficient_map(self.lower, "quadratic")
        truth = [3.0, -2.0, 4.5, 6.0, -5.0, 1.5]
        pseudo = to_pseudo_components(rows, self.lower)
        y = [
            sum(
                b * f
                for b, f in zip(
                    truth,
                    exact_terms([Fraction(v) for v in p], "quadratic"),
                    strict=True,
                )
            )
            for p in pseudo
        ]
        y = [float(v) for v in y]
        fit = fit_scheffe_bounded(rows, y, self.lower, self.upper, "quadratic")
        for a, b in zip(fit.pseudo_fit.coefficients, truth, strict=True):
            self.assertLess(abs(a - b), 1e-9)
        expected = cmap.to_actual(truth)
        for a, b in zip(fit.mapped_coefficients, expected, strict=True):
            self.assertLess(abs(a - b), 1e-8 * max(1.0, abs(b)))
        self.assertIsNotNone(fit.actual_fit)
        assert fit.actual_fit is not None
        for a, b in zip(fit.actual_fit.coefficients, expected, strict=True):
            self.assertLess(abs(a - b), 1e-7 * max(1.0, abs(b)))
        self.assertLess(fit.coefficient_discrepancy, 1e-7)
        self.assertLess(fit.fitted_discrepancy, 1e-9)

    def test_noisy_fit_equals_exact_rational_least_squares(self) -> None:
        """EQ-MEAS-DOE-061: noisy data, three routes agree to 1e-8."""
        rows = self.design()
        rng = random.Random(5)
        y = [round(10 + 4 * r[0] - 3 * r[1] + rng.gauss(0, 0.2), 3) for r in rows]
        fit = fit_scheffe_bounded(rows, y, self.lower, self.upper, "quadratic")
        # exact normal equations in the original components, built from the
        # exact values of the float rows (a few rows sum to one only to 1e-16)
        terms = [exact_terms([Fraction(v) for v in r], "quadratic") for r in rows]
        p = 6
        gram = [
            [sum((t[a] * t[b] for t in terms), Fraction(0)) for b in range(p)]
            for a in range(p)
        ]
        rhs = [
            sum((t[a] * frac(v) for t, v in zip(terms, y, strict=True)), Fraction(0))
            for a in range(p)
        ]
        beta = solve_exact(gram, rhs)
        for a, b in zip(fit.mapped_coefficients, beta, strict=True):
            self.assertLess(abs(a - float(b)), 1e-8 * max(1.0, abs(float(b))))
        assert fit.actual_fit is not None
        for a, b in zip(fit.actual_fit.coefficients, beta, strict=True):
            self.assertLess(abs(a - float(b)), 1e-7 * max(1.0, abs(float(b))))
        # a fresh interior point: prediction in x' equals the exact model value
        point = [0.3, 0.4, 0.3]
        exact_value = sum(
            (
                b * f
                for b, f in zip(
                    beta,
                    exact_terms([Fraction(v) for v in point], "quadratic"),
                    strict=True,
                )
            ),
            Fraction(0),
        )
        self.assertLess(abs(fit.predict(point) - float(exact_value)), 1e-8)

    def test_every_model_fits_on_a_design_that_supports_it(self) -> None:
        """EQ-MEAS-DOE-061: linear, special cubic and cubic maps equal direct fits."""
        rng = random.Random(8)
        for model, bounds in (
            ("linear", ((0.1, 0.2, 0.1), (0.6, 0.7, 0.5))),
            ("special_cubic", ((0.1, 0.2, 0.1), (0.6, 0.7, 0.5))),
            ("cubic", ((0.05, 0.05, 0.05), (0.7, 0.8, 0.8))),
        ):
            lo, hi = bounds
            cand = bounded_mixture_candidates(lo, hi, model)
            self.assertTrue(cand.supports_model, model)
            rows = list(cand.candidate_points)
            y = [rng.gauss(0, 1) for _ in rows]
            fit = fit_scheffe_bounded(rows, y, lo, hi, model)
            self.assertLess(fit.coefficient_discrepancy, 1e-6, model)
            self.assertLess(fit.fitted_discrepancy, 1e-8, model)

    def test_rows_outside_the_bounds_are_refused(self) -> None:
        """EQ-MEAS-DOE-061: a row above an upper bound is refused."""
        rows = self.design()
        y = [1.0] * len(rows)
        bad = [list(r) for r in rows]
        bad[0] = [0.8, 0.1, 0.1]
        with self.assertRaises(ValueError):
            fit_scheffe_bounded(bad, y, self.lower, self.upper, "quadratic")


class TestBoundedVertices(unittest.TestCase):
    """Brute-force enumeration of the vertices."""

    cases = (
        ([0.1, 0.2, 0.1], [0.6, 0.7, 0.5]),
        ([0.0, 0.0, 0.0], [0.5, 0.5, 0.5]),
        ([0.0, 0.0, 0.0], [0.6, 0.6, 0.6]),
        ([0.1, 0.1, 0.1], [1.0, 1.0, 1.0]),
        ([0.1, 0.0, 0.2, 0.1], [0.5, 0.4, 0.6, 0.3]),
        ([0.0, 0.1, 0.0, 0.2, 0.05], [0.4, 0.5, 0.35, 0.6, 0.3]),
        ([0.2, 0.0, 0.0], [0.2, 0.9, 0.9]),
        ([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.4] * 6),
    )

    def test_vertices_equal_the_enumeration_written_here(self) -> None:
        """EQ-MEAS-DOE-062: three routes give the same exact vertex set."""
        for lower, upper in self.cases:
            lo = [frac(v) for v in lower]
            hi = [frac(v) for v in upper]
            ours = set(enumerate_vertices_bruteforce(lower, upper))
            reference = brute_vertices(lo, hi)
            self.assertEqual(ours, reference, (lower, upper))
            shortcut = {
                tuple(Fraction(str(v)) for v in row)
                for row in extreme_vertices(lower, upper)
            }
            self.assertEqual(
                {tuple(float(v) for v in x) for x in ours},
                {tuple(float(v) for v in x) for x in shortcut},
            )
            cand = bounded_mixture_candidates(lower, upper, "linear")
            self.assertTrue(cand.vertices_agree, (lower, upper))

    def test_hand_counted_regions(self) -> None:
        """EQ-MEAS-DOE-062: edge midpoints, six permutations and three corners."""
        mid = enumerate_vertices_bruteforce([0, 0, 0], [0.5, 0.5, 0.5])
        self.assertEqual(
            set(mid),
            {
                (Fraction(1, 2), Fraction(1, 2), Fraction(0)),
                (Fraction(1, 2), Fraction(0), Fraction(1, 2)),
                (Fraction(0), Fraction(1, 2), Fraction(1, 2)),
            },
        )
        six = enumerate_vertices_bruteforce([0, 0, 0], [0.6, 0.6, 0.6])
        self.assertEqual(len(six), 6)
        self.assertEqual(
            {tuple(sorted(v)) for v in six},
            {(Fraction(0), Fraction(2, 5), Fraction(3, 5))},
        )
        corners = enumerate_vertices_bruteforce([0.1, 0.1, 0.1], [1, 1, 1])
        self.assertEqual(
            set(corners),
            {
                (Fraction(4, 5), Fraction(1, 10), Fraction(1, 10)),
                (Fraction(1, 10), Fraction(4, 5), Fraction(1, 10)),
                (Fraction(1, 10), Fraction(1, 10), Fraction(4, 5)),
            },
        )
        self.assertEqual(
            enumerate_vertices_bruteforce([0.5, 0.5], [0.5, 0.5]),
            ((Fraction(1, 2), Fraction(1, 2)),),
        )
        self.assertEqual(enumerate_vertices_bruteforce([0.6, 0.6], [1, 1]), ())

    def test_pseudo_vertices_are_the_vertices_of_the_pseudo_region(self) -> None:
        """EQ-MEAS-DOE-060: the image of the vertices equals the vertices of (0, U')."""
        for lower, upper in self.cases[:6]:
            cand = bounded_mixture_candidates(lower, upper, "linear")
            lo = [frac(v) for v in lower]
            hi = [frac(v) for v in upper]
            span = 1 - sum(lo)
            pu = [(h - b) / span for h, b in zip(hi, lo, strict=True)]
            reference = brute_vertices([Fraction(0)] * len(lo), pu)
            self.assertEqual(
                {tuple(float(v) for v in x) for x in reference},
                {tuple(float(v) for v in x) for x in cand.pseudo_vertices},
            )
            for got, want in zip(cand.pseudo_upper, pu, strict=True):
                self.assertLess(abs(got - float(want)), 1e-14)

    def test_candidate_set_supports_the_model_or_says_it_does_not(self) -> None:
        """EQ-MEAS-DOE-062: rank of the model matrix on the candidate points."""
        good = bounded_mixture_candidates([0.1, 0.2, 0.1], [0.6, 0.7, 0.5], "quadratic")
        self.assertTrue(good.supports_model)
        self.assertEqual(good.n_terms, 6)
        # one component fixed: the region is a segment, a quadratic is not estimable
        line = bounded_mixture_candidates([0.2, 0.0, 0.0], [0.2, 0.8, 0.8], "quadratic")
        self.assertFalse(line.supports_model)
        with self.assertRaises(ValueError):
            bounded_mixture_candidates([0.7, 0.4], [0.9, 0.6])
        with self.assertRaises(ValueError):
            enumerate_vertices_bruteforce([0.0] * 9, [0.5] * 9)


class TestGraecoLatinDirectProduct(unittest.TestCase):
    """Graeco-Latin squares by the direct product."""

    @staticmethod
    def independent_count(latin, greek) -> tuple[int, int, bool]:
        """Count pairs, rows and columns with plain Python.

        Args:
            latin: Square.
            greek: Square.

        Returns:
            Distinct pairs, largest multiplicity, and whether the squares are
            Latin.

        References:
            [EQ-MEAS-DOE-063]. No mathematical equation is evaluated.

        """
        n = len(latin)
        counter = Counter(
            (latin[i][j], greek[i][j]) for i in range(n) for j in range(n)
        )
        symbols = list(range(n))
        latin_ok = all(
            sorted(sq[i]) == symbols and sorted(sq[r][i] for r in range(n)) == symbols
            for sq in (latin, greek)
            for i in range(n)
        )
        return len(counter), max(counter.values()), latin_ok

    def test_order_12_every_pair_once(self) -> None:
        """EQ-MEAS-DOE-063: 144 distinct pairs, each once, Latin rows and columns."""
        latin, greek = graeco_latin_square(12)
        self.assertEqual(len(latin), 12)
        distinct, most, ok = self.independent_count(latin, greek)
        self.assertEqual((distinct, most, ok), (144, 1, True))
        count = count_graeco_latin_pairs(latin, greek)
        self.assertEqual(
            (
                count.order,
                count.cells,
                count.distinct_pairs,
                count.min_multiplicity,
                count.max_multiplicity,
            ),
            (12, 144, 144, 1, 1),
        )
        self.assertTrue(count.latin_rows and count.latin_columns and count.exactly_once)

    def test_order_12_is_the_product_of_the_pairs_of_orders_3_and_4(self) -> None:
        """EQ-MEAS-DOE-063: symbol 4 a + b: order-3 pair in a, order 4 in b."""
        latin, greek = graeco_latin_square(12)
        a1, a2 = graeco_latin_pair(3)
        b1, b2 = graeco_latin_pair(4)
        for r, c in itertools.product(range(12), repeat=2):
            self.assertEqual(latin[r][c], a1[r // 4][c // 4] * 4 + b1[r % 4][c % 4])
            self.assertEqual(greek[r][c], a2[r // 4][c // 4] * 4 + b2[r % 4][c % 4])
        # each order-4 block of the Latin square carries one symbol class of order 3
        for br, bc in itertools.product(range(3), repeat=2):
            symbols = {
                latin[4 * br + i][4 * bc + j] // 4 for i in range(4) for j in range(4)
            }
            self.assertEqual(symbols, {a1[br][bc]})

    def test_other_composite_orders(self) -> None:
        """EQ-MEAS-DOE-063: orders 15, 20, 21, 24, 28 and 35 by counting."""
        for n in (15, 20, 21, 24, 28, 35):
            latin, greek = graeco_latin_square(n)
            self.assertEqual(self.independent_count(latin, greek), (n * n, 1, True), n)

    def test_prime_powers_are_not_changed(self) -> None:
        """EQ-MEAS-DOE-063: a prime power gives the pair of the finite-field code."""
        for n in (3, 4, 5, 7, 8, 9, 11):
            self.assertEqual(graeco_latin_square(n), graeco_latin_pair(n))

    def test_prime_power_factors(self) -> None:
        """EQ-MEAS-DOE-063: 12 = 3 x 4, 60 = 3 x 4 x 5, 72 = 8 x 9, 7 stays 7."""
        self.assertEqual(prime_power_factors(12), (4, 3))
        self.assertEqual(prime_power_factors(60), (4, 3, 5))
        self.assertEqual(prime_power_factors(72), (8, 9))
        self.assertEqual(prime_power_factors(7), (7,))
        for n in (12, 60, 72, 7, 100, 210):
            self.assertEqual(math.prod(prime_power_factors(n)), n)
        with self.assertRaises(ValueError):
            prime_power_factors(1)
        with self.assertRaises(TypeError):
            prime_power_factors(True)

    def test_orders_two_mod_four_are_refused_with_the_reason(self) -> None:
        """EQ-MEAS-DOE-063: orders 2, 6, 10, 14 refused; 10 states no construction."""
        for n in (6, 10, 14, 18):
            with self.assertRaises(ValueError) as caught:
                graeco_latin_square(n)
            message = str(caught.exception)
            self.assertIn("prime-power factor 2", message)
            self.assertIn("no other construction is implemented", message)
        with self.assertRaises(ValueError) as six:
            graeco_latin_square(6)
        self.assertIn("no Graeco-Latin square of order 6 exists", str(six.exception))
        with self.assertRaises(ValueError):
            graeco_latin_square(2)
        with self.assertRaises(ValueError):
            graeco_latin_square(1)
        with self.assertRaises(ValueError):
            graeco_latin_square(16)

    def test_a_corrupted_square_fails_the_count(self) -> None:
        """EQ-MEAS-DOE-063: swapping two Greek symbols breaks orthogonality."""
        latin, greek = graeco_latin_square(12)
        bad = [list(r) for r in greek]
        bad[0][0], bad[0][1] = bad[0][1], bad[0][0]
        count = count_graeco_latin_pairs(latin, bad)
        self.assertFalse(count.exactly_once)
        self.assertLess(count.distinct_pairs, 144)
        self.assertGreater(count.max_multiplicity, 1)
        self.assertFalse(count.latin_rows and count.latin_columns)
        with self.assertRaises(ValueError):
            graeco_latin_direct_product((latin, bad), graeco_latin_pair(3))


# ------------------------------------------------------------- crossover


def simulate(
    design: CrossoverDesign, seed: int, sd_subject: float, sd_error: float, effects=None
):
    """Simulate a crossover trial with random subject effects.

    Args:
        design: Sequences.
        seed: Random seed.
        sd_subject: Subject standard deviation.
        sd_error: Error standard deviation.
        effects: Optional direct effect per treatment.

    Returns:
        Responses, one row per subject.

    References:
        [EQ-MEAS-DOE-064]. No mathematical equation is evaluated.

    """
    rng = random.Random(seed)
    tau = effects or [0.0] * design.treatments
    subject = [rng.gauss(0.0, sd_subject) for _ in range(design.subjects)]
    return [
        [
            10.0
            + 0.4 * j
            + tau[design.sequences[i][j]]
            + subject[i]
            + rng.gauss(0.0, sd_error)
            for j in range(design.periods)
        ]
        for i in range(design.subjects)
    ]


def dense_gls(design: CrossoverDesign, y, fit, carryover: bool) -> list[float]:
    """Solve ``(X' V^-1 X)^-1 X' V^-1 y`` with the fitted variance components.

    Args:
        design: Sequences.
        y: Responses, one row per subject.
        fit: The random-subject fit (variance components are read from it).
        carryover: Whether carryover columns are in the model.

    Returns:
        The fixed effects in the coding of the fit.

    References:
        [EQ-MEAS-DOE-064]. The generalized least-squares estimator is
        recomputed here from its definition.

    """
    t, periods = design.treatments, design.periods

    def code(label: int | None, levels: int) -> list[float]:
        """Return the sum-to-zero row of a level.

        Args:
            label: Level or ``None``.
            levels: Number of levels.

        Returns:
            ``levels - 1`` coded values.

        References:
            [EQ-MEAS-DOE-031]. No mathematical equation is evaluated.

        """
        if label is None:
            return [0.0] * (levels - 1)
        if label == levels - 1:
            return [-1.0] * (levels - 1)
        return [1.0 if label == k else 0.0 for k in range(levels - 1)]

    x, yy, groups = [], [], []
    for i, seq in enumerate(design.sequences):
        for j, tr in enumerate(seq):
            row = [1.0, *code(j, periods), *code(tr, t)]
            if carryover:
                row += code(seq[j - 1] if j else None, t)
            x.append(row)
            yy.append(y[i][j])
            groups.append(i)
    n = len(yy)
    s2, ss = fit.residual_variance, fit.subject_variance
    v = [
        [
            (s2 if a == b else 0.0) + (ss if groups[a] == groups[b] else 0.0)
            for b in range(n)
        ]
        for a in range(n)
    ]
    vinv = inverse_spd(v)
    xt = transpose(x)
    info = matmul(matmul(xt, vinv), x)
    rhs = [sum(r * c for r, c in zip(row, yy, strict=True)) for row in matmul(xt, vinv)]
    cov = inverse_spd(info)
    return [sum(c * r for c, r in zip(row, rhs, strict=True)) for row in cov]


class TestCrossoverRandomSubjects(unittest.TestCase):
    """The REML fit equals fixed-subject least squares in a balanced design."""

    def test_identity_without_carryover(self) -> None:
        """EQ-MEAS-DOE-064: Williams designs, effects equal fixed-subject LS at 1e-8."""
        for t, reps, seed, sd_s in (
            (3, 1, 1, 1.5),
            (4, 1, 2, 2.0),
            (5, 1, 3, 0.7),
            (3, 2, 4, 1.0),
            (4, 2, 5, 3.0),
        ):
            design = williams_design(t, replicates=reps)
            y = simulate(design, seed, sd_s, 1.0, effects=[0.5 * k for k in range(t)])
            fit = analyze_crossover_random_subjects(design, y)
            self.assertTrue(fit.subject_balanced)
            self.assertEqual(fit.subject_spread, 0)
            self.assertFalse(fit.singular)
            cmp = compare_with_fixed_subject_ls(design, y, fit)
            self.assertLess(cmp.max_direct_difference, 1e-8, (t, reps))
            self.assertLess(cmp.max_period_difference, 1e-8)
            self.assertLess(cmp.mu_difference, 1e-8)
            self.assertLess(cmp.max_factor_difference, 1e-8)
            self.assertIsNotNone(cmp.sigma2_difference)
            assert cmp.sigma2_difference is not None
            self.assertLess(cmp.sigma2_difference, 1e-6 * fit.residual_variance)
            # the estimates also equal a dense generalized least-squares solve
            beta = dense_gls(design, y, fit, False)
            for a, b in zip(beta, fit.mixed.coefficients, strict=True):
                self.assertLess(abs(a - b), 1e-7 * max(1.0, abs(b)))

    def test_identity_holds_for_any_variance_ratio_and_for_ml(self) -> None:
        """EQ-MEAS-DOE-064: subject sd 0, 0.05, 10 and ML give the same effects."""
        design = williams_design(4, replicates=2)
        for sd_s in (0.0, 0.05, 10.0):
            y = simulate(design, 17, sd_s, 1.0)
            for method in ("REML", "ML"):
                fit = analyze_crossover_random_subjects(design, y, method=method)
                cmp = compare_with_fixed_subject_ls(design, y, fit)
                self.assertLess(cmp.max_direct_difference, 1e-8, (sd_s, method))
                self.assertLess(cmp.mu_difference, 1e-8)

    def test_true_effects_are_recovered_within_the_reported_error(self) -> None:
        """EQ-MEAS-DOE-064: centred true effects within 4 standard errors."""
        design = williams_design(4, replicates=2)
        tau = [0.0, 1.0, 3.0, 6.0]
        y = simulate(design, 3, 1.0, 0.05, effects=tau)
        fit = analyze_crossover_random_subjects(design, y)
        centred = [v - sum(tau) / 4 for v in tau]
        sd = math.sqrt(fit.residual_variance * (1 / 4 + 1 / 4) / 2)
        for a, b in zip(fit.direct, centred, strict=True):
            self.assertLess(abs(a - b), 1e-1)
            self.assertLess(abs(a - b), 4 * 2 * sd)

    def test_covariance_factor_is_the_exact_least_squares_factor(self) -> None:
        """EQ-MEAS-DOE-064: Cov/sigma^2 of the direct effects is 1/3 for t = 3."""
        design = williams_design(3)
        y = simulate(design, 21, 1.0, 1.0)
        fit = analyze_crossover_random_subjects(design, y)
        ls = analyze_crossover_carryover(design, y, max_order=0)
        for a in range(3):
            for b in range(3):
                self.assertLess(
                    abs(fit.direct_factor[a][b] - float(ls.direct_factor[a][b])), 1e-8
                )
        # Var(tau_0 - tau_1) / sigma^2 = 2 / 6 = 1/3: each treatment is given six times
        test = fit.direct_difference(0, 1)
        self.assertLess(
            abs(test.standard_error**2 / fit.residual_variance - 1.0 / 3.0), 1e-8
        )

    def test_with_carryover_the_estimates_differ_and_the_spread_says_so(self) -> None:
        """EQ-MEAS-DOE-064: spread 2 / t with carryover, estimates differ from LS."""
        for t in (3, 4, 5):
            design = williams_design(t, replicates=2)
            self.assertEqual(
                subject_mean_spread(design, carryover=True), Fraction(2, t)
            )
            self.assertEqual(subject_mean_spread(design, carryover=False), 0)
        design = williams_design(4, replicates=2)
        y = simulate(design, 9, 2.0, 1.0, effects=[0.0, 1.0, 2.0, 3.0])
        fit = analyze_crossover_random_subjects(design, y, carryover=True)
        self.assertFalse(fit.subject_balanced)
        self.assertEqual(fit.subject_spread, Fraction(1, 2))
        cmp = compare_with_fixed_subject_ls(design, y, fit)
        self.assertGreater(cmp.max_carryover_difference, 1e-4)
        self.assertGreater(cmp.max_direct_difference, 1e-4)
        beta = dense_gls(design, y, fit, True)
        for a, b in zip(beta, fit.mixed.coefficients, strict=True):
            self.assertLess(abs(a - b), 1e-6 * max(1.0, abs(b)))
        self.assertEqual(len(fit.carryover), 4)
        self.assertAlmostEqual(sum(fit.carryover), 0.0, places=12)
        self.assertEqual(
            fit.carryover_difference(0, 1).estimate, fit.carryover[0] - fit.carryover[1]
        )

    def test_design_without_a_balanced_subject_mean_has_a_positive_spread(self) -> None:
        """EQ-MEAS-DOE-064: repeated treatments in a sequence break the condition."""
        design = CrossoverDesign(
            3, ((0, 1, 1), (1, 2, 2), (2, 0, 0), (0, 2, 1), (1, 0, 2), (2, 1, 0))
        )
        self.assertGreater(subject_mean_spread(design), 0)
        with self.assertRaises(ValueError):
            analyze_crossover_random_subjects(design, [[1.0, 2.0]] * 6)
        with self.assertRaises(ValueError):
            analyze_crossover_random_subjects(
                williams_design(3), [[1.0, float("nan"), 2.0]] * 6
            )

    def test_contrast_arguments_are_checked(self) -> None:
        """EQ-MEAS-DOE-064: equal or out-of-range treatments and a missing carryover."""
        design = williams_design(3)
        fit = analyze_crossover_random_subjects(design, simulate(design, 2, 1.0, 1.0))
        for a, b in ((0, 0), (0, 3), (-1, 1)):
            with self.assertRaises(ValueError):
                fit.direct_difference(a, b)
        with self.assertRaises(ValueError):
            fit.carryover_difference(0, 1)

    def test_seeded_type_one_error(self) -> None:
        """EQ-MEAS-DOE-064: Satterthwaite t test rejects within 4 MCSE of 0.05."""
        design = williams_design(3, replicates=2)
        runs = 160
        rejected = 0
        rejected_ls = 0
        disagreements = 0
        for seed in range(runs):
            y = simulate(design, 5000 + seed, 2.0, 1.0)
            fit = analyze_crossover_random_subjects(design, y)
            reject = fit.direct_difference(0, 1).p_value < 0.05
            ls = analyze_crossover_carryover(design, y, max_order=0)
            est, var = ls.difference("direct", 0, 1)
            assert ls.sigma2 is not None
            p_ls = student_t_two_sided_p(est / math.sqrt(float(var) * ls.sigma2), ls.df)
            reject_ls = p_ls < 0.05
            rejected += reject
            rejected_ls += reject_ls
            disagreements += reject != reject_ls
        mcse = math.sqrt(0.05 * 0.95 / runs)
        self.assertLess(abs(rejected / runs - 0.05), 4 * mcse)
        self.assertLess(abs(rejected_ls / runs - 0.05), 4 * mcse)
        self.assertEqual(disagreements, 0)


if __name__ == "__main__":
    unittest.main()
