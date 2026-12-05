"""Tests for partially balanced designs with three associate classes.

The roadmap names no stored fixture for these tools, so no test name carries
an ``FX-`` identifier. Every expected number is recomputed here by a route
independent of the code under test:

* the intersection numbers ``p^k_ij`` of the rectangular and cubic schemes
  are counted over all triples of treatments and compared with the matrix
  products of ``scheme_axioms`` and with the closed forms of the rectangular
  scheme written out by hand (Kronecker products of the one-dimensional
  relations);
* the stored eigenvalue tables are compared with the Jacobi eigenvalues of the
  dense association matrices, and the idempotents built from them with the
  class matrices (``check_scheme_eigenstructure``); a table changed on
  purpose must be caught;
* the eigenvalues of the information matrix and the efficiency factors are
  compared with the Jacobi eigenvalues of the dense matrix returned by
  ``ibd_information_matrix`` on seven designs (five products and two that
  are not products, with unequal concurrences), and with hand values;
* the variances of elementary contrasts of each class are compared with the
  quadratic form ``d' C^+ d`` of a Moore-Penrose inverse built from the Jacobi
  decomposition of the dense matrix, for every pair of treatments;
* the balanced special case (all three concurrences equal, a balanced
  incomplete block design viewed on a scheme) is compared with the classical
  values ``lambda v / (r k)`` and ``2 k / (lambda v)``;
* the intrablock analysis is the one of
  :func:`uncertis.measurement.design.analyze_ibd_intrablock`, called through the design;
* a design that is not partially balanced is refused with the offending pair,
  which the test recomputes from a count of the concurrences.

References:
    [EQ-MEAS-DOE-140], [EQ-MEAS-DOE-141], [EQ-MEAS-DOE-142],
    [EQ-MEAS-DOE-143], [EQ-MEAS-DOE-144], [EQ-MEAS-DOE-145].

"""

from __future__ import annotations

import itertools
import math
import unittest
from collections import Counter
from functools import cache

from uncertis.measurement.design import (
    AssociationScheme,
    SchemeEigenspace,
    ThreeClassDesign,
    all_subsets_bibd,
    check_scheme_eigenstructure,
    check_three_class,
    cubic_product_design,
    cubic_scheme,
    ibd_information_matrix,
    product_blocks,
    rectangular_product_design,
    rectangular_scheme,
    scheme_axioms,
)
from uncertis.numerics.linalg import symmetric_eigen

# A decomposition of the complete graph on 7 vertices into three 2-regular
# graphs that is not an association scheme (the matrices do not commute).
_NOT_A_SCHEME = (
    (0, 1, 2, 2, 3, 3, 1),
    (1, 0, 3, 1, 2, 2, 3),
    (2, 3, 0, 3, 1, 1, 2),
    (2, 1, 3, 0, 2, 1, 3),
    (3, 2, 1, 2, 0, 3, 1),
    (3, 2, 1, 1, 3, 0, 2),
    (1, 3, 2, 3, 1, 2, 0),
)


def _pairs(v: int, k: int) -> list[tuple[int, ...]]:
    """Return all ``k``-subsets of ``v`` treatments.

    Args:
        v: Number of treatments.
        k: Block size.

    Returns:
        The blocks in lexicographic order.

    References:
        [EQ-MEAS-DOE-145]. No mathematical equation is evaluated.

    """
    return list(itertools.combinations(range(v), k))


@cache
def _design(name: str) -> ThreeClassDesign:
    """Return one of the named test designs.

    Args:
        name: ``"4x5"``, ``"3x4"``, ``"3x3"``, ``"2x3-rows"`` or ``"cube3"``.

    Returns:
        The design.

    References:
        [EQ-MEAS-DOE-145]. No mathematical equation is evaluated.

    """
    if name == "4x5":
        return rectangular_product_design(_pairs(4, 2), 4, _pairs(5, 3), 5)
    if name == "3x4":
        return rectangular_product_design(_pairs(3, 2), 3, _pairs(4, 2), 4)
    if name == "3x3":
        return rectangular_product_design([(0, 1, 2)], 3, _pairs(3, 2), 3)
    if name == "2x3-rows":
        return rectangular_product_design([(0,), (1,)], 2, [(0, 1, 2)], 3)
    if name == "cube3":
        return cubic_product_design(_pairs(3, 2), 3)
    if name == "3x4-lines":
        # blocks of two cells: every pair in one row and every pair in one
        # column, so lambda = (1, 1, 0) and the design is not a product
        scheme = rectangular_scheme(3, 4)
        pairs = [
            (a, b)
            for a, b in itertools.combinations(range(12), 2)
            if scheme.classes[a][b] in (1, 2)
        ]
        return ThreeClassDesign(scheme, tuple(pairs), "3x4 lines")
    if name == "cube3-lines":
        # the 27 lines of the 3 x 3 x 3 cube, lambda = (1, 0, 0), not a product
        lines = []
        for fixed in itertools.product(range(3), repeat=2):
            lines.append(
                tuple(sorted(9 * t + 3 * fixed[0] + fixed[1] for t in range(3)))
            )
            lines.append(
                tuple(sorted(9 * fixed[0] + 3 * t + fixed[1] for t in range(3)))
            )
            lines.append(
                tuple(sorted(9 * fixed[0] + 3 * fixed[1] + t for t in range(3)))
            )
        return ThreeClassDesign(cubic_scheme(3), tuple(lines), "cube lines")
    raise KeyError(name)


def _dense_eigen(
    matrix: tuple[tuple[float, ...], ...],
) -> tuple[list[float], list[list[float]]]:
    """Return the Jacobi eigenvalues and eigenvectors of a symmetric matrix.

    Args:
        matrix: Symmetric matrix.

    Returns:
        Ascending eigenvalues and the eigenvectors as rows.

    References:
        [EQ-MEAS-DOE-143]. No mathematical equation is evaluated.

    """
    values, vectors = symmetric_eigen(matrix)
    n = len(values)
    rows = [[vectors[i][j] for i in range(n)] for j in range(n)]
    return list(values), rows


def _pseudo_inverse(
    matrix: tuple[tuple[float, ...], ...],
) -> tuple[list[list[float]], list[list[float]]]:
    """Return the Moore-Penrose inverse and a null-space basis.

    Args:
        matrix: Symmetric positive semidefinite matrix.

    Returns:
        The pseudo-inverse (eigenvalues above 1e-9 inverted) and the
        eigenvectors of the eigenvalues at most 1e-9, as rows.

    References:
        [EQ-MEAS-DOE-144]. No mathematical equation is evaluated.

    """
    values, rows = _dense_eigen(matrix)
    n = len(values)
    inv = [[0.0] * n for _ in range(n)]
    null = []
    for lam, vec in zip(values, rows, strict=True):
        if lam > 1e-9:
            for i in range(n):
                for j in range(n):
                    inv[i][j] += vec[i] * vec[j] / lam
        else:
            null.append(vec)
    return inv, null


class SchemeAxiomTests(unittest.TestCase):
    """Intersection numbers and eigenstructure of the two schemes."""

    @staticmethod
    def _counted(scheme: AssociationScheme) -> dict[tuple[int, int, int], int]:
        """Count ``p^k_ij`` over all triples (no matrix product).

        Args:
            scheme: The scheme.

        Returns:
            ``{(i, j, k): number}`` for ``i, j, k`` in ``1 .. 3``.

        References:
            [EQ-MEAS-DOE-140]. No mathematical equation is evaluated.

        """
        v = scheme.v
        cls = scheme.classes
        found: dict[tuple[int, int, int], set[int]] = {}
        for x in range(v):
            for y in range(v):
                k = cls[x][y]
                if k == 0:
                    continue
                tally = Counter(
                    (cls[x][z], cls[z][y]) for z in range(v) if z not in (x, y)
                )
                for i in (1, 2, 3):
                    for j in (1, 2, 3):
                        found.setdefault((i, j, k), set()).add(tally[(i, j)])
        out = {}
        for key, values in found.items():
            assert len(values) == 1, (key, values)
            out[key] = next(iter(values))
        return out

    @staticmethod
    def _closed_rectangular(m: int, n: int) -> dict[tuple[int, int, int], int]:
        """Return the hand-derived ``p^k_ij`` of the ``m x n`` scheme.

        With ``A_1 = I x Q``, ``A_2 = P x I`` and ``A_3 = P x Q`` (``P`` and
        ``Q`` the complete-graph matrices of orders ``m`` and ``n``,
        ``Q^2 = (n - 2) Q + (n - 1) I``) the products are
        ``A_1^2 = (n - 2) A_1 + (n - 1) A_0``,
        ``A_2^2 = (m - 2) A_2 + (m - 1) A_0``, ``A_1 A_2 = A_3``,
        ``A_1 A_3 = (n - 2) A_3 + (n - 1) A_2``,
        ``A_2 A_3 = (m - 2) A_3 + (m - 1) A_1`` and ``A_3^2 = (m - 2)(n - 2)
        A_3 + (m - 2)(n - 1) A_2 + (m - 1)(n - 2) A_1 + (m - 1)(n - 1) A_0``.

        Args:
            m: Rows.
            n: Columns.

        Returns:
            The numbers, zero where the product has no such term.

        References:
            [EQ-MEAS-DOE-140]. No mathematical equation is evaluated.

        """
        p = dict.fromkeys(itertools.product((1, 2, 3), repeat=3), 0)
        # keys are (i, j, k)
        p[(1, 1, 1)] = n - 2
        p[(2, 2, 2)] = m - 2
        p[(1, 2, 3)] = p[(2, 1, 3)] = 1
        p[(1, 3, 3)] = p[(3, 1, 3)] = n - 2
        p[(1, 3, 2)] = p[(3, 1, 2)] = n - 1
        p[(2, 3, 3)] = p[(3, 2, 3)] = m - 2
        p[(2, 3, 1)] = p[(3, 2, 1)] = m - 1
        p[(3, 3, 3)] = (m - 2) * (n - 2)
        p[(3, 3, 2)] = (m - 2) * (n - 1)
        p[(3, 3, 1)] = (m - 1) * (n - 2)
        return p

    def test_intersection_numbers_equal_a_triple_count(self) -> None:
        """Matrix products equal the count over triples on six schemes."""
        schemes = [
            rectangular_scheme(2, 2),
            rectangular_scheme(2, 3),
            rectangular_scheme(3, 4),
            rectangular_scheme(4, 5),
            cubic_scheme(2),
            cubic_scheme(3),
        ]
        for scheme in schemes:
            check = scheme_axioms(scheme)
            self.assertTrue(check.is_scheme, scheme.name)
            assert check.intersection_numbers is not None
            counted = self._counted(scheme)
            for i, j, k in itertools.product((1, 2, 3), repeat=3):
                self.assertEqual(
                    check.intersection_numbers[i - 1][j - 1][k - 1],
                    counted[(i, j, k)],
                    f"{scheme.name} p^{k}_{i}{j}",
                )

    def test_rectangular_intersection_numbers_equal_the_closed_forms(self) -> None:
        """The hand-derived Kronecker forms equal the counted numbers."""
        for m, n in ((2, 2), (2, 5), (3, 3), (3, 4), (4, 5), (5, 3)):
            scheme = rectangular_scheme(m, n)
            counted = self._counted(scheme)
            closed = self._closed_rectangular(m, n)
            self.assertEqual(counted, closed, f"{m}x{n}")

    def test_cubic_scheme_four_levels_axioms(self) -> None:
        """The cubic scheme of 64 points satisfies the axioms."""
        scheme = cubic_scheme(4)
        check = scheme_axioms(scheme)
        self.assertTrue(check.is_scheme)
        assert check.intersection_numbers is not None
        # p^1_11 = s - 2 and p^3_33 = (s - 1)(s - 2) + ... counted directly
        counted = self._counted(scheme)
        for i, j, k in itertools.product((1, 2, 3), repeat=3):
            self.assertEqual(
                check.intersection_numbers[i - 1][j - 1][k - 1], counted[(i, j, k)]
            )

    def test_a_decomposition_that_is_not_a_scheme_is_refused(self) -> None:
        """Three 2-regular graphs on 7 vertices whose matrices do not commute."""
        spaces = (
            SchemeEigenspace("a", 2, (0, 0, -1)),
            SchemeEigenspace("b", 2, (0, -1, 0)),
            SchemeEigenspace("c", 2, (-1, 0, 0)),
        )
        scheme = AssociationScheme(
            "decomposition",
            7,
            _NOT_A_SCHEME,
            ("x", "y", "z"),
            (2, 2, 2),
            spaces,
        )
        check = scheme_axioms(scheme)
        self.assertFalse(check.is_scheme)
        self.assertIsNone(check.intersection_numbers)
        self.assertTrue(any("commute" in msg for msg in check.violations))

    def test_scheme_constructor_refusals(self) -> None:
        """Bad class matrices and inconsistent tables raise ValueError."""
        good = rectangular_scheme(3, 3)
        spaces = good.eigenspaces
        asym = [list(row) for row in good.classes]
        asym[0][1] = 3
        with self.assertRaises(ValueError):
            AssociationScheme(
                "x",
                9,
                tuple(tuple(r) for r in asym),
                good.class_names,
                good.valencies,
                spaces,
            )
        bad_trace = (
            SchemeEigenspace("rows", 2, (1, -1, -2)),
            spaces[1],
            spaces[2],
        )
        with self.assertRaises(ValueError):
            AssociationScheme(
                "x", 9, good.classes, good.class_names, good.valencies, bad_trace
            )
        for bad in (1, 0, -3, True, 2.0):
            with self.assertRaises(ValueError):
                rectangular_scheme(bad, 3)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                cubic_scheme(bad)  # type: ignore[arg-type]

    def test_stored_eigenvalues_equal_the_jacobi_eigenvalues_of_the_matrices(
        self,
    ) -> None:
        """The multiset of eigenvalues of each ``A_i`` equals the table."""
        for scheme in (
            rectangular_scheme(3, 4),
            rectangular_scheme(2, 5),
            cubic_scheme(2),
            cubic_scheme(3),
        ):
            matrices = scheme.association_matrices()
            for i in (1, 2, 3):
                values, _ = _dense_eigen(
                    tuple(tuple(float(x) for x in row) for row in matrices[i])
                )
                expected = [float(scheme.valencies[i - 1])]
                for space in scheme.eigenspaces:
                    expected += [float(space.eigenvalues[i - 1])] * space.multiplicity
                expected.sort()
                self.assertEqual(len(values), len(expected))
                for got, want in zip(values, expected, strict=True):
                    self.assertAlmostEqual(got, want, delta=1e-12, msg=scheme.name)

    def test_idempotents_from_the_tables_reproduce_the_class_matrices(self) -> None:
        """The residual of the idempotent identities is rounding only."""
        for scheme in (
            rectangular_scheme(2, 2),
            rectangular_scheme(3, 4),
            rectangular_scheme(2, 6),
            cubic_scheme(2),
            cubic_scheme(3),
        ):
            self.assertLess(check_scheme_eigenstructure(scheme), 1e-12, scheme.name)

    def test_a_wrong_table_with_correct_traces_is_caught(self) -> None:
        """Moving two eigenvalues by amounts that cancel in the traces."""
        good = rectangular_scheme(3, 3)
        rows, cols, inter = good.eigenspaces
        wrong = (
            SchemeEigenspace(rows.name, 2, (1, -1, -2)),
            SchemeEigenspace(cols.name, 2, (0, 2, -2)),
            inter,
        )
        scheme = AssociationScheme(
            "wrong", 9, good.classes, good.class_names, good.valencies, wrong
        )
        self.assertGreater(check_scheme_eigenstructure(scheme), 0.1)


class EfficiencyTests(unittest.TestCase):
    """Eigenvalues and efficiency factors against the dense information."""

    def test_parameters_of_the_product_designs(self) -> None:
        """Concurrences equal ``r1 mu2``, ``mu1 r2`` and ``mu1 mu2``."""
        # pairs of 4 treatments: r1 = 3, mu1 = 1; triples of 5: r2 = 6, mu2 = 3
        p = _design("4x5").parameters
        self.assertEqual((p.v, p.b, p.r, p.k), (20, 60, 18, 6))
        self.assertEqual(p.lambdas, (3 * 3, 1 * 6, 1 * 3))
        # pairs of 3: r1 = 2, mu1 = 1; pairs of 4: r2 = 3, mu2 = 1
        p = _design("3x4").parameters
        self.assertEqual((p.v, p.b, p.r, p.k), (12, 18, 6, 4))
        self.assertEqual(p.lambdas, (2 * 1, 1 * 3, 1 * 1))
        # one block of 3 (r1 = mu1 = 1) and pairs of 3 (r2 = 2, mu2 = 1)
        p = _design("3x3").parameters
        self.assertEqual((p.v, p.b, p.r, p.k), (9, 3, 2, 6))
        self.assertEqual(p.lambdas, (1 * 1, 1 * 2, 1 * 1))
        # pairs of 3 on each coordinate: r = 2, mu = 1, r^(3-d) mu^d
        p = _design("cube3").parameters
        self.assertEqual((p.v, p.b, p.r, p.k), (27, 27, 8, 8))
        self.assertEqual(p.lambdas, (4, 2, 1))

    def test_information_eigenvalues_equal_the_jacobi_eigenvalues(self) -> None:
        """Seven designs, to 1e-12, with the multiplicities."""
        for name in (
            "4x5",
            "3x4",
            "3x3",
            "2x3-rows",
            "cube3",
            "3x4-lines",
            "cube3-lines",
        ):
            design = _design(name)
            c = ibd_information_matrix(design.blocks, range(design.scheme.v))
            values, _ = _dense_eigen(c)
            expected = [0.0]
            for space, theta in zip(
                design.scheme.eigenspaces, design.eigenvalues, strict=True
            ):
                expected += [theta] * space.multiplicity
            expected.sort()
            self.assertEqual(len(values), len(expected), name)
            for got, want in zip(values, expected, strict=True):
                self.assertAlmostEqual(got, want, delta=1e-12, msg=name)

    def test_efficiency_factors_hand_values(self) -> None:
        """Hand evaluation of ``r - (r + sum lambda_i P_e(i)) / k``."""
        # 4x5: r = 18, k = 6, lambdas (9, 6, 3); m = 4, n = 5
        # rows (n-1, -1, -(n-1)) = (4, -1, -4): 18 - (18 + 36 - 6 - 12) / 6 = 12
        # cols (-1, m-1, -(m-1)) = (-1, 3, -3): 18 - (18 - 9 + 18 - 9) / 6 = 15
        # interaction (-1, -1, 1): 18 - (18 - 9 - 6 + 3) / 6 = 17
        eff = _design("4x5").efficiency
        for got, want in zip(eff.factors, (12 / 18, 15 / 18, 17 / 18), strict=True):
            self.assertAlmostEqual(got, want, delta=1e-15)
        self.assertEqual(eff.multiplicities, (3, 4, 12))
        # 3x3: r = 2, k = 6, lambdas (1, 2, 1): rows 2 - (2 + 2 - 2 - 2) / 6 = 2,
        # columns 2 - (2 - 1 + 4 - 2) / 6 = 3/2, interaction 2 - (2 - 1 - 2 + 1) / 6
        eff = _design("3x3").efficiency
        for got, want in zip(eff.factors, (1.0, 0.75, 1.0), strict=True):
            self.assertAlmostEqual(got, want, delta=1e-15)
        # non-product 3x4 lines, r = 5, k = 2, lambdas (1, 1, 0):
        # rows 5 - (5 + 3 - 1) / 2 = 3/2, columns 5 - (5 - 1 + 2) / 2 = 2,
        # interaction 5 - (5 - 1 - 1) / 2 = 7/2, over r = 5
        eff = _design("3x4-lines").efficiency
        for got, want in zip(eff.factors, (0.3, 0.4, 0.7), strict=True):
            self.assertAlmostEqual(got, want, delta=1e-15)
        # the 27 lines of the cube, r = k = 3, lambdas (1, 0, 0), s = 3:
        # Krawtchouk eigenvalues of A_1 are 3, 0, -3 on one, two, three
        # coordinates, so theta = 3 - (3 + (3, 0, -3)) / 3 = (1, 2, 3)
        eff = _design("cube3-lines").efficiency
        for got, want in zip(eff.factors, (1 / 3, 2 / 3, 1.0), strict=True):
            self.assertAlmostEqual(got, want, delta=1e-15)
        # harmonic mean over the v - 1 = 8 contrasts of the 4x5 design
        mean = 19 / (3 / (12 / 18) + 4 / (15 / 18) + 12 / (17 / 18))
        self.assertAlmostEqual(_design("4x5").efficiency.average, mean, delta=1e-13)

    def test_balanced_design_reduces_to_the_classical_values(self) -> None:
        """All 3-subsets of 6 treatments on the 2x3 scheme: ``lambda v/(r k)``."""
        design = ThreeClassDesign(
            rectangular_scheme(2, 3), tuple(_pairs(6, 3)), "balanced"
        )
        bibd = all_subsets_bibd(6, 3).parameters
        self.assertEqual(design.parameters.lambdas, (bibd.lam,) * 3)
        want = bibd.lam * 6 / (bibd.r * bibd.k)
        for factor in design.efficiency.factors:
            self.assertAlmostEqual(factor, want, delta=1e-15)
        for value in design.variance_factors:
            self.assertAlmostEqual(value, 2 * bibd.k / (bibd.lam * 6), delta=1e-15)
        # and the cube with 2 levels: all 3-subsets of 8 treatments
        cube = ThreeClassDesign(cubic_scheme(2), tuple(_pairs(8, 3)), "balanced")
        lam = math.comb(6, 1)
        want = lam * 8 / (math.comb(7, 2) * 3)
        for factor in cube.efficiency.factors:
            self.assertAlmostEqual(factor, want, delta=1e-15)

    def test_zero_factor_is_exact_and_marks_a_disconnected_design(self) -> None:
        """Blocks equal to the rows of a 2x3 grid: the row contrast is lost."""
        design = _design("2x3-rows")
        eff = design.efficiency
        self.assertEqual(eff.factors[0], 0.0)
        self.assertGreater(eff.factors[1], 0.0)
        self.assertFalse(eff.connected)
        self.assertEqual(eff.average, 0.0)
        self.assertTrue(_design("3x4").efficiency.connected)


class ContrastVarianceTests(unittest.TestCase):
    """Variances of elementary contrasts against a generalized inverse."""

    def test_every_pair_equals_the_pseudo_inverse_quadratic_form(self) -> None:
        """Seven designs, all pairs, relative 1e-12 (infinite when lost)."""
        for name in (
            "4x5",
            "3x4",
            "3x3",
            "2x3-rows",
            "cube3",
            "3x4-lines",
            "cube3-lines",
        ):
            design = _design(name)
            v = design.scheme.v
            c = ibd_information_matrix(design.blocks, range(v))
            inv, null = _pseudo_inverse(c)
            for x, y in itertools.combinations(range(v), 2):
                d = [0.0] * v
                d[x], d[y] = 1.0, -1.0
                lost = math.fsum(
                    math.fsum(vec[i] * d[i] for i in range(v)) ** 2 for vec in null
                )
                got = design.variance_factor(x, y)
                if lost > 1e-9:
                    self.assertEqual(got, math.inf, f"{name} ({x}, {y})")
                    continue
                want = math.fsum(
                    d[i] * inv[i][j] * d[j] for i in range(v) for j in range(v)
                )
                self.assertAlmostEqual(got / want, 1.0, delta=1e-12, msg=name)
                self.assertEqual(got, design.variance_factor(y, x))

    def test_the_three_class_values_differ_and_follow_the_formulas(self) -> None:
        """Hand formulas of the rectangular classes on the 4x5 design."""
        design = _design("4x5")
        th_row, th_col, th_int = design.eigenvalues
        m, n = 4, 5
        same_row = (2 / m) / th_col + (2 - 2 / m) / th_int
        same_col = (2 / n) / th_row + (2 - 2 / n) / th_int
        neither = (2 / n) / th_row + (2 / m) / th_col + (2 - 2 / m - 2 / n) / th_int
        got = design.variance_factors
        for value, want in zip(got, (same_row, same_col, neither), strict=True):
            self.assertAlmostEqual(value / want, 1.0, delta=1e-13)
        self.assertEqual(len({round(g, 9) for g in got}), 3)

    def test_inestimable_class_is_infinite_and_estimable_class_is_finite(self) -> None:
        """Rows as blocks: same-row pairs are estimable, the others are not."""
        design = _design("2x3-rows")
        same_row, same_col, neither = design.variance_factors
        self.assertTrue(math.isfinite(same_row))
        self.assertEqual(same_col, math.inf)
        self.assertEqual(neither, math.inf)

    def test_variance_factor_refusals(self) -> None:
        """Equal and out-of-range treatments raise ValueError."""
        design = _design("3x4")
        for pair in ((1, 1), (-1, 2), (0, 12), (True, 2), (1.0, 2)):
            with self.assertRaises(ValueError):
                design.variance_factor(*pair)


class AnalysisTests(unittest.TestCase):
    """The intrablock analysis of the existing module on these designs."""

    def test_noise_free_effects_and_variance_factors_through_the_design(
        self,
    ) -> None:
        """Effects recovered to 1e-10 and variance factors equal to 1e-12."""
        design = _design("3x4")
        v = design.scheme.v
        tau = [0.5 * ((t * 7) % 5) - 1.0 for t in range(v)]
        centre = math.fsum(tau) / v
        tau = [x - centre for x in tau]
        response = [
            [0.3 * b + tau[t] for t in block] for b, block in enumerate(design.blocks)
        ]
        fit = design.analyze_intrablock(response)
        for got, want in zip(fit.effects, tau, strict=True):
            self.assertAlmostEqual(got, want, delta=1e-10)
        for x, y in itertools.combinations(range(v), 2):
            self.assertAlmostEqual(
                fit.variance_factor(x, y) / design.variance_factor(x, y),
                1.0,
                delta=1e-12,
            )
        self.assertEqual(fit.df_error, 4 * 18 - 18 - 12 + 1)

    def test_treatment_sum_of_squares_of_a_row_effect_is_theta_times_the_norm(
        self,
    ) -> None:
        """For ``tau`` in an eigenspace, ``SS_trt = theta |tau|^2``."""
        design = _design("4x5")
        m, n = 4, 5
        a = [1.0, -2.0, 0.5, 0.5]
        b = [1.0, 0.0, -1.0, 2.0, -2.0]
        for tau_of, space, norm2 in (
            (lambda i, j: a[i], 0, n * math.fsum(x * x for x in a)),
            (lambda i, j: b[j], 1, m * math.fsum(x * x for x in b)),
        ):
            tau = [tau_of(i, j) for i in range(m) for j in range(n)]
            response = [[tau[t] for t in block] for block in design.blocks]
            fit = design.analyze_intrablock(response)
            theta = design.eigenvalues[space]
            self.assertAlmostEqual(
                fit.ss_treatments / (theta * norm2), 1.0, delta=1e-12
            )


class RefusalTests(unittest.TestCase):
    """Designs that are not partially balanced, with the pair named."""

    @staticmethod
    def _pair_counts(blocks: object) -> Counter[tuple[int, int]]:
        """Count the concurrence of every pair in a list of blocks.

        Args:
            blocks: Iterable of blocks.

        Returns:
            The concurrence of each pair ``(a, b)``, ``a < b``.

        References:
            [EQ-MEAS-DOE-142]. No mathematical equation is evaluated.

        """
        count: Counter[tuple[int, int]] = Counter()
        for block in blocks:  # type: ignore[attr-defined]
            for a, b in itertools.combinations(sorted(block), 2):
                count[(a, b)] += 1
        return count

    def _assert_names_a_changed_pair(
        self,
        original: ThreeClassDesign,
        changed_blocks: list[tuple[int, ...]],
    ) -> tuple[int, int]:
        """Assert the check names a pair whose concurrence was really changed.

        The oracle knows the original partially balanced design: the changed
        pairs are those whose concurrence differs from the original one.
        The offending pair must be one of them and the reference pair must
        not (it carries the unchanged value of its class).

        Args:
            original: The partially balanced design that was perturbed.
            changed_blocks: The perturbed blocks.

        Returns:
            The offending pair.

        References:
            [EQ-MEAS-DOE-142]. No mathematical equation is evaluated.

        """
        before = self._pair_counts(original.blocks)
        after = self._pair_counts(changed_blocks)
        pairs = itertools.combinations(range(original.scheme.v), 2)
        changed = {p for p in pairs if before[p] != after[p]}
        self.assertTrue(changed)
        check = check_three_class(changed_blocks, original.scheme)
        self.assertFalse(check.is_partially_balanced)
        self.assertIsNone(check.parameters)
        assert check.offending_pair is not None
        assert check.reference_pair is not None
        self.assertIn(check.offending_pair, changed)
        self.assertNotIn(check.reference_pair, changed)
        cls = original.scheme.classes
        self.assertEqual(
            cls[check.offending_pair[0]][check.offending_pair[1]],
            cls[check.reference_pair[0]][check.reference_pair[1]],
        )
        return check.offending_pair

    def test_a_swapped_treatment_names_a_changed_pair(self) -> None:
        """Replace one treatment of one block, with the first pair broken too."""
        design = _design("3x4")
        blocks = [list(b) for b in design.blocks]
        # block 0 is the product of (0, 1) and (0, 1): cells 0, 1, 4, 5;
        # replace cell 5 by cell 11, which the block did not hold. The pair
        # (0, 5), the first of class 3, loses a concurrence, so a scan that
        # compares with the first pair of the class would name an untouched
        # pair.
        self.assertEqual(blocks[0], [0, 1, 4, 5])
        blocks[0][3] = 11
        rows = [tuple(b) for b in blocks]
        pair = self._assert_names_a_changed_pair(design, rows)
        check = check_three_class(rows, design.scheme)
        self.assertEqual(check.reference_pair is not None, True)
        self.assertTrue(
            any(f"treatments {pair[0]} and {pair[1]}" in m for m in check.violations)
        )
        with self.assertRaises(ValueError) as caught:
            ThreeClassDesign(design.scheme, tuple(rows))
        self.assertIn(f"treatments {pair[0]} and {pair[1]}", str(caught.exception))

    def test_guide_example_names_a_changed_pair(self) -> None:
        """The 4x5 design with cell 0 of block 0 replaced by cell 19."""
        design = _design("4x5")
        blocks = [list(b) for b in design.blocks]
        self.assertEqual(blocks[0], [0, 1, 2, 5, 6, 7])
        blocks[0][0] = 19
        pair = self._assert_names_a_changed_pair(design, [tuple(b) for b in blocks])
        self.assertEqual(pair, (0, 1))

    def test_a_deviation_away_from_the_first_pair_is_named(self) -> None:
        """A change that leaves the first pair of every class alone."""
        design = _design("3x4")
        blocks = [list(b) for b in design.blocks]
        # the last block holds the cells of rows 1, 2 and columns 2, 3
        self.assertEqual(blocks[-1], [6, 7, 10, 11])
        blocks[-1][0] = 0
        self._assert_names_a_changed_pair(design, [tuple(b) for b in blocks])

    def test_relabelled_treatments_fail_the_scheme(self) -> None:
        """Exchanging two labels of the 3x4 design moves pairs between classes."""
        design = _design("3x4")
        swap = {1: 4, 4: 1}
        blocks = [tuple(swap.get(t, t) for t in b) for b in design.blocks]
        self._assert_names_a_changed_pair(design, blocks)

    def test_relabelling_by_a_scheme_symmetry_is_accepted(self) -> None:
        """Exchanging rows 0 and 1 of the grid keeps the design and the classes."""
        design = _design("3x4")
        swap = {t: (t + 4) % 8 if t < 8 else t for t in range(12)}
        blocks = tuple(tuple(swap[t] for t in b) for b in design.blocks)
        again = ThreeClassDesign(design.scheme, blocks)
        self.assertEqual(again.parameters, design.parameters)
        self.assertEqual(again.variance_factors, design.variance_factors)
        # the transposition of a 3x3 grid exchanges classes 1 and 2
        sq = _design("3x3")
        swap3 = {3 * i + j: 3 * j + i for i in range(3) for j in range(3)}
        moved = ThreeClassDesign(
            sq.scheme, tuple(tuple(swap3[t] for t in b) for b in sq.blocks)
        )
        self.assertEqual(sq.parameters.lambdas, (1, 2, 1))
        self.assertEqual(moved.parameters.lambdas, (2, 1, 1))

    def test_a_scheme_given_as_lists_is_accepted(self) -> None:
        """List fields are stored as tuples, so a design on the scheme works."""
        good = rectangular_scheme(3, 4)
        listed = AssociationScheme(
            good.name,
            good.v,
            [list(row) for row in good.classes],  # type: ignore[arg-type]
            list(good.class_names),  # type: ignore[arg-type]
            list(good.valencies),  # type: ignore[arg-type]
            [  # type: ignore[arg-type]
                SchemeEigenspace(e.name, e.multiplicity, list(e.eigenvalues))  # type: ignore[arg-type]
                for e in good.eigenspaces
            ],
        )
        design = ThreeClassDesign(listed, _design("3x4").blocks)
        self.assertEqual(design.parameters.lambdas, (2, 3, 1))
        self.assertEqual(listed, good)

    def test_zero_valency_or_multiplicity_is_refused(self) -> None:
        """A class with no pairs, or an eigenspace of dimension 0."""
        base = rectangular_scheme(2, 2)
        merged = tuple(tuple(1 if c == 3 else c for c in row) for row in base.classes)
        spaces = (
            SchemeEigenspace("a", 1, (0, -1, 0)),
            SchemeEigenspace("b", 1, (0, 1, 0)),
            SchemeEigenspace("c", 1, (-2, -1, 0)),
        )
        with self.assertRaises(ValueError):
            AssociationScheme(
                "empty class", 4, merged, base.class_names, (2, 1, 0), spaces
            )
        zero = (
            SchemeEigenspace("a", 0, (1, -1, -1)),
            SchemeEigenspace("b", 2, (-1, 1, -1)),
            SchemeEigenspace("c", 1, (-1, -1, 1)),
        )
        with self.assertRaises(ValueError):
            AssociationScheme(
                "zero multiplicity",
                4,
                base.classes,
                base.class_names,
                base.valencies,
                zero,
            )

    def test_a_wrong_table_is_refused_by_the_design(self) -> None:
        """A table with correct traces but wrong eigenvalues cannot be used."""
        good = rectangular_scheme(3, 3)
        rows, cols, inter = good.eigenspaces
        wrong = AssociationScheme(
            "wrong",
            9,
            good.classes,
            good.class_names,
            good.valencies,
            (
                SchemeEigenspace(rows.name, 2, (1, -1, -2)),
                SchemeEigenspace(cols.name, 2, (0, 2, -2)),
                inter,
            ),
        )
        blocks = _design("3x3").blocks
        with self.assertRaises(ValueError) as caught:
            ThreeClassDesign(wrong, blocks)
        self.assertIn("table", str(caught.exception))
        # the correct table still works
        self.assertEqual(ThreeClassDesign(good, blocks).parameters.lambdas, (1, 2, 1))

    def test_structural_refusals(self) -> None:
        """Unequal sizes, repeats, range errors, unequal replication."""
        scheme = rectangular_scheme(2, 2)
        cases = [
            ([(0, 1), (0, 1, 2)], "size"),
            ([(0, 0, 1), (1, 2, 3)], "twice"),
            ([(0, 1), (2, 4)], "integers"),
            ([(0, 1), (2, 3), (0, 3)], "replications"),
            ([], "at least one"),
        ]
        for blocks, word in cases:
            check = check_three_class(blocks, scheme)
            self.assertFalse(check.is_partially_balanced, word)
            self.assertIn(word, " ".join(check.violations))
            if word != "replications":
                self.assertIsNone(check.offending_pair)

    def test_factor_designs_that_are_not_balanced_are_refused(self) -> None:
        """A column design with unequal pair counts gives no rectangular design."""
        unbalanced = [(0, 1), (1, 2), (2, 3)]
        with self.assertRaises(ValueError):
            rectangular_product_design(_pairs(3, 2), 3, unbalanced, 4)
        with self.assertRaises(ValueError):
            cubic_product_design(unbalanced, 4)

    def test_product_blocks_refusals_and_numbering(self) -> None:
        """Mixed radix numbering and invalid factors."""
        blocks = product_blocks([([(0, 2)], 3), ([(1,), (0, 1)], 2)])
        self.assertEqual(blocks, ((1, 5), (0, 1, 4, 5)))
        for bad in (
            [],
            [([], 3)],
            [([(0, 0)], 3)],
            [([(0, 3)], 3)],
            [([()], 3)],
            [([(0, 1.5)], 3), ([(0,)], 2)],
            [([(0, 1)], 2.9), ([(0,)], 2)],
            [([(0, 1)], True), ([(0,)], 2)],
            [([(0,)], 0), ([(0,)], 2)],
        ):
            with self.assertRaises(ValueError):
                product_blocks(bad)  # type: ignore[arg-type]

    def test_blocks_are_normalised_and_given_blocks_are_accepted(self) -> None:
        """Unsorted blocks of a user design give the same parameters."""
        design = _design("3x4")
        shuffled = tuple(tuple(reversed(b)) for b in design.blocks)
        again = ThreeClassDesign(design.scheme, shuffled)
        self.assertEqual(again.blocks, design.blocks)
        self.assertEqual(again.parameters, design.parameters)
        self.assertEqual(again.concurrence_matrix, design.concurrence_matrix)


if __name__ == "__main__":
    unittest.main()
