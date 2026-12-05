"""Tests for mixed-level generalized aberration and the Hadamard search.

The roadmap fixture ``FX-07-PB12`` (the 12-run cyclic Plackett-Burman design,
generator row ``1 1 -1 1 1 1 -1 -1 -1 1 -1``) is used as one Hadamard matrix of
order 12. Every other oracle is named without the ``FX-`` prefix and is
recomputed here by a route independent of the code under test:

* the pattern from contrasts against a naive enumeration written in this file
  with Helmert contrasts (the code uses orthogonal polynomials);
* invariance to level relabelling and to a random orthogonal rotation of the
  contrasts of every factor;
* the two-level pattern against
  :mod:`uncertis.measurement.design.factorial.word_length_pattern`;
* regular ``p``-level fractions against the words of the defining contrast
  subgroup, found by testing every vector of ``GF(p)^k`` against every run;
* the identity ``n^2 (1 + sum_s A_s) = (prod_j s_j) sum_g m_g^2``, derived in
  the record of [EQ-MEAS-DOE-101];
* Hadamard matrices against a matrix product written here and, for
  Sylvester, against ``(-1)^popcount(i & j)``;
* the subset search against a direct enumeration of column products with exact
  fractions on the 12-run and 16-run cases, and the 16-run Sylvester search
  against the regular minimum aberration of
  :func:`uncertis.measurement.design.factorial.two_level.minimum_aberration`;
* the exchange search against the exhaustive optimum.

References:
    [EQ-MEAS-DOE-100], [EQ-MEAS-DOE-101], [EQ-MEAS-DOE-102],
    [EQ-MEAS-DOE-103], [EQ-MEAS-DOE-104].

"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from collections import Counter
from fractions import Fraction

from uncertis.measurement.design import (
    column_subset_pattern,
    generalized_word_length_pattern,
    hadamard_columns,
    hadamard_matrix,
    is_hadamard,
    minimum_aberration_hadamard,
    mixed_exact_pattern,
    mixed_word_length_pattern,
    orthonormal_contrasts,
    projection_aberration_ranking,
)
from uncertis.measurement.design.factorial.two_level import minimum_aberration

FX_07_PB12_GENERATOR = [1, 1, -1, 1, 1, 1, -1, -1, -1, 1, -1]

# ----------------------------------------------------------------------
# Independent helpers (no call to the code under test)
# ----------------------------------------------------------------------


def helmert(s: int) -> list[list[float]]:
    """Return orthonormal Helmert contrasts of an ``s``-level factor.

    Args:
        s: Number of levels.

    Returns:
        ``s - 1`` rows with mean zero and mean square one.

    References:
        [EQ-MEAS-DOE-100]. No equation of the package is used.

    """
    rows = []
    for a in range(1, s):
        raw = [
            1.0 if level < a else (-float(a) if level == a else 0.0)
            for level in range(s)
        ]
        scale = math.sqrt(sum(v * v for v in raw) / s)
        rows.append([v / scale for v in raw])
    return rows


def naive_pattern(
    design: list[list[int]], levels: list[int], contrasts: list[list[list[float]]]
) -> list[float]:
    """Return the pattern by a plain enumeration of sets and contrasts.

    Args:
        design: Level codes.
        levels: Number of levels per column.
        contrasts: Contrast rows per column.

    Returns:
        ``(A_1, ..., A_k)``.

    References:
        [EQ-MEAS-DOE-100]. No equation of the package is used.

    """
    n = len(design)
    k = len(levels)
    out = []
    for size in range(1, k + 1):
        total = 0.0
        for subset in itertools.combinations(range(k), size):
            for pick in itertools.product(*[range(levels[j] - 1) for j in subset]):
                acc = 0.0
                for row in design:
                    term = 1.0
                    for j, a in zip(subset, pick, strict=True):
                        term *= contrasts[j][a][row[j]]
                    acc += term
                total += acc * acc
        out.append(total / (n * n))
    return out


def random_orthogonal(m: int, rng: random.Random) -> list[list[float]]:
    """Return a random orthogonal ``m x m`` matrix by Gram-Schmidt.

    Args:
        m: Dimension.
        rng: Random source.

    Returns:
        Orthogonal matrix as rows.

    References:
        [EQ-MEAS-DOE-100]. No equation of the package is used.

    """
    rows: list[list[float]] = []
    while len(rows) < m:
        v = [rng.gauss(0.0, 1.0) for _ in range(m)]
        for r in rows:
            d = sum(a * b for a, b in zip(v, r, strict=True))
            v = [a - d * b for a, b in zip(v, r, strict=True)]
        norm = math.sqrt(sum(a * a for a in v))
        if norm > 1e-6:
            rows.append([a / norm for a in v])
    return rows


def close(a: float, b: float, tol: float = 1e-12) -> bool:
    """Return whether two numbers agree to a relative tolerance.

    Args:
        a: First number.
        b: Second number.
        tol: Relative tolerance with the same absolute floor.

    Returns:
        ``True`` when ``|a - b| <= tol max(1, |a|, |b|)``.

    References:
        [EQ-MEAS-DOE-100]. No equation of the package is used.

    """
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def gf_words(design: list[list[int]], p: int) -> Counter[int]:
    """Count the nonzero words of a regular fraction by weight.

    A word is a vector ``w`` of ``GF(p)^k`` with ``w . x = 0`` modulo ``p``
    for every run ``x``; ``w`` and its multiples are separate vectors.

    Args:
        design: Level codes ``0 .. p - 1``.
        p: Prime number of levels.

    Returns:
        Number of nonzero vectors ``w`` by their number of nonzero entries.

    References:
        [EQ-MEAS-DOE-101]. No equation of the package is used.

    """
    k = len(design[0])
    out: Counter[int] = Counter()
    for w in itertools.product(range(p), repeat=k):
        if any(w) and all(
            sum(a * b for a, b in zip(w, x, strict=True)) % p == 0 for x in design
        ):
            out[sum(1 for a in w if a)] += 1
    return out


def mat_is_hadamard(h: tuple[tuple[int, ...], ...]) -> bool:
    """Check ``H H' = N I`` by a plain triple loop.

    Args:
        h: Matrix.

    Returns:
        ``True`` for a Hadamard matrix.

    References:
        [EQ-MEAS-DOE-102]. No equation of the package is used.

    """
    n = len(h)
    for i in range(n):
        for j in range(n):
            dot = sum(h[i][t] * h[j][t] for t in range(n))
            if dot != (n if i == j else 0):
                return False
    return all(x in (-1, 1) for r in h for x in r)


def brute_subsets(
    cols: tuple[tuple[int, ...], ...], k: int
) -> Counter[tuple[Fraction, ...]]:
    """Return every pattern of ``k`` columns with its count, by column products.

    Args:
        cols: Candidate columns.
        k: Number chosen.

    Returns:
        Map from the exact pattern to the number of subsets.

    References:
        [EQ-MEAS-DOE-103]. No equation of the package is used.

    """
    n = len(cols[0])
    out: Counter[tuple[Fraction, ...]] = Counter()
    for subset in itertools.combinations(range(len(cols)), k):
        sums = [0] * (k + 1)
        for size in range(1, k + 1):
            for sub in itertools.combinations(subset, size):
                j = sum(math.prod(cols[c][i] for c in sub) for i in range(n))
                sums[size] += j * j
        out[tuple(Fraction(sums[s], n * n) for s in range(1, k + 1))] += 1
    return out


def total_identity(design: list[list[int]], levels: list[int]) -> tuple[int, int]:
    """Return both sides of ``n^2 (1 + sum A) = prod(s_j) sum m_g^2``.

    Args:
        design: Level codes.
        levels: Levels per column.

    Returns:
        Left and right sides as integers after multiplying by nothing.

    References:
        [EQ-MEAS-DOE-101]. No equation of the package is used.

    """
    n = len(design)
    exact = mixed_exact_pattern(design, levels)
    left = (n * n) * (1 + sum(exact))
    mult = Counter(tuple(r) for r in design)
    right = math.prod(levels) * sum(m * m for m in mult.values())
    assert left.denominator == 1
    return int(left), right


L9 = [[a, b, (a + b) % 3, (a + 2 * b) % 3] for a in range(3) for b in range(3)]
PB12_COLS = [[FX_07_PB12_GENERATOR[(j - i) % 11] for j in range(11)] for i in range(11)]
PB12_MATRIX = tuple(
    tuple([1] + r) for r in PB12_COLS + [[-1] * 11]
)  # FX-07-PB12 plus the constant column


class TestOrthonormalContrasts(unittest.TestCase):
    """Properties of the default contrasts [EQ-MEAS-DOE-100]."""

    def test_orthonormal(self) -> None:
        """Mean zero and mean square one, orthogonal, for 2 to 7 levels."""
        for s in range(2, 8):
            c = orthonormal_contrasts(s)
            self.assertEqual(len(c), s - 1)
            for a, ra in enumerate(c):
                self.assertLess(abs(sum(ra)), 1e-12)
                for b, rb in enumerate(c):
                    dot = sum(x * y for x, y in zip(ra, rb, strict=True)) / s
                    self.assertTrue(close(dot, 1.0 if a == b else 0.0, 1e-12))

    def test_two_levels_are_signs(self) -> None:
        """Two levels give the contrast minus one and plus one."""
        (row,) = orthonormal_contrasts(2)
        self.assertTrue(close(row[0], -1.0) and close(row[1], 1.0))

    def test_refusals(self) -> None:
        """Bad numbers of levels are refused."""
        for bad in (1, 0, True, 2.0):
            with self.assertRaises(ValueError):
                orthonormal_contrasts(bad)  # type: ignore[arg-type]


class TestMixedPattern(unittest.TestCase):
    """The mixed-level pattern against independent routes."""

    def designs(self) -> list[tuple[list[list[int]], list[int]]]:
        """Return small designs, regular or not, with repeated rows.

        Returns:
            Pairs of design and levels.

        References:
            [EQ-MEAS-DOE-100]. No mathematical equation is evaluated.

        """
        rng = random.Random(20261203)
        out = [(L9, [3, 3, 3, 3])]
        mixed = [
            [a, b, c, (a + b + c) % 2]
            for a in range(2)
            for b in range(3)
            for c in range(2)
        ]
        out.append((mixed, [2, 3, 2, 2]))
        out.append(
            ([[rng.randrange(s) for s in (2, 3, 4)] for _ in range(10)], [2, 3, 4])
        )
        out.append(
            ([[rng.randrange(s) for s in (3, 3, 2, 4)] for _ in range(7)], [3, 3, 2, 4])
        )
        out.append(([[0, 0], [0, 0], [1, 2], [1, 2], [0, 2]], [2, 3]))
        return out

    def test_against_naive_helmert_enumeration(self) -> None:
        """The pattern equals the naive enumeration with other contrasts."""
        for design, levels in self.designs():
            got = mixed_word_length_pattern(design, levels)
            want = naive_pattern(design, levels, [helmert(s) for s in levels])
            for a, b in zip(got.pattern, want, strict=True):
                self.assertTrue(close(a, b, 1e-12), (a, b))

    def test_exact_form_equals_contrast_form(self) -> None:
        """The coincidence form agrees with the contrast form at 1e-12."""
        for design, levels in self.designs():
            got = mixed_word_length_pattern(design, levels)
            for a, f in zip(got.pattern, got.exact_pattern, strict=True):
                self.assertTrue(close(a, float(f), 1e-12))

    def test_invariance_to_relabelling_and_rotation(self) -> None:
        """Level permutations and orthogonal rotations leave the pattern."""
        rng = random.Random(7)
        for design, levels in self.designs():
            base = mixed_word_length_pattern(design, levels)
            perms = [rng.sample(range(s), s) for s in levels]
            relabelled = [[perms[j][x] for j, x in enumerate(r)] for r in design]
            other = mixed_word_length_pattern(relabelled, levels)
            self.assertEqual(other.exact_pattern, base.exact_pattern)
            for a, b in zip(other.pattern, base.pattern, strict=True):
                self.assertTrue(close(a, b, 1e-12))
            rotated = []
            for s in levels:
                q = random_orthogonal(s - 1, rng)
                c = orthonormal_contrasts(s)
                rotated.append(
                    [
                        [
                            sum(q[a][b] * c[b][lv] for b in range(s - 1))
                            for lv in range(s)
                        ]
                        for a in range(s - 1)
                    ]
                )
            rot = mixed_word_length_pattern(design, levels, contrasts=rotated)
            for a, b in zip(rot.pattern, base.pattern, strict=True):
                self.assertTrue(close(a, b, 1e-12))

    def test_two_level_equals_nonregular_aberration(self) -> None:
        """For two levels the pattern is that of the two-level module."""
        rng = random.Random(11)
        cases = [[list(r[1:7]) for r in PB12_MATRIX]]
        cases.append([[rng.choice((-1, 1)) for _ in range(5)] for _ in range(8)])
        for signs in cases:
            codes = [[(x + 1) // 2 for x in r] for r in signs]
            got = mixed_word_length_pattern(codes, [2] * len(codes[0]))
            ref = generalized_word_length_pattern(signs)
            self.assertEqual(got.exact_pattern, ref.exact_pattern)
            for a, b in zip(got.pattern, ref.pattern, strict=True):
                self.assertTrue(close(a, b, 1e-12))
            self.assertEqual(got.strength, ref.strength)

    def test_regular_prime_level_fractions(self) -> None:
        """For a regular p-level fraction A_s counts the nonzero words."""
        designs = {
            3: [
                [
                    [a, b, (a + b) % 3, (a + 2 * b) % 3]
                    for a in range(3)
                    for b in range(3)
                ],
                [
                    [a, b, c, (a + b + c) % 3, (a + 2 * b + c) % 3]
                    for a in range(3)
                    for b in range(3)
                    for c in range(3)
                ],
                [
                    [a, b, c, (a + b) % 3, (b + c) % 3, (a + 2 * c) % 3]
                    for a in range(3)
                    for b in range(3)
                    for c in range(3)
                ],
            ],
            5: [[[a, b, (a + b) % 5] for a in range(5) for b in range(5)]],
        }
        for p, family in designs.items():
            for design in family:
                got = mixed_word_length_pattern(design, [p] * len(design[0]))
                words = gf_words(design, p)
                for s, a in enumerate(got.exact_pattern, start=1):
                    self.assertEqual(a, words.get(s, 0))
                    self.assertTrue(close(got.pattern[s - 1], words.get(s, 0)))
                    # ordinary count of words {w, 2w, ...} is A_s / (p - 1)
                    self.assertEqual(words.get(s, 0) % (p - 1), 0)
        l9 = mixed_word_length_pattern(L9, [3, 3, 3, 3])
        self.assertEqual(l9.exact_pattern, (0, 0, 8, 0))
        self.assertEqual(l9.strength, 2)

    def test_total_identity(self) -> None:
        """n^2 (1 + sum A) = prod(s_j) sum m_g^2, exactly."""
        for design, levels in self.designs():
            left, right = total_identity(design, levels)
            self.assertEqual(left, right)

    def test_full_factorial_has_zero_pattern(self) -> None:
        """A full factorial has every A_s zero and strength k."""
        full = [list(r) for r in itertools.product(range(2), range(3), range(2))]
        got = mixed_word_length_pattern(full, [2, 3, 2])
        self.assertTrue(all(a == 0 for a in got.exact_pattern))
        self.assertEqual(got.strength, 3)

    def test_unbalanced_column_shows_in_a1(self) -> None:
        """An unbalanced three-level column has A_1 above zero."""
        got = mixed_word_length_pattern([[0], [0], [1], [2]], [3])
        self.assertGreater(got.exact_pattern[0], 0)
        self.assertEqual(got.strength, 0)

    def test_level_never_used(self) -> None:
        """An unused level counts as a level when given, not when inferred."""
        design = [[0], [1], [0], [1]]
        given = mixed_word_length_pattern(design, [3])
        inferred = mixed_word_length_pattern(design)
        self.assertGreater(given.exact_pattern[0], 0)
        self.assertEqual(inferred.exact_pattern[0], 0)

    def test_refusals(self) -> None:
        """Invalid designs, levels and contrasts are refused."""
        with self.assertRaises(ValueError):
            mixed_word_length_pattern([])
        with self.assertRaises(ValueError):
            mixed_word_length_pattern([[0, 1], [1]])
        with self.assertRaises(ValueError):
            mixed_word_length_pattern([[0, -1]])
        with self.assertRaises(ValueError):
            mixed_word_length_pattern([[0, 1.5]])
        with self.assertRaises(ValueError):
            mixed_word_length_pattern([[0, 3]], [2, 3])
        with self.assertRaises(ValueError):
            mixed_word_length_pattern([[0, 3]], [2])
        with self.assertRaises(ValueError):
            mixed_word_length_pattern([[0, 1]], [2, 1])
        with self.assertRaises(ValueError):
            mixed_word_length_pattern([[0, 1]] * 3, max_factors=1)
        bad = [[[1.0, 2.0]], [[1.0, -1.0]]]
        with self.assertRaises(ValueError):
            mixed_word_length_pattern([[0, 1]], [2, 2], contrasts=bad)
        with self.assertRaises(ValueError):
            mixed_word_length_pattern([[0, 1]], [2, 2], contrasts=[[[1.0, -1.0]]])
        with self.assertRaises(ValueError):
            mixed_word_length_pattern(
                [[0, 1]], [2, 2], contrasts=[[[1.0, 1.0]], [[1.0, -1.0]]]
            )


class TestHadamard(unittest.TestCase):
    """Hadamard constructions [EQ-MEAS-DOE-102]."""

    def test_orders_are_hadamard(self) -> None:
        """Every constructible order passes an independent product check."""
        for n in (1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44):
            h = hadamard_matrix(n)
            self.assertEqual(len(h), n)
            self.assertTrue(mat_is_hadamard(h), n)
            self.assertTrue(is_hadamard(h))

    def test_named_kinds(self) -> None:
        """Each construction works where its condition holds."""
        for kind, n in (
            ("sylvester", 16),
            ("paley1", 12),
            ("paley1", 20),
            ("paley2", 28),
            ("paley2", 36),
            ("double", 40),
        ):
            self.assertTrue(mat_is_hadamard(hadamard_matrix(n, kind)), (kind, n))

    def test_sylvester_entries(self) -> None:
        """Sylvester entries are (-1) to the number of common bits."""
        h = hadamard_matrix(16, "sylvester")
        for i in range(16):
            for j in range(16):
                self.assertEqual(h[i][j], -1 if (i & j).bit_count() % 2 else 1)

    def test_fx_07_pb12_is_hadamard(self) -> None:
        """FX-07-PB12 with a constant column is a Hadamard matrix of order 12."""
        self.assertTrue(mat_is_hadamard(PB12_MATRIX))

    def test_refusals(self) -> None:
        """Orders without a construction and bad kinds are refused."""
        for n, kind in (
            (14, "auto"),
            (12, "sylvester"),
            (13, "paley1"),
            (16, "paley1"),
        ):
            with self.assertRaises(ValueError):
                hadamard_matrix(n, kind)
        with self.assertRaises(ValueError):
            hadamard_matrix(12, "nope")
        with self.assertRaises(ValueError):
            hadamard_matrix(0)
        with self.assertRaises(ValueError):
            hadamard_matrix(2, "double")
        self.assertFalse(is_hadamard([[1, 1], [1, 1]]))
        self.assertFalse(is_hadamard([[1, 2], [1, -1]]))
        self.assertFalse(is_hadamard([]))
        with self.assertRaises(ValueError):
            hadamard_columns([[1, 1], [1, 1]])
        with self.assertRaises(ValueError):
            hadamard_columns(hadamard_matrix(4), base=4)

    def test_columns_are_balanced_and_orthogonal(self) -> None:
        """The candidate columns are balanced and pairwise orthogonal."""
        for base in (0, 3):
            cols = hadamard_columns(hadamard_matrix(12), base)
            self.assertEqual(len(cols), 11)
            for a, b in itertools.combinations(cols, 2):
                self.assertEqual(sum(x * y for x, y in zip(a, b, strict=True)), 0)
            for a in cols:
                self.assertEqual(sum(a), 0)


class TestSubsetSearch(unittest.TestCase):
    """The column-subset search [EQ-MEAS-DOE-103], [EQ-MEAS-DOE-104]."""

    def test_subset_pattern_equals_two_level_module(self) -> None:
        """The XOR form equals the enumeration of the two-level module."""
        cols = hadamard_columns(hadamard_matrix(16))
        rng = random.Random(5)
        for k in (3, 5, 7):
            subset = sorted(rng.sample(range(15), k))
            design = [[cols[c][i] for c in subset] for i in range(16)]
            ref = generalized_word_length_pattern(design)
            self.assertEqual(column_subset_pattern(cols, subset), ref.exact_pattern)

    def test_exhaustive_12_run_against_direct_enumeration(self) -> None:
        """Both 12-run matrices: minimum, count and table equal the brute force."""
        cyclic = hadamard_columns(PB12_MATRIX)
        paley = hadamard_columns(hadamard_matrix(12))
        for k in range(3, 9):
            brute = brute_subsets(cyclic, k)
            best = min(brute)
            for matrix in (PB12_MATRIX, hadamard_matrix(12)):
                got = minimum_aberration_hadamard(matrix, k, method="exhaustive")
                self.assertEqual(got.pattern, best)
                self.assertEqual(got.optimal_count, brute[best])
                self.assertEqual(
                    dict(got.distinct_patterns), dict(brute), (k, matrix is PB12_MATRIX)
                )
        self.assertEqual(len(paley), 11)

    def test_exhaustive_12_run_values(self) -> None:
        """K = 5: 396 subsets with A_3 = 10/9 and A_4 = 5/9, 66 with A_5 = 4/9."""
        got = minimum_aberration_hadamard(PB12_MATRIX, 5)
        self.assertEqual(got.pattern, (0, 0, Fraction(10, 9), Fraction(5, 9), 0))
        self.assertEqual(got.optimal_count, 396)
        self.assertEqual(
            dict(got.distinct_patterns)[
                (0, 0, Fraction(10, 9), Fraction(5, 9), Fraction(4, 9))
            ],
            66,
        )

    def test_exhaustive_16_run_against_direct_enumeration(self) -> None:
        """Sylvester 16: k = 4 and 5 equal the enumeration of column products."""
        cols = hadamard_columns(hadamard_matrix(16))
        for k in (4, 5):
            brute = brute_subsets(cols, k)
            got = minimum_aberration_hadamard(hadamard_matrix(16), k)
            self.assertEqual(got.pattern, min(brute))
            self.assertEqual(got.optimal_count, brute[min(brute)])
            self.assertEqual(dict(got.distinct_patterns), dict(brute))

    def test_16_run_equals_regular_minimum_aberration(self) -> None:
        """Sylvester columns give the regular 2^(k-(k-4)) minimum aberration."""
        for k in range(5, 9):
            got = minimum_aberration_hadamard(hadamard_matrix(16), k)
            reg = minimum_aberration(k, k - 4)
            self.assertEqual(got.pattern, tuple(Fraction(a) for a in reg.aberration))

    def test_result_design_pattern_and_projections(self) -> None:
        """The returned design reproduces its pattern and its projections."""
        got = minimum_aberration_hadamard(PB12_MATRIX, 5)
        ref = generalized_word_length_pattern(got.design)
        self.assertEqual(ref.exact_pattern, got.pattern)
        self.assertEqual(ref.strength, 2)
        for size, want in (
            (3, (0, 0, Fraction(1, 9))),
            (4, (0, 0, Fraction(4, 9), Fraction(1, 9))),
        ):
            ranking = projection_aberration_ranking(got.design, size)
            self.assertTrue(all(p.pattern.exact_pattern == want for p in ranking))
        g16 = minimum_aberration_hadamard(hadamard_matrix(16), 5)
        self.assertEqual(g16.pattern[-1], 1)
        for p in projection_aberration_ranking(g16.design, 4):
            self.assertTrue(all(a == 0 for a in p.pattern.exact_pattern))
        self.assertEqual(
            len(set(map(tuple, g16.design))), 16
        )  # the 5 columns have 16 distinct runs

    def test_normalizing_column_does_not_change_the_12_run_table(self) -> None:
        """The order-12 matrix is unique up to equivalence: every base agrees."""
        ref = minimum_aberration_hadamard(PB12_MATRIX, 5).distinct_patterns
        for base in range(12):
            got = minimum_aberration_hadamard(PB12_MATRIX, 5, base=base)
            self.assertEqual(got.distinct_patterns, ref)

    def test_exchange_reaches_exhaustive_optimum(self) -> None:
        """The swap search equals the exhaustive minimum on the small cases."""
        for n, ks in ((12, range(3, 10)), (16, range(4, 10)), (20, (5, 6))):
            h = hadamard_matrix(n)
            for k in ks:
                exact = minimum_aberration_hadamard(h, k, method="exhaustive")
                swap = minimum_aberration_hadamard(
                    h, k, method="exchange", restarts=6, seed=3
                )
                self.assertEqual(swap.method, "exchange")
                self.assertIsNone(swap.optimal_count)
                self.assertEqual(swap.pattern, exact.pattern, (n, k))
                self.assertEqual(
                    column_subset_pattern(hadamard_columns(h), swap.subset),
                    swap.pattern,
                )

    def test_exchange_never_beats_the_optimum_and_is_seeded(self) -> None:
        """One restart gives a pattern at least the optimum, repeatable by seed."""
        h = hadamard_matrix(16)
        exact = minimum_aberration_hadamard(h, 7)
        for seed in range(5):
            one = minimum_aberration_hadamard(
                h, 7, method="exchange", restarts=1, seed=seed
            )
            self.assertGreaterEqual(one.pattern, exact.pattern)
            again = minimum_aberration_hadamard(
                h, 7, method="exchange", restarts=1, seed=seed
            )
            self.assertEqual(one.subset, again.subset)

    def test_larger_orders_by_exchange(self) -> None:
        """Orders 28 and 36 by exchange: balanced, orthogonal, strength 2."""
        for n in (28, 36):
            got = minimum_aberration_hadamard(hadamard_matrix(n), 6, restarts=4, seed=1)
            self.assertEqual(
                got.method,
                "exhaustive" if math.comb(n - 1, 6) <= 200_000 else "exchange",
            )
            ref = generalized_word_length_pattern(got.design)
            self.assertEqual(ref.exact_pattern, got.pattern)
            self.assertEqual(ref.strength, 2)

    def test_auto_switches_method(self) -> None:
        """Auto is exhaustive below the limit and exchange above it."""
        h = hadamard_matrix(12)
        self.assertEqual(minimum_aberration_hadamard(h, 4).method, "exhaustive")
        self.assertEqual(
            minimum_aberration_hadamard(h, 4, max_subsets=10, restarts=2).method,
            "exchange",
        )

    def test_refusals(self) -> None:
        """Invalid arguments are refused."""
        h = hadamard_matrix(12)
        for kwargs in (
            {"k": 0},
            {"k": 12},
            {"k": 3, "method": "x"},
            {"k": 3, "restarts": 0},
            {"k": 5, "method": "exhaustive", "max_subsets": 10},
            {"k": 3, "base": 12},
        ):
            with self.assertRaises(ValueError):
                minimum_aberration_hadamard(h, **kwargs)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            column_subset_pattern([[1, -1], [1, 1]], [0, 0])
        with self.assertRaises(ValueError):
            column_subset_pattern([[1, -1], [1, 1]], [])
        with self.assertRaises(ValueError):
            column_subset_pattern([[1, -1], [1]], [0])
        with self.assertRaises(ValueError):
            column_subset_pattern([[1, 2]], [0])


if __name__ == "__main__":
    unittest.main()
