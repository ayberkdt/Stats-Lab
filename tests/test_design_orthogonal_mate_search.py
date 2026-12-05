"""Tests for the search for orthogonal mates and Graeco-Latin squares of order 10.

No roadmap fixture covers this search; every oracle is named without the
``FX-`` prefix. The independent routes are an enumeration of the transversals
over all permutations of the columns, a separate row-by-row search over the
permutations of the symbols for a mate (compared with the search of the
module for every square of a seeded sample of orders 4, 5 and 6), the
orthogonality count of :func:`uncertis.measurement.design.check_mols` and an exact
recomputation of the analysis of variance sums of squares. Tarry's result for
order 6 is quoted by the module and not re-derived here: the order-6 tests
only check that the search is exhaustive and finds no mate for the squares
it tries.

References:
    [EQ-MEAS-DOE-120], [EQ-MEAS-DOE-121], [EQ-MEAS-DOE-122],
    [EQ-MEAS-DOE-063], [EQ-MEAS-DOE-032].

"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from collections import Counter

from uncertis.measurement.design import (
    analyze_graeco_latin_square,
    check_mols,
    enumerate_transversals,
    find_orthogonal_mate,
    graeco_latin_square,
    graeco_latin_square_search,
    is_graeco_latin_square,
    is_latin_square,
    latin_cycle_switch,
    mols,
    random_latin_square,
    search_graeco_latin_square,
)
from uncertis.measurement.design.blocking.orthogonal_mate_search import (
    ORDER_10_GREEK,
    ORDER_10_LATIN,
    ORDER_10_SEED,
    STATUS_BUDGET,
    STATUS_FOUND,
    STATUS_NO_MATE,
    STATUS_NONE_AMONG_TRIED,
    OrthogonalMateNotFound,
)


def cyclic(n: int) -> tuple[tuple[int, ...], ...]:
    """Return the cyclic Latin square of order ``n``.

    Args:
        n: The order.

    Returns:
        ``L(i, j) = (i + j) mod n``.

    References:
        [EQ-MEAS-DOE-120]. No other equation is evaluated.

    """
    return tuple(tuple((i + j) % n for j in range(n)) for i in range(n))


def random_fill(n: int, seed: int) -> tuple[tuple[int, ...], ...]:
    """Fill a Latin square cell by cell with randomized backtracking.

    This generator is independent of the walk of the module: it reaches
    squares outside the isotopy class of the cyclic square at prime orders.

    Args:
        n: The order.
        seed: Seed of ``random.Random``.

    Returns:
        A Latin square with symbols ``0 .. n - 1``.

    References:
        [EQ-MEAS-DOE-122]. No other equation is evaluated.

    """
    rng = random.Random(seed)
    rows: list[list[int]] = [[-1] * n for _ in range(n)]

    def fill(k: int) -> bool:
        """Fill the cells from number ``k`` on.

        Args:
            k: Row-major index of the next cell.

        Returns:
            Whether the square could be completed.

        References:
            [EQ-MEAS-DOE-122]. No other equation is evaluated.

        """
        if k == n * n:
            return True
        r, c = divmod(k, n)
        options = [
            s
            for s in range(n)
            if s not in rows[r][:c] and all(rows[i][c] != s for i in range(r))
        ]
        rng.shuffle(options)
        for s in options:
            rows[r][c] = s
            if fill(k + 1):
                return True
        rows[r][c] = -1
        return False

    fill(0)
    return tuple(tuple(row) for row in rows)


def brute_transversals(square: tuple[tuple[int, ...], ...]) -> set[tuple[int, ...]]:
    """List the transversals through all permutations of the columns.

    Args:
        square: A Latin square.

    Returns:
        The column tuples ``(c_0, ..., c_{n-1})`` that are permutations with
        distinct symbols ``square[r][c_r]``.

    References:
        [EQ-MEAS-DOE-120]. No other equation is evaluated.

    """
    n = len(square)
    return {
        perm
        for perm in itertools.permutations(range(n))
        if len({square[r][perm[r]] for r in range(n)}) == n
    }


def brute_has_mate(square: tuple[tuple[int, ...], ...]) -> bool:
    """Decide by a row-by-row search whether a Latin square has a mate.

    Rows of the mate are permutations of the symbols chosen one by one so
    that every column and every (square symbol, mate symbol) pair is new;
    it does not use transversals.

    Args:
        square: A Latin square with symbols ``0 .. n - 1``.

    Returns:
        ``True`` when a Latin square orthogonal to ``square`` exists.

    References:
        [EQ-MEAS-DOE-120]. No other equation is evaluated.

    """
    n = len(square)
    perms = list(itertools.permutations(range(n)))

    def extend(row: int, col_sets: list[set[int]], pairs: set[tuple[int, int]]) -> bool:
        """Choose the mate row ``row`` and the following ones.

        Args:
            row: Row to choose.
            col_sets: Symbols of the mate used in each column so far.
            pairs: Symbol pairs used so far.

        Returns:
            Whether the rows from ``row`` on can be completed.

        References:
            [EQ-MEAS-DOE-120]. No other equation is evaluated.

        """
        if row == n:
            return True
        for perm in perms:
            if any(perm[c] in col_sets[c] for c in range(n)):
                continue
            new_pairs = {(square[row][c], perm[c]) for c in range(n)}
            if new_pairs & pairs:
                continue
            for c in range(n):
                col_sets[c].add(perm[c])
            if extend(row + 1, col_sets, pairs | new_pairs):
                return True
            for c in range(n):
                col_sets[c].discard(perm[c])
        return False

    first = tuple(range(n))
    col_sets = [{first[c]} for c in range(n)]
    pairs = {(square[0][c], first[c]) for c in range(n)}
    return extend(1, col_sets, pairs)


class TransversalTests(unittest.TestCase):
    """Transversals of Latin squares against an enumeration over permutations."""

    def test_cyclic_squares_against_permutations(self) -> None:
        """Counts of cyclic squares of orders 3 to 8 equal the permutation count."""
        counts = {}
        for n in range(3, 9):
            listing = enumerate_transversals(cyclic(n))
            self.assertTrue(listing.complete)
            self.assertEqual(set(listing.transversals), brute_transversals(cyclic(n)))
            self.assertEqual(listing.count, len(listing.transversals))
            counts[n] = listing.count
        for n in (4, 6, 8):
            self.assertEqual(counts[n], 0)
        self.assertEqual((counts[3], counts[5], counts[7]), (3, 15, 133))
        for n in (3, 5, 7):
            self.assertGreater(counts[n], 0)

    def test_random_squares_against_permutations(self) -> None:
        """Randomly filled squares of orders 5 to 7 equal the permutation count."""
        for n in (5, 6, 7):
            for seed in range(4):
                square = random_fill(n, seed)
                listing = enumerate_transversals(square)
                self.assertEqual(set(listing.transversals), brute_transversals(square))

    def test_budget_stops_enumeration(self) -> None:
        """A small budget gives an incomplete listing and no exception."""
        listing = enumerate_transversals(random_latin_square(8, seed=3), node_budget=40)
        self.assertFalse(listing.complete)
        self.assertEqual(listing.nodes, 41)

    def test_symbols_may_be_any_hashable(self) -> None:
        """Letters in a first row out of sorted order give the same cells."""
        square = mols(5)[0]
        letters = tuple(tuple("ceadb"[s] for s in row) for row in square)
        self.assertEqual(
            enumerate_transversals(letters).transversals,
            enumerate_transversals(square).transversals,
        )
        result = find_orthogonal_mate(letters)
        self.assertEqual(result.status, STATUS_FOUND)
        self.assertEqual(result.mate, find_orthogonal_mate(square).mate)

    def test_invalid_input(self) -> None:
        """Non-Latin squares, order 1 and negative budgets are refused."""
        with self.assertRaises(ValueError):
            enumerate_transversals(((0, 1), (0, 1)))
        with self.assertRaises(ValueError):
            find_orthogonal_mate(((0,),))
        with self.assertRaises(ValueError):
            find_orthogonal_mate(cyclic(3), node_budget=-1)
        with self.assertRaises(ValueError):
            latin_cycle_switch(cyclic(4), 1, 1, 0)


class MateTests(unittest.TestCase):
    """Mates are partitions into transversals."""

    def test_planted_mates_of_prime_order(self) -> None:
        """The search finds a mate of the finite-field squares of orders 3, 5, 7."""
        for n in (3, 5, 7):
            square = mols(n)[0]
            result = find_orthogonal_mate(square)
            self.assertEqual(result.status, STATUS_FOUND)
            assert result.mate is not None
            self.assertTrue(check_mols([square, result.mate]).orthogonal)
            self.assertEqual(
                check_mols([square, result.mate]).pair_counts[(0, 1)], n * n
            )

    def test_mate_cells_are_transversals(self) -> None:
        """Both directions of the equivalence for the pair of order 5 and 7."""
        for n in (5, 7):
            latin, greek = mols(n)[0], mols(n)[1]
            listing = set(enumerate_transversals(latin).transversals)
            for symbol in range(n):
                cells = tuple(
                    next(c for c in range(n) if greek[r][c] == symbol) for r in range(n)
                )
                self.assertIn(cells, listing)
            result = find_orthogonal_mate(latin)
            assert result.mate is not None
            for symbol in range(n):
                cells = tuple(
                    next(c for c in range(n) if result.mate[r][c] == symbol)
                    for r in range(n)
                )
                self.assertIn(cells, listing)

    def test_agreement_with_row_search_orders_4_5_6(self) -> None:
        """Existence of a mate equals the row-by-row search on seeded squares."""
        for n, sample, with_mate_expected in (
            (4, 12, None),
            (5, 12, None),
            (6, 3, False),
        ):
            statuses = Counter()
            for seed in range(sample):
                square = (
                    random_latin_square(n, seed=seed, steps=60)
                    if n != 5
                    else random_fill(n, seed)
                )
                result = find_orthogonal_mate(square)
                self.assertIn(result.status, (STATUS_FOUND, STATUS_NO_MATE))
                self.assertEqual(
                    result.status == STATUS_FOUND, brute_has_mate(square), (n, seed)
                )
                statuses[result.status] += 1
                if result.status == STATUS_NO_MATE:
                    self.assertTrue(result.exhaustive)
                    self.assertIsNone(result.mate)
                else:
                    self.assertFalse(result.exhaustive)
                    assert result.mate is not None
                    self.assertTrue(is_graeco_latin_square(square, result.mate))
            if with_mate_expected is False:
                self.assertEqual(statuses[STATUS_FOUND], 0)
            else:
                self.assertGreater(statuses[STATUS_FOUND], 0)
            if n == 5:
                self.assertGreater(statuses[STATUS_NO_MATE], 0)

    def test_backtracked_no_mate_against_row_search(self) -> None:
        """A square with 32 transversals and no mate needs backtracking."""
        square = random_fill(6, 74)
        result = find_orthogonal_mate(square)
        self.assertEqual(result.transversal_count, 32)
        self.assertGreater(result.cover_nodes, 1)
        self.assertEqual(result.status, STATUS_NO_MATE)
        self.assertTrue(result.exhaustive)
        self.assertFalse(brute_has_mate(square))

    def test_even_cyclic_squares_have_no_mate(self) -> None:
        """The cyclic squares of even order 2 to 10 have no transversal and no mate."""
        for n in (2, 4, 6, 8, 10):
            result = find_orthogonal_mate(cyclic(n))
            self.assertEqual(result.status, STATUS_NO_MATE, n)
            self.assertTrue(result.exhaustive)
            self.assertEqual(result.transversal_count, 0)
            self.assertEqual(result.cover_nodes, 0)
            self.assertIn("no transversal", result.reason)
            self.assertIsNone(result.mate)

    def test_budget_is_not_nonexistence(self) -> None:
        """A budget stop is a status, in both phases, never an exception."""
        square = ORDER_10_LATIN
        small = find_orthogonal_mate(square, node_budget=50)
        self.assertEqual(small.status, STATUS_BUDGET)
        self.assertFalse(small.exhaustive)
        self.assertIsNone(small.mate)
        self.assertIn("nothing about", small.reason)
        full = find_orthogonal_mate(square)
        self.assertEqual(full.status, STATUS_FOUND)
        self.assertEqual(full.transversal_nodes, 93786)
        late = find_orthogonal_mate(square, node_budget=full.transversal_nodes + 100)
        self.assertEqual(late.status, STATUS_BUDGET)
        self.assertEqual(late.transversal_count, full.transversal_count)
        self.assertGreater(late.cover_nodes, 0)
        self.assertFalse(late.exhaustive)
        exact = find_orthogonal_mate(square, node_budget=full.nodes)
        self.assertEqual(exact.status, STATUS_FOUND)


class StartingSquareTests(unittest.TestCase):
    """Cycle switches keep a Latin square."""

    def test_every_step_keeps_a_latin_square(self) -> None:
        """Sixty single steps of orders 7 and 10 are Latin and change the square."""
        for n in (7, 10):
            rng = random.Random(11)
            square = cyclic(n)
            for _ in range(60):
                a, b = rng.sample(range(n), 2)
                new = latin_cycle_switch(square, a, b, rng.randrange(n))
                self.assertTrue(is_latin_square(new))
                self.assertNotEqual(new, square)
                self.assertEqual({r for r in range(n) if new[r] != square[r]}, {a, b})
                square = new

    def test_walk_is_reproducible(self) -> None:
        """The same seed gives the same square, other seeds other squares."""
        first = random_latin_square(10, seed=5)
        self.assertEqual(first, random_latin_square(10, seed=5))
        self.assertNotEqual(first, random_latin_square(10, seed=6))
        self.assertEqual(random_latin_square(10, seed=5, steps=0), cyclic(10))
        self.assertTrue(is_latin_square(first))


class OrderTenTests(unittest.TestCase):
    """The stored pair of order 10 and the rerun of the search."""

    def test_stored_pair_is_graeco_latin(self) -> None:
        """The stored pair: Latin, 100 distinct ordered pairs, check_mols."""
        check = check_mols([ORDER_10_LATIN, ORDER_10_GREEK])
        self.assertTrue(check.all_latin)
        self.assertTrue(check.orthogonal)
        self.assertEqual(check.pair_counts[(0, 1)], 100)
        counts = Counter(
            (ORDER_10_LATIN[i][j], ORDER_10_GREEK[i][j])
            for i in range(10)
            for j in range(10)
        )
        self.assertEqual(len(counts), 100)
        self.assertEqual(set(counts.values()), {1})
        self.assertEqual(set(counts), set(itertools.product(range(10), repeat=2)))
        self.assertEqual(
            graeco_latin_square_search(10), (ORDER_10_LATIN, ORDER_10_GREEK)
        )

    def test_rerun_from_seed(self) -> None:
        """The documented seed finds the stored pair as square 1 of the sequence."""
        record = search_graeco_latin_square(10, seed=0, max_squares=10)
        self.assertEqual(record.status, STATUS_FOUND)
        self.assertEqual(record.square_index, 1)
        self.assertEqual(record.squares_tried, 2)
        self.assertEqual(record.outcomes, (STATUS_NO_MATE, STATUS_FOUND))
        self.assertEqual(record.transversal_counts, (796, 844))
        self.assertEqual(record.latin, ORDER_10_LATIN)
        self.assertEqual(record.greek, ORDER_10_GREEK)
        self.assertEqual(random_latin_square(10, seed=ORDER_10_SEED), ORDER_10_LATIN)

    def test_rerun_from_stored_square(self) -> None:
        """The stored first square has 844 transversals and a mate."""
        result = find_orthogonal_mate(ORDER_10_LATIN)
        self.assertEqual(result.status, STATUS_FOUND)
        self.assertEqual(result.transversal_count, 844)
        assert result.mate is not None
        self.assertTrue(is_graeco_latin_square(ORDER_10_LATIN, result.mate))
        self.assertEqual(result.mate, ORDER_10_GREEK)
        listing = set(enumerate_transversals(ORDER_10_LATIN).transversals)
        for symbol in range(10):
            cells = tuple(
                next(c for c in range(10) if ORDER_10_GREEK[r][c] == symbol)
                for r in range(10)
            )
            self.assertIn(cells, listing)

    def test_four_way_analysis_accepts_the_pair(self) -> None:
        """The analysis of variance runs and splits an additive response exactly."""
        n = 10
        rng = random.Random(2)
        row_eff = [rng.uniform(-1, 1) for _ in range(n)]
        col_eff = [rng.uniform(-1, 1) for _ in range(n)]
        lat_eff = [rng.uniform(-1, 1) for _ in range(n)]
        gre_eff = [rng.uniform(-1, 1) for _ in range(n)]
        latin, greek = ORDER_10_LATIN, ORDER_10_GREEK
        response = [
            [
                row_eff[i] + col_eff[j] + lat_eff[latin[i][j]] + gre_eff[greek[i][j]]
                for j in range(n)
            ]
            for i in range(n)
        ]
        fit = analyze_graeco_latin_square(latin, greek, response)
        self.assertEqual(fit.n, 10)
        self.assertEqual(fit.df_error, 63)
        self.assertLess(fit.ss_error, 1e-12 * fit.ss_total)
        grand = math.fsum(math.fsum(r) for r in response) / 100
        ss_latin = 10 * math.fsum(
            (
                math.fsum(
                    response[i][j]
                    for i in range(n)
                    for j in range(n)
                    if latin[i][j] == s
                )
                / n
                - grand
            )
            ** 2
            for s in range(n)
        )
        self.assertLess(abs(fit.ss_latin - ss_latin), 1e-12 * ss_latin)
        noisy = [[v + rng.gauss(0.0, 0.3) for v in row] for row in response]
        fit2 = analyze_graeco_latin_square(latin, greek, noisy)
        self.assertGreater(fit2.ss_error, 0.0)
        self.assertTrue(0.0 <= fit2.p_latin <= 1.0)
        self.assertTrue(0.0 <= fit2.p_greek <= 1.0)


class OrderSixAndFourteenTests(unittest.TestCase):
    """Order 6 is exhaustive without a mate, order 14 is reported by its budget."""

    def test_order_six_squares_have_no_mate(self) -> None:
        """Thirty seeded squares: exhaustive, no mate."""
        with_transversals = 0
        for seed in range(30):
            square = random_latin_square(6, seed=seed)
            result = find_orthogonal_mate(square)
            self.assertEqual(result.status, STATUS_NO_MATE, seed)
            self.assertTrue(result.exhaustive)
            if result.transversal_count >= 6:
                with_transversals += 1
                self.assertGreater(result.cover_nodes, 0)
        self.assertGreater(with_transversals, 0)

    def test_order_six_search_record(self) -> None:
        """The search over squares of order 6 reports none among those tried."""
        record = search_graeco_latin_square(6, seed=0, max_squares=8)
        self.assertEqual(record.status, STATUS_NONE_AMONG_TRIED)
        self.assertEqual(record.outcomes, (STATUS_NO_MATE,) * 8)
        self.assertIsNone(record.latin)
        self.assertIn("no statement about other squares", record.reason)
        with self.assertRaises(ValueError) as caught:
            graeco_latin_square_search(6)
        self.assertIn("Tarry", str(caught.exception))
        with self.assertRaises(ValueError):
            graeco_latin_square_search(2)

    def test_order_fourteen_stops_by_budget(self) -> None:
        """A small budget on order 14 is an explicit status and a distinct error."""
        square = random_latin_square(14, seed=0)
        result = find_orthogonal_mate(square, node_budget=100_000)
        self.assertEqual(result.status, STATUS_BUDGET)
        self.assertFalse(result.exhaustive)
        self.assertIsNone(result.mate)
        with self.assertRaises(OrthogonalMateNotFound) as caught:
            graeco_latin_square_search(14, max_squares=1, node_budget=20_000)
        self.assertIn("nothing about existence", str(caught.exception))
        self.assertNotIsInstance(caught.exception, ValueError)

    def test_other_orders_delegate(self) -> None:
        """Orders that are not 2 modulo 4 come from the direct product."""
        self.assertEqual(graeco_latin_square_search(12), graeco_latin_square(12))
        self.assertEqual(graeco_latin_square_search(5), graeco_latin_square(5))


if __name__ == "__main__":
    unittest.main()
