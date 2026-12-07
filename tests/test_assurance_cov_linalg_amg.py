"""Guard branches of the smoothed-aggregation AMG setup routines.

The expected values are derived by hand in each docstring: the greedy
aggregation of a four-node pattern, and the prolongator
``P = (I - omega D^-1 A) T`` of a 2 x 2 matrix with one aggregate, for which
``A T = (1, 1)^T`` and ``D^-1 = 1/2`` give ``P = 1 - omega / 2`` in each row.

References:
    [EQ-LINALG-AMG-001], [EQ-LINALG-AMG-002]. Every case names the closed
    form it checks.

"""

from __future__ import annotations

import unittest

from uncertis.numerics.linalg.amg import (
    amg_aggregate,
    amg_strength_of_connection,
    smoothed_aggregation_amg,
)
from uncertis.numerics.linalg.sparse import CSRMatrix


def _pair_matrix() -> CSRMatrix:
    """Return ``[[2, -1], [-1, 2]]`` in CSR form.

    References:
        [EQ-LINALG-AMG-001]. A single strong connection joins both nodes.

    """
    return CSRMatrix((2, 2), (0, 2, 4), (0, 1, 0, 1), (2.0, -1.0, -1.0, 2.0))


class StrengthAndAggregationRefusals(unittest.TestCase):
    """The setup routines refuse an empty matrix and out-of-range arguments."""

    def test_empty_matrix_is_refused(self) -> None:
        """A 0 x 0 matrix has no node to aggregate."""
        empty = CSRMatrix((0, 0), (0,), (), ())
        with self.assertRaisesRegex(ValueError, "matrix must be non-empty"):
            amg_strength_of_connection(empty)

    def test_strength_threshold_must_lie_in_zero_one(self) -> None:
        """A threshold of 1 is outside the half-open interval ``[0, 1)``."""
        with self.assertRaisesRegex(ValueError, r"strength_threshold must lie"):
            amg_strength_of_connection(_pair_matrix(), strength_threshold=1.0)
        with self.assertRaisesRegex(ValueError, r"strength_threshold must lie"):
            amg_aggregate(_pair_matrix(), strength_threshold=-0.1)

    def test_strong_list_needs_one_entry_per_row(self) -> None:
        """Three strong lists for a two-row matrix are refused."""
        with self.assertRaisesRegex(ValueError, "one entry per row"):
            amg_aggregate(_pair_matrix(), [[1], [0], []])


class GreedyAggregationFallbacks(unittest.TestCase):
    """Nodes left over by phases 1 and 2 form aggregates among themselves."""

    def test_zero_strength_neighbour_does_not_attract_a_free_node(self) -> None:
        """Hand run on four nodes with stored zero entries at ``(2, 1)``, ``(3, 1)``.

        With ``strong = [[1], [0], [1, 3], [1, 2]]``: phase 1 makes node 0 a
        root that takes node 1 (aggregate 0); nodes 2 and 3 each have the
        aggregated node 1 as a strong neighbour, so neither is a root. In
        phase 2 the entry to node 1 is a stored zero, which is not stronger
        than the initial best of 0, and the entries between 2 and 3 point at
        nodes that are still free in the snapshot, so both stay free. Phase 3
        makes node 2 the root of aggregate 1; it skips node 1 (taken) and
        takes node 3. The partition is ``(0, 0, 1, 1)``.
        """
        matrix = CSRMatrix(
            (4, 4),
            (0, 2, 4, 7, 10),
            (0, 1, 0, 1, 1, 2, 3, 1, 2, 3),
            (2.0, -1.0, -1.0, 2.0, 0.0, 2.0, -1.0, 0.0, -1.0, 2.0),
        )
        result = amg_aggregate(matrix, [[1], [0], [1, 3], [1, 2]])
        self.assertEqual(result, (0, 0, 1, 1))

    def test_lone_free_node_becomes_its_own_aggregate(self) -> None:
        """Node 2 with only a zero-strength neighbour is aggregate 1 alone.

        Phase 1 aggregates nodes 0 and 1 together; node 2 lists node 1 as its
        only strong neighbour, so it is not a root, and the stored entry is
        zero so phase 2 does not attach it. Phase 3 gives it aggregate 1.
        """
        matrix = CSRMatrix(
            (3, 3),
            (0, 2, 4, 6),
            (0, 1, 0, 1, 1, 2),
            (2.0, -1.0, -1.0, 2.0, 0.0, 2.0),
        )
        result = amg_aggregate(matrix, [[1], [0], [1]])
        self.assertEqual(result, (0, 0, 1))


class ProlongatorDamping(unittest.TestCase):
    """A given damping ``omega`` is used as stated."""

    def test_given_omega_sets_the_prolongator_entries(self) -> None:
        """With ``omega = 1/2`` each prolongator entry is ``1 - 1/4 = 3/4``.

        ``P = T - omega D^-1 A T`` with ``T = (1, 1)^T``, ``A T = (1, 1)^T``
        and ``D^-1 = 1/2``. Both factors are exact in binary arithmetic.
        """
        hierarchy = smoothed_aggregation_amg(
            _pair_matrix(), max_coarse_size=1, omega=0.5
        )
        prolongator = hierarchy.prolongator_at(0).to_dense(max_entries=10)
        self.assertEqual(prolongator, ((0.75,), (0.75,)))
        self.assertEqual(hierarchy.levels[0].omega, 0.5)

    def test_default_omega_is_four_thirds_over_the_spectral_bound(self) -> None:
        """The bound is ``(2 + 1) / 2 = 3/2``, so ``omega = 4 / (3 * 3/2) = 8/9``.

        Each entry is then ``1 - (8/9)/2 = 5/9``, compared to the rounding of
        the three operations involved (relative 1e-15).
        """
        hierarchy = smoothed_aggregation_amg(_pair_matrix(), max_coarse_size=1)
        prolongator = hierarchy.prolongator_at(0).to_dense(max_entries=10)
        self.assertAlmostEqual(hierarchy.levels[0].omega, 8.0 / 9.0, delta=1e-15)
        for row in prolongator:
            self.assertAlmostEqual(row[0], 5.0 / 9.0, delta=1e-15)


if __name__ == "__main__":
    unittest.main()
