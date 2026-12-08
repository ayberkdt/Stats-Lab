"""``eigenfunction`` of an EDMD model refuses an index outside ``0 .. n - 1``.

The docstring promises an ``IndexError`` for an index out of range, and the
other eigenfunction accessor of the library (the Karhunen-Loeve model of
``stats.processes``) refuses a negative mode the same way, so Python's wrapping
of ``-1`` to the last pair is not wanted. The check model is the linear map
``x+ = 0.9 x`` with the dictionary ``{1, x}``, whose Koopman eigenvalues are
``1`` and ``0.9`` (read off the map), so there are exactly two pairs.

References:
    [REF-WILLIAMS-KEVREKIDIS-ROWLEY-2015].

"""

from __future__ import annotations

import unittest

from uncertis.uq.surrogates import reduced_order as ro


def fitted() -> ro.EDMDResult:
    """Fit EDMD to ``x+ = 0.9 x`` with the dictionary ``{1, x}``."""
    dictionary = ro.custom_dictionary(1, [lambda x: 1.0, lambda x: x[0]], ["1", "x"])
    states = [(-1.0 + 0.2 * i,) for i in range(11)]
    return ro.fit_edmd(states, [(0.9 * s[0],) for s in states], dictionary)


class EigenfunctionIndex(unittest.TestCase):
    """Only indices ``0 .. n - 1`` are accepted."""

    @classmethod
    def setUpClass(cls) -> None:
        """Fit the model once."""
        cls.fit = fitted()

    def test_two_pairs_exist(self) -> None:
        """The model has the two eigenvalues 1 and 0.9 of the linear map."""
        self.assertEqual(len(self.fit.eigenvectors), 2)
        got = sorted(v.real for v in self.fit.eigenvalues)
        self.assertAlmostEqual(got[0], 0.9, places=10)
        self.assertAlmostEqual(got[1], 1.0, places=10)

    def test_valid_indices_are_evaluated(self) -> None:
        """Index 0 and 1 return values; each satisfies ``phi(F x) = lambda phi(x)``."""
        for index, lam in enumerate(self.fit.eigenvalues):
            with self.subTest(index=index):
                lhs = self.fit.eigenfunction(index, (0.45,))
                rhs = lam * self.fit.eigenfunction(index, (0.5,))
                self.assertLess(abs(lhs - rhs), 1e-9)

    def test_negative_index_is_refused(self) -> None:
        """``-1`` and ``-2`` are not the last and first pair: an IndexError."""
        for index in (-1, -2, -3):
            with self.subTest(index=index):
                with self.assertRaisesRegex(IndexError, "out of range"):
                    self.fit.eigenfunction(index, (0.5,))

    def test_index_past_the_end_is_refused(self) -> None:
        """An index equal to the number of pairs is an IndexError."""
        with self.assertRaisesRegex(IndexError, "out of range"):
            self.fit.eigenfunction(2, (0.5,))


if __name__ == "__main__":
    unittest.main()
