"""The subsonic local Mach number must follow the area ratio, however large.

The expected values come from the isentropic relation written out in this
file, ``A/A* = (1/M) ((2/(g+1)) (1 + (g-1) M^2 / 2))^((g+1)/(2 (g-1)))``,
evaluated through its logarithm so that area ratios up to ``1e300`` can be
compared. For small ``M`` it reduces to ``c(g) / M`` with ``c = (2/(g+1))``
raised to the same power, so the subsonic root for a large ratio ``r`` lies
just above ``c / r``. The solver used to stop at its lower bracket ``1e-9`` and
return that bound as a success once the root lay below it.

References:
    [REF-SUTTON-BIBLARZ-2017]; [EQ-AERO-COOL-007].

"""

from __future__ import annotations

import math
import unittest

from uncertis.engineering.aerospace.nozzle_cooling import local_mach


def log_area_ratio(gamma: float, mach: float) -> float:
    """Return ``ln(A/A*)`` from the textbook relation.

    References:
        [REF-SUTTON-BIBLARZ-2017]. Closed form, logarithm of the relation.

    """
    p = (gamma + 1.0) / (2.0 * (gamma - 1.0))
    inner = 1.0 + 0.5 * (gamma - 1.0) * mach * mach
    return -math.log(mach) + p * (math.log(2.0 / (gamma + 1.0)) + math.log(inner))


class SubsonicMachLargeRatios(unittest.TestCase):
    """The subsonic root is found for every representable area ratio."""

    def test_area_ratio_of_returned_mach_reproduces_the_request(self) -> None:
        """Inverting the formula returns the requested ratio at all scales."""
        for gamma in (1.05, 1.2, 1.4, 1.67):
            for exponent in (0, 1, 3, 6, 8, 9, 10, 12, 50, 100, 200, 300):
                ratio = 10.0**exponent
                with self.subTest(gamma=gamma, ratio=ratio):
                    mach = local_mach(gamma, ratio, supersonic=False)
                    self.assertTrue(0.0 < mach <= 1.0)
                    error = abs(log_area_ratio(gamma, mach) - math.log(ratio))
                    self.assertLess(error, 1e-9)

    def test_mach_is_not_the_old_bracket_floor(self) -> None:
        """A ratio of 1e9 gives about c / 1e9, not the floor 1e-9."""
        mach = local_mach(1.2, 1e9, supersonic=False)
        small_mach_constant = (2.0 / 2.2) ** (2.2 / 0.4)
        self.assertAlmostEqual(mach * 1e9 / small_mach_constant, 1.0, places=9)

    def test_mach_decreases_with_the_ratio(self) -> None:
        """The subsonic Mach number is strictly decreasing in the ratio."""
        previous = 1.0
        for exponent in range(1, 301, 7):
            mach = local_mach(1.3, 10.0**exponent, supersonic=False)
            with self.subTest(exponent=exponent):
                self.assertLess(mach, previous)
            previous = mach


class SubsonicMachUnderflow(unittest.TestCase):
    """A root below the smallest float is refused, naming the ratio."""

    def test_unrepresentable_root_is_refused_with_the_ratio(self) -> None:
        """For gamma 1e32 the root ``c / r`` is about 1e-324 at ``r = 1e308``."""
        ratio = 1e308
        with self.assertRaises(ValueError) as caught:
            local_mach(1e32, ratio, supersonic=False)
        self.assertIn(repr(ratio), str(caught.exception))

    def test_large_gamma_still_solves_where_the_root_is_representable(self) -> None:
        """The same gamma at a smaller ratio inverts to the request."""
        for exponent in (3, 100, 200):
            ratio = 10.0**exponent
            with self.subTest(ratio=ratio):
                mach = local_mach(1e32, ratio, supersonic=False)
                error = abs(log_area_ratio(1e32, mach) - math.log(ratio))
                self.assertLess(error, 1e-9)


class SupersonicMachLargeRatios(unittest.TestCase):
    """The supersonic branch either solves or refuses, naming the ratio."""

    def test_solution_reproduces_the_request_or_refusal_names_ratio(self) -> None:
        """A returned Mach number inverts to the ratio; a refusal names it."""
        for gamma in (1.2, 1.4):
            for exponent in (3, 6, 9, 12, 100, 300):
                ratio = 10.0**exponent
                with self.subTest(gamma=gamma, ratio=ratio):
                    try:
                        mach = local_mach(gamma, ratio, supersonic=True)
                    except ValueError as error:
                        self.assertIn(repr(ratio), str(error))
                        continue
                    self.assertGreater(mach, 1.0)
                    error_log = abs(log_area_ratio(gamma, mach) - math.log(ratio))
                    self.assertLess(error_log, 1e-9)


if __name__ == "__main__":
    unittest.main()
