"""GUM-5 Example 1: pH by a bracketing two-point calibration.

The measured pH follows by linear interpolation between two certified
buffer solutions, first at one temperature (clause 1.8) and then, in three
steps, between the certificate values at 25 degC and 20 degC (clause 1.9).
Every expected number is a stored value of fixture FX-05-GUM5-EX1 of the
measurement roadmap, compared within half a unit of its last digit; the
uncertainties are propagated with ``uq.propagate_gum``.

The fixture records that the printed uncertainty 0.0041 of clause 1.9 does
not follow from the independence the example states (it gives 0.0032); the
tests reproduce both readings and the correlation band that yields 0.0041.

References:
    [REF-JCGM-GUM-5-2026], [REF-JCGM-100-2008].

"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Sequence
from typing import Any

from probstat.uq import propagate_gum

E_X, E_S1, E_S2 = -1.875, 6.15, -26.35
PH_S1_25, PH_S2_25, PH_S1_20, PH_S2_20 = 6.8640, 7.4157, 6.8796, 7.4323
T_X, U_T = 23.7, 0.0058
U_PH = 0.0051
#: Clause 1.9 inputs: T, E_X, E_S1, E_S2, then the four certificate values.
X_19 = (T_X, E_X, E_S1, E_S2, PH_S1_25, PH_S2_25, PH_S1_20, PH_S2_20)
U_19 = (U_T, 0.025, 0.029, 0.029, U_PH, U_PH, U_PH, U_PH)


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal number as stored or printed.

    Returns:
        ``0.5 * 10**(-decimals)``.

    References:
        [REF-PROBSTAT-VALIDATION]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


def interpolate(x0: Any, x1: Any, y1: Any, x2: Any, y2: Any) -> Any:
    """Return the straight line through two points evaluated at ``x0``.

    Args:
        x0: Abscissa of the measured item.
        x1: Abscissa of the first point.
        y1: Ordinate of the first point.
        x2: Abscissa of the second point.
        y2: Ordinate of the second point.

    Returns:
        ``y1 + (y2 - y1) / (x2 - x1) * (x0 - x1)``.

    References:
        [REF-JCGM-GUM-5-2026] (formula 1.17).

    """
    return y1 + (y2 - y1) / (x2 - x1) * (x0 - x1)


def model_18(v: Sequence[Any]) -> Any:
    """Return pH at one temperature from ``(E_X, E_S1, E_S2, pH_S1, pH_S2)``.

    Args:
        v: Input values.

    Returns:
        The interpolated pH of the sample.

    References:
        [REF-JCGM-GUM-5-2026] (clause 1.8).

    """
    return interpolate(v[0], v[1], v[3], v[2], v[4])


def model_19(v: Sequence[Any]) -> Any:
    """Return pH at the sample temperature by three interpolations.

    Args:
        v: Inputs in the order of ``X_19``.

    Returns:
        The pH interpolated at 25 degC and 20 degC, then at ``T``.

    References:
        [REF-JCGM-GUM-5-2026] (clause 1.9).

    """
    at_25 = interpolate(v[1], v[2], v[4], v[3], v[5])
    at_20 = interpolate(v[1], v[2], v[6], v[3], v[7])
    return interpolate(v[0], 25.0, at_25, 20.0, at_20)


def covariance_19(
    uncertainties: Sequence[float] = U_19,
    *,
    pairs: Sequence[tuple[int, int]] = (),
    common: float = 0.0,
) -> list[list[float]]:
    """Return the clause 1.9 input covariance.

    Args:
        uncertainties: Standard uncertainties in the order of ``X_19``.
        pairs: Index pairs of certificate values that are fully correlated.
        common: Correlation between every two certificate values.

    Returns:
        The covariance matrix.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated.

    """
    n = len(uncertainties)
    cov = [[0.0] * n for _ in range(n)]
    for i in range(n):
        cov[i][i] = uncertainties[i] ** 2
    for i in range(4, 8):
        for j in range(4, 8):
            if i != j:
                cov[i][j] = common * uncertainties[i] * uncertainties[j]
    for i, j in pairs:
        cov[i][j] = cov[j][i] = uncertainties[i] * uncertainties[j]
    return cov


class GUM5Example1Tests(unittest.TestCase):
    """Fixture FX-05-GUM5-EX1."""

    def assertStored(self, actual: float, text: str) -> None:
        """Assert ``actual`` equals the decimal ``text`` to its last digit.

        Args:
            actual: Computed value.
            text: Stored value.

        References:
            [REF-PROBSTAT-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text), msg=f"{actual} vs {text}"
        )

    def u_19(self, cov: Sequence[Sequence[float]]) -> float:
        """Return the clause 1.9 standard uncertainty for a covariance.

        Args:
            cov: Input covariance.

        Returns:
            The propagated standard uncertainty.

        References:
            [EQ-MEAS-GUM-003].

        """
        return propagate_gum(model_19, X_19, cov).u

    def test_fx_05_gum5_ex1_single_temperature(self) -> None:
        """Clause 1.8: pH 7.00023, slope, q and u 0.004083 (FX-05-GUM5-EX1)."""
        q = (E_X - E_S1) / (E_S2 - E_S1)
        slope = (PH_S2_25 - PH_S1_25) / (E_S2 - E_S1)
        self.assertStored(q, "0.246923")
        self.assertStored(slope, "-0.0169754")
        u = (0.025, 0.0289, 0.0289, U_PH, U_PH)
        cov = [[u[i] ** 2 if i == j else 0.0 for j in range(5)] for i in range(5)]
        fit = propagate_gum(model_18, (E_X, E_S1, E_S2, PH_S1_25, PH_S2_25), cov)
        self.assertStored(fit.first_order_estimate[0], "7.00023")
        self.assertStored(fit.u, "0.004083")
        closed = math.sqrt(
            slope**2 * ((1 - q) ** 2 * u[1] ** 2 + q**2 * u[2] ** 2 + u[0] ** 2)
            + ((1 - q) ** 2 + q**2) * U_PH**2
        )
        self.assertAlmostEqual(fit.u / closed, 1.0, delta=1e-12)

    def test_fx_05_gum5_ex1_three_step_interpolation(self) -> None:
        """Clause 1.9: 7.01607 at 20 degC, 6.86806 and 7.00435 (FX-05-GUM5-EX1)."""
        at_20 = interpolate(E_X, E_S1, PH_S1_20, E_S2, PH_S2_20)
        self.assertStored(at_20, "7.01607")
        standard = interpolate(T_X, 25.0, PH_S1_25, 20.0, PH_S1_20)
        self.assertStored(standard, "6.86806")
        self.assertStored(model_19(X_19), "7.00435")

    def test_fx_05_gum5_ex1_printed_u_needs_correlation(self) -> None:
        """Independence gives 0.003222, not the printed 0.0041 (FX-05-GUM5-EX1).

        The printed value is matched when each certified solution is fully
        correlated across the two temperatures.
        """
        independent = self.u_19(covariance_19())
        self.assertStored(independent, "0.003222")
        correlated = self.u_19(covariance_19(pairs=((4, 6), (5, 7))))
        self.assertStored(correlated, "0.004083")
        self.assertNotEqual(round(independent, 4), 0.0041)
        all_four = self.u_19(covariance_19(common=1.0))
        self.assertStored(all_four, "0.005133")

    def test_fx_05_gum5_ex1_common_correlation_band(self) -> None:
        """A common correlation 0.378 to 0.428 gives 0.0041 (FX-05-GUM5-EX1)."""
        grid = [i / 1000 for i in range(1001)]
        rounded = [round(self.u_19(covariance_19(common=r)), 4) for r in grid]
        band = [r for r, u in zip(grid, rounded, strict=True) if u == 0.0041]
        self.assertStored(min(band), "0.378")
        self.assertStored(max(band), "0.428")

    def test_fx_05_gum5_ex1_swapped_inputs_of_clause_1_10(self) -> None:
        """Zeroed input groups: 0.000577, 0.00317, 0.004042 (FX-05-GUM5-EX1)."""
        no_ph = tuple(U_19[:4]) + (0.0,) * 4
        no_e = (U_T, 0.0, 0.0, 0.0) + (U_PH,) * 4
        self.assertStored(self.u_19(covariance_19(no_ph)), "0.000577")
        self.assertStored(self.u_19(covariance_19(no_e)), "0.00317")
        q = (E_X - E_S1) / (E_S2 - E_S1)
        self.assertStored(math.sqrt((1 - q) ** 2 + q**2) * U_PH, "0.004042")

    def test_fx_05_gum5_ex1_monte_carlo_agrees_with_independent_lpu(self) -> None:
        """Seeded Monte Carlo within 4 MCSE of the LPU value (FX-05-GUM5-EX1)."""
        rng = random.Random(20261202)
        draws = 20000
        pairs = list(zip(X_19, U_19, strict=True))
        values = [
            model_19([x + u * rng.gauss(0.0, 1.0) for x, u in pairs])
            for _ in range(draws)
        ]
        mean = sum(values) / draws
        sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (draws - 1))
        lpu = self.u_19(covariance_19())
        self.assertLess(abs(mean - model_19(X_19)), 4 * sd / math.sqrt(draws))
        self.assertLess(abs(sd - lpu), 4 * sd / math.sqrt(2 * (draws - 1)))


if __name__ == "__main__":
    unittest.main()
