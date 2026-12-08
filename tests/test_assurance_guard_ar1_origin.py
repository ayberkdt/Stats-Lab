"""Origin and unit guards for ``fit_ar1``.

The fit has three parameters: the mean ``mu``, the marginal variance ``v`` and
the coefficient ``phi``. Adding a constant ``c`` to the record moves ``mu`` by
``c`` and leaves ``v``, ``phi``, the log-likelihood and every standard error
unchanged. Multiplying the record by ``s`` multiplies ``mu`` and its standard
error by ``s``, ``v`` and its standard error by ``s^2``, leaves ``phi`` and its
standard error unchanged and subtracts ``n ln s`` from the log-likelihood.

Expected values: the record below (multiples of 1/256, so that offsets up to
``2^40`` keep every value an exact double) was fitted outside the library in
50-digit arithmetic. The exact Gaussian log-likelihood was maximised by
Newton's method on its gradient and the observed information is its exact
Hessian; the numbers below are that result. The library takes the
information from central differences of an analytic score with relative
steps of ``1e-5``, whose error is of order ``1e-10``, so the standard errors
are compared at a relative ``1e-7`` and the point estimates, which stop at a
bracket of ``1e-14``, at ``1e-9``.

"""

from __future__ import annotations

import math
import unittest

from uncertis.measurement.quality_control.monitor_baseline_ar1 import fit_ar1

RECORD = [
    0.01953125, 0.4453125, -0.62109375, 0.48828125, 0.2890625, -0.62109375,
    -0.74609375, -1.0, -0.1171875, 0.8046875, 0.46875, 0.80078125, -0.11328125,
    -0.0703125, -0.9921875, -0.73046875, 0.19140625, 0.23046875, -0.13671875,
    0.47265625, -0.078125, -0.76171875, -0.90234375, 0.234375, -0.35546875,
    -0.6875, -1.41015625, -1.828125, -1.26171875, -0.8984375, -0.87890625,
    -0.86328125, -0.36328125, 0.03515625, -0.1875, -0.296875, -0.453125,
    -0.48828125, 0.23828125, 0.3359375,
]  # fmt: skip
MEAN = -0.2682966972923217717762094
VARIANCE = 0.3707046892842786623160169
PHI = 0.5468978156742244319514079
LOG_LIKELIHOOD = -29.98052218578757801236704
SE_MEAN = 0.17326183744483056211
SE_VARIANCE = 0.11112098365551782134
SE_PHI = 0.1312052880309606368
POINT_RTOL = 1e-9
SE_RTOL = 1e-7


class Ar1OriginTests(unittest.TestCase):
    """Offsets and units of the record."""

    def assertNear(
        self, got: float, want: float, rtol: float, atol: float = 0.0
    ) -> None:
        """Assert ``|got - want| <= rtol |want| + atol`` for a finite ``got``.

        Args:
            got: Computed value.
            want: Reference value.
            rtol: Relative tolerance.
            atol: Absolute slack.

        """
        self.assertTrue(math.isfinite(got), f"non-finite result {got!r}")
        self.assertLessEqual(
            abs(got - want), rtol * abs(want) + atol, f"got {got!r}, want {want!r}"
        )

    def check(self, data: list[float], *, shift: float, power: int) -> None:
        """Fit ``2^power (RECORD + shift)`` and compare with the reference.

        Args:
            data: The record as passed to the fit.
            shift: Constant added to the reference record before scaling.
            power: Exponent of the unit.

        """
        fit = fit_ar1(data)
        unit = 2.0**power
        slack = 2.0**-1073
        self.assertNear(
            fit.mean,
            (MEAN + shift) * unit,
            POINT_RTOL,
            4 * math.ulp((abs(shift) + 1.0) * unit),
        )
        self.assertNear(fit.variance, VARIANCE * unit * unit, POINT_RTOL, slack)
        self.assertNear(fit.phi, PHI, POINT_RTOL)
        n_ln_unit = len(RECORD) * power * math.log(2.0)
        self.assertNear(
            fit.log_likelihood,
            LOG_LIKELIHOOD - n_ln_unit,
            1e-10,
            1e-10 * (1.0 + abs(n_ln_unit)),
        )
        assert fit.std_errors is not None
        self.assertNear(fit.std_errors[0], SE_MEAN * unit, SE_RTOL, slack)
        self.assertNear(fit.std_errors[1], SE_VARIANCE * unit * unit, SE_RTOL, slack)
        self.assertNear(fit.std_errors[2], SE_PHI, SE_RTOL)

    def test_reference_without_offset(self) -> None:
        """The record itself gives the independently computed fit."""
        self.check(RECORD, shift=0.0, power=0)

    def test_offsets(self) -> None:
        """An offset leaves the shape parameters and standard errors where they were."""
        for sign in (1.0, -1.0):
            for exponent in (3, 10, 20, 30, 36, 40):
                with self.subTest(sign=sign, exponent=exponent):
                    c = sign * 2.0**exponent
                    self.check([v + c for v in RECORD], shift=c, power=0)

    def test_unit_scales(self) -> None:
        """A unit of 2^e scales mean, variance and errors by the stated powers."""
        for exponent in (-500, -332, -100, -20, 20, 100, 332, 500):
            with self.subTest(exponent=exponent):
                self.check(
                    [math.ldexp(v, exponent) for v in RECORD], shift=0.0, power=exponent
                )

    def test_offset_and_unit_together(self) -> None:
        """An offset in a small or large unit follows the same relations."""
        for exponent in (-300, 300):
            with self.subTest(exponent=exponent):
                c = 2.0**40
                self.check(
                    [math.ldexp(v + c, exponent) for v in RECORD],
                    shift=c,
                    power=exponent,
                )

    def test_without_errors(self) -> None:
        """Without standard errors the fit still follows an offset and a unit."""
        fit = fit_ar1([math.ldexp(v + 2.0**30, 200) for v in RECORD], errors=False)
        self.assertIsNone(fit.std_errors)
        self.assertNear(fit.phi, PHI, POINT_RTOL)
        self.assertNear(fit.variance, math.ldexp(VARIANCE, 400), POINT_RTOL)

    def test_unit_beyond_the_double_range_is_refused(self) -> None:
        """A variance outside the double range raises a ValueError that says so."""
        for exponent in (531, 600, -600, -700):
            with self.subTest(exponent=exponent):
                with self.assertRaisesRegex(ValueError, "representable"):
                    fit_ar1([math.ldexp(v, exponent) for v in RECORD])

    def test_constant_record_far_from_the_origin(self) -> None:
        """A constant record is still refused, as before."""
        for c in (0.0, 2.0**40):
            with self.subTest(c=c):
                with self.assertRaises(ValueError):
                    fit_ar1([c + 1.0] * 10)


if __name__ == "__main__":
    unittest.main()
