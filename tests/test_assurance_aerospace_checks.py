"""Scale, error-statement and small-argument checks of the aerospace models.

References are closed forms or 50-digit ``mpmath`` evaluations that use no
library routine: the planar collision probability of an isotropic covariance is
the Poisson mixture ``sum_j e^-v v^j / j! P(j + 1, a)`` of regularized incomplete
gamma functions with ``v = d^2 / (2 s^2)`` and ``a = R^2 / (2 s^2)``; the
area-Mach relation is solved by bisection in 60 digits.
"""

from __future__ import annotations

import math
import unittest
import warnings

from uncertis.engineering.aerospace import conjunction as conj
from uncertis.engineering.aerospace.ascent import (
    STANDARD_GRAVITY,
    coast_arc,
    rocket_equation_delta_v,
    vertical_burn_closed_form,
)
from uncertis.engineering.aerospace.entry import (
    EntryVehicle,
    ExponentialAtmosphere,
    simulate_entry,
)
from uncertis.engineering.aerospace.liquid_engine import exit_mach_from_area_ratio
from uncertis.engineering.aerospace.solid_motor import (
    EndBurningGrain,
    SolidMotorParameters,
    simulate_solid_motor,
)

try:
    import mpmath
except ImportError as error:  # the high-precision references need mpmath
    raise unittest.SkipTest("mpmath is not installed") from error


def _isotropic_pc(distance: float, radius: float, sigma: float = 1.0) -> mpmath.mpf:
    """Return the isotropic planar collision probability to 50 digits."""
    mpmath.mp.dps = 50
    v = mpmath.mpf(distance) ** 2 / (2 * mpmath.mpf(sigma) ** 2)
    a = mpmath.mpf(radius) ** 2 / (2 * mpmath.mpf(sigma) ** 2)
    top = int(v + 60 * mpmath.sqrt(v + 1) + 100)
    total = mpmath.mpf(0)
    for j in range(top + 1):
        weight = (
            mpmath.e ** (-v + j * mpmath.log(v) - mpmath.loggamma(j + 1))
            if v > 0
            else mpmath.mpf(1 if j == 0 else 0)
        )
        total += weight * mpmath.gammainc(j + 1, 0, a, regularized=True)
    return total


def _geometry(scale: float) -> conj.EncounterGeometry:
    """Return miss ``2 s``, covariance ``s^2 I`` and radius ``s``."""
    return conj.plane_encounter(
        (2.0 * scale, 0.0), ((scale * scale, 0.0), (0.0, scale * scale)), scale
    )


_PC_SCALES = (1e-150, 1e-120, 1e-100, 1e-77, 1e-60, 1e60, 1e77, 1e78, 1e100, 1e150)


class CollisionProbabilityScale(unittest.TestCase):
    """The probability is homogeneous of degree zero in length."""

    def test_every_method_returns_the_unit_scale_value(self) -> None:
        """Miss ``2 s``, radius ``s``, covariance ``s^2 I`` give the ``s = 1`` value."""
        reference = {
            "exact": float(_isotropic_pc(2.0, 1.0)),
            "foster": float(_isotropic_pc(2.0, 1.0)),
            "chan": float(_isotropic_pc(2.0, 1.0)),
            # pi R^2 f(0) = (R^2 / (2 s^2)) exp(-d^2 / (2 s^2))
            "small-object": 0.5 * math.exp(-2.0),
        }
        for scale in _PC_SCALES:
            geometry = _geometry(scale)
            for method, expected in reference.items():
                with self.subTest(scale=scale, method=method):
                    result = conj.collision_probability(geometry, method=method)
                    self.assertNotEqual(result.probability, 0.0)
                    self.assertLess(abs(result.probability / expected - 1.0), 1e-9)

    def test_unit_scale_agreement_is_tight_for_the_quadrature_methods(self) -> None:
        """The scaled run equals the ordinary run to ``1e-12`` relative."""
        for method in ("exact", "foster", "small-object", "chan"):
            base = conj.collision_probability(_geometry(1.0), method=method)
            for scale in (1e-150, 1e-100, 1e100, 1e150):
                with self.subTest(scale=scale, method=method):
                    result = conj.collision_probability(_geometry(scale), method=method)
                    self.assertLess(
                        abs(result.probability / base.probability - 1.0), 1e-12
                    )
                    self.assertEqual(result.converged, base.converged)

    def test_direct_foster_call_is_scale_free(self) -> None:
        """``foster_probability`` rescales its own arguments."""
        base = conj.foster_probability((2.0, 0.0), ((1.0, 0.0), (0.0, 1.0)), 1.0)
        for scale in (1e-150, 1e-100, 1e78, 1e150):
            with self.subTest(scale=scale):
                result = conj.foster_probability(
                    (2.0 * scale, 0.0),
                    ((scale * scale, 0.0), (0.0, scale * scale)),
                    scale,
                )
                self.assertNotEqual(result.probability, 0.0)
                self.assertLess(abs(result.probability / base.probability - 1.0), 1e-12)

    def test_unrepresentable_radius_is_refused(self) -> None:
        """A radius that underflows against the covariance scale is a ValueError."""
        scale = 1e150
        geometry = conj.plane_encounter(
            (0.0, 0.0), ((scale * scale, 0.0), (0.0, scale * scale)), 1e-250
        )
        with self.assertRaisesRegex(ValueError, "underflow"):
            conj.collision_probability(geometry, method="exact")


class ExactErrorEstimate(unittest.TestCase):
    """``error_estimate`` of the exact method covers the true error."""

    def test_estimate_is_within_a_factor_four_of_the_true_error(self) -> None:
        """On ``R / s`` from ``1e-8`` to ``10`` and miss ``0`` to ``10 s``."""
        for radius in (1e-8, 1e-6, 1e-4, 1e-2, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0):
            for distance in (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0):
                reference = _isotropic_pc(distance, radius)
                geometry = conj.plane_encounter(
                    (distance, 0.0), ((1.0, 0.0), (0.0, 1.0)), radius
                )
                result = conj.collision_probability(geometry)
                true_error = abs(float(result.probability - reference))
                with self.subTest(radius=radius, distance=distance):
                    self.assertLessEqual(true_error, 4.0 * result.error_estimate)

    def test_estimate_stays_small_for_a_resolved_disc(self) -> None:
        """The correction does not inflate the estimate when ``R >= 0.01 s``."""
        for radius in (1e-2, 0.1, 1.0, 5.0):
            for distance in (0.0, 2.0, 5.0):
                geometry = conj.plane_encounter(
                    (distance, 0.0), ((1.0, 0.0), (0.0, 1.0)), radius
                )
                result = conj.collision_probability(geometry)
                with self.subTest(radius=radius, distance=distance):
                    self.assertLess(result.error_estimate, 1e-9 * result.probability)


class CoastArcEnergyDrift(unittest.TestCase):
    """A step that does not conserve energy is refused."""

    def _state(self) -> tuple[float, float]:
        """Return altitude and perigee speed of an ``e = 0.99`` orbit."""
        mu = 3.986004418e14
        radius = 6378137.0 + 300e3
        return 300e3, math.sqrt(mu * 1.99 / radius)

    def test_large_step_raises(self) -> None:
        """``max_step`` of 500 s on ``e = 0.99`` loses 18 % of the energy."""
        altitude, speed = self._state()
        with self.assertRaisesRegex(ValueError, "max_step") as caught:
            coast_arc(altitude, speed, 0.0, 20000.0, max_step=500.0)
        self.assertIn("energy", str(caught.exception))

    def test_default_step_passes_and_none_disables_the_check(self) -> None:
        """The default step keeps the drift near ``3e-12``; ``None`` skips the test."""
        altitude, speed = self._state()
        default = coast_arc(altitude, speed, 0.0, 20000.0)
        self.assertEqual(len(default), 4)
        unchecked = coast_arc(
            altitude, speed, 0.0, 20000.0, max_step=500.0, max_energy_drift=None
        )
        self.assertEqual(len(unchecked), 4)

    def test_explicit_limit_is_respected(self) -> None:
        """A looser limit admits the 100 s step, a tighter one refuses 10 s."""
        altitude, speed = self._state()
        coast_arc(altitude, speed, 0.0, 20000.0, max_step=100.0, max_energy_drift=1e-2)
        with self.assertRaisesRegex(ValueError, "max_step"):
            coast_arc(
                altitude, speed, 0.0, 20000.0, max_step=10.0, max_energy_drift=1e-10
            )

    def test_invalid_limit_is_refused(self) -> None:
        """A non-positive limit is a ValueError."""
        altitude, speed = self._state()
        with self.assertRaises(ValueError):
            coast_arc(altitude, speed, 0.0, 100.0, max_energy_drift=0.0)

    def test_uniform_gravity_arc_uses_its_own_energy(self) -> None:
        """With ``g0`` at every altitude the conserved energy is ``v^2/2 + g0 h``."""
        result = coast_arc(0.0, 300.0, 0.7, 40.0, max_step=0.5, uniform_gravity=True)
        self.assertEqual(len(result), 4)


def _over_expanded_motor() -> tuple[EndBurningGrain, SolidMotorParameters]:
    """Return an end burner whose chamber pressure is 371 kPa at sea level."""
    grain = EndBurningGrain(0.1, 1.2)
    parameters = SolidMotorParameters(
        burn_rate_coefficient=0.008,
        pressure_exponent=0.35,
        characteristic_velocity=1500.0,
        propellant_density=1750.0,
        throat_diameter=0.04,
        chamber_volume=math.pi * 0.01 * 1.2 * 1.15,
        expansion_ratio=8.0,
        gamma=1.22,
        ambient_pressure=101325.0,
    )
    return grain, parameters


class OverExpandedNozzle(unittest.TestCase):
    """Separation and negative thrust are reported, the integration is not."""

    def test_over_expanded_run_is_flagged_and_warns(self) -> None:
        """Exit pressure below ``0.4 p_a`` and a negative thrust are both listed."""
        grain, parameters = _over_expanded_motor()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = simulate_solid_motor(grain, parameters)
        self.assertLess(result.thrusts[0], 0.0)
        self.assertTrue(result.converged)
        joined = " | ".join(result.flow_warnings)
        self.assertIn("Summerfield", joined)
        self.assertIn("negative thrust", joined)
        self.assertEqual(len(result.flow_warnings), 2)
        self.assertGreaterEqual(len(caught), 1)
        self.assertTrue(all(issubclass(item.category, UserWarning) for item in caught))

    def test_well_expanded_run_has_no_flag_and_no_warning(self) -> None:
        """A nozzle that stays attached gives an empty tuple and no warning."""
        grain, _ = _over_expanded_motor()
        parameters = SolidMotorParameters(
            burn_rate_coefficient=0.008,
            pressure_exponent=0.35,
            characteristic_velocity=1500.0,
            propellant_density=1750.0,
            throat_diameter=0.04,
            chamber_volume=math.pi * 0.01 * 1.2 * 1.15,
            expansion_ratio=1.5,
            gamma=1.22,
            ambient_pressure=101325.0,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = simulate_solid_motor(grain, parameters)
        self.assertGreater(min(result.thrusts), 0.0)
        self.assertEqual(result.flow_warnings, ())
        self.assertEqual(len(caught), 0)

    def test_vacuum_run_has_no_flag(self) -> None:
        """With zero ambient pressure nothing separates."""
        grain, _ = _over_expanded_motor()
        parameters = SolidMotorParameters(
            burn_rate_coefficient=0.008,
            pressure_exponent=0.35,
            characteristic_velocity=1500.0,
            propellant_density=1750.0,
            throat_diameter=0.04,
            chamber_volume=math.pi * 0.01 * 1.2 * 1.15,
            expansion_ratio=8.0,
            gamma=1.22,
            ambient_pressure=0.0,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = simulate_solid_motor(grain, parameters)
        self.assertEqual(result.flow_warnings, ())
        self.assertEqual(len(caught), 0)


def _area_ratio(g: mpmath.mpf, mach: mpmath.mpf) -> mpmath.mpf:
    """Return ``A / A*`` of the isentropic nozzle."""
    return (1 / mach) * ((2 / (g + 1)) * (1 + (g - 1) / 2 * mach * mach)) ** (
        (g + 1) / (2 * (g - 1))
    )


def _mach_excess(gamma: float, excess: float) -> mpmath.mpf:
    """Return ``M - 1`` of the supersonic root for ``A/A* = 1 + excess``."""
    mpmath.mp.dps = 60
    g = mpmath.mpf(gamma)
    target = mpmath.log1p(mpmath.mpf(excess))
    low, high = mpmath.mpf(0), mpmath.mpf(1)
    while mpmath.log(_area_ratio(g, 1 + high)) < target:
        low, high = high, 2 * high + 1
    for _ in range(260):
        middle = (low + high) / 2
        if mpmath.log(_area_ratio(g, 1 + middle)) < target:
            low = middle
        else:
            high = middle
    return (low + high) / 2


_EXCESSES = (1e-14, 1e-13, 1e-12, 1e-10, 1e-8, 1e-4, 1e-2, 0.5, 1.0)


class SmallArguments(unittest.TestCase):
    """Relations near their degenerate point keep their relative accuracy."""

    def test_exit_mach_near_the_sonic_point(self) -> None:
        """``M - 1`` is accurate to ``1e-9`` (plus the rounding of ``1 + x``)."""
        for gamma in (1.1, 1.4, 1.67):
            for excess in _EXCESSES:
                if excess < 1e-12:
                    continue
                expected = float(_mach_excess(gamma, 1.0 + excess - 1.0))
                solution = exit_mach_from_area_ratio(gamma, 1.0 + excess)
                with self.subTest(gamma=gamma, excess=excess):
                    self.assertTrue(solution.converged)
                    bound = 1e-9 + 2.3e-16 / expected
                    self.assertLess(abs((solution.mach - 1.0) / expected - 1.0), bound)

    def test_mach_excess_field_holds_the_difference(self) -> None:
        """``mach_excess`` is ``M - 1`` to ``1e-10`` for ``epsilon - 1`` of 1e-14..1."""
        for gamma in (1.1, 1.4, 1.67):
            for excess in _EXCESSES:
                ratio = 1.0 + excess
                expected = float(_mach_excess(gamma, ratio - 1.0))
                solution = exit_mach_from_area_ratio(gamma, ratio)
                with self.subTest(gamma=gamma, excess=excess):
                    self.assertTrue(solution.converged)
                    self.assertLess(abs(solution.mach_excess / expected - 1.0), 1e-10)

    def test_rocket_equation_for_nearly_equal_masses(self) -> None:
        """``ln(m0 / mf)`` for ``m0 / mf - 1`` from ``1e-15`` to ``1e-3``."""
        mpmath.mp.dps = 50
        for m0 in (1.0 + 2.0**-50, 1.0 + 2.0**-40, 1.0 + 2.0**-20, 1.001):
            for mf in (1.0, 3.0 / 7.0):
                if mf != 1.0:
                    m0_value = m0 * mf
                else:
                    m0_value = m0
                expected = (
                    mpmath.mpf(300)
                    * mpmath.mpf(STANDARD_GRAVITY)
                    * mpmath.log(mpmath.mpf(m0_value) / mpmath.mpf(mf))
                )
                result = rocket_equation_delta_v(300.0, m0_value, mf)
                with self.subTest(m0=m0_value, mf=mf):
                    self.assertLess(abs(float(result / expected) - 1.0), 1e-14)

    def test_vertical_burn_altitude_for_small_burned_fraction(self) -> None:
        """The altitude term ``(1 - x) ln(1 - x) + x`` to ``1e-13`` relative."""
        mpmath.mp.dps = 60
        m0, mdot = 1000.0, 1.0
        for x in (1e-16, 1e-14, 1e-12, 1e-9, 1e-6, 1e-3, 0.05, 0.2, 0.26, 0.5, 0.99):
            burn_time = x * m0 / mdot
            fraction = mpmath.mpf(mdot) * mpmath.mpf(burn_time) / mpmath.mpf(m0)
            expected = (
                mpmath.mpf(300)
                * mpmath.mpf(STANDARD_GRAVITY)
                * (mpmath.mpf(m0) / mpmath.mpf(mdot))
                * ((1 - fraction) * mpmath.log(1 - fraction) + fraction)
            )
            _, altitude = vertical_burn_closed_form(
                300.0, m0, mdot, burn_time, gravity=0.0
            )
            with self.subTest(x=x):
                self.assertLess(abs(float(altitude / expected) - 1.0), 1e-13)


class EntryExtendedAtmosphere(unittest.TestCase):
    """The result states whether the isothermal extension above 86 km acted."""

    def _run(self, altitude: float, atmosphere: object) -> object:
        """Run a short capsule entry."""
        return simulate_entry(
            EntryVehicle(300.0, 4.7),
            altitude=altitude,
            speed=7500.0,
            flight_path_angle=-0.1,
            atmosphere=atmosphere,  # type: ignore[arg-type]
            terminal_altitude=20e3,
        )

    def test_entry_from_above_86_km_is_flagged(self) -> None:
        """An interface at 120 km evaluates the extension."""
        self.assertTrue(self._run(120e3, "us76").atmosphere_extended)  # type: ignore[attr-defined]

    def test_entry_from_below_86_km_is_not_flagged(self) -> None:
        """An interface at 80 km never leaves the 1976 layers."""
        self.assertFalse(self._run(80e3, "us76").atmosphere_extended)  # type: ignore[attr-defined]

    def test_exponential_atmosphere_is_not_flagged(self) -> None:
        """Only the standard atmosphere has an extension."""
        exponential = ExponentialAtmosphere(1.225, 7200.0)
        self.assertFalse(self._run(120e3, exponential).atmosphere_extended)  # type: ignore[attr-defined]


if __name__ == "__main__":
    unittest.main()
