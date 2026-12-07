"""Refusals and degenerate exits of the regenerative-cooling routines.

Every case drives one guard of ``nozzle_cooling`` that the physics tests do
not reach: a gas property that is given rather than estimated, a table or a
cone that cannot form a nozzle, a type that is not the documented class, a
Mach number below zero, and a marching solve that is stopped before its fixed
point is reached. Expected values come from closed forms written in each
docstring (the Eucken estimate, the isentropic area ratio, the energy balance
of the coolant) or are exceptions with the reason named in the message.
"""

from __future__ import annotations

import math
import unittest

from uncertis.engineering.aerospace.nozzle_cooling import (
    ChannelGeometry,
    CoolantProperties,
    GasProperties,
    NozzleContour,
    adiabatic_wall_temperature,
    bartz_base_coefficient,
    bartz_heat_transfer_coefficient,
    bartz_property_correction,
    conical_contour,
    coolant_side_coefficient,
    local_mach,
    nozzle_cooling_model,
    solve_regenerative_cooling,
    station_profile,
)
from uncertis.stats.distributions import Normal

GAMMA = 1.2
RT = 0.05


def _contour() -> NozzleContour:
    """Return the synthetic conical contour (r_t = 50 mm, epsilon = 15)."""
    return conical_contour(
        throat_radius=RT,
        chamber_radius=0.09,
        cylinder_length=0.20,
        expansion_ratio=15.0,
    )


def _gas() -> GasProperties:
    """Return synthetic hot-gas properties."""
    return GasProperties(GAMMA, 23.0, 3400.0, 8e-5)


def _coolant() -> CoolantProperties:
    """Return synthetic kerosene-class coolant properties."""
    return CoolantProperties(2100.0, 0.12, 3.5e-4, 700.0)


def _channel() -> ChannelGeometry:
    """Return synthetic channel geometry."""
    return ChannelGeometry(100, 1.2e-3, 2.0e-3, 3.0)


def _operating(**overrides: float) -> dict[str, float]:
    """Return the nominal synthetic operating point."""
    point = {
        "chamber_pressure": 6.0e6,
        "characteristic_velocity": 1750.0,
        "coolant_mass_flow": 11.0,
        "coolant_inlet_temperature": 290.0,
        "wall_conductivity": 320.0,
        "wall_thickness": 1.0e-3,
    }
    point.update(overrides)
    return point


class GasPropertyTests(unittest.TestCase):
    """A given Prandtl number and the exponent domain."""

    def test_given_prandtl_is_used_and_validated(self) -> None:
        """A supplied Prandtl number is returned as is and sets ``Pr^(1/3)``."""
        gas = GasProperties(1.2, 23.0, 3400.0, 8e-5, prandtl=0.8)
        self.assertEqual(gas.prandtl_number, 0.8)
        self.assertAlmostEqual(gas.recovery, 0.8 ** (1.0 / 3.0), delta=1e-15)
        with self.assertRaises(ValueError):
            GasProperties(1.2, 23.0, 3400.0, 8e-5, prandtl=-0.1)

    def test_eucken_estimate_without_prandtl(self) -> None:
        """Without a value the Eucken estimate ``4 g / (9 g - 5)`` is used.

        For ``g = 1.2``: ``4.8 / 5.8``.
        """
        self.assertAlmostEqual(_gas().prandtl_number, 4.8 / 5.8, delta=1e-15)

    def test_viscosity_exponent_domain(self) -> None:
        """The exponent must lie in ``[0, 4)``; both ends are decided."""
        for bad in (-0.1, 4.0, 5.0):
            with self.subTest(exponent=bad):
                with self.assertRaisesRegex(ValueError, r"\[0, 4\)"):
                    GasProperties(1.2, 23.0, 3400.0, 8e-5, viscosity_exponent=bad)
        self.assertEqual(
            GasProperties(
                1.2, 23.0, 3400.0, 8e-5, viscosity_exponent=0.0
            ).viscosity_exponent,
            0.0,
        )


class ContourRefusalTests(unittest.TestCase):
    """Tables and cones that cannot form a convergent-divergent nozzle."""

    def test_short_or_unequal_table(self) -> None:
        """Fewer than five points, or unequal lengths, are refused."""
        with self.assertRaisesRegex(ValueError, "at least 5"):
            NozzleContour((0.0, 1.0, 2.0, 3.0), (3.0, 2.0, 1.0, 2.0), 1.0)
        with self.assertRaisesRegex(ValueError, "same length"):
            NozzleContour((0, 1, 2, 3, 4, 5), (3.0, 2.0, 1.0, 2.0, 3.0), 1.0)

    def test_radius_rising_before_the_throat(self) -> None:
        """Radii 3, 1, 2, 0.5, 2: the minimum is at index 3 but 2 > 1 before it."""
        with self.assertRaisesRegex(ValueError, "non-increasing up to the throat"):
            NozzleContour((0, 1, 2, 3, 4), (3.0, 1.0, 2.0, 0.5, 2.0), 1.0)

    def test_expansion_ratio_must_exceed_one(self) -> None:
        """An expansion ratio of exactly 1 is not a nozzle."""
        with self.assertRaisesRegex(ValueError, "must exceed 1"):
            conical_contour(
                throat_radius=RT,
                chamber_radius=0.09,
                cylinder_length=0.2,
                expansion_ratio=1.0,
            )

    def test_half_angle_at_a_right_angle(self) -> None:
        """A cone half-angle of ``pi/2`` (either cone) is refused."""
        for key in ("convergence_half_angle", "divergence_half_angle"):
            with self.subTest(angle=key):
                with self.assertRaisesRegex(ValueError, "below pi/2"):
                    conical_contour(
                        throat_radius=RT,
                        chamber_radius=0.09,
                        cylinder_length=0.2,
                        expansion_ratio=15.0,
                        **{key: math.pi / 2},
                    )

    def test_exit_radius_inside_the_downstream_arc(self) -> None:
        """An exit radius not above the arc end ``r_t + r_d (1 - cos th)`` fails.

        With ``r_d = 10 r_t`` and ``th = 0.5``: ``r_c = r_t (1 + 10 (1 - cos
        0.5)) = 2.2448 r_t``; ``epsilon = 2`` gives ``r_e = 1.414 r_t``.
        """
        with self.assertRaisesRegex(ValueError, "too small for the downstream arc"):
            conical_contour(
                throat_radius=RT,
                chamber_radius=0.09,
                cylinder_length=0.2,
                expansion_ratio=2.0,
                divergence_half_angle=0.5,
                downstream_arc_ratio=10.0,
            )


class TypeAndDomainTests(unittest.TestCase):
    """Wrong classes and negative Mach numbers are refused by name."""

    def test_station_profile_needs_a_contour(self) -> None:
        """A tuple in place of a contour is a type error."""
        with self.assertRaisesRegex(TypeError, "NozzleContour"):
            station_profile((0.0, 1.0), GAMMA)  # type: ignore[arg-type]

    def test_negative_mach_is_refused(self) -> None:
        """Both Mach-dependent wall temperatures refuse ``M < 0``."""
        with self.assertRaisesRegex(ValueError, "mach must be non-negative"):
            adiabatic_wall_temperature(_gas(), -0.1)
        with self.assertRaisesRegex(ValueError, "mach must be non-negative"):
            bartz_property_correction(_gas(), mach=-0.1, wall_temperature=800.0)

    def test_zero_mach_recovers_the_chamber_temperature(self) -> None:
        """At ``M = 0``: ``z = 1`` and ``T_aw = T_c (1 + 0) / 1 = T_c``."""
        self.assertEqual(adiabatic_wall_temperature(_gas(), 0.0), 3400.0)

    def test_bartz_functions_need_gas_properties(self) -> None:
        """Gas arguments that are not :class:`GasProperties` are type errors."""
        with self.assertRaisesRegex(TypeError, "GasProperties"):
            bartz_base_coefficient(
                gas="air",  # type: ignore[arg-type]
                chamber_pressure=6e6,
                characteristic_velocity=1750.0,
                throat_diameter=0.1,
                curvature_radius=0.1,
                area_ratio=1.0,
            )
        with self.assertRaisesRegex(TypeError, "GasProperties"):
            bartz_property_correction(
                "air",  # type: ignore[arg-type]
                mach=1.0,
                wall_temperature=800.0,
            )
        with self.assertRaisesRegex(TypeError, "GasProperties"):
            adiabatic_wall_temperature("air", 1.0)  # type: ignore[arg-type]

    def test_bartz_base_area_ratio_below_one(self) -> None:
        """An area ratio below 1 lies inside the throat and is refused."""
        with self.assertRaisesRegex(ValueError, "at least 1"):
            bartz_base_coefficient(
                gas=_gas(),
                chamber_pressure=6e6,
                characteristic_velocity=1750.0,
                throat_diameter=0.1,
                curvature_radius=0.1,
                area_ratio=0.99,
            )

    def test_bartz_heat_transfer_coefficient_needs_gas_properties(self) -> None:
        """The combined Bartz coefficient also checks its gas argument."""
        with self.assertRaisesRegex(TypeError, "GasProperties"):
            bartz_heat_transfer_coefficient(
                gas=None,  # type: ignore[arg-type]
                chamber_pressure=6e6,
                characteristic_velocity=1750.0,
                throat_diameter=0.1,
                curvature_radius=0.1,
                area_ratio=1.0,
                mach=0.1,
                wall_temperature=800.0,
            )

    def test_coolant_coefficient_needs_its_classes(self) -> None:
        """Channel and coolant arguments are checked by class."""
        with self.assertRaisesRegex(TypeError, "ChannelGeometry"):
            coolant_side_coefficient("c", _coolant(), 1.0)  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "CoolantProperties"):
            coolant_side_coefficient(_channel(), "c", 1.0)  # type: ignore[arg-type]

    def test_regenerative_cooling_needs_gas_properties(self) -> None:
        """The marching solver checks its gas argument before any work."""
        profile = station_profile(_contour(), GAMMA, 11)
        with self.assertRaisesRegex(TypeError, "GasProperties"):
            solve_regenerative_cooling(
                profile,
                gas="air",  # type: ignore[arg-type]
                coolant=_coolant(),
                channel=_channel(),
                **_operating(),
            )

    def test_model_builder_checks_each_class(self) -> None:
        """The probabilistic model refuses a gas, coolant or channel of another type."""
        profile = station_profile(_contour(), GAMMA, 11)
        good = {
            "profile": profile,
            "gas": _gas(),
            "coolant": _coolant(),
            "channel": _channel(),
            "chamber_pressure": Normal(6e6, 1e5),
            "characteristic_velocity": 1750.0,
            "coolant_mass_flow": 11.0,
            "coolant_inlet_temperature": 290.0,
            "wall_conductivity": 320.0,
            "wall_thickness": 1e-3,
        }
        for key, name in (
            ("gas", "GasProperties"),
            ("coolant", "CoolantProperties"),
            ("channel", "ChannelGeometry"),
        ):
            with self.subTest(argument=key):
                with self.assertRaisesRegex(TypeError, name):
                    nozzle_cooling_model(**{**good, key: object()})


class SubsonicMachTests(unittest.TestCase):
    """The subsonic root of the area-Mach relation."""

    def test_subsonic_root_reproduces_the_area_ratio(self) -> None:
        """``A/A*(M)`` at the returned Mach equals the requested ratio.

        The isentropic area ratio is evaluated here from its closed form;
        bisection stops at a relative bracket of 1e-15, and ``A/A*`` has
        relative slope ``-1/M`` near ``M = 0.2`` so a bracket error of 1e-15
        moves the ratio by about 1e-14 relative.
        """
        for ratio in (1.5, 4.0):
            with self.subTest(ratio=ratio):
                mach = local_mach(GAMMA, ratio, supersonic=False)
                self.assertLess(mach, 1.0)
                z = 1.0 + 0.5 * (GAMMA - 1.0) * mach * mach
                expo = (GAMMA + 1.0) / (2.0 * (GAMMA - 1.0))
                back = (1.0 / mach) * (2.0 / (GAMMA + 1.0) * z) ** expo
                self.assertAlmostEqual(back / ratio, 1.0, delta=1e-13)

    def test_unit_area_ratio_is_sonic(self) -> None:
        """``A/A_t = 1`` is exactly sonic on either branch."""
        self.assertEqual(local_mach(GAMMA, 1.0, supersonic=False), 1.0)
        self.assertEqual(local_mach(GAMMA, 1.0, supersonic=True), 1.0)


class MarchingStopTests(unittest.TestCase):
    """A marching solve stopped before its fixed point reports it."""

    def test_step_cap_below_the_needed_iterations(self) -> None:
        """With three fixed-point iterations per step the solve does not converge.

        The same case converges with the default cap, which fixes that the
        cap alone is responsible; the energy balance
        ``mdot c_p (T_out - T_in) = integral q'`` then holds only to the
        marching tolerance, so the unconverged result is flagged, not
        presented as a solution.
        """
        profile = station_profile(_contour(), GAMMA, 41)
        kwargs = {
            "gas": _gas(),
            "coolant": _coolant(),
            "channel": _channel(),
            **_operating(),
        }
        good = solve_regenerative_cooling(profile, **kwargs)
        self.assertTrue(good.converged)
        self.assertEqual(good.stop_reason, "converged")
        for flow in ("counter", "co"):
            with self.subTest(flow=flow):
                bad = solve_regenerative_cooling(
                    profile, flow=flow, max_iterations=3, **kwargs
                )
                self.assertFalse(bad.converged)
                self.assertEqual(bad.stop_reason, "marching_step_not_converged")

    def test_starved_coolant_reaches_the_recovery_temperature(self) -> None:
        """A coolant flow of 1 g/s is heated past the gas recovery temperature."""
        profile = station_profile(_contour(), GAMMA, 41)
        with self.assertRaisesRegex(ValueError, "recovery temperature"):
            solve_regenerative_cooling(
                profile,
                gas=_gas(),
                coolant=_coolant(),
                channel=_channel(),
                **_operating(coolant_mass_flow=1e-3),
            )


if __name__ == "__main__":
    unittest.main()
