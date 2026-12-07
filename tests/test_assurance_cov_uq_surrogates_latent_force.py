"""Boundary tests for the guard branches of ``uq.surrogates.latent_force``.

Refusals are asserted by exception type and a fragment of the message that
names the reason. Positive cases follow from the documentation: the force felt
by channel ``c`` is ``S_c f(t)``, so its mean is the unit-force mean times
``S_c`` and its variance is the unit-force variance times ``S_c^2``; a fit
with a parameter group held fixed must leave that group at its start value;
a second-order channel with ``zeta = 0`` has no free damping parameter
(``log zeta`` does not exist), so a fit leaves ``zeta`` at zero.
"""

from __future__ import annotations

import math
import unittest

from uncertis.core.random_streams import resolve_stream
from uncertis.uq.surrogates.latent_force import (
    LatentForceChannel,
    fit_latent_force_model,
    fit_latent_force_state_space,
    latent_force_model,
    state_space_latent_force_log_likelihood,
)


def _toy_data() -> tuple[list[list[float]], list[list[float]]]:
    """Return two channels of a noisy sine with unequal lengths."""
    generator = resolve_stream(5).child("toy").generator()
    times = [[0.45 * i + 0.11 * c + 0.2 for i in range(6 - c)] for c in range(2)]
    values = [
        [math.sin(0.8 * t + c) + 0.05 * generator.gauss(0.0, 1.0) for t in row]
        for c, row in enumerate(times)
    ]
    return times, values


_DECAYS = (0.9, 0.5)
_SENSITIVITIES = (1.0, 0.7)
_BASALS = (0.0, 0.1)
_ELL = 1.0
_NOISE = (0.01, 0.01)


class SeriesGuardTests(unittest.TestCase):
    """Refusals of the shared per-channel input checks."""

    def test_text_instead_of_sequences_is_a_type_error(self) -> None:
        """Strings are sequences of characters, not of series."""
        with self.assertRaisesRegex(TypeError, "sequences of sequences"):
            latent_force_model(
                "ab", "cd", _DECAYS, _SENSITIVITIES, _BASALS, _ELL, _NOISE
            )

    def test_no_channel_is_refused(self) -> None:
        """An empty study has nothing to fit."""
        with self.assertRaisesRegex(ValueError, "at least one channel"):
            latent_force_model([], [], _DECAYS, _SENSITIVITIES, _BASALS, _ELL, _NOISE)

    def test_empty_channel_is_refused(self) -> None:
        """A channel without observations is refused and named."""
        with self.assertRaisesRegex(ValueError, "channel 0: at least one observation"):
            latent_force_model([[]], [[]], (1.0,), (1.0,), (0.0,), _ELL, (0.01,))

    def test_per_channel_parameters_must_match_the_channel_count(self) -> None:
        """One decay for two channels, one sensitivity, and one noise are refused."""
        times, values = _toy_data()
        with self.assertRaisesRegex(ValueError, "decays must have one entry"):
            latent_force_model(
                times, values, (0.9,), _SENSITIVITIES, _BASALS, _ELL, _NOISE
            )
        with self.assertRaisesRegex(ValueError, "sensitivities must have one entry"):
            latent_force_model(times, values, _DECAYS, (1.0,), _BASALS, _ELL, _NOISE)
        with self.assertRaisesRegex(ValueError, "noise_variances must have one entry"):
            latent_force_model(
                times, values, _DECAYS, _SENSITIVITIES, _BASALS, _ELL, (0.01,)
            )


class ForcePredictionTests(unittest.TestCase):
    """The channel argument of the force prediction."""

    @classmethod
    def setUpClass(cls) -> None:
        """Condition a two-channel model with known parameters."""
        times, values = _toy_data()
        cls.model = latent_force_model(
            times, values, _DECAYS, _SENSITIVITIES, _BASALS, _ELL, _NOISE
        )

    def test_channel_must_be_an_integer_in_range(self) -> None:
        """A float and an index past the last channel are refused."""
        with self.assertRaisesRegex(TypeError, "channel must be an integer"):
            self.model.predict_force([1.0], channel=1.5)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "channel index out of range"):
            self.model.predict_force([1.0], channel=2)

    def test_channel_force_is_scaled_by_the_sensitivity(self) -> None:
        """Mean scales with S_1 = 0.7 and variance with S_1^2 = 0.49."""
        unit = self.model.predict_force([1.0, 2.0])
        felt = self.model.predict_force([1.0, 2.0], channel=1)
        for plain, scaled in zip(unit.mean, felt.mean, strict=True):
            self.assertAlmostEqual(scaled / plain, 0.7, delta=1e-12)
        for plain, scaled in zip(unit.variance, felt.variance, strict=True):
            self.assertAlmostEqual(scaled / plain, 0.49, delta=1e-12)


class FitGuardTests(unittest.TestCase):
    """Refusals and options of the first-order latent force fit."""

    def test_times_must_span_a_positive_interval(self) -> None:
        """All observations at t = 0 leave no time scale for the start."""
        with self.assertRaisesRegex(ValueError, "span a positive interval"):
            fit_latent_force_model([[0.0, 0.0, 0.0]], [[1.0, 2.0, 3.0]])

    def test_restarts_must_be_a_positive_integer(self) -> None:
        """Zero restarts and a bool are refused."""
        times, values = _toy_data()
        with self.assertRaisesRegex(TypeError, "restarts must be a positive integer"):
            fit_latent_force_model(times, values, restarts=0)
        with self.assertRaisesRegex(TypeError, "restarts must be a positive integer"):
            fit_latent_force_model(times, values, restarts=True)  # type: ignore[arg-type]

    def test_unknown_fixed_group_is_named(self) -> None:
        """An unknown group name is refused with the valid choices."""
        times, values = _toy_data()
        with self.assertRaisesRegex(ValueError, "unknown parameter group"):
            fit_latent_force_model(times, values, fixed=("bogus",))

    def test_fixing_every_group_leaves_nothing_to_fit(self) -> None:
        """All five groups fixed is refused."""
        times, values = _toy_data()
        with self.assertRaisesRegex(ValueError, "nothing to fit"):
            fit_latent_force_model(
                times,
                values,
                fixed=(
                    "decays",
                    "sensitivities",
                    "basals",
                    "lengthscale",
                    "noise_variances",
                ),
            )

    def test_singular_covariance_at_every_start_is_reported(self) -> None:
        """Repeated times with a fixed 1e-30 noise never give a valid start."""
        with self.assertRaisesRegex(ValueError, "no start gave a valid"):
            fit_latent_force_model(
                [[1.0, 1.0, 1.0, 1.0]],
                [[0.1, 0.1, 0.1, 0.1]],
                initial_noise_variances=(1e-30,),
                fixed=("noise_variances",),
            )

    def test_restarts_and_initial_basals_are_used(self) -> None:
        """Three restarts from given basals return the best of the starts.

        Decays and basals are fixed, so the fitted basals equal the given
        ones; the evidence of the best of three starts is at least that of one
        start because the first start is the common one.
        """
        times, values = _toy_data()
        options = {
            "initial_basals": _BASALS,
            "fixed": ("decays", "basals"),
            "seed": 2,
            "max_iterations": 5,
        }
        single = fit_latent_force_model(times, values, restarts=1, **options)  # type: ignore[arg-type]
        several = fit_latent_force_model(times, values, restarts=3, **options)  # type: ignore[arg-type]
        for got, want in zip(several.basals, _BASALS, strict=True):
            self.assertAlmostEqual(got, want, delta=1e-12)
        self.assertGreaterEqual(
            several.log_marginal_likelihood, single.log_marginal_likelihood
        )


class StateSpaceGuardTests(unittest.TestCase):
    """Refusals and free-group selection of the state-space model."""

    def test_channel_coefficient_count_must_equal_the_order(self) -> None:
        """A first-order channel carries exactly one coefficient."""
        with self.assertRaisesRegex(ValueError, "`order` entries"):
            LatentForceChannel(1, (1.0, 2.0), 1.0)

    def test_series_count_must_match_the_channel_count(self) -> None:
        """Two series for one channel are refused."""
        channel = [LatentForceChannel(1, (1.0,), 1.0)]
        with self.assertRaisesRegex(ValueError, "one entry per channel"):
            state_space_latent_force_log_likelihood(
                channel, [[1.0], [2.0]], [[0.0], [0.1]], lengthscale=1.0
            )

    def _data(self) -> tuple[list[list[float]], list[list[float]]]:
        """Return one channel of eight samples of a sine."""
        times = [[0.5 * i for i in range(1, 9)]]
        return times, [[math.sin(t) for t in times[0]]]

    def _channel(self) -> list[LatentForceChannel]:
        """Return an undamped second-order channel (zeta = 0)."""
        return [LatentForceChannel(2, (1.0, 0.0), 1.0, 0.0, 0.01)]

    def test_empty_free_set_is_refused(self) -> None:
        """No free group means no free parameter."""
        times, values = self._data()
        with self.assertRaisesRegex(ValueError, "no free parameters"):
            fit_latent_force_state_space(
                self._channel(), times, values, lengthscale=1.0, free=()
            )

    def test_each_single_group_changes_only_itself(self) -> None:
        """Freeing one group leaves every other field at its start value."""
        times, values = self._data()
        start = self._channel()[0]
        cases = {
            "sensitivity": "sensitivity",
            "level": "level",
            "noise": "noise_variance",
        }
        for group, field in cases.items():
            with self.subTest(group=group):
                fit = fit_latent_force_state_space(
                    self._channel(),
                    times,
                    values,
                    lengthscale=1.0,
                    free=(group,),
                    max_iterations=2,
                )
                got = fit.channels[0]
                self.assertEqual(fit.lengthscale, 1.0)
                self.assertEqual(got.coefficients, start.coefficients)
                for other in ("sensitivity", "level", "noise_variance"):
                    if other != field:
                        self.assertEqual(getattr(got, other), getattr(start, other))
                self.assertNotEqual(getattr(got, field), getattr(start, field))

    def test_lengthscale_alone_is_free(self) -> None:
        """Only the force length-scale moves when it is the free group."""
        times, values = self._data()
        start = self._channel()[0]
        fit = fit_latent_force_state_space(
            self._channel(),
            times,
            values,
            lengthscale=1.0,
            free=("lengthscale",),
            max_iterations=2,
        )
        self.assertNotEqual(fit.lengthscale, 1.0)
        self.assertEqual(fit.channels[0], start)

    def test_undamped_channel_keeps_zero_damping(self) -> None:
        """With zeta = 0 only omega is free; zeta stays exactly zero."""
        times, values = self._data()
        fit = fit_latent_force_state_space(
            self._channel(),
            times,
            values,
            lengthscale=1.0,
            free=("coefficients",),
            max_iterations=2,
        )
        omega, zeta = fit.channels[0].coefficients
        self.assertNotEqual(omega, 1.0)
        self.assertEqual(zeta, 0.0)


if __name__ == "__main__":
    unittest.main()
