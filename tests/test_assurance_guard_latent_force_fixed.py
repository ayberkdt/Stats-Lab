"""Held parameter groups of the latent force fit must stay exactly where they were put.

``fit_latent_force_model`` optimises the equilibrium level ``mu = B / D``
instead of the basal input ``B``. Holding ``mu`` while the decays move lets
``B = mu D`` drift, so ``fixed=("basals",)`` used to return other basals than
the ones given. Holding ``B`` itself changes the gradient with respect to a log
decay: at fixed ``B`` it is the plain partial derivative of the log evidence
``d/d log D |_B``, without the term ``B d/dB`` that the ``mu`` coordinates add.
The tests compare the returned values with the inputs exactly, and the
optimiser's reported gradient norm with central differences of the public log
likelihood, which is an independent evaluation of the same function.

References:
    [EQ-SUR-LFM-004], [REF-ALVAREZ-LUENGO-LAWRENCE-2013].

"""

from __future__ import annotations

import math
import unittest
from collections.abc import Callable

from uncertis.core.random_streams import resolve_stream
from uncertis.uq.surrogates.latent_force import (
    LatentForceModel,
    fit_latent_force_model,
    latent_force_log_likelihood,
)

_BASALS = (0.0, 0.1)
_STEP = 1e-5


def toy_data() -> tuple[list[list[float]], list[list[float]]]:
    """Return two channels of a noisy sine with unequal lengths."""
    generator = resolve_stream(5).child("toy").generator()
    times = [[0.45 * i + 0.11 * c + 0.2 for i in range(6 - c)] for c in range(2)]
    values = [
        [math.sin(0.8 * t + c) + 0.05 * generator.gauss(0.0, 1.0) for t in row]
        for c, row in enumerate(times)
    ]
    return times, values


def log_evidence(
    model: LatentForceModel,
    decays: tuple[float, ...],
    sensitivities: tuple[float, ...],
    basals: tuple[float, ...],
    lengthscale: float,
    noise: tuple[float, ...],
) -> float:
    """Return the log likelihood of the model's data at the given parameters."""
    return latent_force_log_likelihood(
        model.times,
        model.values,
        decays,
        sensitivities,
        basals,
        lengthscale,
        noise,
        initial_values=model.initial_values,
        gradient=False,
    ).log_likelihood


def central(function: Callable[[float], float], x: float) -> float:
    """Return the central difference of a scalar function at ``x``."""
    return (function(x + _STEP) - function(x - _STEP)) / (2.0 * _STEP)


def gradient_norm_at_fixed_basals(
    model: LatentForceModel,
    groups: tuple[str, ...] = (
        "decays",
        "sensitivities",
        "lengthscale",
        "noise_variances",
    ),
) -> float:
    """Return the norm of the evidence gradient over the named groups.

    Coordinates are the log decays, the sensitivities, the log length-scale and
    the log noise variances; every partial derivative is a central difference
    of the public log likelihood with the basal inputs ``B`` themselves fixed.

    """
    count = len(model.decays)

    def replaced(values: tuple[float, ...], c: int, new: float) -> tuple[float, ...]:
        """Return ``values`` with entry ``c`` replaced by ``new``."""
        return tuple(new if i == c else v for i, v in enumerate(values))

    def evidence(
        decays: tuple[float, ...] | None = None,
        sensitivities: tuple[float, ...] | None = None,
        lengthscale: float | None = None,
        noise: tuple[float, ...] | None = None,
    ) -> float:
        """Return the evidence with some parameters replaced."""
        return log_evidence(
            model,
            model.decays if decays is None else decays,
            model.sensitivities if sensitivities is None else sensitivities,
            model.basals,
            model.lengthscale if lengthscale is None else lengthscale,
            model.noise_variances if noise is None else noise,
        )

    parts: list[float] = []
    for c in range(count):
        if "decays" in groups:
            parts.append(
                central(
                    lambda v, c=c: evidence(
                        decays=replaced(model.decays, c, math.exp(v))
                    ),
                    math.log(model.decays[c]),
                )
            )
        if "sensitivities" in groups:
            parts.append(
                central(
                    lambda v, c=c: evidence(
                        sensitivities=replaced(model.sensitivities, c, v)
                    ),
                    model.sensitivities[c],
                )
            )
        if "noise_variances" in groups:
            parts.append(
                central(
                    lambda v, c=c: evidence(
                        noise=replaced(model.noise_variances, c, math.exp(v))
                    ),
                    math.log(model.noise_variances[c]),
                )
            )
    if "lengthscale" in groups:
        parts.append(
            central(
                lambda v: evidence(lengthscale=math.exp(v)),
                math.log(model.lengthscale),
            )
        )
    return math.sqrt(sum(p * p for p in parts))


class HeldBasalsStayExactly(unittest.TestCase):
    """The returned basals equal the initial ones whatever the decays do."""

    def test_basals_are_returned_unchanged(self) -> None:
        """Different iteration caps and restart counts all return the input."""
        times, values = toy_data()
        for restarts in (1, 3):
            for iterations in (1, 5, 40):
                with self.subTest(restarts=restarts, iterations=iterations):
                    fit = fit_latent_force_model(
                        times,
                        values,
                        initial_basals=_BASALS,
                        fixed=("basals",),
                        restarts=restarts,
                        seed=2,
                        max_iterations=iterations,
                    )
                    self.assertEqual(fit.basals, _BASALS)

    def test_decays_still_move_when_only_basals_are_held(self) -> None:
        """Holding the basals does not hold the decays."""
        times, values = toy_data()
        start = fit_latent_force_model(
            times,
            values,
            initial_basals=_BASALS,
            fixed=("basals", "decays"),
            max_iterations=5,
        )
        moved = fit_latent_force_model(
            times,
            values,
            initial_basals=_BASALS,
            initial_decays=start.decays,
            fixed=("basals",),
            max_iterations=40,
        )
        self.assertNotEqual(moved.decays, start.decays)
        self.assertGreater(moved.log_marginal_likelihood, start.log_marginal_likelihood)

    def test_both_groups_held_keep_both(self) -> None:
        """Holding decays and basals together leaves both exactly as given."""
        times, values = toy_data()
        decays = (0.9, 0.5)
        fit = fit_latent_force_model(
            times,
            values,
            initial_decays=decays,
            initial_basals=_BASALS,
            fixed=("decays", "basals"),
            max_iterations=5,
        )
        self.assertEqual(fit.basals, _BASALS)
        for got, want in zip(fit.decays, decays, strict=True):
            self.assertAlmostEqual(got, want, places=14)

    def test_reported_gradient_matches_central_differences(self) -> None:
        """The gradient norm at a non-converged stop is the true one at fixed B."""
        times, values = toy_data()
        for iterations in (2, 5):
            with self.subTest(iterations=iterations):
                fit = fit_latent_force_model(
                    times,
                    values,
                    initial_basals=_BASALS,
                    fixed=("basals",),
                    restarts=1,
                    seed=2,
                    max_iterations=iterations,
                )
                expected = gradient_norm_at_fixed_basals(fit)
                self.assertAlmostEqual(fit.gradient_norm / expected, 1.0, delta=1e-4)

    def test_converged_fit_has_vanishing_gradient_at_fixed_basals(self) -> None:
        """A converged fit is a stationary point of the evidence at fixed B."""
        times, values = toy_data()
        fit = fit_latent_force_model(
            times,
            values,
            initial_basals=_BASALS,
            initial_lengthscale=1.0,
            initial_noise_variances=(0.01, 0.01),
            fixed=("basals", "lengthscale", "noise_variances"),
            max_iterations=400,
            gradient_tolerance=1e-6,
        )
        self.assertTrue(fit.converged)
        norm = gradient_norm_at_fixed_basals(fit, ("decays", "sensitivities"))
        self.assertLess(norm, 1e-4)


class FreeBasalsStillMove(unittest.TestCase):
    """Neighbouring requests keep their behaviour."""

    def test_basals_are_fitted_when_not_held(self) -> None:
        """With the basals free the fit changes them from the start values."""
        times, values = toy_data()
        fit = fit_latent_force_model(
            times,
            values,
            initial_basals=_BASALS,
            fixed=("decays",),
            initial_decays=(0.9, 0.5),
            max_iterations=40,
        )
        self.assertNotEqual(fit.basals, _BASALS)


if __name__ == "__main__":
    unittest.main()
