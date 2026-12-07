"""Guards of the local weighted fit and the chains built on it.

The local polynomial fit reproduces any polynomial of its order exactly, so a
fit to values of a known affine or quadratic function must return the value of
that function at the query: this closed form does not use the routine. The fit
is also invariant to the common magnitude of the scales and of the point
spacing (the local coordinates ``(x - query) / (scale * bandwidth)`` do not
change), so the same data at spacings from ``1e-200`` to ``1e160`` and scales
from ``1e-300`` to ``1e300`` are fitted as at unit scale.

For the chains the messages must name the argument that is wrong: ``step`` for
the random-walk scale, ``noise_std`` for a standard deviation too small for
the residual.
"""

from __future__ import annotations

import math
import unittest

from uncertis.inverse.sampling.local_approximation import (
    local_approximation_delayed_acceptance,
    local_approximation_metropolis,
    local_weighted_fit,
)


def _forward(point: tuple[float, ...]) -> tuple[float]:
    """Return a smooth scalar output of a two-parameter point.

    Args:
        point: Parameter vector.

    Returns:
        One output.

    """
    return (point[0] + 0.5 * point[1],)


def _chain_kwargs() -> dict[str, object]:
    """Return the arguments shared by the chain calls.

    Returns:
        Keyword arguments for the two chain functions.

    """
    return {
        "noise_std": 1.0,
        "log_prior": lambda p: 0.0,
        "initial": (0.0, 0.0),
        "samples": 5,
        "seed": 1,
    }


class StepArgumentNameTests(unittest.TestCase):
    """A bad random-walk scale is reported as ``step``, not ``length_scales``."""

    BAD_STEPS = (0.0, -1.0, math.nan, math.inf, (1.0,), (1.0, 1.0, 1.0), (1.0, 0.0))

    def test_metropolis_names_step(self) -> None:
        """Zero, negative, NaN, infinite and wrong-length steps name ``step``."""
        for step in self.BAD_STEPS:
            with self.subTest(step=step):
                with self.assertRaisesRegex(ValueError, "step"):
                    local_approximation_metropolis(
                        _forward,
                        (0.0,),
                        step=step,
                        **_chain_kwargs(),  # type: ignore[arg-type]
                    )

    def test_wrong_type_names_step(self) -> None:
        """A step of the wrong type names ``step``."""
        with self.assertRaisesRegex(TypeError, "step"):
            local_approximation_metropolis(
                _forward,
                (0.0,),
                step="a",
                **_chain_kwargs(),  # type: ignore[arg-type]
            )

    def test_delayed_acceptance_names_step(self) -> None:
        """The delayed-acceptance variant names ``step`` too."""
        for step in self.BAD_STEPS:
            with self.subTest(step=step):
                with self.assertRaisesRegex(ValueError, "step"):
                    local_approximation_delayed_acceptance(
                        _forward,
                        (0.0,),
                        design=[(1.0, 0.0), (0.0, 1.0)],
                        step=step,  # type: ignore[arg-type]
                        **_chain_kwargs(),  # type: ignore[arg-type]
                    )

    def test_length_scales_still_name_length_scales(self) -> None:
        """A bad ``length_scales`` is still reported under its own name."""
        for scales in (0.0, -1.0, math.nan, (1.0,)):
            with self.subTest(length_scales=scales):
                with self.assertRaisesRegex(ValueError, "length_scales"):
                    local_approximation_metropolis(
                        _forward,
                        (0.0,),
                        step=0.5,
                        length_scales=scales,  # type: ignore[arg-type]
                        **_chain_kwargs(),  # type: ignore[arg-type]
                    )

    def test_valid_step_runs(self) -> None:
        """A scalar and a per-coordinate step run to the requested length."""
        for step in (0.5, (0.5, 0.25)):
            with self.subTest(step=step):
                result = local_approximation_metropolis(
                    _forward,
                    (0.0,),
                    step=step,
                    **_chain_kwargs(),  # type: ignore[arg-type]
                )
                self.assertEqual(len(result.samples), 5)


def _grid_points(spacing: float) -> list[tuple[float, float]]:
    """Return a 4 by 4 grid with the given spacing.

    Args:
        spacing: Distance between neighbouring grid points.

    Returns:
        The points ``(i * spacing, j * spacing)``.

    """
    return [(i * spacing, j * spacing) for i in range(4) for j in range(4)]


class LocalFitScaleTests(unittest.TestCase):
    """The local fit does not depend on the magnitude of spacing or scales."""

    @staticmethod
    def _values(
        points: list[tuple[float, float]], spacing: float
    ) -> list[tuple[float]]:
        """Return a quadratic function of the grid indices.

        Args:
            points: Grid points.
            spacing: The grid spacing.

        Returns:
            ``2 + 0.5 i - 0.25 j + 0.1 i j`` with ``i = x / spacing``.

        """
        return [
            (
                2.0
                + 0.5 * (x / spacing)
                - 0.25 * (y / spacing)
                + 0.1 * (x / spacing) * (y / spacing),
            )
            for x, y in points
        ]

    def test_exact_polynomial_at_every_spacing(self) -> None:
        """Quadratic data at spacings from 1e-200 to 1e160 give the exact value."""
        for spacing in (1e-200, 1e-100, 1e-3, 1.0, 1e3, 1e100, 1e160):
            with self.subTest(spacing=spacing):
                pts = _grid_points(spacing)
                query = (1.3 * spacing, 1.7 * spacing)
                fit = local_weighted_fit(
                    pts, self._values(pts, spacing), query, order=2, neighbours=16
                )
                self.assertEqual(fit.status, "ok")
                assert fit.value is not None
                want = 2.0 + 0.5 * 1.3 - 0.25 * 1.7 + 0.1 * 1.3 * 1.7
                self.assertAlmostEqual(fit.value[0], want, delta=1e-9)

    def test_exact_polynomial_at_every_length_scale(self) -> None:
        """Scales from 1e-300 to 1e300 give the same fit as unit scale."""
        pts = _grid_points(1.0)
        values = self._values(pts, 1.0)
        base = local_weighted_fit(pts, values, (1.3, 1.7), order=2, neighbours=16)
        assert base.value is not None
        for scale in (
            1e-300,
            1e-200,
            1e-160,
            1e-100,
            1e-3,
            1e3,
            1e100,
            1e160,
            1e200,
            1e300,
        ):
            with self.subTest(scale=scale):
                fit = local_weighted_fit(
                    pts,
                    values,
                    (1.3, 1.7),
                    order=2,
                    neighbours=16,
                    length_scales=scale,
                )
                self.assertEqual(fit.status, "ok")
                assert fit.value is not None
                self.assertAlmostEqual(fit.value[0], base.value[0], delta=1e-9)
                self.assertAlmostEqual(fit.condition / base.condition, 1.0, delta=1e-6)

    def test_unit_scale_is_unchanged(self) -> None:
        """At unit spacing the fit is exact to rounding, with status ``ok``."""
        pts = _grid_points(1.0)
        fit = local_weighted_fit(pts, self._values(pts, 1.0), (1.3, 1.7), order=2)
        self.assertEqual(fit.status, "ok")
        assert fit.value is not None
        want = 2.0 + 0.5 * 1.3 - 0.25 * 1.7 + 0.1 * 1.3 * 1.7
        self.assertAlmostEqual(fit.value[0], want, delta=1e-10)

    def test_unrepresentable_distance_is_refused(self) -> None:
        """A scaled distance above the largest float is refused with its reason."""
        pts = [(-1e308, 0.0), (1e308, 0.0), (0.0, 1e308), (0.0, -1e308)] * 2
        with self.assertRaisesRegex(ValueError, "representable"):
            local_weighted_fit(
                pts,
                [(0.0,)] * 8,
                (0.0, 0.0),
                order=1,
                length_scales=1e-10,
            )

    def test_coincident_points_stay_ill_conditioned(self) -> None:
        """Points that all coincide with the query remain ``ill_conditioned``."""
        pts = [(1.0, 1.0)] * 8
        fit = local_weighted_fit(pts, [(0.0,)] * 8, (1.0, 1.0), order=1)
        self.assertEqual(fit.status, "ill_conditioned")


class NoiseScaleTests(unittest.TestCase):
    """A noise standard deviation too small for the residual is named."""

    def test_tiny_noise_std_is_refused_by_name(self) -> None:
        """``noise_std = 1e-160`` makes the squared residual overflow: refused."""
        kwargs = _chain_kwargs()
        kwargs["noise_std"] = 1e-160
        for call in (
            lambda: local_approximation_metropolis(
                _forward,
                (1.0,),
                step=0.5,
                **kwargs,  # type: ignore[arg-type]
            ),
            lambda: local_approximation_delayed_acceptance(
                _forward,
                (1.0,),
                design=[(1.0, 0.0), (0.0, 1.0), (1.0, 1.0)],
                step=0.5,
                **kwargs,  # type: ignore[arg-type]
            ),
        ):
            with self.assertRaisesRegex(ValueError, "noise_std"):
                call()

    def test_small_noise_std_that_fits_is_accepted(self) -> None:
        """``noise_std = 1e-100`` with a residual of 1 is representable (1e200)."""
        kwargs = _chain_kwargs()
        kwargs["noise_std"] = 1e-100
        result = local_approximation_metropolis(
            _forward,
            (0.0,),
            step=0.5,
            **kwargs,  # type: ignore[arg-type]
        )
        self.assertEqual(len(result.samples), 5)


if __name__ == "__main__":
    unittest.main()
