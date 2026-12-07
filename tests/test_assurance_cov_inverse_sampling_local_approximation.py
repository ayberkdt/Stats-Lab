"""Guard branches of the local-approximation samplers.

Refusals are checked for exception type and the reason in the message. The
fits use data from the linear map ``G(a, b) = a + 2 b``, which a local linear
regression reproduces exactly, so ``G(0.5, 0.3) = 1.1``. A stored point whose
removal leaves the other design points collinear has leverage one, and its
leave-one-out shift is infinite; a bandwidth of zero (every neighbour at the
query) leaves no weighting and the fit is reported as ill conditioned.

References:
    [EQ-INV-LOCAL-001], [EQ-INV-LOCAL-002], [EQ-INV-LOCAL-004],
    [EQ-INV-LOCAL-006], [REF-CONRAD-MARZOUK-PILLAI-SMITH-2016].

"""

from __future__ import annotations

import math
import unittest

from uncertis.inverse.sampling.local_approximation import (
    local_approximation_delayed_acceptance,
    local_approximation_metropolis,
    local_weighted_fit,
)

COLLINEAR = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]
BOX = 3.0


def forward(point: tuple[float, ...]) -> tuple[float, ...]:
    """Return ``a + 2 b``, a linear map reproduced exactly by a local fit."""
    return (point[0] + 2.0 * point[1],)


def box_prior(point: tuple[float, ...]) -> float:
    """Return 0 inside the square of half width 3 and ``-inf`` outside."""
    return 0.0 if max(abs(point[0]), abs(point[1])) < BOX else -math.inf


class LocalFitGuards(unittest.TestCase):
    """Argument checks and degenerate designs of the local regression."""

    def test_query_must_be_non_empty(self) -> None:
        """A query with no coordinates is refused."""
        with self.assertRaisesRegex(ValueError, "query must be non-empty"):
            local_weighted_fit([(0.0,)] * 3, [(1.0,)] * 3, ())

    def test_points_must_be_non_empty(self) -> None:
        """No stored points leave nothing to fit."""
        with self.assertRaisesRegex(ValueError, "points must be non-empty"):
            local_weighted_fit([], [], (0.0,))

    def test_stored_values_have_equal_length(self) -> None:
        """Outputs of one and two components cannot be fitted together."""
        with self.assertRaisesRegex(ValueError, "same length"):
            local_weighted_fit(
                [(0.0,), (1.0,), (2.0,)],
                [(1.0,), (2.0, 3.0), (3.0,)],
                (0.5,),
                order=1,
                neighbours=3,
            )

    def test_condition_limit_must_exceed_one(self) -> None:
        """A condition number is at least one, so a limit of 1 is refused."""
        with self.assertRaisesRegex(ValueError, "condition_limit must exceed 1"):
            local_weighted_fit(
                [(0.0,)] * 3, [(1.0,)] * 3, (0.0,), order=1, condition_limit=1.0
            )

    def test_all_neighbours_at_the_query_are_ill_conditioned(self) -> None:
        """Three stored points at the query give bandwidth zero and no fit."""
        fit = local_weighted_fit(
            [(0.0,)] * 3, [(1.0,), (2.0,), (3.0,)], (0.0,), order=1, neighbours=3
        )
        self.assertEqual(fit.status, "ill_conditioned")
        self.assertIsNone(fit.value)
        self.assertEqual(fit.condition, math.inf)

    def test_isolated_point_has_infinite_leave_one_out_shift(self) -> None:
        """Three collinear points and one off the line: that one has leverage 1.

        Removing ``(0, 1)`` leaves a rank-two design for three parameters, so
        the fit passes through it and its leave-one-out shift is infinite; the
        other shifts are finite. The data are linear, so the value at
        ``(0.5, 0.3)`` is 1.1 up to rounding (tolerance 1e-9).
        """
        points = [*COLLINEAR, (0.0, 1.0)]
        fit = local_weighted_fit(
            points, [forward(p) for p in points], (0.5, 0.3), order=1, neighbours=4
        )
        self.assertEqual(fit.status, "ok")
        assert fit.value is not None
        self.assertAlmostEqual(fit.value[0], 1.1, delta=1e-9)
        infinite = [i for i, shift in enumerate(fit.loo_shifts) if math.isinf(shift[0])]
        self.assertEqual(len(infinite), 1)
        self.assertEqual(points[fit.neighbours[infinite[0]]], (0.0, 1.0))


class ChainSetupGuards(unittest.TestCase):
    """The adaptive chain validates the problem before it samples."""

    def run_chain(self, **overrides: object) -> object:
        """Run a short chain from ``(0.5, 0.3)`` with the given overrides."""
        args: dict[str, object] = {
            "noise_std": 1.0,
            "log_prior": box_prior,
            "initial": (0.5, 0.3),
            "step": 0.5,
            "samples": 10,
            "order": 1,
            "neighbours": 4,
            "seed": 3,
        }
        args.update(overrides)
        return local_approximation_metropolis(forward, [1.0], **args)  # type: ignore[arg-type]

    def test_log_prior_must_be_callable(self) -> None:
        """A number is not a log-prior."""
        with self.assertRaisesRegex(TypeError, "log_prior must be callable"):
            self.run_chain(log_prior=0.0)

    def test_noise_vector_length_and_acceptance(self) -> None:
        """A noise vector must match the data; a matching one is accepted."""
        with self.assertRaisesRegex(ValueError, "match the data length"):
            self.run_chain(noise_std=[1.0, 1.0])
        result = self.run_chain(noise_std=[1.0])
        self.assertEqual(len(result.samples), 10)  # type: ignore[attr-defined]

    def test_nan_log_prior_is_refused(self) -> None:
        """A log-prior returning nan at the start is refused."""
        with self.assertRaisesRegex(ValueError, "NaN or"):
            self.run_chain(log_prior=lambda point: math.nan)

    def test_initial_design_dimension(self) -> None:
        """A design point of one coordinate in a two-dimensional problem."""
        with self.assertRaisesRegex(ValueError, "must match the dimension"):
            self.run_chain(initial_design=[(0.0,)])

    def test_initial_design_points_are_stored_once(self) -> None:
        """Design points outside the prior support and the start itself.

        Three collinear points and the start are four truly evaluated points;
        a design point outside the support is not evaluated, and a start that
        is also listed in the design is not evaluated again. Without random
        or cross-validation refinement and with exactly ``k = 4`` stored
        points no other evaluation happens.
        """
        for design in (
            [*COLLINEAR, (10.0, 10.0)],
            [*COLLINEAR, (0.5, 0.3)],
        ):
            with self.subTest(design=design):
                result = self.run_chain(
                    initial_design=design, beta0=0.0, cv_tolerance=None
                )
                self.assertEqual(result.true_evaluations, 4)  # type: ignore[attr-defined]
                self.assertEqual(result.store_size, 4)  # type: ignore[attr-defined]

    def test_chain_never_enters_a_prior_free_region(self) -> None:
        """Every kept draw has finite prior density, though proposals leave."""
        narrow = lambda point: (  # noqa: E731
            0.0 if abs(point[0] - 0.5) < 0.3 and abs(point[1]) < 0.3 else -math.inf
        )
        result = self.run_chain(log_prior=narrow, initial=(0.5, 0.0), samples=30)
        self.assertTrue(
            all(narrow(draw) == 0.0 for draw in result.samples)  # type: ignore[attr-defined]
        )
        self.assertLess(result.acceptance_rate, 1.0)  # type: ignore[attr-defined]

    def test_infinite_indicator_triggers_cross_validation_refinement(self) -> None:
        """Four stored points with leverage one give an infinite indicator.

        The start ``(0, 1)`` is off the line of the three design points, so
        the local fit through all four stored points leaves it with leverage
        one; the cross-validation indicator is then infinite and exceeds any
        tolerance, which refines the store.
        """
        result = self.run_chain(
            initial=(0.0, 1.0),
            initial_design=COLLINEAR,
            beta0=0.0,
            samples=20,
        )
        counts = result.refinement_counts  # type: ignore[attr-defined]
        self.assertGreaterEqual(counts["cross_validation"], 1)
        first = result.refinement_log[0]  # type: ignore[attr-defined]
        self.assertEqual(first.reason, "cross_validation")
        self.assertEqual(first.indicator, math.inf)


class DelayedAcceptanceGuards(unittest.TestCase):
    """The frozen-store sampler validates its design and falls back."""

    def run_chain(self, **overrides: object) -> object:
        """Run a short delayed-acceptance chain with the given overrides."""
        circle = [
            (math.cos(2.0 * math.pi * i / 7.0), math.sin(2.0 * math.pi * i / 7.0))
            for i in range(7)
        ]
        args: dict[str, object] = {
            "noise_std": 1.0,
            "log_prior": lambda p: (
                0.0 if max(abs(p[0]), abs(p[1])) < 2.0 else -math.inf
            ),
            "initial": circle[0],
            "design": circle,
            "step": 0.3,
            "samples": 30,
            "order": 2,
            "neighbours": 7,
            "seed": 1,
        }
        args.update(overrides)
        return local_approximation_delayed_acceptance(forward, [1.0], **args)  # type: ignore[arg-type]

    def test_neighbours_and_condition_limit(self) -> None:
        """Five neighbours for six quadratic terms, and a limit of 1."""
        with self.assertRaisesRegex(ValueError, "at least p \\+ 1"):
            self.run_chain(neighbours=6)
        with self.assertRaisesRegex(ValueError, "condition_limit must exceed 1"):
            self.run_chain(condition_limit=1.0)

    def test_start_needs_a_finite_prior(self) -> None:
        """A start with ``-inf`` prior is refused."""
        with self.assertRaisesRegex(ValueError, "finite at the initial point"):
            self.run_chain(log_prior=lambda p: -math.inf)

    def test_design_dimension(self) -> None:
        """A design point of one coordinate is refused."""
        with self.assertRaisesRegex(ValueError, "design points must match"):
            self.run_chain(design=[(0.0,)])

    def test_store_needs_two_points(self) -> None:
        """A design that holds only the start leaves a store of one point."""
        with self.assertRaisesRegex(ValueError, "at least two points"):
            self.run_chain(design=[(1.0, 0.0)], initial=(1.0, 0.0))

    def test_circle_design_falls_back_to_a_linear_fit(self) -> None:
        """Seven points on a circle satisfy one quadratic relation.

        ``x^2 + y^2 = 1`` makes the quadratic regression rank deficient at
        every query, while the linear one is well posed, so every
        surrogate call falls back to the linear fit and none to the nearest
        value. The start is a design point, so it is not evaluated again.
        """
        result = self.run_chain()
        fallbacks = result.fallback_calls  # type: ignore[attr-defined]
        self.assertGreater(fallbacks["linear"], 0)
        self.assertEqual(fallbacks["nearest"], 0)
        self.assertEqual(result.store_size, 7)  # type: ignore[attr-defined]
        self.assertEqual(result.design_evaluations, 7)  # type: ignore[attr-defined]

    def test_too_small_store_falls_back_to_the_nearest_value(self) -> None:
        """A design with only two points inside the prior box has too few points.

        Seven neighbours cannot be found among two stored points, for the
        quadratic and the linear fit alike, so the surrogate uses the
        nearest stored value; design points on the line outside the support
        are not stored.
        """
        line = [(float(t), 0.0) for t in range(7)]
        result = self.run_chain(design=line, initial=(1.0, 0.0))
        self.assertEqual(result.store_size, 2)  # type: ignore[attr-defined]
        fallbacks = result.fallback_calls  # type: ignore[attr-defined]
        self.assertEqual(fallbacks["linear"], 0)
        self.assertGreater(fallbacks["nearest"], 0)


if __name__ == "__main__":
    unittest.main()
