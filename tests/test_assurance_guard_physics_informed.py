"""Physics-informed fits must refuse a loss with no active term.

The expected behaviour is the documented one: ``fit_pinn_1d`` raises
``ValueError`` when the effective loss ``w_res L_res + w_cond L_cond +
w_data L_data`` is identically zero, that is when every term is either
absent or has weight zero. For the residual ``u' + 1.5 u`` with ``u(0) = 1``
the unweighted loss terms of an untrained network are positive, so a reported
"gradient tolerance met" at iteration 0 can only come from a zero weight.

References:
    [EQ-SUR-PIML-002], [REF-RAISSI-PERDIKARIS-KARNIADAKIS-2019].

"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Sequence
from decimal import Decimal
from fractions import Fraction

from uncertis.uq.surrogates.physics_informed import (
    DeepONetDataset,
    PINNCondition,
    PINNLossWeights,
    compare_physics_ml_hybrid,
    deeponet_relative_error,
    fit_deeponet,
    fit_pinn_1d,
    fit_residual_hybrid,
)


def decay(t: float, u: object, du: object, d2u: object, theta: object) -> object:
    """Return the residual of ``u' = -1.5 u``."""
    return du + 1.5 * u  # type: ignore[operator]


def fit(**kwargs: object) -> object:
    """Run a tiny fit with the shared small settings."""
    options: dict[str, object] = {
        "hidden": (3,),
        "collocation_points": 4,
        "max_iterations": 5,
    }
    options.update(kwargs)
    return fit_pinn_1d(decay, (0.0, 1.0), **options)  # type: ignore[arg-type]


class InactiveLossTests(unittest.TestCase):
    """A loss whose every term has weight zero is refused, not 'converged'."""

    def test_all_weights_zero(self) -> None:
        """Weights (0, 0, 0) with a condition raise the documented refusal."""
        with self.assertRaisesRegex(ValueError, "no active term"):
            fit(conditions=[PINNCondition(0.0, 1.0)], weights=PINNLossWeights(0, 0, 0))

    def test_only_data_weight_without_data(self) -> None:
        """Weights (0, 0, 1) with a condition but no data raise the refusal."""
        with self.assertRaisesRegex(ValueError, "no active term"):
            fit(conditions=[PINNCondition(0.0, 1.0)], weights=PINNLossWeights(0, 0, 1))

    def test_only_condition_weight_but_condition_weight_zero(self) -> None:
        """Weights (0, 1, 1), no data, and a condition of weight 0 raise it."""
        with self.assertRaisesRegex(ValueError, "no active term"):
            fit(
                conditions=[PINNCondition(0.0, 1.0, weight=0.0)],
                weights=PINNLossWeights(0, 1, 1),
            )

    def test_data_weight_with_empty_data(self) -> None:
        """Weights (0, 0, 1) with explicitly empty data lack an active term."""
        with self.assertRaisesRegex(ValueError, "no active term"):
            fit(
                conditions=[PINNCondition(0.0, 1.0)],
                data_times=[],
                data_values=[],
                weights=PINNLossWeights(0, 0, 1),
            )

    def test_active_neighbours_still_fit(self) -> None:
        """One active term of each kind is enough: the fit runs and loss is positive."""
        cases = {
            "residual": dict(weights=PINNLossWeights(1, 0, 0), conditions=[]),
            "condition": dict(
                weights=PINNLossWeights(0, 1, 0),
                conditions=[PINNCondition(0.0, 1.0)],
            ),
            "data": dict(
                weights=PINNLossWeights(0, 0, 1),
                conditions=[],
                data_times=[0.5],
                data_values=[0.3],
            ),
            "condition weight 2": dict(
                weights=PINNLossWeights(0, 1, 0),
                conditions=[PINNCondition(0.0, 1.0, weight=2.0)],
            ),
        }
        for name, kwargs in cases.items():
            with self.subTest(case=name):
                result = fit(**kwargs)
                self.assertGreater(result.loss, 0.0)  # type: ignore[attr-defined]


class DomainShapeTests(unittest.TestCase):
    """The domain must be exactly two numbers."""

    def test_wrong_length_domain(self) -> None:
        """One or three entries raise ValueError instead of IndexError or silence."""
        for domain in ((0.0,), (0.0, 1.0, 2.0), ()):
            with self.subTest(domain=domain):
                with self.assertRaisesRegex(ValueError, "domain"):
                    fit_pinn_1d(
                        decay,
                        domain,
                        conditions=[PINNCondition(0.0, 1.0)],
                        hidden=(3,),
                        collocation_points=4,
                        max_iterations=3,
                    )


class DeepONetInputTests(unittest.TestCase):
    """Empty grids are refused by name and the relative error is scale free."""

    sensors = [0.0, 0.5, 1.0]
    inputs = [[1.0, 2.0, 3.0], [2.0, 1.0, 0.0], [0.0, 1.0, 2.0], [1.0, 1.0, 1.0]]

    def test_empty_queries(self) -> None:
        """No query points raise ValueError naming the queries."""
        with self.assertRaisesRegex(ValueError, "queries"):
            fit_deeponet(self.sensors, self.inputs, [], [[], [], [], []], iterations=2)

    def test_empty_sensors(self) -> None:
        """No sensors raise ValueError naming the sensors."""
        with self.assertRaisesRegex(ValueError, "sensors"):
            fit_deeponet([], [[], [], [], []], [0.1], [[1.0]] * 4, iterations=2)

    def test_relative_error_is_scale_free(self) -> None:
        """``||p - c T|| / ||c T||`` is computed exactly in rational arithmetic."""
        fit = fit_deeponet(
            self.sensors,
            self.inputs,
            [0.1, 0.9],
            [[1.0, 2.0]] * 4,
            iterations=2,
            latent=2,
            branch_hidden=(3,),
            trunk_hidden=(3,),
        )
        queries = (0.1, 0.9)
        shape = (1.0, 2.0)
        for c in (1e-170, 1e-100, 1.0, 1e100, 1e200):
            with self.subTest(scale=c):
                targets = tuple(tuple(c * v for v in shape) for _ in self.inputs)
                data = DeepONetDataset(
                    tuple(self.sensors),
                    queries,
                    tuple(tuple(r) for r in self.inputs),
                    targets,
                    tuple((0.0, 0.0, 0.0) for _ in self.inputs),
                )
                num = Fraction(0)
                den = Fraction(0)
                for row, target in zip(data.branch_inputs, targets, strict=True):
                    predicted = fit.model.predict(row, queries)
                    for p, t in zip(predicted, target, strict=True):
                        num += (Fraction(p) - Fraction(t)) ** 2
                        den += Fraction(t) ** 2
                ratio = num / den
                expected = float(
                    (Decimal(ratio.numerator) / Decimal(ratio.denominator)).sqrt()
                )
                got = deeponet_relative_error(fit.model, data)
                self.assertAlmostEqual(got / expected, 1.0, places=9)


class HybridInputTests(unittest.TestCase):
    """Malformed physics output and test sets are refused with ValueError."""

    def setUp(self) -> None:
        """Draw small training, calibration and test sets of ``sin(3 x)``."""
        rng = random.Random(1)
        self.xt = [(rng.uniform(0.0, 1.0),) for _ in range(12)]
        self.yt = [math.sin(3.0 * x[0]) for x in self.xt]
        self.xc = [(rng.uniform(0.0, 1.0),) for _ in range(9)]
        self.yc = [math.sin(3.0 * x[0]) for x in self.xc]

    @staticmethod
    def physics(x: Sequence[float]) -> float:
        """Return a 10 percent low model of ``sin(3 x)``."""
        return 0.9 * math.sin(3.0 * x[0])

    def test_non_finite_physics_is_named(self) -> None:
        """A physics model returning nan is refused by name, for every learner."""
        for learner in ("none", "gp"):
            with self.subTest(learner=learner):
                with self.assertRaisesRegex(ValueError, "physics"):
                    fit_residual_hybrid(
                        lambda x: math.nan,
                        self.xt,
                        self.yt,
                        self.xc,
                        self.yc,
                        learner=learner,
                    )

    def test_finite_physics_still_fits(self) -> None:
        """The physics-only model with a finite physics function is accepted."""
        model = fit_residual_hybrid(
            self.physics, self.xt, self.yt, self.xc, self.yc, learner="none"
        )
        self.assertGreater(model.quantile, 0.0)

    def test_malformed_test_sets(self) -> None:
        """A non-mapping, a non-pair and mismatched lengths raise ValueError."""
        bad = {
            "list": [(self.xc, self.yc)],
            "single": {"a": self.xc},
            "triple": {"a": (self.xc, self.yc, self.yc)},
            "lengths": {"a": (self.xc, self.yc[:3])},
        }
        for name, test_sets in bad.items():
            with self.subTest(case=name):
                with self.assertRaisesRegex(ValueError, "test.set"):
                    compare_physics_ml_hybrid(
                        self.physics,
                        self.xt,
                        self.yt,
                        self.xc,
                        self.yc,
                        test_sets,  # type: ignore[arg-type]
                    )


if __name__ == "__main__":
    unittest.main()
