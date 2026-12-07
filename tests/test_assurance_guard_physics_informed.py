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

import unittest

from uncertis.uq.surrogates.physics_informed import (
    PINNCondition,
    PINNLossWeights,
    fit_pinn_1d,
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


if __name__ == "__main__":
    unittest.main()
