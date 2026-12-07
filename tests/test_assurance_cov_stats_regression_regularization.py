"""Guard branches of ridge, lasso and elastic-net fitting.

Refusals are checked for the exception type and a fragment of the message.
The value-returning branches use independent facts:

* a design matrix with an intercept column must give the same ridge fit as the
  raw predictor columns, because the routine drops that column;
* the elastic-net objective is convex and its coordinate descent only lowers
  it, so a fit stopped after one sweep must have an objective above that of
  the converged fit, and must say so through ``converged = False``;
* a response with zero covariance with every predictor has a zero largest
  useful penalty, so no automatic penalty grid exists for it. For
  ``x = (-1, 0, 1)`` and ``y = (1, -2, 1)`` the sum ``x * y`` is ``-1 + 0 + 1``.
"""

from __future__ import annotations

import unittest

from uncertis.stats.inference.regression.linear_models import (
    DesignMatrix,
    RankDeficientDesignError,
)
from uncertis.stats.inference.regression.regularization import (
    elastic_net_path,
    fit_elastic_net,
    fit_ridge,
    kfold_assignment,
)

_X = ((1.0, 2.0), (2.0, 1.0), (3.0, 5.0), (4.0, 3.0), (5.0, 6.0), (6.0, 4.0))
_Y = (1.5, 2.0, 4.5, 4.0, 6.5, 6.0)


def _design(rows, names, intercept):
    """Build a design matrix directly, with no categorical encodings."""
    return DesignMatrix(
        rows=tuple(tuple(row) for row in rows),
        column_names=tuple(names),
        intercept=intercept,
        encodings=(),
    )


class PredictorInputTest(unittest.TestCase):
    """Predictor layout, naming and validation shared by the fitters."""

    def test_design_matrix_intercept_column_is_dropped(self) -> None:
        """A design with an intercept column fits the same ridge as raw rows."""
        raw = fit_ridge(_X, _Y, penalty=0.5, column_names=["a", "b"])
        with_intercept = _design(
            [(1.0, *row) for row in _X], ["(Intercept)", "a", "b"], True
        )
        design = fit_ridge(with_intercept, _Y, penalty=0.5)
        self.assertEqual(design.column_names, ("a", "b"))
        self.assertEqual(design.coefficients, raw.coefficients)
        self.assertEqual(design.intercept, raw.intercept)

    def test_design_matrix_without_intercept_keeps_all_columns(self) -> None:
        """Without an intercept flag no column is removed and none is fitted.

        The ridge normal equations with ``intercept=False`` on raw rows are the
        same problem, so both fits must coincide exactly.
        """
        design = _design(_X, ["a", "b"], False)
        fitted = fit_ridge(design, _Y, penalty=0.25, intercept=False)
        raw = fit_ridge(_X, _Y, penalty=0.25, intercept=False, column_names=["a", "b"])
        self.assertEqual(fitted.column_names, ("a", "b"))
        self.assertEqual(fitted.coefficients, raw.coefficients)

    def test_design_with_only_an_intercept_is_refused(self) -> None:
        """Nothing is left to penalise once the intercept column is dropped."""
        only_constant = _design([(1.0,), (1.0,), (1.0,)], ["(Intercept)"], True)
        with self.assertRaisesRegex(ValueError, "no predictors besides"):
            fit_ridge(only_constant, (1.0, 2.0, 3.0), penalty=1.0)

    def test_column_names_must_match_width(self) -> None:
        """Three names for two predictors are refused."""
        with self.assertRaisesRegex(ValueError, "column_names must match"):
            fit_ridge(_X, _Y, penalty=1.0, column_names=["a", "b", "c"])

    def test_response_length_must_match_rows(self) -> None:
        """A response with the wrong length is refused by name."""
        with self.assertRaisesRegex(ValueError, "response length"):
            fit_ridge(_X, _Y[:-1], penalty=1.0)

    def test_single_observation_is_refused(self) -> None:
        """One row cannot define a spread."""
        with self.assertRaisesRegex(ValueError, "at least two observations"):
            fit_ridge([(1.0, 2.0)], (1.0,), penalty=1.0)

    def test_constant_predictor_is_refused_with_its_name(self) -> None:
        """A constant column cannot be scaled; the message names the column."""
        rows = [(1.0, 5.0), (2.0, 5.0), (3.0, 5.0)]
        with self.assertRaisesRegex(ValueError, "'flat' has zero variation"):
            fit_ridge(rows, (1.0, 2.0, 4.0), penalty=1.0, column_names=["x", "flat"])

    def test_negative_penalty_is_refused(self) -> None:
        """A penalty below zero would reward large coefficients."""
        with self.assertRaisesRegex(ValueError, "penalty must be non-negative"):
            fit_ridge(_X, _Y, penalty=-0.1)

    def test_predict_checks_row_width(self) -> None:
        """Prediction rows need one entry per fitted predictor."""
        fit = fit_ridge(_X, _Y, penalty=1.0)
        with self.assertRaisesRegex(ValueError, "one entry per predictor"):
            fit.predict([(1.0, 2.0, 3.0)])


class RidgeGuardTest(unittest.TestCase):
    """Zero-penalty ridge needs a full-rank least-squares problem."""

    def test_zero_penalty_needs_more_rows_than_parameters(self) -> None:
        """Two rows with an intercept and two predictors leave one degree of freedom."""
        with self.assertRaises(RankDeficientDesignError) as caught:
            fit_ridge([(1.0, 2.0), (2.0, 1.0)], (1.0, 3.0), penalty=0.0)
        self.assertIn("more observations than predictors", str(caught.exception))


class ElasticNetGuardTest(unittest.TestCase):
    """Argument checks and the non-convergence exit of coordinate descent."""

    def test_alpha_must_lie_in_unit_interval(self) -> None:
        """Mixing parameters outside ``[0, 1]`` are refused."""
        for bad in (-0.01, 1.01):
            with self.subTest(alpha=bad):
                with self.assertRaisesRegex(ValueError, r"alpha must lie in \[0, 1\]"):
                    fit_elastic_net(_X, _Y, penalty=0.1, alpha=bad)

    def test_iteration_limit_must_be_a_positive_integer(self) -> None:
        """Floats and booleans are the wrong type, zero the wrong value."""
        with self.assertRaisesRegex(TypeError, "max_iterations must be an integer"):
            fit_elastic_net(_X, _Y, penalty=0.1, max_iterations=2.5)
        with self.assertRaisesRegex(TypeError, "max_iterations must be an integer"):
            fit_elastic_net(_X, _Y, penalty=0.1, max_iterations=True)
        with self.assertRaisesRegex(ValueError, "max_iterations must be positive"):
            fit_elastic_net(_X, _Y, penalty=0.1, max_iterations=0)

    def test_tolerance_must_lie_strictly_between_zero_and_one(self) -> None:
        """Zero and one are both outside the open interval."""
        for bad in (0.0, 1.0):
            with self.subTest(tolerance=bad):
                with self.assertRaisesRegex(ValueError, "tolerance must lie"):
                    fit_elastic_net(_X, _Y, penalty=0.1, tolerance=bad)

    def test_unpenalised_fit_needs_more_rows_than_predictors(self) -> None:
        """Without a penalty two rows cannot determine two slopes."""
        with self.assertRaisesRegex(ValueError, "unpenalized fit needs more"):
            fit_elastic_net([(1.0, 2.0), (2.0, 1.0)], (1.0, 3.0), penalty=0.0)

    def test_stopping_after_one_sweep_is_reported_as_not_converged(self) -> None:
        """One sweep over correlated predictors cannot reach the minimum.

        Coordinate descent on a convex objective never raises it, so the
        converged fit has the smallest objective; the one-sweep fit must be
        flagged as not converged and its objective must lie strictly above.
        """
        stopped = fit_elastic_net(_X, _Y, penalty=0.01, max_iterations=1)
        solved = fit_elastic_net(_X, _Y, penalty=0.01)
        self.assertFalse(stopped.converged)
        self.assertEqual(stopped.iterations, 1)
        self.assertTrue(solved.converged)
        self.assertGreater(stopped.objective, solved.objective)


class PenaltyGridTest(unittest.TestCase):
    """Explicit and automatic penalty grids of the elastic-net path."""

    def test_empty_penalty_list_is_refused(self) -> None:
        """An explicit grid needs at least one penalty."""
        with self.assertRaisesRegex(ValueError, "penalties must be non-empty"):
            elastic_net_path(_X, _Y, penalties=[])

    def test_negative_penalty_in_grid_is_refused(self) -> None:
        """The smallest grid value must still be non-negative."""
        with self.assertRaisesRegex(ValueError, "penalties must be non-negative"):
            elastic_net_path(_X, _Y, penalties=[1.0, -0.5])

    def test_explicit_grid_is_sorted_decreasing_and_deduplicated(self) -> None:
        """The path visits ``{0.5, 0.1}`` once each, largest first."""
        path = elastic_net_path(_X, _Y, penalties=[0.1, 0.5, 0.1])
        self.assertEqual([fit.penalty for fit in path], [0.5, 0.1])

    def test_grid_size_must_be_an_integer_of_at_least_two(self) -> None:
        """A boolean or float count is the wrong type, one point the wrong value."""
        with self.assertRaisesRegex(TypeError, "n_penalties must be an integer"):
            elastic_net_path(_X, _Y, n_penalties=3.0)
        with self.assertRaisesRegex(TypeError, "n_penalties must be an integer"):
            elastic_net_path(_X, _Y, n_penalties=True)
        with self.assertRaisesRegex(ValueError, "n_penalties must be at least two"):
            elastic_net_path(_X, _Y, n_penalties=1)

    def test_minimum_ratio_must_lie_strictly_between_zero_and_one(self) -> None:
        """A ratio of one would make a constant grid."""
        for bad in (0.0, 1.0):
            with self.subTest(ratio=bad):
                with self.assertRaisesRegex(ValueError, "penalty_min_ratio must lie"):
                    elastic_net_path(_X, _Y, n_penalties=3, penalty_min_ratio=bad)

    def test_response_uncorrelated_with_predictor_has_no_grid(self) -> None:
        """``x = (-1, 0, 1)`` and ``y = (1, -2, 1)`` have ``x'y = 0``.

        Every coefficient is zero at every penalty, so the automatic grid
        would start at zero and is refused.
        """
        with self.assertRaisesRegex(ValueError, "uncorrelated with every predictor"):
            elastic_net_path([(-1.0,), (0.0,), (1.0,)], (1.0, -2.0, 1.0))


class KFoldGuardTest(unittest.TestCase):
    """Argument checks of the fold assignment."""

    def test_size_and_folds_must_be_integers(self) -> None:
        """A float size or a boolean fold count is the wrong type."""
        with self.assertRaisesRegex(TypeError, "size must be an integer"):
            kfold_assignment(6.0, 2)
        with self.assertRaisesRegex(TypeError, "folds must be an integer"):
            kfold_assignment(6, True)

    def test_size_must_be_at_least_two(self) -> None:
        """A single observation cannot be split."""
        with self.assertRaisesRegex(ValueError, "size must be at least two"):
            kfold_assignment(1, 2)


if __name__ == "__main__":
    unittest.main()
