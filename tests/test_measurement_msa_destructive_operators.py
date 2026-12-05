"""Tests for operators crossed with batches in a destructive gauge layout.

No roadmap fixture applies: every expected number is recomputed here by a different
route. The sums of squares are quadratic forms ``y' M y`` of dense projection matrices,
the expected mean squares are the exact expectations ``tr(M Sigma) / df`` of those forms
for the dense covariance of the readings (trace identities), the moment estimators are
checked to be exactly unbiased by inserting the expected mean squares, the ANOVA is
compared with the existing crossed study of
:mod:`uncertis.measurement.quality_control.msa` (batches playing the role of parts), and
a seeded simulation checks unbiasedness within a few Monte Carlo standard errors.
Simulation is never an expected value.

References:
    [EQ-MEAS-MSA-043], [EQ-MEAS-MSA-044].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.measurement import (
    crossed_gauge_study,
    destructive_operator_study,
    simulate_destructive_operator_study,
)

REPORT: dict[str, object] = {}  # numbers of the last run, read by the report script

NOP, NBAT, NPART = 3, 4, 2  # operators, batches, parts per cell


def index_rows(o: int, b: int, n: int) -> list[tuple[int, int, int]]:
    """List the readings as ``(operator, batch, part)`` in storage order.

    Args:
        o: Operators.
        b: Batches.
        n: Parts per cell.

    Returns:
        One triple per reading.

    References:
        [EQ-MEAS-MSA-043]. No mathematical equation is evaluated.

    """
    return [(i, j, k) for i in range(o) for j in range(b) for k in range(n)]


def averaging(rows: list[tuple[int, int, int]], key: object) -> list[list[float]]:
    """Return the matrix that replaces each reading by its group mean.

    Args:
        rows: The readings as triples.
        key: Function from a triple to a hashable group label.

    Returns:
        The projector onto group-constant vectors.

    References:
        [EQ-MEAS-MSA-043]. No mathematical equation is evaluated.

    """
    labels = [key(r) for r in rows]  # type: ignore[operator]
    size = {lab: labels.count(lab) for lab in set(labels)}
    return [[1.0 / size[a] if a == b else 0.0 for b in labels] for a in labels]


def sub(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Return ``a - b`` entrywise.

    Args:
        a: Left matrix.
        b: Right matrix.

    Returns:
        The difference.

    References:
        [EQ-MEAS-MSA-043]. No mathematical equation is evaluated.

    """
    return [
        [x - y for x, y in zip(r, s, strict=True)] for r, s in zip(a, b, strict=True)
    ]


def add(*mats: list[list[float]]) -> list[list[float]]:
    """Return the entrywise sum of matrices.

    Args:
        *mats: Matrices of the same shape.

    Returns:
        Their sum.

    References:
        [EQ-MEAS-MSA-043]. No mathematical equation is evaluated.

    """
    return [
        [math.fsum(c) for c in zip(*rows, strict=True)]
        for rows in zip(*mats, strict=True)
    ]


def trace_product(a: list[list[float]], b: list[list[float]]) -> float:
    """Return ``tr(a b)`` for symmetric matrices.

    Args:
        a: Symmetric matrix.
        b: Symmetric matrix.

    Returns:
        ``sum_ij a_ij b_ij``.

    References:
        [EQ-MEAS-MSA-043]. No mathematical equation is evaluated.

    """
    return math.fsum(
        x * y for r, s in zip(a, b, strict=True) for x, y in zip(r, s, strict=True)
    )


def quad(y: list[float], a: list[list[float]]) -> float:
    """Return the quadratic form ``y' a y``.

    Args:
        y: Vector.
        a: Matrix.

    Returns:
        The form.

    References:
        [EQ-MEAS-MSA-043]. No mathematical equation is evaluated.

    """
    return math.fsum(
        y[i] * a[i][j] * y[j] for i in range(len(y)) for j in range(len(y))
    )


def projectors() -> dict[str, list[list[float]]]:
    """Return the dense matrices of the four sums of squares.

    Returns:
        ``M_O``, ``M_B``, ``M_OB`` and ``M_W`` with ``SS = y' M y``.

    References:
        [EQ-MEAS-MSA-043]. No mathematical equation is evaluated.

    """
    rows = index_rows(NOP, NBAT, NPART)
    p0 = averaging(rows, lambda r: 0)
    po = averaging(rows, lambda r: r[0])
    pb = averaging(rows, lambda r: r[1])
    pob = averaging(rows, lambda r: (r[0], r[1]))
    ident = [
        [1.0 if i == j else 0.0 for j in range(len(rows))] for i in range(len(rows))
    ]
    return {
        "O": sub(po, p0),
        "B": sub(pb, p0),
        "OB": add(sub(pob, po), sub(p0, pb)),
        "W": sub(ident, pob),
    }


def covariance(
    operator: float, batch: float, inter: float, part: float, rep: float
) -> list[list[float]]:
    """Return the dense covariance of the readings of the layout.

    Args:
        operator: ``sigma_O^2``.
        batch: ``sigma_B^2``.
        inter: ``sigma_OB^2``.
        part: Part-to-part variance inside a batch (each part read once, so
            it is a diagonal term).
        rep: Repeatability (also a diagonal term).

    Returns:
        The covariance matrix.

    References:
        [EQ-MEAS-MSA-043]. No mathematical equation is evaluated.

    """
    rows = index_rows(NOP, NBAT, NPART)
    size = len(rows)
    return [
        [
            (operator if rows[a][0] == rows[c][0] else 0.0)
            + (batch if rows[a][1] == rows[c][1] else 0.0)
            + (inter if rows[a][:2] == rows[c][:2] else 0.0)
            + (part + rep if a == c else 0.0)
            for c in range(size)
        ]
        for a in range(size)
    ]


def make_data(seed: int) -> list[list[list[float]]]:
    """Draw one data set of the layout with distinct variance components.

    Args:
        seed: Seed of the generator.

    Returns:
        ``y[i][j][k]``.

    References:
        [EQ-MEAS-MSA-043]. No mathematical equation is evaluated.

    """
    rng = random.Random(seed)
    eo = [rng.gauss(0.0, 1.0) for _ in range(NOP)]
    eb = [rng.gauss(0.0, 1.5) for _ in range(NBAT)]
    return [
        [
            [
                7.0 + eo[i] + eb[j] + rng.gauss(0.0, 0.5) + rng.gauss(0.0, 0.8)
                for _ in range(NPART)
            ]
            for j in range(NBAT)
        ]
        for i in range(NOP)
    ]


def flat(y: list[list[list[float]]]) -> list[float]:
    """Flatten ``y[i][j][k]`` in the order of :func:`index_rows`.

    Args:
        y: The three-way array.

    Returns:
        A list of readings.

    References:
        [EQ-MEAS-MSA-043]. No mathematical equation is evaluated.

    """
    return [v for op in y for cell in op for v in cell]


class DenseIdentitiesTest(unittest.TestCase):
    """Sums of squares and expected mean squares against dense matrices."""

    def test_sums_of_squares_are_quadratic_forms(self) -> None:
        """The ANOVA sums of squares equal ``y' M y`` and the ranks equal df."""
        y = make_data(11)
        fit = destructive_operator_study(y)
        m = projectors()
        v = flat(y)
        for key in ("O", "B", "OB", "W"):
            ss = fit.mean_squares[key] * fit.degrees_of_freedom[key]
            self.assertAlmostEqual(ss, quad(v, m[key]), delta=1e-10 * max(1.0, ss))
            trace = math.fsum(m[key][i][i] for i in range(len(v)))
            self.assertAlmostEqual(trace, fit.degrees_of_freedom[key], places=12)

    def test_expected_mean_squares_equal_trace_identities(self) -> None:
        """``E(MS) = tr(M Sigma) / df`` for several variance sets (rel 1e-12)."""
        m = projectors()
        fit = destructive_operator_study(make_data(2))
        worst = 0.0
        for params in (
            (1.0, 2.25, 0.25, 0.64, 0.25),
            (0.3, 0.1, 2.0, 0.5, 1.5),
            (4.0, 0.0, 0.0, 1.0, 0.0),
        ):
            sigma = covariance(*params)
            ems = fit.expected_mean_squares(*params)
            for key in ("O", "B", "OB", "W"):
                exact = trace_product(m[key], sigma) / fit.degrees_of_freedom[key]
                rel = abs(ems[key] - exact) / abs(exact)
                worst = max(worst, rel)
                self.assertLess(rel, 1e-12)
        REPORT["ems_trace_worst_rel"] = worst

    def test_part_and_repeatability_enter_only_through_their_sum(self) -> None:
        """Two parameter sets with one sum have one covariance and one EMS."""
        a = covariance(1.0, 2.0, 0.5, 0.3, 0.9)
        b = covariance(1.0, 2.0, 0.5, 1.2, 0.0)
        self.assertEqual(a, b)
        fit = destructive_operator_study(make_data(3))
        self.assertEqual(
            fit.expected_mean_squares(1.0, 2.0, 0.5, 0.3, 0.9),
            fit.expected_mean_squares(1.0, 2.0, 0.5, 1.2, 0.0),
        )

    def test_estimators_are_unbiased_by_the_expected_mean_squares(self) -> None:
        """Inserting ``E(MS)`` into the estimators returns the components."""
        fit = destructive_operator_study(make_data(5))
        params = (1.3, 2.1, 0.7, 0.4, 0.55)
        ems = fit.expected_mean_squares(*params)
        n = fit.parts_per_cell
        self.assertAlmostEqual(
            (ems["O"] - ems["OB"]) / (n * NBAT), params[0], delta=1e-13
        )
        self.assertAlmostEqual(
            (ems["B"] - ems["OB"]) / (n * NOP), params[1], delta=1e-13
        )
        self.assertAlmostEqual((ems["OB"] - ems["W"]) / n, params[2], delta=1e-13)
        self.assertAlmostEqual(ems["W"], params[3] + params[4], delta=1e-13)


class AnovaAgainstCrossedStudyTest(unittest.TestCase):
    """The layout has the arithmetic of a crossed study with replicates."""

    def test_equals_crossed_gauge_study_with_batches_as_parts(self) -> None:
        """Mean squares and components equal ``crossed_gauge_study`` (1e-12)."""
        y = make_data(8)
        fit = destructive_operator_study(y)
        crossed = [[y[i][j] for i in range(NOP)] for j in range(NBAT)]
        ref = crossed_gauge_study(crossed)
        pairs = {"O": "O", "B": "P", "OB": "PO", "W": "E"}
        for mine, theirs in pairs.items():
            self.assertAlmostEqual(
                fit.mean_squares[mine], ref.mean_squares[theirs], delta=1e-12
            )
        self.assertAlmostEqual(
            fit.components["operator"], ref.components["operator"], delta=1e-12
        )
        self.assertAlmostEqual(
            fit.components["batch"], ref.components["part"], delta=1e-12
        )
        self.assertAlmostEqual(
            fit.components["interaction"], ref.components["interaction"], delta=1e-12
        )
        self.assertAlmostEqual(
            fit.components["within"], ref.components["repeatability"], delta=1e-12
        )

    def test_total_is_the_variance_of_a_reading(self) -> None:
        """The total equals the sum of the four estimated quantities."""
        fit = destructive_operator_study(make_data(9))
        self.assertAlmostEqual(
            fit.total, math.fsum(fit.components.values()), delta=1e-13
        )


class IdentificationTest(unittest.TestCase):
    """What is and is not identified without a repeated study."""

    def test_bound_without_a_repeated_study(self) -> None:
        """Without a repeated study the repeatability is bounded, not estimated."""
        fit = destructive_operator_study(make_data(4))
        self.assertFalse(fit.identifiable)
        self.assertIsNone(fit.repeatability)
        self.assertIsNone(fit.part)
        assert fit.repeatability_bound is not None
        self.assertEqual(
            fit.repeatability_bound, (0.0, max(fit.components["within"], 0.0))
        )

    def test_repeated_study_separates_part_and_repeatability(self) -> None:
        """With ``MS_R``: repeatability ``MS_R``, part ``MS_W - MS_R``."""
        fit = destructive_operator_study(
            make_data(4), repeated_mean_square=0.2, repeated_dof=9
        )
        self.assertTrue(fit.identifiable)
        self.assertEqual(fit.repeatability, 0.2)
        assert fit.part is not None
        self.assertAlmostEqual(fit.part, fit.components["within"] - 0.2, delta=1e-14)
        self.assertIsNone(fit.repeatability_bound)

    def test_input_validation(self) -> None:
        """Ragged, tiny, non-finite and half-specified inputs are refused."""
        good = make_data(1)
        with self.assertRaises(ValueError):
            destructive_operator_study(good[:1])
        with self.assertRaises(ValueError):
            destructive_operator_study([op[:1] for op in good])
        with self.assertRaises(ValueError):
            destructive_operator_study([[c[:1] for c in op] for op in good])
        ragged = [list(map(list, op)) for op in good]
        ragged[0][0] = ragged[0][0] + [1.0]
        with self.assertRaises(ValueError):
            destructive_operator_study(ragged)
        bad = [list(map(list, op)) for op in good]
        bad[1][1][0] = math.nan
        with self.assertRaises(ValueError):
            destructive_operator_study(bad)
        with self.assertRaises(ValueError):
            destructive_operator_study(good, repeated_mean_square=0.2)
        with self.assertRaises(ValueError):
            destructive_operator_study(good, repeated_mean_square=-1.0, repeated_dof=3)
        with self.assertRaises(ValueError):
            simulate_destructive_operator_study(
                2,
                2,
                2,
                operator=-1.0,
                batch=1.0,
                interaction=1.0,
                part=1.0,
                repeatability=1.0,
            )


class SimulationTest(unittest.TestCase):
    """Seeded unbiasedness of the moment estimators."""

    def test_estimators_are_unbiased_within_monte_carlo_error(self) -> None:
        """Means of 1500 seeded estimates lie within 4 standard errors."""
        truth = {
            "operator": 1.0,
            "batch": 2.25,
            "interaction": 0.49,
            "part": 0.36,
            "repeatability": 0.25,
        }
        sim = simulate_destructive_operator_study(
            4, 5, 3, replications=1500, seed=20261203, **truth
        )
        rows = {}
        for key, value in sim.truth.items():
            z = (sim.mean[key] - value) / sim.bias_se[key]
            rows[key] = (value, sim.mean[key], sim.bias_se[key], z)
            self.assertLess(abs(z), 4.0, key)
        REPORT["simulation"] = rows


if __name__ == "__main__":
    unittest.main()
