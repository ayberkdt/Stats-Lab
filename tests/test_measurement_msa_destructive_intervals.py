"""Tests for the intervals of the destructive layout with operators.

No roadmap fixture applies: every expected number is recomputed here by a
different route. The coefficients of the quantities in the mean squares are
checked against the exact expected mean squares and against the exact
variance ``2 tr((M Sigma)^2)`` of the dense quadratic forms; the interval of
a single mean square is compared with the exact chi-square pivot, whose
quantiles are found by bisecting the chi-square distribution function; and
seeded coverage is only an independent check within a few Monte Carlo
standard errors, never an expected value.

References:
    [EQ-MEAS-MSA-043], [EQ-MEAS-MSA-052], [EQ-MEAS-MSA-053].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.measurement import (
    destructive_operator_intervals,
    destructive_operator_study,
    mls_interval,
    satterthwaite_interval,
    simulate_destructive_interval_coverage,
)
from uncertis.stats.distributions import ChiSquare

REPORT: dict[str, object] = {}  # numbers of the last run, read by the report script

NOP, NBAT, NPART = 3, 3, 2
VARIANCES = {"operator": 0.8, "batch": 1.7, "interaction": 0.45, "within": 0.6}


def readings(o: int, b: int, n: int) -> list[tuple[int, int, int]]:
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


def projector(rows: list[tuple[int, int, int]], key: object) -> list[list[float]]:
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


def combine(
    parts: list[tuple[float, list[list[float]]]], size: int
) -> list[list[float]]:
    """Return ``sum c_k M_k`` for weighted matrices.

    Args:
        parts: Pairs ``(c_k, M_k)``.
        size: Order of the matrices.

    Returns:
        The weighted sum.

    References:
        [EQ-MEAS-MSA-043]. No mathematical equation is evaluated.

    """
    return [
        [math.fsum(c * m[i][j] for c, m in parts) for j in range(size)]
        for i in range(size)
    ]


def trace_of_square(m: list[list[float]], s: list[list[float]]) -> float:
    """Return ``tr(M S M S)``.

    Args:
        m: Symmetric matrix.
        s: Symmetric matrix.

    Returns:
        The trace.

    References:
        [EQ-MEAS-MSA-043]. No mathematical equation is evaluated.

    """
    size = len(m)
    ms = [
        [math.fsum(m[i][k] * s[k][j] for k in range(size)) for j in range(size)]
        for i in range(size)
    ]
    return math.fsum(ms[i][j] * ms[j][i] for i in range(size) for j in range(size))


def chi_square_quantile(nu: float, p: float) -> float:
    """Return a chi-square quantile by bisection of the distribution function.

    Args:
        nu: Degrees of freedom.
        p: Probability.

    Returns:
        ``x`` with ``F(x) = p``.

    References:
        [EQ-MEAS-MSA-052]. No mathematical equation is evaluated.

    """
    dist = ChiSquare(nu)
    lo, hi = 0.0, 10.0 * nu + 100.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if float(dist.cdf(mid)) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


class CoefficientTest(unittest.TestCase):
    """The mean-square coefficients of each quantity are exact."""

    def setUp(self) -> None:
        """Fit a seeded layout and keep its intervals."""
        rng = random.Random(3)
        y = [
            [[rng.gauss(0.0, 1.0) for _ in range(NPART)] for _ in range(NBAT)]
            for _ in range(NOP)
        ]
        self.study = destructive_operator_study(y)
        self.fit = destructive_operator_intervals(self.study)

    def test_coefficients_reproduce_the_components_from_expected_mean_squares(
        self,
    ) -> None:
        """``sum c_k E(MS_k)`` equals the variance sum for three variance sets."""
        sets = (
            (1.0, 2.25, 0.49, 0.36, 0.25),
            (0.0, 0.5, 2.0, 1.0, 0.1),
            (3.0, 0.1, 0.0, 0.2, 0.4),
        )
        worst = 0.0
        for op, ba, ia, pa, rp in sets:
            ems = self.study.expected_mean_squares(op, ba, ia, pa, rp)
            w = pa + rp
            truth = {
                "operator": op,
                "batch": ba,
                "interaction": ia,
                "within": w,
                "total": op + ba + ia + w,
                "operator_interaction_within": op + ia + w,
            }
            for key, coef in self.fit.coefficients.items():
                value = math.fsum(c * ems[k] for k, c in coef.items())
                worst = max(worst, abs(value - truth[key]) / (1.0 + abs(truth[key])))
        self.assertLess(worst, 1e-13)
        REPORT["coefficients"] = worst

    def test_coefficients_equal_the_moment_estimators(self) -> None:
        """Estimates equal the study's components at 1e-13."""
        s = self.study
        for key in ("operator", "batch", "interaction", "within"):
            est = self.fit.satterthwaite[key].estimate
            self.assertLess(abs(est - s.components[key]), 1e-13, key)
        self.assertLess(abs(self.fit.satterthwaite["total"].estimate - s.total), 1e-13)

    def test_coefficients_of_the_total_are_non_negative(self) -> None:
        """The total and the non-batch sum have non-negative coefficients."""
        for o in (2, 3, 7):
            for b in (2, 5):
                for n in (2, 4):
                    study = destructive_operator_study(
                        [
                            [[float(i + j + k * k) for k in range(n)] for j in range(b)]
                            for i in range(o)
                        ]
                    )
                    fit = destructive_operator_intervals(study)
                    for key in ("total", "operator_interaction_within"):
                        self.assertTrue(
                            all(c >= 0.0 for c in fit.coefficients[key].values())
                        )
                        self.assertIn(key, fit.mls)

    def test_satterthwaite_variance_is_the_dense_quadratic_form_variance(self) -> None:
        """``sum c_k^2 2 E_k^2 / nu_k`` equals ``2 tr((M Sigma)^2)`` at 1e-12."""
        rows = readings(NOP, NBAT, NPART)
        size = len(rows)
        p_cell = projector(rows, lambda r: (r[0], r[1]))
        p_op = projector(rows, lambda r: r[0])
        p_bat = projector(rows, lambda r: r[1])
        p_all = projector(rows, lambda r: 0)
        ident = [[1.0 if i == j else 0.0 for j in range(size)] for i in range(size)]
        df = self.study.degrees_of_freedom
        mats = {
            "O": combine([(1.0 / df["O"], p_op), (-1.0 / df["O"], p_all)], size),
            "B": combine([(1.0 / df["B"], p_bat), (-1.0 / df["B"], p_all)], size),
            "OB": combine(
                [
                    (1.0 / df["OB"], p_cell),
                    (-1.0 / df["OB"], p_op),
                    (-1.0 / df["OB"], p_bat),
                    (1.0 / df["OB"], p_all),
                ],
                size,
            ),
            "W": combine([(1.0 / df["W"], ident), (-1.0 / df["W"], p_cell)], size),
        }
        same = {
            "operator": lambda a, b: a[0] == b[0],
            "batch": lambda a, b: a[1] == b[1],
            "interaction": lambda a, b: a[:2] == b[:2],
            "within": lambda a, b: a == b,
        }
        sigma = [
            [
                math.fsum(
                    VARIANCES[k] * (1.0 if same[k](ra, rb) else 0.0) for k in same
                )
                for rb in rows
            ]
            for ra in rows
        ]
        ems = self.study.expected_mean_squares(
            VARIANCES["operator"],
            VARIANCES["batch"],
            VARIANCES["interaction"],
            VARIANCES["within"],
            0.0,
        )
        worst = 0.0
        for coef in self.fit.coefficients.values():
            m = combine([(c, mats[k]) for k, c in coef.items()], size)
            dense = 2.0 * trace_of_square(m, sigma)
            chi = math.fsum(c * c * 2.0 * ems[k] ** 2 / df[k] for k, c in coef.items())
            worst = max(worst, abs(dense - chi) / chi)
        self.assertLess(worst, 1e-12)
        REPORT["variance"] = worst


class ExactSingleMeanSquareTest(unittest.TestCase):
    """A single mean square has an exact chi-square interval."""

    def test_within_interval_is_the_exact_pivot(self) -> None:
        """The within interval equals ``nu MS / chi^2`` to 1e-10 and has degrees nu."""
        rng = random.Random(11)
        y = [
            [[rng.gauss(0.0, 1.0) for _ in range(3)] for _ in range(4)]
            for _ in range(3)
        ]
        study = destructive_operator_study(y)
        fit = destructive_operator_intervals(study, level=0.9)
        iv = fit.satterthwaite["within"]
        nu = float(study.degrees_of_freedom["W"])
        ms = study.mean_squares["W"]
        low = nu * ms / chi_square_quantile(nu, 0.95)
        up = nu * ms / chi_square_quantile(nu, 0.05)
        self.assertLess(abs(iv.lower - low) / low, 1e-10)
        self.assertLess(abs(iv.upper - up) / up, 1e-10)
        self.assertEqual(iv.estimate, ms)
        # the pivot has exactly the stated probability between the two ends
        dist = ChiSquare(nu)
        prob = float(dist.cdf(nu * ms / iv.lower)) - float(dist.cdf(nu * ms / iv.upper))
        self.assertAlmostEqual(prob, 0.9, places=9)
        # the modified large-sample interval of one term is the same interval
        self.assertLess(abs(fit.mls["within"].lower - iv.lower) / iv.lower, 1e-10)
        self.assertLess(abs(fit.mls["within"].upper - iv.upper) / iv.upper, 1e-10)
        REPORT["within"] = (iv.lower, low, iv.upper, up)

    def test_effective_degrees_of_freedom_of_a_single_term(self) -> None:
        """One term with any coefficient gives the interval of the scaled term."""
        scaled = satterthwaite_interval([2.5], [7.0], [0.4], level=0.95)
        base = satterthwaite_interval([2.5], [7.0], [1.0], level=0.95)
        self.assertLess(abs(scaled.lower - 0.4 * base.lower), 1e-13)
        self.assertLess(abs(scaled.upper - 0.4 * base.upper), 1e-13)

    def test_input_validation(self) -> None:
        """Invalid levels raise ``ValueError``."""
        study = destructive_operator_study(
            [[[1.0, 2.0], [2.0, 4.0]], [[3.0, 1.0], [0.0, 2.0]]]
        )
        for level in (0.0, 1.0, 1.5):
            with self.assertRaises(ValueError):
                destructive_operator_intervals(study, level=level)
        with self.assertRaises(ValueError):
            simulate_destructive_interval_coverage(
                2, 2, 2, operator=-1.0, batch=0, interaction=0, within=1
            )


class NonPositiveEstimateTest(unittest.TestCase):
    """The behaviour when a difference of mean squares is not positive."""

    def test_conservative_upper_limit_bounds_the_component(self) -> None:
        """A non-positive estimate gives ``[0, U]`` with a labelled method."""
        study = None
        for seed in range(200):  # first seeded layout with a non-positive estimate
            rng = random.Random(seed)
            y = [
                [[rng.gauss(0.0, 1.0) for _ in range(2)] for _ in range(3)]
                for _ in range(3)
            ]
            study = destructive_operator_study(y)
            if study.components["operator"] <= 0.0:
                break
        assert study is not None
        self.assertLessEqual(study.components["operator"], 0.0)
        fit = destructive_operator_intervals(study)
        nonpos = [k for k, v in fit.satterthwaite.items() if v.estimate <= 0.0]
        self.assertIn("operator", nonpos)
        for key in nonpos:
            iv = fit.satterthwaite[key]
            self.assertEqual(iv.lower, 0.0)
            self.assertGreater(iv.upper, 0.0)
            self.assertIn("not positive", " ".join(iv.notes))
            self.assertTrue(iv.notes)
        # that upper limit is the interval of the positive-coefficient part
        coef = fit.coefficients["operator"]
        pos = {k: c for k, c in coef.items() if c > 0.0}
        expected = satterthwaite_interval(
            [study.mean_squares[k] for k in pos],
            [float(study.degrees_of_freedom[k]) for k in pos],
            list(pos.values()),
        )
        self.assertLess(
            abs(fit.satterthwaite["operator"].upper - expected.upper), 1e-12
        )


class ModifiedLargeSampleTest(unittest.TestCase):
    """The modified large-sample intervals are those of ``mls_interval``."""

    def test_mls_equals_mls_interval_of_the_coefficients(self) -> None:
        """Total and non-batch sums reuse ``mls_interval`` exactly."""
        rng = random.Random(21)
        y = [
            [[rng.gauss(0.0, 1.0) + i for _ in range(3)] for _ in range(4)]
            for i in range(3)
        ]
        study = destructive_operator_study(y)
        fit = destructive_operator_intervals(study, level=0.9)
        for key in ("total", "operator_interaction_within"):
            names = [k for k, c in fit.coefficients[key].items() if c != 0.0]
            ref = mls_interval(
                [study.mean_squares[k] for k in names],
                [float(study.degrees_of_freedom[k]) for k in names],
                [fit.coefficients[key][k] for k in names],
                level=0.9,
            )
            self.assertEqual(fit.mls[key].lower, ref.lower)
            self.assertEqual(fit.mls[key].upper, ref.upper)
            self.assertLessEqual(fit.mls[key].lower, fit.mls[key].estimate)
            self.assertLessEqual(fit.mls[key].estimate, fit.mls[key].upper)


class CoverageTest(unittest.TestCase):
    """Seeded coverage of the intervals."""

    def test_coverage_at_positive_components(self) -> None:
        """Coverage of 400 seeded studies (4 operators, 5 batches, 3 parts)."""
        sim = simulate_destructive_interval_coverage(
            4,
            5,
            3,
            operator=1.0,
            batch=2.25,
            interaction=0.49,
            within=0.61,
            replications=400,
            seed=20261203,
        )
        se = sim.monte_carlo_se
        self.assertAlmostEqual(se, math.sqrt(0.95 * 0.05 / 400), places=14)
        for key in ("within", "total", "operator", "batch", "interaction"):
            self.assertLess(abs(sim.satterthwaite[key] - 0.95), 3.0 * se, key)
        self.assertLess(abs(sim.mls["within"] - 0.95), 3.0 * se)
        self.assertLess(abs(sim.mls["total"] - 0.95), 3.0 * se)
        self.assertLess(abs(sim.mls["operator_interaction_within"] - 0.95), 3.0 * se)
        # the Satterthwaite interval of the non-batch sum is the poor one
        self.assertGreater(sim.satterthwaite["operator_interaction_within"], 0.85)
        self.assertLess(sim.satterthwaite["operator_interaction_within"], 0.95 - 3 * se)
        REPORT["coverage"] = sim

    def test_a_component_that_is_exactly_zero_is_rarely_covered(self) -> None:
        """With ``sigma_O^2 = sigma_OB^2 = 0`` a positive estimate excludes 0."""
        sim = simulate_destructive_interval_coverage(
            4,
            5,
            3,
            operator=0.0,
            batch=0.5,
            interaction=0.0,
            within=1.0,
            replications=400,
            seed=7,
        )
        for key in ("operator", "interaction"):
            self.assertLess(sim.satterthwaite[key], 0.8, key)
        self.assertLess(
            abs(sim.satterthwaite["within"] - 0.95), 3.0 * sim.monte_carlo_se
        )
        REPORT["zero"] = sim


if __name__ == "__main__":
    unittest.main()
