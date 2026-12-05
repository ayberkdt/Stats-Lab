"""Tests for unbalanced gauge studies, control charts, agreement and meta-analysis.

Every expected number comes from a fixture of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``) with its ID in
the test name, or from a formula recomputed here by a different route (the
constants ``c4``, ``d2`` and ``d3`` are compared with closed forms and with
independent quadratures, never with a table). Monte Carlo runs are
independent checks within their standard error with fixed seeds, never
expected values.

References:
    [EQ-MEAS-MSA-006], [EQ-MEAS-MSA-007], [EQ-MEAS-MSA-008],
    [EQ-MEAS-MSA-009], [EQ-MEAS-MSA-010], [EQ-MEAS-INT-007],
    [EQ-MEAS-INT-008], [REF-SATTERTHWAITE-1946], [REF-SCHUIRMANN-1987].

"""

from __future__ import annotations

import math
import random
import statistics
import unittest
from statistics import NormalDist

from uncertis.measurement import (
    c4_constant,
    chart_constants,
    consensus_value,
    crossed_gauge_study,
    d2_constant,
    d3_constant,
    equivalence_from_summary,
    individuals_chart,
    noninferiority_from_samples,
    noninferiority_test,
    random_effects_meta,
    repeated_agreement_varying_truth,
    repeated_bland_altman,
    unbalanced_gauge_study,
    western_electric_signals,
    xbar_r_chart,
    xbar_s_chart,
)
from uncertis.numerics.linalg import inverse_spd
from uncertis.stats.distributions import ChiSquare, StudentT

SQRT_PI = math.sqrt(math.pi)

GRR = [
    [[10.1, 10.3], [10.4, 10.2], [10.0, 10.1]],
    [[12.2, 12.0], [12.5, 12.6], [12.1, 12.2]],
    [[9.4, 9.6], [9.9, 9.8], [9.5, 9.3]],
    [[11.0, 11.2], [11.4, 11.3], [10.9, 11.1]],
    [[13.1, 12.9], [13.4, 13.3], [13.0, 13.2]],
]  # FX-06-GRR-BALANCED

PT_X = [10.12, 10.31, 9.95, 10.48, 10.05, 10.62]  # FX-06-PT-CONSENSUS
PT_U = [0.05, 0.08, 0.06, 0.10, 0.05, 0.09]

E23_T = [
    4419.0, 4551.0, 4530.0, 4479.0, 4596.0, 4496.0, 4474.0,
    4501.0, 4498.0, 4521.0, 4485.0, 4497.0, 4504.0,
]  # fmt: skip
E23_U = [183.0, 54.0, 27.0, 11.0, 66.0, 16.0, 11.0, 9.0, 11.0, 11.0, 12.0, 11.0, 9.0]


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal number as stored or printed.

    Returns:
        ``0.5 * 10**(-decimals)``, scaled for an exponent if present.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    mantissa, _, exponent = text.lower().partition("e")
    decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
    return 0.5 * 10.0 ** (-decimals + (int(exponent) if exponent else 0))


class StoredValueMixin(unittest.TestCase):
    """Assertion against a stored or printed decimal."""

    def assertStored(self, actual: float, text: str) -> None:
        """Assert ``actual`` equals the decimal ``text`` to its last digit.

        Args:
            actual: Computed value.
            text: Stored or printed value.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text), msg=f"{actual} vs {text}"
        )

    def assertRel(self, actual: float, expected: float, rel: float) -> None:
        """Assert agreement to a relative tolerance.

        Args:
            actual: Computed value.
            expected: Recomputed value.
            rel: Relative tolerance.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - expected),
            rel * abs(expected),
            msg=f"{actual} vs {expected}",
        )


def long_format(
    box: list[list[list[float]]],
) -> tuple[list[int], list[int], list[float]]:
    """Flatten ``y[part][operator][replicate]`` to three columns.

    Args:
        box: Balanced nested lists.

    Returns:
        Part, operator and reading columns.

    References:
        [EQ-MEAS-MSA-006]. No mathematical equation is evaluated.

    """
    parts, ops, vals = [], [], []
    for i, per_op in enumerate(box):
        for j, cell in enumerate(per_op):
            for v in cell:
                parts.append(i)
                ops.append(j)
                vals.append(v)
    return parts, ops, vals


def synthetic_study(
    seed: int, p: int, o: int, replicates: int, sd: tuple[float, float, float, float]
) -> tuple[list[int], list[int], list[float]]:
    """Draw a balanced crossed study with the given standard deviations.

    Args:
        seed: Random seed.
        p: Number of parts.
        o: Number of operators.
        replicates: Replicates per cell.
        sd: Standard deviations of part, operator, interaction and residual.

    Returns:
        Part, operator and reading columns.

    References:
        [EQ-MEAS-MSA-006]. No mathematical equation is evaluated.

    """
    rng = random.Random(seed)
    pe = [rng.gauss(0, sd[0]) for _ in range(p)]
    oe = [rng.gauss(0, sd[1]) for _ in range(o)]
    parts, ops, vals = [], [], []
    for i in range(p):
        for j in range(o):
            cell = rng.gauss(0, sd[2])
            for _ in range(replicates):
                parts.append(i)
                ops.append(j)
                vals.append(10.0 + pe[i] + oe[j] + cell + rng.gauss(0, sd[3]))
    return parts, ops, vals


# ------------------------------------------------ unbalanced gauge study


class UnbalancedGaugeStudyTests(StoredValueMixin):
    """REML components of crossed gauge studies and their intervals."""

    def test_fx_06_grr_balanced_boundary_reml(self) -> None:
        """FX-06-GRR-BALANCED: the negative interaction becomes a REML zero.

        With the interaction at zero the model pools ``SS_PO`` and ``SS_E``;
        the closed form of the pooled model is recomputed from the stored
        sums of squares (0.09933333333 on 8 and 0.21 on 15 degrees of
        freedom, mean squares 12.85166667 and 0.3453333333).
        """
        s = unbalanced_gauge_study(*long_format(GRR))
        pooled = (0.09933333333 + 0.21) / (8 + 15)
        self.assertRel(s.components["repeatability"], pooled, 1e-6)
        self.assertRel(s.components["operator"], (0.3453333333 - pooled) / 10.0, 1e-6)
        self.assertRel(s.components["part"], (12.85166667 - pooled) / 6.0, 1e-6)
        self.assertEqual(s.components["interaction"], 0.0)
        self.assertEqual(s.boundary, ("interaction",))
        self.assertTrue(s.balanced)
        assert s.anova_components is not None
        self.assertStored(s.anova_components["interaction"], "-0.0007916666667")
        self.assertTrue(any("negative moment estimate" in n for n in s.notes))

    def test_fx_06_grr_balanced_boundary_interval_reported_as_such(self) -> None:
        """FX-06-GRR-BALANCED: a boundary component has no upper limit."""
        s = unbalanced_gauge_study(*long_format(GRR))
        iv = s.intervals["interaction"]
        self.assertEqual(iv.lower, 0.0)
        self.assertTrue(math.isnan(iv.upper))
        self.assertIn("boundary", iv.method)
        for name in ("repeatability", "operator", "part"):
            self.assertLess(s.intervals[name].lower, s.components[name])
            self.assertGreater(s.intervals[name].upper, s.components[name])

    def test_balanced_reml_reproduces_anova_components(self) -> None:
        """A balanced study with positive moment estimates: REML equals ANOVA."""
        cols = synthetic_study(5, 6, 3, 3, (1.5, 0.6, 0.5, 0.3))
        s = unbalanced_gauge_study(*cols)
        box: list[list[list[float]]] = [[[] for _ in range(3)] for _ in range(6)]
        for i, j, v in zip(*cols, strict=True):
            box[i][j].append(v)
        anova = crossed_gauge_study(box).components
        self.assertTrue(all(v > 0.0 for v in anova.values()))
        for name, value in anova.items():
            self.assertRel(s.components[name], value, 1e-6)
        self.assertRel(
            s.grr_variance,
            anova["repeatability"] + anova["operator"] + anova["interaction"],
            1e-6,
        )
        assert s.anova_components is not None
        self.assertTrue(any("reproduces the ANOVA" in n for n in s.notes))

    def test_balanced_standard_errors_equal_anova_variances(self) -> None:
        """Balanced REML information equals the variances of the moment estimators.

        The ANOVA estimators are linear in independent mean squares with
        variance ``2 EMS^2 / df``; the expected mean squares are rebuilt from
        the estimated components.
        """
        p, o, r = 6, 3, 3
        s = unbalanced_gauge_study(*synthetic_study(5, p, o, r, (1.5, 0.6, 0.5, 0.3)))
        c = s.components
        ems_e = c["repeatability"]
        ems_po = ems_e + r * c["interaction"]
        ems_o = ems_po + p * r * c["operator"]
        ems_p = ems_po + o * r * c["part"]
        df_e, df_po, df_o, df_p = p * o * (r - 1), (p - 1) * (o - 1), o - 1, p - 1
        expected = {
            "repeatability": 2 * ems_e**2 / df_e,
            "interaction": (2 * ems_po**2 / df_po + 2 * ems_e**2 / df_e) / r**2,
            "operator": (2 * ems_o**2 / df_o + 2 * ems_po**2 / df_po) / (p * r) ** 2,
            "part": (2 * ems_p**2 / df_p + 2 * ems_po**2 / df_po) / (o * r) ** 2,
        }
        for name, variance in expected.items():
            self.assertRel(s.intervals[name].standard_error ** 2, variance, 1e-8)

    def test_balanced_repeatability_interval_is_the_exact_chi_square(self) -> None:
        """Satterthwaite degrees of freedom of ``MS_E`` are exactly ``p o (r-1)``."""
        p, o, r = 6, 3, 3
        s = unbalanced_gauge_study(*synthetic_study(5, p, o, r, (1.5, 0.6, 0.5, 0.3)))
        iv = s.intervals["repeatability"]
        df = p * o * (r - 1)
        self.assertRel(iv.dof, float(df), 1e-8)
        e = s.components["repeatability"]
        dist = ChiSquare(df)
        self.assertRel(iv.lower, df * e / dist.quantile(0.975), 1e-8)
        self.assertRel(iv.upper, df * e / dist.quantile(0.025), 1e-8)

    def test_unbalanced_fit_satisfies_the_reml_score_equations(self) -> None:
        """Missing cells and unequal replicates: the REML score vanishes.

        The score ``-tr(P V_k) / 2 + y' P V_k P y / 2`` of every active
        component is recomputed here with dense matrices.
        """
        cols = synthetic_study(11, 5, 3, 3, (1.2, 0.5, 0.4, 0.3))
        keep = [
            k
            for k in range(len(cols[2]))
            if not (cols[0][k] == 0 and cols[1][k] == 2) and k % 5 != 3
        ]
        parts = [cols[0][k] for k in keep]
        ops = [cols[1][k] for k in keep]
        y = [cols[2][k] for k in keep]
        s = unbalanced_gauge_study(parts, ops, y)
        self.assertFalse(s.balanced)
        self.assertEqual(s.boundary, ())
        self.assertIsNone(s.anova_components)
        n = len(y)
        cells = {c: i for i, c in enumerate(sorted(set(zip(parts, ops, strict=True))))}
        cell_of = [cells[c] for c in zip(parts, ops, strict=True)]
        c = s.components
        v = [
            [
                c["part"] * (parts[i] == parts[j])
                + c["operator"] * (ops[i] == ops[j])
                + c["interaction"] * (cell_of[i] == cell_of[j])
                + c["repeatability"] * (i == j)
                for j in range(n)
            ]
            for i in range(n)
        ]
        vinv = inverse_spd(tuple(tuple(r) for r in v))
        w = [math.fsum(r) for r in vinv]
        tot = math.fsum(w)
        pm = [[vinv[i][j] - w[i] * w[j] / tot for j in range(n)] for i in range(n)]
        py = [math.fsum(pm[i][j] * y[j] for j in range(n)) for i in range(n)]
        groups = {
            "part": parts,
            "operator": ops,
            "interaction": cell_of,
            "repeatability": list(range(n)),
        }
        for name, g in groups.items():
            trace = math.fsum(
                pm[i][j] for i in range(n) for j in range(n) if g[i] == g[j]
            )
            quad = math.fsum(
                py[i] * py[j] for i in range(n) for j in range(n) if g[i] == g[j]
            )
            score = 0.5 * (quad - trace)
            self.assertLess(abs(score), 1e-5 * max(1.0, abs(trace)), msg=name)

    def test_relabelling_and_row_order_do_not_change_the_fit(self) -> None:
        """Invariance to labels and to the order of the rows."""
        parts, ops, y = synthetic_study(3, 5, 3, 2, (1.0, 0.5, 0.3, 0.3))
        base = unbalanced_gauge_study(parts, ops, y)
        order = list(range(len(y)))
        random.Random(1).shuffle(order)
        again = unbalanced_gauge_study(
            [f"P{parts[k] * 7 + 3}" for k in order],
            [chr(65 + 5 - ops[k]) for k in order],
            [y[k] for k in order],
        )
        for name, value in base.components.items():
            self.assertAlmostEqual(
                again.components[name], value, delta=1e-6 * (1 + value)
            )

    def test_percentages_use_the_reml_components(self) -> None:
        """FX-06-GRR-BALANCED: ratios follow from the REML components."""
        s = unbalanced_gauge_study(*long_format(GRR))
        total = s.grr_variance + s.part_variance
        self.assertRel(s.percent_contribution, 100 * s.grr_variance / total, 1e-12)
        self.assertRel(
            s.percent_study_variation, 100 * math.sqrt(s.grr_variance / total), 1e-12
        )

    def test_invalid_designs_are_refused(self) -> None:
        """Length mismatch, one part, no replicated cell and non-finite data."""
        with self.assertRaises(ValueError):
            unbalanced_gauge_study([1, 2], [1], [1.0, 2.0])
        with self.assertRaises(ValueError):
            unbalanced_gauge_study([1, 1, 1, 1], [1, 2, 1, 2], [1.0, 2.0, 1.1, 2.1])
        with self.assertRaises(ValueError):
            unbalanced_gauge_study([1, 2, 3, 4], [1, 2, 1, 2], [1.0, 2.0, 1.1, 2.1])
        with self.assertRaises(ValueError):
            unbalanced_gauge_study(
                [1, 1, 2, 2], [1, 1, 2, 2], [1.0, math.nan, 1.1, 2.1]
            )


# --------------------------------------------- bias-correction constants


def phi(x: float) -> float:
    """Return the standard normal density.

    Args:
        x: Abscissa.

    Returns:
        ``exp(-x^2 / 2) / sqrt(2 pi)``.

    References:
        [EQ-MEAS-MSA-007].

    """
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def d2_reference(n: int) -> float:
    """Return ``2 E[max]`` of ``n`` standard normals by the trapezoid rule.

    Args:
        n: Sample size.

    Returns:
        ``2 int x n phi(x) Phi(x)^(n-1) dx``, whose integrand is analytic
        and decays like a Gaussian, so the trapezoid rule converges
        geometrically.

    References:
        [EQ-MEAS-MSA-007], [REF-DAVID-NAGARAJA-2003].

    """
    h = 0.01
    total = 0.0
    for i in range(-1000, 1001):
        x = i * h
        cdf = 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
        total += x * n * phi(x) * cdf ** (n - 1)
    return 2.0 * total * h


def range_second_moment_reference(n: int) -> float:
    """Return ``E[W^2]`` of the range from the range density.

    Args:
        n: Sample size, at least 2.

    Returns:
        ``int w^2 f_W(w) dw`` with
        ``f_W(w) = n (n-1) int phi(u) phi(u+w) [Phi(u+w) - Phi(u)]^(n-2) du``,
        by the trapezoid rule in ``u`` and Simpson's rule in ``w`` on one
        grid of step 0.025; a formula and a rule unlike those of the
        library.

    References:
        [EQ-MEAS-MSA-007], [REF-DAVID-NAGARAJA-2003].

    """
    h = 0.025
    count = int(30 / h) + 1
    xs = [-9.0 + i * h for i in range(count)]
    dens = [phi(x) for x in xs]
    cdf = [0.5 * (1.0 + math.erf(x / math.sqrt(2.0))) for x in xs]
    n_u = int(18 / h) + 1
    n_w = int(12 / h) + 1
    simpson = [1 if k in (0, n_w - 1) else (4 if k % 2 else 2) for k in range(n_w)]
    total = 0.0
    for i in range(n_u):
        acc = 0.0
        for k in range(n_w):
            w = k * h
            gap = cdf[i + k] - cdf[i]
            acc += simpson[k] * w * w * dens[i + k] * gap ** (n - 2)
        total += dens[i] * acc * h / 3.0
    return n * (n - 1) * total * h


def c4_reference(n: int) -> float:
    """Return ``E[s] / sigma`` by integrating the chi density.

    Args:
        n: Subgroup size.

    Returns:
        ``E[sqrt(chi2_(n-1) / (n-1))]`` with the substitution ``x = t^2``,
        integrated by Simpson's rule.

    References:
        [EQ-MEAS-MSA-007].

    """
    nu = n - 1
    norm = 2.0 / (math.sqrt(nu) * 2 ** (nu / 2) * math.gamma(nu / 2))
    steps = 8000
    top = 40.0
    h = top / steps
    total = 0.0
    for k in range(steps + 1):
        t = k * h
        weight = 1 if k in (0, steps) else (4 if k % 2 else 2)
        total += weight * t**nu * math.exp(-0.5 * t * t)
    return norm * total * h / 3.0


class ChartConstantTests(StoredValueMixin):
    """The constants c4, d2 and d3 against closed forms and other quadratures."""

    def test_c4_closed_forms(self) -> None:
        """``c4(2) = sqrt(2/pi)`` and ``c4(3) = sqrt(pi)/2`` from the gamma function."""
        self.assertRel(c4_constant(2), math.sqrt(2.0 / math.pi), 1e-13)
        self.assertRel(c4_constant(3), SQRT_PI / 2.0, 1e-13)
        # c4(5) = 3 sqrt(pi) / (4 sqrt(2)) from Gamma(5/2) / Gamma(2)
        self.assertRel(c4_constant(5), 0.75 * SQRT_PI / math.sqrt(2.0), 1e-13)

    def test_c4_against_the_chi_density_integral(self) -> None:
        """``c4`` equals ``E[sqrt(chi2 / nu)]`` integrated numerically."""
        for n in (2, 4, 7, 10, 25):
            self.assertRel(c4_constant(n), c4_reference(n), 1e-9)

    def test_d2_closed_forms(self) -> None:
        """``d2(2) = 2/sqrt(pi)`` and ``d2(3) = 3/sqrt(pi)``."""
        self.assertRel(d2_constant(2), 2.0 / SQRT_PI, 1e-13)
        self.assertRel(d2_constant(3), 3.0 / SQRT_PI, 1e-13)

    def test_d2_against_twice_the_expected_maximum(self) -> None:
        """``d2 = 2 E[X_(n)]`` from the density of the maximum."""
        for n in (2, 3, 4, 5, 8, 10, 25):
            self.assertRel(d2_constant(n), d2_reference(n), 1e-11)

    def test_d3_closed_form_for_two_values(self) -> None:
        """``R = |X1 - X2|`` with ``X1 - X2 ~ N(0, 2)``: ``sd = sqrt(2 - 4/pi)``."""
        self.assertRel(d3_constant(2), math.sqrt(2.0 - 4.0 / math.pi), 1e-12)

    def test_d3_against_the_range_density(self) -> None:
        """``d3`` from the second moment of the range density."""
        for n in (3, 5, 8):
            second = range_second_moment_reference(n)
            expected = math.sqrt(second - d2_reference(n) ** 2)
            self.assertRel(d3_constant(n), expected, 1e-7)

    def test_constants_monotone_and_bounded(self) -> None:
        """``c4`` increases to 1, ``d2`` increases, ``d3 / d2`` decreases."""
        sizes = (2, 3, 4, 5, 6, 8, 10, 15, 25)
        c4 = [c4_constant(n) for n in sizes]
        d2 = [d2_constant(n) for n in sizes]
        ratio = [d3_constant(n) / d2_constant(n) for n in sizes]
        self.assertEqual(c4, sorted(c4))
        self.assertLess(c4[-1], 1.0)
        self.assertEqual(d2, sorted(d2))
        self.assertEqual(ratio, sorted(ratio, reverse=True))

    def test_constants_are_unbiased_for_simulated_normal_samples(self) -> None:
        """Monte Carlo: ``E[R] = d2``, ``sd(R) = d3``, ``E[s] = c4`` for ``n = 5``.

        With 20000 samples the standard error of the mean of ``R / d2`` is
        ``d3 / (d2 sqrt(N))``; four of them bound the mean.
        """
        n, reps = 5, 20000
        rng = random.Random(20260)
        ranges, sds = [], []
        for _ in range(reps):
            xs = [rng.gauss(0.0, 1.0) for _ in range(n)]
            ranges.append(max(xs) - min(xs))
            m = math.fsum(xs) / n
            sds.append(math.sqrt(math.fsum((v - m) ** 2 for v in xs) / (n - 1)))
        d2, d3, c4 = d2_constant(n), d3_constant(n), c4_constant(n)
        mcse = d3 / math.sqrt(reps)
        self.assertLess(abs(statistics.fmean(ranges) - d2), 4.0 * mcse)
        self.assertLess(abs(statistics.stdev(ranges) / d3 - 1.0), 0.035)
        s_mcse = math.sqrt(1.0 - c4 * c4) / math.sqrt(reps)
        self.assertLess(abs(statistics.fmean(sds) - c4), 4.0 * s_mcse)

    def test_chart_factors_follow_the_definitions(self) -> None:
        """A2, A3, D3, D4, B3, B4 recomputed from the closed forms for ``n = 2``."""
        k = 3.0
        c = chart_constants(2, k)
        d2, d3 = 2.0 / SQRT_PI, math.sqrt(2.0 - 4.0 / math.pi)
        c4 = math.sqrt(2.0 / math.pi)
        self.assertRel(c.a2, k / (d2 * math.sqrt(2)), 1e-12)
        self.assertRel(c.a3, k / (c4 * math.sqrt(2)), 1e-12)
        self.assertEqual(c.range_lower, 0.0)
        self.assertRel(c.range_upper, 1.0 + k * d3 / d2, 1e-12)
        self.assertEqual(c.s_lower, 0.0)
        self.assertRel(c.s_upper, 1.0 + k * math.sqrt(1.0 - c4 * c4) / c4, 1e-12)
        wide = chart_constants(10, k)
        self.assertGreater(wide.range_lower, 0.0)
        self.assertGreater(wide.s_lower, 0.0)

    def test_invalid_subgroup_sizes(self) -> None:
        """Sizes below 2, above 200, non-integers and bad multipliers fail."""
        with self.assertRaises(ValueError):
            c4_constant(1)
        with self.assertRaises(ValueError):
            d2_constant(201)
        with self.assertRaises(TypeError):
            d3_constant(2.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            chart_constants(5, 0.0)


# ------------------------------------------------------ control charts


def subgroup_data(seed: int, groups: int, size: int) -> list[list[float]]:
    """Draw normal subgroups.

    Args:
        seed: Random seed.
        groups: Number of subgroups.
        size: Size of each.

    Returns:
        The subgroups, mean 10 and standard deviation 1.

    References:
        [EQ-MEAS-MSA-008]. No mathematical equation is evaluated.

    """
    rng = random.Random(seed)
    return [[rng.gauss(10.0, 1.0) for _ in range(size)] for _ in range(groups)]


class ControlChartTests(StoredValueMixin):
    """Limits of the three chart pairs."""

    def test_xbar_r_limits_from_independent_constants(self) -> None:
        """Limits equal the grand mean and range mean times independent factors."""
        data = subgroup_data(1, 25, 5)
        chart = xbar_r_chart(data)
        means = [statistics.fmean(g) for g in data]
        rbar = statistics.fmean([max(g) - min(g) for g in data])
        grand = statistics.fmean(means)
        d2, d3 = (
            d2_reference(5),
            math.sqrt(range_second_moment_reference(5) - d2_reference(5) ** 2),
        )
        a2 = 3.0 / (d2 * math.sqrt(5))
        self.assertRel(chart.location.center, grand, 1e-12)
        self.assertRel(chart.location.ucl, grand + a2 * rbar, 1e-9)
        self.assertRel(chart.location.lcl, grand - a2 * rbar, 1e-9)
        self.assertRel(chart.dispersion.center, rbar, 1e-12)
        self.assertRel(chart.dispersion.ucl, rbar * (1 + 3 * d3 / d2), 1e-7)
        self.assertEqual(chart.dispersion.lcl, 0.0)
        self.assertRel(chart.sigma_hat, rbar / d2, 1e-9)

    def test_xbar_s_limits_from_closed_form_c4(self) -> None:
        """Subgroups of three: ``c4(3) = sqrt(pi) / 2`` gives the limits."""
        data = subgroup_data(2, 20, 3)
        chart = xbar_s_chart(data)
        means = [statistics.fmean(g) for g in data]
        sbar = statistics.fmean([statistics.stdev(g) for g in data])
        grand = statistics.fmean(means)
        c4 = SQRT_PI / 2.0
        a3 = 3.0 / (c4 * math.sqrt(3))
        self.assertRel(chart.location.ucl, grand + a3 * sbar, 1e-12)
        self.assertRel(chart.location.lcl, grand - a3 * sbar, 1e-12)
        self.assertRel(
            chart.dispersion.ucl, sbar * (1 + 3 * math.sqrt(1 - c4 * c4) / c4), 1e-12
        )
        self.assertEqual(chart.dispersion.lcl, 0.0)

    def test_individuals_chart_with_closed_form_d2(self) -> None:
        """``sigma = MRbar / d2(2)`` with the closed form ``d2(2) = 2 / sqrt(pi)``."""
        rng = random.Random(3)
        x = [rng.gauss(5.0, 2.0) for _ in range(40)]
        chart = individuals_chart(x)
        mr = [abs(b - a) for a, b in zip(x, x[1:], strict=False)]
        mrbar = statistics.fmean(mr)
        d2, d3 = 2.0 / SQRT_PI, math.sqrt(2.0 - 4.0 / math.pi)
        centre = statistics.fmean(x)
        self.assertRel(chart.location.center, centre, 1e-12)
        self.assertRel(chart.location.ucl, centre + 3.0 * mrbar / d2, 1e-12)
        self.assertRel(chart.location.lcl, centre - 3.0 * mrbar / d2, 1e-12)
        self.assertRel(chart.dispersion.ucl, mrbar * (1.0 + 3.0 * d3 / d2), 1e-12)
        self.assertEqual(chart.dispersion.lcl, 0.0)
        self.assertEqual(len(chart.dispersion.values), len(x) - 1)

    def test_a_planted_shift_signals_and_a_clean_chart_does_not(self) -> None:
        """A point far outside the limits is flagged; in-control data are not."""
        data = subgroup_data(4, 25, 4)
        clean = xbar_r_chart(data)
        self.assertEqual(clean.location.signals, ())
        data[10] = [v + 6.0 for v in data[10]]
        flagged = xbar_r_chart(data)
        self.assertIn(10, flagged.location.signals)

    def test_run_rules_are_off_unless_requested(self) -> None:
        """Ten subgroup means 1.4 sigma above the center signal only with the rules.

        The subgroups have the same spread ``(-0.3, -0.1, 0.1, 0.3)``; ten of
        them sit 0.2 above the rest, inside the 3-sigma limits.
        """
        spread = (-0.3, -0.1, 0.1, 0.3)
        levels = [10.2 if 8 <= i < 18 else 9.9 for i in range(30)]
        data = [[base + d for d in spread] for base in levels]
        plain = xbar_r_chart(data)
        self.assertEqual(plain.rule_signals, ())
        self.assertEqual(plain.location.signals, ())
        flagged = xbar_r_chart(data, run_rules=True)
        run = [s for s in flagged.rule_signals if s.rule == 4]
        above = [s.index for s in run if s.side == "above"]
        below = [s.index for s in run if s.side == "below"]
        self.assertEqual(above[:1], [15])
        self.assertEqual(below[:1], [7])

    def test_unequal_or_degenerate_subgroups_are_refused(self) -> None:
        """Different sizes, one subgroup and zero spread fail."""
        with self.assertRaises(ValueError):
            xbar_r_chart([[1.0, 2.0], [1.0, 2.0, 3.0]])
        with self.assertRaises(ValueError):
            xbar_r_chart([[1.0, 2.0]])
        with self.assertRaises(ValueError):
            xbar_s_chart([[1.0, 1.0], [2.0, 2.0]])
        with self.assertRaises(ValueError):
            individuals_chart([1.0, 1.0, 1.0])


class RunRuleTests(unittest.TestCase):
    """Run rules on hand-built sequences in units of sigma."""

    def test_rule_1_beyond_three_sigma_only(self) -> None:
        """A point at 3.5 sigma signals; one exactly at 3 sigma does not."""
        out = western_electric_signals([0.0, 3.0, 3.5, -3.5], 0.0, 1.0, rules=(1,))
        self.assertEqual([(s.index, s.side) for s in out], [(2, "above"), (3, "below")])

    def test_rule_2_two_of_three_on_one_side(self) -> None:
        """Two beyond 2 sigma on one side signal; opposite sides do not."""
        out = western_electric_signals([2.5, 0.1, 2.5], 0.0, 1.0, rules=(2,))
        self.assertEqual([(s.index, s.side) for s in out], [(2, "above")])
        self.assertEqual(
            western_electric_signals([2.5, -2.5, 0.0], 0.0, 1.0, rules=(2,)), ()
        )

    def test_rule_3_four_of_five_beyond_one_sigma(self) -> None:
        """Four of five beyond 1 sigma signal at the fifth point."""
        out = western_electric_signals([1.5, 1.5, 0.0, 1.5, 1.5], 0.0, 1.0, rules=(3,))
        self.assertEqual([(s.index, s.rule) for s in out], [(4, 3)])

    def test_rule_4_run_of_one_side_with_a_declared_length(self) -> None:
        """Eight on one side signal at the eighth; seven do not; ``run_length`` set."""
        eight = [0.2] * 8
        out = western_electric_signals(eight, 0.0, 1.0, rules=(4,))
        self.assertEqual([s.index for s in out], [7])
        self.assertEqual(western_electric_signals([0.2] * 7, 0.0, 1.0, rules=(4,)), ())
        nine = western_electric_signals([0.2] * 8, 0.0, 1.0, rules=(4,), run_length=9)
        self.assertEqual(nine, ())

    def test_zones_scale_with_the_center_and_sigma(self) -> None:
        """Values in raw units use ``(v - center) / sigma``."""
        out = western_electric_signals([10.0, 17.5], 10.0, 2.0, rules=(1,))
        self.assertEqual([s.index for s in out], [1])

    def test_invalid_arguments(self) -> None:
        """Unknown rules, a non-positive sigma and a short run fail."""
        with self.assertRaises(ValueError):
            western_electric_signals([1.0], 0.0, 1.0, rules=(5,))
        with self.assertRaises(ValueError):
            western_electric_signals([1.0], 0.0, 0.0)
        with self.assertRaises(ValueError):
            western_electric_signals([1.0], 0.0, 1.0, run_length=1)


# ------------------------------------ agreement with a varying true value


def simulate_pairs(
    rng: random.Random,
    counts: list[int],
    sd_between: float,
    sd_within: float,
    bias: float,
) -> list[list[tuple[float, float]]]:
    """Simulate paired readings whose true value changes pair by pair.

    Args:
        rng: Random generator.
        counts: Pairs per individual.
        sd_between: Standard deviation of the individual method-by-subject
            effect on the difference.
        sd_within: Standard deviation of the within-individual difference
            error.
        bias: Mean difference.

    Returns:
        For each individual the pairs ``(a, b)``; the true value is drawn
        anew for every pair with a large spread.

    References:
        [EQ-MEAS-MSA-010]. No mathematical equation is evaluated.

    """
    subjects = []
    for m in counts:
        u = rng.gauss(0.0, sd_between)
        pairs = []
        for _ in range(m):
            truth = rng.gauss(50.0, 10.0)
            noise = rng.gauss(0.0, sd_within / math.sqrt(2.0))
            noise2 = rng.gauss(0.0, sd_within / math.sqrt(2.0))
            pairs.append((truth + bias + u + noise, truth + noise2))
        subjects.append(pairs)
    return subjects


class VaryingTruthAgreementTests(StoredValueMixin):
    """Limits of agreement when the true value varies within an individual."""

    def test_hand_computed_ranking_of_a_small_study(self) -> None:
        """Four individuals: ANOVA components and limits recomputed by hand."""
        subjects = [
            [(10.2, 10.0), (12.5, 12.0)],
            [(20.9, 20.0), (21.5, 20.2), (19.8, 19.0)],
            [(15.1, 15.0), (14.4, 14.0)],
            [(18.3, 17.5), (18.7, 17.8), (22.0, 21.1), (20.4, 19.6)],
        ]
        r = repeated_agreement_varying_truth(subjects)
        diffs = [[a - b for a, b in s] for s in subjects]
        sizes = [len(d) for d in diffs]
        big_n, big_i = sum(sizes), len(diffs)
        grand = sum(sum(d) for d in diffs) / big_n
        means = [sum(d) / len(d) for d in diffs]
        ssw = sum((v - m) ** 2 for d, m in zip(diffs, means, strict=True) for v in d)
        ssb = sum(s * (m - grand) ** 2 for s, m in zip(sizes, means, strict=True))
        msw, msb = ssw / (big_n - big_i), ssb / (big_i - 1)
        n0 = (big_n - sum(s * s for s in sizes) / big_n) / (big_i - 1)
        sigma_u = (msb - msw) / n0
        self.assertRel(r.within_variance, msw, 1e-12)
        self.assertRel(r.between_variance_raw, sigma_u, 1e-12)
        bias = sum(means) / big_i
        spread = 1.96 * math.sqrt(max(sigma_u, 0.0) + msw)
        self.assertRel(r.bias, bias, 1e-12)
        self.assertRel(r.limits[0], bias - spread, 1e-12)
        self.assertRel(r.limits[1], bias + spread, 1e-12)
        sd_means = statistics.stdev(means)
        half = StudentT(big_i - 1).quantile(0.975) * sd_means / math.sqrt(big_i)
        self.assertRel(r.bias_interval[1] - r.bias, half, 1e-9)

    def test_weighting_by_observation(self) -> None:
        """The pooled mean of all differences, with a cluster-robust error."""
        subjects = [
            [(10.2, 10.0), (12.5, 12.0)],
            [(20.9, 20.0), (21.5, 20.2), (19.8, 19.0)],
            [(15.1, 15.0), (14.4, 14.0)],
        ]
        r = repeated_agreement_varying_truth(subjects, bias_weighting="observation")
        flat = [a - b for s in subjects for a, b in s]
        self.assertRel(r.bias, statistics.fmean(flat), 1e-12)
        means = [statistics.fmean([a - b for a, b in s]) for s in subjects]
        sizes = [len(s) for s in subjects]
        big_n = sum(sizes)
        se2 = (3 / 2) * sum(
            (m_i * (m - r.bias) / big_n) ** 2
            for m_i, m in zip(sizes, means, strict=True)
        )
        self.assertRel(r.bias_se, math.sqrt(se2), 1e-12)

    def test_monte_carlo_variances_bias_and_interval_coverage(self) -> None:
        """Simulation with a moving truth.

        The mean of ``difference_variance`` equals ``sigma_u^2 + sigma_e^2``
        within four standard errors; the cluster interval covers the bias
        close to 95 % while the interval that pools all pairs as independent
        covers far less.
        """
        rng = random.Random(777)
        sd_b, sd_w, bias = 0.5, 0.4, 0.3
        counts = [2, 3, 4, 2, 3, 4, 2, 3, 4, 2, 3, 4]
        reps = 1200
        variances, cover, naive_cover = [], 0, 0
        for _ in range(reps):
            r = repeated_agreement_varying_truth(
                simulate_pairs(rng, counts, sd_b, sd_w, bias)
            )
            variances.append(r.difference_variance)
            cover += r.bias_interval[0] <= bias <= r.bias_interval[1]
            naive_cover += r.naive_bias_interval[0] <= bias <= r.naive_bias_interval[1]
        truth = sd_b**2 + sd_w**2
        mcse = statistics.stdev(variances) / math.sqrt(reps)
        self.assertLess(abs(statistics.fmean(variances) - truth), 4.0 * mcse)
        mcse_cover = math.sqrt(0.95 * 0.05 / reps)
        self.assertLess(abs(cover / reps - 0.95), 4.0 * mcse_cover + 0.01)
        self.assertLess(naive_cover / reps, 0.90)

    def test_agrees_in_expectation_with_the_constant_truth_version(self) -> None:
        """For a constant truth the two estimators target the same variance.

        Readings ``y_kij = mu_i + b_ki + e_kij`` give a difference variance
        ``var(b_1) + var(b_2) + var(e_1) + var(e_2)`` for both estimators,
        the second after pairing the replicates.
        """
        rng = random.Random(4242)
        sd_b, sd_e, m = 0.3, 0.4, 3
        truth = 2.0 * sd_b**2 + 2.0 * sd_e**2
        new, old = [], []
        for _ in range(600):
            subjects_pairs, subjects_old = [], []
            for _ in range(10):
                mu = rng.gauss(50.0, 10.0)
                b1, b2 = rng.gauss(0.0, sd_b), rng.gauss(0.0, sd_b)
                first = [mu + b1 + rng.gauss(0.0, sd_e) for _ in range(m)]
                second = [mu + b2 + rng.gauss(0.0, sd_e) for _ in range(m)]
                subjects_pairs.append(list(zip(first, second, strict=True)))
                subjects_old.append((first, second))
            new.append(
                repeated_agreement_varying_truth(subjects_pairs).difference_variance
            )
            old.append(repeated_bland_altman(subjects_old).difference_variance)
        for sample in (new, old):
            mcse = statistics.stdev(sample) / math.sqrt(len(sample))
            self.assertLess(abs(statistics.fmean(sample) - truth), 4.0 * mcse)

    def test_negative_between_variance_is_kept_raw(self) -> None:
        """Identical individual means give a negative raw estimate, limits use zero."""
        subjects = [
            [(1.0, 0.0), (3.0, 0.0)],
            [(1.0, 0.0), (3.0, 0.0)],
            [(1.0, 0.0), (3.0, 0.0)],
        ]
        r = repeated_agreement_varying_truth(subjects)
        self.assertLess(r.between_variance_raw, 0.0)
        self.assertEqual(r.between_variance, 0.0)
        self.assertRel(r.difference_variance, r.within_variance, 1e-12)

    def test_invalid_inputs(self) -> None:
        """Two individuals, no replicated individual, bad weighting."""
        one = [(1.0, 0.5), (2.0, 1.4)]
        with self.assertRaises(ValueError):
            repeated_agreement_varying_truth([one, one])
        with self.assertRaises(ValueError):
            repeated_agreement_varying_truth([[(1.0, 0.0)]] * 4)
        with self.assertRaises(ValueError):
            repeated_agreement_varying_truth([one] * 3, bias_weighting="x")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            repeated_agreement_varying_truth([one, one, []])


# ------------------------------------------------------- noninferiority


class NoninferiorityTests(StoredValueMixin):
    """One-sided test against a predeclared margin."""

    def test_fx_13_not_equivalent_noninferior_but_not_equivalent(self) -> None:
        """FX-13-NOT-EQUIVALENT: d = 0.1, se = 0.3, margin 0.5.

        The two-sided p-value 0.738883 says nothing about equivalence; the
        lower 95 % bound -0.3934560881 clears -0.5, so noninferiority holds,
        while the upper end 0.5934560881 exceeds the margin, so equivalence
        does not.
        """
        r = noninferiority_test(0.1, 0.3, 0.5)
        self.assertStored(r.p_two_sided, "0.738883")
        self.assertStored(r.bound, "-0.3934560881")
        self.assertTrue(r.noninferior)
        z = NormalDist().inv_cdf(0.95)
        self.assertRel(r.bound, 0.1 - z * 0.3, 1e-12)
        self.assertRel(r.statistic, 2.0, 1e-14)
        self.assertRel(r.p_value, 0.5 * math.erfc(2.0 / math.sqrt(2.0)), 1e-12)
        both = equivalence_from_summary(0.1, 0.3, 0.5)
        self.assertFalse(both.equivalent)
        self.assertStored(both.interval[1], "0.5934560881")
        self.assertRel(r.bound, both.interval[0], 1e-12)
        self.assertRel(r.p_value, both.p_lower, 1e-12)

    def test_lower_is_better_mirrors_the_higher_case(self) -> None:
        """Negating the difference and the direction gives a mirrored result."""
        up = noninferiority_test(0.1, 0.3, 0.5)
        down = noninferiority_test(-0.1, 0.3, 0.5, direction="lower-is-better")
        self.assertRel(down.statistic, up.statistic, 1e-14)
        self.assertRel(down.p_value, up.p_value, 1e-14)
        self.assertRel(down.bound, -up.bound, 1e-14)
        self.assertEqual(down.noninferior, up.noninferior)

    def test_failure_when_the_bound_crosses_the_margin(self) -> None:
        """A bound inside the margin is required: -0.3 with se 0.3 fails."""
        r = noninferiority_test(-0.3, 0.3, 0.5)
        self.assertFalse(r.noninferior)
        self.assertGreater(r.p_value, 0.05)
        self.assertLess(r.bound, -0.5)

    def test_t_reference_on_one_degree_of_freedom(self) -> None:
        """Cauchy law: ``q = tan(pi (0.95 - 1/2))`` and ``sf = 1/2 - atan(t)/pi``."""
        r = noninferiority_test(0.1, 0.3, 0.5, dof=1.0)
        q = math.tan(math.pi * 0.45)
        self.assertRel(r.bound, 0.1 - q * 0.3, 1e-10)
        self.assertRel(r.p_value, 0.5 - math.atan(2.0) / math.pi, 1e-10)
        self.assertRel(r.p_two_sided, 1.0 - 2.0 * math.atan(0.1 / 0.3) / math.pi, 1e-10)

    def test_welch_sample_version_recomputed(self) -> None:
        """Unpaired samples: Welch error and degrees of freedom recomputed."""
        rng = random.Random(8)
        a = [rng.gauss(10.0, 1.0) for _ in range(12)]
        b = [rng.gauss(10.2, 2.0) for _ in range(9)]
        r = noninferiority_from_samples(a, b, 1.5)
        va, vb = statistics.variance(a) / 12, statistics.variance(b) / 9
        self.assertRel(r.difference, statistics.fmean(a) - statistics.fmean(b), 1e-12)
        self.assertRel(r.standard_error, math.sqrt(va + vb), 1e-12)
        assert r.dof is not None
        self.assertRel(r.dof, (va + vb) ** 2 / (va**2 / 11 + vb**2 / 8), 1e-12)
        q = StudentT(r.dof).quantile(0.95)
        self.assertRel(r.bound, r.difference - q * r.standard_error, 1e-9)

    def test_paired_sample_version_recomputed(self) -> None:
        """Paired samples use the differences on ``n - 1`` degrees of freedom."""
        rng = random.Random(9)
        a = [rng.gauss(10.0, 1.0) for _ in range(15)]
        b = [x - 0.2 + rng.gauss(0.0, 0.3) for x in a]
        r = noninferiority_from_samples(a, b, 0.5, paired=True)
        d = [x - y for x, y in zip(a, b, strict=True)]
        self.assertRel(r.difference, statistics.fmean(d), 1e-12)
        self.assertRel(r.standard_error, statistics.stdev(d) / math.sqrt(15), 1e-12)
        self.assertEqual(r.dof, 14.0)

    def test_type_i_error_at_the_margin_is_the_nominal_level(self) -> None:
        """Monte Carlo: at ``Delta = -M`` the test rejects in about 5 % of runs."""
        rng = random.Random(55)
        reps, margin = 2500, 0.5
        rejected = 0
        for _ in range(reps):
            a = [rng.gauss(10.0 - margin, 1.0) for _ in range(25)]
            b = [rng.gauss(10.0, 1.0) for _ in range(25)]
            rejected += noninferiority_from_samples(a, b, margin).noninferior
        mcse = math.sqrt(0.05 * 0.95 / reps)
        self.assertLess(abs(rejected / reps - 0.05), 4.0 * mcse)

    def test_invalid_inputs(self) -> None:
        """Margin, error, level, direction and sample sizes are checked."""
        with self.assertRaises(ValueError):
            noninferiority_test(0.0, 0.0, 0.5)
        with self.assertRaises(ValueError):
            noninferiority_test(0.0, 1.0, 0.0)
        with self.assertRaises(ValueError):
            noninferiority_test(0.0, 1.0, 0.5, alpha=0.6)
        with self.assertRaises(ValueError):
            noninferiority_test(0.0, 1.0, 0.5, direction="up")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            noninferiority_from_samples([1.0], [1.0, 2.0], 0.5)
        with self.assertRaises(ValueError):
            noninferiority_from_samples([1.0, 2.0], [1.0, 2.0, 3.0], 0.5, paired=True)


# -------------------------------------------- random-effects meta-analysis


class RandomEffectsMetaTests(StoredValueMixin):
    """Heterogeneity report and prediction interval."""

    def test_fx_06_pt_consensus_three_estimators(self) -> None:
        """FX-06-PT-CONSENSUS: tau^2 by DL, PM and REML, Q and the weighted mean."""
        dl = random_effects_meta(PT_X, PT_U, method="DL")
        pm = random_effects_meta(PT_X, PT_U, method="PM")
        reml = random_effects_meta(PT_X, PT_U, method="REML")
        self.assertStored(dl.tau2, "0.04568831717")
        self.assertStored(pm.tau2, "0.06190607542")
        self.assertStored(reml.tau2, "0.0612155")
        self.assertStored(dl.effect, "10.24341556")
        self.assertStored(pm.effect, "10.24617279")
        self.assertStored(dl.q, "57.58350369")
        self.assertStored(dl.fit.weighted_mean, "10.15581079")
        self.assertStored(dl.fit.birge_ratio, "3.393626488")

    def test_fx_06_pt_consensus_heterogeneity_and_prediction_interval(self) -> None:
        """FX-06-PT-CONSENSUS: ``I^2``, the Q p-value and the prediction interval.

        ``I^2 = (Q - 5) / Q``; ``u(mu)`` is rebuilt from the weights
        ``1 / (u^2 + tau^2)`` and the t quantile on four degrees of freedom
        is checked against its closed-form distribution function.
        """
        r = random_effects_meta(PT_X, PT_U, method="DL")
        self.assertRel(r.i2, (57.58350369 - 5.0) / 57.58350369, 1e-9)
        tau2 = 0.04568831717
        u_mu = 1.0 / math.sqrt(math.fsum(1.0 / (u * u + tau2) for u in PT_U))
        self.assertRel(r.standard_error, u_mu, 1e-8)
        t = StudentT(4).quantile(0.975)
        x2 = t * t / (1.0 + t * t / 4.0)
        cdf = 0.5 + 0.375 * (t / math.sqrt(1.0 + t * t / 4.0)) * (1.0 - x2 / 12.0)
        self.assertRel(cdf, 0.975, 1e-12)
        assert r.prediction_interval is not None
        half = t * math.sqrt(r.tau2 + u_mu**2)
        self.assertRel(r.prediction_interval[0], r.effect - half, 1e-8)
        self.assertRel(r.prediction_interval[1], r.effect + half, 1e-8)
        self.assertEqual(r.prediction_dof, 4)
        lo, hi = r.interval
        self.assertLess(r.prediction_interval[0], lo)
        self.assertGreater(r.prediction_interval[1], hi)
        self.assertLess(r.q_p_value, 1e-9)
        # for 5 degrees of freedom the upper tail of Q = 57.58 is below 1e-10
        self.assertRel(r.q_p_value, ChiSquare(5).sf(57.58350369), 1e-6)

    def test_fx_06_tn1900_e23_heterogeneity(self) -> None:
        """FX-06-TN1900-E23: DL consensus, tau, I^2 and the Knapp-Hartung interval."""
        r = random_effects_meta(E23_T, E23_U, method="DL")
        self.assertStored(r.effect, "4497.301")
        self.assertStored(r.tau, "9.687")
        self.assertStored(r.i2, "0.3531")
        self.assertStored(r.q, "18.55")
        self.assertStored(r.fit.u_kh, "4.851")
        self.assertEqual(r.k, 13)
        self.assertEqual(r.prediction_dof, 11)
        kh = r.knapp_hartung_interval
        t = StudentT(12).quantile(0.975)
        self.assertRel(kh[1] - r.effect, t * r.fit.u_kh, 1e-9)

    def test_homogeneous_case_has_zero_tau_and_recovers_the_weighted_mean(self) -> None:
        """Homogeneous synthetic results: tau^2 = 0 and the fixed-effect mean."""
        x = [10.00, 10.01, 9.99, 10.02]
        u = [0.1, 0.1, 0.1, 0.1]
        mean = statistics.fmean(x)
        for method in ("DL", "PM", "REML"):
            r = random_effects_meta(x, u, method=method)  # type: ignore[arg-type]
            self.assertEqual(r.tau2, 0.0, msg=method)
            self.assertRel(r.effect, mean, 1e-9)
            self.assertEqual(r.i2, 0.0)
            assert r.prediction_interval is not None
            half = StudentT(2).quantile(0.975) * 0.05
            self.assertRel(r.prediction_interval[1] - r.effect, half, 1e-7)

    def test_two_studies_have_no_prediction_interval(self) -> None:
        """With two results the report says so instead of inventing an interval."""
        r = random_effects_meta([1.0, 2.0], [0.1, 0.2])
        self.assertIsNone(r.prediction_interval)
        self.assertIsNone(r.prediction_dof)
        self.assertTrue(any("prediction" in n for n in r.notes))

    def test_matches_the_consensus_fit(self) -> None:
        """The wrapper adds nothing to the pooled value of the underlying fit."""
        fit = consensus_value(PT_X, PT_U, method="REML")
        r = random_effects_meta(PT_X, PT_U, method="REML")
        self.assertEqual(r.effect, fit.mu)
        self.assertEqual(r.tau2, fit.tau2)
        self.assertEqual(r.standard_error, fit.u_mu)

    def test_invalid_method_and_level(self) -> None:
        """Only DL, PM, ML and REML; the level must be a probability."""
        with self.assertRaises(ValueError):
            random_effects_meta(PT_X, PT_U, method="FE")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            random_effects_meta(PT_X, PT_U, level=1.5)


if __name__ == "__main__":
    unittest.main()
