"""Heterogeneity estimators, permutation tests and the boundary likelihood ratio.

The roadmap catalogue has no fixture for this package. The printed values are
those of the BCG example of the metafor paper, named VIECHTBAUER2010-BCG
(not in ``fixtures.json``); every other oracle is an independent route named
without the ``FX-`` prefix: closed forms for equal sampling variances, the
trace form of the unbiasedness of the moment estimators, brute-force
enumeration and maximization, and seeded simulation within the Monte Carlo
standard error. Printed values are compared to within half a unit of the
last printed digit.
"""

from __future__ import annotations

import itertools
import math
import random
import unittest

from uncertis.measurement import (
    boundary_lr_critical_value,
    boundary_lr_null_study,
    boundary_lr_p_value,
    consensus_value,
    consensus_with_reference_uncertainty,
    dark_uncertainty_fit,
    dark_uncertainty_lr_test,
    effective_uncertainties,
    heterogeneity_interval,
    line_dark_uncertainty_p_value,
    log_risk_ratio_effects,
    meta_regression,
    moderator_permutation_test,
    random_effects_log_likelihood,
    sign_permutation_test,
    tau2_boundary_lr,
    tau2_estimate,
    tau2_estimates,
    tau2_q_profile_interval,
)
from uncertis.stats.distributions import ChiSquare, Normal

Z975 = 1.959963984540054
TPOS = [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27]
TNEG = [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886]
CPOS = [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29]
CNEG = [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825]
ABLAT = [44.0, 55, 42, 52, 13, 44, 19, 13, 27, 42, 18, 33, 33]
YEAR = [1948.0, 1949, 1960, 1977, 1973, 1953, 1973, 1980, 1968, 1961, 1974, 1969, 1976]

# Section 3.4 of the paper, leave1out(res, transf = exp, digits = 3): estimate,
# zval, ci.lb, ci.ub, Q, tau2, I2, H2 of the model without trial 1, ..., 13.
LEAVE1OUT = [
    ("0.493", "-3.722", "0.340", "0.716", "151.583", "0.336", "93.226", "14.762"),
    ("0.520", "-3.620", "0.365", "0.741", "145.318", "0.293", "92.254", "12.910"),
    ("0.504", "-3.692", "0.350", "0.725", "150.197", "0.321", "92.935", "14.155"),
    ("0.533", "-3.558", "0.377", "0.754", "96.563", "0.263", "90.412", "10.430"),
    ("0.466", "-3.984", "0.320", "0.678", "151.320", "0.328", "92.763", "13.819"),
    ("0.491", "-3.550", "0.332", "0.727", "128.187", "0.360", "90.912", "11.003"),
    ("0.519", "-3.631", "0.365", "0.740", "145.830", "0.293", "92.278", "12.950"),
    ("0.452", "-4.418", "0.317", "0.643", "67.986", "0.273", "87.031", "7.711"),
    ("0.477", "-3.769", "0.324", "0.701", "152.205", "0.349", "93.213", "14.735"),
    ("0.520", "-3.544", "0.363", "0.747", "139.827", "0.299", "92.232", "12.874"),
    ("0.469", "-3.871", "0.319", "0.688", "151.466", "0.340", "91.811", "12.211"),
    ("0.468", "-4.173", "0.327", "0.668", "150.787", "0.308", "92.678", "13.658"),
    ("0.460", "-4.191", "0.319", "0.661", "149.788", "0.304", "92.344", "13.062"),
]


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal number as printed.

    Returns:
        ``0.5 * 10**(-decimals)``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


class StoredValueMixin(unittest.TestCase):
    """Assertion against a printed decimal."""

    def assertStored(self, actual: float, text: str, slack: float = 0.0) -> None:
        """Assert ``actual`` equals the decimal ``text`` to its last digit.

        Args:
            actual: Computed value.
            text: Printed value.
            slack: Extra absolute allowance, stated where used.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        tol = half_unit(text) + slack
        self.assertLessEqual(
            abs(actual - float(text)),
            tol,
            msg=f"{actual!r} differs from printed {text} by more than {tol}",
        )


def bcg() -> tuple[list[float], list[float]]:
    """Return the log relative risks and variances of the 13 BCG trials.

    Returns:
        ``(yi, vi)`` as computed from the 2x2 tables.

    References:
        [REF-VIECHTBAUER-2010]. No mathematical equation is evaluated.

    """
    y, v = log_risk_ratio_effects(TPOS, TNEG, CPOS, CNEG)
    return list(y), list(v)


def q_identity(y: list[float], v: list[float], tau2: float) -> float:
    """Return ``Q(tau^2)`` from the algebraic identity ``y'Wy - (1'Wy)^2 / 1'W1``.

    Args:
        y: Effects.
        v: Variances.
        tau2: Between-study variance.

    Returns:
        The generalized Q statistic by a route that never forms residuals.

    References:
        [EQ-MEAS-INT-030]. Independent recomputation for the tests.

    """
    w = [1.0 / (s + tau2) for s in v]
    return sum(a * b * b for a, b in zip(w, y, strict=True)) - sum(
        a * b for a, b in zip(w, y, strict=True)
    ) ** 2 / sum(w)


def loglik(y: list[float], v: list[float], tau2: float, restricted: bool) -> float:
    """Return the (restricted) log-likelihood with the mean at its optimum.

    Args:
        y: Effects.
        v: Variances.
        tau2: Between-study variance.
        restricted: Whether the restricted likelihood is meant.

    Returns:
        ``-(1/2)(sum log(v + t) + Q(t) (+ log sum w))`` up to a constant.

    References:
        [EQ-MEAS-INT-030]. Independent recomputation for the tests.

    """
    value = -0.5 * (sum(math.log(s + tau2) for s in v) + q_identity(y, v, tau2))
    if restricted:
        value -= 0.5 * math.log(sum(1.0 / (s + tau2) for s in v))
    return value


def golden_maximum(y: list[float], v: list[float], restricted: bool) -> float:
    """Return the maximizer of the log-likelihood over a fine grid and golden search.

    Args:
        y: Effects.
        v: Variances.
        restricted: Whether the restricted likelihood is meant.

    Returns:
        The maximizing ``tau^2`` on ``[0, 10 (max y - min y)^2]``.

    References:
        [EQ-MEAS-INT-030]. Independent brute force for the tests.

    """
    top = 10.0 * (max(y) - min(y)) ** 2
    grid = [top * i / 4000 for i in range(4001)]
    best = max(range(len(grid)), key=lambda i: loglik(y, v, grid[i], restricted))
    lo, hi = grid[max(best - 1, 0)], grid[min(best + 1, 4000)]
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(200):
        a = hi - phi * (hi - lo)
        b = lo + phi * (hi - lo)
        if loglik(y, v, a, restricted) < loglik(y, v, b, restricted):
            lo = a
        else:
            hi = b
    return 0.5 * (lo + hi)


class PrintedBcgTests(StoredValueMixin):
    """Printed values of the BCG example (VIECHTBAUER2010-BCG)."""

    def test_viechtbauer2010_bcg_reml_random_effects(self) -> None:
        """Section 3.4: REML model, ``tau^2``, ``I^2``, ``H^2``, ``Q``, mean."""
        y, v = bcg()
        e = tau2_estimate(y, v, method="REML")
        self.assertStored(e.tau2, "0.3132")
        assert e.tau2_se is not None
        self.assertStored(e.tau2_se, "0.1664")
        self.assertStored(e.tau, "0.5597")
        self.assertStored(100.0 * e.i2, "92.2214")
        self.assertStored(e.h2, "12.8558")
        self.assertStored(e.q, "152.2330", slack=1e-4)
        self.assertStored(e.mean, "-0.7145")
        self.assertStored(e.mean_se, "0.1798")
        self.assertStored(e.mean / e.mean_se, "-3.9744")
        self.assertStored(e.mean - Z975 * e.mean_se, "-1.0669")
        self.assertStored(e.mean + Z975 * e.mean_se, "-0.3622")
        self.assertLess(e.q_p_value, 1e-4)

    def test_viechtbauer2010_bcg_q_profile_interval(self) -> None:
        """Section 3.4, ``confint(res)``: intervals of ``tau^2``, ``tau`` and more."""
        y, v = bcg()
        h = heterogeneity_interval(y, v)
        self.assertStored(h.estimate.tau2, "0.3132")
        self.assertStored(h.interval.tau2_lower, "0.1197")
        self.assertStored(h.interval.tau2_upper, "1.1115")
        self.assertStored(h.interval.tau_lower, "0.3460")
        self.assertStored(h.interval.tau_upper, "1.0543")
        self.assertStored(100.0 * h.i2_upper, "97.6781")
        self.assertStored(h.h2_upper, "43.0677")
        # The printed lower limits of I^2 and H^2 (81.9177, 5.5303) imply a
        # lower tau^2 of 0.11970 against the exact root 0.119718 found here
        # (relative difference 1.5e-4, below the four printed decimals of
        # tau^2); they are compared with a stated allowance of 3e-3 and 1e-3.
        self.assertStored(100.0 * h.i2_lower, "81.9177", slack=3e-3)
        self.assertStored(h.h2_lower, "5.5303", slack=1e-3)
        self.assertEqual(h.interval.dof, 12)

    def test_q_profile_limits_solve_the_equation_independently(self) -> None:
        """The limits are roots of ``Q(t) = chi^2`` by an own bisection."""
        y, v = bcg()
        h = heterogeneity_interval(y, v)
        chi = ChiSquare(12)
        for limit, target in (
            (h.interval.tau2_lower, float(chi.quantile(0.975))),
            (h.interval.tau2_upper, float(chi.quantile(0.025))),
        ):
            lo, hi = 0.0, 50.0
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                if q_identity(y, v, mid) > target:
                    lo = mid
                else:
                    hi = mid
            self.assertAlmostEqual(limit, 0.5 * (lo + hi), delta=1e-9)

    def test_viechtbauer2010_bcg_leave_one_out(self) -> None:
        """Section 3.5, ``leave1out(res, transf = exp, digits = 3)``, 13 rows."""
        y, v = bcg()
        for i, row in enumerate(LEAVE1OUT):
            yy, vv = y[:i] + y[i + 1 :], v[:i] + v[i + 1 :]
            e = tau2_estimate(yy, vv, method="REML")
            got = (
                math.exp(e.mean),
                e.mean / e.mean_se,
                math.exp(e.mean - Z975 * e.mean_se),
                math.exp(e.mean + Z975 * e.mean_se),
                e.q,
                e.tau2,
                100.0 * e.i2,
                e.h2,
            )
            for value, text in zip(got, row, strict=True):
                self.assertStored(value, text)

    def test_viechtbauer2010_bcg_exact_sign_permutation(self) -> None:
        """Section 3.5: exact test of the mean, 8192 iterations, ``p = 0.0015``."""
        y, v = bcg()
        t = sign_permutation_test(y, v)
        self.assertTrue(t.exact)
        self.assertEqual(t.permutations, 8192)
        self.assertEqual(round(t.p_value * 8192), 12)
        self.assertStored(t.p_value, "0.0015")
        self.assertStored(t.statistic, "-3.9744")
        self.assertEqual(t.p_value, t.p_value_double_tail)

    def test_viechtbauer2010_bcg_moderator_permutation_is_near_printed(self) -> None:
        """Section 3.5: ``QM = 12.2043`` and ``p* = 0.0232`` (10000 random orders).

        The printed p-value is itself a Monte Carlo estimate; the seeded run
        here uses 600 orders and is compared with three combined standard
        errors.
        """
        y, v = bcg()
        t = moderator_permutation_test(y, v, [ABLAT, YEAR], iterations=600, seed=5)
        self.assertStored(t.statistic, "12.2043", slack=2.5e-4)
        printed = 0.0232
        se = math.sqrt(printed * (1 - printed) / 600 + printed * (1 - printed) / 10000)
        self.assertLessEqual(abs(t.p_value - printed), 3.0 * se)
        self.assertGreater(t.p_value, 0.0)


class EstimatorTests(StoredValueMixin):
    """The six estimators of ``tau^2`` against independent routes."""

    def setUp(self) -> None:
        """Make a small data set with unequal variances."""
        self.y = [0.30, -0.10, 0.55, 0.12, 0.80, -0.35, 0.41]
        self.v = [0.04, 0.09, 0.02, 0.06, 0.12, 0.05, 0.03]

    def test_hedges_formula_and_unbiasedness_by_trace(self) -> None:
        """HE is ``s_y^2 - mean(v)``; its expectation is ``tau^2`` by a trace."""
        k = len(self.y)
        ybar = sum(self.y) / k
        s2 = sum((a - ybar) ** 2 for a in self.y) / (k - 1)
        e = tau2_estimate(self.y, self.v, method="HE")
        self.assertAlmostEqual(e.tau2_unconstrained, s2 - sum(self.v) / k, delta=1e-12)
        # E[sum (y - ybar)^2] = tr((I - J/k) Sigma), Sigma = diag(v + tau^2).
        tau2 = 0.37
        sigma = [s + tau2 for s in self.v]
        trace = sum(
            ((1.0 if i == j else 0.0) - 1.0 / k) * (sigma[i] if i == j else 0.0)
            for i in range(k)
            for j in range(k)
        )
        self.assertAlmostEqual(trace / (k - 1) - sum(self.v) / k, tau2, delta=1e-12)

    def test_dersimonian_laird_formula_trace_and_other_code(self) -> None:
        """DL against its formula, the trace identity, and two other codes."""
        k = len(self.y)
        w = [1.0 / s for s in self.v]
        s1, s2 = sum(w), sum(a * a for a in w)
        q = q_identity(self.y, self.v, 0.0)
        raw = (q - (k - 1)) / (s1 - s2 / s1)
        e = tau2_estimate(self.y, self.v, method="DL")
        self.assertAlmostEqual(e.tau2_unconstrained, raw, delta=1e-12)
        # E[Q] = tr(P Sigma) with P = W - W 1 1' W / S: equals (k-1) + tau^2 tr(P).
        tau2 = 0.37
        sigma = [s + tau2 for s in self.v]
        tr_ps = sum((w[i] - w[i] * w[i] / s1) * sigma[i] for i in range(k))
        tr_p = s1 - s2 / s1
        self.assertAlmostEqual(tr_ps, (k - 1) + tau2 * tr_p, delta=1e-12)
        fit = meta_regression(self.y, self.v, method="DL")
        self.assertAlmostEqual(e.tau2, fit.tau2, delta=1e-12)
        cons = consensus_value(self.y, [math.sqrt(s) for s in self.v], method="DL")
        self.assertAlmostEqual(e.tau2, cons.tau2, delta=1e-12)
        self.assertAlmostEqual(e.mean, cons.mu, delta=1e-12)

    def test_sidik_jonkman_definition_and_equal_variance_closed_form(self) -> None:
        """SJ with the weights ``1 / (v / t0 + 1)`` and the equal-variance form."""
        k = len(self.y)
        ybar = sum(self.y) / k
        t0 = sum((a - ybar) ** 2 for a in self.y) / k
        wt = [1.0 / (s / t0 + 1.0) for s in self.v]
        mu = sum(a * b for a, b in zip(wt, self.y, strict=True)) / sum(wt)
        expect = sum(a * (b - mu) ** 2 for a, b in zip(wt, self.y, strict=True)) / (
            k - 1
        )
        e = tau2_estimate(self.y, self.v, method="SJ")
        self.assertAlmostEqual(e.tau2, expect, delta=1e-12)
        flat = [0.05] * k
        got = tau2_estimate(self.y, flat, method="SJ").tau2
        ss = sum((a - ybar) ** 2 for a in self.y)
        self.assertAlmostEqual(got, t0 / (t0 + 0.05) * ss / (k - 1), delta=1e-12)
        other = tau2_estimate(self.y, self.v, method="SJ", sj_start=0.5).tau2
        wt = [1.0 / (s / 0.5 + 1.0) for s in self.v]
        mu = sum(a * b for a, b in zip(wt, self.y, strict=True)) / sum(wt)
        again = sum(a * (b - mu) ** 2 for a, b in zip(wt, self.y, strict=True))
        self.assertAlmostEqual(other, again / (k - 1), delta=1e-12)

    def test_paule_mandel_solves_the_q_equation(self) -> None:
        """PM: ``Q(tau^2) = k - 1`` by the identity, and equal to the other code."""
        e = tau2_estimate(self.y, self.v, method="PM")
        self.assertGreater(e.tau2, 0.0)
        self.assertAlmostEqual(
            q_identity(self.y, self.v, e.tau2), len(self.y) - 1, delta=1e-9
        )
        cons = consensus_value(self.y, [math.sqrt(s) for s in self.v], method="PM")
        self.assertAlmostEqual(e.tau2, cons.tau2, delta=1e-10)

    def test_ml_and_reml_are_the_likelihood_maxima(self) -> None:
        """ML and REML against grid plus golden search and the other codes."""
        for method, restricted in (("ML", False), ("REML", True)):
            e = tau2_estimate(self.y, self.v, method=method)  # type: ignore[arg-type]
            best = golden_maximum(self.y, self.v, restricted)
            self.assertAlmostEqual(e.tau2, best, delta=1e-6)
            here = loglik(self.y, self.v, e.tau2, restricted)
            for step in (1e-4, -1e-4, 1e-2):
                self.assertGreater(
                    here, loglik(self.y, self.v, e.tau2 + step, restricted)
                )
            fit = meta_regression(self.y, self.v, method=method)  # type: ignore[arg-type]
            self.assertAlmostEqual(e.tau2, fit.tau2, delta=1e-8)
            assert e.tau2_se is not None and fit.tau2_se is not None
            self.assertAlmostEqual(e.tau2_se, fit.tau2_se, delta=1e-7)
            cons = consensus_value(
                self.y,
                [math.sqrt(s) for s in self.v],
                method=method,  # type: ignore[arg-type]
            )
            self.assertAlmostEqual(e.tau2, cons.tau2, delta=1e-6)

    def test_equal_variances_closed_forms(self) -> None:
        """With equal variances every estimator is a closed form of ``s^2``."""
        k = len(self.y)
        v0 = 0.04
        ybar = sum(self.y) / k
        ss = sum((a - ybar) ** 2 for a in self.y)
        flat = [v0] * k
        got = {m.method: m.tau2 for m in tau2_estimates(self.y, flat)}
        self.assertAlmostEqual(got["HE"], ss / (k - 1) - v0, delta=1e-12)
        self.assertAlmostEqual(got["DL"], ss / (k - 1) - v0, delta=1e-12)
        self.assertAlmostEqual(got["PM"], ss / (k - 1) - v0, delta=1e-10)
        self.assertAlmostEqual(got["REML"], ss / (k - 1) - v0, delta=1e-8)
        self.assertAlmostEqual(got["ML"], ss / k - v0, delta=1e-8)

    def test_log_likelihood_helper_matches_the_normal_density(self) -> None:
        """The profile log-likelihood is the sum of normal log densities."""
        tau2 = 0.2
        w = [1.0 / (s + tau2) for s in self.v]
        mu = sum(a * b for a, b in zip(w, self.y, strict=True)) / sum(w)
        direct = sum(
            -0.5 * math.log(2.0 * math.pi * (s + tau2))
            - (a - mu) ** 2 / (2.0 * (s + tau2))
            for a, s in zip(self.y, self.v, strict=True)
        )
        got = random_effects_log_likelihood(self.y, self.v, tau2)
        self.assertAlmostEqual(got, direct, delta=1e-12)
        diff = random_effects_log_likelihood(
            self.y, self.v, 0.3, restricted=True
        ) - random_effects_log_likelihood(self.y, self.v, 0.1, restricted=True)
        self.assertAlmostEqual(
            diff,
            loglik(self.y, self.v, 0.3, True) - loglik(self.y, self.v, 0.1, True),
            delta=1e-12,
        )

    def test_moment_estimators_are_unbiased_in_a_seeded_simulation(self) -> None:
        """HE and DL (untruncated) average ``tau^2`` within 3.5 MCSE."""
        rng = random.Random(20261203)
        tau2, reps = 0.3, 4000
        sums = {"HE": [], "DL": []}  # type: dict[str, list[float]]
        for _ in range(reps):
            y = [rng.gauss(0.2, math.sqrt(s + tau2)) for s in self.v]
            for m in sums:
                sums[m].append(
                    tau2_estimate(y, self.v, method=m).tau2_unconstrained  # type: ignore[arg-type]
                )
        for values in sums.values():
            mean = sum(values) / reps
            sd = math.sqrt(sum((a - mean) ** 2 for a in values) / (reps - 1))
            self.assertLessEqual(abs(mean - tau2), 3.5 * sd / math.sqrt(reps))

    def test_pm_equation_is_unbiased_at_the_truth(self) -> None:
        """``Q(tau^2)`` at the true value averages ``k - 1`` within 3.5 MCSE."""
        rng = random.Random(77)
        tau2, reps = 0.3, 4000
        qs = []
        for _ in range(reps):
            y = [rng.gauss(0.2, math.sqrt(s + tau2)) for s in self.v]
            qs.append(q_identity(y, self.v, tau2))
        mean = sum(qs) / reps
        self.assertLessEqual(
            abs(mean - (len(self.v) - 1)),
            3.5 * math.sqrt(2.0 * (len(self.v) - 1) / reps),
        )

    def test_homogeneous_data_truncate_at_zero_with_a_note(self) -> None:
        """Data tighter than their variances give zero and say so."""
        y = [0.10, 0.11, 0.09, 0.10, 0.105]
        v = [0.5, 0.4, 0.6, 0.5, 0.45]
        for e in tau2_estimates(y, v):
            if e.method == "SJ":
                # Positive by construction (the source says so); here tiny.
                self.assertGreater(e.tau2, 0.0)
                self.assertLess(e.tau2, 1e-7)
                continue
            self.assertEqual(e.tau2, 0.0)
            self.assertTrue(any("zero" in n for n in e.notes))
            self.assertEqual(e.i2, 0.0)
            self.assertEqual(e.h2, 1.0)
        he = tau2_estimate(y, v, method="HE")
        self.assertLess(he.tau2_unconstrained, 0.0)
        flat = tau2_estimate([1.0, 1.0, 1.0], [0.1, 0.2, 0.3], method="REML")
        self.assertEqual(flat.tau2, 0.0)

    def test_summary_fields_use_the_typical_variance(self) -> None:
        """``I^2 = t / (t + s^2)``, ``H^2 = (t + s^2) / s^2``, mean and its SE."""
        e = tau2_estimate(self.y, self.v, method="DL")
        w = [1.0 / s for s in self.v]
        s2 = (len(w) - 1) * sum(w) / (sum(w) ** 2 - sum(a * a for a in w))
        self.assertAlmostEqual(e.typical_variance, s2, delta=1e-12)
        self.assertAlmostEqual(e.i2, e.tau2 / (e.tau2 + s2), delta=1e-12)
        self.assertAlmostEqual(e.h2, (e.tau2 + s2) / s2, delta=1e-12)
        self.assertAlmostEqual(e.h2 * (1.0 - e.i2), 1.0, delta=1e-12)
        wt = [1.0 / (s + e.tau2) for s in self.v]
        self.assertAlmostEqual(e.mean_se, 1.0 / math.sqrt(sum(wt)), delta=1e-12)
        self.assertEqual(len(tau2_estimates(self.y, self.v)), 6)

    def test_input_validation(self) -> None:
        """Bad inputs raise ``ValueError`` with the reason."""
        with self.assertRaises(ValueError):
            tau2_estimate([1.0], [1.0])
        with self.assertRaises(ValueError):
            tau2_estimate([1.0, 2.0], [1.0])
        with self.assertRaises(ValueError):
            tau2_estimate([1.0, 2.0], [1.0, 0.0])
        with self.assertRaises(ValueError):
            tau2_estimate([1.0, 2.0], [1.0, 1.0], method="EB")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            tau2_estimate([1.0, 2.0], [1.0, 1.0], method="SJ", sj_start=-1.0)
        with self.assertRaises(ValueError):
            random_effects_log_likelihood([1.0, 2.0], [1.0, 1.0], -0.1)

    def test_interval_links_the_profile_to_the_model(self) -> None:
        """The interval is the Q-profile one; ``I^2`` and ``H^2`` are its images."""
        h = heterogeneity_interval(self.y, self.v, level=0.9, method="DL")
        ref = tau2_q_profile_interval(self.y, [math.sqrt(s) for s in self.v], level=0.9)
        self.assertEqual(h.interval, ref)
        s2 = h.typical_variance
        lo, hi = ref.tau2_lower, ref.tau2_upper
        self.assertAlmostEqual(h.i2_lower, lo / (lo + s2), delta=1e-12)
        self.assertAlmostEqual(h.i2_upper, hi / (hi + s2), delta=1e-12)
        self.assertAlmostEqual(h.h2_lower, 1.0 + lo / s2, delta=1e-12)
        self.assertAlmostEqual(h.h2_upper, 1.0 + hi / s2, delta=1e-12)
        self.assertEqual(h.estimate.method, "DL")


class PermutationTests(unittest.TestCase):
    """Permutation tests against brute force and seeded sampling."""

    def test_sign_test_equals_enumeration_with_another_code(self) -> None:
        """K = 6: all 64 sign vectors refitted with ``meta_regression``."""
        y = [0.9, 0.4, 0.7, -0.2, 0.5, 0.8]
        v = [0.05, 0.12, 0.08, 0.2, 0.1, 0.06]
        t = sign_permutation_test(y, v, method="REML")
        obs = meta_regression(y, v, method="REML").statistics[0]
        self.assertAlmostEqual(t.statistic, obs, delta=1e-8)
        extreme = 0
        for signs in itertools.product((1.0, -1.0), repeat=6):
            z = meta_regression(
                [s * a for s, a in zip(signs, y, strict=True)], v, method="REML"
            ).statistics[0]
            extreme += abs(z) >= abs(obs) * (1 - 1e-9)
        self.assertEqual(t.permutations, 64)
        self.assertAlmostEqual(t.p_value, extreme / 64, delta=1e-12)

    def test_sampled_sign_test_is_near_the_exact_one(self) -> None:
        """K = 10: 1500 seeded sign vectors within 3.5 MCSE of the exact share."""
        rng = random.Random(3)
        v = [0.04 + 0.01 * i for i in range(10)]
        y = [rng.gauss(0.3, math.sqrt(s + 0.05)) for s in v]
        exact = sign_permutation_test(y, v, method="DL")
        self.assertEqual(exact.permutations, 1024)
        sampled = sign_permutation_test(y, v, method="DL", iterations=1500, seed=9)
        self.assertFalse(sampled.exact)
        se = math.sqrt(exact.p_value * (1 - exact.p_value) / 1500)
        self.assertLessEqual(abs(sampled.p_value - exact.p_value), 3.5 * se + 1e-3)
        again = sign_permutation_test(y, v, method="DL", iterations=1500, seed=9)
        self.assertEqual(again, sampled)

    def test_exact_moderator_test_equals_own_enumeration(self) -> None:
        """K = 5, DL: all 120 orders with an own 2x2 weighted least squares."""
        y = [0.8, 0.5, 0.1, -0.1, -0.5]
        v = [0.05, 0.08, 0.04, 0.09, 0.06]
        x = [10.0, 20.0, 35.0, 40.0, 55.0]
        k = 5

        def qm_of(xs: list[float]) -> float:
            """Return ``QM`` of the slope with the DL ``tau^2`` for one order.

            Args:
                xs: Moderator values in the study order.

            Returns:
                The omnibus statistic of the slope.

            References:
                [EQ-MEAS-INT-021]. Independent recomputation for the tests.

            """

            def wls(w: list[float]) -> tuple[float, float, float, float, float]:
                """Return slope, its variance and ``(X'WX)^-1`` entries.

                Args:
                    w: Weights.

                Returns:
                    ``(slope, var(slope), a00, a01, a11)``.

                References:
                    [EQ-MEAS-INT-021]. Independent recomputation.

                """
                s0 = sum(w)
                s1 = sum(a * b for a, b in zip(w, xs, strict=True))
                s2 = sum(a * b * b for a, b in zip(w, xs, strict=True))
                t0 = sum(a * b for a, b in zip(w, y, strict=True))
                t1 = sum(a * b * c for a, b, c in zip(w, xs, y, strict=True))
                det = s0 * s2 - s1 * s1
                a00, a01, a11 = s2 / det, -s1 / det, s0 / det
                return a01 * t0 + a11 * t1, a11, a00, a01, a11

            w0 = [1.0 / s for s in v]
            slope0, _, a00, a01, a11 = wls(w0)
            icpt0 = a00 * sum(a * b for a, b in zip(w0, y, strict=True)) + a01 * sum(
                a * b * c for a, b, c in zip(w0, xs, y, strict=True)
            )
            qe = sum(
                a * (c - icpt0 - slope0 * b) ** 2
                for a, b, c in zip(w0, xs, y, strict=True)
            )
            m2 = [
                [
                    sum(a * a for a in w0),
                    sum(a * a * b for a, b in zip(w0, xs, strict=True)),
                ],
                [0.0, sum(a * a * b * b for a, b in zip(w0, xs, strict=True))],
            ]
            m2[1][0] = m2[0][1]
            tr_p = sum(w0) - (a00 * m2[0][0] + 2 * a01 * m2[0][1] + a11 * m2[1][1])
            tau2 = max(0.0, (qe - (k - 2)) / tr_p)
            slope, var, *_ = wls([1.0 / (s + tau2) for s in v])
            return slope * slope / var

        observed = qm_of(x)
        count = 0
        for order in itertools.permutations(range(k)):
            count += qm_of([x[i] for i in order]) >= observed * (1 - 1e-9)
        t = moderator_permutation_test(y, v, [x], method="DL", tested=[1])
        self.assertEqual(t.permutations, 120)
        self.assertTrue(t.exact)
        self.assertAlmostEqual(t.statistic, observed, delta=1e-9 * observed)
        self.assertAlmostEqual(t.p_value, count / 120, delta=1e-12)
        self.assertIsNotNone(t.p_value_double_tail)

    def test_sampled_moderator_test_is_near_the_exact_one(self) -> None:
        """K = 6 (720 orders): 500 seeded orders within 3.5 MCSE."""
        y = [0.9, 0.5, 0.45, 0.1, -0.2, -0.4]
        v = [0.05, 0.08, 0.04, 0.09, 0.06, 0.07]
        x = [11.0, 18.0, 35.0, 41.0, 47.0, 58.0]
        exact = moderator_permutation_test(y, v, [x], method="DL")
        self.assertEqual(exact.permutations, 720)
        sampled = moderator_permutation_test(
            y, v, [x], method="DL", iterations=500, seed=2
        )
        se = math.sqrt(exact.p_value * (1 - exact.p_value) / 500)
        self.assertLessEqual(abs(sampled.p_value - exact.p_value), 3.5 * se + 2e-3)
        self.assertEqual(sampled.permutations, 501)

    def test_refusals(self) -> None:
        """The exact tests refuse large enumerations and bad arguments."""
        y = [0.1 * i for i in range(20)]
        v = [0.1] * 20
        with self.assertRaises(ValueError):
            sign_permutation_test(y, v)
        with self.assertRaises(ValueError):
            moderator_permutation_test(y[:9], v[:9], [y[:9]])
        with self.assertRaises(ValueError):
            sign_permutation_test(y, v, iterations=0)
        with self.assertRaises(ValueError):
            moderator_permutation_test(y[:5], v[:5], [])
        with self.assertRaises(ValueError):
            moderator_permutation_test(y[:5], v[:5], [[1.0, 2.0]])


def equal_u_level(dof: int, critical: float) -> tuple[float, float]:
    """Return the exact null level and zero share of the equal-variance statistic.

    For equal stated uncertainties and a restricted likelihood the statistic
    is ``dof (r - 1 - log r)`` for ``r = chi^2_dof / dof > 1`` and zero
    otherwise.

    Args:
        dof: Degrees of freedom of the residual sum of squares.
        critical: Critical value of the statistic.

    Returns:
        ``(P(LR >= critical), P(LR = 0))``.

    References:
        [EQ-MEAS-CAL-040]. Independent exact calculation for the tests.

    """
    lo, hi = 1.0, 60.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if dof * (mid - 1.0 - math.log(mid)) < critical:
            lo = mid
        else:
            hi = mid
    law = ChiSquare(dof)
    return float(law.sf(dof * 0.5 * (lo + hi))), float(law.cdf(dof))


class BoundaryLawTests(unittest.TestCase):
    """The reference law of the boundary likelihood ratio."""

    def test_law_is_the_half_normal_square(self) -> None:
        """``P(LR >= t) = P(max(Z, 0)^2 >= t) = 1 - Phi(sqrt t)`` for ``t > 0``."""
        normal = Normal(0.0, 1.0)
        for t in (0.01, 0.5, 1.0, 2.7055434540954137, 6.63, 12.0):
            self.assertAlmostEqual(
                boundary_lr_p_value(t), float(normal.sf(math.sqrt(t))), delta=1e-13
            )
            self.assertAlmostEqual(
                boundary_lr_p_value(t), 0.5 * float(ChiSquare(1).sf(t)), delta=1e-14
            )
        self.assertEqual(boundary_lr_p_value(0.0), 1.0)
        self.assertEqual(boundary_lr_p_value(-1e-12), 1.0)

    def test_critical_values(self) -> None:
        """The 5 % value is the 90 % quantile of chi-square(1), 2.7055."""
        c = boundary_lr_critical_value(0.05)
        self.assertAlmostEqual(c, 2.705543454095404, delta=1e-9)
        self.assertAlmostEqual(boundary_lr_p_value(c), 0.05, delta=1e-12)
        self.assertAlmostEqual(
            boundary_lr_critical_value(0.025),
            float(ChiSquare(1).quantile(0.95)),
            delta=1e-12,
        )
        self.assertLess(c, float(ChiSquare(1).quantile(0.95)))
        for bad in (0.0, 0.5, 0.7, -0.1):
            with self.assertRaises(ValueError):
                boundary_lr_critical_value(bad)

    def test_exact_equal_variance_null_converges_to_the_mixture(self) -> None:
        """Exact levels 0.0419 (30 labs) to 0.04952 (10000); zero share to 1/2."""
        crit = boundary_lr_critical_value(0.05)
        levels = [equal_u_level(k - 1, crit) for k in (10, 30, 100, 1000, 10000)]
        shares = [a for a, _ in levels]
        zeros = [b for _, b in levels]
        self.assertTrue(all(a < b for a, b in zip(shares, shares[1:], strict=False)))
        self.assertAlmostEqual(shares[1], 0.04187, delta=5e-5)
        self.assertAlmostEqual(shares[-1], 0.05, delta=1e-3)
        self.assertAlmostEqual(zeros[-1], 0.5, delta=3e-3)
        self.assertTrue(all(a > b for a, b in zip(zeros, zeros[1:], strict=False)))

    def test_statistic_equals_the_equal_variance_closed_forms(self) -> None:
        """Restricted ``(k-1)(r-1-log r)``, ordinary ``k (r'-1-log r')``."""
        x = [0.9, -0.4, 1.3, 0.2, -1.1, 0.7, 1.9, -0.3]
        k, u = len(x), 0.6
        xbar = sum(x) / k
        ss = sum((a - xbar) ** 2 for a in x)
        r = ss / ((k - 1) * u * u)
        rr = ss / (k * u * u)
        self.assertGreater(r, 1.0)
        res = dark_uncertainty_lr_test(x, [u] * k)
        self.assertTrue(res.restricted)
        self.assertAlmostEqual(
            res.statistic, (k - 1) * (r - 1 - math.log(r)), delta=1e-9
        )
        ml = dark_uncertainty_lr_test(x, [u] * k, restricted=False)
        self.assertAlmostEqual(ml.statistic, k * (rr - 1 - math.log(rr)), delta=1e-9)
        self.assertAlmostEqual(res.tau2, ss / (k - 1) - u * u, delta=1e-8)
        self.assertAlmostEqual(ml.tau2, ss / k - u * u, delta=1e-8)
        self.assertAlmostEqual(
            res.p_value, boundary_lr_p_value(res.statistic), delta=1e-15
        )
        self.assertAlmostEqual(res.p_value_chi2_1, 2.0 * res.p_value, delta=1e-14)
        self.assertEqual(res.reject, res.statistic >= res.critical_value)
        self.assertEqual(res.k, k)

    def test_statistic_is_a_gain_in_log_likelihood_by_brute_force(self) -> None:
        """Unequal uncertainties: ``LR = 2 (max l - l(0))`` on a fine grid."""
        x = [10.2, 9.1, 11.4, 10.0, 12.3, 8.7, 10.9]
        u = [0.3, 0.5, 0.4, 0.6, 0.45, 0.35, 0.5]
        v = [a * a for a in u]
        for restricted in (True, False):
            res = dark_uncertainty_lr_test(x, u, restricted=restricted)
            top = 10.0 * (max(x) - min(x)) ** 2
            best = max(loglik(x, v, top * i / 20000, restricted) for i in range(20001))
            lr = 2.0 * (best - loglik(x, v, 0.0, restricted))
            self.assertAlmostEqual(res.statistic, lr, delta=2e-5)
            self.assertGreaterEqual(res.statistic, lr - 1e-12)

    def test_model_level_statistic_equals_the_consensus_test(self) -> None:
        """``tau2_boundary_lr`` on variances is the statistic of the dark test."""
        x = [10.2, 9.1, 11.4, 10.0, 12.3, 8.7, 10.9]
        u = [0.3, 0.5, 0.4, 0.6, 0.45, 0.35, 0.5]
        for restricted in (True, False):
            lr, tau2 = tau2_boundary_lr(x, [a * a for a in u], restricted=restricted)
            res = dark_uncertainty_lr_test(x, u, restricted=restricted)
            self.assertEqual(lr, res.statistic)
            self.assertEqual(tau2, res.tau2)
            self.assertGreater(lr, 0.0)

    def test_agreement_with_the_consensus_ml_estimate(self) -> None:
        """The ML dark variance equals the one of ``consensus_value``."""
        x = [10.2, 9.1, 11.4, 10.0, 12.3, 8.7, 10.9]
        u = [0.3, 0.5, 0.4, 0.6, 0.45, 0.35, 0.5]
        res = dark_uncertainty_lr_test(x, u, restricted=False)
        cons = consensus_value(x, u, method="ML")
        self.assertAlmostEqual(res.tau2, cons.tau2, delta=1e-6)
        self.assertAlmostEqual(res.mean, cons.mu, delta=1e-7)

    def test_homogeneous_results_do_not_reject(self) -> None:
        """Results inside their uncertainties give ``LR = 0``, ``p = 1``."""
        res = dark_uncertainty_lr_test(
            [10.0, 10.1, 9.95, 10.05, 10.02], [0.5, 0.6, 0.5, 0.4, 0.5]
        )
        self.assertEqual(res.statistic, 0.0)
        self.assertEqual(res.p_value, 1.0)
        self.assertTrue(res.at_boundary)
        self.assertFalse(res.reject)
        self.assertTrue(any("zero" in n for n in res.notes))
        self.assertTrue(any("ten" in n for n in res.notes))

    def test_null_simulation_matches_the_nominal_level(self) -> None:
        """100 labs, 800 seeded replications: share above ``c`` within 3 MCSE of 0.05.

        The share is also compared with the exact equal-variance level at the
        same size (0.0454); the ordinary chi-square value is exceeded far less.
        """
        u = [0.5 + (i % 7) * 0.15 for i in range(100)]
        study = boundary_lr_null_study(u, replications=800, seed=11)
        self.assertAlmostEqual(study.critical_value, 2.705543454, delta=1e-8)
        self.assertLessEqual(abs(study.share_above - 0.05), 3.0 * study.share_above_se)
        exact, zero = equal_u_level(99, study.critical_value)
        self.assertAlmostEqual(exact, 0.0454, delta=1e-4)
        self.assertLessEqual(abs(study.share_above - exact), 3.0 * study.share_above_se)
        self.assertLessEqual(abs(study.share_zero - zero), 4.0 * study.share_zero_se)
        self.assertLess(study.share_above_chi2_1, 0.5 * study.share_above + 0.01)
        again = boundary_lr_null_study(u, replications=800, seed=11)
        self.assertEqual(study, again)

    def test_null_study_refusals(self) -> None:
        """Too few laboratories or replications are refused."""
        with self.assertRaises(ValueError):
            boundary_lr_null_study([0.5], replications=200)
        with self.assertRaises(ValueError):
            boundary_lr_null_study([0.5, 0.6], replications=10)

    def test_line_statistic_equals_the_equal_variance_closed_form(self) -> None:
        """The REML ``lr_statistic`` of a line is ``(n-2)(r - 1 - log r)``."""
        x = [float(i) for i in range(12)]
        rng = random.Random(4)
        z = [2.0 * a + 1.0 + rng.gauss(0.0, 0.9) for a in x]
        u = 0.5
        fit = dark_uncertainty_fit(x, z, u, method="reml")
        n = len(x)
        xb, zb = sum(x) / n, sum(z) / n
        sxx = sum((a - xb) ** 2 for a in x)
        slope = sum((a - xb) * (b - zb) for a, b in zip(x, z, strict=True)) / sxx
        rss = sum((b - zb - slope * (a - xb)) ** 2 for a, b in zip(x, z, strict=True))
        r = rss / ((n - 2) * u * u)
        self.assertGreater(r, 1.0)
        self.assertAlmostEqual(
            fit.lr_statistic, (n - 2) * (r - 1 - math.log(r)), delta=1e-6
        )
        self.assertAlmostEqual(
            line_dark_uncertainty_p_value(fit),
            0.5 * float(ChiSquare(1).sf(fit.lr_statistic)),
            delta=1e-14,
        )

    def test_line_null_simulation_matches_the_exact_finite_size_level(self) -> None:
        """24 points, 250 seeded lines: share above ``c`` near the exact level."""
        rng = random.Random(17)
        x = [float(i) for i in range(24)]
        crit = boundary_lr_critical_value(0.05)
        reps, above = 250, 0
        for _ in range(reps):
            z = [0.5 * a + 2.0 + rng.gauss(0.0, 0.4) for a in x]
            fit = dark_uncertainty_fit(x, z, 0.4, method="reml")
            above += line_dark_uncertainty_p_value(fit) <= 0.05
            self.assertEqual(
                fit.lr_statistic >= crit,
                line_dark_uncertainty_p_value(fit) <= 0.05 + 1e-12,
            )
        exact, _ = equal_u_level(22, crit)
        se = math.sqrt(exact * (1 - exact) / reps)
        self.assertLessEqual(abs(above / reps - exact), 3.0 * se)


class ReferenceUncertaintyTests(unittest.TestCase):
    """Dark uncertainty with uncertain reference values."""

    def setUp(self) -> None:
        """Make results with unequal stated uncertainties."""
        self.x = [10.2, 9.1, 11.4, 10.0, 12.3, 8.7, 10.9]
        self.u = [0.3, 0.5, 0.4, 0.6, 0.45, 0.35, 0.5]

    def test_zero_reference_uncertainty_is_the_existing_path(self) -> None:
        """Every field of the consensus fit equals the existing one, all methods."""
        for method in ("DL", "PM", "ML", "REML", "FE"):
            ours = consensus_with_reference_uncertainty(
                self.x,
                self.u,
                0.0,
                method=method,  # type: ignore[arg-type]
            )
            theirs = consensus_value(self.x, self.u, method=method)  # type: ignore[arg-type]
            self.assertEqual(ours, theirs)
            per_lab = consensus_with_reference_uncertainty(
                self.x,
                self.u,
                [0.0] * 7,
                method=method,  # type: ignore[arg-type]
            )
            self.assertEqual(per_lab, theirs)
        self.assertEqual(effective_uncertainties(self.u), tuple(self.u))
        a = dark_uncertainty_lr_test(self.x, self.u)
        b = dark_uncertainty_lr_test(self.x, self.u, reference_uncertainty=0.0)
        self.assertEqual(a, b)

    def test_reference_uncertainty_is_added_to_each_variance(self) -> None:
        """``u_eff^2 = u^2 + r^2`` for a common and for per-laboratory ``r``."""
        eff = effective_uncertainties(self.u, 0.2)
        for e, u in zip(eff, self.u, strict=True):
            self.assertAlmostEqual(e * e, u * u + 0.04, delta=1e-14)
        rs = [0.1, 0.0, 0.3, 0.2, 0.0, 0.5, 0.1]
        eff = effective_uncertainties(self.u, rs)
        for e, u, r in zip(eff, self.u, rs, strict=True):
            self.assertAlmostEqual(e * e, u * u + r * r, delta=1e-14)
        fit = consensus_with_reference_uncertainty(self.x, self.u, rs, method="DL")
        self.assertEqual(fit.u, eff)

    def test_equal_variance_dark_variance_falls_by_the_reference_variance(self) -> None:
        """Equal ``u`` and ``r``: the untruncated DL estimate drops by ``r^2``."""
        k, u, r = len(self.x), 0.4, 0.3
        base = consensus_with_reference_uncertainty(self.x, [u] * k, 0.0, method="DL")
        more = consensus_with_reference_uncertainty(self.x, [u] * k, r, method="DL")
        self.assertAlmostEqual(
            more.tau2_unconstrained, base.tau2_unconstrained - r * r, delta=1e-12
        )
        taus = [
            consensus_with_reference_uncertainty(self.x, self.u, r, method="REML").tau2
            for r in (0.0, 0.2, 0.4, 0.8)
        ]
        self.assertTrue(all(a >= b for a, b in zip(taus, taus[1:], strict=False)))
        self.assertGreater(taus[0], taus[-1])

    def test_test_statistic_uses_the_effective_variances(self) -> None:
        """The test with ``r`` equals the test with ``u_eff`` and no reference."""
        rs = [0.1, 0.2, 0.3, 0.2, 0.1, 0.5, 0.1]
        a = dark_uncertainty_lr_test(self.x, self.u, reference_uncertainty=rs)
        b = dark_uncertainty_lr_test(self.x, effective_uncertainties(self.u, rs))
        self.assertEqual(a.statistic, b.statistic)
        self.assertEqual(a.tau2, b.tau2)
        self.assertEqual(a.effective_u, effective_uncertainties(self.u, rs))
        none = dark_uncertainty_lr_test(self.x, self.u)
        self.assertLessEqual(a.statistic, none.statistic)

    def test_simulation_the_effective_variance_removes_the_bias(self) -> None:
        """Seeded: DL averages ``tau^2`` with the references, ``+ r^2`` without."""
        rng = random.Random(31)
        k, u, r, tau2, reps = 12, 0.4, 0.3, 0.2, 3000
        with_ref, without = [], []
        for _ in range(reps):
            x = [rng.gauss(0.0, math.sqrt(u * u + r * r + tau2)) for _ in range(k)]
            with_ref.append(
                consensus_with_reference_uncertainty(
                    x, [u] * k, r, method="DL"
                ).tau2_unconstrained
            )
            without.append(consensus_value(x, [u] * k, method="DL").tau2_unconstrained)
        for values, target in ((with_ref, tau2), (without, tau2 + r * r)):
            mean = sum(values) / reps
            sd = math.sqrt(sum((a - mean) ** 2 for a in values) / (reps - 1))
            self.assertLessEqual(abs(mean - target), 3.5 * sd / math.sqrt(reps))
        mean_without = sum(without) / reps
        sd = math.sqrt(sum((a - mean_without) ** 2 for a in without) / (reps - 1))
        self.assertGreater(abs(mean_without - tau2), 10.0 * sd / math.sqrt(reps))

    def test_validation(self) -> None:
        """Negative or mismatched reference uncertainties are refused."""
        with self.assertRaises(ValueError):
            effective_uncertainties(self.u, -0.1)
        with self.assertRaises(ValueError):
            effective_uncertainties(self.u, [0.1, 0.2])
        with self.assertRaises(ValueError):
            effective_uncertainties([0.3, 0.0], 0.1)
        with self.assertRaises(ValueError):
            dark_uncertainty_lr_test([1.0], [0.1])
        with self.assertRaises(ValueError):
            dark_uncertainty_lr_test([1.0, 2.0], [0.1])
        with self.assertRaises(ValueError):
            dark_uncertainty_lr_test([1.0, 2.0], [0.1, 0.1], level=0.6)


if __name__ == "__main__":
    unittest.main()
