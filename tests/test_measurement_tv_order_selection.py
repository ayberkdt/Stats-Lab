"""Tests for total-variation reconstruction and ARX/ARMAX order selection.

No roadmap fixture prints values for these methods, so every expected number
comes from an independent computation made in this file without the code under
test: exhaustive enumeration of sign patterns in exact rational arithmetic for
very small total-variation problems, the subgradient (KKT) conditions, a
closed form for noiseless piecewise-constant data checked against that
enumeration, an exact rational normal-equation solve and an independent
innovation recursion for the criterion values, and, for the selection rates,
seeded simulation compared with the asymptotic overfit probability
``erfc(sqrt(c / 2))`` of a one-parameter likelihood-ratio step within a few
Monte Carlo standard errors. Monte Carlo is never an expected value.

References:
    [EQ-MEAS-SIG-070], [EQ-MEAS-SIG-071], [EQ-MEAS-SIG-072],
    [EQ-MEAS-SIG-073], [EQ-MEAS-SIG-074].

"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from fractions import Fraction

from probstat.inverse import total_variation_regularized_least_squares
from probstat.measurement import (
    armax_fit,
    arx_fit,
    order_criteria,
    select_armax_order,
    select_arx_order,
    tikhonov_deconvolution,
    tv_certificate,
    tv_objective,
    tv_piecewise_constant_solution,
    tv_reconstruction,
)

Frac = Fraction


def toeplitz(h: tuple[float, ...], n: int) -> list[list[float]]:
    """Return the causal convolution matrix built here, not by the library.

    Args:
        h: Impulse response.
        n: Record length.

    Returns:
        ``H[i][j] = h[i - j]``.

    References:
        [EQ-MEAS-SIG-070].

    """
    return [
        [h[i - j] if 0 <= i - j < len(h) else 0.0 for j in range(n)] for i in range(n)
    ]


def solve_exact(a: list[list[Frac]], b: list[Frac]) -> list[Frac]:
    """Solve ``A x = b`` by Gauss-Jordan elimination in rational arithmetic.

    Args:
        a: Square matrix of fractions.
        b: Right-hand side.

    Returns:
        The exact solution.

    References:
        [EQ-MEAS-SIG-070].

    """
    n = len(a)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = next(r for r in range(col, n) if m[r][col] != 0)
        m[col], m[piv] = m[piv], m[col]
        scale = m[col][col]
        m[col] = [v / scale for v in m[col]]
        for r in range(n):
            if r != col and m[r][col] != 0:
                f = m[r][col]
                m[r] = [v - f * w for v, w in zip(m[r], m[col], strict=True)]
    return [m[i][n] for i in range(n)]


def exact_tv(y: list[Frac], lam: Frac, h: list[list[Frac]]) -> tuple[list[Frac], Frac]:
    """Return the exact minimizer of the total-variation problem by enumeration.

    For each of the ``3^(N-1)`` sign patterns of the differences the candidate
    that is stationary on the pattern (segment levels of a smooth problem) is
    computed exactly and the objective of every candidate, which is always a
    feasible point, is evaluated with the true ``l1`` penalty; the smallest
    value is the global optimum because the pattern of the minimizer is among
    them.

    Args:
        y: Data.
        lam: Weight.
        h: Operator.

    Returns:
        ``(x, objective)``.

    References:
        [EQ-MEAS-SIG-070].

    """
    n = len(h[0])
    gram = [
        [sum((h[r][i] * h[r][j] for r in range(len(h))), Frac(0)) for j in range(n)]
        for i in range(n)
    ]
    hty = [sum((h[r][i] * y[r] for r in range(len(h))), Frac(0)) for i in range(n)]
    best: tuple[list[Frac], Frac] | None = None
    for signs in itertools.product((-1, 0, 1), repeat=n - 1):
        groups: list[list[int]] = [[0]]
        for i, s in enumerate(signs):
            if s != 0:
                groups.append([])
            groups[-1].append(i + 1)
        pull = [
            Frac((signs[j - 1] if j >= 1 else 0) - (signs[j] if j <= n - 2 else 0))
            for j in range(n)
        ]
        a = [
            [sum((gram[i][j] for i in ga for j in gb), Frac(0)) for gb in groups]
            for ga in groups
        ]
        rhs = [sum((hty[i] - lam * pull[i] for i in ga), Frac(0)) for ga in groups]
        try:
            levels = solve_exact(a, rhs)
        except StopIteration:
            continue
        x = [Frac(0)] * n
        for ga, level in zip(groups, levels, strict=True):
            for i in ga:
                x[i] = level
        resid = [
            y[r] - sum((h[r][j] * x[j] for j in range(n)), Frac(0))
            for r in range(len(h))
        ]
        obj = sum((v * v for v in resid), Frac(0)) / 2 + lam * sum(
            (abs(x[i + 1] - x[i]) for i in range(n - 1)), Frac(0)
        )
        if best is None or obj < best[1]:
            best = (x, obj)
    assert best is not None
    return best


def to_frac(values: list[float]) -> list[Frac]:
    """Return exact fractions of float values.

    Args:
        values: Floats.

    Returns:
        The same numbers as exact rationals.

    References:
        [EQ-MEAS-SIG-070].

    """
    return [Frac(v) for v in values]


class TvReconstructionTests(unittest.TestCase):
    """Total-variation reconstruction against exact and analytic references."""

    def test_exact_enumeration_denoising(self) -> None:
        """The solution equals the exhaustive rational optimum (H = I, N = 6)."""
        y = [Frac(s) for s in ("0.3", "0.1", "1.4", "1.1", "-0.2", "-0.5")]
        ident = [[Frac(int(i == j)) for j in range(6)] for i in range(6)]
        for lam in (Frac(1, 5), Frac(1, 2), Frac(1), Frac(3, 2)):
            xe, obj = exact_tv(y, lam, ident)
            fit = tv_reconstruction([float(v) for v in y], float(lam))
            err = max(abs(a - float(b)) for a, b in zip(fit.x, xe, strict=True))
            self.assertLess(err, 1e-12, msg=f"lam={lam}")
            self.assertLess(abs(fit.objective - float(obj)), 1e-12)
            self.assertTrue(fit.certificate.satisfied(1e-10))

    def test_exact_enumeration_deconvolution(self) -> None:
        """The same for a causal operator h = (1, 1/2) with N = 5."""
        h = (1.0, 0.5)
        hm = toeplitz(h, 5)
        y = [Frac(s) for s in ("0.2", "0.9", "1.1", "0.3", "-0.4")]
        for lam in (Frac(1, 10), Frac(3, 10), Frac(1, 1)):
            xe, obj = exact_tv(y, lam, [[Frac(v) for v in r] for r in hm])
            fit = tv_reconstruction(
                [float(v) for v in y], float(lam), impulse_response=h
            )
            err = max(abs(a - float(b)) for a, b in zip(fit.x, xe, strict=True))
            self.assertLess(err, 1e-12, msg=f"lam={lam}")
            self.assertLess(abs(fit.objective - float(obj)), 1e-12)

    def test_certificate_of_admm_without_polish(self) -> None:
        """The raw iteration meets the subgradient conditions to 1e-8."""
        rng = random.Random(7)
        x = [0.0] * 15 + [2.0] * 20 + [0.5] * 15
        y = [v + rng.gauss(0.0, 0.25) for v in x]
        raw = tv_reconstruction(y, 1.5, polish=False, tolerance=1e-12)
        self.assertFalse(raw.polished)
        self.assertLess(raw.certificate.max_violation, 1e-8)
        polished = tv_reconstruction(y, 1.5, tolerance=1e-12)
        self.assertLess(polished.certificate.max_violation, 1e-12)
        self.assertLessEqual(polished.objective, raw.objective + 1e-12)
        for a, b in zip(raw.x, polished.x, strict=True):
            self.assertLess(abs(a - b), 1e-7)

    def test_certificate_detects_a_wrong_point(self) -> None:
        """Moving one segment or one level breaks the certificate visibly."""
        rng = random.Random(8)
        y = [v + rng.gauss(0.0, 0.2) for v in [0.0] * 12 + [1.5] * 12]
        fit = tv_reconstruction(y, 1.0)
        self.assertLess(fit.certificate.max_violation, 1e-12)
        moved = list(fit.x)
        for i in range(12, 24):
            moved[i] += 0.05
        bad = tv_certificate(moved, y, 1.0)
        self.assertGreater(bad.max_violation, 0.05)
        worse = tv_objective(moved, y, 1.0)
        self.assertGreater(worse, fit.objective)

    def test_certificate_formula_by_hand(self) -> None:
        """N = 3, H = I: w is the negative cumulative sum of (y - x) / lambda."""
        y = [0.0, 1.0, 3.0]
        x = [0.0, 1.0, 3.0]
        cert = tv_certificate(x, y, 0.5)
        self.assertEqual(cert.dual, (0.0, 0.0))
        self.assertEqual(cert.stationarity, 0.0)
        x2 = [0.5, 1.0, 2.5]
        cert2 = tv_certificate(x2, y, 0.5)
        # g = y - x = (-0.5, 0, 0.5); w_1 = 0.5 / 0.5, w_2 = 1, total 0.
        self.assertAlmostEqual(cert2.dual[0], 1.0, places=15)
        self.assertAlmostEqual(cert2.dual[1], 1.0, places=15)
        self.assertAlmostEqual(cert2.stationarity, 0.0, places=15)
        self.assertAlmostEqual(cert2.sign_violation, 0.0, places=15)

    def test_noiseless_piecewise_constant_closed_form(self) -> None:
        """Noiseless data: x equals the closed form, the jumps are recovered."""
        y = [0.0] * 6 + [2.0] * 5 + [-1.0] * 4 + [0.5] * 5
        for lam in (0.01, 0.05, 0.2):
            fit = tv_reconstruction(y, lam)
            closed = tv_piecewise_constant_solution(y, lam)
            for a, b in zip(fit.x, closed, strict=True):
                self.assertLess(abs(a - b), 1e-12)
            self.assertEqual(fit.jumps, (5, 10, 14))
            self.assertLess(fit.certificate.max_violation, 1e-12)
        # level shift of the first segment by hand: lambda * (+1) / 6 inward.
        self.assertAlmostEqual(
            tv_piecewise_constant_solution(y, 0.06)[0], 0.01, places=14
        )

    def test_closed_form_matches_exact_enumeration(self) -> None:
        """The closed form of the noiseless case equals the rational optimum."""
        y = [Frac(v) for v in (0, 0, 3, 3, 3, 1)]
        ident = [[Frac(int(i == j)) for j in range(6)] for i in range(6)]
        lam = Frac(1, 4)
        xe, _ = exact_tv(y, lam, ident)
        closed = tv_piecewise_constant_solution([float(v) for v in y], float(lam))
        for a, b in zip(closed, xe, strict=True):
            self.assertLess(abs(a - float(b)), 1e-15)

    def test_closed_form_refuses_a_vanishing_jump(self) -> None:
        """A weight that would remove a jump is refused, not extrapolated."""
        with self.assertRaises(ValueError):
            tv_piecewise_constant_solution([0.0, 0.0, 0.1, 0.1], 5.0)

    def test_zero_weight_limit_is_least_squares(self) -> None:
        """A zero weight returns H^-1 y and the weight path tends to it."""
        h = (1.0, 0.6, 0.3)
        hm = toeplitz(h, 12)
        truth = [0.0] * 4 + [1.5] * 5 + [0.5] * 3
        y = [sum(a * b for a, b in zip(row, truth, strict=True)) for row in hm]
        zero = tv_reconstruction(y, 0.0, impulse_response=h)
        for a, b in zip(zero.x, truth, strict=True):
            self.assertLess(abs(a - b), 1e-12)
        errs = []
        for lam in (1e-2, 5e-3, 2.5e-3):
            fit = tv_reconstruction(y, lam, impulse_response=h, tolerance=1e-12)
            errs.append(max(abs(a - b) for a, b in zip(fit.x, truth, strict=True)))
        # the sign pattern is the truth's, so x - x_true = -lam (H'H)^-1 D'w is
        # exactly linear in lam: halving lam halves the error.
        self.assertAlmostEqual(errs[1] / errs[0], 0.5, places=8)
        self.assertAlmostEqual(errs[2] / errs[1], 0.5, places=8)

    def test_difference_from_tikhonov(self) -> None:
        """Same limit at zero weight, different estimate at a positive weight."""
        h = (1.0, 0.6, 0.3)
        n = 14
        hm = toeplitz(h, n)
        truth = [0.0] * 5 + [1.5] * 5 + [0.5] * 4
        rng = random.Random(21)
        y = [
            sum(a * b for a, b in zip(row, truth, strict=True)) + rng.gauss(0, 0.05)
            for row in hm
        ]
        tv = tv_reconstruction(y, 0.2, impulse_response=h)
        tik = tikhonov_deconvolution(
            hm, y, sigma=1.0, regularization=0.5, penalty="first_difference"
        )
        tv_diffs = [tv.x[i + 1] - tv.x[i] for i in range(n - 1)]
        tik_diffs = [tik.estimate[i + 1] - tik.estimate[i] for i in range(n - 1)]
        self.assertGreater(sum(1 for d in tv_diffs if d == 0.0), 3)
        self.assertEqual(sum(1 for d in tik_diffs if d == 0.0), 0)
        zero = tv_reconstruction(y, 0.0, impulse_response=h)
        tik0 = tikhonov_deconvolution(
            hm, y, sigma=1.0, regularization=1e-10, penalty="first_difference"
        )
        for a, b in zip(zero.x, tik0.estimate, strict=True):
            self.assertLess(abs(a - b), 1e-6)

    def test_agrees_with_the_inverse_module(self) -> None:
        """The same convex problem solved by the PDHG route of probstat.inverse."""
        rng = random.Random(33)
        n = 24
        truth = [0.0] * 8 + [2.0] * 8 + [1.0] * 8
        y = [v + rng.gauss(0.0, 0.3) for v in truth]
        mine = tv_reconstruction(y, 1.2)
        other = total_variation_regularized_least_squares(
            [[float(i == j) for j in range(n)] for i in range(n)],
            y,
            1.2,
            method="admm",
            tolerance_absolute=1e-9,
            tolerance_relative=1e-9,
            max_iterations=50000,
        )
        self.assertGreaterEqual(other.objective, mine.objective - 1e-12)
        self.assertLess(other.objective - mine.objective, 1e-7)
        err = max(abs(a - b) for a, b in zip(mine.x, other.solution, strict=True))
        self.assertLess(err, 1e-6)

    def test_refusals(self) -> None:
        """Invalid inputs, a constant-annihilating operator and non-convergence."""
        with self.assertRaises(ValueError):
            tv_reconstruction([1.0, 2.0, 3.0], -0.1)
        with self.assertRaises(ValueError):
            tv_reconstruction([1.0], 0.1)
        with self.assertRaises(ValueError):
            tv_reconstruction([1.0, float("nan"), 2.0], 0.1)
        with self.assertRaises(ValueError):
            tv_reconstruction(
                [1.0, 2.0], 0.1, impulse_response=(1.0,), operator=[[1.0, 0.0]]
            )
        difference = [[-1.0, 1.0, 0.0], [0.0, -1.0, 1.0]]
        with self.assertRaises(ValueError):
            tv_reconstruction([0.1, 0.2], 0.1, operator=difference)
        with self.assertRaises(ValueError):
            tv_reconstruction(
                [0.0, 5.0, 0.0, 5.0, 0.0, 5.0], 0.5, max_iter=2, tolerance=1e-14
            )
        with self.assertRaises(ValueError):
            tv_certificate([0.0, 1.0], [0.0, 1.0], 0.0)


def simulate_arx(
    rng: random.Random,
    n: int,
    a: tuple[float, ...],
    b: tuple[float, ...],
    delay: int = 1,
) -> tuple[list[float], list[float]]:
    """Simulate an ARX record with unit-variance Gaussian equation error.

    Args:
        rng: Seeded generator.
        n: Record length.
        a: Denominator coefficients.
        b: Numerator coefficients.
        delay: Input delay.

    Returns:
        ``(y, u)``.

    References:
        [EQ-MEAS-SIG-074].

    """
    u = [rng.gauss(0.0, 1.0) for _ in range(n)]
    y = [0.0] * n
    for t in range(n):
        v = rng.gauss(0.0, 1.0)
        for i, ai in enumerate(a, 1):
            if t - i >= 0:
                v -= ai * y[t - i]
        for j, bj in enumerate(b):
            if t - delay - j >= 0:
                v += bj * u[t - delay - j]
        y[t] = v
    return y, u


def simulate_armax(rng: random.Random, n: int) -> tuple[list[float], list[float]]:
    """Simulate ARMAX(1, 1, 1): ``y_t = 0.7 y_(t-1) + u_(t-1) + e_t + 0.6 e_(t-1)``.

    Args:
        rng: Seeded generator.
        n: Record length.

    Returns:
        ``(y, u)``.

    References:
        [EQ-MEAS-SIG-074].

    """
    u = [rng.gauss(0.0, 1.0) for _ in range(n)]
    e = [rng.gauss(0.0, 1.0) for _ in range(n)]
    y = [0.0] * n
    for t in range(n):
        v = e[t]
        if t >= 1:
            v += 0.7 * y[t - 1] + u[t - 1] + 0.6 * e[t - 1]
        y[t] = v
    return y, u


def exact_arx_rss(
    y: list[float], u: list[float], na: int, nb: int, delay: int, first: int
) -> Frac:
    """Return the ARX least-squares RSS from rows ``first ..`` in exact arithmetic.

    Args:
        y: Output.
        u: Input.
        na: Denominator order.
        nb: Numerator count.
        delay: Input delay.
        first: First regression row.

    Returns:
        The exact residual sum of squares of the normal-equation solution.

    References:
        [EQ-MEAS-SIG-073].

    """
    rows = [
        [Frac(-y[t - j]) for j in range(1, na + 1)]
        + [Frac(u[t - delay - j]) for j in range(nb)]
        for t in range(first, len(y))
    ]
    target = [Frac(y[t]) for t in range(first, len(y))]
    p = na + nb
    if p == 0:
        return sum((v * v for v in target), Frac(0))
    gram = [
        [sum((r[i] * r[j] for r in rows), Frac(0)) for j in range(p)] for i in range(p)
    ]
    rhs = [
        sum((r[i] * v for r, v in zip(rows, target, strict=True)), Frac(0))
        for i in range(p)
    ]
    theta = solve_exact(gram, rhs)
    return sum(
        (
            (v - sum((r[j] * theta[j] for j in range(p)), Frac(0))) ** 2
            for r, v in zip(rows, target, strict=True)
        ),
        Frac(0),
    )


class OrderSelectionTests(unittest.TestCase):
    """ARX and ARMAX order selection."""

    def test_criteria_formulas(self) -> None:
        """AIC, BIC and FPE from rss, n, p equal the definitions at 1e-12."""
        c = order_criteria(12.5, 100, 4)
        self.assertAlmostEqual(c.aic, 100 * math.log(0.125) + 8.0, places=12)
        self.assertAlmostEqual(
            c.bic, 100 * math.log(0.125) + 4 * math.log(100), places=12
        )
        self.assertAlmostEqual(c.fpe, 0.125 * 104.0 / 96.0, places=14)
        for bad in ((0.0, 10, 1), (1.0, 3, 3), (1.0, 5, -1), (float("inf"), 5, 1)):
            with self.assertRaises(ValueError):
                order_criteria(*bad)

    def test_fpe_and_aic_agree_to_third_order(self) -> None:
        """The gap n ln FPE - AIC is about 2 p^3 / (3 n^2) for p much below n."""
        for n, p in ((100, 10), (200, 10), (400, 12)):
            c = order_criteria(1.7 * n, n, p)
            gap = n * math.log(c.fpe) - c.aic
            x = p / n
            # ln((1+x)/(1-x)) = 2 (x + x^3/3 + x^5/5 + ...), so the ratio of
            # the gap to its leading term 2 p^3 / (3 n^2) is 1 + 3x^2/5 + 3x^4/7 + ...
            ratio = gap / (2 * p**3 / (3 * n**2))
            self.assertAlmostEqual(
                ratio, 1.0 + 0.6 * x**2 + 3 * x**4 / 7, delta=2 * x**6 + 1e-9
            )

    def test_arx_criteria_match_exact_rss(self) -> None:
        """Every candidate's RSS equals the exact rational normal-equation RSS."""
        rng = random.Random(101)
        y, u = simulate_arx(rng, 120, (-1.2, 0.6), (1.0, 0.5))
        sel = select_arx_order(y, u, 3, 2)
        self.assertEqual(sel.first_row, 3)
        self.assertEqual(sel.n_rows, 117)
        self.assertEqual(len(sel.candidates), 8)
        self.assertEqual(sel.failures, ())
        for cand in sel.candidates:
            na, nb = cand.orders
            exact = exact_arx_rss(y, u, na, nb, 1, sel.first_row)
            rss = float(exact)
            self.assertLess(
                abs(cand.criteria.rss - rss) / rss, 1e-12, msg=str(cand.orders)
            )
            c = order_criteria(rss, 117, na + nb)
            for name in ("aic", "bic", "fpe"):
                a, b = getattr(cand.criteria, name), getattr(c, name)
                self.assertLess(abs(a - b) / abs(b), 1e-12, msg=f"{name}{cand.orders}")
            self.assertEqual(cand.criteria.n, 117)

    def test_common_sample_for_arx(self) -> None:
        """A small model fitted on the common rows equals arx_fit on those rows."""
        rng = random.Random(102)
        y, u = simulate_arx(rng, 80, (-1.2, 0.6), (1.0, 0.5))
        sel = select_arx_order(y, u, 3, 2)
        small = next(c for c in sel.candidates if c.orders == (1, 1))
        direct = arx_fit(y[2:], u[2:], 1, 1, 1)
        self.assertEqual(len(direct.residuals), sel.n_rows)
        for a, b in zip(small.fit.residuals, direct.residuals, strict=True):
            self.assertLess(abs(a - b), 1e-12)

    def test_selected_is_the_minimizer_and_ties_go_to_fewer(self) -> None:
        """The reported best candidate is the smallest value of each criterion."""
        rng = random.Random(103)
        y, u = simulate_arx(rng, 150, (-1.2, 0.6), (1.0,))
        sel = select_arx_order(y, u, 3, 2)
        for name in ("aic", "bic", "fpe"):
            best = min(getattr(c.criteria, name) for c in sel.candidates)
            chosen = getattr(sel, f"best_{name}")
            self.assertEqual(getattr(chosen.criteria, name), best)
            self.assertEqual(sel.selected(name), chosen.orders)
        with self.assertRaises(ValueError):
            sel.selected("hqc")

    def test_refusals_are_recorded_not_skipped(self) -> None:
        """A rank-deficient candidate is listed with the refusal message."""
        rng = random.Random(104)
        y = [rng.gauss(0.0, 1.0) for _ in range(60)]
        u = [1.0] * 60
        sel = select_arx_order(y, u, 1, 2)
        failed = {orders for orders, _ in sel.failures}
        self.assertIn((0, 2), failed)
        self.assertIn((1, 2), failed)
        self.assertTrue(all("rank deficient" in m for _, m in sel.failures))
        self.assertEqual({c.orders for c in sel.candidates}, {(0, 1), (1, 1)})
        with self.assertRaises(ValueError):
            select_arx_order(y, [0.0] * 60, 0, 1)
        with self.assertRaises(ValueError):
            select_arx_order(y, u, 2, 1, na_min=3)
        with self.assertRaises(ValueError):
            select_arx_order(y, u[:-1], 1, 1)

    def test_selection_rate_of_the_true_order_one_extra_parameter(self) -> None:
        """Seeded rates of choosing the larger model equal erfc(sqrt(c / 2)).

        Candidates (2, 1) and (3, 1) with the truth (2, 1): the larger model is
        chosen when the likelihood-ratio statistic exceeds ``c`` (2 for AIC and
        FPE, ``ln n`` for BIC); asymptotically that statistic is chi-square with
        one degree of freedom and ``P(chi2_1 > c) = erfc(sqrt(c / 2))``.
        """
        n, reps = 250, 400
        rng = random.Random(20261203)
        over = {"aic": 0, "bic": 0, "fpe": 0}
        for _ in range(reps):
            y, u = simulate_arx(rng, n, (-1.2, 0.6), (1.0,))
            sel = select_arx_order(y, u, 3, 1, na_min=2)
            for name in over:
                over[name] += sel.selected(name) == (3, 1)
        rows = sel.n_rows
        expected = {
            "aic": math.erfc(1.0),
            "fpe": math.erfc(1.0),
            "bic": math.erfc(math.sqrt(0.5 * math.log(rows))),
        }
        for name, count in over.items():
            share = count / reps
            mcse = math.sqrt(expected[name] * (1.0 - expected[name]) / reps)
            self.assertLess(
                abs(share - expected[name]), 3.5 * mcse, msg=f"{name}: {share}"
            )

    def test_bic_finds_the_true_arx_order_more_often_than_aic(self) -> None:
        """On a full grid BIC selects the truth with a share above AIC's."""
        rng = random.Random(55)
        reps = 60
        hits = {"aic": 0, "bic": 0}
        for _ in range(reps):
            y, u = simulate_arx(rng, 250, (-1.2, 0.6), (1.0,))
            sel = select_arx_order(y, u, 3, 2)
            for name in hits:
                hits[name] += sel.selected(name) == (2, 1)
        self.assertGreater(hits["bic"], hits["aic"])
        self.assertGreater(hits["bic"] / reps, 0.8)

    def test_armax_criteria_match_independent_innovations(self) -> None:
        """The ARMAX RSS equals an independent innovation recursion at 1e-12."""
        rng = random.Random(202)
        y, u = simulate_armax(rng, 200)
        sel = select_armax_order(y, u, 1, 1, 1, na_min=1, nc_min=0)
        self.assertEqual(sel.failures, ())
        for cand in sel.candidates:
            na, nb, nc = cand.orders
            first = max(na, nb)
            offset = sel.first_row - first
            ys, us = y[offset:], u[offset:]
            fit = cand.fit
            a, b, c = fit.a, fit.b, fit.c
            e = [0.0] * len(ys)
            for t in range(first, len(ys)):
                v = ys[t]
                v += sum(a[i] * ys[t - 1 - i] for i in range(na))
                v -= sum(b[j] * us[t - 1 - j] for j in range(nb))
                v -= sum(c[i] * e[t - 1 - i] for i in range(nc) if t - 1 - i >= 0)
                e[t] = v
            rss = math.fsum(v * v for v in e[first:])
            self.assertLess(
                abs(cand.criteria.rss - rss) / rss, 1e-12, msg=str(cand.orders)
            )
            ref = order_criteria(rss, len(ys) - first, na + nb + nc)
            self.assertLess(abs(cand.criteria.bic - ref.bic), 1e-10)
            self.assertEqual(cand.criteria.n, sel.n_rows)

    def test_armax_selection_rate(self) -> None:
        """Seeded rates for ARMAX(1,1,1) over nc = 0..2 follow the asymptotic rule.

        The truth has a strong moving-average term, so under-fitting
        (``nc = 0``) is negligible and the share of choosing ``nc = 2`` is the
        one-parameter overfit probability ``erfc(sqrt(c / 2))`` (``c = 2`` for
        AIC and FPE, ``ln n`` for BIC), checked within 3.5 standard errors.
        """
        n, reps = 150, 32
        rng = random.Random(8128)
        over = {"aic": 0, "bic": 0, "fpe": 0}
        under = 0
        for _ in range(reps):
            y, u = simulate_armax(rng, n)
            sel = select_armax_order(y, u, 1, 1, 2, na_min=1)
            under += sel.selected("aic")[2] == 0
            for name in over:
                over[name] += sel.selected(name) == (1, 1, 2)
        self.assertEqual(under, 0)
        rows = sel.n_rows
        expected = {
            "aic": math.erfc(1.0),
            "fpe": math.erfc(1.0),
            "bic": math.erfc(math.sqrt(0.5 * math.log(rows))),
        }
        for name, count in over.items():
            share = count / reps
            mcse = math.sqrt(expected[name] * (1.0 - expected[name]) / reps)
            self.assertLess(
                abs(share - expected[name]), 3.5 * mcse, msg=f"{name}: {share}"
            )

    def test_armax_fit_is_used_unchanged(self) -> None:
        """A candidate fitted on the full record equals armax_fit directly."""
        rng = random.Random(203)
        y, u = simulate_armax(rng, 150)
        sel = select_armax_order(y, u, 1, 1, 1, na_min=1, nc_min=1)
        cand = sel.candidates[0]
        direct = armax_fit(y, u, 1, 1, 1, 1)
        self.assertEqual(sel.n_rows, direct.n_rows)
        for a, b in zip(cand.fit.theta, direct.theta, strict=True):
            self.assertLess(abs(a - b), 1e-12)


if __name__ == "__main__":
    unittest.main()
