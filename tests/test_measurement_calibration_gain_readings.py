"""Tests for the estimated and the per-standard reading covariance of the gain model.

The package has no roadmap fixture for these models (the formulas are derived
here), so every expected number comes from an independent route written in
this file: the known-covariance fits of ``matrix_gain_fit``, sufficient
statistics recomputed observation by observation, a Newton maximisation of an
explicit per-observation log-likelihood from a different start with a dense
finite-difference Hessian, the generalised least-squares normal equations of
the full block-diagonal covariance solved in exact rational arithmetic, a
central-difference derivative of the inverse prediction with respect to the
estimated covariance, and the Student-t and Wishart laws simulated with a
fixed seed. Monte Carlo is an independent check within a few Monte Carlo
standard errors, never an expected value.

References:
    [EQ-MEAS-CAL-090], [EQ-MEAS-CAL-091], [EQ-MEAS-CAL-092],
    [EQ-MEAS-CAL-093].

"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction

from uncertis.measurement import (
    matrix_gain_fit,
    matrix_gain_inverse_prediction,
    per_standard_coverage_study,
    per_standard_gain_fit,
    replicate_gain_coverage_study,
    replicate_gain_fit,
    replicate_gain_inverse_prediction,
    replicate_gain_log_likelihood,
)
from uncertis.stats.distributions import StudentT

GAIN = ((1.0, 0.3), (-0.2, 0.9), (0.5, 0.4))
OFFSET = (0.1, -0.2, 0.3)
SIGMA3 = ((0.04, 0.01, 0.0), (0.01, 0.05, 0.01), (0.0, 0.01, 0.03))
DESIGN = (
    (0.0, 0.0),
    (1.0, 0.0),
    (0.0, 1.0),
    (1.0, 1.0),
    (2.0, 0.5),
    (0.5, 2.0),
    (-1.0, 1.0),
    (1.5, -0.5),
)
SIGMA2 = ((0.04, 0.01), (0.01, 0.05))


def draw_replicates(
    gain: tuple[tuple[float, ...], ...],
    offset: tuple[float, ...],
    design: tuple[tuple[float, ...], ...],
    counts: tuple[int, ...],
    sigma: tuple[tuple[float, ...], ...],
    seed: int,
) -> tuple[tuple[tuple[float, ...], ...], ...]:
    """Return seeded replicate readings from the stated model.

    Args:
        gain: True gain matrix.
        offset: True offsets.
        design: Reference vectors.
        counts: Replicates of every standard.
        sigma: Reading covariance.
        seed: Seed of the generator.

    Returns:
        For every standard a tuple of reading vectors.

    References:
        [EQ-MEAS-CAL-090]. Data generation only.

    """
    rng = random.Random(seed)
    p = len(gain)
    lower = cholesky(sigma)
    out = []
    for row, m in zip(design, counts, strict=True):
        mean = [
            sum(gain[j][k] * row[k] for k in range(len(row))) + offset[j]
            for j in range(p)
        ]
        reps = []
        for _ in range(m):
            z = [rng.gauss(0.0, 1.0) for _ in range(p)]
            reps.append(
                tuple(
                    mean[j] + sum(lower[j][k] * z[k] for k in range(j + 1))
                    for j in range(p)
                )
            )
        out.append(tuple(reps))
    return tuple(out)


def cholesky(a: tuple[tuple[float, ...], ...]) -> list[list[float]]:
    """Return the lower Cholesky factor of a small positive-definite matrix.

    Args:
        a: Symmetric positive-definite matrix.

    Returns:
        The lower factor.

    References:
        [EQ-MEAS-CAL-090]. No mathematical equation is evaluated.

    """
    n = len(a)
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = a[i][j] - sum(lower[i][k] * lower[j][k] for k in range(j))
            lower[i][j] = math.sqrt(s) if i == j else s / lower[j][j]
    return lower


def solve_exact(
    a: list[list[Fraction]], b: list[list[Fraction]]
) -> list[list[Fraction]]:
    """Solve ``A X = B`` by Gauss-Jordan elimination in exact arithmetic.

    Args:
        a: Square matrix of fractions.
        b: Right-hand sides (columns).

    Returns:
        The solution ``X``.

    References:
        [EQ-MEAS-CAL-092]. No mathematical equation is evaluated.

    """
    n = len(a)
    m = [list(a[i]) + list(b[i]) for i in range(n)]
    for col in range(n):
        piv = next(r for r in range(col, n) if m[r][col] != 0)
        m[col], m[piv] = m[piv], m[col]
        pivot = m[col][col]
        m[col] = [v / pivot for v in m[col]]
        for r in range(n):
            if r != col and m[r][col] != 0:
                f = m[r][col]
                m[r] = [v - f * w for v, w in zip(m[r], m[col], strict=True)]
    return [row[n:] for row in m]


def relative(actual: float, expected: float, floor: float = 1e-300) -> float:
    """Return ``|actual - expected| / max(|expected|, floor)``.

    Args:
        actual: Computed value.
        expected: Reference value.
        floor: Smallest denominator.

    Returns:
        The relative difference.

    References:
        [EQ-MEAS-CAL-090]. No mathematical equation is evaluated.

    """
    return abs(actual - expected) / max(abs(expected), floor)


def worst(
    left: tuple[tuple[float, ...], ...], right: tuple[tuple[float, ...], ...]
) -> float:
    """Return the largest entry difference relative to the largest entry.

    Args:
        left: First matrix.
        right: Second matrix.

    Returns:
        ``max |left - right| / max |right|``.

    References:
        [EQ-MEAS-CAL-090]. No mathematical equation is evaluated.

    """
    scale = max(abs(v) for row in right for v in row)
    diff = max(
        abs(a - b)
        for r1, r2 in zip(left, right, strict=True)
        for a, b in zip(r1, r2, strict=True)
    )
    return diff / scale


def sandwich_dense(
    jac: tuple[tuple[float, ...], ...], cov: tuple[tuple[float, ...], ...]
) -> tuple[tuple[float, ...], ...]:
    """Return ``J C J'`` by explicit loops.

    Args:
        jac: Jacobian.
        cov: Covariance.

    Returns:
        The sandwich product.

    References:
        [EQ-MEAS-CAL-091]. No mathematical equation is evaluated.

    """
    q, m = len(jac), len(cov)
    return tuple(
        tuple(
            sum(jac[i][a] * cov[a][b] * jac[k][b] for a in range(m) for b in range(m))
            for k in range(q)
        )
        for i in range(q)
    )


class ReplicateFitTests(unittest.TestCase):
    """Estimated covariance from replicate readings of the standards."""

    counts = (2, 3, 2, 4, 3, 2, 3, 2)

    def setUp(self) -> None:
        """Draw the readings used by the tests.

        References:
            [EQ-MEAS-CAL-090]. Data generation only.

        """
        self.data = draw_replicates(GAIN, OFFSET, DESIGN, self.counts, SIGMA3, seed=11)

    def test_held_covariance_equals_known_covariance_fit(self) -> None:
        """With equal counts a held covariance is the known-covariance fit.

        References:
            [EQ-MEAS-CAL-090].

        """
        data = draw_replicates(GAIN, OFFSET, DESIGN, (3,) * 8, SIGMA3, seed=3)
        means = tuple(
            tuple(sum(r[j] for r in g) / len(g) for j in range(3)) for g in data
        )
        scaled = tuple(tuple(v / 3.0 for v in r) for r in SIGMA3)
        known = matrix_gain_fit(DESIGN, means, error_covariance=scaled)
        held = replicate_gain_fit(DESIGN, data, covariance=SIGMA3)
        self.assertEqual(held.estimator, "stated")
        self.assertFalse(held.covariance_estimated)
        self.assertLess(worst(held.gain, known.gain), 1e-12)
        self.assertLess(worst(held.covariance, known.covariance), 1e-12)
        for a, b in zip(held.offset, known.offset, strict=True):
            self.assertLess(relative(a, b), 1e-12)

    def test_estimated_covariance_held_at_its_value_is_the_same_fit(self) -> None:
        """Holding the estimate fixed returns the gain and covariance of the fit.

        References:
            [EQ-MEAS-CAL-090].

        """
        est = replicate_gain_fit(DESIGN, self.data)
        held = replicate_gain_fit(DESIGN, self.data, covariance=est.error_covariance)
        self.assertLess(worst(held.gain, est.gain), 1e-12)
        self.assertLess(worst(held.covariance, est.covariance), 1e-12)
        self.assertEqual(held.iterations, 0)
        means = tuple(
            tuple(sum(r[j] for r in g) / len(g) for j in range(3)) for g in self.data
        )
        # unequal counts: the known-covariance fit of the means needs weights,
        # so compare with the weighted normal equations solved exactly
        fracs = [[Fraction(v) for v in row] + [Fraction(1)] for row in DESIGN]
        gram = [
            [
                sum(
                    Fraction(m) * f[k] * f[s]
                    for m, f in zip(self.counts, fracs, strict=True)
                )
                for s in range(3)
            ]
            for k in range(3)
        ]
        for j in range(3):
            rhs = [
                [
                    sum(
                        Fraction(m) * Fraction(y[j]) * f[k]
                        for m, f, y in zip(self.counts, fracs, means, strict=True)
                    )
                ]
                for k in range(3)
            ]
            sol = solve_exact(gram, rhs)
            coeffs = [float(v[0]) for v in sol]
            self.assertLess(relative(est.gain[j][0], coeffs[0]), 1e-11)
            self.assertLess(relative(est.gain[j][1], coeffs[1]), 1e-11)
            self.assertLess(relative(est.offset[j], coeffs[2]), 1e-11)

    def test_ml_covariance_is_the_fixed_point_recomputed_per_observation(self) -> None:
        """Sigma_ML is the mean outer product of the observation residuals.

        References:
            [EQ-MEAS-CAL-090].

        """
        fit = replicate_gain_fit(DESIGN, self.data, estimator="ml")
        total = sum(self.counts)
        acc = [[0.0] * 3 for _ in range(3)]
        for row, reps in zip(DESIGN, self.data, strict=True):
            mean = [
                sum(fit.gain[j][k] * row[k] for k in range(2)) + fit.offset[j]
                for j in range(3)
            ]
            for y in reps:
                e = [y[j] - mean[j] for j in range(3)]
                for j in range(3):
                    for m in range(3):
                        acc[j][m] += e[j] * e[m] / total
        for j in range(3):
            for m in range(3):
                self.assertLess(relative(fit.error_covariance[j][m], acc[j][m]), 1e-11)
        self.assertTrue(fit.converged)
        self.assertEqual(fit.iterations, 2)

    def test_estimators_differ_by_their_divisors(self) -> None:
        """Unbiased, ML and pooled estimates share the same cross-products.

        References:
            [EQ-MEAS-CAL-090].

        """
        ml = replicate_gain_fit(DESIGN, self.data, estimator="ml")
        ub = replicate_gain_fit(DESIGN, self.data, estimator="unbiased")
        pooled = replicate_gain_fit(DESIGN, self.data, estimator="pooled")
        total, n = sum(self.counts), len(DESIGN)
        self.assertLess(worst(ub.gain, ml.gain), 1e-13)
        factor = total / (total - 2 - 1)
        for j in range(3):
            for m in range(3):
                self.assertLess(
                    relative(
                        ub.error_covariance[j][m], factor * ml.error_covariance[j][m]
                    ),
                    1e-12,
                )
                self.assertLess(
                    relative(
                        pooled.error_covariance[j][m],
                        pooled.within[j][m] / (total - n),
                    ),
                    1e-12,
                )
        self.assertEqual(
            (ml.dof, ub.dof, pooled.dof), (total - 3, total - 3, total - n)
        )
        assert pooled.within_covariance is not None
        self.assertLess(worst(pooled.within_covariance, pooled.error_covariance), 1e-13)

    def test_one_channel_equals_the_least_squares_line_of_all_readings(self) -> None:
        """For one channel and one quantity the gain is the line through all readings.

        References:
            [EQ-MEAS-CAL-090].

        """
        xs = (0.0, 1.0, 2.0, 3.0, 4.0)
        counts = (3, 2, 4, 2, 3)
        rng = random.Random(5)
        reps = tuple(
            tuple(0.5 + 1.2 * x + rng.gauss(0.0, 0.2) for _ in range(m))
            for x, m in zip(xs, counts, strict=True)
        )
        fit = replicate_gain_fit(xs, reps)
        px = [x for x, g in zip(xs, reps, strict=True) for _ in g]
        py = [y for g in reps for y in g]
        mx, my = sum(px) / len(px), sum(py) / len(py)
        slope = sum((a - mx) * (b - my) for a, b in zip(px, py, strict=True)) / sum(
            (a - mx) ** 2 for a in px
        )
        self.assertLess(relative(fit.gain[0][0], slope), 1e-12)
        self.assertLess(relative(fit.offset[0], my - slope * mx), 1e-12)
        resid = sum(
            (b - (my - slope * mx) - slope * a) ** 2
            for a, b in zip(px, py, strict=True)
        )
        self.assertLess(relative(fit.error_covariance[0][0], resid / len(px)), 1e-11)

    def test_log_likelihood_matches_observation_by_observation_sum(self) -> None:
        """The cross-product form equals the explicit sum over every reading.

        References:
            [EQ-MEAS-CAL-090].

        """
        fit = replicate_gain_fit(DESIGN, self.data)
        explicit = explicit_loglik(
            DESIGN, self.data, fit.gain, fit.offset, fit.error_covariance
        )
        self.assertLess(relative(fit.log_likelihood, explicit), 1e-12)
        shifted = replicate_gain_log_likelihood(DESIGN, self.data, GAIN, OFFSET, SIGMA3)
        self.assertLess(
            relative(shifted, explicit_loglik(DESIGN, self.data, GAIN, OFFSET, SIGMA3)),
            1e-12,
        )
        self.assertGreater(fit.log_likelihood, shifted)

    def test_ml_matches_a_separate_newton_maximisation_of_the_dense_likelihood(
        self,
    ) -> None:
        """A Newton search on the explicit likelihood from another start agrees.

        References:
            [EQ-MEAS-CAL-090].

        """
        xs = tuple((x,) for x in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0))
        counts = (2, 3, 2, 3, 2, 3)
        sig = ((0.05, 0.02), (0.02, 0.08))
        data = draw_replicates(((1.1,), (-0.6,)), (0.2, 0.4), xs, counts, sig, seed=21)
        fit = replicate_gain_fit(xs, data, estimator="ml")

        def negative(theta: list[float]) -> float:
            """Return minus the log-likelihood in the unconstrained parameters.

            Args:
                theta: Gains, offsets, log diagonal and off-diagonal of the factor.

            Returns:
                The negative log-likelihood.

            References:
                [EQ-MEAS-CAL-090].

            """
            lower = ((math.exp(theta[4]), 0.0), (theta[5], math.exp(theta[6])))
            cov = tuple(
                tuple(
                    sum(lower[i][k] * lower[j][k] for k in range(2)) for j in range(2)
                )
                for i in range(2)
            )
            return -explicit_loglik(
                xs, data, ((theta[0],), (theta[1],)), (theta[2], theta[3]), cov
            )

        point = [0.5, 0.0, 0.0, 0.0, math.log(0.5), 0.0, math.log(0.5)]
        point = newton_minimise(negative, point)
        self.assertLess(relative(point[0], fit.gain[0][0]), 1e-6)
        self.assertLess(relative(point[1], fit.gain[1][0]), 1e-6)
        self.assertLess(relative(point[2], fit.offset[0]), 1e-6)
        self.assertLess(relative(point[3], fit.offset[1]), 1e-6)
        lower = ((math.exp(point[4]), 0.0), (point[5], math.exp(point[6])))
        for i in range(2):
            for j in range(2):
                value = sum(lower[i][k] * lower[j][k] for k in range(2))
                self.assertLess(relative(value, fit.error_covariance[i][j]), 1e-6)
        self.assertLess(relative(-negative(point), fit.log_likelihood), 1e-10)

    def test_joint_hessian_has_no_cross_block_so_the_gain_needs_no_correction(
        self,
    ) -> None:
        """The dense Hessian at the ML point is block diagonal in gain and covariance.

        References:
            [EQ-MEAS-CAL-091].

        """
        xs = tuple((x,) for x in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0))
        counts = (2, 3, 2, 3, 2, 3)
        sig = ((0.05, 0.02), (0.02, 0.08))
        data = draw_replicates(((1.1,), (-0.6,)), (0.2, 0.4), xs, counts, sig, seed=21)
        fit = replicate_gain_fit(xs, data, estimator="ml")
        s = fit.error_covariance

        def negative(t: list[float]) -> float:
            """Return minus the log-likelihood in gains, offsets, Sigma entries.

            Args:
                t: Gains, offsets, ``s11``, ``s12`` and ``s22``.

            Returns:
                The negative log-likelihood.

            References:
                [EQ-MEAS-CAL-091].

            """
            cov = ((t[4], t[5]), (t[5], t[6]))
            return -explicit_loglik(xs, data, ((t[0],), (t[1],)), (t[2], t[3]), cov)

        center = [
            fit.gain[0][0],
            fit.gain[1][0],
            fit.offset[0],
            fit.offset[1],
            s[0][0],
            s[0][1],
            s[1][1],
        ]
        hess = fd_hessian(negative, center, 1e-3)
        scale = max(abs(hess[i][i]) for i in range(7))
        cross = max(abs(hess[i][j]) for i in range(4) for j in range(4, 7))
        self.assertLess(cross / scale, 1e-5)
        inv = invert(hess)
        block = tuple(tuple(inv[i][j] for j in range(4)) for i in range(4))
        # reorder the stacked covariance (channel, then gain/offset) to the
        # parameter order (gains, offsets) of this check
        order = (0, 2, 1, 3)
        reordered = tuple(
            tuple(fit.covariance[order[i]][order[j]] for j in range(4))
            for i in range(4)
        )
        self.assertLess(worst(block, reordered), 1e-4)

    def test_ml_covariance_is_biased_low_by_the_exact_factor(self) -> None:
        """Averaged over seeded replications the unbiased covariance is unbiased.

        References:
            [EQ-MEAS-CAL-090], [EQ-MEAS-CAL-091].

        """
        counts = (2, 3, 2, 3, 2, 3, 2, 3)
        total = sum(counts)
        reps = 300
        slopes, ub_var, ml_var = [], 0.0, 0.0
        for r in range(reps):
            data = draw_replicates(GAIN, OFFSET, DESIGN, counts, SIGMA3, seed=1000 + r)
            ub = replicate_gain_fit(DESIGN, data, estimator="unbiased")
            ml = replicate_gain_fit(DESIGN, data, estimator="ml")
            slopes.append(ub.gain[1][0])
            ub_var += ub.covariance[3][3] / reps
            ml_var += ml.covariance[3][3] / reps
        self.assertLess(relative(ml_var / ub_var, (total - 3) / total), 1e-10)
        mean = sum(slopes) / reps
        empirical = sum((s - mean) ** 2 for s in slopes) / (reps - 1)
        self.assertLess(
            abs(ub_var - empirical) / empirical, 4.0 * math.sqrt(2.0 / reps)
        )
        self.assertLess(ml_var, empirical)

    def test_inverse_prediction_plug_in_equals_the_common_covariance_inversion(
        self,
    ) -> None:
        """The plug-in covariance is that of the existing inversion at Sigma / m0.

        References:
            [EQ-MEAS-CAL-091].

        """
        fit = replicate_gain_fit(DESIGN, self.data)
        y0 = (0.9, -0.1, 0.8)
        inv = replicate_gain_inverse_prediction(fit, y0, new_replicates=3)
        scaled = tuple(tuple(v / 3.0 for v in r) for r in fit.error_covariance)
        base = matrix_gain_inverse_prediction(fit.as_matrix_gain_fit(), y0, scaled)
        for a, b in zip(inv.x, base.x, strict=True):
            self.assertLess(relative(a, b), 1e-13)
        self.assertLess(worst(inv.covariance_plugin, base.covariance), 1e-13)
        self.assertLess(worst(inv.parameter_jacobian, base.parameter_jacobian), 1e-13)

    def test_first_order_term_equals_the_derivative_through_the_covariance(
        self,
    ) -> None:
        """M V M' equals the delta method of x on the Wishart covariance of Sigma0.

        References:
            [EQ-MEAS-CAL-091].

        """
        fit = replicate_gain_fit(DESIGN, self.data)
        y0 = (0.9, -0.1, 0.8)
        m0 = 2
        inv = replicate_gain_inverse_prediction(fit, y0, new_replicates=m0)
        sigma0 = [[v / m0 for v in r] for r in fit.error_covariance]
        nu = fit.dof

        def estimate(entries: list[float]) -> tuple[float, ...]:
            """Return x for a Sigma0 given by its six unique entries.

            Args:
                entries: ``s11, s12, s13, s22, s23, s33``.

            Returns:
                The inverse-prediction estimate with ``W = Sigma0^-1``.

            References:
                [EQ-MEAS-CAL-091].

            """
            full = unpack_symmetric(entries, 3)
            base = matrix_gain_inverse_prediction(
                fit.as_matrix_gain_fit(), y0, tuple(tuple(r) for r in full)
            )
            return base.x

        index = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
        center = [sigma0[i][j] for i, j in index]
        jac = []
        for t in range(6):
            h = 1e-6 * max(abs(center[t]), 1e-3)
            hi, lo = list(center), list(center)
            hi[t] += h
            lo[t] -= h
            xh, xl = estimate(hi), estimate(lo)
            jac.append([(a - b) / (2.0 * h) for a, b in zip(xh, xl, strict=True)])
        # Cov of the unique entries of Sigma0_hat = Sigma_hat / m0 (Wishart, nu)
        cov = [
            [
                (sigma0[a][c] * sigma0[b][d] + sigma0[a][d] * sigma0[b][c]) / nu
                for (c, d) in index
            ]
            for (a, b) in index
        ]
        expected = tuple(
            tuple(
                sum(
                    jac[s][i] * cov[s][t] * jac[t][k]
                    for s in range(6)
                    for t in range(6)
                )
                for k in range(2)
            )
            for i in range(2)
        )
        self.assertLess(worst(inv.correction, expected), 1e-6)
        # closed form (r' W r / nu) A^-1 with A = G' W G recomputed densely
        w = inv.weights
        r = inv.residual
        g = fit.gain
        a = [
            [
                sum(g[i][k] * w[i][j] * g[j][s] for i in range(3) for j in range(3))
                for s in range(2)
            ]
            for k in range(2)
        ]
        det = a[0][0] * a[1][1] - a[0][1] * a[1][0]
        a_inv = ((a[1][1] / det, -a[0][1] / det), (-a[1][0] / det, a[0][0] / det))
        rwr = sum(r[i] * w[i][j] * r[j] for i in range(3) for j in range(3))
        closed = tuple(tuple(rwr / nu * v for v in row) for row in a_inv)
        self.assertLess(worst(inv.correction, closed), 1e-12)
        self.assertGreater(rwr, 0.0)

    def test_first_order_term_is_zero_when_weights_are_not_estimated(self) -> None:
        """No term for p = q, given weights, or a stated covariance.

        References:
            [EQ-MEAS-CAL-091].

        """
        fit = replicate_gain_fit(DESIGN, self.data)
        y0 = (0.9, -0.1, 0.8)
        given = replicate_gain_inverse_prediction(
            fit, y0, weights=((1.0, 0, 0), (0, 1.0, 0), (0, 0, 1.0))
        )
        self.assertEqual(max(abs(v) for r in given.correction for v in r), 0.0)
        held = replicate_gain_fit(DESIGN, self.data, covariance=SIGMA3)
        stated = replicate_gain_inverse_prediction(held, y0)
        self.assertEqual(max(abs(v) for r in stated.correction for v in r), 0.0)
        square = replicate_gain_fit(
            DESIGN, tuple(tuple(y[:2] for y in g) for g in self.data)
        )
        sq = replicate_gain_inverse_prediction(square, (0.9, -0.1))
        self.assertEqual(max(abs(v) for r in sq.correction for v in r), 0.0)
        self.assertLess(max(abs(v) for v in sq.residual), 1e-14)
        self.assertLess(worst(sq.covariance, sq.covariance_plugin), 1e-16)

    def test_region_radius_is_hotelling_and_the_student_t_square_for_one_input(
        self,
    ) -> None:
        """The radius is q nu F / (nu - q + 1); for q = 1 it is t squared.

        References:
            [EQ-MEAS-CAL-091].

        """
        xs = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)
        reps = tuple(
            tuple(1.0 + 0.5 * x + 0.1 * ((i * 7 + k * 3) % 5 - 2) for k in range(3))
            for i, x in enumerate(xs)
        )
        fit = replicate_gain_fit(xs, reps)
        inv = replicate_gain_inverse_prediction(fit, (2.0,))
        nu = fit.dof
        t = StudentT(nu).quantile(0.975)
        self.assertLess(relative(inv.region_radius_squared(0.95), t * t), 1e-9)
        chi = inv.region_radius_squared(0.95, corrected=False)
        self.assertLess(relative(chi, 1.959963984540054**2), 1e-9)
        self.assertGreater(inv.region_radius_squared(0.95), chi)

    def test_hotelling_law_is_reproduced_by_simulation(self) -> None:
        """T^2 = z' S^-1 z with S Wishart/nu lies below the radius with share 0.95.

        References:
            [EQ-MEAS-CAL-091].

        """
        nu, q, reps = 13, 2, 6000
        rng = random.Random(8)
        fit = replicate_gain_fit(
            DESIGN,
            draw_replicates(GAIN[:2], OFFSET[:2], DESIGN, (2,) * 8, SIGMA2, seed=2),
        )
        inv = replicate_gain_inverse_prediction(fit, (0.5, 0.1))
        self.assertEqual(fit.dof, nu)
        radius = inv.region_radius_squared(0.95)
        hits = 0
        for _ in range(reps):
            z = [rng.gauss(0.0, 1.0) for _ in range(q)]
            s = [[0.0] * q for _ in range(q)]
            for _ in range(nu):
                w = [rng.gauss(0.0, 1.0) for _ in range(q)]
                for i in range(q):
                    for j in range(q):
                        s[i][j] += w[i] * w[j] / nu
            det = s[0][0] * s[1][1] - s[0][1] ** 2
            t2 = (
                s[1][1] * z[0] ** 2 - 2.0 * s[0][1] * z[0] * z[1] + s[0][0] * z[1] ** 2
            ) / det
            hits += t2 <= radius
        share = hits / reps
        mcse = math.sqrt(0.95 * 0.05 / reps)
        self.assertLess(abs(share - 0.95), 3.0 * mcse)

    def test_seeded_coverage_with_and_without_the_correction(self) -> None:
        """The corrected region reaches the nominal level where the plug-in falls short.

        References:
            [EQ-MEAS-CAL-093].

        """
        study = replicate_gain_coverage_study(
            GAIN,
            OFFSET,
            DESIGN,
            (3,) * 8,
            (0.6, -0.4),
            SIGMA3,
            replications=400,
            seed=5,
        )
        self.assertEqual(study.dof, 21)
        self.assertLess(
            abs(study.coverage_corrected - 0.95), 3.0 * study.mcse_corrected
        )
        self.assertLess(study.coverage_plugin, 0.95 - 3.0 * study.mcse_plugin)
        self.assertGreater(study.coverage_corrected, study.coverage_plugin)
        emp = sum(study.empirical_covariance[i][i] for i in range(2))
        plug = sum(study.mean_plugin_covariance[i][i] for i in range(2))
        corr = sum(study.mean_corrected_covariance[i][i] for i in range(2))
        self.assertLess(abs(corr - emp), abs(plug - emp))
        square = replicate_gain_coverage_study(
            GAIN[:2],
            OFFSET[:2],
            DESIGN,
            (3,) * 8,
            (0.6, -0.4),
            SIGMA2,
            new_replicates=2,
            replications=300,
            seed=6,
        )
        self.assertLess(
            abs(square.coverage_corrected - 0.95), 3.0 * square.mcse_corrected
        )

    def test_invalid_input_is_refused(self) -> None:
        """Bad shapes, estimators and counts raise.

        References:
            [EQ-MEAS-CAL-090].

        """
        with self.assertRaises(ValueError):
            replicate_gain_fit(DESIGN, self.data, estimator="reml")
        with self.assertRaises(ValueError):
            replicate_gain_fit(DESIGN[:3], self.data)
        with self.assertRaises(ValueError):
            replicate_gain_fit(DESIGN[:2], self.data[:2])
        one_each = tuple((g[0],) for g in self.data)
        with self.assertRaises(ValueError):
            replicate_gain_fit(DESIGN, one_each, estimator="pooled")
        with self.assertRaises(ValueError):
            replicate_gain_fit(DESIGN[:4], one_each[:4], estimator="ml")
        fit = replicate_gain_fit(DESIGN, self.data)
        with self.assertRaises(ValueError):
            replicate_gain_inverse_prediction(fit, (0.1, 0.2, 0.3), new_replicates=0)
        with self.assertRaises(TypeError):
            replicate_gain_inverse_prediction(fit, (0.1, 0.2, 0.3), new_replicates=1.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            replicate_gain_coverage_study(
                GAIN, OFFSET, DESIGN, (2,) * 3, (0.6, -0.4), SIGMA3, seed=1
            )
        self.assertEqual(fit.n_channels, 3)
        self.assertEqual(fit.n_inputs, 2)
        self.assertEqual(fit.n_readings, sum(self.counts))
        pred = fit.predict((1.0, 2.0))
        self.assertLess(
            relative(pred[0], fit.gain[0][0] + 2.0 * fit.gain[0][1] + fit.offset[0]),
            1e-14,
        )


def explicit_loglik(
    xs: tuple[tuple[float, ...], ...],
    data: tuple[tuple[tuple[float, ...], ...], ...],
    gain: tuple[tuple[float, ...], ...],
    offset: tuple[float, ...],
    cov: tuple[tuple[float, ...], ...],
) -> float:
    """Return the Gaussian log-likelihood summed over every single reading.

    The covariance is inverted by the adjugate for 2 by 2 and by Gauss-Jordan
    elimination in floats otherwise.

    Args:
        xs: Reference vectors.
        data: Replicate readings.
        gain: Gain matrix.
        offset: Offsets.
        cov: Reading covariance.

    Returns:
        The log-likelihood.

    References:
        [EQ-MEAS-CAL-090]. The Gaussian density.

    """
    p = len(cov)
    inv = invert([list(r) for r in cov])
    logdet = math.log(determinant([list(r) for r in cov]))
    total = 0.0
    for row, reps in zip(xs, data, strict=True):
        mean = [
            sum(gain[j][k] * row[k] for k in range(len(row))) + offset[j]
            for j in range(p)
        ]
        for y in reps:
            e = [y[j] - mean[j] for j in range(p)]
            quad = sum(e[i] * inv[i][j] * e[j] for i in range(p) for j in range(p))
            total += -0.5 * (p * math.log(2.0 * math.pi) + logdet + quad)
    return total


def determinant(a: list[list[float]]) -> float:
    """Return the determinant by Gaussian elimination.

    Args:
        a: Square matrix.

    Returns:
        The determinant.

    References:
        [EQ-MEAS-CAL-090]. No mathematical equation is evaluated.

    """
    n = len(a)
    m = [list(r) for r in a]
    det = 1.0
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(m[r][c]))
        if piv != c:
            m[c], m[piv] = m[piv], m[c]
            det = -det
        det *= m[c][c]
        for r in range(c + 1, n):
            f = m[r][c] / m[c][c]
            m[r] = [v - f * w for v, w in zip(m[r], m[c], strict=True)]
    return det


def invert(a: list[list[float]]) -> list[list[float]]:
    """Return the inverse of a square matrix by Gauss-Jordan elimination.

    Args:
        a: Square matrix.

    Returns:
        The inverse.

    References:
        [EQ-MEAS-CAL-090]. No mathematical equation is evaluated.

    """
    n = len(a)
    m = [list(a[i]) + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[piv] = m[piv], m[c]
        pivot = m[c][c]
        m[c] = [v / pivot for v in m[c]]
        for r in range(n):
            if r != c:
                f = m[r][c]
                m[r] = [v - f * w for v, w in zip(m[r], m[c], strict=True)]
    return [r[n:] for r in m]


def fd_hessian(f: object, x: list[float], h: float) -> list[list[float]]:
    """Return the central-difference Hessian of a function of a list.

    Args:
        f: Callable taking a list of floats.
        x: Point.
        h: Absolute step.

    Returns:
        The Hessian.

    References:
        [EQ-MEAS-CAL-091]. No mathematical equation is evaluated.

    """
    fn = f  # type: ignore[assignment]
    n = len(x)
    out = [[0.0] * n for _ in range(n)]
    f0 = fn(x)  # type: ignore[operator]
    for i in range(n):
        for j in range(i, n):
            if i == j:
                hi, lo = list(x), list(x)
                hi[i] += h
                lo[i] -= h
                v = (fn(hi) - 2.0 * f0 + fn(lo)) / (h * h)  # type: ignore[operator]
            else:
                pp, pm, mp, mm = list(x), list(x), list(x), list(x)
                pp[i] += h
                pp[j] += h
                pm[i] += h
                pm[j] -= h
                mp[i] -= h
                mp[j] += h
                mm[i] -= h
                mm[j] -= h
                v = (fn(pp) - fn(pm) - fn(mp) + fn(mm)) / (4.0 * h * h)  # type: ignore[operator]
            out[i][j] = out[j][i] = v
    return out


def newton_minimise(f: object, start: list[float]) -> list[float]:
    """Minimise a smooth function by damped Newton steps with finite differences.

    Args:
        f: Callable taking a list of floats.
        start: Starting point.

    Returns:
        The point at which the finite-difference gradient is below 1e-9.

    References:
        [EQ-MEAS-CAL-090]. No mathematical equation is evaluated.

    """
    fn = f  # type: ignore[assignment]
    x = list(start)
    n = len(x)
    for _ in range(200):
        grad = []
        for i in range(n):
            hi, lo = list(x), list(x)
            hi[i] += 1e-5
            lo[i] -= 1e-5
            grad.append((fn(hi) - fn(lo)) / 2e-5)  # type: ignore[operator]
        if max(abs(g) for g in grad) < 1e-9:
            break
        hess = fd_hessian(f, x, 1e-3)
        try:
            ridge = 0.0
            while True:
                shifted = [
                    [hess[i][j] + (ridge if i == j else 0.0) for j in range(n)]
                    for i in range(n)
                ]
                try:
                    inv = invert(shifted)
                    step = [
                        -sum(inv[i][j] * grad[j] for j in range(n)) for i in range(n)
                    ]
                    if sum(s * g for s, g in zip(step, grad, strict=True)) < 0.0:
                        break
                except ZeroDivisionError:
                    pass
                ridge = max(1e-6, 10.0 * ridge)
        except OverflowError:
            break
        base = fn(x)  # type: ignore[operator]
        scale = 1.0
        while scale > 1e-12:
            trial = [a + scale * s for a, s in zip(x, step, strict=True)]
            try:
                value = fn(trial)  # type: ignore[operator]
            except (ValueError, OverflowError):
                value = math.inf
            if value < base:
                x = trial
                break
            scale *= 0.5
        else:
            break
    return x


def unpack_symmetric(entries: list[float], n: int) -> list[list[float]]:
    """Return the symmetric matrix of its upper-triangle entries in row order.

    Args:
        entries: ``n (n + 1) / 2`` values.
        n: Order.

    Returns:
        The matrix.

    References:
        [EQ-MEAS-CAL-091]. No mathematical equation is evaluated.

    """
    out = [[0.0] * n for _ in range(n)]
    pos = 0
    for i in range(n):
        for j in range(i, n):
            out[i][j] = out[j][i] = entries[pos]
            pos += 1
    return out


class PerStandardFitTests(unittest.TestCase):
    """A reading covariance for each standard, known."""

    xs = (
        (0.0, 0.0),
        (1.0, 0.0),
        (0.0, 1.0),
        (1.0, 1.0),
        (2.0, 0.5),
        (0.5, 2.0),
        (-1.0, 1.0),
        (1.5, -0.5),
    )

    def covariances(self) -> tuple[tuple[tuple[float, ...], ...], ...]:
        """Return a different positive-definite covariance for each standard.

        Returns:
            Eight 2 by 2 covariances.

        References:
            [EQ-MEAS-CAL-092]. Data generation only.

        """
        out = []
        for i in range(len(self.xs)):
            s = 0.02 * (1.0 + 0.7 * i)
            rho = 0.5 - 0.1 * i
            out.append(
                (
                    (s, rho * s * 1.5),
                    (rho * s * 1.5, 2.25 * s),
                )
            )
        return tuple(out)

    def readings(self) -> tuple[tuple[float, ...], ...]:
        """Return one seeded reading per standard.

        Returns:
            Eight reading vectors.

        References:
            [EQ-MEAS-CAL-092]. Data generation only.

        """
        rng = random.Random(4)
        out = []
        for row, cov in zip(self.xs, self.covariances(), strict=True):
            lower = cholesky(cov)
            z = [rng.gauss(0.0, 1.0) for _ in range(2)]
            mean = [
                sum(GAIN[j][k] * row[k] for k in range(2)) + OFFSET[j] for j in range(2)
            ]
            out.append(
                tuple(
                    mean[j] + sum(lower[j][k] * z[k] for k in range(j + 1))
                    for j in range(2)
                )
            )
        return tuple(out)

    def test_equal_covariances_reproduce_the_common_covariance_fit(self) -> None:
        """For equal Sigma_i the fit is matrix_gain_fit with a stated covariance.

        References:
            [EQ-MEAS-CAL-092].

        """
        ys = self.readings()
        fit = per_standard_gain_fit(self.xs, ys, (SIGMA2,) * 8)
        known = matrix_gain_fit(self.xs, ys, error_covariance=SIGMA2)
        self.assertLess(worst(fit.gain, known.gain), 1e-12)
        self.assertLess(worst(fit.covariance, known.covariance), 1e-12)
        for a, b in zip(fit.offset, known.offset, strict=True):
            self.assertLess(relative(a, b), 1e-12)
        self.assertLess(worst(fit.error_covariance, SIGMA2), 1e-12)
        y0 = (0.8, -0.3)
        a = matrix_gain_inverse_prediction(fit.as_matrix_gain_fit(), y0, SIGMA2)
        b = matrix_gain_inverse_prediction(known, y0, SIGMA2)
        self.assertLess(worst(a.covariance, b.covariance), 1e-12)
        for u, v in zip(a.x, b.x, strict=True):
            self.assertLess(relative(u, v), 1e-12)

    def test_gls_equals_the_dense_block_diagonal_solution_in_exact_arithmetic(
        self,
    ) -> None:
        """The stacked normal equations of the full covariance, solved exactly.

        References:
            [EQ-MEAS-CAL-092].

        """
        ys = self.readings()
        covs = self.covariances()
        fit = per_standard_gain_fit(self.xs, ys, covs)
        n, p, width = len(self.xs), 2, 3
        size = n * p
        omega = [[Fraction(0)] * size for _ in range(size)]
        for i, c in enumerate(covs):
            for a in range(p):
                for b in range(p):
                    omega[i * p + a][i * p + b] = Fraction(c[a][b])
        # observation order (standard, channel); parameter order (channel, column)
        z = [[Fraction(0)] * (p * width) for _ in range(size)]
        for i, row in enumerate(self.xs):
            xt = [Fraction(v) for v in row] + [Fraction(1)]
            for a in range(p):
                for k in range(width):
                    z[i * p + a][a * width + k] = xt[k]
        yv = [[Fraction(v)] for row in ys for v in row]
        identity = [
            [Fraction(1 if i == j else 0) for j in range(size)] for i in range(size)
        ]
        oinv = solve_exact(omega, identity)
        zt = [list(col) for col in zip(*z, strict=True)]
        ztw = [
            [sum(zt[r][k] * oinv[k][c] for k in range(size)) for c in range(size)]
            for r in range(p * width)
        ]
        info = [
            [sum(ztw[r][k] * z[k][c] for k in range(size)) for c in range(p * width)]
            for r in range(p * width)
        ]
        rhs = [
            [sum(ztw[r][k] * yv[k][0] for k in range(size))] for r in range(p * width)
        ]
        theta = [v[0] for v in solve_exact(info, rhs)]
        ident2 = [
            [Fraction(1 if i == j else 0) for j in range(p * width)]
            for i in range(p * width)
        ]
        cov = solve_exact(info, ident2)
        for a in range(p):
            for k in range(2):
                self.assertLess(
                    relative(fit.gain[a][k], float(theta[a * width + k])), 1e-12
                )
            self.assertLess(relative(fit.offset[a], float(theta[a * width + 2])), 1e-12)
        exact_cov = tuple(tuple(float(v) for v in row) for row in cov)
        self.assertLess(worst(fit.covariance, exact_cov), 1e-12)
        resid = [
            yv[k][0] - sum(z[k][c] * theta[c] for c in range(p * width))
            for k in range(size)
        ]
        chi = sum(
            resid[r] * oinv[r][c] * resid[c] for r in range(size) for c in range(size)
        )
        self.assertLess(relative(fit.chi_square, float(chi)), 1e-10)
        self.assertEqual(fit.chi_square_dof, size - p * width)

    def test_gls_differs_from_ordinary_least_squares_and_scales_with_covariance(
        self,
    ) -> None:
        """Unequal covariances move the gain and a common factor scales the covariance.

        References:
            [EQ-MEAS-CAL-092].

        """
        ys = self.readings()
        covs = self.covariances()
        fit = per_standard_gain_fit(self.xs, ys, covs)
        ols = matrix_gain_fit(self.xs, ys, error_covariance=SIGMA2)
        self.assertGreater(
            max(
                abs(a - b)
                for r1, r2 in zip(fit.gain, ols.gain, strict=True)
                for a, b in zip(r1, r2, strict=True)
            ),
            1e-3,
        )
        scaled = per_standard_gain_fit(
            self.xs,
            ys,
            tuple(tuple(tuple(4.0 * v for v in r) for r in c) for c in covs),
        )
        self.assertLess(worst(scaled.gain, fit.gain), 1e-12)
        self.assertLess(
            worst(
                scaled.covariance,
                tuple(tuple(4.0 * v for v in r) for r in fit.covariance),
            ),
            1e-12,
        )
        self.assertLess(relative(scaled.chi_square, fit.chi_square / 4.0), 1e-12)
        self.assertEqual(fit.n, 8)
        self.assertEqual((fit.n_channels, fit.n_inputs), (2, 2))
        self.assertLess(
            relative(
                fit.predict((1.0, 1.0))[0],
                fit.gain[0][0] + fit.gain[0][1] + fit.offset[0],
            ),
            1e-14,
        )

    def test_seeded_coverage_against_the_common_covariance_fit(self) -> None:
        """The generalised least-squares region is nominal; the common one is not.

        References:
            [EQ-MEAS-CAL-093].

        """
        xs = (
            (0.0, 0.0),
            (1.0, 0.0),
            (0.0, 1.0),
            (1.0, 1.0),
            (2.0, 0.5),
            (0.5, 2.0),
            (-1.0, 1.0),
            (1.5, -0.5),
            (2.5, 2.5),
            (-2.0, -1.0),
        )
        covs = []
        for i, x in enumerate(xs):
            s = 0.2 + (abs(x[0]) + abs(x[1])) ** 2 * 1.5
            s = s if i % 2 == 0 else s * 0.1
            covs.append(tuple(tuple(s * v for v in r) for r in SIGMA2))
        study = per_standard_coverage_study(
            GAIN[:2],
            OFFSET[:2],
            xs,
            tuple(covs),
            (0.6, -0.4),
            SIGMA2,
            replications=400,
            seed=7,
        )
        self.assertLess(abs(study.coverage_gls - 0.95), 3.0 * study.mcse_gls)
        self.assertGreater(abs(study.coverage_common - 0.95), 3.0 * study.mcse_common)
        for i in range(2):
            emp = study.empirical_covariance_gls[i][i]
            pred = study.mean_predicted_covariance_gls[i][i]
            self.assertLess(abs(pred - emp) / emp, 0.2)
        emp_c = study.empirical_covariance_common[0][0]
        pred_c = study.mean_predicted_covariance_common[0][0]
        self.assertGreater(abs(pred_c - emp_c) / emp_c, 0.3)

    def test_invalid_input_is_refused(self) -> None:
        """Wrong counts, non-positive-definite covariances and short designs raise.

        References:
            [EQ-MEAS-CAL-092].

        """
        ys = self.readings()
        covs = self.covariances()
        with self.assertRaises(ValueError):
            per_standard_gain_fit(self.xs, ys, covs[:3])
        with self.assertRaises(ValueError):
            per_standard_gain_fit(self.xs, ys, (((1.0, 2.0), (2.0, 1.0)),) + covs[1:])
        with self.assertRaises(ValueError):
            per_standard_gain_fit(self.xs[:2], ys[:2], covs[:2])
        with self.assertRaises(ValueError):
            per_standard_coverage_study(
                GAIN[:2], OFFSET[:2], self.xs, covs[:2], (0.6, -0.4), SIGMA2
            )


if __name__ == "__main__":
    unittest.main()
