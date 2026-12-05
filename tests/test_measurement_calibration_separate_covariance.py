"""Tests for the matrix-gain calibration with a covariance for each standard.

No roadmap fixture covers this package, so no ``FX-`` identifier is used; each
oracle is named in the test. The formulas are derived here, except that the
statistic of the test of equal covariances is the classical likelihood-ratio
form with the divisors r_j - 1, which was not read (its Monte Carlo null law
and affine invariance are derived here), so they are checked by independent
routes: the existing equal-covariance fit of
``uncertis.measurement.calibration.calibration_matrix_gain`` (relative 1e-12),
noise-free recovery, a dense solve of the weighted normal equations written in this
module (explicit design matrices, closed-form 2 by 2 inverses, Gaussian elimination),
central differences of an inverse-prediction solver written in this module, and seeded
simulations compared with the nominal level within their Monte Carlo standard errors.
Where the simulation shows the stated covariance failing (estimated weights with few
replicates) the windows are regression guards of the simulation and are labelled so;
they are not theorems.

References:
    [EQ-MEAS-CAL-110], [EQ-MEAS-CAL-111], [EQ-MEAS-CAL-112],
    [EQ-MEAS-CAL-113], [EQ-MEAS-CAL-114].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.measurement import (
    equal_covariance_test,
    matrix_gain_fit,
    per_standard_gain_fit,
    replicate_gain_fit,
    separate_covariance_coverage_study,
    separate_covariance_fit,
    separate_gain_inverse_prediction,
)
from uncertis.stats.distributions import ChiSquare

# Deviations of five replicates of two channels from their mean: columns sum to 0.
DEV = (
    (0.30, -0.20),
    (-0.10, 0.25),
    (0.05, 0.10),
    (-0.35, -0.05),
    (0.10, -0.10),
)


def rel(a: float, b: float) -> float:
    """Return the relative difference of two numbers.

    Args:
        a: First number.
        b: Second number.

    Returns:
        ``|a - b| / max(|b|, tiny)``.

    """
    return abs(a - b) / max(abs(b), 1e-300)


def close_matrix(a: object, b: object, tol: float) -> float:
    """Return the largest entry difference of two matrices over the largest entry.

    Args:
        a: First matrix (nested sequences).
        b: Second matrix.
        tol: Unused tolerance label kept for readability of call sites.

    Returns:
        ``max |a - b| / max |b|``.

    """
    rows_a = [list(r) for r in a]  # type: ignore[attr-defined]
    rows_b = [list(r) for r in b]  # type: ignore[attr-defined]
    scale = max(abs(v) for r in rows_b for v in r)
    return (
        max(
            abs(x - y)
            for ra, rb in zip(rows_a, rows_b, strict=True)
            for x, y in zip(ra, rb, strict=True)
        )
        / scale
    )


def solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve a dense system by Gaussian elimination with partial pivoting.

    Args:
        a: Square matrix.
        b: Right-hand side.

    Returns:
        The solution.

    """
    n = len(a)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[piv] = m[piv], m[c]
        for r in range(c + 1, n):
            f = m[r][c] / m[c][c]
            for k in range(c, n + 1):
                m[r][k] -= f * m[c][k]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][k] * x[k] for k in range(r + 1, n))) / m[r][r]
    return x


def inverse(a: list[list[float]]) -> list[list[float]]:
    """Invert a matrix column by column with :func:`solve`.

    Args:
        a: Square matrix.

    Returns:
        The inverse.

    """
    n = len(a)
    cols = [solve(a, [1.0 if i == j else 0.0 for i in range(n)]) for j in range(n)]
    return [[cols[j][i] for j in range(n)] for i in range(n)]


def sample_cov(rows: list[list[float]]) -> list[list[float]]:
    """Return the sample covariance with divisor ``r - 1``.

    Args:
        rows: Replicate readings.

    Returns:
        The covariance.

    """
    r, p = len(rows), len(rows[0])
    mean = [sum(row[c] for row in rows) / r for c in range(p)]
    return [
        [
            sum((row[a] - mean[a]) * (row[b] - mean[b]) for row in rows) / (r - 1)
            for b in range(p)
        ]
        for a in range(p)
    ]


def dense_gls(
    xs: list[list[float]],
    groups: list[list[list[float]]],
    covs: list[list[list[float]]],
) -> tuple[list[float], list[list[float]]]:
    """Solve the weighted normal equations with explicit design matrices.

    Args:
        xs: Reference vectors.
        groups: Replicates of each standard.
        covs: Covariance of one reading of each standard.

    Returns:
        The stacked coefficients and ``(sum Z' W Z)^-1``.

    """
    p = len(groups[0][0])
    q = len(xs[0])
    size = p * (q + 1)
    info = [[0.0] * size for _ in range(size)]
    rhs = [0.0] * size
    for x, g, s in zip(xs, groups, covs, strict=True):
        r = len(g)
        ybar = [sum(row[c] for row in g) / r for c in range(p)]
        w = [[r * v for v in row] for row in inverse(s)]
        z = x + [1.0]
        zmat = [
            [z[c % (q + 1)] if c // (q + 1) == a else 0.0 for c in range(size)]
            for a in range(p)
        ]
        for c1 in range(size):
            for c2 in range(size):
                info[c1][c2] += sum(
                    zmat[a][c1] * w[a][b] * zmat[b][c2]
                    for a in range(p)
                    for b in range(p)
                )
            rhs[c1] += sum(
                zmat[a][c1] * w[a][b] * ybar[b] for a in range(p) for b in range(p)
            )
    return solve(info, rhs), inverse(info)


def make_data(
    seed: int,
    p: int,
    q: int,
    reps: list[int],
    scales: list[float],
) -> tuple[list[list[float]], list[list[list[float]]], list[float], list[float]]:
    """Return seeded standards, replicate readings and the true coefficients.

    Args:
        seed: Seed.
        p: Channels.
        q: Quantities.
        reps: Replicates of each standard.
        scales: Standard deviation scale of each standard.

    Returns:
        The reference vectors, the readings of each standard, the true gain
        flattened by rows and the true offsets.

    """
    rng = random.Random(seed)
    n = len(reps)
    gain = [[rng.uniform(0.5, 2.0) for _ in range(q)] for _ in range(p)]
    offset = [rng.uniform(-1.0, 1.0) for _ in range(p)]
    xs = [[rng.uniform(-2.0, 2.0) for _ in range(q)] for _ in range(n)]
    groups = []
    for x, r, sc in zip(xs, reps, scales, strict=True):
        mean = [sum(gain[a][k] * x[k] for k in range(q)) + offset[a] for a in range(p)]
        rows = []
        for _ in range(r):
            z = [rng.gauss(0.0, 1.0) for _ in range(p)]
            # correlated errors: channel a mixes the first a + 1 normals
            rows.append([mean[a] + sc * (z[a] + 0.4 * sum(z[:a])) for a in range(p)])
        groups.append(rows)
    return xs, groups, [v for row in gain for v in row], offset


class TestEqualCovarianceReducesToExistingFit(unittest.TestCase):
    """Equal covariances reproduce the existing weighted fit within 1e-12."""

    def _shared_deviation_data(
        self, r: int
    ) -> tuple[list[list[float]], list[list[list[float]]], list[list[float]]]:
        """Return data whose standards share the same replicate deviations.

        Args:
            r: Replicates per standard (the first ``r`` of five deviations
                are rescaled to sum to zero).

        Returns:
            Reference vectors, readings and the means.

        """
        rng = random.Random(3)
        xs = [[rng.uniform(-2, 2), rng.uniform(-1, 3)] for _ in range(9)]
        dev = [list(d) for d in DEV[:r]]
        for c in range(2):
            m = sum(d[c] for d in dev) / r
            for d in dev:
                d[c] -= m
        gain = [[1.5, -0.4], [0.3, 2.2]]
        off = [0.2, -0.7]
        groups, means = [], []
        for x in xs:
            mu = [sum(gain[a][k] * x[k] for k in range(2)) + off[a] for a in range(2)]
            groups.append([[mu[a] + d[a] for a in range(2)] for d in dev])
            means.append(mu)
        return xs, groups, means

    def test_known_equal_covariance_matches_matrix_gain_fit(self) -> None:
        """Stated equal Sigma, equal r: the fit equals matrix_gain_fit(Sigma / r)."""
        xs, groups, _ = self._shared_deviation_data(5)
        sigma = [[0.09, 0.02], [0.02, 0.04]]
        fit = separate_covariance_fit(xs, groups, covariances=[sigma] * len(xs))
        means = [[sum(row[c] for row in g) / len(g) for c in range(2)] for g in groups]
        ref = matrix_gain_fit(
            xs, means, error_covariance=[[v / 5 for v in row] for row in sigma]
        )
        for a in range(2):
            for k in range(2):
                self.assertLess(rel(fit.gain[a][k], ref.gain[a][k]), 1e-12)
            self.assertLess(rel(fit.offset[a], ref.offset[a]), 1e-12)
        self.assertLess(close_matrix(fit.covariance, ref.covariance, 1e-12), 1e-12)
        self.assertFalse(fit.weights_estimated)
        self.assertEqual(fit.weighting, "known")

    def test_estimated_equal_covariance_matches_matrix_gain_fit(self) -> None:
        """Identical sample covariances S: fit equals matrix_gain_fit(S / r)."""
        xs, groups, _ = self._shared_deviation_data(5)
        s = sample_cov(groups[0])
        for g in groups:
            self.assertLess(close_matrix(sample_cov(g), s, 0.0), 1e-12)
        fit = separate_covariance_fit(xs, groups)
        means = [[sum(row[c] for row in g) / len(g) for c in range(2)] for g in groups]
        ref = matrix_gain_fit(
            xs, means, error_covariance=[[v / 5 for v in row] for row in s]
        )
        for a in range(2):
            for k in range(2):
                self.assertLess(rel(fit.gain[a][k], ref.gain[a][k]), 1e-9)
            self.assertLess(rel(fit.offset[a], ref.offset[a]), 1e-9)
        self.assertLess(close_matrix(fit.covariance, ref.covariance, 1e-9), 1e-10)
        self.assertTrue(fit.weights_estimated)
        pooled = separate_covariance_fit(xs, groups, pool=True)
        self.assertLess(close_matrix(pooled.covariance, fit.covariance, 1e-9), 1e-10)
        self.assertEqual(pooled.weighting, "pooled")

    def test_noise_free_readings_recover_gain_and_offset(self) -> None:
        """Means exactly on G x + b with different spreads: G and b to rounding."""
        xs, _, means = self._shared_deviation_data(5)
        groups = []
        for j, mu in enumerate(means):
            scale = 0.5 + 0.3 * j
            groups.append([[mu[a] + scale * d[a] for a in range(2)] for d in DEV])
        fit = separate_covariance_fit(xs, groups)
        gain = [[1.5, -0.4], [0.3, 2.2]]
        off = [0.2, -0.7]
        for a in range(2):
            for k in range(2):
                self.assertAlmostEqual(fit.gain[a][k], gain[a][k], delta=1e-11)
            self.assertAlmostEqual(fit.offset[a], off[a], delta=1e-11)
        self.assertEqual(fit.replicates, (5,) * 9)


class TestDenseSolve(unittest.TestCase):
    """The coefficients and covariance equal a dense solve of the normal equations."""

    def test_unequal_replicates_and_covariances_match_dense_solve(self) -> None:
        """P = 2, q = 1, r_j 4 to 7, sd scales 0.05 to 0.4: relative 1e-9."""
        reps = [4, 5, 6, 7, 5, 4]
        xs, groups, _, _ = make_data(21, 2, 1, reps, [0.05, 0.1, 0.2, 0.4, 0.15, 0.3])
        covs = [sample_cov(g) for g in groups]
        theta, cov = dense_gls(xs, groups, covs)
        fit = separate_covariance_fit(xs, groups)
        flat = [v for a in range(2) for v in (*fit.gain[a], fit.offset[a])]
        for t, f in zip(theta, flat, strict=True):
            self.assertLess(rel(f, t), 1e-9)
        self.assertLess(close_matrix(fit.covariance, cov, 0.0), 1e-9)
        self.assertLess(close_matrix(fit.information, inverse(cov), 0.0), 1e-9)

    def test_weights_use_replicate_count_and_sample_divisor(self) -> None:
        """Wrong r_j or divisor in the weights would move the answer."""
        reps = [3, 9, 4, 8, 5]
        xs, groups, _, _ = make_data(8, 2, 1, reps, [0.5, 0.05, 0.4, 0.08, 0.2])
        covs = [sample_cov(g) for g in groups]
        theta, _ = dense_gls(xs, groups, covs)
        fit = separate_covariance_fit(xs, groups)
        flat = [v for a in range(2) for v in (*fit.gain[a], fit.offset[a])]
        for t, f in zip(theta, flat, strict=True):
            self.assertLess(rel(f, t), 1e-9)
        # the same fit with the divisor r (instead of r - 1) differs measurably
        biased = [
            [[v * (len(g) - 1) / len(g) for v in row] for row in s]
            for g, s in zip(groups, covs, strict=True)
        ]
        theta_b, _ = dense_gls(xs, groups, biased)
        # same weights up to the factor (r - 1)/r per standard: not equal to theta
        self.assertGreater(
            max(abs(a - b) for a, b in zip(theta, theta_b, strict=True)), 1e-6
        )
        for s, m in zip(fit.sample_covariances, covs, strict=True):
            self.assertLess(close_matrix(s, m, 0.0), 1e-12)
        for j, mc in enumerate(fit.mean_covariances):
            self.assertLess(
                close_matrix(mc, [[v / reps[j] for v in row] for row in covs[j]], 0),
                1e-12,
            )

    def test_pooled_matches_dense_solve_with_pooled_covariance(self) -> None:
        """Pooled S = sum (r_j - 1) S_j / sum (r_j - 1) in the weights."""
        reps = [4, 6, 5, 7]
        xs, groups, _, _ = make_data(5, 2, 1, reps, [0.2, 0.2, 0.2, 0.2])
        covs = [sample_cov(g) for g in groups]
        nu = sum(r - 1 for r in reps)
        pooled = [
            [
                sum((r - 1) * s[a][b] for r, s in zip(reps, covs, strict=True)) / nu
                for b in range(2)
            ]
            for a in range(2)
        ]
        theta, cov = dense_gls(xs, groups, [pooled] * 4)
        fit = separate_covariance_fit(xs, groups, pool=True)
        flat = [v for a in range(2) for v in (*fit.gain[a], fit.offset[a])]
        for t, f in zip(theta, flat, strict=True):
            self.assertLess(rel(f, t), 1e-9)
        self.assertLess(close_matrix(fit.covariance, cov, 0.0), 1e-9)

    def test_multiple_quantities_match_dense_solve(self) -> None:
        """P = 2, q = 2: the stacked coefficients agree with the dense solve."""
        reps = [4, 5, 5, 6, 4, 7, 5]
        xs, groups, _, _ = make_data(
            12, 2, 2, reps, [0.1, 0.2, 0.1, 0.3, 0.2, 0.05, 0.25]
        )
        covs = [sample_cov(g) for g in groups]
        theta, cov = dense_gls(xs, groups, covs)
        fit = separate_covariance_fit(xs, groups)
        flat = [v for a in range(2) for v in (*fit.gain[a], fit.offset[a])]
        for t, f in zip(theta, flat, strict=True):
            self.assertLess(rel(f, t), 1e-8)
        self.assertLess(close_matrix(fit.covariance, cov, 0.0), 1e-8)
        pred = fit.predict(xs[0])
        for a in range(2):
            expect = sum(fit.gain[a][k] * xs[0][k] for k in range(2)) + fit.offset[a]
            self.assertLess(rel(pred[a], expect), 1e-14)

    def test_stated_unequal_covariances_with_one_replicate(self) -> None:
        """Known covariances allow one reading per standard (scalar channel)."""
        xs = [0.0, 1.0, 2.0, 3.0]
        ys = [0.4, 2.6, 4.3, 6.8]
        sds = [0.1, 0.2, 0.3, 0.4]
        fit = separate_covariance_fit(
            xs, [[y] for y in ys], covariances=[[[s * s]] for s in sds]
        )
        w = [1.0 / (s * s) for s in sds]
        sw = sum(w)
        sx = sum(a * b for a, b in zip(w, xs, strict=True))
        sy = sum(a * b for a, b in zip(w, ys, strict=True))
        sxx = sum(a * b * b for a, b in zip(w, xs, strict=True))
        sxy = sum(a * b * c for a, b, c in zip(w, xs, ys, strict=True))
        den = sw * sxx - sx * sx
        slope = (sw * sxy - sx * sy) / den
        icpt = (sy - slope * sx) / sw
        self.assertLess(rel(fit.gain[0][0], slope), 1e-12)
        self.assertLess(rel(fit.offset[0], icpt), 1e-12)
        self.assertLess(rel(fit.covariance[0][0], sw / den), 1e-12)


class TestAgainstPerStandardFit(unittest.TestCase):
    """Known covariances reproduce the existing per-standard least squares."""

    def test_stated_covariances_match_per_standard_gain_fit(self) -> None:
        """Means with stated Sigma_j / r_j: per_standard_gain_fit, relative 1e-12."""
        reps = [4, 6, 5, 7, 5, 4]
        xs, groups, _, _ = make_data(14, 2, 2, reps, [0.1, 0.3, 0.2, 0.05, 0.4, 0.2])
        sigmas = [[[0.04 * (j + 1), 0.01], [0.01, 0.09 / (j + 1)]] for j in range(6)]
        fit = separate_covariance_fit(xs, groups, covariances=sigmas)
        means = [[sum(row[c] for row in g) / len(g) for c in range(2)] for g in groups]
        ref = per_standard_gain_fit(
            xs,
            means,
            [
                [[v / r for v in row] for row in s]
                for s, r in zip(sigmas, reps, strict=True)
            ],
        )
        for a in range(2):
            for k in range(2):
                self.assertLess(rel(fit.gain[a][k], ref.gain[a][k]), 1e-12)
            self.assertLess(rel(fit.offset[a], ref.offset[a]), 1e-12)
        self.assertLess(close_matrix(fit.covariance, ref.covariance, 0.0), 1e-12)


class TestAgainstReplicateFit(unittest.TestCase):
    """Pooling reproduces the existing pooled replicate fit."""

    def test_pool_matches_replicate_gain_fit_pooled(self) -> None:
        """pool=True equals replicate_gain_fit(estimator='pooled'), relative 1e-12."""
        reps = [4, 6, 5, 7, 5, 4]
        xs, groups, _, _ = make_data(15, 2, 2, reps, [0.1, 0.3, 0.2, 0.05, 0.4, 0.2])
        fit = separate_covariance_fit(xs, groups, pool=True)
        ref = replicate_gain_fit(xs, groups, estimator="pooled")
        for a in range(2):
            for k in range(2):
                self.assertLess(rel(fit.gain[a][k], ref.gain[a][k]), 1e-12)
            self.assertLess(rel(fit.offset[a], ref.offset[a]), 1e-12)
        self.assertLess(close_matrix(fit.covariance, ref.covariance, 0.0), 1e-12)


class TestRefusals(unittest.TestCase):
    """Invalid, singular, ragged and non-finite inputs raise ValueError."""

    def _base(self) -> tuple[list[float], list[list[list[float]]]]:
        """Return a valid scalar data set of four standards.

        Returns:
            References and replicate readings.

        """
        return [0.0, 1.0, 2.0, 3.0], [
            [0.1, 0.3, 0.2],
            [2.1, 1.8, 2.0],
            [3.9, 4.2, 4.1],
            [6.2, 5.9, 6.0],
        ]

    def test_fewer_replicates_than_channels_is_singular(self) -> None:
        """Two replicates of two channels: S_j has rank 1 and is refused by name."""
        xs = [0.0, 1.0, 2.0, 3.0]
        groups = [
            [[a, b], [a + 0.1, b - 0.2]]
            for a, b in [(0.0, 1.0), (1.0, 2.1), (2.1, 2.9), (3.0, 4.2)]
        ]
        with self.assertRaises(ValueError) as ctx:
            separate_covariance_fit(xs, groups)
        self.assertIn("singular", str(ctx.exception))
        self.assertIn("at least p + 1", str(ctx.exception))

    def test_single_replicate_refused_unless_covariances_stated(self) -> None:
        """r_j = 1 cannot estimate S_j."""
        xs, groups = self._base()
        groups[2] = [[4.0]]
        with self.assertRaises(ValueError):
            separate_covariance_fit(xs, groups)

    def test_perfectly_correlated_channels_refused_by_pivot_rule(self) -> None:
        """A channel that is an exact multiple of another makes S_j singular."""
        xs = [0.0, 1.0, 2.0, 3.0]
        rng = random.Random(4)
        groups = []
        for x in xs:
            rows = []
            for _ in range(6):
                t = rng.gauss(0.0, 1.0)
                rows.append([x + t, 2.0 * x + 2.0 * t])
            groups.append(rows)
        with self.assertRaisesRegex(ValueError, "singular"):
            separate_covariance_fit(xs, groups)

    def test_nan_infinite_ragged_and_count_mismatch(self) -> None:
        """Non-finite readings, references, covariances and ragged rows raise."""
        xs, groups = self._base()
        bad = [row[:] for row in groups]
        bad[1][0] = float("nan")
        with self.assertRaises(ValueError):
            separate_covariance_fit(xs, bad)
        bad[1][0] = float("inf")
        with self.assertRaises(ValueError):
            separate_covariance_fit(xs, bad)
        with self.assertRaises(ValueError):
            separate_covariance_fit([0.0, float("nan"), 2.0, 3.0], groups)
        with self.assertRaises(ValueError):
            separate_covariance_fit(xs, groups[:3])
        with self.assertRaises(ValueError):
            separate_covariance_fit([], [])
        ragged = [[[1.0, 2.0], [1.1, 2.1], [0.9, 2.0], [1.0, 2.2]]] * 3 + [
            [[1.0, 2.0, 3.0], [1.1, 2.1, 3.0], [0.9, 2.0, 3.1], [1.0, 2.2, 3.3]]
        ]
        with self.assertRaises(ValueError):
            separate_covariance_fit([0.0, 1.0, 2.0, 3.0], ragged)
        inner = [[[1.0, 2.0], [1.1], [0.9, 2.0], [1.0, 2.2]]] * 4
        with self.assertRaises(ValueError):
            separate_covariance_fit([0.0, 1.0, 2.0, 3.0], inner)

    def test_too_few_standards_and_flat_design(self) -> None:
        """Q + 1 standards are needed and their references must span the design."""
        xs, groups = self._base()
        with self.assertRaises(ValueError):
            separate_covariance_fit(xs[:1], groups[:1])
        with self.assertRaises(ValueError):
            separate_covariance_fit([1.0] * 4, groups)

    def test_extreme_finite_readings_raise_value_error(self) -> None:
        """Readings of 1e300 overflow the sums; 1e-300 spreads underflow: ValueError."""
        xs, groups = self._base()
        huge = [[v * 1e300 for v in g] for g in groups]
        with self.assertRaises(ValueError):
            separate_covariance_fit(xs, huge)
        tiny = [[1e-300 * v for v in g] for g in groups]
        with self.assertRaises(ValueError):
            separate_covariance_fit(xs, tiny)
        with self.assertRaises(ValueError):
            equal_covariance_test(huge)

    def test_overflowing_sums_raise_value_error_on_every_path(self) -> None:
        """Readings near 1.5e308 and 1e300 give ValueError naming the scale."""
        near = [[1.5e308, 1.35e308, 1.2e308], [1.5e308, 1.05e308, 1.425e308]]
        for data in (near, [[1e300, 2e300, 3e300], [1.0, 2.0, 4.0]]):
            with self.assertRaisesRegex(ValueError, "scale or overflow"):
                equal_covariance_test(data, replications=19, seed=1)
        xs, groups = self._base()
        fit = separate_covariance_fit(xs, groups)
        for new in ([1.5e308, 1.35e308, 1.2e308], [1e300, 2e300, 3e300]):
            with self.assertRaisesRegex(ValueError, "scale or overflow"):
                separate_gain_inverse_prediction(fit, new_readings=new)
        huge = [[v * 1e300 for v in g] for g in groups]
        with self.assertRaisesRegex(ValueError, "scale or overflow"):
            separate_covariance_fit(xs, huge)

    def test_stated_covariance_checks_and_option_conflict(self) -> None:
        """Stated covariances must be symmetric, non-singular, of the right count."""
        xs, groups = self._base()
        good = [[[0.01]]] * 4
        with self.assertRaises(ValueError):
            separate_covariance_fit(xs, groups, covariances=good[:3])
        with self.assertRaises(ValueError):
            separate_covariance_fit(xs, groups, covariances=[[[0.0]]] * 4)
        with self.assertRaises(ValueError):
            separate_covariance_fit(xs, groups, covariances=[[[float("nan")]]] * 4)
        with self.assertRaises(ValueError):
            separate_covariance_fit(xs, groups, covariances=good, pool=True)

    def test_pooled_refused_when_pool_is_singular(self) -> None:
        """Pooling needs sum (r_j - 1) >= p; otherwise the pool is singular."""
        xs = [0.0, 1.0, 2.0]
        groups = [[[a, b], [a + 0.2, b - 0.1]] for a, b in [(0, 0), (1, 2), (2, 3)]]
        with self.assertRaisesRegex(ValueError, "singular"):
            separate_covariance_fit(xs, groups, pool=True)


class TestEqualCovarianceTest(unittest.TestCase):
    """The likelihood-ratio-form statistic, its null law and p-value uniformity."""

    def test_p1_statistic_matches_variance_formula(self) -> None:
        """Scalar case: M recomputed from the sample variances."""
        groups = [
            [0.1, 0.5, -0.3, 0.2, 0.9],
            [1.2, -1.1, 0.7, 2.0, -0.4, 0.3],
            [0.0, 0.2, -0.1, 0.1],
        ]
        res = equal_covariance_test(groups, replications=19, seed=1)
        nus = [len(g) - 1 for g in groups]
        variances = [sample_cov([[v] for v in g])[0][0] for g in groups]
        nu = sum(nus)
        sp = sum(n * v for n, v in zip(nus, variances, strict=True)) / nu
        m = nu * math.log(sp) - sum(
            n * math.log(v) for n, v in zip(nus, variances, strict=True)
        )
        self.assertLess(rel(res.statistic, m), 1e-12)
        self.assertEqual(res.degrees_of_freedom_total, nu)
        self.assertEqual(res.n, 3)
        self.assertEqual(res.replications, 19)

    def test_p2_statistic_matches_explicit_determinants(self) -> None:
        """Two channels: log determinants from the 2 by 2 closed form."""
        _, groups, _, _ = make_data(33, 2, 1, [5, 6, 7], [0.2, 0.3, 0.5])
        res = equal_covariance_test(groups, replications=19, seed=1)
        covs = [sample_cov(g) for g in groups]
        nus = [len(g) - 1 for g in groups]
        nu = sum(nus)
        pooled = [
            [
                sum(n * s[a][b] for n, s in zip(nus, covs, strict=True)) / nu
                for b in range(2)
            ]
            for a in range(2)
        ]

        def det(s: list[list[float]]) -> float:
            """Return the 2 by 2 determinant."""
            return s[0][0] * s[1][1] - s[0][1] * s[1][0]

        m = nu * math.log(det(pooled)) - sum(
            n * math.log(det(s)) for n, s in zip(nus, covs, strict=True)
        )
        self.assertLess(rel(res.statistic, m), 1e-10)

    def test_statistic_is_invariant_under_a_common_affine_change(self) -> None:
        """Readings A y + c with a non-singular A give the same M and p-value."""
        _, groups, _, _ = make_data(34, 2, 1, [5, 6, 7], [0.2, 0.5, 0.3])
        a = ((2.0, 0.5), (-1.0, 3.0))
        moved = [
            [
                [
                    a[0][0] * r[0] + a[0][1] * r[1] + 7.0,
                    a[1][0] * r[0] + a[1][1] * r[1] - 2.0,
                ]
                for r in g
            ]
            for g in groups
        ]
        one = equal_covariance_test(groups, replications=49, seed=5)
        two = equal_covariance_test(moved, replications=49, seed=5)
        self.assertLess(rel(one.statistic, two.statistic), 1e-9)
        self.assertEqual(one.p_value, two.p_value)

    def test_p_value_form_error_and_reproducibility(self) -> None:
        """The p-value is (1 + k) / (B + 1) for integer k; mcse as stated; seeded."""
        _, groups, _, _ = make_data(35, 2, 1, [5, 6, 7], [0.2, 0.5, 0.3])
        res = equal_covariance_test(groups, replications=99, seed=3)
        k = res.p_value * 100.0 - 1.0
        self.assertLess(abs(k - round(k)), 1e-9)
        self.assertTrue(0 <= round(k) <= 99)
        self.assertLess(
            rel(res.mcse, math.sqrt(res.p_value * (1 - res.p_value) / 99)), 1e-12
        )
        again = equal_covariance_test(groups, replications=99, seed=3)
        self.assertEqual(res.p_value, again.p_value)

    def test_equal_samples_give_zero_statistic_and_p_value_one(self) -> None:
        """Identical sample covariances: M = 0, every null M_b >= 0, so p = 1."""
        groups = [[[2.0 * j + d[0], -j + d[1]] for d in DEV] for j in range(4)]
        res = equal_covariance_test(groups, replications=19, seed=1)
        self.assertLess(abs(res.statistic), 1e-12)
        self.assertEqual(res.p_value, 1.0)
        self.assertFalse(res.rejects(0.05))

    def test_unequal_covariances_are_rejected(self) -> None:
        """Replicate spreads that differ by a factor of 8: p at the grid minimum."""
        groups = [
            [[2.0 * j + s * d[0], -j + s * d[1]] for d in DEV]
            for j, s in enumerate([1.0, 8.0, 1.0, 8.0])
        ]
        res = equal_covariance_test(groups, replications=199, seed=2)
        self.assertLess(res.p_value, 0.01)
        self.assertTrue(res.rejects(0.01))

    def test_refusals(self) -> None:
        """One standard, too few replicates, non-finite values, bad arguments."""
        with self.assertRaises(ValueError):
            equal_covariance_test([[1.0, 2.0, 3.0]])
        with self.assertRaises(ValueError):
            equal_covariance_test([[[1.0, 2.0], [2.0, 1.0]]] * 3)
        with self.assertRaises(ValueError):
            equal_covariance_test([[1.0, 2.0, float("nan")], [1.0, 2.0, 4.0]])
        with self.assertRaises(ValueError):
            equal_covariance_test([[1.0, 1.0, 1.0], [1.0, 2.0, 4.0]])
        ok = [[1.0, 2.0, 3.1], [1.0, 2.5, 4.0]]
        with self.assertRaises(ValueError):
            equal_covariance_test(ok, replications=5)
        with self.assertRaises(TypeError):
            equal_covariance_test(ok, replications=50.0)  # type: ignore[arg-type]
        res = equal_covariance_test(ok, replications=19, seed=1)
        for lv in (0.0, 1.0, float("nan")):
            with self.assertRaises(ValueError):
                res.rejects(lv)

    def _pvalues(self, p: int, n: int, r: int, reps: int, seed: int) -> list[float]:
        """Return the p-values (B = 19) for equal normal covariances.

        The common covariance is far from the identity used by the null law
        (scale 3 and 2, correlation 0.6), and the means differ by standard.

        Args:
            p: Channels.
            n: Standards.
            r: Replicates per standard.
            reps: Simulations.
            seed: Seed.

        Returns:
            The p-value of each simulated data set.

        """
        rng = random.Random(seed)
        out = []
        for k in range(reps):
            groups = []
            for j in range(n):
                rows = []
                for _ in range(r):
                    z = [rng.gauss(0, 1), rng.gauss(0, 1)]
                    row = [3.0 * z[0] + j]
                    if p == 2:
                        row.append(2.0 * (0.6 * z[0] + 0.8 * z[1]) - j)
                    rows.append(row)
                groups.append(rows)
            out.append(equal_covariance_test(groups, replications=19, seed=k).p_value)
        return out

    def test_p_values_are_uniform_under_equal_covariances(self) -> None:
        """With B = 19 the p-value is uniform on {0.05, ..., 1}: three bins.

        Bins p <= 0.05, 0.05 < p <= 0.5 and p > 0.5 have probabilities 0.05,
        0.45 and 0.5 exactly; the chi-square statistic (2 df) must stay below
        its 0.999 quantile. A level of 0.08 or more at 0.05 (a centring or
        degrees-of-freedom error) fails on about 98% of seeds (a multinomial
        simulation by the reviewer: 0.07 fails on 0.67, 0.075 on 0.90, 0.08 on
        0.98 of seeds); this check is seeded and has that power only.
        """
        reps = 2000
        limit = float(ChiSquare(2).quantile(0.999))
        expect = (0.05 * reps, 0.45 * reps, 0.5 * reps)
        for p, n, r in ((2, 4, 6),):
            counts = [0, 0, 0]
            for v in self._pvalues(p, n, r, reps, seed=100 + p):
                counts[0 if v <= 0.05 + 1e-9 else (1 if v <= 0.5 + 1e-9 else 2)] += 1
            stat = sum((c - e) ** 2 / e for c, e in zip(counts, expect, strict=True))
            self.assertLess(stat, limit, (p, n, r, counts))


class TestInversePrediction(unittest.TestCase):
    """The inverse prediction against central differences of a test solver."""

    @staticmethod
    def _solve_x(
        gain: list[list[float]],
        offset: list[float],
        y0: list[float],
        w: list[list[float]],
    ) -> list[float]:
        """Solve ``min (y0 - b - G x)' W (y0 - b - G x)`` by the normal equations.

        Args:
            gain: Gain matrix.
            offset: Offsets.
            y0: Reading.
            w: Weights.

        Returns:
            The solution ``x``.

        """
        p, q = len(gain), len(gain[0])
        a = [
            [
                sum(
                    gain[i][k] * w[i][j] * gain[j][m]
                    for i in range(p)
                    for j in range(p)
                )
                for m in range(q)
            ]
            for k in range(q)
        ]
        rhs = [
            sum(
                gain[i][k] * w[i][j] * (y0[j] - offset[j])
                for i in range(p)
                for j in range(p)
            )
            for k in range(q)
        ]
        return solve(a, rhs)

    def _expected_cov(
        self,
        fit_gain: list[list[float]],
        fit_off: list[float],
        cov_theta: list[list[float]],
        y0: list[float],
        sigma0: list[list[float]],
        w: list[list[float]],
    ) -> tuple[list[float], list[list[float]]]:
        """Return the estimate and its covariance by central differences.

        Args:
            fit_gain: Gain.
            fit_off: Offset.
            cov_theta: Covariance of the stacked coefficients.
            y0: New reading.
            sigma0: Covariance of the reading.
            w: Weights.

        Returns:
            ``x`` and ``J C J' + M S0 M'`` from numerical derivatives.

        """
        p, q = len(fit_gain), len(fit_gain[0])
        x = self._solve_x(fit_gain, fit_off, y0, w)
        h = 1e-6
        cols: list[list[float]] = []
        for a in range(p):
            for k in range(q + 1):
                vals = []
                for sign in (1.0, -1.0):
                    g2 = [row[:] for row in fit_gain]
                    o2 = fit_off[:]
                    if k < q:
                        g2[a][k] += sign * h
                    else:
                        o2[a] += sign * h
                    vals.append(self._solve_x(g2, o2, y0, w))
                cols.append([(u - v) / (2 * h) for u, v in zip(*vals, strict=True)])
        jac = [[cols[c][i] for c in range(len(cols))] for i in range(q)]
        mcols = []
        for a in range(p):
            yp, ym = y0[:], y0[:]
            yp[a] += h
            ym[a] -= h
            xp = self._solve_x(fit_gain, fit_off, yp, w)
            xm = self._solve_x(fit_gain, fit_off, ym, w)
            mcols.append([(u - v) / (2 * h) for u, v in zip(xp, xm, strict=True)])
        m = [[mcols[a][i] for a in range(p)] for i in range(q)]

        def quad(left: list[list[float]], s: list[list[float]]) -> list[list[float]]:
            """Return ``L S L'`` for a matrix ``L`` and a covariance ``S``."""
            return [
                [
                    sum(
                        left[i][a] * s[a][b] * left[k][b]
                        for a in range(len(s))
                        for b in range(len(s))
                    )
                    for k in range(q)
                ]
                for i in range(q)
            ]

        c1, c2 = quad(jac, cov_theta), quad(m, sigma0)
        return x, [[c1[i][k] + c2[i][k] for k in range(q)] for i in range(q)]

    def _check(self, p: int, q: int, seed: int) -> None:
        """Compare covariance and estimate for one shape.

        Args:
            p: Channels.
            q: Quantities.
            seed: Seed of the data.

        """
        reps = [5, 6, 7, 5, 6, 5, 7]
        xs, groups, _, _ = make_data(
            seed, p, q, reps, [0.1, 0.2, 0.15, 0.3, 0.1, 0.2, 0.25]
        )
        fit = separate_covariance_fit(xs, groups)
        sigma0 = [[0.02 if a == b else 0.004 for b in range(p)] for a in range(p)]
        y0 = [0.7 + 0.3 * a for a in range(p)]
        inv = separate_gain_inverse_prediction(fit, y0, sigma0)
        if p == q:
            w = [[1.0 if a == b else 0.0 for b in range(p)] for a in range(p)]
        else:
            w = inverse(sigma0)
        x, cov = self._expected_cov(
            [list(r) for r in fit.gain],
            list(fit.offset),
            [list(r) for r in fit.covariance],
            y0,
            sigma0,
            w,
        )
        for u, v in zip(inv.x, x, strict=True):
            self.assertLess(rel(u, v), 1e-9)
        self.assertLess(close_matrix(inv.covariance, cov, 0.0), 1e-6)
        self.assertEqual(inv.dof, 0)
        self.assertAlmostEqual(
            inv.region_radius_squared(0.95),
            float(ChiSquare(q).quantile(0.95)),
            delta=1e-9,
        )

    def test_square_gain_matches_central_differences(self) -> None:
        """P = q = 2: covariance of x from finite differences, relative 1e-6."""
        self._check(2, 2, 17)

    def test_more_channels_than_quantities_matches_central_differences(self) -> None:
        """P = 3, q = 1: weights Sigma0^-1, relative 1e-6."""
        self._check(3, 1, 19)

    def test_mean_of_new_readings_uses_stated_or_estimated_covariance(self) -> None:
        """M readings: covariance Sigma0 / m stated, or S / m from the readings."""
        xs, groups, _, _ = make_data(40, 2, 2, [5, 6, 7, 5, 6, 5], [0.1] * 6)
        fit = separate_covariance_fit(xs, groups)
        new = [[0.5, 1.0], [0.7, 1.2], [0.4, 0.9], [0.6, 1.3], [0.55, 1.05]]
        mean = [sum(r[c] for r in new) / 5 for c in range(2)]
        s = sample_cov(new)
        est = separate_gain_inverse_prediction(fit, new_readings=new)
        direct = separate_gain_inverse_prediction(
            fit, mean, [[v / 5 for v in row] for row in s]
        )
        for u, v in zip(est.x, direct.x, strict=True):
            self.assertLess(rel(u, v), 1e-12)
        self.assertLess(close_matrix(est.covariance, direct.covariance, 0), 1e-10)
        stated = separate_gain_inverse_prediction(
            fit, new_readings=new, new_covariance=[[0.05, 0.0], [0.0, 0.08]]
        )
        direct2 = separate_gain_inverse_prediction(
            fit, mean, [[0.01, 0.0], [0.0, 0.016]]
        )
        self.assertLess(close_matrix(stated.covariance, direct2.covariance, 0), 1e-10)
        # fewer readings than channels + 1: the sample covariance is singular
        with self.assertRaisesRegex(ValueError, "singular"):
            separate_gain_inverse_prediction(fit, new_readings=new[:2])

    def test_inverse_prediction_refusals(self) -> None:
        """Both or neither input, wrong shapes and non-finite values raise."""
        xs, groups, _, _ = make_data(41, 2, 2, [5, 6, 7, 5, 6], [0.1] * 5)
        fit = separate_covariance_fit(xs, groups)
        sig = [[0.01, 0.0], [0.0, 0.01]]
        with self.assertRaises(ValueError):
            separate_gain_inverse_prediction(fit)
        with self.assertRaises(ValueError):
            separate_gain_inverse_prediction(
                fit, [1.0, 1.0], sig, new_readings=[[1.0, 1.0]] * 3
            )
        with self.assertRaises(ValueError):
            separate_gain_inverse_prediction(fit, [1.0, 1.0])
        with self.assertRaises(ValueError):
            separate_gain_inverse_prediction(fit, [1.0], sig)
        with self.assertRaises(ValueError):
            separate_gain_inverse_prediction(fit, [float("nan"), 1.0], sig)
        with self.assertRaises(ValueError):
            separate_gain_inverse_prediction(
                fit, [1.0, 1.0], [[float("inf"), 0.0], [0.0, 0.01]]
            )
        with self.assertRaises(ValueError):
            separate_gain_inverse_prediction(
                fit, new_readings=[[1.0, 1.0, 1.0]] * 4, new_covariance=sig
            )


class TestCoverage(unittest.TestCase):
    """Seeded coverage of the stated covariance, known and estimated weights."""

    DESIGN = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)
    SDS = (0.05, 0.1, 0.2, 0.4, 0.8, 1.6)

    def _study(self, weights: str, r: int, reps: int, seed: int):  # noqa: ANN202
        """Run the scalar study with heteroscedastic standards.

        Args:
            weights: Weight mode.
            r: Replicates per standard.
            reps: Replications.
            seed: Seed.

        Returns:
            The study.

        """
        return separate_covariance_coverage_study(
            [[2.0]],
            [0.5],
            self.DESIGN,
            [2.5],
            [[[s * s]] for s in self.SDS],
            r,
            [[0.01]],
            replications=reps,
            weights=weights,
            seed=seed,
        )

    def test_known_weights_cover_at_the_nominal_level(self) -> None:
        """Known covariances: the Wald region is exact, anchored to 0.95 (4 MCSE)."""
        reps = 400
        st = self._study("known", 5, reps, 11)
        mcse = math.sqrt(0.95 * 0.05 / reps)
        self.assertLess(abs(st.coefficient_coverage - 0.95), 4.0 * mcse)
        tol = 4.0 * math.sqrt(2.0 / (reps - 1))
        for v in st.variance_ratio:
            self.assertLess(abs(v - 1.0), tol)
        self.assertEqual(st.weights, "known")
        self.assertEqual(st.replicates, (5,) * 6)

    def test_estimated_weights_understate_with_few_replicates(self) -> None:
        """Regression guard of the simulation: r = 3 and 5 cover far below 0.95.

        This records the measured understatement of the covariance that treats
        the estimated weights as known (run seed 11, 400 replications); it is
        not a theorem. The slope variance is more than twice the stated one at
        r = 3 and the Wald region of the coefficients covers less than 0.70.
        """
        reps = 400
        low = self._study("estimated", 3, reps, 11)
        mid = self._study("estimated", 5, reps, 11)
        mcse = math.sqrt(0.5 * 0.5 / reps)
        self.assertLess(low.coefficient_coverage, 0.70)
        self.assertGreater(0.95 - low.coefficient_coverage, 10.0 * mcse)
        self.assertGreater(low.variance_ratio[0], 2.0)
        self.assertLess(mid.coefficient_coverage, 0.88)
        self.assertGreater(mid.variance_ratio[0], 1.3)
        # the understatement shrinks with more replicates
        self.assertLess(low.coefficient_coverage, mid.coefficient_coverage)

    def test_estimated_weights_approach_nominal_with_many_replicates(self) -> None:
        """Regression guard: r = 30 covers 0.88 to 0.98, ratio near 1 (seed 11)."""
        st = self._study("estimated", 30, 300, 11)
        self.assertGreater(st.coefficient_coverage, 0.88)
        self.assertLess(st.coefficient_coverage, 0.98)
        for v in st.variance_ratio:
            self.assertLess(abs(v - 1.0), 0.35)

    def test_pooling_unequal_covariances_undercovers(self) -> None:
        """Regression guard: pooling spreads that differ by 32 times undercovers."""
        st = self._study("pooled", 10, 300, 11)
        self.assertLess(st.coefficient_coverage, 0.93)

    def test_two_channel_known_weights_cover_nominally(self) -> None:
        """P = 2, q = 1, known covariances: 4 MCSE window around 0.95."""
        reps = 150
        covs = [[[0.04, 0.01], [0.01, 0.09]], [[0.16, 0.0], [0.0, 0.04]]] * 2 + [
            [[0.09, -0.02], [-0.02, 0.05]]
        ]
        st = separate_covariance_coverage_study(
            [[1.5], [-0.5]],
            [0.2, 0.1],
            [0.0, 1.0, 2.0, 3.0, 4.0],
            [1.5],
            covs,
            [4, 5, 6, 4, 5],
            [[0.05, 0.0], [0.0, 0.05]],
            replications=reps,
            weights="known",
            seed=5,
        )
        mcse = math.sqrt(0.95 * 0.05 / reps)
        self.assertLess(abs(st.coefficient_coverage - 0.95), 4.0 * mcse)
        self.assertEqual(len(st.variance_ratio), 4)

    def test_study_validation(self) -> None:
        """Bad weights name, replicates, level and replications are refused."""
        kw = dict(replications=20, seed=1)
        args = (
            [[2.0]],
            [0.5],
            self.DESIGN,
            [2.5],
            [[[s * s]] for s in self.SDS],
            5,
            [[0.01]],
        )
        with self.assertRaises(ValueError):
            separate_covariance_coverage_study(*args, weights="bogus", **kw)
        with self.assertRaises(ValueError):
            separate_covariance_coverage_study(*args, level=float("nan"), **kw)
        with self.assertRaises(ValueError):
            separate_covariance_coverage_study(*args, replications=5, seed=1)
        with self.assertRaises(TypeError):
            separate_covariance_coverage_study(*args, replications=20.0, seed=1)
        bad = list(args)
        bad[5] = 1
        with self.assertRaises(ValueError):
            separate_covariance_coverage_study(*bad, **kw)
        bad[5] = [5, 5]
        with self.assertRaises(ValueError):
            separate_covariance_coverage_study(*bad, **kw)
        bad[5] = 5
        bad[4] = [[[0.01]]]
        with self.assertRaises(ValueError):
            separate_covariance_coverage_study(*bad, **kw)

    def test_same_seed_reproduces(self) -> None:
        """The same seed gives the same shares."""
        a = self._study("estimated", 5, 40, 3)
        b = self._study("estimated", 5, 40, 3)
        self.assertEqual(a.coefficient_coverage, b.coefficient_coverage)
        self.assertEqual(a.variance_ratio, b.variance_ratio)


if __name__ == "__main__":
    unittest.main()
