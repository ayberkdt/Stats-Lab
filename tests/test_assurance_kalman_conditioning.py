"""Conditioning assurance for the Kalman filter, RTS smoother and particle filter.

References are the exact joint-Gaussian posterior of the whole state path,
computed in ``fractions.Fraction`` arithmetic on the float inputs: the prior of
``(x_0, ..., x_T)`` is propagated through the dynamics, conditioned on the
observed entries by one linear solve, and nothing of the library is used. The
three checked behaviours are

* a noise variance far below the rounding of ``H P H'`` (``R = 1e-30``) must
  not corrupt the small filtered variance, and the loss that remains for a
  diffuse prior must be recorded and warned about;
* the RTS smoother must accept a singular predicted covariance (a state with
  no prior variance and no process noise) and still refuse an indefinite one;
* the bootstrap particle filter must name the steps at which its weights
  collapsed to fewer than two effective particles and warn.

Fixed tolerances (chosen before the fix): ``STATE_RTOL`` for filtered and
smoothed means and covariances against the exact solution, relative to the
largest of the entry and the marginal scale.
"""

from __future__ import annotations

import dataclasses
import math
import unittest
import warnings
from fractions import Fraction

from uncertis.inverse.filtering import (
    KalmanConditioningWarning,
    LinearGaussianStateSpace,
    ParticleDegeneracyWarning,
    bootstrap_particle_filter,
    kalman_filter,
    rts_smoother,
)

STATE_RTOL = 1e-10
SMOOTHER_RTOL = 1e-11

F = [[1.0, 1.0], [0.0, 1.0]]
Q = [[0.1, 0.05], [0.05, 0.2]]
H = [[1.0, 0.0]]
YS = [[1.0], [2.1], None, [3.9], [5.2], [5.8]]


def _frac(matrix):
    """Return a nested list of exact ``Fraction`` entries."""
    return [[Fraction(v) for v in row] for row in matrix]


def _mul(a, b):
    """Return the exact product of two Fraction matrices."""
    return [
        [
            sum(x * y for x, y in zip(row, col, strict=True))
            for col in zip(*b, strict=True)
        ]
        for row in a
    ]


def _transpose(a):
    """Return the transpose of a Fraction matrix."""
    return [list(col) for col in zip(*a, strict=True)]


def _solve(a, b):
    """Return ``a^-1 b`` by exact Gauss-Jordan elimination."""
    n = len(a)
    aug = [list(a[i]) + list(b[i]) for i in range(n)]
    for col in range(n):
        pivot = next(r for r in range(col, n) if aug[r][col] != 0)
        aug[col], aug[pivot] = aug[pivot], aug[col]
        scale = aug[col][col]
        aug[col] = [v / scale for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [x - factor * y for x, y in zip(aug[r], aug[col], strict=True)]
    return [row[n:] for row in aug]


def exact_posterior(f, q, h, r, m0, p0, ys):
    """Return the exact posterior mean and covariance of ``x_0..x_T``.

    The result lists the stacked mean (length ``n (T + 1)``) and the full
    covariance as Fractions.
    """
    f, q, h, r, p0 = map(_frac, (f, q, h, r, p0))
    n = len(f)
    steps = len(ys)
    size = n * (steps + 1)
    mean = [Fraction(0)] * size
    cov = [[Fraction(0)] * size for _ in range(size)]
    mean[:n] = [Fraction(v) for v in m0]
    for i in range(n):
        for j in range(n):
            cov[i][j] = p0[i][j]
    for k in range(1, steps + 1):
        a, b = (k - 1) * n, k * n
        prev = [mean[a + j] for j in range(n)]
        for i in range(n):
            mean[b + i] = sum(f[i][j] * prev[j] for j in range(n))
        for j in range(k):
            block = _mul(f, [row[j * n : (j + 1) * n] for row in cov[a : a + n]])
            for i in range(n):
                for c in range(n):
                    cov[b + i][j * n + c] = block[i][c]
                    cov[j * n + c][b + i] = block[i][c]
        corner = _mul(
            _mul(f, [row[a : a + n] for row in cov[a : a + n]]), _transpose(f)
        )
        for i in range(n):
            for c in range(n):
                cov[b + i][b + c] = corner[i][c] + q[i][c]
    observed = [k for k in range(steps) if ys[k] is not None]
    m = len(h)
    rows = []
    resid = []
    for k in observed:
        for i in range(m):
            row = [Fraction(0)] * size
            for j in range(n):
                row[(k + 1) * n + j] = h[i][j]
            rows.append(row)
            resid.append(Fraction(ys[k][i]))
    hc = _mul(rows, cov)
    s = _mul(hc, _transpose(rows))
    for a_idx, k1 in enumerate(observed):
        for b_idx, k2 in enumerate(observed):
            if k1 == k2:
                for i in range(m):
                    for j in range(m):
                        s[a_idx * m + i][b_idx * m + j] += r[i][j]
    innovation = [
        [resid[i] - sum(rows[i][j] * mean[j] for j in range(size))]
        for i in range(len(rows))
    ]
    gain_t = _solve(s, hc)
    shift = _solve(s, innovation)
    post_mean = [
        mean[i] + sum(hc[j][i] * shift[j][0] for j in range(len(rows)))
        for i in range(size)
    ]
    post_cov = [
        [
            cov[i][c] - sum(hc[j][i] * gain_t[j][c] for j in range(len(rows)))
            for c in range(size)
        ]
        for i in range(size)
    ]
    return post_mean, post_cov


def state_error(state, mean, cov, n, offset):
    """Return the largest relative deviation of a state from the exact block.

    A component with zero exact mean and variance is compared in absolute
    terms.
    """
    worst = 0.0
    for i in range(n):
        scale = abs(mean[offset + i]) + math.sqrt(
            float(abs(cov[offset + i][offset + i]))
        )
        scale = float(scale) or 1.0
        worst = max(
            worst, float(abs(Fraction(state.mean[i]) - mean[offset + i])) / scale
        )
        diag = float(abs(cov[offset + i][offset + i])) or 1.0
        for j in range(n):
            exact = cov[offset + i][offset + j]
            worst = max(
                worst, float(abs(Fraction(state.covariance[i][j]) - exact)) / diag
            )
    return worst


def make_model(f, q, h, r, p0):
    """Return the linear-Gaussian model with a zero initial mean."""
    return LinearGaussianStateSpace(f, q, h, r, [0.0] * len(f), p0)


class TinyNoiseTests(unittest.TestCase):
    """A noise variance below the rounding of ``H P H'`` must not cost digits."""

    def check(self, noise):
        """Return the final filtered error against the exact posterior."""
        p0 = [[1.0, 0.0], [0.0, 1.0]]
        model = make_model(F, Q, H, [[noise]], p0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = kalman_filter(model, YS)
        mean, cov = exact_posterior(F, Q, H, [[noise]], [0.0, 0.0], p0, YS)
        error = state_error(result.filtered[-1], mean, cov, 2, 2 * len(YS))
        return result, error

    def test_noise_1e_30_keeps_the_small_variance(self):
        """``R = 1e-30``: the filtered variance of the observed state is exact."""
        result, error = self.check(1e-30)
        self.assertLess(error, STATE_RTOL)
        self.assertLess(result.min_noise_ratio, 1e-30)
        self.assertTrue(result.information_form_steps)
        self.assertEqual(result.degraded_steps, ())

    def test_noise_1e_20_keeps_the_small_variance(self):
        """``R = 1e-20``: the same, where the loss is still a fraction of a digit."""
        result, error = self.check(1e-20)
        self.assertLess(error, STATE_RTOL)
        self.assertTrue(result.information_form_steps)

    def test_noise_1e_12_is_untouched(self):
        """``R = 1e-12`` (ratio above ``2**-53``) takes the covariance form."""
        result, error = self.check(1e-12)
        self.assertLess(error, STATE_RTOL)
        self.assertEqual(result.information_form_steps, ())
        self.assertEqual(result.degraded_steps, ())


class OrdinaryRunTests(unittest.TestCase):
    """Well-conditioned runs record the ratio and stay silent."""

    def test_ordinary_run_matches_exact_and_is_silent(self):
        """``P_0 = I``, ``R = 0.5``: exact to rounding, no warning, no steps listed."""
        p0 = [[1.0, 0.0], [0.0, 1.0]]
        model = make_model(F, Q, H, [[0.5]], p0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = kalman_filter(model, YS)
        mean, cov = exact_posterior(F, Q, H, [[0.5]], [0.0, 0.0], p0, YS)
        self.assertLess(state_error(result.filtered[-1], mean, cov, 2, 12), 1e-14)
        self.assertEqual(result.information_form_steps, ())
        self.assertEqual(result.degraded_steps, ())
        self.assertGreater(result.min_noise_ratio, 0.01)
        self.assertLessEqual(result.min_noise_ratio, 1.0)

    def test_all_missing_records_no_ratio(self):
        """Without an observation the ratio is ``None`` and nothing is listed."""
        model = make_model(F, Q, H, [[0.5]], [[1.0, 0.0], [0.0, 1.0]])
        result = kalman_filter(model, [None, None])
        self.assertIsNone(result.min_noise_ratio)
        self.assertEqual(result.degraded_steps, ())

    def test_mixed_scale_states_do_not_warn(self):
        """States of scale 1e9 and 1e-9 are a change of units, not ill-conditioning."""
        f = [[1.0, 1e18], [0.0, 1.0]]
        q = [[1e17, 0.0], [0.0, 1e-19]]
        h = [[1e-9, 0.0]]
        p0 = [[1e18, 0.0], [0.0, 1e-18]]
        model = make_model(f, q, h, [[0.5]], p0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = kalman_filter(model, [[1.0], [2.0], [3.0]])
        self.assertEqual(result.degraded_steps, ())


class DiffusePriorTests(unittest.TestCase):
    """The loss that no update form removes must be recorded and warned about."""

    def run_diffuse(self, scale):
        """Return the result and the caught warnings for ``P_0 = scale I``."""
        p0 = [[scale, 0.0], [0.0, scale]]
        model = make_model(F, Q, H, [[0.5]], p0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = kalman_filter(model, YS)
        return result, [w for w in caught if w.category is KalmanConditioningWarning]

    def test_prior_1e12_warns_and_records_the_ratio(self):
        """``P_0 = 1e12 I`` (covariance error 1.4e-7 before): warning and ratio."""
        result, caught = self.run_diffuse(1e12)
        self.assertEqual(len(caught), 1)
        self.assertLess(result.min_noise_ratio, 1e-12)
        self.assertTrue(result.degraded_steps)
        self.assertIn("step", str(caught[0].message))

    def test_prior_1e30_warns_and_records_the_ratio(self):
        """``P_0 = 1e30 I`` (log-likelihood off by 0.23 before): warning and ratio."""
        result, caught = self.run_diffuse(1e30)
        self.assertEqual(len(caught), 1)
        self.assertLess(result.min_noise_ratio, 1e-30)
        self.assertTrue(result.degraded_steps)

    def test_moderate_prior_is_silent(self):
        """``P_0 = 1e4 I`` loses nothing visible and does not warn."""
        result, caught = self.run_diffuse(1e4)
        self.assertEqual(caught, [])
        self.assertEqual(result.degraded_steps, ())

    def test_singular_prediction_with_tiny_noise_warns(self):
        """No information form and ``R`` below the rounding of ``S``: warning."""
        p0 = [[1.0, 0.0], [0.0, 0.0]]
        model = make_model(
            [[1.0, 0.0], [0.0, 1.0]], [[0.0, 0.0], [0.0, 0.0]], H, [[1e-30]], p0
        )
        with self.assertWarns(KalmanConditioningWarning):
            result = kalman_filter(model, [[1.0], [2.0]])
        self.assertEqual(result.information_form_steps, ())
        self.assertTrue(result.degraded_steps)


class SmootherAfterDegradedPassTests(unittest.TestCase):
    """The backward pass must not turn a degraded forward pass into a clean result."""

    def forward(self, scale):
        """Return the forward record for ``P_0 = scale I`` with warnings silenced."""
        p0 = [[scale, 0.0], [0.0, scale]]
        model = make_model(F, Q, H, [[0.5]], p0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", KalmanConditioningWarning)
            return kalman_filter(model, YS)

    def test_singular_prediction_after_a_degraded_step_is_refused(self):
        """``P_0 = 1e30 I``: a smoothed covariance wrong by ``7e14`` was returned."""
        result = self.forward(1e30)
        self.assertTrue(result.degraded_steps)
        with self.assertRaisesRegex(ValueError, "lost digits"):
            rts_smoother(result)

    def test_smoothing_a_degraded_pass_warns(self):
        """``P_0 = 1e12 I``: the smoothed covariance is off by ``8e-4``; one warning."""
        result = self.forward(1e12)
        self.assertTrue(result.degraded_steps)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rts_smoother(result)
        relevant = [w for w in caught if w.category is KalmanConditioningWarning]
        self.assertEqual(len(relevant), 1)
        self.assertIn("inherit", str(relevant[0].message))

    def test_clean_pass_smooths_without_warning(self):
        """``P_0 = 1e4 I``: no degraded step, no warning from the smoother."""
        result = self.forward(1e4)
        self.assertEqual(result.degraded_steps, ())
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rts_smoother(result)


class SingularSmootherTests(unittest.TestCase):
    """The smoother gain is solved on the range of a singular predicted covariance."""

    def check(self, f, q, p0, ys, r=0.5):
        """Compare every smoothed state with the exact posterior."""
        model = make_model(f, q, H, [[r]], p0)
        result = kalman_filter(model, ys)
        smooth = rts_smoother(result)
        mean, cov = exact_posterior(f, q, H, [[r]], [0.0, 0.0], p0, ys)
        for k, state in enumerate(smooth.smoothed):
            self.assertLess(state_error(state, mean, cov, 2, 2 * k), SMOOTHER_RTOL)

    def test_known_second_state_with_identity_dynamics(self):
        """``P_0 = diag(1, 0)``, ``F = I``, ``Q = 0``: refused before."""
        self.check(
            [[1.0, 0.0], [0.0, 1.0]],
            [[0.0, 0.0], [0.0, 0.0]],
            [[1.0, 0.0], [0.0, 0.0]],
            [[1.0], [2.0], [1.5]],
        )

    def test_known_second_state_with_coupled_dynamics(self):
        """``F`` couples the states while the prior variance of the second is zero."""
        self.check(
            [[1.0, 0.5], [0.0, 1.0]],
            [[0.0, 0.0], [0.0, 0.0]],
            [[1.0, 0.0], [0.0, 0.0]],
            [[1.0], [2.0], [1.5], [0.7]],
        )

    def test_process_noise_in_one_direction_only(self):
        """``Q`` of rank one with ``P_0`` of rank one: the prediction stays singular."""
        self.check(
            [[1.0, 0.0], [0.0, 1.0]],
            [[0.3, 0.0], [0.0, 0.0]],
            [[1.0, 0.0], [0.0, 0.0]],
            [[1.0], [2.0], None, [1.5]],
        )

    def test_indefinite_predicted_covariance_is_refused(self):
        """A negative eigenvalue beyond rounding is refused, naming the cause."""
        model = make_model(
            [[1.0, 0.0], [0.0, 1.0]],
            [[0.1, 0.0], [0.0, 0.1]],
            H,
            [[0.5]],
            [[1.0, 0.0], [0.0, 1.0]],
        )
        result = kalman_filter(model, [[1.0], [2.0]])
        bad = dataclasses.replace(
            result.predicted[1], covariance=((1.0, 0.0), (0.0, -1e-3))
        )
        broken = dataclasses.replace(result, predicted=(result.predicted[0], bad))
        with self.assertRaisesRegex(ValueError, "not positive semidefinite"):
            rts_smoother(broken)

    def test_cross_covariance_outside_the_range_is_refused(self):
        """A cross-covariance with a part in the null space has no valid gain."""
        model = make_model(
            [[1.0, 0.0], [0.0, 1.0]],
            [[0.0, 0.0], [0.0, 0.0]],
            H,
            [[0.5]],
            [[1.0, 0.0], [0.0, 0.0]],
        )
        result = kalman_filter(model, [[1.0], [2.0]])
        cross = (((1.0, 0.0), (0.0, 1.0)),) + result.cross_covariances[1:]
        broken = dataclasses.replace(result, cross_covariances=cross)
        with self.assertRaisesRegex(ValueError, "outside the range"):
            rts_smoother(broken)

    def test_positive_definite_smoother_is_unchanged(self):
        """An ordinary run smooths to the exact posterior as before."""
        self.check(F, Q, [[1.0, 0.0], [0.0, 1.0]], YS)


class ParticleDegeneracyTests(unittest.TestCase):
    """Weight collapse of the bootstrap filter must be named and warned about."""

    def test_tiny_noise_names_the_collapsed_steps(self):
        """``R = 1e-8``, ``N = 200``: ESS is 1 at five steps; they are listed."""
        model = make_model(F, Q, H, [[1e-8]], [[1.0, 0.0], [0.0, 1.0]])
        with self.assertWarns(ParticleDegeneracyWarning) as caught:
            result = bootstrap_particle_filter(model, YS, particles=200, seed=1)
        expected = tuple(
            k + 1 for k, ess in enumerate(result.effective_sample_sizes) if ess < 2.0
        )
        self.assertEqual(len(expected), 5)
        self.assertEqual(result.degenerate_steps, expected)
        self.assertIn("no meaning", str(caught.warning))

    def test_well_conditioned_run_is_silent(self):
        """``R = 0.5``: no collapsed step, no warning."""
        model = make_model(F, Q, H, [[0.5]], [[1.0, 0.0], [0.0, 1.0]])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = bootstrap_particle_filter(model, YS, particles=400, seed=3)
        self.assertEqual(result.degenerate_steps, ())


if __name__ == "__main__":
    unittest.main()
