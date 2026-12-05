"""Tests for non-additive smoothers and cross-reading correlation builders.

Work package 11 of the measurement roadmap has no stored fixture for these
additions. Every expected number is a closed form recomputed in the test or an
independent route: the additive cubature, fifth-degree cubature and unscented
smoothers (a different code path that the augmented smoother must reproduce
when the noise enters additively), the linear Kalman filter and
Rauch-Tung-Striebel smoother, a dense Gaussian conditioning on all
observations, a grid reference for the exact smoothing densities of a scalar
nonlinear model with state-dependent noise scales, a Markov-recursion
construction of the correlation matrices, and seeded simulation within a few
Monte Carlo standard errors. Test names start with ``wp11i``.

References:
    [EQ-MEAS-FUS-060], [EQ-MEAS-FUS-061], [EQ-MEAS-FUS-062],
    [EQ-MEAS-FUS-063], [EQ-MEAS-FUS-041], [EQ-MEAS-FUS-044],
    [REF-SARKKA-2012-BOOKLET].

"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable, Sequence

from uncertis.measurement import (
    ar1_correlation,
    ar1_index_covariance,
    augmented_transform,
    correlated_gls_fusion,
    cubature5_rts_smoother,
    cubature_rts_smoother,
    exponential_correlation,
    exponential_decay_covariance,
    gaussian_rule,
    linear_kalman_filter,
    non_additive_kalman_filter,
    non_additive_rts_smoother,
    rts_smoother,
    unscented_rts_smoother,
)
from uncertis.numerics.linalg import cholesky, inverse_spd, symmetric_eigen

REL = 1e-12
Mat = list[list[float]]


def close(
    actual: float, expected: float, rel: float = REL, tiny: float = 1e-14
) -> bool:
    """Return whether two numbers agree to a relative tolerance.

    Args:
        actual: Computed value.
        expected: Reference value.
        rel: Relative tolerance.
        tiny: Absolute floor for references near zero.

    Returns:
        ``True`` if ``|actual - expected| <= rel |expected| + tiny``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    return abs(actual - expected) <= rel * abs(expected) + tiny


def worst_gap(a: Sequence[object], b: Sequence[object]) -> float:
    """Return the largest absolute difference between two nested numeric trees.

    Args:
        a: A nested tuple or list of numbers.
        b: A nested tuple or list of the same shape.

    Returns:
        The largest ``|a - b|`` over all leaves.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    worst = 0.0
    for u, v in zip(a, b, strict=True):
        if isinstance(u, (int, float)) and isinstance(v, (int, float)):
            worst = max(worst, abs(u - v))
        else:
            worst = max(worst, worst_gap(u, v))  # type: ignore[arg-type]
    return worst


# ----------------------------------------------------------------- test models

DT = 0.1


def pendulum(x: tuple[float, ...]) -> tuple[float, float]:
    """Return one Euler step of a pendulum, the nonlinear transition.

    Args:
        x: ``(angle, angular velocity)``.

    Returns:
        The next state without noise.

    References:
        [EQ-MEAS-FUS-041]. The map is a test model.

    """
    return (x[0] + DT * x[1], x[1] - DT * 9.81 * math.sin(x[0]))


def sine_observation(x: tuple[float, ...]) -> tuple[float]:
    """Return the nonlinear observation ``sin(angle)``.

    Args:
        x: ``(angle, angular velocity)``.

    Returns:
        A one-element tuple.

    References:
        [EQ-MEAS-FUS-041]. The map is a test model.

    """
    return (math.sin(x[0]),)


Q_PEND = ((1e-5, 0.0), (0.0, 4e-4))
R_PEND = ((0.01,),)
M_PEND = (1.0, 0.0)
P_PEND = ((0.01, 0.0), (0.0, 0.01))


def pendulum_data(seed: int, steps: int) -> list[tuple[float] | None]:
    """Simulate observations of the pendulum, with one missing step.

    Args:
        seed: Seed of the generator.
        steps: Number of observations.

    Returns:
        The observations ``y_1 .. y_T``; the fourth is ``None``.

    References:
        [EQ-MEAS-FUS-041]. Simulation of the test model.

    """
    gen = random.Random(seed)
    x = (gen.gauss(M_PEND[0], 0.1), gen.gauss(M_PEND[1], 0.1))
    data: list[tuple[float] | None] = []
    for k in range(steps):
        nxt = pendulum(x)
        x = (
            nxt[0] + gen.gauss(0.0, math.sqrt(Q_PEND[0][0])),
            nxt[1] + gen.gauss(0.0, math.sqrt(Q_PEND[1][1])),
        )
        data.append(None if k == 3 else (math.sin(x[0]) + gen.gauss(0.0, 0.1),))
    return data


# -------------------------------------------------------------- the rules


class RuleTests(unittest.TestCase):
    """Unit rules and the moments of an augmented transform."""

    def test_wp11i_rule_weights_and_second_moment(self) -> None:
        """Weights sum to one and the points have unit second moment."""
        for name in ("cubature", "unscented", "cubature5"):
            for n in (1, 2, 3):
                rule = gaussian_rule(name, n)
                self.assertTrue(close(sum(rule.mean_weights), 1.0), (name, n))
                for j in range(n):
                    second = sum(
                        w * p[j] * p[j]
                        for w, p in zip(
                            rule.covariance_weights, rule.points, strict=True
                        )
                    )
                    self.assertTrue(close(second, 1.0), (name, n, second))
        with self.assertRaises(ValueError):
            gaussian_rule("nope", 2)
        with self.assertRaises(ValueError):
            gaussian_rule("cubature", 0)

    def test_wp11i_product_scheme_is_exact_for_bilinear_in_noise(self) -> None:
        """``y = x (1 + q)``: mean m, variance (m^2 + P)(1 + Q) - m^2, cov P."""
        m, p, q = 0.7, 0.4, 0.3
        mean_exact = m
        var_exact = (m * m + p) * (1.0 + q) - m * m
        for name, extra in (
            ("cubature", {}),
            ("cubature5", {}),
            ("unscented", {"alpha": 1.0, "beta": 0.0, "kappa": 0.0}),
        ):
            mu, s, c = augmented_transform(
                lambda x, z: (x[0] * (1.0 + z[0]),),
                (m,),
                ((p,),),
                ((q,),),
                rule=name,
                **extra,
            )
            self.assertTrue(close(mu[0], mean_exact), name)
            self.assertTrue(close(s[0][0], var_exact), (name, s[0][0], var_exact))
            self.assertTrue(close(c[0][0], p), name)
        # With beta = 2 the centre carries covariance weight 2: the mean and the
        # cross-covariance stay exact (a linear dependence on x), the variance
        # of the interaction x q does not.
        mu, s, c = augmented_transform(
            lambda x, z: (x[0] * (1.0 + z[0]),),
            (m,),
            ((p,),),
            ((q,),),
            rule="unscented",
        )
        self.assertTrue(close(mu[0], mean_exact))
        self.assertTrue(close(c[0][0], p))
        self.assertGreater(abs(s[0][0] - var_exact), 1e-2)

    def test_wp11i_joint_scheme_degree_and_difference(self) -> None:
        """The joint fifth-degree rule is exact on ``x^2 q^2``; the cubature not."""
        m, p, q = 0.7, 0.4, 0.3
        # g = (x q)^2 has E = (m^2 + P) Q.
        exact = (m * m + p) * q

        def g(x: tuple[float, ...], z: tuple[float, ...]) -> tuple[float]:
            """Return ``(x q)^2``.

            References:
                [EQ-MEAS-FUS-060]. A test function.

            """
            return ((x[0] * z[0]) ** 2,)

        five, _, _ = augmented_transform(
            g, (m,), ((p,),), ((q,),), rule="cubature5", scheme="joint"
        )
        three, _, _ = augmented_transform(
            g, (m,), ((p,),), ((q,),), rule="cubature", scheme="joint"
        )
        prod, _, _ = augmented_transform(g, (m,), ((p,),), ((q,),), rule="cubature")
        self.assertTrue(close(five[0], exact))
        self.assertTrue(close(prod[0], exact))
        self.assertGreater(abs(three[0] - exact), 1e-3)

    def test_wp11i_refusals(self) -> None:
        """Unknown rule or scheme, an indefinite covariance and bad shapes."""
        ident = lambda x, z: (x[0] + z[0],)  # noqa: E731
        with self.assertRaises(ValueError):
            augmented_transform(ident, (0.0,), ((1.0,),), ((1.0,),), rule="x")
        with self.assertRaises(ValueError):
            augmented_transform(ident, (0.0,), ((1.0,),), ((1.0,),), scheme="x")
        with self.assertRaises(ValueError):
            augmented_transform(ident, (0.0,), ((-1.0,),), ((1.0,),))
        with self.assertRaises(ValueError):
            augmented_transform(ident, (0.0,), ((1.0, 0.0), (0.0, 1.0)), ((1.0,),))
        with self.assertRaises(ValueError):
            non_additive_kalman_filter(
                lambda x, q: x, lambda x, r: x, ((1.0,),), ((1.0,),), (0.0,),
                ((1.0,),), [],
            )  # fmt: skip
        with self.assertRaises(ValueError):
            non_additive_kalman_filter(
                lambda x, q: x, lambda x, r: x, ((1.0,),), ((1.0,),), (0.0,),
                ((1.0,),), [(1.0, 2.0)],
            )  # fmt: skip


# ----------------------------------------- additive noise gives the old filters


class AdditiveEqualityTests(unittest.TestCase):
    """Noise that enters additively reproduces the additive smoothers."""

    def _compare(
        self,
        rule: str,
        reference: Callable[..., object],
        extra: dict[str, float] | None = None,
    ) -> tuple[float, float, float]:
        """Return the largest differences of means, covariances and gains.

        Args:
            rule: Rule name of the augmented smoother.
            reference: The additive smoother of the same rule.
            extra: Unscented parameters for both.

        Returns:
            ``(mean gap, covariance gap, gain gap)`` of the smoothed results;
            the log-likelihood is asserted inside.

        References:
            [EQ-MEAS-FUS-061]. No mathematical equation is evaluated.

        """
        extra = extra or {}
        data = pendulum_data(5, 30)

        def f(x: tuple[float, ...], q: tuple[float, ...]) -> tuple[float, float]:
            """Return ``f(x) + q``.

            References:
                [EQ-MEAS-FUS-061]. A test map.

            """
            base = pendulum(x)
            return (base[0] + q[0], base[1] + q[1])

        def h(x: tuple[float, ...], r: tuple[float, ...]) -> tuple[float]:
            """Return ``h(x) + r``.

            References:
                [EQ-MEAS-FUS-061]. A test map.

            """
            return (math.sin(x[0]) + r[0],)

        ours = non_additive_rts_smoother(
            f, h, Q_PEND, R_PEND, M_PEND, P_PEND, data, rule=rule, **extra
        )
        ref = reference(
            pendulum, sine_observation, Q_PEND, R_PEND, M_PEND, P_PEND, data, **extra
        )
        self.assertTrue(
            close(ours.log_likelihood, ref.log_likelihood),  # type: ignore[attr-defined]
            (ours.log_likelihood, ref.log_likelihood),  # type: ignore[attr-defined]
        )
        filt = non_additive_kalman_filter(
            f, h, Q_PEND, R_PEND, M_PEND, P_PEND, data, rule=rule, **extra
        )
        self.assertLess(
            worst_gap(filt.filtered_means, ref.filtered_means),  # type: ignore[attr-defined]
            1e-12,
        )
        return (
            worst_gap(ours.smoothed_means, ref.smoothed_means),  # type: ignore[attr-defined]
            worst_gap(ours.smoothed_covariances, ref.smoothed_covariances),  # type: ignore[attr-defined]
            worst_gap(ours.gains, ref.gains),  # type: ignore[attr-defined]
        )

    def test_wp11i_additive_equals_cubature(self) -> None:
        """Third-degree rule: pendulum, 30 steps with a missing one, 1e-12."""
        for gap in self._compare("cubature", cubature_rts_smoother):
            self.assertLess(gap, 1e-12)

    def test_wp11i_additive_equals_fifth_degree(self) -> None:
        """Fifth-degree rule: the same model and the same tolerance."""
        for gap in self._compare("cubature5", cubature5_rts_smoother):
            self.assertLess(gap, 1e-12)

    def test_wp11i_additive_equals_unscented(self) -> None:
        """Unscented rule, default and a non-default alpha, beta and kappa."""
        for extra in (
            {},
            {"alpha": 0.7, "beta": 2.0, "kappa": 1.0},
            {"alpha": 1.0, "beta": 0.0, "kappa": 0.0},
        ):
            for gap in self._compare("unscented", unscented_rts_smoother, extra):
                self.assertLess(gap, 1e-12, extra)

    def test_wp11i_additive_noise_of_other_dimension(self) -> None:
        """One process noise on the velocity and two observation noises.

        ``f = f0(x) + (0, q)`` has the additive covariance ``diag(0, Q_22)`` and
        ``h = sin(x_1) + r_1 + r_2`` the additive variance ``R_1 + R_2``.
        """
        data = pendulum_data(9, 20)
        q_one = ((4e-4,),)
        r_two = ((0.004, 0.001), (0.001, 0.006))
        ours = non_additive_rts_smoother(
            lambda x, q: (pendulum(x)[0], pendulum(x)[1] + q[0]),
            lambda x, r: (math.sin(x[0]) + r[0] + r[1],),
            q_one,
            r_two,
            M_PEND,
            P_PEND,
            data,
        )
        r_eff = ((0.004 + 0.006 + 2 * 0.001,),)
        ref = cubature_rts_smoother(
            pendulum,
            sine_observation,
            ((0.0, 0.0), (0.0, 4e-4)),
            r_eff,
            M_PEND,
            P_PEND,
            data,
        )
        self.assertLess(worst_gap(ours.smoothed_means, ref.smoothed_means), 1e-12)
        self.assertLess(
            worst_gap(ours.smoothed_covariances, ref.smoothed_covariances), 1e-12
        )
        self.assertTrue(close(ours.log_likelihood, ref.log_likelihood))

    def test_wp11i_joint_scheme_is_not_the_additive_filter(self) -> None:
        """The booklet's joint form differs from the additive one on a nonlinear f."""
        data = pendulum_data(5, 30)
        joint = non_additive_kalman_filter(
            lambda x, q: (pendulum(x)[0] + q[0], pendulum(x)[1] + q[1]),
            lambda x, r: (math.sin(x[0]) + r[0],),
            Q_PEND,
            R_PEND,
            M_PEND,
            P_PEND,
            data,
            scheme="joint",
        )
        ref = non_additive_kalman_filter(
            lambda x, q: (pendulum(x)[0] + q[0], pendulum(x)[1] + q[1]),
            lambda x, r: (math.sin(x[0]) + r[0],),
            Q_PEND,
            R_PEND,
            M_PEND,
            P_PEND,
            data,
        )
        self.assertGreater(worst_gap(joint.filtered_means, ref.filtered_means), 1e-6)
        self.assertLess(worst_gap(joint.filtered_means, ref.filtered_means), 0.05)


# ------------------------------------------------------------ linear models


def mat_mul(a: Mat, b: Mat) -> Mat:
    """Return ``a b``.

    Args:
        a: Left factor.
        b: Right factor.

    Returns:
        The product.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    return [
        [sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))]
        for i in range(len(a))
    ]


def mat_t(a: Mat) -> Mat:
    """Return the transpose.

    Args:
        a: A matrix.

    Returns:
        ``a'``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    return [list(r) for r in zip(*a, strict=True)]


def mat_add(a: Mat, b: Mat) -> Mat:
    """Return ``a + b``.

    Args:
        a: A matrix.
        b: A matrix of the same shape.

    Returns:
        The sum.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    return [
        [x + y for x, y in zip(r, s, strict=True)] for r, s in zip(a, b, strict=True)
    ]


def dense_smoother(
    a: Mat, g: Mat, q: Mat, c: Mat, h: Mat, r: Mat, m0: list[float], p0: Mat,
    ys: list[float],
) -> tuple[list[list[float]], list[Mat]]:  # fmt: skip
    """Condition the joint Gaussian of ``x_0 .. x_T`` on all observations.

    The model is ``x_k = A x_(k-1) + G q``, ``y_k = C x_k + H r`` with scalar
    ``y``. The joint covariance is built from the propagated blocks and the
    posterior by the conditioning formulas, with no recursion.

    Args:
        a: Transition ``A``.
        g: Noise input ``G``.
        q: Noise covariance ``Q``.
        c: Observation row ``C`` (1 x n).
        h: Noise input ``H`` (1 x n_r).
        r: Observation-noise covariance ``R``.
        m0: Initial mean.
        p0: Initial covariance.
        ys: Observations ``y_1 .. y_T``.

    Returns:
        Smoothed means and covariances of ``x_0 .. x_T``.

    References:
        [EQ-MEAS-FUS-061]. Standard Gaussian conditioning, used as an
        independent route.

    """
    n, steps = len(a), len(ys)
    qx = mat_mul(mat_mul(g, q), mat_t(g))
    diag: list[Mat] = [p0]
    for _ in range(steps):
        diag.append(mat_add(mat_mul(mat_mul(a, diag[-1]), mat_t(a)), qx))
    mean = [m0]
    for _ in range(steps):
        mean.append([sum(a[i][j] * mean[-1][j] for j in range(n)) for i in range(n)])
    size = n * (steps + 1)
    big = [[0.0] * size for _ in range(size)]
    for j in range(steps + 1):
        power = [[1.0 if i == k else 0.0 for k in range(n)] for i in range(n)]
        for k in range(j, steps + 1):
            block = mat_mul(power, diag[j])
            for u in range(n):
                for v in range(n):
                    big[k * n + u][j * n + v] = block[u][v]
                    big[j * n + v][k * n + u] = block[u][v]
            power = mat_mul(a, power)
    sel = [[0.0] * size for _ in range(steps)]
    for k in range(steps):
        for u in range(n):
            sel[k][(k + 1) * n + u] = c[0][u]
    noise_var = mat_mul(mat_mul(h, r), mat_t(h))[0][0]
    cov_xy = mat_mul(big, mat_t(sel))
    cov_yy = mat_mul(mat_mul(sel, big), mat_t(sel))
    for k in range(steps):
        cov_yy[k][k] += noise_var
    inv = inverse_spd(tuple(tuple(row) for row in cov_yy))
    gain = mat_mul(cov_xy, [list(row) for row in inv])
    flat_mean = [v for row in mean for v in row]
    y_mean = [sum(sel[k][j] * flat_mean[j] for j in range(size)) for k in range(steps)]
    resid = [ys[k] - y_mean[k] for k in range(steps)]
    post_mean = [
        flat_mean[i] + sum(gain[i][k] * resid[k] for k in range(steps))
        for i in range(size)
    ]
    post_cov = mat_add(big, [[-v for v in row] for row in mat_mul(gain, mat_t(cov_xy))])
    means = [post_mean[k * n : (k + 1) * n] for k in range(steps + 1)]
    covs = [
        [row[k * n : (k + 1) * n] for row in post_cov[k * n : (k + 1) * n]]
        for k in range(steps + 1)
    ]
    return means, covs


class LinearModelTests(unittest.TestCase):
    """On a linear model the smoother is the Rauch-Tung-Striebel smoother."""

    A = [[1.0, 0.1], [0.0, 0.95]]
    G = [[0.5, 0.2], [0.3, 1.0]]
    Q = [[0.02, 0.005], [0.005, 0.03]]
    C = [[1.0, 0.3]]
    H = [[1.0, 0.5]]
    R = [[0.03, 0.01], [0.01, 0.05]]
    M0 = [0.4, -0.2]
    P0 = [[0.5, 0.1], [0.1, 0.3]]

    def _data(self) -> list[float]:
        """Return seeded observations.

        Returns:
            Four observations.

        References:
            [EQ-MEAS-FUS-061]. Simulation of the test model.

        """
        gen = random.Random(21)
        return [0.1 * k + gen.gauss(0.0, 0.3) for k in range(1, 5)]

    def test_wp11i_linear_equals_dense_conditioning_and_rts(self) -> None:
        """Both rules and both schemes equal dense conditioning at 1e-10.

        The dense route builds the joint covariance of ``x_0 .. x_4`` and
        conditions on the four readings. The linear Kalman filter and the RTS
        smoother (with the equivalent additive covariances ``G Q G'`` and
        ``H R H'``) are the second route.
        """
        ys = self._data()
        means, covs = dense_smoother(
            self.A, self.G, self.Q, self.C, self.H, self.R, self.M0, self.P0, ys
        )
        qx = mat_mul(mat_mul(self.G, self.Q), mat_t(self.G))
        r_eff = ((mat_mul(mat_mul(self.H, self.R), mat_t(self.H))[0][0],),)
        run = linear_kalman_filter(
            self.A, self.C, qx, r_eff, self.M0, self.P0, [(y,) for y in ys]
        )
        ref = rts_smoother(self.A, run, self.M0, self.P0)
        self.assertLess(worst_gap(means, ref.means), 1e-10)
        self.assertLess(worst_gap(covs, ref.covariances), 1e-10)

        def f(x: tuple[float, ...], q: tuple[float, ...]) -> tuple[float, float]:
            """Return ``A x + G q``.

            References:
                [EQ-MEAS-FUS-061]. A linear test map.

            """
            return (
                self.A[0][0] * x[0]
                + self.A[0][1] * x[1]
                + self.G[0][0] * q[0]
                + self.G[0][1] * q[1],
                self.A[1][0] * x[0]
                + self.A[1][1] * x[1]
                + self.G[1][0] * q[0]
                + self.G[1][1] * q[1],
            )

        def h(x: tuple[float, ...], r: tuple[float, ...]) -> tuple[float]:
            """Return ``C x + H r``.

            References:
                [EQ-MEAS-FUS-061]. A linear test map.

            """
            return (
                self.C[0][0] * x[0]
                + self.C[0][1] * x[1]
                + self.H[0][0] * r[0]
                + self.H[0][1] * r[1],
            )

        for rule in ("cubature", "unscented", "cubature5"):
            for scheme in ("product", "joint"):
                out = non_additive_rts_smoother(
                    f,
                    h,
                    self.Q,
                    self.R,
                    self.M0,
                    self.P0,
                    [(y,) for y in ys],
                    rule=rule,
                    scheme=scheme,
                )
                self.assertLess(
                    worst_gap(out.smoothed_means, means), 1e-10, (rule, scheme)
                )
                self.assertLess(
                    worst_gap(out.smoothed_covariances, covs), 1e-10, (rule, scheme)
                )
                filt = non_additive_kalman_filter(
                    f, h, self.Q, self.R, self.M0, self.P0,
                    [(y,) for y in ys], rule=rule, scheme=scheme,
                )  # fmt: skip
                self.assertLess(
                    worst_gap(filt.filtered_means[1:], run.filtered_means),
                    1e-10,
                    (rule, scheme),
                )
                self.assertTrue(close(out.log_likelihood, filt.log_likelihood))


# ------------------------------------------- nonlinear model against a grid

A_DRIFT, B_DRIFT = 0.8, 0.5
S0, S1 = 0.25, 0.1
T0, T1 = 0.2, 0.1
M_START, P_START = 0.5, 0.09


def nl_transition(x: tuple[float, ...], q: tuple[float, ...]) -> tuple[float]:
    """Return ``0.8 x + 0.5 sin x + (0.25 + 0.1 x^2) q``.

    Args:
        x: The state.
        q: The standard normal process noise.

    Returns:
        The next state.

    References:
        [EQ-MEAS-FUS-061]. A test model with a state-dependent noise scale.

    """
    return (A_DRIFT * x[0] + B_DRIFT * math.sin(x[0]) + (S0 + S1 * x[0] ** 2) * q[0],)


def nl_observation(x: tuple[float, ...], r: tuple[float, ...]) -> tuple[float]:
    """Return ``x + 0.15 x^2 + (0.2 + 0.1 x^2) r``.

    Args:
        x: The state.
        r: The standard normal observation noise.

    Returns:
        The reading.

    References:
        [EQ-MEAS-FUS-061]. A test model with a state-dependent noise scale.

    """
    return (x[0] + 0.15 * x[0] ** 2 + (T0 + T1 * x[0] ** 2) * r[0],)


def normal_pdf(x: float, m: float, s: float) -> float:
    """Return the normal density.

    Args:
        x: Argument.
        m: Mean.
        s: Standard deviation.

    Returns:
        ``N(x; m, s^2)``.

    References:
        [REF-UNCERTIS-VALIDATION]. The normal density.

    """
    return math.exp(-0.5 * ((x - m) / s) ** 2) / (s * math.sqrt(2.0 * math.pi))


def nl_data(seed: int, steps: int) -> list[float]:
    """Simulate the nonlinear model.

    Args:
        seed: Seed of the generator.
        steps: Number of readings.

    Returns:
        The readings ``y_1 .. y_T``.

    References:
        [EQ-MEAS-FUS-061]. Simulation of the test model.

    """
    gen = random.Random(seed)
    x = (gen.gauss(M_START, math.sqrt(P_START)),)
    out: list[float] = []
    for _ in range(steps):
        x = nl_transition(x, (gen.gauss(0.0, 1.0),))
        out.append(nl_observation(x, (gen.gauss(0.0, 1.0),))[0])
    return out


def grid_reference(
    ys: list[float], points: int, low: float, high: float
) -> tuple[list[tuple[float, float]], list[tuple[float, float]], float]:
    """Return the exact filtering and smoothing moments on a grid.

    The transition density is ``N(0.8 x + 0.5 sin x, (0.25 + 0.1 x^2)^2)`` and
    the observation density ``N(x + 0.15 x^2, (0.2 + 0.1 x^2)^2)``. The
    filter is the forward recursion, the smoother the backward recursion
    ``p(x_k | y) = p(x_k | y_1:k) sum_j p(x_j' | x_k) p(x_j' | y) / p(x_j' |
    y_1:k)``; sums are rectangle rules on a uniform grid.

    Args:
        ys: Readings.
        points: Number of grid points.
        low: Lower end of the grid.
        high: Upper end of the grid.

    Returns:
        Filtered and smoothed ``(mean, variance)`` for ``x_0 .. x_T`` and the
        log marginal likelihood.

    References:
        [EQ-MEAS-FUS-061]. Numerical integration of the exact recursions; an
        independent route.

    """
    step = (high - low) / (points - 1)
    xs = [low + i * step for i in range(points)]
    mu = [A_DRIFT * x + B_DRIFT * math.sin(x) for x in xs]
    sd = [S0 + S1 * x * x for x in xs]
    trans = [
        [normal_pdf(xs[j], mu[i], sd[i]) for i in range(points)] for j in range(points)
    ]
    prior = [normal_pdf(x, M_START, math.sqrt(P_START)) for x in xs]
    filt = [prior]
    pred: list[list[float]] = []
    loglik = 0.0
    for y in ys:
        p_next = [
            step * sum(trans[j][i] * filt[-1][i] for i in range(points))
            for j in range(points)
        ]
        pred.append(p_next)
        un = [
            p_next[j] * normal_pdf(y, xs[j] + 0.15 * xs[j] ** 2, T0 + T1 * xs[j] ** 2)
            for j in range(points)
        ]
        total = step * sum(un)
        loglik += math.log(total)
        filt.append([u / total for u in un])
    smooth: list[list[float]] = [[] for _ in range(len(ys) + 1)]
    smooth[-1] = filt[-1]
    for k in range(len(ys) - 1, -1, -1):
        ratio = [
            smooth[k + 1][j] / pred[k][j] if pred[k][j] > 1e-300 else 0.0
            for j in range(points)
        ]
        smooth[k] = [
            filt[k][i] * step * sum(trans[j][i] * ratio[j] for j in range(points))
            for i in range(points)
        ]

    def moments(p: list[float]) -> tuple[float, float]:
        """Return the mean and variance of a grid density.

        References:
            [REF-UNCERTIS-VALIDATION]. Moments by the rectangle rule.

        """
        m = step * sum(x * q for x, q in zip(xs, p, strict=True))
        v = step * sum((x - m) ** 2 * q for x, q in zip(xs, p, strict=True))
        return m, v

    return [moments(p) for p in filt], [moments(p) for p in smooth], loglik


class NonlinearGridTests(unittest.TestCase):
    """Scalar nonlinear model with state-dependent noise against a grid.

    Stated tolerances against the grid (five readings, seed 7): smoothed
    means within 0.07, smoothed variances within 30 % in relative terms and
    the log-likelihood within 0.5. These cover the Gaussian approximation of
    the filter, not an error of the code; the grid itself is checked to
    converge at 1e-3.
    """

    ys = nl_data(7, 5)

    def test_wp11i_grid_reference_converges(self) -> None:
        """Two grids of different spacing and range agree."""
        a = grid_reference(self.ys, 401, -4.0, 4.0)
        b = grid_reference(self.ys, 301, -5.0, 5.0)
        self.assertLess(worst_gap(a[1], b[1]), 1e-3)
        self.assertLess(abs(a[2] - b[2]), 1e-3)

    def test_wp11i_nonadditive_smoother_against_grid(self) -> None:
        """All rules and both schemes stay within the stated tolerances."""
        _, smooth, loglik = grid_reference(self.ys, 401, -4.0, 4.0)
        data = [(y,) for y in self.ys]
        for rule in ("cubature", "unscented", "cubature5"):
            for scheme in ("product", "joint"):
                out = non_additive_rts_smoother(
                    nl_transition, nl_observation, ((1.0,),), ((1.0,),),
                    (M_START,), ((P_START,),), data, rule=rule, scheme=scheme,
                )  # fmt: skip
                for k, (m, v) in enumerate(smooth):
                    self.assertLess(
                        abs(out.smoothed_means[k][0] - m), 0.07, (rule, scheme, k)
                    )
                    self.assertLess(
                        abs(out.smoothed_covariances[k][0][0] / v - 1.0),
                        0.30,
                        (rule, scheme, k),
                    )
                self.assertLess(abs(out.log_likelihood - loglik), 0.5, (rule, scheme))

    def test_wp11i_additive_approximation_is_worse_in_variance(self) -> None:
        """Freezing the noise scales at a typical state misstates the variances."""
        _, smooth, _ = grid_reference(self.ys, 401, -4.0, 4.0)
        data = [(y,) for y in self.ys]
        best = non_additive_rts_smoother(
            nl_transition, nl_observation, ((1.0,),), ((1.0,),),
            (M_START,), ((P_START,),), data,
        )  # fmt: skip
        err_na = max(
            abs(best.smoothed_covariances[k][0][0] / smooth[k][1] - 1.0)
            for k in range(len(smooth))
        )
        for state in (0.5, 1.0, 1.5):
            qsd, rsd = S0 + S1 * state**2, T0 + T1 * state**2
            add = cubature_rts_smoother(
                lambda x: (A_DRIFT * x[0] + B_DRIFT * math.sin(x[0]),),
                lambda x: (x[0] + 0.15 * x[0] ** 2,),
                ((qsd * qsd,),),
                ((rsd * rsd,),),
                (M_START,),
                ((P_START,),),
                data,
            )
            err_add = max(
                abs(add.smoothed_covariances[k][0][0] / smooth[k][1] - 1.0)
                for k in range(len(smooth))
            )
            self.assertGreater(err_add, 0.5, state)
            self.assertLess(err_na, 0.5 * err_add, (state, err_na, err_add))


# -------------------------------------------------------- correlation builders


def markov_correlation(gaps: Sequence[float], decay: Callable[[float], float]) -> Mat:
    """Build a correlation matrix by the Markov recursion.

    ``z_0 = e_0`` and ``z_i = rho_i z_(i-1) + sqrt(1 - rho_i^2) e_i`` with
    independent unit ``e_i`` and ``rho_i = decay(gap_i)``. The correlation is
    ``M M'`` for the lower-triangular recursion matrix ``M``.

    Args:
        gaps: Distances between consecutive readings.
        decay: Lag correlation as a function of the gap.

    Returns:
        The correlation matrix, built without evaluating any pairwise formula.

    References:
        [EQ-MEAS-FUS-062]. An independent route to the structured matrix.

    """
    size = len(gaps) + 1
    rows: Mat = [[0.0] * size for _ in range(size)]
    rows[0][0] = 1.0
    for i in range(1, size):
        rho = decay(gaps[i - 1])
        for j in range(i):
            rows[i][j] = rho * rows[i - 1][j]
        rows[i][i] = math.sqrt(1.0 - rho * rho)
    return mat_mul(rows, mat_t(rows))


class CorrelationBuilderTests(unittest.TestCase):
    """Exponential distance decay and AR(1) in the index."""

    def test_wp11i_exponential_equals_markov_construction(self) -> None:
        """Unequal spacing on a line: entries equal the recursion at 1e-12."""
        pos = [0.0, 0.4, 1.1, 1.3, 2.9, 3.0, 4.6]
        ell = 1.7
        got = exponential_correlation(pos, ell)
        gaps = [b - a for a, b in zip(pos, pos[1:], strict=False)]
        ref = markov_correlation(gaps, lambda d: math.exp(-d / ell))
        for i in range(len(pos)):
            for k in range(len(pos)):
                self.assertTrue(close(got[i][k], ref[i][k]), (i, k))

    def test_wp11i_ar1_equals_markov_construction_and_inverse(self) -> None:
        """AR(1): recursion at 1e-12 and the tridiagonal inverse."""
        for phi in (0.6, -0.45, 0.0):
            n = 7
            got = ar1_correlation(n, phi)
            ref = markov_correlation([1.0] * (n - 1), lambda d, p=phi: p**d)
            for i in range(n):
                for k in range(n):
                    self.assertTrue(close(got[i][k], ref[i][k]), (phi, i, k))
            # Classical tridiagonal inverse (identity not read; verified here).
            inv: Mat = [[0.0] * n for _ in range(n)]
            den = 1.0 - phi * phi
            for i in range(n):
                inv[i][i] = (1.0 if i in (0, n - 1) else 1.0 + phi * phi) / den
                if i + 1 < n:
                    inv[i][i + 1] = inv[i + 1][i] = -phi / den
            prod = mat_mul([list(r) for r in got], inv)
            for i in range(n):
                for k in range(n):
                    self.assertTrue(
                        close(prod[i][k], 1.0 if i == k else 0.0, tiny=1e-12),
                        (phi, i, k),
                    )

    def test_wp11i_exponential_on_regular_grid_is_ar1(self) -> None:
        """Equal spacing d gives AR(1) with phi = exp(-d / ell), at 1e-12."""
        d, ell = 0.8, 2.3
        a = exponential_correlation([i * d for i in range(6)], ell)
        b = ar1_correlation(6, math.exp(-d / ell))
        self.assertLess(worst_gap(a, b), 1e-12)

    def test_wp11i_covariance_scaling_nugget_and_indices(self) -> None:
        """``D C D + diag(v)``, and gapped indices are a sub-matrix of the full."""
        sig = (0.5, 0.7, 0.4, 0.9)
        nug = (0.01, 0.02, 0.0, 0.05)
        cov = ar1_index_covariance(sig, 0.5, independent_variances=nug)
        corr = ar1_correlation(4, 0.5)
        for i in range(4):
            for k in range(4):
                expected = sig[i] * sig[k] * corr[i][k] + (nug[i] if i == k else 0.0)
                self.assertTrue(close(cov[i][k], expected), (i, k))
        gapped = ar1_correlation(4, 0.5, indices=(0, 2, 3, 7))
        full = ar1_correlation(8, 0.5)
        keep = (0, 2, 3, 7)
        for a, i in enumerate(keep):
            for b, k in enumerate(keep):
                self.assertTrue(close(gapped[a][b], full[i][k]))
        planar = exponential_decay_covariance((1.0, 2.0), [(0.0, 0.0), (3.0, 4.0)], 5.0)
        self.assertTrue(close(planar[0][1], 2.0 * math.exp(-1.0)))
        self.assertTrue(close(planar[1][1], 4.0))

    def test_wp11i_positive_definite_on_random_layouts(self) -> None:
        """Cholesky succeeds and the smallest eigenvalue is positive."""
        gen = random.Random(3)
        for _ in range(40):
            n = gen.randint(2, 8)
            pts = [
                (gen.uniform(0, 5), gen.uniform(0, 5), gen.uniform(0, 5))
                for _ in range(n)
            ]
            sig = [gen.uniform(0.2, 1.5) for _ in range(n)]
            cov = exponential_decay_covariance(sig, pts, gen.uniform(0.3, 6.0))
            cholesky(cov)
            values, _ = symmetric_eigen(cov)
            self.assertGreater(min(values), 0.0)
        for phi in (-0.95, -0.3, 0.3, 0.95):
            cov = ar1_index_covariance([1.0] * 9, phi)
            values, _ = symmetric_eigen(cov)
            self.assertGreater(min(values), 0.0)
            # Smallest eigenvalue at least (1 - |phi|) / (1 + |phi|).
            self.assertGreaterEqual(
                min(values), (1 - abs(phi)) / (1 + abs(phi)) - 1e-12
            )

    def test_wp11i_refusals(self) -> None:
        """Unit correlation, repeated positions, bad scales and shapes."""
        for bad in (1.0, -1.0, 1.5):
            with self.assertRaises(ValueError):
                ar1_correlation(3, bad)
        with self.assertRaises(ValueError):
            exponential_decay_covariance((1.0, 1.0), (0.0, 0.0), 1.0)
        # The nugget makes repeated positions admissible.
        exponential_decay_covariance(
            (1.0, 1.0), (0.0, 0.0), 1.0, independent_variances=(0.1, 0.1)
        )
        with self.assertRaises(ValueError):
            exponential_correlation((0.0, 1.0), 0.0)
        with self.assertRaises(ValueError):
            exponential_correlation(((0.0, 1.0), (2.0,)), 1.0)
        with self.assertRaises(ValueError):
            ar1_index_covariance((1.0, -1.0), 0.3)
        with self.assertRaises(ValueError):
            ar1_index_covariance((1.0, 1.0), 0.3, independent_variances=(0.1,))
        with self.assertRaises(ValueError):
            ar1_correlation(3, 0.3, indices=(0, 1))

    def _coverage(
        self, cov: tuple[tuple[float, ...], ...]
    ) -> tuple[float, float, float, int]:
        """Simulate the coverage of the GLS estimate of a common quantity.

        Args:
            cov: The joint covariance of the readings.

        Returns:
            ``(coverage of the 95 % interval with the correlated covariance,
            coverage when the correlation is ignored, ratio of the empirical
            variance of the estimate to the claimed one, replications)``.

        References:
            [EQ-MEAS-FUS-044]. Seeded simulation.

        """
        truth, reps = 2.0, 3000
        n = len(cov)
        low = cholesky(cov)
        diag = tuple(
            tuple(cov[i][k] if i == k else 0.0 for k in range(n)) for i in range(n)
        )
        gen = random.Random(2026)
        hit = hit_naive = 0
        sq = 0.0
        claimed = 0.0
        for _ in range(reps):
            eps = [gen.gauss(0.0, 1.0) for _ in range(n)]
            z = tuple(
                truth + sum(low[i][j] * eps[j] for j in range(i + 1)) for i in range(n)
            )
            fit = correlated_gls_fusion([z], cov)
            claimed = fit.covariance[0][0]
            hit += abs(fit.estimate[0] - truth) <= 1.96 * math.sqrt(claimed)
            sq += (fit.estimate[0] - truth) ** 2
            naive = correlated_gls_fusion([z], diag)
            # The naive estimate is the weighted mean; its true error is judged
            # against the standard error it claims.
            hit_naive += abs(naive.estimate[0] - truth) <= 1.96 * math.sqrt(
                naive.covariance[0][0]
            )
        return hit / reps, hit_naive / reps, sq / reps / claimed, reps

    def test_wp11i_fused_coverage_exponential_and_ar1(self) -> None:
        """Seeded coverage of the 95 % interval, correlated against ignored."""
        layouts = {
            "exponential": exponential_decay_covariance(
                [0.5] * 8,
                [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
                3.0,
                independent_variances=[0.05] * 8,
            ),
            "ar1": ar1_index_covariance(
                [0.5] * 8, 0.8, independent_variances=[0.05] * 8
            ),
        }
        for name, cov in layouts.items():
            cover, naive, ratio, reps = self._coverage(cov)
            mcse = math.sqrt(0.95 * 0.05 / reps)
            self.assertLess(abs(cover - 0.95), 3.5 * mcse, (name, cover))
            self.assertLess(
                abs(ratio - 1.0), 4.0 * math.sqrt(2.0 / (reps - 1)), (name, ratio)
            )
            self.assertLess(naive, 0.95 - 10.0 * mcse, (name, naive))


if __name__ == "__main__":
    unittest.main()
