"""Tests for stay-probability uncertainty and an estimated break time.

The roadmap catalogue has no fixture for these models, so no test carries an
``FX-`` identifier. Every expected number is recomputed in the test by a route
that does not use the code under test: the closed-form information of a
noise-free Brownian error, the dense Gaussian likelihood of the increments of
a history (Cholesky factorization) with second differences of a different
step, a chain-rule gradient built from the state density, the dense two-barrier
integral by Simpson's rule and central differences of the stay probability
itself, the moments of a normal law for the quadrature rule, a seeded sample
of the parameter law, a dense grid over the break time, the one-piece fit of
``oot_age_detection_piecewise`` with the break held at a value and the
definition of the p-value of a bootstrap test. Simulations are only compared
within a stated number of Monte Carlo standard errors and are never expected
values.

References:
    [EQ-MEAS-TRC-040], [EQ-MEAS-TRC-041], [EQ-MEAS-TRC-042],
    [EQ-MEAS-TRC-092], [EQ-MEAS-TRC-093], [EQ-MEAS-TRC-100],
    [EQ-MEAS-TRC-101], [EQ-MEAS-TRC-102], [EQ-MEAS-TRC-103].

"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable, Sequence

from uncertis.measurement import (
    DriftHistory,
    NoisyBrownianFit,
    StayProbabilityUncertainty,
    break_likelihood_ratio_test,
    brownian_stay_probability,
    filtered_stay_probability,
    fit_at_break_time,
    fit_break_time,
    fit_noisy_brownian,
    fit_piecewise_brownian,
    noisy_brownian_filter,
    piecewise_brownian_loglikelihood,
    stay_probability_uncertainty,
)
from uncertis.measurement.traceability.oot_stay_uncertainty_break import (
    _hermite_rule,
    _normal_average,
)

TIMES = (0.0, 0.8, 2.0, 3.1, 4.0, 5.2, 6.0, 7.5)


def simulate_noisy(
    rng: random.Random,
    times: Sequence[float],
    drift: float,
    sigma: float,
    noise: float,
) -> tuple[DriftHistory, float]:
    """Simulate readings of a Brownian error with drift and white noise.

    Args:
        rng: Random generator.
        times: Reading times, the first being the start of the error at zero.
        drift: Drift rate.
        sigma: Diffusion.
        noise: Variance of the reading noise.

    Returns:
        The history and the true error at the last reading.

    References:
        [EQ-MEAS-TRC-040].

    """
    err = 0.0
    ys: list[float] = []
    for k, t in enumerate(times):
        if k > 0:
            dt = t - times[k - 1]
            err += drift * dt + sigma * math.sqrt(dt) * rng.gauss(0.0, 1.0)
        ys.append(err + math.sqrt(noise) * rng.gauss(0.0, 1.0))
    return DriftHistory(tuple(times), tuple(ys)), err


def simulate_pieces(
    rng: random.Random,
    times: Sequence[float],
    breaks_at: float,
    drifts: tuple[float, float],
    sigmas: tuple[float, float],
) -> DriftHistory:
    """Simulate readings of a Brownian error with two pieces.

    Args:
        rng: Random generator.
        times: Reading times; the first reading is zero.
        breaks_at: Break time.
        drifts: Drift of each piece.
        sigmas: Diffusion of each piece.

    Returns:
        The history.

    References:
        [EQ-MEAS-TRC-092].

    """
    err = 0.0
    ys = [0.0]
    for a, b in zip(times[:-1], times[1:], strict=True):
        o1 = max(0.0, min(b, breaks_at) - a)
        o2 = (b - a) - o1
        mean = drifts[0] * o1 + drifts[1] * o2
        var = sigmas[0] ** 2 * o1 + sigmas[1] ** 2 * o2
        err += mean + math.sqrt(var) * rng.gauss(0.0, 1.0)
        ys.append(err)
    return DriftHistory(tuple(times), tuple(ys))


def cholesky_solve_logdet(
    cov: list[list[float]], vec: list[float]
) -> tuple[float, float]:
    """Return ``log det`` and ``vec' cov^-1 vec`` by a Cholesky factor.

    Args:
        cov: Symmetric positive-definite matrix.
        vec: Vector.

    Returns:
        The log-determinant and the quadratic form.

    References:
        [EQ-MEAS-TRC-040]. Classical Cholesky factorization (not read).

    """
    n = len(vec)
    low = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = cov[i][j] - math.fsum(low[i][k] * low[j][k] for k in range(j))
            low[i][j] = math.sqrt(s) if i == j else s / low[j][j]
    z = [0.0] * n
    for i in range(n):
        z[i] = (vec[i] - math.fsum(low[i][k] * z[k] for k in range(i))) / low[i][i]
    logdet = 2.0 * math.fsum(math.log(low[i][i]) for i in range(n))
    return logdet, math.fsum(v * v for v in z)


def dense_loglik(
    histories: Sequence[DriftHistory], mu: float, s2: float, noise: float
) -> float:
    """Return the dense Gaussian log-likelihood of the increments.

    The increments ``y_k - y_0`` of a history have the mean ``mu tau_k`` and
    the covariance ``s2 min(tau_a, tau_b) + r (1 + delta_ab)`` with
    ``tau_k = t_k - t_0``.

    Args:
        histories: Histories.
        mu: Drift rate.
        s2: Variance rate.
        noise: Noise variance.

    Returns:
        The log-likelihood.

    References:
        [EQ-MEAS-TRC-040].

    """
    total = 0.0
    for h in histories:
        tau = [t - h.times[0] for t in h.times[1:]]
        d = [
            y - h.deviations[0] - mu * x
            for y, x in zip(h.deviations[1:], tau, strict=True)
        ]
        n = len(tau)
        cov = [
            [
                s2 * min(tau[a], tau[b]) + noise * (1.0 + (1.0 if a == b else 0.0))
                for b in range(n)
            ]
            for a in range(n)
        ]
        logdet, quad = cholesky_solve_logdet(cov, d)
        total -= 0.5 * (n * math.log(2.0 * math.pi) + logdet + quad)
    return total


def invert(a: list[list[float]]) -> list[list[float]]:
    """Return the inverse of a small matrix by Gauss-Jordan elimination.

    Args:
        a: Square matrix.

    Returns:
        The inverse.

    References:
        [EQ-MEAS-TRC-100]. Classical elimination (not read).

    """
    n = len(a)
    m = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(a)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[piv] = m[piv], m[c]
        p = m[c][c]
        m[c] = [v / p for v in m[c]]
        for r in range(n):
            if r != c:
                f = m[r][c]
                m[r] = [v - f * w for v, w in zip(m[r], m[c], strict=True)]
    return [row[n:] for row in m]


def central_gradient(
    f: Callable[[list[float]], float], x: list[float], steps: list[float]
) -> list[float]:
    """Return the gradient of ``f`` by central differences.

    Args:
        f: Scalar function of a vector.
        x: Point.
        steps: Step of every coordinate.

    Returns:
        The gradient.

    References:
        [EQ-MEAS-TRC-100].

    """
    out = []
    for i, h in enumerate(steps):
        up = list(x)
        dn = list(x)
        up[i] += h
        dn[i] -= h
        out.append((f(up) - f(dn)) / (2.0 * h))
    return out


def band_integral(
    mean: float,
    var: float,
    drift: float,
    sigma: float,
    lower: float,
    upper: float,
    horizon: float,
    cells: int = 2000,
) -> float:
    """Return ``int S(x) N(x; mean, var) dx`` over the band by Simpson's rule.

    ``S`` is the two-barrier probability of ``brownian_stay_probability`` and
    is zero at the limits.

    Args:
        mean: Mean of the state.
        var: Variance of the state.
        drift: Drift rate.
        sigma: Diffusion.
        lower: Lower limit.
        upper: Upper limit.
        horizon: Time.
        cells: Even number of Simpson cells.

    Returns:
        The integral.

    References:
        [EQ-MEAS-TRC-042].

    """
    step = (upper - lower) / cells
    total = 0.0
    for i in range(cells + 1):
        x = lower + i * step
        if i in (0, cells):
            continue
        s = brownian_stay_probability(horizon, drift, sigma, lower, upper, x)
        dens = math.exp(-0.5 * (x - mean) ** 2 / var) / math.sqrt(2.0 * math.pi * var)
        total += (4.0 if i % 2 else 2.0) * s * dens
    return total * step / 3.0


def build_triple(seed: int) -> list[DriftHistory]:
    """Return three histories of 8 readings with noise (drift 0.15).

    Args:
        seed: Seed.

    Returns:
        The histories.

    References:
        [EQ-MEAS-TRC-040].

    """
    rng = random.Random(seed)
    return [simulate_noisy(rng, TIMES, 0.15, 0.5, 0.15)[0] for _ in range(3)]


NOISE_FIXED = 0.095


def sample_average(
    hs: Sequence[DriftHistory],
    fit: NoisyBrownianFit,
    res: StayProbabilityUncertainty,
    horizon: float,
    lower: float,
    upper: float,
    n_draws: int,
    seed: int,
) -> tuple[float, float]:
    """Average the stay probability over a seeded antithetic sample of the law.

    The parameters are ``(drift, log s2)`` with the noise variance held at
    ``NOISE_FIXED``; the draws use the Cholesky factor of ``res.covariance``
    and come in pairs ``+z``, ``-z`` whose mean is one observation.

    Args:
        hs: Histories.
        fit: Fit with the noise variance held.
        res: Result whose estimate and covariance define the law.
        horizon: Time.
        lower: Lower limit.
        upper: Upper limit.
        n_draws: Number of pairs of draws.
        seed: Seed.

    Returns:
        The sample mean and its Monte Carlo standard error.

    References:
        [EQ-MEAS-TRC-101].

    """
    c = res.covariance
    l11 = math.sqrt(c[0][0])
    l21 = c[1][0] / l11
    l22 = math.sqrt(c[1][1] - l21 * l21)
    rng = random.Random(seed)
    vals = []
    for _ in range(n_draws):
        z1, z2 = rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)
        pair = []
        for sign in (1.0, -1.0):
            mu = res.estimate[0] + sign * l11 * z1
            s2 = math.exp(res.estimate[1] + sign * (l21 * z1 + l22 * z2))
            st = noisy_brownian_filter([hs[0]], mu, s2, NOISE_FIXED)[0]
            pair.append(
                filtered_stay_probability(
                    horizon,
                    mu,
                    math.sqrt(s2),
                    lower,
                    upper,
                    st.mean,
                    st.variance,
                    order=4,
                )
            )
        vals.append(0.5 * (pair[0] + pair[1]))
    mean = math.fsum(vals) / n_draws
    sd = math.sqrt(math.fsum((v - mean) ** 2 for v in vals) / (n_draws - 1))
    return mean, sd / math.sqrt(n_draws)


def run_study(n_reps: int, n_fut: int, seed: int) -> dict[str, list[float]]:
    """Compare plug-in and averaged probabilities with simulated futures.

    Histories of six readings of an error with drift 0.25, diffusion 0.6 and a
    known noise variance 0.01 are fitted with that variance. The probability
    of staying inside ``(-1.5, 1.5)`` for 6 time units after the last reading is
    computed by both routes and compared with the share of ``n_fut`` simulated
    futures (continued from the true error at the last reading, with a
    Brownian bridge correction for crossings between the 60 steps) that stay
    inside; the exact conditional probability of the simulator is returned as
    well.

    Args:
        n_reps: Number of histories.
        n_fut: Futures per history.
        seed: Seed.

    Returns:
        Lists ``plug``, ``avg``, ``freq``, ``exact`` and ``skipped`` (one
        entry holding the number of histories whose fit was not possible).

    References:
        [EQ-MEAS-TRC-100], [EQ-MEAS-TRC-101].

    """
    rng = random.Random(seed)
    times = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)
    mu, sig, noise, lo, hi, horizon = 0.25, 0.6, 0.01, -1.5, 1.5, 6.0
    n_steps = 60
    dt = horizon / n_steps
    out: dict[str, list[float]] = {
        "plug": [],
        "avg": [],
        "freq": [],
        "exact": [],
        "skipped": [0.0],
    }
    for _ in range(n_reps):
        hist, last = simulate_noisy(rng, times, mu, sig, noise)
        try:
            fit = fit_noisy_brownian([hist], noise_variance=noise)
        except ValueError:
            out["skipped"][0] += 1.0
            continue
        res = stay_probability_uncertainty(
            [hist], fit, horizon, lo, hi, order=3, panel_order=4
        )
        stay = 0
        for _j in range(n_fut):
            x = last
            ok = lo < x < hi
            for _s in range(n_steps if ok else 0):
                y = x + mu * dt + sig * math.sqrt(dt) * rng.gauss(0.0, 1.0)
                if not lo < y < hi:
                    ok = False
                    break
                cross = math.exp(-2.0 * (x - lo) * (y - lo) / (sig * sig * dt))
                cross += math.exp(-2.0 * (hi - x) * (hi - y) / (sig * sig * dt))
                if rng.random() < cross:
                    ok = False
                    break
                x = y
            stay += ok
        out["plug"].append(res.plug_in)
        out["avg"].append(res.averaged)
        out["freq"].append(stay / n_fut)
        out["exact"].append(
            brownian_stay_probability(horizon, mu, sig, lo, hi, last)
            if lo < last < hi
            else 0.0
        )
    return out


def paired_mean(values: Sequence[float]) -> tuple[float, float]:
    """Return the mean of values and its standard error.

    Args:
        values: Sample.

    Returns:
        The mean and ``sd / sqrt(n)``.

    References:
        [EQ-MEAS-TRC-101]. No mathematical equation is evaluated.

    """
    n = len(values)
    m = math.fsum(values) / n
    sd = math.sqrt(math.fsum((v - m) ** 2 for v in values) / (n - 1))
    return m, sd / math.sqrt(n)


def nelder_mead(
    f: Callable[[list[float]], float], start: list[float], steps: list[float]
) -> tuple[float, list[float]]:
    """Maximize ``f`` by the Nelder-Mead simplex method.

    Args:
        f: Function to maximize.
        start: Starting point.
        steps: Initial simplex step of every coordinate.

    Returns:
        The best value and point after 350 iterations.

    References:
        [EQ-MEAS-TRC-102]. Classical simplex method (not read).

    """
    n = len(start)
    pts = [list(start)]
    for i in range(n):
        q = list(start)
        q[i] += steps[i]
        pts.append(q)
    vals = [-f(q) for q in pts]
    for _ in range(350):
        order = sorted(range(n + 1), key=lambda i: vals[i])
        pts = [pts[i] for i in order]
        vals = [vals[i] for i in order]
        cen = [math.fsum(q[j] for q in pts[:-1]) / n for j in range(n)]

        def move(
            t: float, cen: list[float] = cen, worst: list[float] = pts[-1]
        ) -> list[float]:
            """Return the centroid moved towards the worst point by ``t``.

            Args:
                t: Signed fraction of the way to the worst point.
                cen: Centroid of the other points.
                worst: Worst point.

            Returns:
                The new point.

            References:
                [EQ-MEAS-TRC-102]. No mathematical equation is evaluated.

            """
            return [c + t * (w - c) for c, w in zip(cen, worst, strict=True)]

        refl = move(-1.0)
        fr = -f(refl)
        if fr < vals[0]:
            exp = move(-2.0)
            fe = -f(exp)
            pts[-1], vals[-1] = (exp, fe) if fe < fr else (refl, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = refl, fr
        else:
            con = move(0.5 if fr >= vals[-1] else -0.5)
            fc = -f(con)
            if fc < min(fr, vals[-1]):
                pts[-1], vals[-1] = con, fc
            else:
                best = pts[0]
                pts = [best] + [
                    [b + 0.5 * (x - b) for b, x in zip(best, q, strict=True)]
                    for q in pts[1:]
                ]
                vals = [vals[0]] + [-f(q) for q in pts[1:]]
    i = min(range(n + 1), key=lambda k: vals[k])
    return -vals[i], pts[i]


def profile_oracle(hs: Sequence[DriftHistory], b: float) -> float:
    """Return the two-piece log-likelihood maximized from several starts.

    The library likelihood of [EQ-MEAS-TRC-092] is maximized over the two
    drifts and the logarithms of the two diffusions by simplex runs from five
    starts, one of which has a very small first diffusion.

    Args:
        hs: Histories.
        b: Break time.

    Returns:
        The best log-likelihood found.

    References:
        [EQ-MEAS-TRC-092].

    """

    def ell(x: list[float]) -> float:
        """Return the log-likelihood at drifts and log diffusions.

        Args:
            x: Two drifts and two log diffusions.

        Returns:
            The log-likelihood.

        References:
            [EQ-MEAS-TRC-092].

        """
        return piecewise_brownian_loglikelihood(
            hs, [b], x[:2], [math.exp(x[2]), math.exp(x[3])]
        )

    best = -math.inf
    for st in (
        [0.3, -0.3, math.log(0.5), math.log(0.5)],
        [0.7, -1.0, math.log(0.05), math.log(2.0)],
        [-0.5, 0.5, math.log(1.0), math.log(1.0)],
        [0.0, 0.0, math.log(2.0), math.log(0.1)],
        [0.0, 0.0, math.log(0.1), math.log(2.0)],
    ):
        best = max(best, nelder_mead(ell, st, [0.3, 0.3, 0.3, 0.3])[0])
    return best


LONG_CELL = DriftHistory(
    (0.0, 1.0, 2.0, 3.0, 7.0, 8.0, 9.0, 10.0),
    (0.0, 0.6694, 1.4097, 2.0166, 1.2053, 1.8642, 0.9622, 0.6345),
)
ADJACENT_CELL = DriftHistory(
    (0.0, 1.0, 3.5, 4.0, 6.5, 7.0, 7.3, 9.8, 12.3, 12.6, 13.6),
    (
        0.0,
        -0.6763,
        -2.0175,
        -1.7467,
        -2.271,
        -2.0679,
        -1.7258,
        -0.2295,
        1.4034,
        1.3207,
        2.734,
    ),
)


class TestHermiteAndAverage(unittest.TestCase):
    """The Gauss-Hermite rule and the average over a normal law."""

    def test_rule_moments(self) -> None:
        """The rule has weight one and gives the normal moments below ``2 n``."""
        for n in range(2, 13):
            nodes, weights = _hermite_rule(n)
            self.assertAlmostEqual(math.fsum(weights), 1.0, delta=1e-13)
            for k in range(2 * n):
                got = math.fsum(w * x**k for x, w in zip(nodes, weights, strict=True))
                want = 0.0 if k % 2 else math.prod(range(k - 1, 0, -2))
                self.assertAlmostEqual(got, want, delta=1e-12 * max(1.0, want))

    def test_average_polynomial_moments(self) -> None:
        """Order 3 is exact for the mixed moments of degree five and below."""
        mean = [0.4, -1.1, 0.7]
        cov = [[1.3, 0.4, -0.2], [0.4, 0.8, 0.3], [-0.2, 0.3, 0.5]]
        m1, m2, m3 = mean

        def poly(x: Sequence[float]) -> float:
            """Return ``x1^2 x2 + x1 x3 + x2^2 x3^2``.

            Args:
                x: Three coordinates.

            Returns:
                The polynomial value.

            References:
                [EQ-MEAS-TRC-101].

            """
            return x[0] ** 2 * x[1] + x[0] * x[2] + x[1] ** 2 * x[2] ** 2

        got = _normal_average(poly, mean, cov, 3)
        # E[x1^2 x2] = m1^2 m2 + m2 S11 + 2 m1 S12 (third central moments vanish)
        t1 = m1**2 * m2 + m2 * cov[0][0] + 2.0 * m1 * cov[0][1]
        t2 = m1 * m3 + cov[0][2]
        # E[x2^2 x3^2] by Isserlis: (m2^2 + S22)(m3^2 + S33) + 4 m2 m3 S23
        # + 2 S23^2
        t3 = (
            (m2**2 + cov[1][1]) * (m3**2 + cov[2][2])
            + 4.0 * m2 * m3 * cov[1][2]
            + 2.0 * cov[1][2] ** 2
        )
        self.assertAlmostEqual(got, t1 + t2 + t3, delta=1e-12)


class TestStayUncertainty(unittest.TestCase):
    """Uncertainty of the fitted parameters in the stay probability."""

    def test_noise_free_information_closed_form(self) -> None:
        """With zero noise ``Var(mu) = s2 / T`` and ``Var(log s2) = 2 / n``."""
        hs = build_triple(3)
        fit = fit_noisy_brownian(hs, noise_variance=0.0)
        res = stay_probability_uncertainty(hs, fit, 3.0, -2.0, 2.0, order=2)
        total_time = math.fsum(h.times[-1] - h.times[0] for h in hs)
        n_inc = sum(len(h.times) - 1 for h in hs)
        self.assertEqual(res.parameters, ("drift", "log_sigma2"))
        self.assertAlmostEqual(
            res.covariance[0][0] / (fit.sigma2 / total_time), 1.0, delta=1e-5
        )
        self.assertAlmostEqual(res.covariance[1][1] / (2.0 / n_inc), 1.0, delta=1e-5)
        self.assertAlmostEqual(
            res.covariance[0][1]
            / math.sqrt(res.covariance[0][0] * res.covariance[1][1]),
            0.0,
            delta=1e-5,
        )

    def test_noise_free_gradient_and_standard_error(self) -> None:
        """With zero noise ``P`` is the stay probability from the last reading."""
        hs = build_triple(3)
        fit = fit_noisy_brownian(hs, noise_variance=0.0)
        h, lo, hi = 3.0, -2.0, 2.0
        res = stay_probability_uncertainty(hs, fit, h, lo, hi, order=3)
        start = hs[0].deviations[-1]

        def p(theta: list[float]) -> float:
            """Return the stay probability from the last reading.

            Args:
                theta: Drift and log variance rate.

            Returns:
                The two-barrier probability started at the last reading.

            References:
                [EQ-MEAS-TRC-100].

            """
            return brownian_stay_probability(
                h, theta[0], math.exp(0.5 * theta[1]), lo, hi, start
            )

        theta = [fit.drift, math.log(fit.sigma2)]
        self.assertAlmostEqual(res.plug_in, p(theta), delta=1e-12)
        want = central_gradient(p, theta, [2e-4, 2e-4])
        for a, b in zip(res.gradient, want, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-6)
        cov = res.covariance
        var = math.fsum(
            res.gradient[i] * cov[i][j] * res.gradient[j]
            for i in range(2)
            for j in range(2)
        )
        self.assertAlmostEqual(res.standard_error, math.sqrt(var), delta=1e-14)

    def test_information_equals_dense_gaussian_hessian(self) -> None:
        """The information of three parameters equals dense second differences."""
        hs = build_triple(10)
        fit = fit_noisy_brownian(hs)
        self.assertEqual(fit.boundary, "")
        res = stay_probability_uncertainty(hs, fit, 3.0, -1.5, 1.5, order=2)
        self.assertEqual(res.parameters, ("drift", "log_sigma2", "log_noise"))
        self.assertAlmostEqual(
            dense_loglik(hs, fit.drift, fit.sigma2, fit.noise_variance),
            fit.loglik,
            delta=1e-9,
        )
        theta = list(res.estimate)

        def ll(x: list[float]) -> float:
            """Return the dense log-likelihood on the log scale.

            Args:
                x: Drift, log variance rate and log noise variance.

            Returns:
                The dense Gaussian log-likelihood.

            References:
                [EQ-MEAS-TRC-040].

            """
            return dense_loglik(hs, x[0], math.exp(x[1]), math.exp(x[2]))

        steps = [2e-3 * fit.se_drift, 2e-3, 2e-3]
        hess = [[0.0] * 3 for _ in range(3)]
        for i in range(3):
            for j in range(3):

                def shifted(si: float, sj: float, i: int = i, j: int = j) -> float:
                    """Return ``ll`` at the point moved in coordinates i and j.

                    Args:
                        si: Move of coordinate ``i``.
                        sj: Move of coordinate ``j``.
                        i: First coordinate.
                        j: Second coordinate.

                    Returns:
                        The log-likelihood there.

                    References:
                        [EQ-MEAS-TRC-100].

                    """
                    x = list(theta)
                    x[i] += si
                    x[j] += sj
                    return ll(x)

                if i == j:
                    hess[i][i] = (
                        shifted(steps[i], 0.0)
                        - 2.0 * ll(theta)
                        + shifted(-steps[i], 0.0)
                    ) / steps[i] ** 2
                else:
                    hess[i][j] = (
                        shifted(steps[i], steps[j])
                        - shifted(steps[i], -steps[j])
                        - shifted(-steps[i], steps[j])
                        + shifted(-steps[i], -steps[j])
                    ) / (4.0 * steps[i] * steps[j])
        info = invert([list(r) for r in res.covariance])
        for i in range(3):
            for j in range(3):
                scale = math.sqrt(abs(hess[i][i] * hess[j][j]))
                self.assertAlmostEqual(
                    -hess[i][j] / scale, info[i][j] / scale, delta=2e-4
                )
        # The drift enters the innovations linearly: J_mu,mu = 1 / se_drift^2.
        self.assertAlmostEqual(info[0][0] * fit.se_drift**2, 1.0, delta=1e-5)

    def test_gradient_chain_rule(self) -> None:
        """The gradient equals a chain rule through the state density."""
        hs = build_triple(10)
        fit = fit_noisy_brownian(hs)
        h, lo, hi = 3.0, -1.5, 1.5
        res = stay_probability_uncertainty(hs, fit, h, lo, hi, order=2)
        theta = list(res.estimate)

        def state(x: list[float]) -> list[float]:
            """Return the filtered mean and variance at a parameter vector.

            Args:
                x: Drift, log variance rate and log noise variance.

            Returns:
                The mean and variance of the filtered state.

            References:
                [EQ-MEAS-TRC-040].

            """
            st = noisy_brownian_filter([hs[0]], x[0], math.exp(x[1]), math.exp(x[2]))[0]
            return [st.mean, st.variance]

        def big_p(a: list[float]) -> float:
            """Return ``P`` for ``a = (mean, variance, drift, log s2)``.

            Args:
                a: State mean, state variance, drift and log variance rate.

            Returns:
                The integral of the stay probability over the state density.

            References:
                [EQ-MEAS-TRC-042].

            """
            return band_integral(a[0], a[1], a[2], math.exp(0.5 * a[3]), lo, hi, h)

        m0, v0 = state(theta)
        a0 = [m0, v0, theta[0], theta[1]]
        partial = central_gradient(big_p, a0, [1e-4, 1e-4 * v0, 1e-4, 1e-4])
        self.assertAlmostEqual(res.plug_in, big_p(a0), delta=1e-9)
        steps = [1e-4, 1e-4, 1e-4]
        sm = central_gradient(lambda x: state(x)[0], theta, steps)
        sv = central_gradient(lambda x: state(x)[1], theta, steps)
        want = [
            partial[0] * sm[i]
            + partial[1] * sv[i]
            + partial[2] * (i == 0)
            + partial[3] * (i == 1)
            for i in range(3)
        ]
        scale = max(abs(g) for g in want)
        for a, b in zip(res.gradient, want, strict=True):
            self.assertAlmostEqual(a / scale, b / scale, delta=2e-5)

    def test_average_against_sample_and_order(self) -> None:
        """The averaged probability matches a seeded sample and a higher order."""
        hs = build_triple(10)
        fit = fit_noisy_brownian(hs, noise_variance=NOISE_FIXED)
        h, lo, hi = 5.0, -1.5, 1.5
        res = stay_probability_uncertainty(hs, fit, h, lo, hi, order=4, panel_order=8)
        high = stay_probability_uncertainty(hs, fit, h, lo, hi, order=6, panel_order=8)
        self.assertAlmostEqual(res.averaged, high.averaged, delta=1e-4)
        mean, mcse = sample_average(hs, fit, res, h, lo, hi, 220, 21)
        self.assertLess(abs(high.averaged - mean), 3.0 * mcse)
        # The sample is sharp enough to exclude the plug-in value.
        self.assertGreater(abs(res.plug_in - mean), 2.5 * mcse)
        # The plug-in value is the filtered stay probability at the fit.
        st0 = noisy_brownian_filter([hs[0]], fit.drift, fit.sigma2, NOISE_FIXED)[0]
        self.assertAlmostEqual(
            res.plug_in,
            filtered_stay_probability(
                h, fit.drift, fit.sigma, lo, hi, st0.mean, st0.variance
            ),
            delta=1e-12,
        )
        self.assertGreater(abs(res.averaged - res.plug_in), 1e-3)

    def test_boundary_labels_and_refusals(self) -> None:
        """A fit at the search limit and invalid arguments are refused."""
        hs = build_triple(10)
        fit = fit_noisy_brownian(hs)
        for kw in ({"order": 1}, {"order": 13}, {"history_index": 3}):
            with self.assertRaises(ValueError):
                stay_probability_uncertainty(hs, fit, 3.0, -1.5, 1.5, **kw)
        with self.assertRaises(ValueError):
            stay_probability_uncertainty(hs, fit, 0.0, -1.5, 1.5)
        limit = fit_noisy_brownian(build_triple(2))
        self.assertEqual(limit.boundary, "search_limit")
        with self.assertRaises(ValueError):
            stay_probability_uncertainty(build_triple(2), limit, 3.0, -1.5, 1.5)
        zero = fit_noisy_brownian(build_triple(9))
        self.assertEqual(zero.boundary, "noise_zero")
        res = stay_probability_uncertainty(
            build_triple(9), zero, 3.0, -1.5, 1.5, order=2
        )
        self.assertEqual(res.parameters, ("drift", "log_sigma2"))

    def test_ratio_at_the_lower_end_of_the_grid_is_refused(self) -> None:
        """A noise estimate stuck at the lowest grid ratio is not differentiated."""
        hs = build_triple(10)
        fit = fit_noisy_brownian(hs)
        stuck = NoisyBrownianFit(
            drift=fit.drift,
            sigma2=fit.sigma2,
            sigma=fit.sigma,
            noise_variance=fit.sigma2 * math.exp(-8.0),
            loglik=fit.loglik,
            n_increments=fit.n_increments,
            se_drift=fit.se_drift,
            boundary="",
            states=fit.states,
        )
        with self.assertRaises(ValueError):
            stay_probability_uncertainty(hs, stuck, 3.0, -1.5, 1.5, order=2)

    def test_short_histories_against_simulated_futures(self) -> None:
        """Plug-in and averaged probabilities against simulated futures.

        See :func:`run_study`. The outcome is asserted as it came out for this
        seed; it is not a claim for other settings.
        """
        r = run_study(50, 40, 1)
        n = len(r["freq"])
        self.assertGreaterEqual(n, 45)
        # The simulator reproduces the exact conditional probability.
        m_sim, se_sim = paired_mean(
            [f - e for f, e in zip(r["freq"], r["exact"], strict=True)]
        )
        self.assertLess(abs(m_sim), 3.0 * se_sim)
        e_plug = [a - f for a, f in zip(r["plug"], r["freq"], strict=True)]
        e_avg = [a - f for a, f in zip(r["avg"], r["freq"], strict=True)]
        mean_plug, _ = paired_mean(e_plug)
        mean_avg, _ = paired_mean(e_avg)
        md, se_md = paired_mean(
            [x * x - y * y for x, y in zip(e_plug, e_avg, strict=True)]
        )
        self.assertGreater(abs(mean_plug), abs(mean_avg))
        self.assertGreater(md, 0.0)
        self.assertGreater(md / se_md, 2.0)


class TestBreakTime(unittest.TestCase):
    """A break time estimated from the readings."""

    @staticmethod
    def histories(seed: int, n: int = 3) -> list[DriftHistory]:
        """Return ``n`` histories of 13 readings with a break at 5.4."""
        rng = random.Random(seed)
        ts = [float(i) for i in range(13)]
        return [
            simulate_pieces(rng, ts, 5.4, (0.3, -0.4), (0.4, 0.9)) for _ in range(n)
        ]

    def test_held_break_equals_piecewise_fit(self) -> None:
        """With the break held, the fit is not below ``fit_piecewise_brownian``."""
        hs = self.histories(7)
        for b in (4.2, 6.0, 7.7):
            held = fit_break_time(hs, search=(b, b))
            direct = fit_piecewise_brownian(hs, [b])
            single = fit_at_break_time(hs, b)
            self.assertEqual(held.break_time, b)
            self.assertEqual(held.loglik, held.fit.loglik)
            for f in (held.fit, single):
                self.assertGreaterEqual(f.loglik, direct.loglik - 1e-9)
                self.assertAlmostEqual(f.loglik, direct.loglik, delta=1e-7)
                for x, y in zip(f.drifts, direct.drifts, strict=True):
                    self.assertAlmostEqual(x, y, delta=1e-5)
                for x, y in zip(f.sigmas, direct.sigmas, strict=True):
                    self.assertAlmostEqual(x, y, delta=1e-5)
                for x, y in zip(f.se_drifts, direct.se_drifts, strict=True):
                    self.assertAlmostEqual(x, y, delta=1e-5)
            self.assertAlmostEqual(
                piecewise_brownian_loglikelihood(hs, [b], single.drifts, single.sigmas),
                single.loglik,
                delta=1e-9,
            )

    def test_profile_is_continuous_at_reading_times(self) -> None:
        """The profile log-likelihood has equal limits at a reading time."""
        hs = self.histories(7)
        for t in (4.0, 6.0, 8.0):
            at = fit_at_break_time(hs, t).loglik
            left = fit_at_break_time(hs, t - 1e-7).loglik
            right = fit_at_break_time(hs, t + 1e-7).loglik
            self.assertAlmostEqual(left, at, delta=1e-6)
            self.assertAlmostEqual(right, at, delta=1e-6)

    def test_profile_against_multistart_oracle_in_a_long_cell(self) -> None:
        """The profile reaches the higher stationary point inside a long cell.

        With readings at 0, 1, 2, 3, 7, 8, 9 and 10 and a break at 6.5 inside
        the cell (3, 7) the likelihood has two stationary points; a single
        Fisher-scoring run from the whole-increment start ends at the lower
        one (log-likelihood about -6.79, found by ``fit_piecewise_brownian``).
        The oracle is a test-local simplex maximization from five starts.
        """
        hs = [LONG_CELL]
        for b in (6.35, 6.5):
            got = fit_at_break_time(hs, b).loglik
            want = profile_oracle(hs, b)
            self.assertGreaterEqual(got, want - 1e-6)
            self.assertLess(got - want, 1e-3)
        self.assertGreater(fit_at_break_time(hs, 6.5).loglik, -3.8)
        # No jump between neighbouring break times inside the cell.
        grid = [6.2 + 0.02 * i for i in range(31)]
        vals = [fit_at_break_time(hs, b).loglik for b in grid]
        jumps = [abs(y - x) for x, y in zip(vals[:-1], vals[1:], strict=True)]
        self.assertLess(max(jumps), 0.5)

    def test_scan_finds_the_maximum_in_an_adjacent_cell(self) -> None:
        """A higher maximum in the neighbouring long cell is found.

        With the readings 0, 1, 3.5, 4, 6.5, 7, 7.3, 9.8, 12.3, 12.6 and 13.6
        the best scan points lie around 6.67, but the cell (4, 6.5) holds a
        higher maximum near 6.005 (log-likelihood about -4.5976 against
        -4.7002 in the cell after it).
        """
        found = fit_break_time([ADJACENT_CELL])
        self.assertGreater(found.loglik, -4.60)
        self.assertAlmostEqual(found.break_time, 6.005, delta=0.05)
        self.assertGreaterEqual(
            found.loglik, fit_at_break_time([ADJACENT_CELL], 6.6515).loglik
        )

    def test_estimate_against_dense_grid(self) -> None:
        """The estimate is not below any point of a dense grid."""
        hs = self.histories(7)
        found = fit_break_time(hs)
        lo, hi = found.scan[0][0], found.scan[-1][0]
        grid = [lo + (hi - lo) * i / 120 for i in range(121)]
        best = max(fit_at_break_time(hs, b).loglik for b in grid)
        self.assertGreaterEqual(found.loglik, best - 1e-9)
        self.assertLess(found.loglik - best, 0.02)
        # A local maximum: not improved by small moves.
        for d in (-1e-3, 1e-3):
            moved = fit_at_break_time(hs, found.break_time + d).loglik
            self.assertLessEqual(moved, found.loglik + 1e-9)
        self.assertEqual(found.fit.breaks, (found.break_time,))
        self.assertEqual(found.boundary, "")
        self.assertAlmostEqual(found.break_time, 5.4, delta=1.0)

    def test_recovery_with_many_histories(self) -> None:
        """With more histories the estimate is close to the true break."""
        hs = self.histories(5, n=8)
        found = fit_break_time(hs, inner=1)
        self.assertAlmostEqual(found.break_time, 5.4, delta=0.5)
        self.assertGreater(found.fit.drifts[0], 0.0)
        self.assertLess(found.fit.drifts[1], 0.0)

    def test_range_and_refusals(self) -> None:
        """Breaks that leave too few whole increments are refused."""
        hs = self.histories(7, n=1)
        with self.assertRaises(ValueError):
            fit_at_break_time(hs, 2.0)
        with self.assertRaises(ValueError):
            fit_at_break_time(hs, 11.0)
        found = fit_break_time(hs, min_increments=4)
        self.assertGreaterEqual(found.scan[0][0], 4.0)
        self.assertLessEqual(found.scan[-1][0], 8.0)
        with self.assertRaises(ValueError):
            fit_break_time(hs, min_increments=1)
        with self.assertRaises(ValueError):
            fit_break_time(hs, min_increments=7)
        with self.assertRaises(ValueError):
            fit_break_time(hs, inner=0)
        with self.assertRaises(ValueError):
            fit_break_time(hs, search=(9.0, 3.0))
        with self.assertRaises(ValueError):
            fit_break_time(hs, search=(10.0, 11.0))
        with self.assertRaises(ValueError):
            fit_break_time([])

    @classmethod
    def lrt_data(cls) -> tuple[list[DriftHistory], list[DriftHistory]]:
        """Return a history with a strong break and one without a break."""
        rng = random.Random(11)
        ts = [float(i) for i in range(17)]
        strong = [simulate_pieces(rng, ts, 8.5, (0.8, -0.8), (0.3, 0.8))]
        flat = [simulate_pieces(rng, ts, 8.5, (0.1, 0.1), (0.6, 0.6))]
        return strong, flat

    @classmethod
    def setUpClass(cls) -> None:
        """Run the two bootstrap tests once, with the same seed."""
        strong, flat = cls.lrt_data()
        cls.res_strong = break_likelihood_ratio_test(
            strong, n_bootstrap=19, seed=3, min_increments=4, inner=1
        )
        cls.res_flat = break_likelihood_ratio_test(
            flat, n_bootstrap=19, seed=3, min_increments=4, inner=1
        )

    def test_likelihood_ratio_test_with_a_break(self) -> None:
        """A strong break gives a large statistic and a small p-value."""
        strong, _ = self.lrt_data()
        res = self.res_strong
        found = fit_break_time(strong, min_increments=4, inner=1)
        null = fit_piecewise_brownian(strong, [])
        self.assertAlmostEqual(
            res.statistic, 2.0 * (found.loglik - null.loglik), delta=1e-9
        )
        self.assertAlmostEqual(res.loglik_none, null.loglik, delta=1e-12)
        exceed = sum(1 for t in res.null_statistics if t >= res.statistic)
        self.assertAlmostEqual(
            res.p_value, (1 + exceed + res.n_failed) / 20.0, delta=1e-15
        )
        self.assertEqual(len(res.null_statistics) + res.n_failed, 19)
        self.assertGreaterEqual(min(res.null_statistics), 0.0)
        self.assertAlmostEqual(res.p_value, 1.0 / 20.0, delta=1e-15)

    def test_null_statistics_do_not_depend_on_the_fitted_model(self) -> None:
        """The statistic is pivotal under the null for given times and seed.

        With a drift removed and a scale divided out of every increment the
        profile log-likelihood of the pieces changes by a constant and the
        break estimate does not move, so the bootstrap statistics drawn from
        the fitted one-piece models of two data sets with the same reading
        times and the same seed agree.
        """
        a, b = self.res_strong, self.res_flat
        for x, y in zip(a.null_statistics, b.null_statistics, strict=True):
            self.assertAlmostEqual(x, y, delta=1e-6)
        self.assertGreater(b.p_value, 0.2)

    def test_boundary_label(self) -> None:
        """The label is set at an end of the range only without ``search``."""
        flat = self.res_flat.break_fit
        self.assertEqual(flat.boundary, "lower")
        _, flat_hist = self.lrt_data()
        held = fit_break_time(
            flat_hist, min_increments=4, search=(flat.break_time,) * 2
        )
        self.assertEqual(held.break_time, flat.break_time)
        self.assertEqual(held.boundary, "")
        self.assertEqual(self.res_strong.break_fit.boundary, "")

    def test_test_arguments(self) -> None:
        """Too few bootstrap samples are refused."""
        hs = self.histories(7, n=1)
        with self.assertRaises(ValueError):
            break_likelihood_ratio_test(hs, n_bootstrap=5)


if __name__ == "__main__":
    unittest.main()
