"""Tests of the mean-reverting and the trending sensor bias (wp11k).

No roadmap fixture covers this package, so no ``FX-`` identifier is used. Every
expected number is a closed form recomputed here or comes from an independent
route:

* ``dense``: the stacked states at all reading times conditioned on all
  readings by dense linear algebra, with the prior covariance written from the
  continuous-time laws (the Ornstein-Uhlenbeck covariance
  ``exp(-|t - s| / tau)`` form and the integrated-random-walk covariance), not
  from the discretization the filter uses;
* ``random walk``: the model of ``measurement.bias_drift`` for the limit
  ``tau -> infinity``;
* ``decimal``: the process variance ``(q tau / 2)(1 - exp(-2 dt / tau))`` in
  50-digit arithmetic;
* ``Simpson``: the trend process covariance as the integral of
  ``Phi(s) Q_c Phi(s)'`` (exact for the cubic integrand);
* seeded simulation, only as a check within a few Monte Carlo standard errors.
"""

from __future__ import annotations

import math
import unittest
from collections.abc import Callable, Sequence
from decimal import Decimal, getcontext

from uncertis.measurement import (
    BiasDriftModel,
    MeanRevertingBiasModel,
    TrendingBiasModel,
    bias_misspecification_study,
)
from uncertis.measurement.estimation.multirate_fusion import AsyncFusion
from uncertis.numerics.linalg import (
    add,
    inverse_spd,
    log_det_spd,
    matmul,
    matvec,
    solve_spd,
    transpose,
)
from uncertis.numerics.linalg.dense import Matrix, Vector

INF = float("inf")


def dense_condition(
    t0: float,
    fast_t: Sequence[float],
    fast_v: Sequence[float],
    ref_t: Sequence[float],
    ref_v: Sequence[float],
    dim: int,
    mean_fn: Callable[[float], Vector],
    cov_fn: Callable[[float, float], Matrix],
    fast_row: Vector,
    ref_row: Vector,
    fast_var: float,
    ref_var: float,
) -> tuple[list[float], list[Matrix], list[Vector], float]:
    """Condition all states on all readings densely.

    Args:
        t0: Initial time.
        fast_t: Fast reading times.
        fast_v: Fast readings.
        ref_t: Reference reading times.
        ref_v: Reference readings.
        dim: State dimension.
        mean_fn: Prior mean of the state at a time since ``t0``.
        cov_fn: Prior covariance block of the states at two times since ``t0``.
        fast_row: Observation row of the fast sensor.
        ref_row: Observation row of the reference.
        fast_var: Fast error variance.
        ref_var: Reference error variance.

    Returns:
        The distinct times, the posterior covariance blocks, the posterior
        means and the log density of the readings.

    References:
        [EQ-MEAS-FUS-082], [EQ-MEAS-FUS-083].

    """
    times = [t0, *sorted(set(fast_t) | set(ref_t))]
    k_count = len(times)
    size = dim * k_count
    cov = [[0.0] * size for _ in range(size)]
    mu: list[float] = []
    for i, ti in enumerate(times):
        mu.extend(mean_fn(ti - t0))
        for j, tj in enumerate(times):
            block = cov_fn(ti - t0, tj - t0)
            for a in range(dim):
                for b in range(dim):
                    cov[dim * i + a][dim * j + b] = block[a][b]
    rows: list[list[float]] = []
    noise: list[float] = []
    data: list[float] = []
    for t, v in zip(fast_t, fast_v, strict=True):
        row = [0.0] * size
        k = times.index(t)
        for a in range(dim):
            row[dim * k + a] = fast_row[a]
        rows.append(row)
        noise.append(fast_var)
        data.append(v)
    for t, v in zip(ref_t, ref_v, strict=True):
        row = [0.0] * size
        k = times.index(t)
        for a in range(dim):
            row[dim * k + a] = ref_row[a]
        rows.append(row)
        noise.append(ref_var)
        data.append(v)
    c_mat = tuple(tuple(r) for r in cov)
    c_mat = tuple(
        tuple(0.5 * (c_mat[i][j] + c_mat[j][i]) for j in range(size))
        for i in range(size)
    )
    h_mat = tuple(tuple(r) for r in rows)
    ch = matmul(c_mat, transpose(h_mat))
    n = len(noise)
    s_mat = add(
        matmul(h_mat, ch),
        tuple(tuple(noise[i] if i == j else 0.0 for j in range(n)) for i in range(n)),
    )
    s_mat = tuple(
        tuple(0.5 * (s_mat[i][j] + s_mat[j][i]) for j in range(n)) for i in range(n)
    )
    resid = tuple(d - h for d, h in zip(data, matvec(h_mat, tuple(mu)), strict=True))
    weighted = solve_spd(s_mat, resid)
    post_mean = tuple(m + s for m, s in zip(mu, matvec(ch, weighted), strict=True))
    post_cov = add(
        c_mat, matmul(matmul(ch, inverse_spd(s_mat)), transpose(ch)), scale=-1.0
    )
    loglik = -0.5 * (
        n * math.log(2.0 * math.pi)
        + log_det_spd(s_mat)
        + sum(a * b for a, b in zip(resid, weighted, strict=True))
    )
    blocks = [
        tuple(
            tuple(post_cov[dim * k + a][dim * k + b] for b in range(dim))
            for a in range(dim)
        )
        for k in range(k_count)
    ]
    means = [tuple(post_mean[dim * k + a] for a in range(dim)) for k in range(k_count)]
    return times, blocks, means, loglik


def ou_dense(
    model: MeanRevertingBiasModel,
    ft: list[float],
    fv: list[float],
    rt: list[float],
    rv: list[float],
) -> tuple[list[float], list[Matrix], list[Vector], float]:
    """Dense conditioning with the continuous-time Ornstein-Uhlenbeck law.

    Args:
        model: The model.
        ft: Fast times.
        fv: Fast readings.
        rt: Reference times.
        rv: Reference readings.

    Returns:
        As :func:`dense_condition`, for the state ``(x, b)``.

    References:
        [EQ-MEAS-FUS-082].

    """
    tau, mu_b = model.reversion_time, model.bias_level
    sig2 = model.drift_rate * tau / 2.0

    def mean_fn(t: float) -> Vector:
        decay = 1.0 if math.isinf(tau) else math.exp(-t / tau)
        return (
            model.quantity_prior_mean,
            mu_b + decay * (model.bias_prior_mean - mu_b),
        )

    def cov_fn(s: float, t: float) -> Matrix:
        lo, hi = min(s, t), max(s, t)
        vx = model.quantity_prior_variance + model.quantity_rate * lo
        e2 = math.exp(-2.0 * lo / tau)
        var_lo = model.bias_prior_variance * e2 + sig2 * (1.0 - e2)
        vb = math.exp(-(hi - lo) / tau) * var_lo
        return ((vx, 0.0), (0.0, vb))

    return dense_condition(
        model.initial_time,
        ft,
        fv,
        rt,
        rv,
        2,
        mean_fn,
        cov_fn,
        (1.0, 1.0),
        (1.0, 0.0),
        model.fast_variance,
        model.reference_variance,
    )


def trend_cov(model: TrendingBiasModel, s: float, t: float) -> Matrix:
    """Return the covariance of ``(x, b, c)`` at times ``s`` and ``t``.

    Written from the continuous-time law: ``c`` is a random walk and ``b`` its
    integral plus an independent diffusion.

    Args:
        model: The model.
        s: First time since the initial time.
        t: Second time.

    Returns:
        The ``3 x 3`` block ``Cov(state_s, state_t)``.

    References:
        [EQ-MEAS-FUS-083].

    """
    lo, hi = min(s, t), max(s, t)
    pb, pc = model.bias_prior_variance, model.slope_prior_variance
    qb, qc = model.level_rate, model.slope_rate
    bb = pb + s * t * pc + qb * lo + qc * (lo * lo * hi / 2.0 - lo**3 / 6.0)
    cc = pc + qc * lo
    # Cov(b_s, c_t): the slope at t drives b at s over [0, min].
    bc = s * pc + qc * (s * lo - lo * lo / 2.0)
    cb = t * pc + qc * (t * lo - lo * lo / 2.0)
    vx = model.quantity_prior_variance + model.quantity_rate * lo
    return ((vx, 0.0, 0.0), (0.0, bb, bc), (0.0, cb, cc))


def trend_dense(
    model: TrendingBiasModel,
    ft: list[float],
    fv: list[float],
    rt: list[float],
    rv: list[float],
) -> tuple[list[float], list[Matrix], list[Vector], float]:
    """Dense conditioning with the continuous-time trend law.

    Args:
        model: The model.
        ft: Fast times.
        fv: Fast readings.
        rt: Reference times.
        rv: Reference readings.

    Returns:
        As :func:`dense_condition`, for the state ``(x, b, c)``.

    References:
        [EQ-MEAS-FUS-083].

    """

    def mean_fn(t: float) -> Vector:
        return (
            model.quantity_prior_mean,
            model.bias_prior_mean + t * model.slope_prior_mean,
            model.slope_prior_mean,
        )

    return dense_condition(
        model.initial_time,
        ft,
        fv,
        rt,
        rv,
        3,
        mean_fn,
        lambda s, t: trend_cov(model, s, t),
        (1.0, 1.0, 0.0),
        (1.0, 0.0, 0.0),
        model.fast_variance,
        model.reference_variance,
    )


def max_gap(a: Sequence[float], b: Sequence[float]) -> float:
    """Return the largest absolute difference of two sequences.

    Args:
        a: First sequence.
        b: Second sequence.

    Returns:
        The largest ``|a_i - b_i|``.

    References:
        No mathematical equation is evaluated.

    """
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def compare_to_dense(
    case: unittest.TestCase,
    run: AsyncFusion,
    dense: tuple[list[float], list[Matrix], list[Vector], float],
    loglik: float,
    dim: int,
    shift: Vector | None = None,
) -> None:
    """Assert the smoother equals the dense conditioning at 1e-10.

    Args:
        case: The running test case.
        run: The ``AsyncFusion`` of the fit.
        dense: The dense result.
        loglik: Log density of the fit.
        dim: State dimension.
        shift: Added to the smoother means (the bias level of the filter
            state), or ``None``.

    References:
        [EQ-MEAS-FUS-014].

    """
    times, blocks, means, dense_ll = dense
    case.assertEqual(list(run.times), times)
    for k in range(len(times)):
        got = tuple(
            m + c
            for m, c in zip(run.smoothed_means[k], shift or (0.0,) * dim, strict=True)
        )
        case.assertLess(max_gap(got, means[k]), 1e-10)
        for a in range(dim):
            case.assertLess(
                max_gap(run.smoothed_covariances[k][a], blocks[k][a]),
                1e-10,
            )
    case.assertLess(abs(loglik - dense_ll), 1e-10 * max(1.0, abs(dense_ll)))


# One regular record and one irregular record, shared by several tests.
REG_F = [float(k) for k in range(1, 25)]
REG_R = [float(k) for k in range(6, 25, 6)]
IRR_F = [2.5, 3.1, 4.0, 4.4, 5.9, 7.2, 8.0, 10.3, 11.1, 12.6]
IRR_R = [3.6, 4.4, 9.0, 12.6]


def wiggle(times: Sequence[float], offset: float, scale: float) -> list[float]:
    """Return fixed input readings (an input, not an expected value).

    Args:
        times: Reading times.
        offset: Constant part.
        scale: Amplitude.

    Returns:
        ``offset + scale sin(1.7 t) + 0.3 cos(0.9 t)``.

    References:
        No mathematical equation is evaluated.

    """
    return [offset + scale * math.sin(1.7 * t) + 0.3 * math.cos(0.9 * t) for t in times]


class MeanRevertingTests(unittest.TestCase):
    """The Ornstein-Uhlenbeck bias against dense conditioning."""

    def test_ou_regular_grid_equals_dense_conditioning(self) -> None:
        """Regular grid: smoother, covariance and log density equal dense."""
        model = MeanRevertingBiasModel(
            quantity_rate=4e-3,
            drift_rate=0.05,
            reversion_time=7.0,
            fast_variance=0.04,
            reference_variance=0.0025,
            quantity_prior_mean=0.2,
            quantity_prior_variance=0.5,
            bias_prior_mean=0.3,
            bias_prior_variance=0.4,
        )
        fv, rv = wiggle(REG_F, 1.0, 0.5), wiggle(REG_R, 0.8, 0.2)
        fit = model.fuse(REG_F, fv, REG_R, rv)
        dense = ou_dense(model, REG_F, fv, REG_R, rv)
        compare_to_dense(self, fit.run, dense, fit.log_likelihood, 2)
        self.assertLess(max_gap(fit.bias_mean, [m[1] for m in dense[2]]), 1e-10)

    def test_ou_irregular_times_level_and_initial_time(self) -> None:
        """Irregular times, a level mu = 0.8 and an initial time of 2."""
        model = MeanRevertingBiasModel(
            quantity_rate=2e-3,
            drift_rate=0.08,
            reversion_time=3.5,
            fast_variance=0.09,
            reference_variance=0.01,
            quantity_prior_mean=-0.4,
            quantity_prior_variance=0.3,
            bias_level=0.8,
            bias_prior_mean=0.1,
            bias_prior_variance=0.25,
            initial_time=2.0,
        )
        fv, rv = wiggle(IRR_F, 0.5, 0.4), wiggle(IRR_R, 0.0, 0.3)
        fit = model.fuse(IRR_F, fv, IRR_R, rv)
        dense = ou_dense(model, IRR_F, fv, IRR_R, rv)
        compare_to_dense(self, fit.run, dense, fit.log_likelihood, 2, (0.0, 0.8))
        # The reported bias is b, not the deviation from the level.
        self.assertLess(max_gap(fit.bias_mean, [m[1] for m in dense[2]]), 1e-10)

    def test_ou_stationary_start_keeps_variance_without_data(self) -> None:
        """A stationary start has the prior bias variance at every time."""
        model = MeanRevertingBiasModel(
            quantity_rate=0.0,
            drift_rate=0.06,
            reversion_time=4.0,
            fast_variance=1.0,
            reference_variance=1.0,
            quantity_prior_mean=0.0,
            quantity_prior_variance=1.0,
            bias_level=0.5,
            bias_prior_mean=0.5,
            bias_prior_variance=0.06 * 4.0 / 2.0,
        )
        self.assertAlmostEqual(model.stationary_variance, 0.12, places=15)
        # One far-away, very noisy reference: the prediction variance of b is
        # the prior variance at every later time.
        fit = MeanRevertingBiasModel(
            **{
                **model.__dict__,
                "reference_variance": 1e12,
            }
        ).fuse([], [], [20.0], [0.0])
        self.assertLess(abs(fit.filtered_bias_variance[0] - 0.12), 1e-14)
        self.assertLess(abs(fit.run.predicted_covariances[1][1][1] - 0.12), 1e-14)

    def test_ou_infinite_reversion_time_is_the_random_walk(self) -> None:
        """Tau = infinity equals the random-walk model of bias_drift."""
        ou = MeanRevertingBiasModel(
            quantity_rate=4e-3,
            drift_rate=0.05,
            reversion_time=INF,
            fast_variance=0.04,
            reference_variance=0.0025,
            quantity_prior_mean=0.2,
            quantity_prior_variance=0.5,
            bias_prior_mean=0.3,
            bias_prior_variance=0.4,
        )
        rw = ou.to_random_walk()
        self.assertIsInstance(rw, BiasDriftModel)
        fv, rv = wiggle(REG_F, 1.0, 0.5), wiggle(REG_R, 0.8, 0.2)
        a = ou.fuse(REG_F, fv, REG_R, rv)
        b = rw.fuse(REG_F, fv, REG_R, rv)
        for name in (
            "quantity_mean",
            "quantity_variance",
            "bias_mean",
            "bias_variance",
            "filtered_bias_mean",
            "filtered_bias_variance",
        ):
            self.assertLessEqual(max_gap(getattr(a, name), getattr(b, name)), 1e-14)
        self.assertLess(abs(a.log_likelihood - b.log_likelihood), 1e-12)

    def test_ou_converges_to_the_random_walk_at_rate_one_over_tau(self) -> None:
        """The gap to the random walk falls like 1 / tau over five decades."""
        base = MeanRevertingBiasModel(
            quantity_rate=4e-3,
            drift_rate=0.05,
            reversion_time=INF,
            fast_variance=0.04,
            reference_variance=0.0025,
            quantity_prior_mean=0.2,
            quantity_prior_variance=0.5,
            bias_prior_mean=0.3,
            bias_prior_variance=0.4,
        )
        fv, rv = wiggle(REG_F, 1.0, 0.5), wiggle(REG_R, 0.8, 0.2)
        ref = base.to_random_walk().fuse(REG_F, fv, REG_R, rv)
        gaps = []
        for tau in (1e2, 1e3, 1e4, 1e5, 1e6):
            fit = base.with_reversion_time(tau).fuse(REG_F, fv, REG_R, rv)
            gaps.append(
                (
                    tau,
                    max_gap(fit.bias_mean, ref.bias_mean),
                    max_gap(fit.bias_variance, ref.bias_variance),
                )
            )
        for (t0, g0, v0), (t1, g1, v1) in zip(gaps, gaps[1:], strict=False):
            self.assertLess(g1, g0)
            self.assertLess(v1, v0)
            # A tenfold longer tau gives about a tenfold smaller gap.
            self.assertGreater(g0 / g1, 8.0)
            self.assertLess(g0 / g1, 12.0)
            self.assertGreater(v0 / v1, 8.0)
            self.assertLess(v0 / v1, 12.0)
            self.assertEqual(t1 / t0, 10.0)
        self.assertLess(gaps[-1][1], 1e-5)

    def test_ou_process_variance_against_decimal(self) -> None:
        """(q tau / 2)(1 - exp(-2 dt / tau)) equals 50-digit arithmetic."""
        getcontext().prec = 60
        model = MeanRevertingBiasModel(
            quantity_rate=0.0,
            drift_rate=0.05,
            reversion_time=9.0,
            fast_variance=1.0,
            reference_variance=1.0,
            quantity_prior_mean=0.0,
            quantity_prior_variance=1.0,
        )
        for dt in (1e-9, 1e-4, 0.3, 1.0, 12.0, 400.0):
            exact = (
                Decimal("0.05")
                * Decimal(9)
                / Decimal(2)
                * (Decimal(1) - (Decimal(-2) * Decimal(dt) / Decimal(9)).exp())
            )
            got = model.innovation_variance(dt)
            self.assertLess(abs(Decimal(got) - exact) / exact, Decimal("1e-13"))
            phi = Decimal(-dt) / Decimal(9)
            self.assertLess(
                abs(Decimal(model.transition_factor(dt)) - phi.exp()),
                Decimal("1e-15"),
            )

    def test_ou_stationary_variance_is_a_fixed_point(self) -> None:
        """phi^2 P + Q = P for P = q tau / 2, and P at long intervals."""
        model = MeanRevertingBiasModel(
            quantity_rate=0.0,
            drift_rate=0.3,
            reversion_time=2.5,
            fast_variance=1.0,
            reference_variance=1.0,
            quantity_prior_mean=0.0,
            quantity_prior_variance=1.0,
        )
        p = 0.3 * 2.5 / 2.0
        for dt in (0.1, 1.0, 7.0):
            phi = math.exp(-dt / 2.5)
            self.assertLess(
                abs(phi * phi * p + model.innovation_variance(dt) - p), 1e-15
            )
        self.assertLess(abs(model.innovation_variance(1e4) - p), 1e-15)

    def test_ou_simulation_has_the_stationary_law(self) -> None:
        """Seeded records: variance and lag-one covariance of the bias."""
        sig2 = 0.05 * 5.0 / 2.0
        model = MeanRevertingBiasModel(
            quantity_rate=0.0,
            drift_rate=0.05,
            reversion_time=5.0,
            fast_variance=0.04,
            reference_variance=0.01,
            quantity_prior_mean=0.0,
            quantity_prior_variance=1.0,
            bias_level=0.4,
            bias_prior_mean=0.4,
            bias_prior_variance=sig2,
        )
        n = 2500
        phi = math.exp(-1.0 / 5.0)
        dev_last: list[float] = []
        prod: list[float] = []
        for seed in range(n):
            rec = model.simulate(6, 1.0, 3, seed)
            dev_last.append(rec.true_bias[-1] - 0.4)
            prod.append((rec.true_bias[-2] - 0.4) * (rec.true_bias[-1] - 0.4))
        var = math.fsum(d * d for d in dev_last) / n
        se_var = sig2 * math.sqrt(2.0 / n)
        self.assertLess(abs(var - sig2), 4.0 * se_var)
        mean_prod = math.fsum(prod) / n
        se_prod = math.sqrt(math.fsum((p - mean_prod) ** 2 for p in prod) / (n - 1) / n)
        self.assertLess(abs(mean_prod - phi * sig2), 4.0 * se_prod)
        self.assertLess(abs(math.fsum(dev_last) / n), 4.0 * math.sqrt(sig2 / n))

    def test_ou_coverage_and_misspecification_cost(self) -> None:
        """Coverage of the true model, and what a wrong bias model costs."""
        truth = MeanRevertingBiasModel(
            quantity_rate=4e-4,
            drift_rate=0.02,
            reversion_time=6.0,
            fast_variance=0.04,
            reference_variance=0.0025,
            quantity_prior_mean=0.0,
            quantity_prior_variance=1.0,
            bias_prior_mean=0.0,
            bias_prior_variance=0.02 * 6.0 / 2.0,
        )
        scores = bias_misspecification_study(
            truth,
            {
                "true": truth,
                "random_walk": truth.to_random_walk(),
                "constant": truth.to_constant_bias(),
            },
            n_fast=30,
            fast_period=1.0,
            reference_every=10,
            records=200,
            seed=7000,
        )
        good = scores["true"]
        self.assertEqual(good.records, 200)
        self.assertLess(abs(good.coverage - 0.95), 4.0 * good.coverage_mcse + 0.0)
        self.assertLess(abs(good.standardized_mse - 1.0), 0.4)
        const = scores["constant"]
        walk = scores["random_walk"]
        # A constant bias ignores the reversion: it covers far less and errs more.
        self.assertLess(const.coverage, good.coverage - 0.2)
        self.assertGreater(const.bias_rmse, 1.4 * good.bias_rmse)
        self.assertGreater(const.quantity_rmse, good.quantity_rmse)
        # The true model has the highest mean log density of the readings.
        self.assertGreater(good.mean_log_likelihood, const.mean_log_likelihood)
        self.assertGreater(good.mean_log_likelihood, walk.mean_log_likelihood)

    def test_ou_invalid_arguments(self) -> None:
        """Bad parameters and arguments are rejected."""
        kwargs = {
            "quantity_rate": 0.0,
            "drift_rate": 0.1,
            "reversion_time": 5.0,
            "fast_variance": 1.0,
            "reference_variance": 1.0,
            "quantity_prior_mean": 0.0,
            "quantity_prior_variance": 1.0,
        }
        for name, bad in (
            ("reversion_time", 0.0),
            ("reversion_time", -1.0),
            ("reversion_time", float("nan")),
            ("drift_rate", -0.1),
            ("fast_variance", 0.0),
            ("bias_level", float("inf")),
        ):
            with self.assertRaises(ValueError):
                MeanRevertingBiasModel(**{**kwargs, name: bad})
        model = MeanRevertingBiasModel(**kwargs)
        with self.assertRaises(ValueError):
            model.fuse([1.0], [], [], [])
        with self.assertRaises(ValueError):
            model.fuse([], [], [], [])
        with self.assertRaises(ValueError):
            model.simulate(0, 1.0, 2, 1)
        with self.assertRaises(ValueError):
            model.simulate(5, -1.0, 2, 1)
        with self.assertRaises(ValueError):
            model.innovation_variance(-1.0)
        with self.assertRaises(ValueError):
            bias_misspecification_study(
                model,
                {"m": model},
                n_fast=5,
                fast_period=1.0,
                reference_every=2,
                records=1,
            )


class TrendingTests(unittest.TestCase):
    """The trending bias against dense conditioning."""

    def model(self, **kw: float) -> TrendingBiasModel:
        """Return a trend model with overridable fields.

        Args:
            **kw: Fields to override.

        Returns:
            The model.

        References:
            No mathematical equation is evaluated.

        """
        params: dict[str, float] = {
            "quantity_rate": 3e-3,
            "fast_variance": 0.05,
            "reference_variance": 0.004,
            "quantity_prior_mean": 0.1,
            "quantity_prior_variance": 0.4,
            "level_rate": 0.01,
            "slope_rate": 2e-3,
            "bias_prior_mean": -0.2,
            "bias_prior_variance": 0.3,
            "slope_prior_mean": 0.05,
            "slope_prior_variance": 0.01,
        }
        params.update(kw)
        return TrendingBiasModel(**params)

    def test_trend_regular_grid_equals_dense_conditioning(self) -> None:
        """Random slope and level: smoother equals dense at 1e-10."""
        model = self.model()
        fv, rv = wiggle(REG_F, 1.0, 0.5), wiggle(REG_R, 0.8, 0.2)
        fit = model.fuse(REG_F, fv, REG_R, rv)
        dense = trend_dense(model, REG_F, fv, REG_R, rv)
        compare_to_dense(self, fit.run, dense, fit.log_likelihood, 3)
        slopes, svars = model.slope_estimate(fit)
        self.assertLess(max_gap(slopes, [m[2] for m in dense[2]]), 1e-10)
        self.assertLess(max_gap(svars, [c[2][2] for c in dense[1]]), 1e-10)

    def test_trend_irregular_times_and_initial_time(self) -> None:
        """Irregular times and an initial time of 2."""
        model = self.model(initial_time=2.0, slope_rate=0.01, level_rate=0.0)
        fv, rv = wiggle(IRR_F, 0.5, 0.4), wiggle(IRR_R, 0.0, 0.3)
        fit = model.fuse(IRR_F, fv, IRR_R, rv)
        dense = trend_dense(model, IRR_F, fv, IRR_R, rv)
        compare_to_dense(self, fit.run, dense, fit.log_likelihood, 3)

    def test_trend_constant_slope_equals_dense_conditioning(self) -> None:
        """No level or slope noise: a straight line with a random slope."""
        model = self.model(level_rate=0.0, slope_rate=0.0)
        fv, rv = wiggle(REG_F, 1.0, 0.5), wiggle(REG_R, 0.8, 0.2)
        fit = model.fuse(REG_F, fv, REG_R, rv)
        dense = trend_dense(model, REG_F, fv, REG_R, rv)
        compare_to_dense(self, fit.run, dense, fit.log_likelihood, 3)
        # With a constant slope its posterior variance never increases in time.
        _, svars = model.slope_estimate(fit, filtered=True)
        for a, b in zip(svars, svars[1:], strict=False):
            self.assertLessEqual(b, a + 1e-15)

    def test_trend_process_covariance_against_simpson(self) -> None:
        """Q is the integral of Phi(s) Q_c Phi(s)' over the interval."""
        model = self.model()
        for dt in (0.2, 1.0, 3.7):
            f, q = model._discretize(dt)  # noqa: SLF001
            self.assertEqual(f[1][2], dt)
            # Continuous noise intensity of (b, c): diag(q_b, q_c).
            n = 400
            h = dt / n
            acc = [[0.0, 0.0], [0.0, 0.0]]
            for i in range(n + 1):
                s = dt - i * h  # time remaining after the noise enters
                wgt = (1.0 if i in (0, n) else 4.0 if i % 2 else 2.0) * h / 3.0
                phi = ((1.0, s), (0.0, 1.0))
                core = ((model.level_rate, 0.0), (0.0, model.slope_rate))
                m = matmul(matmul(phi, core), transpose(phi))
                for a in range(2):
                    for b in range(2):
                        acc[a][b] += wgt * m[a][b]
            for a in range(2):
                for b in range(2):
                    self.assertLess(abs(acc[a][b] - q[1 + a][1 + b]), 1e-14)
            self.assertEqual(q[0][0], model.quantity_rate * dt)

    def test_trend_without_slope_is_the_random_walk(self) -> None:
        """A slope with prior variance 1e-14 and no slope noise is a walk."""
        model = self.model(
            slope_rate=0.0, slope_prior_variance=1e-14, slope_prior_mean=0.0
        )
        rw = model.to_random_walk()
        fv, rv = wiggle(REG_F, 1.0, 0.5), wiggle(REG_R, 0.8, 0.2)
        a = model.fuse(REG_F, fv, REG_R, rv)
        b = rw.fuse(REG_F, fv, REG_R, rv)
        # The slope is 1e-7 sd, so the paths differ by at most 24 * 1e-7.
        self.assertLess(max_gap(a.bias_mean, b.bias_mean), 5e-6)
        self.assertLess(max_gap(a.quantity_mean, b.quantity_mean), 5e-6)
        self.assertLess(max_gap(a.bias_variance, b.bias_variance), 5e-6)
        self.assertLess(abs(a.log_likelihood - b.log_likelihood), 5e-6)

    def test_trend_simulation_variance_of_the_level(self) -> None:
        """Seeded records: variance and mean of b at the last tick."""
        model = self.model()
        n = 2500
        t_end = 12.0
        pb, pc = 0.3, 0.01
        qb, qc = 0.01, 2e-3
        var_exact = pb + t_end**2 * pc + qb * t_end + qc * t_end**3 / 3.0
        mean_exact = -0.2 + 0.05 * t_end
        vals = [model.simulate(12, 1.0, 4, s).true_bias[-1] for s in range(n)]
        mean = math.fsum(vals) / n
        var = math.fsum((v - mean) ** 2 for v in vals) / (n - 1)
        self.assertLess(abs(mean - mean_exact), 4.0 * math.sqrt(var_exact / n))
        self.assertLess(abs(var - var_exact), 4.0 * var_exact * math.sqrt(2.0 / n))

    def test_trend_coverage_and_the_cost_of_ignoring_the_trend(self) -> None:
        """The true model covers; the walk and the constant bias do not."""
        truth = self.model(
            quantity_rate=4e-4,
            level_rate=2e-3,
            slope_rate=1e-5,
            fast_variance=0.04,
            reference_variance=0.0025,
            bias_prior_variance=0.1,
            slope_prior_mean=0.04,
            slope_prior_variance=0.0004,
        )
        scores = bias_misspecification_study(
            truth,
            {
                "true": truth,
                "walk": truth.to_random_walk(),
                "constant": truth.to_random_walk().ignoring_drift(),
            },
            n_fast=30,
            fast_period=1.0,
            reference_every=10,
            records=200,
            seed=9100,
        )
        good = scores["true"]
        self.assertLess(abs(good.coverage - 0.95), 4.0 * good.coverage_mcse)
        self.assertLess(abs(good.standardized_mse - 1.0), 0.4)
        self.assertLess(scores["walk"].coverage, good.coverage - 0.05)
        self.assertLess(scores["constant"].coverage, good.coverage - 0.3)
        self.assertGreater(scores["constant"].bias_rmse, 2.0 * good.bias_rmse)
        self.assertGreater(scores["walk"].bias_rmse, good.bias_rmse)
        self.assertGreater(good.mean_log_likelihood, scores["walk"].mean_log_likelihood)

    def test_trend_invalid_arguments(self) -> None:
        """Bad parameters and arguments are rejected."""
        with self.assertRaises(ValueError):
            self.model(slope_rate=-1.0)
        with self.assertRaises(ValueError):
            self.model(slope_prior_variance=0.0)
        with self.assertRaises(ValueError):
            self.model(slope_prior_mean=float("nan"))
        model = self.model()
        with self.assertRaises(ValueError):
            model.fuse([1.0, 2.0], [0.0], [], [])
        with self.assertRaises(ValueError):
            model.simulate(3, 0.0, 1, 1)
        with self.assertRaises(ValueError):
            bias_misspecification_study(
                model,
                {},
                n_fast=5,
                fast_period=1.0,
                reference_every=2,
                records=3,
            )


if __name__ == "__main__":
    unittest.main()
