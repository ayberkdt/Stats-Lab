"""Tests for the tail-event gain and the nonlinear exchange search (ADR-0303).

Expected values are the stored fixtures of work package 12 (FX-12-EIG-SCALAR,
FX-12-COPT-CALIBRATION) or oracles recomputed in the test by a different
route: a dense quadrature of the joint law of the data and the event in one
and two parameter dimensions, a scan of all ordered designs with an
independently coded posterior variance and quadrature, explicit two-by-two
determinants, and the goal-oriented exchange search of the library. Monte
Carlo is used only as an independent check within a few standard errors with
a fixed seed.

References:
    [REF-LINDLEY-1956], [REF-RYAN-2003], [REF-FEDOROV-1972],
    [REF-ATTIA-ALEXANDERIAN-SAIBABA-2018].

"""

from __future__ import annotations

import itertools
import math
import unittest

from uncertis.core.random_streams import resolve_stream
from uncertis.measurement.design import (
    ExactDesign,
    MeasurementAwareDesignProblem,
    NonlinearForwardProblem,
    best_tail_event_design,
    enumerate_nonlinear_design,
    goal_oriented_exchange_design,
    local_design_criterion,
    nested_tail_event_gain,
    nonlinear_exchange_design,
    pseudo_bayesian_design_criterion,
    tail_event_information_gain,
)
from uncertis.numerics.linalg import log_det_spd


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


class StoredValueMixin(unittest.TestCase):
    """Assertion against a stored decimal."""

    def assertStored(self, actual: float, text: str) -> None:
        """Assert ``actual`` equals the decimal ``text`` to its last digit.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(abs(actual - float(text)), half_unit(text))


def simpson(function, lower: float, upper: float, panels: int) -> float:  # type: ignore[no-untyped-def]
    """Return a composite Simpson integral.

    References:
        [REF-UNCERTIS-VALIDATION]. Evaluates a quadrature.

    """
    width = (upper - lower) / panels
    total = function(lower) + function(upper)
    for k in range(1, panels):
        total += (4.0 if k % 2 else 2.0) * function(lower + k * width)
    return total * width / 3.0


def normal_pdf(x: float, mean: float, var: float) -> float:
    """Return the normal density.

    References:
        [REF-UNCERTIS-VALIDATION]. Evaluates a density.

    """
    return math.exp(-0.5 * (x - mean) ** 2 / var) / math.sqrt(2.0 * math.pi * var)


def mutual_information(joint: dict[int, list[float]], weights: list[float]) -> float:
    """Return ``sum_z int p(y, z) ln(p(y, z) / (p(y) P(z))) dy`` on a y grid.

    ``joint[z][k]`` is ``p(y_k, z)`` and ``weights[k]`` the quadrature weight.

    References:
        [REF-UNCERTIS-VALIDATION]. Evaluates a mutual information.

    """
    prob = {
        z: math.fsum(w * v for w, v in zip(weights, joint[z], strict=True))
        for z in joint
    }
    total = 0.0
    for k, w in enumerate(weights):
        marginal = sum(joint[z][k] for z in joint)
        for z in joint:
            value = joint[z][k]
            if value > 0.0:
                total += w * value * math.log(value / (marginal * prob[z]))
    return total


def scan_linear(
    mean: tuple[float, ...],
    cov: tuple[tuple[float, ...], ...],
    rows: list[tuple[float, ...]],
    variances: list[float],
    a: tuple[float, ...],
    c: float,
) -> float:
    """Return the tail gain by explicit posterior algebra and a plain trapezoid.

    The posterior covariance is written with the matrix inversion lemma on the
    data side (``V - V F' (F V F' + R)^-1 F V``) for one or two parameters, and
    the expectation is a trapezoid sum over the standardized posterior mean on
    ``[-10, 10]``.

    References:
        [REF-UNCERTIS-VALIDATION]. Evaluates the gain by a second route.

    """
    p = len(mean)
    n = len(rows)
    s_mat = [
        [
            sum(rows[i][u] * cov[u][v] * rows[j][v] for u in range(p) for v in range(p))
            + (variances[i] if i == j else 0.0)
            for j in range(n)
        ]
        for i in range(n)
    ]
    if n == 1:
        inv = [[1.0 / s_mat[0][0]]]
    elif n == 2:
        det = s_mat[0][0] * s_mat[1][1] - s_mat[0][1] * s_mat[1][0]
        inv = [
            [s_mat[1][1] / det, -s_mat[0][1] / det],
            [-s_mat[1][0] / det, s_mat[0][0] / det],
        ]
    else:
        # general n by Gauss-Jordan on a copy
        aug = [
            s_mat[i][:] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)
        ]
        for col in range(n):
            piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
            aug[col], aug[piv] = aug[piv], aug[col]
            scale = aug[col][col]
            aug[col] = [v / scale for v in aug[col]]
            for r in range(n):
                if r != col:
                    f = aug[r][col]
                    aug[r] = [x - f * y for x, y in zip(aug[r], aug[col], strict=True)]
        inv = [row[n:] for row in aug]
    va = [sum(cov[u][v] * a[v] for v in range(p)) for u in range(p)]
    fva = [sum(rows[i][u] * va[u] for u in range(p)) for i in range(n)]
    var0 = sum(a[u] * va[u] for u in range(p))
    reduction = sum(fva[i] * inv[i][j] * fva[j] for i in range(n) for j in range(n))
    var_post = var0 - reduction
    mu0 = sum(a[u] * mean[u] for u in range(p))
    s = math.sqrt(var_post)
    tau = math.sqrt(reduction)

    def entropy(u: float) -> float:
        """Return the binary entropy of the normal cdf at ``u``.

        References:
            [REF-UNCERTIS-VALIDATION].

        """
        pr = 0.5 * (1.0 + math.erf(u / math.sqrt(2.0)))
        pr = min(max(pr, 1e-300), 1.0 - 1e-16)
        return -pr * math.log(pr) - (1 - pr) * math.log(1 - pr)

    steps = 8000
    grid = [-10.0 + 20.0 * k / steps for k in range(steps + 1)]
    expected = 0.0
    for k, z in enumerate(grid):
        weight = 0.5 if k in (0, steps) else 1.0
        expected += weight * normal_pdf(z, 0.0, 1.0) * entropy((mu0 + tau * z - c) / s)
    expected *= 20.0 / steps
    return entropy((mu0 - c) / math.sqrt(var0)) - expected


class TailGainQuadratureTests(unittest.TestCase):
    """The tail gain against dense quadrature in one and two dimensions."""

    def test_tail_gain_one_dimension_dense_quadrature(self) -> None:
        """One parameter, one reading: joint grid of ``(theta, y)`` at 3e-8."""
        x, r, m, v, c = 1.5, 0.8, 0.3, 1.44, 0.9
        problem = MeasurementAwareDesignProblem(
            candidates=[x], basis=lambda p: (p[0],), noise_variance=lambda p: r
        )
        result = tail_event_information_gain(problem, (x,), (m,), ((v,),), (1.0,), c)
        sd = math.sqrt(v)
        ymean, ysd = x * m, math.sqrt(x * x * v + r)
        panels = 600
        ys = [ymean - 9 * ysd + 18 * ysd * k / panels for k in range(panels + 1)]
        weights = []
        for k in range(panels + 1):
            weights.append((4.0 if k % 2 else 2.0) * (18 * ysd / panels) / 3.0)
        weights[0] = weights[-1] = (18 * ysd / panels) / 3.0

        def mass(y: float, lower: float, upper: float) -> float:
            """Return ``int N(y; x t, r) pi(t) dt`` over ``[lower, upper]``."""
            return simpson(
                lambda t: normal_pdf(y, x * t, r) * normal_pdf(t, m, v),
                lower,
                upper,
                400,
            )

        joint = {
            1: [mass(y, c, m + 12 * sd) for y in ys],
            0: [mass(y, m - 12 * sd, c) for y in ys],
        }
        dense = mutual_information(joint, weights)
        self.assertLess(abs(result.gain - dense), 3e-8)
        self.assertGreater(result.gain, 0.0)

    def test_tail_gain_two_dimensions_dense_quadrature(self) -> None:
        """Two parameters, one reading: a 2-D midpoint grid of theta and a y grid."""
        r = 0.9
        mean = (0.2, 0.7)
        cov = ((1.0, 0.3), (0.3, 0.6))
        a, c = (1.0, 0.5), 0.9
        problem = MeasurementAwareDesignProblem(
            candidates=[1.0], basis=lambda p: (1.0, p[0]), noise_variance=lambda p: r
        )
        result = tail_event_information_gain(problem, (1.0,), mean, cov, a, c)
        det = cov[0][0] * cov[1][1] - cov[0][1] ** 2
        inv = (
            (cov[1][1] / det, -cov[0][1] / det),
            (-cov[1][0] / det, cov[0][0] / det),
        )
        side = 110
        lo = (mean[0] - 7.0, mean[1] - 6.0)
        hi = (mean[0] + 7.0, mean[1] + 6.0)
        h0, h1 = (hi[0] - lo[0]) / side, (hi[1] - lo[1]) / side
        cells = []
        for i in range(side):
            t0 = lo[0] + (i + 0.5) * h0
            for j in range(side):
                t1 = lo[1] + (j + 0.5) * h1
                d0, d1 = t0 - mean[0], t1 - mean[1]
                quad = d0 * (inv[0][0] * d0 + inv[0][1] * d1) + d1 * (
                    inv[1][0] * d0 + inv[1][1] * d1
                )
                dens = math.exp(-0.5 * quad) / (2 * math.pi * math.sqrt(det))
                cells.append((t0 + t1, 1 if t0 + 0.5 * t1 > c else 0, dens * h0 * h1))
        ymean = mean[0] + mean[1]
        ysd = math.sqrt(cov[0][0] + 2 * cov[0][1] + cov[1][1] + r)
        panels = 100
        width = 18 * ysd / panels
        ys = [ymean - 9 * ysd + width * k for k in range(panels + 1)]
        weights = [(4.0 if k % 2 else 2.0) * width / 3.0 for k in range(panels + 1)]
        weights[0] = weights[-1] = width / 3.0
        joint: dict[int, list[float]] = {0: [], 1: []}
        for y in ys:
            acc = [0.0, 0.0]
            for mu, flag, mass in cells:
                acc[flag] += mass * normal_pdf(y, mu, r)
            joint[0].append(acc[0])
            joint[1].append(acc[1])
        dense = mutual_information(joint, weights)
        self.assertLess(abs(result.gain - dense), 1e-3)
        self.assertGreater(result.gain, 0.0)


class TailGainDesignTests(StoredValueMixin):
    """Structure of the gain, the nested estimator and the design choice."""

    def setUp(self) -> None:
        """Build the straight-line problem used by the design tests."""
        self.problem = MeasurementAwareDesignProblem(
            candidates=[-1, -0.5, 0, 0.5, 1], basis=lambda p: (1.0, p[0])
        )
        self.prior = ((1.0, 0.2), (0.2, 0.5))

    def test_tail_gain_matches_second_route_for_all_ordered_designs(self) -> None:
        """All 125 ordered three-run designs agree with an independent scan."""
        pool = self.problem.candidates
        best = (-1.0, ())
        for chosen in itertools.product(range(len(pool)), repeat=3):
            points = tuple(pool[i] for i in chosen)
            got = tail_event_information_gain(
                self.problem, points, (0.0, 1.0), self.prior, (1.0, 0.5), 0.5
            ).gain
            rows = [(1.0, pool[i][0]) for i in chosen]
            want = scan_linear((0.0, 1.0), self.prior, rows, [1.0] * 3, (1.0, 0.5), 0.5)
            self.assertLess(abs(got - want), 1e-9)
            if want > best[0] + 1e-12:
                best = (want, tuple(sorted(chosen)))
        result = best_tail_event_design(
            self.problem, 3, (0.0, 1.0), self.prior, (1.0, 0.5), 0.5
        )
        self.assertEqual(result.evaluated, 35)
        self.assertEqual(result.indices, best[1])
        self.assertLess(abs(result.gain - best[0]), 1e-9)

    def test_tail_gain_is_invariant_to_run_order_and_bounded(self) -> None:
        """The gain does not depend on the order and is below ``ln 2``."""
        one = tail_event_information_gain(
            self.problem, (-1, 0, 1), (0.0, 1.0), self.prior, (1.0, 0.5), 0.5
        )
        two = tail_event_information_gain(
            self.problem, (1, -1, 0), (0.0, 1.0), self.prior, (1.0, 0.5), 0.5
        )
        self.assertLess(abs(one.gain - two.gain), 1e-13)
        self.assertLess(one.gain, math.log(2.0))
        self.assertLess(abs(one.prior_entropy - math.log(2.0)), 1e-15)
        self.assertLess(
            abs(one.gain - (one.prior_entropy - one.expected_posterior_entropy)),
            1e-15,
        )

    def test_fx_12_copt_calibration_tail_design(self) -> None:
        """FX-12-COPT-CALIBRATION: the tail design is the c-optimal design."""
        problem = MeasurementAwareDesignProblem(
            candidates=[-1, 1], basis=lambda p: (1.0, p[0])
        )
        prior = ((1e8, 0.0), (0.0, 1e8))
        a = (1.0, 0.6)
        result = best_tail_event_design(problem, 5, (0.0, 0.0), prior, a, 0.0)
        self.assertEqual(result.indices, (0, 1, 1, 1, 1))
        gain = tail_event_information_gain(
            problem, result.design, (0.0, 0.0), prior, a, 0.0
        )
        self.assertStored(5.0 * gain.posterior_sd**2, "1.0")
        equal = tail_event_information_gain(
            problem, (-1, -1, 1, 1), (0.0, 0.0), prior, a, 0.0
        )
        self.assertStored(4.0 * equal.posterior_sd**2, "1.36")
        self.assertGreater(gain.gain, equal.gain)

    def test_nested_tail_gain_within_standard_errors(self) -> None:
        """Nested Monte Carlo against the exact gain within three errors."""
        exact = tail_event_information_gain(
            self.problem, (-1, 0, 1), (0.0, 1.0), self.prior, (1.0, 0.5), 0.5
        ).gain
        est = nested_tail_event_gain(
            self.problem,
            (-1, 0, 1),
            (0.0, 1.0),
            self.prior,
            lambda t: t[0] + 0.5 * t[1],
            0.5,
            outer=400,
            inner=200,
            seed=2,
        )
        self.assertLess(abs(est.value - exact), 3.0 * est.standard_error)
        self.assertGreater(est.standard_error, 0.0)
        self.assertGreater(est.event_rate, 0.3)
        self.assertLess(est.event_rate, 0.7)

    def test_nested_tail_gain_nonlinear_target_is_positive(self) -> None:
        """A nonlinear target gives a positive gain below ``ln 2``."""
        est = nested_tail_event_gain(
            self.problem,
            (-1, 0, 1),
            (0.0, 1.0),
            self.prior,
            lambda t: t[1] ** 2 + 0.3 * t[0],
            1.0,
            outer=200,
            inner=100,
            seed=5,
        )
        self.assertGreater(est.value, 0.0)
        self.assertLess(est.value, math.log(2.0) + 3.0 * est.standard_error)

    def test_tail_validation(self) -> None:
        """Invalid arguments raise ``ValueError``."""
        args = (self.problem, (0,), (0.0, 1.0), self.prior)
        with self.assertRaises(ValueError):
            tail_event_information_gain(*args, (0.0, 0.0), 0.0)
        with self.assertRaises(ValueError):
            tail_event_information_gain(*args, (1.0,), 0.0)
        with self.assertRaises(ValueError):
            nested_tail_event_gain(*args, lambda t: t[0], 0.0, outer=1)
        with self.assertRaises(ValueError):
            best_tail_event_design(
                self.problem, 0, (0.0, 1.0), self.prior, (1.0, 0.5), 0.0
            )


def line_problem(noise=None) -> NonlinearForwardProblem:  # type: ignore[no-untyped-def]
    """Return a straight-line response with an analytic gradient.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    return NonlinearForwardProblem(
        candidates=[-1.0, -0.5, 0.0, 0.5, 1.0],
        response=lambda x, t: t[0] + t[1] * x[0],
        noise_variance=noise,
        gradient=lambda x, t: (1.0, x[0]),
    )


def decay_problem(analytic: bool) -> NonlinearForwardProblem:
    """Return the exponential-decay response ``t0 exp(-t1 x)``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    return NonlinearForwardProblem(
        candidates=[0.2 * k for k in range(1, 9)],
        response=lambda x, t: t[0] * math.exp(-t[1] * x[0]),
        noise_variance=lambda x: 0.05 + 0.02 * x[0],
        gradient=(
            (
                lambda x, t: (
                    math.exp(-t[1] * x[0]),
                    -t[0] * x[0] * math.exp(-t[1] * x[0]),
                )
            )
            if analytic
            else None
        ),
    )


def decay_criterion(
    points: list[float], theta: tuple[float, float], prior_precision: float
) -> float:
    """Return ``ln det(M + P)`` with explicit two-by-two algebra.

    References:
        [REF-UNCERTIS-VALIDATION]. Evaluates a log determinant.

    """
    m00 = m01 = m11 = 0.0
    for x in points:
        w = 1.0 / (0.05 + 0.02 * x)
        e = math.exp(-theta[1] * x)
        g0, g1 = e, -theta[0] * x * e
        m00 += w * g0 * g0
        m01 += w * g0 * g1
        m11 += w * g1 * g1
    m00 += prior_precision
    m11 += prior_precision
    det = m00 * m11 - m01 * m01
    return math.log(det) if det > 1e-9 * m00 * m11 else -math.inf


class NonlinearSearchTests(StoredValueMixin):
    """The nonlinear criteria and the exchange search."""

    def test_nonlinear_search_equals_linear_exchange_search(self) -> None:
        """For a linear response the search is the library's D-criterion search."""
        prior = ((1.5, 0.3), (0.3, 0.8))
        noise = lambda x: 0.5 + x[0] ** 2  # noqa: E731
        linear = MeasurementAwareDesignProblem(
            candidates=[-1.0, -0.5, 0.0, 0.5, 1.0],
            basis=lambda p: (1.0, p[0]),
            noise_variance=noise,
        )
        reference = goal_oriented_exchange_design(
            linear, (1.0, 0.0), 4, prior_covariance=prior
        ).d_design
        analytic = nonlinear_exchange_design(
            line_problem(noise), 4, guess=(0.3, 2.0), prior_covariance=prior
        )
        numeric = nonlinear_exchange_design(
            NonlinearForwardProblem(
                candidates=line_problem().candidates,
                response=lambda x, t: t[0] + t[1] * x[0],
                noise_variance=noise,
            ),
            4,
            guess=(0.3, 2.0),
            prior_covariance=prior,
        )
        self.assertEqual(analytic.design, reference)
        self.assertEqual(numeric.design, reference)
        info = [[0.0, 0.0], [0.0, 0.0]]
        det = prior[0][0] * prior[1][1] - prior[0][1] ** 2
        info[0][0], info[1][1] = prior[1][1] / det, prior[0][0] / det
        info[0][1] = info[1][0] = -prior[0][1] / det
        for x in reference.runs():
            w = 1.0 / noise(x)
            f = (1.0, x[0])
            for i in range(2):
                for j in range(2):
                    info[i][j] += w * f[i] * f[j]
        dense = log_det_spd(tuple(tuple(r) for r in info))
        self.assertLess(abs(analytic.criterion - dense), 1e-12)
        self.assertLess(abs(numeric.criterion - dense), 1e-8)
        local = local_design_criterion(
            line_problem(noise), reference, (9.0, -4.0), prior
        )
        bayes = pseudo_bayesian_design_criterion(
            line_problem(noise), reference, (0.0, 1.0), prior, draws=7
        )
        self.assertLess(abs(local - dense), 1e-12)
        self.assertLess(abs(bayes - dense), 1e-12)

    def test_fx_12_eig_scalar_from_the_criterion(self) -> None:
        """FX-12-EIG-SCALAR: ``(crit + ln V) / 2`` is the stored gain."""
        problem = NonlinearForwardProblem(
            candidates=[1.0],
            response=lambda x, t: x[0] * t[0],
            gradient=lambda x, t: (x[0],),
        )
        crit = local_design_criterion(problem, (1.0,), (0.0,), ((4.0,),))
        self.assertStored(0.5 * (crit + math.log(4.0)), "0.8047189562")
        bayes = pseudo_bayesian_design_criterion(
            problem, (1.0,), (0.0,), ((4.0,),), draws=3
        )
        self.assertStored(0.5 * (bayes + math.log(4.0)), "0.8047189562")

    def test_numerical_gradient_matches_analytic(self) -> None:
        """The five-point stencil is exact to rounding for a smooth response."""
        numeric, analytic = decay_problem(False), decay_problem(True)
        theta = (1.3, 0.8)
        for x in numeric.candidates:
            a = analytic.gradient_at(x, theta)
            b = numeric.gradient_at(x, theta)
            for u, v in zip(a, b, strict=True):
                self.assertLess(abs(u - v), 1e-7 * (1.0 + abs(u)))

    def test_local_criterion_against_explicit_algebra(self) -> None:
        """The local criterion equals the explicit two-by-two determinant."""
        problem = decay_problem(True)
        design = (0.4, 0.4, 1.0, 1.6)
        got = local_design_criterion(
            problem, design, (1.2, 0.9), ((2.0, 0.0), (0.0, 2.0))
        )
        want = decay_criterion([0.4, 0.4, 1.0, 1.6], (1.2, 0.9), 0.5)
        self.assertLess(abs(got - want), 1e-12)

    def test_pseudo_bayesian_is_mean_of_local_over_the_draws(self) -> None:
        """The pseudo-Bayesian value is the mean of explicit local values."""
        problem = decay_problem(True)
        mean, var, draws, seed = (1.0, 1.0), (0.04, 0.09), 5, 11
        # prior precision enters as 1/var on the diagonal
        values = []
        generator = resolve_stream(seed).child("pseudo-bayes").generator()
        for _ in range(draws):
            z = [generator.gauss(0.0, 1.0) for _ in range(2)]
            theta = (mean[0] + 0.2 * z[0], mean[1] + 0.3 * z[1])
            m00 = m01 = m11 = 0.0
            for x in (0.4, 1.0, 1.6):
                w = 1.0 / (0.05 + 0.02 * x)
                e = math.exp(-theta[1] * x)
                g0, g1 = e, -theta[0] * x * e
                m00 += w * g0 * g0
                m01 += w * g0 * g1
                m11 += w * g1 * g1
            m00 += 1.0 / var[0]
            m11 += 1.0 / var[1]
            values.append(math.log(m00 * m11 - m01 * m01))
        want = math.fsum(values) / draws
        got = pseudo_bayesian_design_criterion(
            problem,
            (0.4, 1.0, 1.6),
            mean,
            ((var[0], 0.0), (0.0, var[1])),
            draws=draws,
            seed=seed,
        )
        self.assertLess(abs(got - want), 1e-12)

    def test_exchange_search_against_scan_of_all_ordered_designs(self) -> None:
        """Exchange and enumeration reach the best of all 512 ordered designs."""
        problem = decay_problem(True)
        guess = (1.2, 0.9)
        pool = [x[0] for x in problem.candidates]
        best = max(
            itertools.product(range(len(pool)), repeat=3),
            key=lambda ch: decay_criterion([pool[i] for i in ch], guess, 0.0),
        )
        top = decay_criterion([pool[i] for i in best], guess, 0.0)
        scan = enumerate_nonlinear_design(problem, 3, guess=guess)
        self.assertEqual(scan.evaluated, 120)
        # (0.2, 0.2, 1.2) and (0.2, 1.2, 1.2) tie exactly, so compare values
        chosen = decay_criterion([pool[i] for i in scan.indices], guess, 0.0)
        self.assertLess(abs(chosen - top), 1e-12)
        self.assertLess(abs(scan.criterion - top), 1e-12)
        found = nonlinear_exchange_design(problem, 3, guess=guess, restarts=4)
        again = decay_criterion([pool[i] for i in found.indices], guess, 0.0)
        self.assertLess(abs(again - top), 1e-12)
        self.assertLess(abs(found.criterion - top), 1e-12)
        self.assertTrue(found.converged)

    def test_pseudo_bayesian_exchange_against_enumeration(self) -> None:
        """The pseudo-Bayesian exchange equals the enumeration on small sets."""
        problem = decay_problem(False)
        prior = ((0.04, 0.0), (0.0, 0.09))
        kwargs = {
            "criterion": "pseudo_bayesian",
            "prior_mean": (1.0, 1.0),
            "prior_covariance": prior,
            "draws": 12,
            "seed": 3,
        }
        scan = enumerate_nonlinear_design(problem, 4, **kwargs)  # type: ignore[arg-type]
        found = nonlinear_exchange_design(
            problem,
            4,
            restarts=4,
            **kwargs,  # type: ignore[arg-type]
        )
        self.assertEqual(scan.evaluated, 330)
        self.assertLess(abs(found.criterion - scan.criterion), 1e-12)
        again = pseudo_bayesian_design_criterion(
            problem, scan.design, (1.0, 1.0), prior, draws=12, seed=3
        )
        self.assertLess(abs(again - scan.criterion), 1e-12)

    def test_local_design_depends_on_the_guess(self) -> None:
        """The locally optimal design moves with the guess of the decay rate."""
        problem = decay_problem(True)
        slow = enumerate_nonlinear_design(problem, 3, guess=(1.0, 0.2))
        fast = enumerate_nonlinear_design(problem, 3, guess=(1.0, 3.0))
        self.assertNotEqual(slow.design, fast.design)

    def test_nonlinear_validation(self) -> None:
        """Invalid arguments raise."""
        problem = decay_problem(True)
        with self.assertRaises(ValueError):
            nonlinear_exchange_design(problem, 3)
        with self.assertRaises(ValueError):
            nonlinear_exchange_design(problem, 0, guess=(1.0, 1.0))
        with self.assertRaises(ValueError):
            nonlinear_exchange_design(
                problem, 3, criterion="pseudo_bayesian", prior_mean=(1.0, 1.0)
            )
        with self.assertRaises(ValueError):
            local_design_criterion(problem, (0.3,), (1.0, 1.0))
        with self.assertRaises(ValueError):
            NonlinearForwardProblem(candidates=[1.0, 1.0], response=lambda x, t: 0.0)
        with self.assertRaises(ValueError):
            enumerate_nonlinear_design(problem, 0, guess=(1.0, 1.0))
        self.assertEqual(
            local_design_criterion(problem, ExactDesign(((0.2,),), (3,)), (1.0, 1.0)),
            -math.inf,
        )


if __name__ == "__main__":
    unittest.main()
