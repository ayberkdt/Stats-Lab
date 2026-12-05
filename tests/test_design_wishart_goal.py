"""Tests for the unknown-covariance gain and the goal-oriented gain (ADR-0291).

Expected values are the stored fixtures FX-12-EIG-SCALAR (one Gaussian reading,
the known-covariance limit) and FX-12-COPT-CALIBRATION (the c-optimal straight
line design for one prediction point) or independent computations recomputed
in the test: dense Kronecker and joint-Gaussian determinants by own Gauss-Jordan
elimination, the multivariate t density, numerical integrals of ``-p ln p`` and
of a three-way mutual information, brute-force enumeration of every ordered
design, and the existing unknown-scale gain of
``design.measurement_design_scale`` for ``d = 1``. Monte Carlo is used only as
an independent check within a few standard errors with a fixed seed.

References:
    [REF-LINDLEY-1956], [REF-CHALONER-VERDINELLI-1995], [REF-RYAN-2003],
    [REF-ANDERSON-2003], [REF-ATTIA-ALEXANDERIAN-SAIBABA-2018].

"""

from __future__ import annotations

import itertools
import math
import random
import unittest

from uncertis.measurement.design import (
    MeasurementAwareDesignProblem,
    best_goal_design,
    independent_prior_noise_gain,
    linear_target_information_gain,
    linearized_goal_gain,
    matrix_t_log_density,
    nested_goal_gain,
    nested_wishart_noise_gain,
    numerical_target_jacobian,
    rank_goal_designs,
    unknown_scale_information_gain,
    wishart_excess_leading_term,
    wishart_noise_information_gain,
)
from uncertis.numerics.special.polygamma import digamma

SIGMA = ((2.0, 0.3), (0.3, 1.5))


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


def eliminate(matrix: list[list[float]]) -> tuple[float, list[list[float]]]:
    """Return ``ln |det A|`` and ``A^-1`` by Gauss-Jordan with pivoting.

    References:
        [REF-UNCERTIS-VALIDATION]. Independent of the library routines.

    """
    n = len(matrix)
    a = [
        row[:] + [1.0 if i == j else 0.0 for j in range(n)]
        for i, row in enumerate(matrix)
    ]
    log_det = 0.0
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        a[col], a[pivot] = a[pivot], a[col]
        d = a[col][col]
        log_det += math.log(abs(d))
        a[col] = [v / d for v in a[col]]
        for r in range(n):
            if r != col:
                f = a[r][col]
                a[r] = [x - f * y for x, y in zip(a[r], a[col], strict=True)]
    return log_det, [row[n:] for row in a]


def chol(a: list[list[float]]) -> list[list[float]]:
    """Return the lower Cholesky factor by the textbook recursion.

    References:
        [REF-UNCERTIS-VALIDATION]. Independent of the library routines.

    """
    n = len(a)
    low = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(low[i][k] * low[j][k] for k in range(j))
            low[i][j] = math.sqrt(a[i][i] - s) if i == j else (a[i][j] - s) / low[j][j]
    return low


def mat_mul(a, b):
    """Return the product of two nested lists.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    return [
        [sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))]
        for i in range(len(a))
    ]


def transpose(a):
    """Return the transpose of a nested list.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    return [list(col) for col in zip(*a, strict=True)]


def lgamma_d(a: float, d: int) -> float:
    """Return ``ln Gamma_d(a)`` from the definition.

    References:
        [REF-ANDERSON-2003]. Evaluates the multivariate gamma function.

    """
    return 0.25 * d * (d - 1) * math.log(math.pi) + sum(
        math.lgamma(a - 0.5 * j) for j in range(d)
    )


def straight_line() -> MeasurementAwareDesignProblem:
    """Return the straight-line problem with noise variance ``0.4 + 0.5 x^2``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    return MeasurementAwareDesignProblem(
        candidates=(-1.0, -0.5, 0.0, 0.5, 1.0),
        basis=lambda x: (1.0, x[0]),
        noise_variance=lambda x: 0.4 + 0.5 * x[0] ** 2,
    )


def constant_problem() -> MeasurementAwareDesignProblem:
    """Return the one-parameter problem with noise variance ``1 + x``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    return MeasurementAwareDesignProblem(
        candidates=(0.0, 1.0),
        basis=lambda x: (1.0,),
        noise_variance=lambda x: 1.0 + x[0],
    )


def rows_and_variances(problem, design):
    """Return the basis rows and variances of a design.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    pts = [(x,) for x in design]
    return [list(problem.basis(p)) for p in pts], [problem.variance_at(p) for p in pts]


def vfv(rows, v):
    """Return ``F V F'``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    return mat_mul(mat_mul(rows, v), transpose(rows))


class WishartGainTests(StoredValueMixin):
    """Closed forms of the gain with an unknown noise covariance matrix."""

    def test_fx_12_eig_scalar_known_noise_limit(self) -> None:
        """FX-12-EIG-SCALAR: one reading, prior 4, noise 1, large ``nu``."""
        problem = MeasurementAwareDesignProblem(
            candidates=(0.0,), basis=lambda x: (1.0,), noise_variance=lambda x: 1.0
        )
        nu = 1.0e3
        gain = wishart_noise_information_gain(problem, [0.0], ((4.0,),), ((1.0,),), nu)
        self.assertStored(gain.known_noise, "0.8047189562")
        self.assertAlmostEqual(gain.known_noise, 0.5 * math.log(5.0), delta=1e-15)
        lead = wishart_excess_leading_term(1, 1, 1, nu)
        self.assertAlmostEqual((gain.theta - gain.known_noise) / lead, 1.0, delta=5e-3)

    def test_d1_equals_the_unknown_scale_gain(self) -> None:
        """For one response the gains equal those of the inverse-gamma prior."""
        problem = straight_line()
        design = [-1.0, -1.0, 0.5, 1.0, 0.0]
        prior = ((2.0, 0.3), (0.3, 1.0))
        for shape in (0.6, 1.5, 3.0, 12.0):
            existing = unknown_scale_information_gain(problem, design, prior, shape)
            for psi in (0.7, 3.0):
                new = wishart_noise_information_gain(
                    problem, design, prior, ((psi,),), 2.0 * shape
                )
                self.assertAlmostEqual(new.theta, existing.theta, delta=1e-12)
                self.assertAlmostEqual(new.joint, existing.joint, delta=1e-12)
                self.assertAlmostEqual(
                    new.known_noise, existing.known_noise, delta=1e-12
                )
                self.assertAlmostEqual(new.penalty, existing.penalty, delta=1e-12)

    def test_known_noise_term_equals_the_dense_kronecker_gain(self) -> None:
        """``d G`` equals the dense gain of the Kronecker-structured law."""
        problem = straight_line()
        design = [-1.0, 0.0, 0.5, 1.0]
        prior = [[2.0, 0.3], [0.3, 1.0]]
        rows, variances = rows_and_variances(problem, design)
        n, d = len(rows), 2
        r = [[variances[i] if i == j else 0.0 for j in range(n)] for i in range(n)]
        fvf = vfv(rows, prior)
        a = [[r[i][j] + fvf[i][j] for j in range(n)] for i in range(n)]
        dense1 = [
            [a[i][j] * SIGMA[x][y] for j in range(n) for y in range(d)]
            for i in range(n)
            for x in range(d)
        ]
        dense0 = [
            [r[i][j] * SIGMA[x][y] for j in range(n) for y in range(d)]
            for i in range(n)
            for x in range(d)
        ]
        expected = 0.5 * (eliminate(dense1)[0] - eliminate(dense0)[0])
        gain = wishart_noise_information_gain(problem, design, prior, SIGMA, 5.0)
        self.assertAlmostEqual(gain.known_noise, expected, delta=1e-12)

    def test_excess_over_known_noise_has_the_stated_rate(self) -> None:
        """``theta - d G`` is ``n p d (d + 1) / (4 nu^2)`` to leading order."""
        problem = straight_line()
        design = [-1.0, 0.0, 1.0]
        prior = ((2.0, 0.3), (0.3, 1.0))
        errors = []
        for nu in (500.0, 1000.0, 2000.0, 4000.0):
            gain = wishart_noise_information_gain(problem, design, prior, SIGMA, nu)
            lead = wishart_excess_leading_term(3, 2, 2, nu)
            self.assertGreater(gain.theta, gain.known_noise)
            errors.append(1.0 - (gain.theta - gain.known_noise) / lead)
        self.assertLess(abs(errors[1]), 5e-3)
        self.assertLess(abs(errors[3]), 1.5e-3)
        # The relative error of the leading term is of order 1 / nu.
        self.assertAlmostEqual(
            1000.0 * errors[1] / (4000.0 * errors[3]), 1.0, delta=0.1
        )
        self.assertAlmostEqual(gain.theta, gain.known_noise + lead, delta=2e-3 * lead)

    def test_gain_about_the_covariance_does_not_depend_on_the_design(self) -> None:
        """``I(Y; Sigma)`` depends on ``n``, ``d`` and ``nu`` only."""
        problem = straight_line()
        first = wishart_noise_information_gain(
            problem, [-1.0, 0.0, 1.0], ((2.0, 0.3), (0.3, 1.0)), SIGMA, 5.0
        )
        second = wishart_noise_information_gain(
            problem,
            [0.5, 0.5, 1.0],
            ((0.5, 0.0), (0.0, 4.0)),
            ((3.0, 1.0), (1.0, 2.0)),
            5.0,
        )
        self.assertAlmostEqual(first.covariance, second.covariance, delta=1e-12)
        self.assertAlmostEqual(
            first.joint - first.covariance, first.known_noise, delta=1e-12
        )
        self.assertNotAlmostEqual(first.theta, second.theta, delta=1e-3)

    def test_validation(self) -> None:
        """Invalid inputs are rejected."""
        problem = straight_line()
        prior = ((2.0, 0.3), (0.3, 1.0))
        with self.assertRaises(ValueError):
            wishart_noise_information_gain(problem, [0.0], prior, SIGMA, 1.0)
        with self.assertRaises(ValueError):
            wishart_noise_information_gain(
                problem, [0.0], prior, ((1.0, 2.0), (2.0, 1.0)), 5.0
            )
        with self.assertRaises(ValueError):
            wishart_noise_information_gain(problem, [0.0], ((1.0,),), SIGMA, 5.0)
        with self.assertRaises(ValueError):
            wishart_noise_information_gain(problem, [], prior, SIGMA, 5.0)
        with self.assertRaises(ValueError):
            wishart_excess_leading_term(0, 1, 1, 5.0)
        with self.assertRaises(ValueError):
            nested_wishart_noise_gain(problem, [0.0], prior, SIGMA, 5.0, outer=1)


class MatrixTDensityTests(unittest.TestCase):
    """The matrix-t density and entropy against independent computations."""

    def test_one_run_is_a_multivariate_t_density(self) -> None:
        """For ``n = 1`` the density is a t density with ``nu - d + 1`` d.o.f."""
        w = [[2.0, 0.4, 0.1], [0.4, 1.5, 0.3], [0.1, 0.3, 1.0]]
        nu, r = 6.5, 0.7
        d = 3
        m = nu - d + 1.0
        scale = [[r * w[i][j] / m for j in range(d)] for i in range(d)]
        log_det, inverse = eliminate(scale)
        y = [0.3, -0.8, 1.1]
        quad = sum(y[i] * inverse[i][j] * y[j] for i in range(d) for j in range(d))
        expected = (
            math.lgamma(0.5 * (m + d))
            - math.lgamma(0.5 * m)
            - 0.5 * d * math.log(m * math.pi)
            - 0.5 * log_det
            - 0.5 * (m + d) * math.log1p(quad / m)
        )
        actual = matrix_t_log_density([y], [[0.0] * d], [[r]], w, nu)
        self.assertAlmostEqual(actual, expected, delta=1e-12)

    def test_one_response_is_a_multivariate_t_density(self) -> None:
        """For ``d = 1`` the density is a t density with ``nu`` d.o.f."""
        a = [[1.0, 0.4], [0.4, 2.0]]
        nu, w = 4.5, 1.7
        scale = [[w * a[i][j] / nu for j in range(2)] for i in range(2)]
        log_det, inverse = eliminate(scale)
        y = [0.9, -1.4]
        quad = sum(y[i] * inverse[i][j] * y[j] for i in range(2) for j in range(2))
        expected = (
            math.lgamma(0.5 * (nu + 2))
            - math.lgamma(0.5 * nu)
            - math.log(nu * math.pi)
            - 0.5 * log_det
            - 0.5 * (nu + 2) * math.log1p(quad / nu)
        )
        actual = matrix_t_log_density([[y[0]], [y[1]]], [[0.0], [0.0]], a, [[w]], nu)
        self.assertAlmostEqual(actual, expected, delta=1e-12)

    def test_entropy_of_a_two_response_law_by_quadrature(self) -> None:
        """``H(Y)`` of the closed form equals the integral of ``-p ln p``."""
        nu, d = 6.0, 2
        r = 1.0
        m = nu - d + 1.0
        const = (
            math.lgamma(0.5 * (m + d))
            - math.lgamma(0.5 * m)
            - 0.5 * d * math.log(m * math.pi)
            + 0.5 * d * math.log(m / r)
        )
        step, span = 0.12, 24.0
        points = [-span + step * k for k in range(int(2 * span / step) + 1)]
        total = 0.0
        for u in points:
            for v in points:
                log_p = const - 0.5 * (m + d) * math.log1p((u * u + v * v) / r)
                total -= math.exp(log_p) * log_p
        total *= step * step
        # closed form of the entropy of MT(0, r, W, nu) for one run
        core = -(
            -0.5 * d * math.log(math.pi)
            + lgamma_d(0.5 * (nu + 1), d)
            - lgamma_d(0.5 * nu, d)
        ) + 0.5 * (nu + 1) * sum(
            digamma(0.5 * (nu - i + 1)) - digamma(0.5 * (nu - i)) for i in range(d)
        )
        expected = core + 0.5 * d * math.log(r) + 0.5 * math.log(1.0)
        self.assertAlmostEqual(total, expected, delta=2e-4)


class WishartSimulationTests(unittest.TestCase):
    """Closed forms and estimators against simulation."""

    def test_gains_about_sigma_and_b_sigma_by_simulation(self) -> None:
        """MC of ``ln p(Y | Sigma) - ln p(Y)`` and of the joint gain."""
        problem = straight_line()
        design = [-1.0, 0.5]
        prior = [[1.0, 0.0], [0.0, 0.5]]
        nu, d, n, p = 5, 2, 2, 2
        psi = [[2.0, 0.3], [0.3, 1.5]]
        gain = wishart_noise_information_gain(problem, design, prior, psi, float(nu))
        rows, variances = rows_and_variances(problem, design)
        r = [[variances[i] if i == j else 0.0 for j in range(n)] for i in range(n)]
        fvf = vfv(rows, prior)
        a = [[r[i][j] + fvf[i][j] for j in range(n)] for i in range(n)]
        lv = chol(prior)
        psi_inv = eliminate(psi)[1]
        lpi = chol(psi_inv)
        rng = random.Random(20261203)
        cov_terms, joint_terms = [], []
        for _ in range(4000):
            prec = [[0.0] * d for _ in range(d)]
            for _ in range(nu):
                z = [rng.gauss(0.0, 1.0) for _ in range(d)]
                x = [sum(lpi[i][k] * z[k] for k in range(i + 1)) for i in range(d)]
                for i in range(d):
                    for j in range(d):
                        prec[i][j] += x[i] * x[j]
            log_det_prec, sigma = eliminate(prec)
            ls = chol(sigma)
            zb = [[rng.gauss(0.0, 1.0) for _ in range(d)] for _ in range(p)]
            b = mat_mul(mat_mul(lv, zb), transpose(ls))
            ze = [[rng.gauss(0.0, 1.0) for _ in range(d)] for _ in range(n)]
            e = mat_mul(ze, transpose(ls))
            y = [
                [
                    sum(rows[i][k] * b[k][j] for k in range(p))
                    + math.sqrt(variances[i]) * e[i][j]
                    for j in range(d)
                ]
                for i in range(n)
            ]
            log_p = matrix_t_log_density(y, [[0.0] * d] * n, a, psi, float(nu))
            # ln p(Y | Sigma): rows with covariance a (x) Sigma
            wa = mat_mul(eliminate(a)[1], y)
            quad = sum(
                prec[j][k] * sum(y[i][j] * wa[i][k] for i in range(n))
                for j in range(d)
                for k in range(d)
            )
            log_given_sigma = (
                -0.5 * n * d * math.log(2.0 * math.pi)
                - 0.5 * d * eliminate(a)[0]
                + 0.5 * n * log_det_prec
                - 0.5 * quad
            )
            cov_terms.append(log_given_sigma - log_p)
            res = [
                [
                    (y[i][j] - sum(rows[i][k] * b[k][j] for k in range(p)))
                    / math.sqrt(variances[i])
                    for j in range(d)
                ]
                for i in range(n)
            ]
            quad_full = sum(
                prec[j][k] * sum(res[i][j] * res[i][k] for i in range(n))
                for j in range(d)
                for k in range(d)
            )
            log_full = (
                -0.5 * n * d * math.log(2.0 * math.pi)
                - 0.5 * d * sum(math.log(v) for v in variances)
                + 0.5 * n * log_det_prec
                - 0.5 * quad_full
            )
            joint_terms.append(log_full - log_p)
        for terms, expected in (
            (cov_terms, gain.covariance),
            (joint_terms, gain.joint),
        ):
            mean = sum(terms) / len(terms)
            se = math.sqrt(
                sum((t - mean) ** 2 for t in terms) / (len(terms) - 1) / len(terms)
            )
            self.assertLess(abs(mean - expected), 3.5 * se)

    def test_nested_estimate_matches_the_closed_form(self) -> None:
        """Nested MC of the gain about ``B`` equals the closed form in MCSE."""
        problem = constant_problem()
        design = [0.0, 1.0]
        prior = ((1.0,),)
        nu = 4.0
        gain = wishart_noise_information_gain(problem, design, prior, SIGMA, nu)
        est = nested_wishart_noise_gain(
            problem, design, prior, SIGMA, nu, outer=200, inner=150, seed=5
        )
        self.assertLess(abs(est.value - gain.theta), 3.5 * est.standard_error)
        # the exact conditional log density averages to the negative entropy
        n, p, d = 2, 1, 2
        nup = nu + p
        core = (
            0.5 * n * d * math.log(math.pi)
            - lgamma_d(0.5 * (nup + n), d)
            + lgamma_d(0.5 * nup, d)
            + 0.5
            * (nup + n)
            * sum(
                digamma(0.5 * (nup - i + n)) - digamma(0.5 * (nup - i))
                for i in range(d)
            )
        )
        dsum = sum(
            digamma(0.5 * (nu - i + p)) - digamma(0.5 * (nu - i)) for i in range(d)
        )
        rows, variances = rows_and_variances(problem, design)
        entropy = (
            core
            + 0.5 * d * sum(math.log(v) for v in variances)
            + 0.5 * n * (eliminate([list(r) for r in SIGMA])[0] + dsum)
        )
        self.assertLess(
            abs(est.conditional_mean + entropy), 3.5 * est.conditional_standard_error
        )

    def test_independent_prior_estimate_against_quadrature(self) -> None:
        """For ``n = d = p = 1`` the marginal law is a normal-t convolution."""
        problem = MeasurementAwareDesignProblem(
            candidates=(0.0,), basis=lambda x: (1.0,), noise_variance=lambda x: 1.5
        )
        nu, psi, v, r = 4.0, 2.0, 0.8, 1.5
        est = independent_prior_noise_gain(
            problem,
            [0.0],
            ((v,),),
            ((1.0,),),
            ((psi,),),
            nu,
            outer=300,
            inner=200,
            seed=9,
        )
        scale2 = r * psi / nu

        def t_pdf(x: float) -> float:
            """Return the density of the scaled t law of the noise.

            References:
                [REF-UNCERTIS-VALIDATION]. Student t density.

            """
            return math.exp(
                math.lgamma(0.5 * (nu + 1))
                - math.lgamma(0.5 * nu)
                - 0.5 * math.log(nu * math.pi * scale2)
                - 0.5 * (nu + 1) * math.log1p(x * x / (nu * scale2))
            )

        def normal_pdf(x: float) -> float:
            """Return the density of the prior of ``F B``.

            References:
                [REF-UNCERTIS-VALIDATION]. Normal density.

            """
            return math.exp(-0.5 * x * x / v) / math.sqrt(2.0 * math.pi * v)

        step = 0.05
        count = int(24.0 / step)
        grid = [step * k for k in range(-count, count + 1)]
        normal = [normal_pdf(x) for x in grid]
        t_values = [t_pdf(x) for x in grid]
        size = len(grid)
        marginal_entropy = 0.0
        for j in range(size):
            density = (
                sum(
                    normal[k] * t_values[j - k + count]
                    for k in range(size)
                    if 0 <= j - k + count < size
                )
                * step
            )
            if density > 1e-300:
                marginal_entropy -= density * math.log(density) * step
        conditional_entropy = -sum(t * math.log(t) for t in t_values) * step
        reference = marginal_entropy - conditional_entropy
        self.assertLess(abs(est.value - reference), 3.5 * est.standard_error)
        self.assertLess(
            abs(est.conditional_mean + conditional_entropy),
            3.5 * est.conditional_standard_error,
        )


class LinearTargetTests(StoredValueMixin):
    """The gain of a linear target against dense matrix algebra."""

    def dense_gain(self, problem, design, prior, g, h):
        """Return the mutual information of ``y`` and ``G theta + h xi``.

        References:
            [REF-COVER-THOMAS-2006]. Joint-Gaussian mutual information.

        """
        rows, variances = rows_and_variances(problem, design)
        n, q = len(rows), len(g)
        c_tau = vfv(g, prior)
        for i in range(q):
            c_tau[i][i] += h * h
        c_y = vfv(rows, prior)
        for i in range(n):
            c_y[i][i] += variances[i]
        cross = mat_mul(mat_mul(g, prior), transpose(rows))
        joint = [c_tau[i] + cross[i] for i in range(q)] + [
            [cross[j][i] for j in range(q)] + c_y[i] for i in range(n)
        ]
        return 0.5 * (eliminate(c_tau)[0] + eliminate(c_y)[0] - eliminate(joint)[0])

    def test_linear_target_equals_the_dense_joint_gaussian(self) -> None:
        """The closed form equals the joint-Gaussian determinant formula."""
        problem = straight_line()
        prior = [[1.0, 0.2], [0.2, 0.5]]
        design = [-1.0, 0.0, 0.5, 1.0]
        for g, h in (
            ([[1.0, 0.5]], 0.0),
            ([[1.0, 0.5]], 0.4),
            ([[1.0, 0.0], [0.3, 1.0]], 0.0),
        ):
            expected = self.dense_gain(problem, design, prior, g, h)
            actual = linear_target_information_gain(
                problem, design, prior, g, target_noise=h
            )
            self.assertAlmostEqual(actual, expected, delta=1e-12)

    def test_linearised_equals_the_linear_gain_for_a_linear_target(self) -> None:
        """For a linear ``g`` the linearised gain equals the exact gain."""
        problem = straight_line()
        prior = [[1.0, 0.2], [0.2, 0.5]]
        design = [-1.0, 0.0, 0.5, 1.0]
        mean = (0.3, 1.2)

        def target(t):
            """Return an affine target of two components.

            References:
                [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

            """
            return (2.0 + t[0] + 0.5 * t[1], 0.3 * t[0] - t[1])

        def jacobian(t):
            """Return the analytic Jacobian of the affine target.

            References:
                [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

            """
            return ((1.0, 0.5), (0.3, -1.0))

        for h in (0.0, 0.3):
            exact = self.dense_gain(
                problem, design, prior, [[1.0, 0.5], [0.3, -1.0]], h
            )
            analytic = linearized_goal_gain(
                problem, design, mean, prior, target, jacobian=jacobian, target_noise=h
            )
            numeric = linearized_goal_gain(
                problem, design, mean, prior, target, target_noise=h
            )
            self.assertAlmostEqual(analytic.gain, exact, delta=1e-12)
            self.assertAlmostEqual(numeric.gain, exact, delta=1e-12)

    def test_numerical_jacobian_is_exact_for_a_quartic(self) -> None:
        """The five-point stencil is exact for a polynomial of degree four."""

        def target(t):
            """Return a quartic target.

            References:
                [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

            """
            return (t[0] ** 4 - 2.0 * t[0] * t[1] ** 3 + t[1],)

        jac = numerical_target_jacobian(target, (0.7, -0.4), (0.1, 0.2))
        self.assertAlmostEqual(jac[0][0], 4 * 0.7**3 - 2 * (-0.4) ** 3, delta=1e-12)
        self.assertAlmostEqual(jac[0][1], -6 * 0.7 * 0.16 + 1.0, delta=1e-12)

    def test_fx_12_copt_calibration_masses(self) -> None:
        """FX-12-COPT-CALIBRATION: masses 0.8 and 0.2 are best, factor 1.0."""
        problem = MeasurementAwareDesignProblem(
            candidates=(-1.0, 1.0), basis=lambda x: (1.0, x[0])
        )
        x0 = 0.6
        prior = ((1e8, 0.0), (0.0, 1e8))
        target = lambda t: (t[0] + x0 * t[1],)  # noqa: E731
        best = best_goal_design(problem, 5, (0.0, 0.0), prior, target)
        plus = sum(1 for p in best.design if p[0] == 1.0)
        self.assertStored(plus / 5.0, "0.8")
        post = linearized_goal_gain(
            problem, best.design, (0.0, 0.0), prior, target
        ).posterior_covariance[0][0]
        self.assertStored(5.0 * post, "1.0")
        self.assertAlmostEqual(5.0 * post, 1.0, delta=1e-6)
        equal = linearized_goal_gain(
            problem, [-1.0, -1.0, 1.0, 1.0], (0.0, 0.0), prior, target
        ).posterior_covariance[0][0]
        self.assertAlmostEqual(4.0 * equal, 1.36, delta=1e-6)

    def test_validation(self) -> None:
        """Invalid inputs are rejected."""
        problem = straight_line()
        prior = ((1.0, 0.0), (0.0, 1.0))
        with self.assertRaises(ValueError):
            linear_target_information_gain(
                problem, [0.0, 1.0], prior, ((1.0, 0.0),), target_noise=-1.0
            )
        with self.assertRaises(ValueError):
            linear_target_information_gain(
                problem, [0.0, 1.0], prior, ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0))
            )
        with self.assertRaises(ValueError):
            linearized_goal_gain(
                problem, [0.0, 1.0], (0.0, 0.0), prior, lambda t: (t[0] ** 2,)
            )
        with self.assertRaises(ValueError):
            nested_goal_gain(
                problem,
                [0.0, 1.0],
                (0.0, 0.0),
                prior,
                lambda t: (t[0],),
                target_noise=0.0,
            )
        with self.assertRaises(ValueError):
            rank_goal_designs(
                problem, [[0.0]], (0.0, 0.0), prior, lambda t: (t[0],), method="bad"
            )


class NonlinearTargetTests(unittest.TestCase):
    """Nested and linearised gains of a nonlinear target."""

    def test_nested_equals_the_linear_gain_of_a_linear_target(self) -> None:
        """Nested MC of the smoothed linear target equals the closed form."""
        problem = straight_line()
        prior = ((1.0, 0.2), (0.2, 0.5))
        design = [-1.0, 0.0, 1.0]
        target = lambda t: (t[0] + 0.5 * t[1],)  # noqa: E731
        for h, seed in ((0.3, 2), (0.6, 3)):
            exact = linear_target_information_gain(
                problem, design, prior, ((1.0, 0.5),), target_noise=h
            )
            est = nested_goal_gain(
                problem,
                design,
                (0.0, 1.0),
                prior,
                target,
                target_noise=h,
                outer=200,
                inner=250,
                seed=seed,
            )
            self.assertLess(abs(est.value - exact), 3.5 * est.standard_error)

    def test_square_target_against_a_three_way_quadrature(self) -> None:
        """``g = theta^2``: quadrature of the mutual information of ``(ybar, tau)``."""
        problem = constant_problem()
        mean, var, h = 1.0, 0.25, 0.3
        design = [0.0, 0.0, 1.0]
        s2 = 1.0 / sum(1.0 / problem.variance_at((x,)) for x in design)

        def npdf(x: float, mu: float, v: float) -> float:
            """Return the normal density.

            References:
                [REF-UNCERTIS-VALIDATION]. Normal density.

            """
            return math.exp(-0.5 * (x - mu) ** 2 / v) / math.sqrt(2.0 * math.pi * v)

        sd = math.sqrt(var)
        n_t, n_y, n_tau = 160, 120, 140
        thetas = [mean - 6 * sd + 12 * sd * k / (n_t - 1) for k in range(n_t)]
        w = [npdf(t, mean, var) * 12 * sd / (n_t - 1) for t in thetas]
        sy = math.sqrt(var + s2)
        ys = [mean - 7 * sy + 14 * sy * j / (n_y - 1) for j in range(n_y)]
        dy = 14 * sy / (n_y - 1)
        lo, hi = -5 * h, max(t * t for t in thetas) + 5 * h
        taus = [lo + (hi - lo) * j / (n_tau - 1) for j in range(n_tau)]
        dtau = (hi - lo) / (n_tau - 1)
        a = [[w[k] * npdf(y, thetas[k], s2) for k in range(n_t)] for y in ys]
        b = [[npdf(tau, thetas[k] ** 2, h * h) for tau in taus] for k in range(n_t)]
        p_y = [sum(row) for row in a]
        p_tau = [sum(w[k] * b[k][j] for k in range(n_t)) for j in range(n_tau)]
        reference = 0.0
        for j in range(n_y):
            for m in range(n_tau):
                joint = sum(a[j][k] * b[k][m] for k in range(n_t))
                if joint > 1e-300:
                    reference += (
                        joint * math.log(joint / (p_y[j] * p_tau[m])) * dy * dtau
                    )
        self.assertAlmostEqual(reference, 0.200761, delta=1e-6)
        target = lambda t: (t[0] ** 2,)  # noqa: E731
        est = nested_goal_gain(
            problem,
            design,
            (mean,),
            ((var,),),
            target,
            target_noise=h,
            outer=300,
            inner=300,
            seed=4,
        )
        self.assertLess(abs(est.value - reference), 3.5 * est.standard_error)
        lin = linearized_goal_gain(
            problem, design, (mean,), ((var,),), target, target_noise=h
        )
        # the linearisation misses the curvature of the target
        self.assertGreater(lin.gain - reference, 0.01)
        self.assertLess(lin.gain - reference, 0.03)

    def test_design_choice_against_brute_force(self) -> None:
        """The exhaustive search equals a scan of every ordered design."""
        problem = straight_line()
        prior = [[1.0, 0.2], [0.2, 0.5]]
        mean = (0.0, 1.0)
        target = lambda t: (t[0] + 0.5 * t[1],)  # noqa: E731
        best = best_goal_design(problem, 3, mean, prior, target)
        self.assertEqual(best.evaluated, 35)
        scores = {}
        for tup in itertools.product(problem.candidates, repeat=3):
            rows = [list(problem.basis(p)) for p in tup]
            var = [problem.variance_at(p) for p in tup]
            info = [
                [
                    sum(rows[i][a] * rows[i][b] / var[i] for i in range(3))
                    for b in range(2)
                ]
                for a in range(2)
            ]
            vinv = eliminate([r[:] for r in prior])[1]
            post = eliminate(
                [[vinv[a][b] + info[a][b] for b in range(2)] for a in range(2)]
            )[1]
            g = [1.0, 0.5]
            v0 = sum(g[a] * prior[a][b] * g[b] for a in range(2) for b in range(2))
            v1 = sum(g[a] * post[a][b] * g[b] for a in range(2) for b in range(2))
            scores[tuple(sorted(p[0] for p in tup))] = 0.5 * math.log(v0 / v1)
        top = max(scores.values())
        chosen = tuple(sorted(p[0] for p in best.design))
        self.assertAlmostEqual(best.gain, top, delta=1e-12)
        self.assertAlmostEqual(scores[chosen], top, delta=1e-12)
        self.assertEqual(chosen, (0.5, 0.5, 0.5))
        # the D-optimal design for theta is another one
        d_best = max(
            itertools.combinations_with_replacement(problem.candidates, 3),
            key=lambda tup: self.theta_gain(problem, tup, prior),
        )
        self.assertNotEqual(tuple(p[0] for p in d_best), chosen)

    def theta_gain(self, problem, tup, prior):
        """Return the gain about ``theta`` by a dense determinant.

        References:
            [REF-CHALONER-VERDINELLI-1995]. Dense evaluation of the gain.

        """
        rows = [list(problem.basis(p)) for p in tup]
        var = [problem.variance_at(p) for p in tup]
        m = [[1.0 if a == b else 0.0 for b in range(2)] for a in range(2)]
        for a in range(2):
            for b in range(2):
                m[a][b] += sum(
                    sum(prior[a][k] * rows[i][k] for k in range(2))
                    * rows[i][b]
                    / var[i]
                    for i in range(len(rows))
                )
        return 0.5 * eliminate(m)[0]

    def test_nested_ranking_agrees_with_the_linearised_ranking(self) -> None:
        """For a mildly nonlinear target the two rankings of three designs agree."""
        problem = straight_line()
        prior = ((1.0, 0.2), (0.2, 0.5))
        target = lambda t: (math.exp(0.3 * (t[0] + 0.5 * t[1])),)  # noqa: E731
        designs = [[0.5, 0.5, 0.5], [-1.0, 0.0, 1.0], [-1.0, -1.0, -1.0]]
        linear = rank_goal_designs(
            problem, designs, (0.0, 1.0), prior, target, target_noise=0.2
        )
        nested = rank_goal_designs(
            problem,
            designs,
            (0.0, 1.0),
            prior,
            target,
            method="nested",
            target_noise=0.2,
            outer=150,
            inner=150,
            seed=6,
        )
        self.assertEqual([r.design for r in linear], [r.design for r in nested])
        self.assertEqual(linear[0].design, ((0.5,), (0.5,), (0.5,)))
        self.assertGreater(nested[0].gain, nested[1].gain)
        self.assertGreater(nested[1].gain, nested[2].gain)


if __name__ == "__main__":
    unittest.main()
