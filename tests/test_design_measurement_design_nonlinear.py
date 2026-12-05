"""Tests for nonlinear gain criteria, correlated noise and changeover orders (ADR-0240).

Expected values are the stored fixtures of work package 12 (FX-12-EIG-SCALAR,
FX-12-EIG-SHARED-OFFSET) or independent computations recomputed in the test:
a dense log-determinant of the marginal covariance, the hand formula of two
correlated readings of one parameter, a quadrature of the exact expected
information gain of a one-parameter nonlinear model, the nested and Laplace
estimators of the library for independent noise, and brute-force enumeration
of every distinct order of the runs. Monte Carlo is used only as an
independent check within a few standard errors with a fixed seed.

References:
    [REF-LINDLEY-1956], [REF-CHALONER-VERDINELLI-1995], [REF-RYAN-2003],
    [REF-TIERNEY-KADANE-1986], [REF-ATKINSON-DONEV-TOBIAS-2007].

"""

from __future__ import annotations

import math
import random
import unittest
from itertools import permutations

from uncertis.measurement.design import (
    ChangeoverCosts,
    LevelChangeoverCosts,
    MeasurementAwareDesignProblem,
    NonlinearExperimentModel,
    RampCost,
    best_level_run_order,
    best_run_order,
    correlated_noise_covariance,
    exact_correlated_design_gain,
    exact_design_information_gain,
    gaussian_information_gain_general_noise,
    laplace_correlated_gain,
    laplace_eig,
    level_run_order_cost,
    linearized_correlated_gain,
    nested_correlated_gain,
    nested_monte_carlo_eig,
)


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


def log_abs_det(matrix: list[list[float]]) -> float:
    """Return ``ln |det A|`` by Gaussian elimination with partial pivoting.

    References:
        [REF-UNCERTIS-VALIDATION]. Independent of the library routines.

    """
    a = [row[:] for row in matrix]
    n = len(a)
    total = 0.0
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        if pivot != col:
            a[col], a[pivot] = a[pivot], a[col]
        total += math.log(abs(a[col][col]))
        for r in range(col + 1, n):
            factor = a[r][col] / a[col][col]
            for c in range(col, n):
                a[r][c] -= factor * a[col][c]
    return total


def dense_gain(
    f: list[list[float]], s: list[list[float]], c: list[list[float]]
) -> float:
    """Return ``1/2 [ln det(F S F' + C) - ln det C]`` with dense products.

    References:
        [EQ-MEAS-DES-050]. The marginal-covariance form of the gain.

    """
    n, p = len(f), len(s)
    fs = [
        [sum(f[i][k] * s[k][j] for k in range(p)) for j in range(p)] for i in range(n)
    ]
    marginal = [
        [sum(fs[i][k] * f[j][k] for k in range(p)) + c[i][j] for j in range(n)]
        for i in range(n)
    ]
    return 0.5 * (log_abs_det(marginal) - log_abs_det(c))


def hermite_e(order: int) -> tuple[list[float], list[float]]:
    """Return nodes and weights of Gauss-Hermite for the standard normal.

    The nodes are the roots of the probabilists' Hermite polynomial found by
    bisection and the weights are ``1 / (K He_(K-1)(x)^2)`` normalized to
    sum to one.

    References:
        [REF-UNCERTIS-VALIDATION]. Classical quadrature rule, checked here by
        the moments it must reproduce.

    """

    def he(n: int, x: float) -> tuple[float, float]:
        """Return ``He_n(x)`` and ``He_(n-1)(x)`` by the three-term rule.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation of the library.

        """
        a, b = 1.0, x
        for k in range(1, n):
            a, b = b, x * b - k * a
        return b, a

    top = 2.0 * math.sqrt(order) + 2.0
    grid = [-top + 2.0 * top * i / (40 * order) for i in range(40 * order + 1)]
    nodes = []
    for lo, hi in zip(grid, grid[1:], strict=False):
        f_lo = he(order, lo)[0]
        if f_lo * he(order, hi)[0] < 0.0:
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                f_mid = he(order, mid)[0]
                if f_lo * f_mid <= 0.0:
                    hi = mid
                else:
                    lo, f_lo = mid, f_mid
            nodes.append(0.5 * (lo + hi))
    weights = [1.0 / (order * he(order, x)[1] ** 2) for x in nodes]
    total = sum(weights)
    return nodes, [w / total for w in weights]


class CorrelatedLinearGain(StoredValueMixin):
    """Closed forms with a general noise covariance."""

    def test_fx_12_eig_scalar_general_noise(self) -> None:
        """FX-12-EIG-SCALAR: one reading, prior variance 4, noise variance 1."""
        gain = gaussian_information_gain_general_noise(((1.0,),), ((4.0,),), ((1.0,),))
        self.assertStored(gain, "0.8047189562")
        self.assertLessEqual(abs(gain - 0.5 * math.log(1.0 + 4.0 / 1.0)), 1e-12)

    def test_fx_12_eig_shared_offset_general_noise(self) -> None:
        """FX-12-EIG-SHARED-OFFSET: ``C = r I + s 1 1'`` for n = 1, 5, 20."""
        stored = {1: "0.6496414921", 5: "0.9521187263", 20: "1.056482117"}
        for n, text in stored.items():
            noise = correlated_noise_covariance((1.0,) * n, offset_variance=0.5)
            gain = gaussian_information_gain_general_noise(
                ((1.0,),) * n, ((4.0,),), noise
            )
            self.assertStored(gain, text)
            formula = 0.5 * math.log(1.0 + 4.0 / (1.0 / n + 0.5))
            self.assertLessEqual(abs(gain - formula), 1e-12 * max(1.0, formula))

    def test_dense_closed_form_general_covariance(self) -> None:
        """A full covariance of five readings equals the dense marginal form."""
        f = [[1.0, 0.2, -0.3], [1.0, 0.9, 0.4], [1.0, 1.7, 1.1], [1.0, -0.6, 0.8]]
        f.append([1.0, 0.3, -1.2])
        s = [[1.5, 0.3, -0.2], [0.3, 0.8, 0.1], [-0.2, 0.1, 0.6]]
        base = [
            [2.0, 0.5, -0.3, 0.2, 0.1],
            [0.5, 1.6, 0.4, -0.2, 0.3],
            [-0.3, 0.4, 1.9, 0.6, -0.1],
            [0.2, -0.2, 0.6, 1.4, 0.5],
            [0.1, 0.3, -0.1, 0.5, 1.8],
        ]
        gain = gaussian_information_gain_general_noise(f, s, base)
        reference = dense_gain(f, s, base)
        self.assertLessEqual(abs(gain - reference), 1e-12 * abs(reference))
        independent = gaussian_information_gain_general_noise(
            f, s, [[base[i][i] if i == j else 0.0 for j in range(5)] for i in range(5)]
        )
        self.assertNotEqual(round(gain, 6), round(independent, 6))

    def test_two_correlated_readings_hand_formula(self) -> None:
        """Two readings of one parameter: ``1/2 ln(1 + 2 v / (r (1 + rho)))``."""
        v, r = 3.0, 0.7
        for rho in (-0.8, -0.2, 0.0, 0.5, 0.9):
            noise = correlated_noise_covariance(
                (math.sqrt(r),) * 2, ((1.0, rho), (rho, 1.0))
            )
            gain = gaussian_information_gain_general_noise(
                ((1.0,), (1.0,)), ((v,),), noise
            )
            hand = 0.5 * math.log(1.0 + 2.0 * v / (r * (1.0 + rho)))
            self.assertLessEqual(abs(gain - hand), 1e-12 * hand)

    def test_duplicate_reading_adds_no_information(self) -> None:
        """A reading perfectly correlated with another adds nothing in the limit."""
        single = gaussian_information_gain_general_noise(
            ((1.0,),), ((4.0,),), ((1.0,),)
        )
        rho = 1.0 - 1e-9
        noise = correlated_noise_covariance((1.0, 1.0), ((1.0, rho), (rho, 1.0)))
        pair = gaussian_information_gain_general_noise(
            ((1.0,), (1.0,)), ((4.0,),), noise
        )
        self.assertLessEqual(abs(pair - single), 1e-6)
        independent = gaussian_information_gain_general_noise(
            ((1.0,), (1.0,)), ((4.0,),), ((1.0, 0.0), (0.0, 1.0))
        )
        self.assertGreater(independent - single, 0.1)

    def test_problem_adapter_matches_library_shared_offset(self) -> None:
        """Identity correlation equals the physics-only gain of the library."""
        problem = MeasurementAwareDesignProblem(
            ((0.0,), (1.0,), (2.0,), (3.0,)),
            lambda p: (1.0, p[0]),
            lambda p: 0.5 + 0.1 * p[0],
        )
        design = ((0.0,), (1.0,), (1.0,), (3.0,), (2.0,))
        prior = ((2.0, 0.3), (0.3, 1.0))
        for offset in (0.0, 0.4):
            library = exact_design_information_gain(
                problem, design, prior, offset_variance=offset
            ).physics_only
            ours = exact_correlated_design_gain(
                problem, design, prior, offset_variance=offset
            )
            self.assertLessEqual(abs(ours - library), 1e-12 * library)
        rho = [[0.6 ** abs(i - j) for j in range(5)] for i in range(5)]
        correlated = exact_correlated_design_gain(problem, design, prior, rho)
        sds = [math.sqrt(0.5 + 0.1 * x[0]) for x in design]
        noise = [[sds[i] * sds[j] * rho[i][j] for j in range(5)] for i in range(5)]
        rows = [[1.0, x[0]] for x in design]
        reference = dense_gain(rows, [list(r) for r in prior], noise)
        self.assertLessEqual(abs(correlated - reference), 1e-12 * reference)

    def test_covariance_builder_and_validation(self) -> None:
        """The builder gives ``d_i d_j P_ij + s`` and refuses invalid input."""
        cov = correlated_noise_covariance(
            (1.0, 2.0), ((1.0, 0.25), (0.25, 1.0)), offset_variance=0.3
        )
        self.assertAlmostEqual(cov[0][1], 0.5 + 0.3, places=14)
        self.assertAlmostEqual(cov[1][1], 4.3, places=14)
        with self.assertRaises(ValueError):
            correlated_noise_covariance((1.0, 1.0), ((1.0, 0.5), (0.4, 1.0)))
        with self.assertRaises(ValueError):
            correlated_noise_covariance((1.0, 1.0), ((1.0, 1.5), (1.5, 1.0)))
        with self.assertRaises(ValueError):
            correlated_noise_covariance((1.0, -1.0))
        with self.assertRaises(ValueError):
            gaussian_information_gain_general_noise(
                ((1.0,), (1.0,)), ((1.0,),), ((1.0, 0.5), (0.4, 1.0))
            )
        with self.assertRaises(ValueError):
            gaussian_information_gain_general_noise(
                ((1.0,), (1.0,)), ((1.0,),), ((1.0, 2.0), (2.0, 1.0))
            )
        with self.assertRaises(ValueError):
            gaussian_information_gain_general_noise(((1.0,),), ((1.0,),), ((1.0, 0.0),))


def decay(theta: tuple[float, ...], run: tuple[float, ...]) -> float:
    """Return ``theta_0 exp(-theta_1 x)``.

    References:
        [REF-UNCERTIS-VALIDATION]. Test model, no library equation.

    """
    return theta[0] * math.exp(-theta[1] * run[0])


def decay_derivative(
    theta: tuple[float, ...], run: tuple[float, ...]
) -> tuple[float, float]:
    """Return the derivative of :func:`decay` with respect to the parameters.

    References:
        [REF-UNCERTIS-VALIDATION]. Test model, no library equation.

    """
    e = math.exp(-theta[1] * run[0])
    return e, -theta[0] * run[0] * e


class LinearModelThroughNonlinearApi(unittest.TestCase):
    """A model linear in the parameters reproduces the closed form."""

    def setUp(self) -> None:
        """Build a linear model with correlated noise."""
        self.rows = [[1.0, 0.2], [1.0, 0.9], [1.0, 1.7], [1.0, 2.2]]
        self.runs = [(0.2,), (0.9,), (1.7,), (2.2,)]
        self.mean = (0.5, -0.3)
        self.prior = ((1.2, 0.3), (0.3, 0.7))
        self.noise = correlated_noise_covariance(
            (0.4, 0.5, 0.6, 0.5),
            [[0.5 ** abs(i - j) for j in range(4)] for i in range(4)],
            offset_variance=0.05,
        )

    @staticmethod
    def forward(theta: tuple[float, ...], run: tuple[float, ...]) -> float:
        """Return ``theta_0 + theta_1 x``.

        References:
            [REF-UNCERTIS-VALIDATION]. Test model, no library equation.

        """
        return theta[0] + theta[1] * run[0]

    def test_all_three_equal_closed_form(self) -> None:
        """Linearized, Laplace and the dense closed form agree at 1e-12."""
        reference = dense_gain(
            self.rows, [list(r) for r in self.prior], [list(r) for r in self.noise]
        )

        def row(
            theta: tuple[float, ...], run: tuple[float, ...]
        ) -> tuple[float, float]:
            """Return the constant derivative ``(1, x)``.

            References:
                [REF-UNCERTIS-VALIDATION]. Test model, no library equation.

            """
            return 1.0, run[0]

        lin = linearized_correlated_gain(
            self.forward, self.runs, self.mean, self.prior, self.noise, jacobian=row
        )
        lap = laplace_correlated_gain(
            self.forward,
            self.runs,
            self.mean,
            self.prior,
            self.noise,
            samples=50,
            jacobian=row,
            seed=1,
        )
        self.assertLessEqual(abs(lin.value - reference), 1e-12 * reference)
        self.assertLessEqual(abs(lap.value - reference), 1e-12 * reference)
        self.assertLessEqual(lap.standard_error, 1e-12)
        self.assertEqual(lin.method, "linearized")
        self.assertEqual(lap.bias, "approximation")
        fd = linearized_correlated_gain(
            self.forward, self.runs, self.mean, self.prior, self.noise, step=1e-3
        )
        self.assertLessEqual(abs(fd.value - reference), 1e-10 * reference)

    def test_nested_is_close_to_closed_form_and_biased_upward(self) -> None:
        """Nested Monte Carlo is within a few MCSE plus the inner-size bias."""
        reference = dense_gain(
            self.rows, [list(r) for r in self.prior], [list(r) for r in self.noise]
        )
        small = nested_correlated_gain(
            self.forward,
            self.runs,
            self.mean,
            self.prior,
            self.noise,
            samples=400,
            inner=20,
            seed=11,
        )
        large = nested_correlated_gain(
            self.forward,
            self.runs,
            self.mean,
            self.prior,
            self.noise,
            samples=400,
            inner=200,
            seed=11,
        )
        self.assertEqual(small.bias, "upward")
        self.assertGreater(small.value, large.value)
        self.assertLessEqual(
            abs(large.value - reference), 3.0 * large.standard_error + 0.05
        )
        self.assertGreater(small.value - reference, -3.0 * small.standard_error)


class DiagonalNoiseMatchesLibrary(unittest.TestCase):
    """With independent noise the estimators equal those of the library."""

    def setUp(self) -> None:
        """Build the exponential-decay model with independent noise."""
        self.times = [0.5, 1.0, 2.0, 3.0]
        self.runs = [(t,) for t in self.times]
        self.mean = (2.0, 0.5)
        self.prior = ((0.25, 0.0), (0.0, 0.01))
        sds = (0.2, 0.25, 0.3, 0.2)
        self.sds = sds
        self.noise = tuple(
            tuple(sds[i] ** 2 if i == j else 0.0 for j in range(4)) for i in range(4)
        )
        times = self.times

        def forward(theta: tuple[float, ...], index: float) -> float:
            """Return the decay model at the time with this index.

            References:
                [REF-UNCERTIS-VALIDATION]. Test model, no library equation.

            """
            return theta[0] * math.exp(-theta[1] * times[int(index)])

        self.library = NonlinearExperimentModel(
            forward, self.mean, self.prior, lambda index: sds[int(index)]
        )
        self.points = [0.0, 1.0, 2.0, 3.0]

    def test_laplace_equals_library_laplace(self) -> None:
        """Same seed and step: the Laplace estimates agree at 1e-10."""
        ours = laplace_correlated_gain(
            decay,
            self.runs,
            self.mean,
            self.prior,
            self.noise,
            samples=300,
            step=1e-6,
            seed=5,
        )
        theirs = laplace_eig(self.library, self.points, samples=300, step=1e-6, seed=5)
        self.assertLessEqual(abs(ours.value - theirs.value), 1e-10)
        self.assertLessEqual(abs(ours.standard_error - theirs.standard_error), 1e-10)

    def test_nested_equals_library_nested(self) -> None:
        """Same seed: the nested estimates agree at 1e-10."""
        ours = nested_correlated_gain(
            decay,
            self.runs,
            self.mean,
            self.prior,
            self.noise,
            samples=60,
            inner=25,
            seed=9,
        )
        theirs = nested_monte_carlo_eig(
            self.library, self.points, outer=60, inner=25, seed=9
        )
        self.assertLessEqual(abs(ours.value - theirs.value), 1e-10)
        self.assertLessEqual(abs(ours.standard_error - theirs.standard_error), 1e-10)

    def test_finite_differences_match_analytic_jacobian(self) -> None:
        """Central differences equal the analytic derivative at the mean."""
        fd = linearized_correlated_gain(
            decay, self.runs, self.mean, self.prior, self.noise
        )
        exact = linearized_correlated_gain(
            decay,
            self.runs,
            self.mean,
            self.prior,
            self.noise,
            jacobian=decay_derivative,
        )
        self.assertLessEqual(abs(fd.value - exact.value), 1e-8)
        j = [decay_derivative(self.mean, r) for r in self.runs]
        gram = [
            [
                sum(j[k][a] * j[k][b] / self.sds[k] ** 2 for k in range(4))
                for b in range(2)
            ]
            for a in range(2)
        ]
        m = [
            [
                (1.0 if a == b else 0.0)
                + sum(self.prior[a][c] * gram[c][b] for c in range(2))
                for b in range(2)
            ]
            for a in range(2)
        ]
        hand = 0.5 * log_abs_det(m)
        self.assertLessEqual(abs(exact.value - hand), 1e-12 * hand)


class OneParameterNonlinearOracle(unittest.TestCase):
    """A quadrature of the exact gain of a model with correlated noise."""

    MEAN = 0.5
    VARIANCE = 0.16
    SD = 0.3
    RHO = 0.6
    CURVE = 0.4
    XS = (1.0, 2.0)

    @classmethod
    def predict(cls, t: float) -> list[float]:
        """Return the two noise-free readings ``t x + c (t x)^2``.

        References:
            [REF-UNCERTIS-VALIDATION]. Test model, no library equation.

        """
        return [t * x + cls.CURVE * (t * x) ** 2 for x in cls.XS]

    @classmethod
    def slope(cls, t: float) -> list[float]:
        """Return the derivative of the readings with respect to ``t``.

        References:
            [REF-UNCERTIS-VALIDATION]. Test model, no library equation.

        """
        return [x + 2.0 * cls.CURVE * t * x * x for x in cls.XS]

    @classmethod
    def curvature(cls) -> list[float]:
        """Return the second derivative of the readings.

        References:
            [REF-UNCERTIS-VALIDATION]. Test model, no library equation.

        """
        return [2.0 * cls.CURVE * x * x for x in cls.XS]

    @classmethod
    def white(cls, v: list[float]) -> tuple[float, float]:
        """Return ``L^-1 v`` for the covariance ``sd^2 [[1, rho], [rho, 1]]``.

        References:
            [REF-UNCERTIS-VALIDATION]. Test arithmetic, no library equation.

        """
        a = v[0] / cls.SD
        return a, (v[1] / cls.SD - cls.RHO * a) / math.sqrt(1.0 - cls.RHO**2)

    @classmethod
    def quadrature(cls, order: int, inner: int) -> tuple[float, float]:
        """Return the exact gain and the prior mean of the local Gauss-Newton gain.

        The expectation over the prior and the noise is a Gauss-Hermite rule
        of ``order`` nodes per coordinate; the evidence of every data set is
        a Gauss-Hermite rule of ``inner`` nodes centered at the posterior mode
        and scaled by its curvature.

        References:
            [EQ-MEAS-DES-054]. The definition ``E[ln p(y | t) - ln p(y)]``.

        """
        nodes, weights = hermite_e(order)
        inner_nodes, inner_weights = hermite_e(inner)
        s, m = cls.VARIANCE, cls.MEAN
        l11 = cls.SD
        l21 = cls.SD * cls.RHO
        l22 = cls.SD * math.sqrt(1.0 - cls.RHO**2)
        exact = local = 0.0
        for zt, wt in zip(nodes, weights, strict=True):
            t = m + math.sqrt(s) * zt
            g = cls.predict(t)
            a = cls.white(cls.slope(t))
            local += wt * 0.5 * math.log(1.0 + s * (a[0] ** 2 + a[1] ** 2))
            for z0, w0 in zip(nodes, weights, strict=True):
                for z1, w1 in zip(nodes, weights, strict=True):
                    y = (g[0] + l11 * z0, g[1] + l21 * z0 + l22 * z1)
                    mode = cls.mode(y, t)
                    d1 = cls.white(cls.slope(mode))
                    d2 = cls.white(cls.curvature())
                    res = cls.white(
                        [a - b for a, b in zip(y, cls.predict(mode), strict=True)]
                    )
                    f2 = 1.0 / s + d1[0] ** 2 + d1[1] ** 2
                    f2 -= res[0] * d2[0] + res[1] * d2[1]
                    if f2 <= 0.1 / s:
                        f2 = 1.0 / s + d1[0] ** 2 + d1[1] ** 2
                    scale = 1.0 / math.sqrt(f2)
                    evidence = 0.0
                    for u, wu in zip(inner_nodes, inner_weights, strict=True):
                        tt = mode + scale * u
                        r = cls.white(
                            [a - b for a, b in zip(y, cls.predict(tt), strict=True)]
                        )
                        log_f = -0.5 * (r[0] ** 2 + r[1] ** 2) - (tt - m) ** 2 / (2 * s)
                        evidence += (
                            wu * math.exp(log_f + 0.5 * u * u) * scale / math.sqrt(s)
                        )
                    exact += (
                        wt
                        * w0
                        * w1
                        * (-0.5 * (z0 * z0 + z1 * z1) - math.log(max(evidence, 1e-300)))
                    )
        return exact, local

    @classmethod
    def mode(cls, y: tuple[float, float], start: float) -> float:
        """Return the posterior mode of ``t`` for the data ``y``.

        Newton steps from the generating value and from the prior mean; the
        lower negative log-posterior wins.

        References:
            [EQ-MEAS-DES-053]. Gauss-Newton Laplace posterior mode.

        """
        s, m = cls.VARIANCE, cls.MEAN

        def objective(t: float) -> float:
            """Return the negative log-posterior up to a constant.

            References:
                [EQ-MEAS-DES-053]. Test arithmetic.

            """
            r = cls.white([a - b for a, b in zip(y, cls.predict(t), strict=True)])
            return (t - m) ** 2 / (2 * s) + 0.5 * (r[0] ** 2 + r[1] ** 2)

        finals = []
        for t in (start, m):
            for _ in range(80):
                r = cls.white([a - b for a, b in zip(y, cls.predict(t), strict=True)])
                a = cls.white(cls.slope(t))
                b = cls.white(cls.curvature())
                f1 = (t - m) / s - (r[0] * a[0] + r[1] * a[1])
                f2 = 1.0 / s + a[0] ** 2 + a[1] ** 2 - (r[0] * b[0] + r[1] * b[1])
                if f2 <= 0.1 / s:
                    f2 = 1.0 / s + a[0] ** 2 + a[1] ** 2
                step = f1 / f2
                while abs(step) > 1.0:
                    step *= 0.5
                t -= step
                if abs(step) < 1e-13:
                    break
            finals.append(t)
        return min(finals, key=objective)

    @classmethod
    def setUpClass(cls) -> None:
        """Compute the quadrature oracle once."""
        cls.exact, cls.local = cls.quadrature(20, 20)
        coarse = cls.quadrature(14, 16)
        cls.quadrature_gap = abs(cls.exact - coarse[0])
        cls.local_gap = abs(cls.local - coarse[1])

    @staticmethod
    def forward(theta: tuple[float, ...], run: tuple[float, ...]) -> float:
        """Return ``t x + c (t x)^2`` for the run ``x``.

        References:
            [REF-UNCERTIS-VALIDATION]. Test model, no library equation.

        """
        u = theta[0] * run[0]
        return u + OneParameterNonlinearOracle.CURVE * u * u

    def noise(self) -> tuple[tuple[float, ...], ...]:
        """Return the covariance ``sd^2 [[1, rho], [rho, 1]]`` of the readings.

        References:
            [EQ-MEAS-DES-051]. Evaluates the covariance builder.

        """
        return tuple(
            tuple(r)
            for r in correlated_noise_covariance(
                (self.SD, self.SD), ((1.0, self.RHO), (self.RHO, 1.0))
            )
        )

    def linearized(self) -> float:
        """Return the linearized gain of the oracle problem.

        References:
            [EQ-MEAS-DES-052]. Evaluates the estimator.

        """
        return linearized_correlated_gain(
            self.forward,
            [(x,) for x in self.XS],
            (self.MEAN,),
            ((self.VARIANCE,),),
            self.noise(),
        ).value

    def laplace(self, samples: int, seed: int) -> tuple[float, float]:
        """Return the Laplace gain and its standard error.

        References:
            [EQ-MEAS-DES-053]. Evaluates the estimator.

        """
        est = laplace_correlated_gain(
            self.forward,
            [(x,) for x in self.XS],
            (self.MEAN,),
            ((self.VARIANCE,),),
            self.noise(),
            samples=samples,
            seed=seed,
        )
        return est.value, est.standard_error

    def nested(self, samples: int, inner: int, seed: int) -> tuple[float, float]:
        """Return the nested gain and its standard error.

        References:
            [EQ-MEAS-DES-054]. Evaluates the estimator.

        """
        est = nested_correlated_gain(
            self.forward,
            [(x,) for x in self.XS],
            (self.MEAN,),
            ((self.VARIANCE,),),
            self.noise(),
            samples=samples,
            inner=inner,
            seed=seed,
        )
        return est.value, est.standard_error

    def test_quadrature_is_converged(self) -> None:
        """The oracle moves by less than 1e-4 between 14 and 20 nodes."""
        self.assertLess(self.quadrature_gap, 1e-4)
        self.assertLess(self.local_gap, 1e-4)
        self.assertGreater(self.exact, 1.5)

    def test_linearized_matches_hand_formula_and_is_off(self) -> None:
        """Linearization equals ``1/2 ln(1 + s |L^-1 J|^2)`` and misses the gain."""
        a = self.white(self.slope(self.MEAN))
        hand = 0.5 * math.log(1.0 + self.VARIANCE * (a[0] ** 2 + a[1] ** 2))
        self.assertLessEqual(abs(self.linearized() - hand), 1e-8)
        self.assertGreater(self.linearized() - self.exact, 0.05)

    def test_laplace_matches_quadrature_of_local_gain(self) -> None:
        """The Monte Carlo Laplace gain is within four MCSE of its own expectation."""
        value, error = self.laplace(6000, 3)
        self.assertLessEqual(abs(value - self.local), 4.0 * error)
        self.assertLess(abs(value - self.exact), 0.02)
        self.assertLess(abs(value - self.exact), abs(self.linearized() - self.exact))

    def test_nested_matches_exact_gain_within_mcse(self) -> None:
        """Nested Monte Carlo is within three MCSE of the exact gain, upward in M."""
        coarse, _ = self.nested(1200, 50, 5)
        fine, error = self.nested(1200, 200, 5)
        self.assertLessEqual(abs(fine - self.exact), 3.0 * error)
        self.assertGreater(coarse, fine)
        self.assertGreater(coarse, self.exact)


class NonlinearValidation(unittest.TestCase):
    """Argument checks of the nonlinear estimators."""

    def test_invalid_arguments(self) -> None:
        """Wrong shapes, steps and sizes are refused."""
        noise = ((1.0, 0.0), (0.0, 1.0))
        runs = [(1.0,), (2.0,)]
        with self.assertRaises(TypeError):
            linearized_correlated_gain(
                3,
                runs,
                (1.0, 1.0),
                ((1.0, 0.0), (0.0, 1.0)),
                noise,  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            linearized_correlated_gain(
                decay, runs, (1.0, 1.0), ((1.0, 0.0), (0.0, 1.0)), ((1.0,),)
            )
        with self.assertRaises(ValueError):
            linearized_correlated_gain(
                decay, runs, (1.0, 1.0), ((1.0, 0.0), (0.0, 1.0)), noise, step=0.0
            )
        with self.assertRaises(ValueError):
            laplace_correlated_gain(
                decay, runs, (1.0, 1.0), ((1.0, 0.0), (0.0, 1.0)), noise, samples=1
            )
        with self.assertRaises(ValueError):
            nested_correlated_gain(
                decay, runs, (1.0, 1.0), ((1.0, 0.0), (0.0, 1.0)), noise, inner=0
            )
        with self.assertRaises(ValueError):
            linearized_correlated_gain(
                decay, [], (1.0, 1.0), ((1.0, 0.0), (0.0, 1.0)), noise
            )
        with self.assertRaises(ValueError):
            linearized_correlated_gain(
                decay, runs, (1.0, 1.0), ((1.0, 0.5), (0.1, 1.0)), noise
            )

    def test_seed_reproducibility(self) -> None:
        """The same seed gives the same estimate."""
        noise = ((0.04, 0.0), (0.0, 0.04))
        args = (decay, [(1.0,), (2.0,)], (2.0, 0.5), ((0.25, 0.0), (0.0, 0.01)), noise)
        a = laplace_correlated_gain(*args, samples=20, seed=4)  # type: ignore[arg-type]
        b = laplace_correlated_gain(*args, samples=20, seed=4)  # type: ignore[arg-type]
        self.assertEqual(a, b)


def table_cost(table: dict[tuple[float, float], float]):  # type: ignore[no-untyped-def]
    """Return a level-cost function backed by a lookup table.

    References:
        [REF-UNCERTIS-VALIDATION]. Test helper, no library equation.

    """

    def cost(start: float, stop: float) -> float:
        """Return the tabulated cost of the move.

        References:
            [REF-UNCERTIS-VALIDATION]. Test helper, no library equation.

        """
        return table[(start, stop)]

    return cost


def reference_cost(
    order: tuple[tuple[float, ...], ...],
    costs: LevelChangeoverCosts,
    run_costs: dict[tuple[float, ...], float],
) -> float:
    """Return the total cost of an order from the cost functions alone.

    References:
        [EQ-MEAS-DES-055]. The cost of an order, recomputed independently.

    """
    total = costs.setup_cost
    previous = costs.initial_levels
    for point in order:
        total += run_costs.get(point, 0.0)
        if previous is not None:
            for k, fn in enumerate(costs.level_costs):
                total += fn(previous[k], point[k])
        previous = point
    return total


class LevelDependentOrders(unittest.TestCase):
    """The dynamic programme equals enumeration of every distinct order."""

    def brute_force(
        self,
        runs: list[tuple[float, ...]],
        costs: LevelChangeoverCosts,
        run_costs: dict[tuple[float, ...], float] | None = None,
    ) -> float:
        """Return the least total cost over all distinct orders of the runs.

        References:
            [EQ-MEAS-DES-055]. Enumeration of the orders.

        """
        unit = run_costs or {}
        return min(
            reference_cost(order, costs, unit) for order in set(permutations(runs))
        )

    def test_asymmetric_ramp_costs_with_initial_levels(self) -> None:
        """Raising costs more than lowering; seven runs, four distinct points."""
        costs = LevelChangeoverCosts(
            (RampCost(3.0, 0.5, 0.2), RampCost(1.0, 2.0)),
            setup_cost=1.5,
            initial_levels=(0.0, 0.0),
        )
        runs = [
            (0.0, 1.0),
            (2.0, 0.0),
            (1.0, 2.0),
            (2.0, 0.0),
            (0.0, 1.0),
            (1.0, 1.0),
            (2.0, 0.0),
        ]
        best = best_level_run_order(runs, costs)
        self.assertLessEqual(
            abs(best.total_cost - self.brute_force(runs, costs)), 1e-12
        )
        self.assertEqual(sorted(best.run_order), sorted(runs))
        self.assertLessEqual(
            abs(reference_cost(best.run_order, costs, {}) - best.total_cost), 1e-12
        )
        record = level_run_order_cost(best.run_order, costs)
        self.assertEqual(record, best)
        self.assertAlmostEqual(
            best.total_cost,
            best.setup_cost + best.run_cost + best.changeover_cost,
            places=12,
        )

    def test_asymmetry_changes_the_order(self) -> None:
        """Equal up and down costs make the reverse order as cheap; unequal do not."""
        runs = [(0.0,), (1.0,), (2.0,)]
        symmetric = LevelChangeoverCosts((RampCost(1.0, 1.0),))
        skew = LevelChangeoverCosts((RampCost(5.0, 1.0),))
        forward = level_run_order_cost(runs, symmetric).total_cost
        backward = level_run_order_cost(runs[::-1], symmetric).total_cost
        self.assertEqual(forward, backward)
        best = best_level_run_order(runs, skew)
        self.assertEqual(best.run_order, ((2.0,), (1.0,), (0.0,)))
        self.assertAlmostEqual(best.total_cost, 2.0, places=12)
        self.assertGreater(level_run_order_cost(runs, skew).total_cost, 9.9)

    def test_repeats_are_separated_when_a_repeat_is_costly(self) -> None:
        """With a re-zeroing cost for staying at a level, identical runs are split."""
        table = {(0.0, 0.0): 5.0, (1.0, 1.0): 5.0, (0.0, 1.0): 1.0, (1.0, 0.0): 1.0}
        costs = LevelChangeoverCosts((table_cost(table),))
        runs = [(0.0,), (0.0,), (1.0,)]
        best = best_level_run_order(runs, costs)
        self.assertEqual(best.run_order, ((0.0,), (1.0,), (0.0,)))
        self.assertAlmostEqual(best.total_cost, 2.0, places=12)
        grouped = level_run_order_cost([(0.0,), (0.0,), (1.0,)], costs).total_cost
        self.assertAlmostEqual(grouped, 6.0, places=12)
        self.assertLessEqual(
            abs(best.total_cost - self.brute_force(runs, costs)), 1e-12
        )

    def test_random_cost_tables_against_enumeration(self) -> None:
        """Thirty random asymmetric non-metric cost tables, up to seven runs."""
        rng = random.Random(20261203)
        levels = (0.0, 1.0, 2.0)
        pool = [(0.0, 0.0), (1.0, 2.0), (2.0, 1.0), (0.0, 2.0)]
        for case in range(30):
            tables = [
                {
                    (a, b): round(rng.uniform(0.0, 4.0), 3)
                    for a in levels
                    for b in levels
                }
                for _ in range(2)
            ]
            initial = (0.0, 1.0) if case % 3 == 0 else None
            run_costs = {p: round(rng.uniform(0.0, 1.0), 3) for p in pool}
            costs = LevelChangeoverCosts(
                tuple(table_cost(t) for t in tables),
                run_cost=lambda p, rc=run_costs: rc[p],
                setup_cost=0.7,
                initial_levels=initial,
            )
            size = rng.randint(4, 7)
            runs = [rng.choice(pool) for _ in range(size)]
            best = best_level_run_order(runs, costs)
            reference = self.brute_force(runs, costs, run_costs)
            self.assertLessEqual(abs(best.total_cost - reference), 1e-12, case)
            self.assertEqual(sorted(best.run_order), sorted(runs))
            recomputed = reference_cost(best.run_order, costs, run_costs)
            self.assertLessEqual(abs(recomputed - best.total_cost), 1e-12, case)

    def test_reduces_to_the_weighted_hamming_model(self) -> None:
        """A fixed cost per changed factor equals ``best_run_order`` of the library."""
        pool = ((0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0), (2.0, 1.0))
        problem = MeasurementAwareDesignProblem(pool, lambda p: (1.0, p[0], p[1]))
        weights = (2.0, 3.5)
        unit = (0.4, 0.1, 0.2, 0.3, 0.5)
        library = ChangeoverCosts(
            weights, run_costs=unit, setup_cost=1.5, initial_levels=(0.0, 0.0)
        )
        ours = LevelChangeoverCosts(
            tuple(RampCost(0.0, 0.0, w) for w in weights),
            run_cost=lambda p: unit[pool.index(p)],
            setup_cost=1.5,
            initial_levels=(0.0, 0.0),
        )
        runs = [pool[i] for i in (0, 3, 1, 4, 2, 3, 0)]
        theirs = best_run_order(problem, runs, library)
        mine = best_level_run_order(runs, ours)
        self.assertLessEqual(abs(mine.total_cost - theirs.total_cost), 1e-12)
        self.assertLessEqual(abs(mine.changeover_cost - theirs.changeover_cost), 1e-12)
        self.assertEqual(sum(mine.changes), sum(theirs.changes))

    def test_validation(self) -> None:
        """Invalid cost models and designs are refused."""
        with self.assertRaises(ValueError):
            RampCost(-1.0, 1.0)
        with self.assertRaises(ValueError):
            LevelChangeoverCosts(())
        with self.assertRaises(ValueError):
            LevelChangeoverCosts((RampCost(1.0, 1.0),), initial_levels=(0.0, 1.0))
        with self.assertRaises(ValueError):
            LevelChangeoverCosts((RampCost(1.0, 1.0),), setup_cost=-1.0)
        costs = LevelChangeoverCosts((RampCost(1.0, 1.0),))
        with self.assertRaises(ValueError):
            best_level_run_order([], costs)
        with self.assertRaises(ValueError):
            best_level_run_order([(0.0, 1.0)], costs)
        with self.assertRaises(TypeError):
            best_level_run_order([(0.0,)], "costs")  # type: ignore[arg-type]
        negative = LevelChangeoverCosts((lambda a, b: -1.0,))
        with self.assertRaises(ValueError):
            best_level_run_order([(0.0,), (1.0,)], negative)
        many = [(float(i),) for i in range(6)] * 8
        with self.assertRaises(ValueError):
            best_level_run_order(many, costs)

    def test_single_run_and_ties(self) -> None:
        """One run costs its setup; two runs one move."""
        costs = LevelChangeoverCosts((RampCost(1.0, 1.0),), setup_cost=2.0)
        one = best_level_run_order([(3.0,)], costs)
        self.assertEqual(one.run_order, ((3.0,),))
        self.assertEqual(one.total_cost, 2.0)
        tie = best_level_run_order([(1.0,), (0.0,)], costs)
        self.assertEqual(tie.total_cost, 3.0)


if __name__ == "__main__":
    unittest.main()
