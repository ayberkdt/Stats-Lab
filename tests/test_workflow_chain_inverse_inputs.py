"""Tests for uncertain influence inputs propagated through the inverse study.

No roadmap fixture carries these numbers (work package 04 asks for the
feature without values), so no test name has an ``FX-`` prefix. The oracles
are recomputed in the tests by routes that are independent of the code under
test:

- the covariances are recomputed with dense Gauss-Jordan algebra of the
  analytic Jacobians of the response (no library inverse, no finite
  differences);
- the stage's own first-order propagation
  (``InfluenceResponseStage.propagate``) is the oracle where the two overlap;
- the derivative of the MAP in the inputs is compared with central
  differences of the MAP re-solved by the inverse study;
- a response linear in the parameters and in the input has a closed-form
  Gaussian marginal posterior;
- the seeded Monte Carlo draws the inputs and solves the MAP again for every
  draw, and the replication study draws an input for every record.

References:
    [REF-JCGM-100-2008], [REF-KAIPIO-SOMERSALO-2007].

"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Sequence

from probstat.measurement import (
    AffineResponse,
    InfluenceResponseStage,
    MeasurementChain,
    NoiseStage,
    ResponseStage,
    WhiteNoise,
)
from probstat.workflow import (
    ChainInputInverse,
    InverseStudy,
    UncertainInput,
    chain_input_inverse,
    chain_inverse_problem,
    input_noise_covariance,
    input_sensitivities,
)

SIGMA = 0.05
Q = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
A_T, T_REF, C_Z = 0.004, 20.0, 0.3
W0 = (25.0, 1.0, 5.0)
U = (2.0, 0.1, 1.0)
TRUTH = (2.0, 0.5)
PRIOR_MEAN = (1.8, 0.2)
PRIOR_SD = (1.0, 1.0)


def build3(theta: Sequence[float], w: Sequence[float]) -> MeasurementChain:
    """Return the chain with temperature, pressure and loading inputs.

    The loading scales the reference value before the influence stage:
    ``y = g (1 + a (T - T0)) (1 + 0.01 (L - 5)) q + c p + b``.
    """
    temperature, pressure, loading = w
    return MeasurementChain(
        [
            ResponseStage(AffineResponse(1.0 + 0.01 * (loading - 5.0), 0.0)),
            InfluenceResponseStage(
                theta[0],
                theta[1],
                temperature_coefficient=A_T,
                reference_temperature=T_REF,
                temperature=temperature,
                cross_coefficient=C_Z,
                cross_input=pressure,
            ),
            NoiseStage(WhiteNoise(SIGMA)),
        ]
    )


def build2(theta: Sequence[float], w: Sequence[float]) -> MeasurementChain:
    """Return the influence chain with temperature and cross input only."""
    return MeasurementChain(
        [
            InfluenceResponseStage(
                theta[0],
                theta[1],
                temperature_coefficient=A_T,
                reference_temperature=T_REF,
                temperature=w[0],
                cross_coefficient=C_Z,
                cross_input=w[1],
            ),
            NoiseStage(WhiteNoise(SIGMA)),
        ]
    )


def inputs3(scale: float = 1.0) -> list[UncertainInput]:
    """Return the three named inputs with uncertainties scaled by ``scale``."""
    names = ("temperature", "pressure", "loading")
    return [
        UncertainInput(n, w, scale * u) for n, w, u in zip(names, W0, U, strict=True)
    ]


def noisy_data(seed: int = 3) -> list[float]:
    """Return one simulated record of the three-input chain at the nominal inputs."""
    return list(build3(TRUTH, W0).simulate(Q, 1.0, random.Random(seed)).output)


def mm(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> list[list[float]]:
    """Return the matrix product ``a b``."""
    return [
        [sum(x * y for x, y in zip(r, c, strict=True)) for c in zip(*b, strict=True)]
        for r in a
    ]


def tr(a: Sequence[Sequence[float]]) -> list[list[float]]:
    """Return the transpose."""
    return [list(c) for c in zip(*a, strict=True)]


def inv(a: Sequence[Sequence[float]]) -> list[list[float]]:
    """Return the inverse by Gauss-Jordan elimination with partial pivoting."""
    n = len(a)
    aug = [list(map(float, a[i])) + [float(i == j) for j in range(n)] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(aug[r][c]))
        aug[c], aug[p] = aug[p], aug[c]
        piv = aug[c][c]
        aug[c] = [v / piv for v in aug[c]]
        for r in range(n):
            if r != c:
                f = aug[r][c]
                aug[r] = [u - f * v for u, v in zip(aug[r], aug[c], strict=True)]
    return [row[n:] for row in aug]


def analytic_jacobians(
    theta: Sequence[float], w: Sequence[float]
) -> tuple[list[list[float]], list[list[float]]]:
    """Return ``J_theta`` and ``J_w`` of ``build3`` from the formula of the response."""
    temperature, _pressure, loading = w
    f_t = 1.0 + A_T * (temperature - T_REF)
    f_l = 1.0 + 0.01 * (loading - 5.0)
    j_theta = [[f_l * q * f_t, 1.0] for q in Q]
    j_w = [[theta[0] * A_T * f_l * q, C_Z, theta[0] * f_t * 0.01 * q] for q in Q]
    return j_theta, j_w


def dense_covariances(
    theta: Sequence[float], prior_sd: Sequence[float], scale: float = 1.0
) -> dict[str, list[list[float]]]:
    """Return ``C0``, ``A``, the propagated and the marginal covariance (dense)."""
    j_theta, j_w = analytic_jacobians(theta, W0)
    m, n, p = len(Q), 2, 3
    r = [[SIGMA**2 if i == j else 0.0 for j in range(m)] for i in range(m)]
    r_inv = inv(r)
    prec = [
        [(1.0 / prior_sd[i] ** 2 if i == j else 0.0) for j in range(n)]
        for i in range(n)
    ]
    h = mm(mm(tr(j_theta), r_inv), j_theta)
    c0 = inv([[h[i][j] + prec[i][j] for j in range(n)] for i in range(n)])
    a = [[-v for v in row] for row in mm(c0, mm(mm(tr(j_theta), r_inv), j_w))]
    u2 = [(scale * u) ** 2 for u in U]
    cin = [
        [sum(a[i][j] * a[k][j] * u2[j] for j in range(p)) for k in range(n)]
        for i in range(n)
    ]
    prop = [[c0[i][k] + cin[i][k] for k in range(n)] for i in range(n)]
    extra = [
        [sum(j_w[k][j] * j_w[e][j] * u2[j] for j in range(p)) for e in range(m)]
        for k in range(m)
    ]
    r_eff = [[r[k][e] + extra[k][e] for e in range(m)] for k in range(m)]
    he = mm(mm(tr(j_theta), inv(r_eff)), j_theta)
    marg = inv([[he[i][j] + prec[i][j] for j in range(n)] for i in range(n)])
    return {"c0": c0, "a": a, "cin": cin, "prop": prop, "marg": marg, "r_eff": r_eff}


def laplace_covariance(study: InverseStudy) -> list[list[float]]:
    """Return the covariance of the Laplace stage of a study as a dense matrix."""
    laplace = study.latest("laplace").result
    cols = []
    for i in range(2):
        e = [0.0, 0.0]
        e[i] = 1.0
        cols.append(list(laplace.covariance_action(e)))
    return tr(cols)


def max_rel(got: Sequence[Sequence[float]], want: Sequence[Sequence[float]]) -> float:
    """Return the largest entry difference relative to the largest entry of ``want``."""
    scale = max(abs(v) for row in want for v in row)
    return (
        max(
            abs(g - w)
            for gr, wr in zip(got, want, strict=True)
            for g, w in zip(gr, wr, strict=True)
        )
        / scale
    )


class TestPropagationFormulas(unittest.TestCase):
    """The first-order and marginal covariances against dense algebra."""

    @classmethod
    def setUpClass(cls) -> None:
        """Run the propagation once on a simulated record."""
        cls.data = noisy_data()
        cls.obj = chain_input_inverse(
            build3, inputs3(), Q, cls.data, prior_mean=PRIOR_MEAN, prior_sd=PRIOR_SD
        )
        cls.prop = cls.obj.propagate(seed=1)

    def test_covariances_equal_dense_algebra(self) -> None:
        """C0, A, the propagated and the marginal covariance equal dense algebra."""
        ref = dense_covariances(self.prop.theta_hat, PRIOR_SD)
        self.assertLessEqual(max_rel(self.prop.plain_covariance, ref["c0"]), 1e-6)
        self.assertLessEqual(max_rel(self.prop.map_sensitivity, ref["a"]), 1e-6)
        self.assertLessEqual(max_rel(self.prop.input_covariance, ref["cin"]), 1e-6)
        self.assertLessEqual(
            max_rel(self.prop.propagated_covariance, ref["prop"]), 1e-6
        )
        self.assertLessEqual(max_rel(self.prop.marginal_covariance, ref["marg"]), 1e-6)

    def test_dense_covariances_equal_the_laplace_stages(self) -> None:
        """The dense covariances equal the Laplace stages of both studies."""
        plain = laplace_covariance(self.prop.plain_study)
        marginal = laplace_covariance(self.prop.marginal_study)
        self.assertLessEqual(max_rel(plain, self.prop.plain_covariance), 1e-6)
        self.assertLessEqual(max_rel(marginal, self.prop.marginal_covariance), 1e-6)

    def test_noise_matrix_is_the_white_covariance(self) -> None:
        """The dense noise covariance of the chain is ``sigma^2 I``."""
        r = self.obj.noise_matrix()
        for i, row in enumerate(r):
            for j, v in enumerate(row):
                self.assertEqual(v, SIGMA**2 if i == j else 0.0)

    def test_sensitivities_equal_formula_and_independent_differences(self) -> None:
        """Library central differences equal the formula and a hand difference."""
        theta = self.prop.theta_hat
        lib = self.obj.sensitivities(theta)
        _, j_w = analytic_jacobians(theta, W0)
        self.assertLessEqual(max_rel(lib, j_w), 1e-7)
        for j in range(3):
            h = 1e-3
            up, dn = list(W0), list(W0)
            up[j] += h
            dn[j] -= h
            gu = build3(theta, up).predict_latent(Q, 1.0)
            gd = build3(theta, dn).predict_latent(Q, 1.0)
            for k in range(len(Q)):
                fd = (gu[k] - gd[k]) / (2 * h)
                self.assertLessEqual(abs(fd - j_w[k][j]), 1e-7 * (1 + abs(fd)))

    def test_contributions_sum_to_the_input_covariance_diagonal(self) -> None:
        """The per-input variance shares add up to the diagonal of ``A U A'``."""
        for i in range(2):
            total = math.fsum(c[i] for c in self.prop.contributions.values())
            self.assertLessEqual(
                abs(total - self.prop.input_covariance[i][i]),
                1e-12 * self.prop.input_covariance[i][i],
            )
        self.assertEqual(
            set(self.prop.contributions), {"temperature", "pressure", "loading"}
        )

    def test_pressure_moves_the_offset_and_temperature_the_gain(self) -> None:
        """The pressure moves the offset by about -c and the gain hardly at all."""
        a = self.prop.map_sensitivity
        self.assertLessEqual(abs(a[1][1] + C_Z), 5e-3 * C_Z)
        self.assertLessEqual(abs(a[0][1]), 2e-3 * abs(a[1][1]))
        self.assertLess(a[0][0], 0.0)

    def test_marginal_study_is_an_inverse_study(self) -> None:
        """The marginal view is a stage-by-stage ``InverseStudy`` with a report."""
        report = self.prop.marginal_study.report()
        self.assertIn("MAP", report)
        self.assertTrue(self.prop.marginal_study.latest("map").result.converged)
        self.assertTrue(self.prop.plain_study.latest("map").result.converged)

    def test_marginal_is_not_larger_in_the_trace(self) -> None:
        """The marginal covariance has no larger trace than the propagated one."""
        marg = sum(self.prop.marginal_covariance[i][i] for i in range(2))
        prop = sum(self.prop.propagated_covariance[i][i] for i in range(2))
        self.assertLessEqual(marg, prop * (1 + 1e-9))
        self.assertGreater(
            prop, sum(self.prop.plain_covariance[i][i] for i in range(2))
        )


class TestZeroUncertaintyAndStage(unittest.TestCase):
    """Zero input uncertainty is the plain study; the stage is the oracle."""

    def test_zero_uncertainty_is_the_plain_study(self) -> None:
        """With every ``u = 0`` all three covariances equal the plain one."""
        data = noisy_data()
        obj = chain_input_inverse(
            build3, inputs3(0.0), Q, data, prior_mean=PRIOR_MEAN, prior_sd=PRIOR_SD
        )
        prop = obj.propagate(seed=2)
        plain = chain_inverse_problem(
            lambda th: build3(th, W0), Q, data, prior_mean=PRIOR_MEAN, prior_sd=PRIOR_SD
        ).study(seed=2)
        plain.map()
        for got, want in zip(
            prop.theta_hat, plain.latest("map").result.physical, strict=True
        ):
            self.assertEqual(got, want)
        for i in range(2):
            for k in range(2):
                self.assertEqual(prop.input_covariance[i][k], 0.0)
                self.assertEqual(
                    prop.propagated_covariance[i][k], prop.plain_covariance[i][k]
                )
        self.assertLessEqual(
            max_rel(prop.marginal_covariance, prop.plain_covariance), 1e-8
        )
        for got, want in zip(prop.marginal_mean, prop.theta_hat, strict=True):
            self.assertLessEqual(abs(got - want), 1e-8 * (1 + abs(want)))

    def test_noise_covariance_equals_the_stage_propagation(self) -> None:
        """``J_w U J_w'`` equals ``InfluenceResponseStage.propagate`` at 1e-12."""
        theta = (2.03, 0.41)
        stage = InfluenceResponseStage(
            theta[0],
            theta[1],
            temperature_coefficient=A_T,
            reference_temperature=T_REF,
            temperature=25.0,
            cross_coefficient=C_Z,
            cross_input=1.0,
        )
        lin = stage.linearize(Q, 1.0)
        want = stage.propagate(
            Q,
            1.0,
            {"T": 2.0, "z": 0.1},
            shared_temperature=True,
            shared_cross_input=True,
        ).covariance

        def given(name: str):  # type: ignore[no-untyped-def]
            """Return the stage sensitivity in ``name`` as a function of theta."""

            def at(th: Sequence[float]) -> Sequence[float]:
                """Linearize a stage built at ``th``."""
                st = build2(th, (25.0, 1.0)).stages[0]
                assert isinstance(st, InfluenceResponseStage)
                return st.linearize(Q, 1.0).sensitivities[name]

            return at

        inputs = [
            UncertainInput("temperature", 25.0, 2.0, sensitivity=given("T")),
            UncertainInput("pressure", 1.0, 0.1, sensitivity=given("z")),
        ]
        sens = input_sensitivities(build2, inputs, theta, Q)
        got = input_noise_covariance(inputs, sens)
        self.assertLessEqual(max_rel(got, want), 1e-12)
        # fixed vectors (the stage linearization itself) give the same matrix
        fixed = [
            UncertainInput(
                "temperature", 25.0, 2.0, sensitivity=lin.sensitivities["T"]
            ),
            UncertainInput("pressure", 1.0, 0.1, sensitivity=lin.sensitivities["z"]),
        ]
        got2 = input_noise_covariance(
            fixed, input_sensitivities(build2, fixed, theta, Q)
        )
        self.assertLessEqual(max_rel(got2, want), 1e-12)
        # central differences of the chain agree with the stage to 1e-7
        free = [
            UncertainInput("temperature", 25.0, 2.0),
            UncertainInput("pressure", 1.0, 0.1),
        ]
        got3 = input_noise_covariance(free, input_sensitivities(build2, free, theta, Q))
        self.assertLessEqual(max_rel(got3, want), 1e-7)

    def test_effective_noise_in_the_object_equals_the_stage(self) -> None:
        """``effective_noise`` is ``sigma^2 I`` plus the stage covariance (1e-12)."""
        theta = (2.03, 0.41)
        stage = InfluenceResponseStage(
            theta[0],
            theta[1],
            temperature_coefficient=A_T,
            reference_temperature=T_REF,
            temperature=25.0,
            cross_coefficient=C_Z,
            cross_input=1.0,
        )
        lin = stage.linearize(Q, 1.0)
        extra = stage.propagate(
            Q,
            1.0,
            {"T": 2.0, "z": 0.1},
            shared_temperature=True,
            shared_cross_input=True,
        ).covariance
        inputs = [
            UncertainInput(
                "temperature", 25.0, 2.0, sensitivity=lin.sensitivities["T"]
            ),
            UncertainInput("pressure", 1.0, 0.1, sensitivity=lin.sensitivities["z"]),
        ]
        data = list(
            build2(theta, (25.0, 1.0)).simulate(Q, 1.0, random.Random(8)).output
        )
        obj = ChainInputInverse(
            build2, inputs, Q, data, prior_mean=PRIOR_MEAN, prior_sd=PRIOR_SD
        )
        eff = obj.effective_noise(theta)
        want = [
            [(SIGMA**2 if k == e else 0.0) + extra[k][e] for e in range(len(Q))]
            for k in range(len(Q))
        ]
        self.assertLessEqual(max_rel(eff, want), 1e-12)


class TestDerivativeOfTheMap(unittest.TestCase):
    """``A = d theta_hat / d w`` against the MAP solved again at shifted inputs."""

    def resolved_derivative(
        self, data: Sequence[float], prior_mean: Sequence[float], rel: float
    ) -> list[list[float]]:
        """Return central differences of the MAP of the inverse study in each input."""
        out = []
        for j in range(3):
            maps = []
            h = rel * (1.0 + abs(W0[j]))
            for sign in (1.0, -1.0):
                w = list(W0)
                w[j] += sign * h
                study = chain_inverse_problem(
                    lambda th, w=tuple(w): build3(th, w),
                    Q,
                    data,
                    prior_mean=prior_mean,
                    prior_sd=PRIOR_SD,
                ).study()
                study.map(gradient_tolerance=1e-13)
                maps.append(study.latest("map").result.physical)
            out.append([(a - b) / (2 * h) for a, b in zip(*maps, strict=True)])
        return [[out[j][i] for j in range(3)] for i in range(2)]

    def test_derivative_at_zero_residual_equals_finite_differences(self) -> None:
        """At zero residual the Gauss-Newton derivative is exact (1e-6 relative)."""
        data = build3(TRUTH, W0).predict_latent(Q, 1.0)
        obj = chain_input_inverse(
            build3, inputs3(), Q, data, prior_mean=TRUTH, prior_sd=PRIOR_SD
        )
        prop = obj.propagate()
        for got, want in zip(prop.theta_hat, TRUTH, strict=True):
            self.assertLessEqual(abs(got - want), 1e-8)
        fd = self.resolved_derivative(data, TRUTH, 1e-3)
        self.assertLessEqual(max_rel(prop.map_sensitivity, fd), 1e-6)

    def test_derivative_with_noise_differs_by_the_residual_term(self) -> None:
        """With noisy data the gap is the residual curvature term, below 1e-5."""
        data = noisy_data()
        obj = chain_input_inverse(
            build3, inputs3(), Q, data, prior_mean=PRIOR_MEAN, prior_sd=PRIOR_SD
        )
        prop = obj.propagate()
        fd = self.resolved_derivative(data, PRIOR_MEAN, 1e-3)
        gap = max(
            abs(prop.map_sensitivity[i][j] - fd[i][j])
            for i in range(2)
            for j in range(3)
        )
        self.assertLessEqual(gap, 1e-5)
        self.assertGreater(gap, 1e-9)  # it is a real, small term and not rounding


class TestLinearGaussianMarginal(unittest.TestCase):
    """A response linear in theta and in the input has an exact Gaussian marginal."""

    @staticmethod
    def affine(theta: Sequence[float], w: Sequence[float]) -> MeasurementChain:
        """Return ``y = theta_0 q + theta_1 + N(0, sigma^2)``; the input is unused."""
        del w
        return MeasurementChain(
            [
                ResponseStage(AffineResponse(theta[0], theta[1])),
                NoiseStage(WhiteNoise(SIGMA)),
            ]
        )

    def closed_form(
        self, s: Sequence[float], u: float, prior_sd: float, data: Sequence[float]
    ) -> tuple[list[float], list[list[float]]]:
        """Return the marginal posterior mean and covariance by dense algebra."""
        m = len(Q)
        j = [[q, 1.0] for q in Q]
        r_eff = [
            [(SIGMA**2 if a == b else 0.0) + u * u * s[a] * s[b] for b in range(m)]
            for a in range(m)
        ]
        ri = inv(r_eff)
        prec = [
            [(1.0 / prior_sd**2 if a == b else 0.0) for b in range(2)] for a in range(2)
        ]
        h = mm(mm(tr(j), ri), j)
        cov = inv([[h[a][b] + prec[a][b] for b in range(2)] for a in range(2)])
        rhs = [
            sum(j[k][a] * sum(ri[k][e] * data[e] for e in range(m)) for k in range(m))
            + prec[a][a] * PRIOR_MEAN[a]
            for a in range(2)
        ]
        mean = [sum(cov[a][b] * rhs[b] for b in range(2)) for a in range(2)]
        return mean, cov

    def data(self) -> list[float]:
        """Return a record with a shared shift of the pattern ``q^2`` added."""
        y = build3(TRUTH, W0).predict_latent(Q, 1.0)
        rng = random.Random(21)
        return [
            v + 0.07 * q * q + SIGMA * rng.gauss(0, 1)
            for v, q in zip(y, Q, strict=True)
        ]

    def test_marginal_study_equals_the_gaussian_posterior(self) -> None:
        """The study with the input in the noise equals the closed-form marginal."""
        s = [q * q for q in Q]
        data = self.data()
        obj = chain_input_inverse(
            self.affine,
            [UncertainInput("loading", 0.0, 0.4, sensitivity=s)],
            Q,
            data,
            prior_mean=PRIOR_MEAN,
            prior_sd=PRIOR_SD,
        )
        prop = obj.propagate()
        mean, cov = self.closed_form(s, 0.4, PRIOR_SD[0], data)
        # PRIOR_SD has two entries; both are 1.0, the closed form uses the first
        for got, want in zip(prop.marginal_mean, mean, strict=True):
            self.assertLessEqual(abs(got - want), 1e-6 * (1 + abs(want)))
        self.assertLessEqual(max_rel(prop.marginal_covariance, cov), 1e-9)
        self.assertLessEqual(
            max_rel(laplace_covariance(prop.marginal_study), cov), 1e-6
        )

    def test_identifiable_input_makes_marginal_smaller_than_propagated(self) -> None:
        """A pattern the line cannot absorb is identified: marginal < propagated."""
        s = [q * q for q in Q]
        obj = chain_input_inverse(
            self.affine,
            [UncertainInput("loading", 0.0, 0.4, sensitivity=s)],
            Q,
            self.data(),
            prior_mean=PRIOR_MEAN,
            prior_sd=PRIOR_SD,
        )
        prop = obj.propagate()
        marg = sum(prop.marginal_covariance[i][i] for i in range(2))
        full = sum(prop.propagated_covariance[i][i] for i in range(2))
        self.assertLess(marg, 0.95 * full)

    def test_confounded_input_gives_equal_marginal_and_propagated(self) -> None:
        """A shared offset is not separable from ``theta_1``: the two are equal."""
        ones = [1.0] * len(Q)
        weak = (1e5, 1e5)
        obj = chain_input_inverse(
            self.affine,
            [UncertainInput("offset", 0.0, 0.4, sensitivity=ones)],
            Q,
            self.data(),
            prior_mean=PRIOR_MEAN,
            prior_sd=weak,
        )
        prop = obj.propagate()
        self.assertLessEqual(
            max_rel(prop.marginal_covariance, prop.propagated_covariance), 1e-7
        )
        # closed form: offset variance sigma^2 (sum q^2) / (n S_qq) + u^2
        n = len(Q)
        mean_q = sum(Q) / n
        sqq = sum((q - mean_q) ** 2 for q in Q)
        want = SIGMA**2 * (1.0 / n + mean_q**2 / sqq) + 0.4**2
        self.assertLessEqual(abs(prop.propagated_covariance[1][1] - want), 1e-7 * want)


class TestSeededStudies(unittest.TestCase):
    """Monte Carlo over the inputs and the replication study."""

    @classmethod
    def setUpClass(cls) -> None:
        """Build the object and its propagation once."""
        cls.obj = chain_input_inverse(
            build3, inputs3(), Q, noisy_data(), prior_mean=PRIOR_MEAN, prior_sd=PRIOR_SD
        )
        cls.prop = cls.obj.propagate(seed=1)

    def test_monte_carlo_matches_first_order_within_mcse(self) -> None:
        """Re-solving the MAP for drawn inputs gives ``A U A'`` within 3.5 MCSE."""
        mc = self.obj.monte_carlo(1200, seed=11, start=self.prop.theta_hat)
        for i in range(2):
            want = self.prop.input_covariance[i][i]
            self.assertLessEqual(
                abs(mc.covariance[i][i] - want), 3.5 * mc.variance_se[i]
            )
            self.assertLessEqual(
                abs(mc.mean[i] - self.prop.theta_hat[i]), 3.5 * mc.mean_se[i]
            )
        # the cross covariance is tiny against the product of the standard deviations
        cross = mc.covariance[0][1]
        scale = math.sqrt(mc.covariance[0][0] * mc.covariance[1][1])
        want_cross = self.prop.input_covariance[0][1]
        self.assertLessEqual(abs(cross - want_cross), 0.1 * scale)

    def test_monte_carlo_is_reproducible_and_zero_uncertainty_is_degenerate(
        self,
    ) -> None:
        """The same seed gives the same draws; ``u = 0`` gives zero spread."""
        a = self.obj.monte_carlo(30, seed=4)
        b = self.obj.monte_carlo(30, seed=4)
        self.assertEqual(a.covariance, b.covariance)
        zero = chain_input_inverse(
            build3,
            inputs3(0.0),
            Q,
            noisy_data(),
            prior_mean=PRIOR_MEAN,
            prior_sd=PRIOR_SD,
        ).monte_carlo(10, seed=4)
        for i in range(2):
            self.assertLessEqual(zero.covariance[i][i], 1e-20)
            self.assertLessEqual(abs(zero.mean[i] - self.prop.theta_hat[i]), 1e-6)

    def test_replication_study_coverage_and_variance(self) -> None:
        """Ignoring the inputs under-covers; the propagated intervals do not."""
        study = self.obj.replication_study(TRUTH, 300, seed=2)
        plain, propagated, marginal = 0, 1, 2
        self.assertEqual(study.estimators, ("plain", "propagated", "marginal"))
        for i in range(2):
            # the error variance of the plain estimate against C0 + A U A'
            want = self.prop.propagated_covariance[i][i]
            se = study.variance[plain][i] * math.sqrt(2.0 / (study.replications - 1))
            self.assertLessEqual(abs(study.variance[plain][i] - want), 3.0 * se)
            for est in (propagated, marginal):
                c, cse = study.coverage[est][i], study.coverage_se[est][i]
                self.assertLessEqual(abs(c - study.level), 3.0 * cse)
        # the plain interval of the gain misses far more often than nominal
        c, cse = study.coverage[plain][0], study.coverage_se[plain][0]
        self.assertLess(c, study.level - 5.0 * cse)
        self.assertLess(study.mean_sd[plain][0], study.mean_sd[propagated][0])

    def test_study_arguments_are_checked(self) -> None:
        """Invalid arguments raise ``ValueError``."""
        with self.assertRaises(ValueError):
            self.obj.monte_carlo(1)
        with self.assertRaises(ValueError):
            self.obj.replication_study(TRUTH, 1)
        with self.assertRaises(ValueError):
            self.obj.replication_study(TRUTH, 5, level=1.0)


class TestValidation(unittest.TestCase):
    """Inputs are validated."""

    def test_input_validation(self) -> None:
        """Negative uncertainty, empty name, duplicates and bad lengths are refused."""
        with self.assertRaises(ValueError):
            UncertainInput("T", 20.0, -1.0)
        with self.assertRaises(ValueError):
            UncertainInput(" ", 20.0, 1.0)
        data = noisy_data()
        with self.assertRaises(ValueError):
            chain_input_inverse(
                build3, [], Q, data, prior_mean=PRIOR_MEAN, prior_sd=PRIOR_SD
            )
        dup = [UncertainInput("a", 25.0, 1.0), UncertainInput("a", 1.0, 0.1)]
        with self.assertRaises(ValueError):
            chain_input_inverse(
                build3, dup, Q, data, prior_mean=PRIOR_MEAN, prior_sd=PRIOR_SD
            )
        short = [UncertainInput("a", 25.0, 1.0, sensitivity=[1.0, 2.0])]
        with self.assertRaises(ValueError):
            input_sensitivities(build3, short, TRUTH, Q)
        with self.assertRaises(ValueError):
            input_sensitivities(build3, inputs3(), TRUTH, Q, step=0.0)


if __name__ == "__main__":
    unittest.main()
