"""Tests of the linear Gaussian model with source-graph errors (ADR-0347).

Expected values come from exact ``fractions.Fraction`` arithmetic written in
this file (Gauss-Jordan inverse and determinant on rational matrices), from
closed forms recomputed here, or from existing independent routes
(``inverse.linear_gaussian_posterior``, dense ``MultivariateNormal``, dense
``SourceLikelihood``, ``design.search_calibration_allocation``). The fixtures
are AF-02, AF-03, AF-05 and AF-10.

References:
    [EQ-MEAS-SRC-024], [EQ-MEAS-SRC-025], [EQ-MEAS-SRC-026],
    [EQ-MEAS-SRC-027], [EQ-MEAS-SRC-028].

"""

from __future__ import annotations

import importlib.util
import math
import random
import time
import tracemalloc
import unittest
from fractions import Fraction
from unittest import mock

from uncertis.inverse import linear_gaussian_posterior
from uncertis.measurement.design import search_calibration_allocation
from uncertis.numerics.linalg import DenseCovariance, LowRankPlusDiagonalCovariance
from uncertis.stats.multivariate import MultivariateNormal
from uncertis.uq import (
    LinearSourceModel,
    MeasurementSource,
    SourceData,
    SourceGraph,
    SourceGraphCovariance,
    SourceLaw,
    SourceLikelihood,
    SourceObservation,
    SourceScope,
    Transformation,
    search_source_allocation,
    shared_offset_model,
    source_graph_covariance,
)

_HAVE_SCIPY = (
    importlib.util.find_spec("numpy") is not None
    and importlib.util.find_spec("scipy") is not None
)


# --- exact rational helpers (independent of uncertis) -----------------------


def f_inverse(m):
    """Return the inverse of a rational matrix by Gauss-Jordan elimination.

    References:
        [EQ-MEAS-SRC-025]. No mathematical equation is evaluated.

    """
    n = len(m)
    a = [
        [Fraction(x) for x in row] + [Fraction(int(i == j)) for j in range(n)]
        for i, row in enumerate(m)
    ]
    for c in range(n):
        p = next(r for r in range(c, n) if a[r][c] != 0)
        a[c], a[p] = a[p], a[c]
        piv = a[c][c]
        a[c] = [x / piv for x in a[c]]
        for r in range(n):
            if r != c and a[r][c] != 0:
                f = a[r][c]
                a[r] = [x - f * y for x, y in zip(a[r], a[c], strict=True)]
    return [row[n:] for row in a]


def f_det(m):
    """Return the determinant of a rational matrix by elimination.

    References:
        [EQ-MEAS-SRC-025]. No mathematical equation is evaluated.

    """
    n = len(m)
    a = [[Fraction(x) for x in row] for row in m]
    det = Fraction(1)
    for c in range(n):
        p = next(r for r in range(c, n) if a[r][c] != 0)
        if p != c:
            a[c], a[p] = a[p], a[c]
            det = -det
        det *= a[c][c]
        for r in range(c + 1, n):
            f = a[r][c] / a[c][c]
            a[r] = [x - f * y for x, y in zip(a[r], a[c], strict=True)]
    return det


def f_mul(a, b):
    """Return the product of two rational matrices.

    References:
        [EQ-MEAS-SRC-024]. No mathematical equation is evaluated.

    """
    return [
        [
            sum((x * y for x, y in zip(row, col, strict=True)), Fraction(0))
            for col in zip(*b, strict=True)
        ]
        for row in a
    ]


def f_t(a):
    """Return the transpose of a rational matrix.

    References:
        [EQ-MEAS-SRC-024]. No mathematical equation is evaluated.

    """
    return [list(c) for c in zip(*a, strict=True)]


def f_vec(a, v):
    """Return a rational matrix times a rational vector.

    References:
        [EQ-MEAS-SRC-024]. No mathematical equation is evaluated.

    """
    return [sum((x * y for x, y in zip(r, v, strict=True)), Fraction(0)) for r in a]


def close(test, got, want, rel=1e-12, floor=1e-300):
    """Assert two float sequences agree to a relative tolerance.

    References:
        [EQ-MEAS-SRC-024]. No mathematical equation is evaluated.

    """
    got = list(got)
    want = [float(w) for w in want]
    test.assertEqual(len(got), len(want))
    for g, w in zip(got, want, strict=True):
        test.assertLessEqual(abs(g - w), rel * max(abs(w), 1.0) + floor, (g, w))


def af05_graph():
    """Return the AF-05 graph: one shared source of u=1 and noise of u=1.

    References:
        [EQ-MEAS-SRC-001]. No mathematical equation is evaluated.

    """
    sources = (
        MeasurementSource("shared", 1.0, scope=SourceScope.CAMPAIGN),
        MeasurementSource("noise", 1.0, scope=SourceScope.OBSERVATION),
    )
    obs = tuple(
        SourceObservation(f"o{i}", {"shared": 1.0, "noise": 1.0}) for i in (1, 2)
    )
    return SourceGraph(sources, obs)


def af05_model():
    """Return the AF-05 model, ``theta ~ N(0, I)``, ``H = [[1, 0], [1, 0]]``.

    References:
        [EQ-MEAS-SRC-024]. No mathematical equation is evaluated.

    """
    return LinearSourceModel(
        af05_graph(),
        ((1.0, 0.0), (1.0, 0.0)),
        prior_mean=(0.0, 0.0),
        prior_covariance=((1.0, 0.0), (0.0, 1.0)),
    )


AF05_DATA = SourceData(("o1", "o2"), (1.0, 2.0))


class Af05Tests(unittest.TestCase):
    """AF-05: exact posterior with a shared source."""

    def test_af_05_posterior_against_fractions(self) -> None:
        """Mean (3/5, 0), covariance diag(3/5, 1), precision diag(5/3, 1)."""
        r = [[Fraction(2), Fraction(1)], [Fraction(1), Fraction(2)]]
        h = [[Fraction(1), Fraction(0)], [Fraction(1), Fraction(0)]]
        ri = f_inverse(r)
        q = [
            [Fraction(i == j) + v for j, v in enumerate(row)]
            for i, row in enumerate(f_mul(f_t(h), f_mul(ri, h)))
        ]
        cov = f_inverse(q)
        mean = f_vec(cov, f_vec(f_t(h), f_vec(ri, [Fraction(1), Fraction(2)])))
        self.assertEqual(mean, [Fraction(3, 5), 0])
        self.assertEqual(cov, [[Fraction(3, 5), 0], [0, 1]])
        post = af05_model().posterior(AF05_DATA)
        close(self, post.mean, mean)
        close(
            self,
            [v for row in post.covariance for v in row],
            [v for row in cov for v in row],
        )
        close(
            self,
            [v for row in post.precision for v in row],
            [v for row in q for v in row],
        )

    def test_af_05_log_likelihood_at_zero(self) -> None:
        """ell(0) = -0.5 (2 + ln 3 + 2 ln 2 pi), and the dense routes agree."""
        model = af05_model()
        want = -0.5 * (2.0 + math.log(3.0) + 2.0 * math.log(2.0 * math.pi))
        got = model.log_likelihood(AF05_DATA, (0.0, 0.0))
        self.assertAlmostEqual(got, want, delta=1e-12)
        dense = MultivariateNormal((0.0, 0.0), ((2.0, 1.0), (1.0, 2.0)))
        self.assertAlmostEqual(got, dense.log_pdf((1.0, 2.0)), delta=1e-12)
        mean_model = Transformation(
            "af05-h",
            1,
            lambda t: (t[0], t[0]),
            lambda t: ((1.0, 0.0), (1.0, 0.0)),
            input_dim=2,
            output_dim=2,
        )
        like = SourceLikelihood(af05_graph(), mean_model)
        theta = (0.3, -0.7)
        self.assertAlmostEqual(
            model.log_likelihood(AF05_DATA, theta),
            like.log_likelihood(theta, (1.0, 2.0)),
            delta=1e-12,
        )
        close(self, model.score(AF05_DATA, theta), like.gradient(theta, (1.0, 2.0)))

    def test_af_05_score_and_fisher(self) -> None:
        """Score at 0 is H^T R^-1 y = (1, 0); Fisher is diag(2/3, 0)."""
        model = af05_model()
        close(self, model.score(AF05_DATA, (0.0, 0.0)), [1, 0])
        close(
            self,
            [v for r in model.fisher_information() for v in r],
            [Fraction(2, 3), 0, 0, 0],
        )

    def test_af_05_against_linear_gaussian_posterior(self) -> None:
        """Mean, covariance action and evidence of the existing dense route."""
        ref = linear_gaussian_posterior(
            ((1.0, 0.0), (1.0, 0.0)),
            (1.0, 2.0),
            noise=DenseCovariance(((2.0, 1.0), (1.0, 2.0))),
            prior_mean=(0.0, 0.0),
            prior_covariance=DenseCovariance(((1.0, 0.0), (0.0, 1.0))),
        )
        post = af05_model().posterior(AF05_DATA)
        close(self, post.mean, ref.mean)
        for j, unit in enumerate(((1.0, 0.0), (0.0, 1.0))):
            column = ref.covariance_action(unit)
            close(self, [row[j] for row in post.covariance], column)
        self.assertAlmostEqual(post.log_evidence, ref.log_evidence, delta=1e-12)
        dense = MultivariateNormal((0.0, 0.0), ((3.0, 2.0), (2.0, 3.0)))
        self.assertAlmostEqual(
            post.log_evidence, dense.log_pdf((1.0, 2.0)), delta=1e-12
        )

    @unittest.skipUnless(_HAVE_SCIPY, "numpy and scipy are not installed")
    def test_af_05_against_scipy(self) -> None:
        """The log likelihood equals scipy's multivariate normal log density."""
        from scipy.stats import multivariate_normal

        want = multivariate_normal(mean=[0.3, 0.3], cov=[[2, 1], [1, 2]]).logpdf(
            [1.0, 2.0]
        )
        got = af05_model().log_likelihood(AF05_DATA, (0.3, -0.7))
        self.assertAlmostEqual(got, float(want), delta=1e-12)

    def test_af_05_goals(self) -> None:
        """Goal variances 0.6, 1, 1.6; EIG 0.5 ln(5/3), 0 and 0.5 ln(5/4)."""
        model = af05_model()
        g1 = model.expected_information_gain((1.0, 0.0))
        g2 = model.expected_information_gain((0.0, 1.0))
        g3 = model.expected_information_gain((1.0, 1.0))
        close(self, g1.posterior_variances, [0.6])
        close(self, g2.posterior_variances, [1.0])
        close(self, g3.posterior_variances, [1.6])
        self.assertAlmostEqual(
            g1.expected_information_gain, 0.5 * math.log(5 / 3), delta=1e-12
        )
        self.assertAlmostEqual(g2.expected_information_gain, 0.0, delta=1e-12)
        self.assertAlmostEqual(
            g3.expected_information_gain, 0.5 * math.log(2 / 1.6), delta=1e-12
        )
        whole = model.expected_information_gain()
        self.assertAlmostEqual(
            whole.expected_information_gain, 0.5 * math.log(5 / 3), delta=1e-12
        )
        with self.assertRaises(ValueError):
            model.expected_information_gain(((1.0, 0.0), (2.0, 0.0)))
        with self.assertRaises(ValueError):
            model.expected_information_gain((0.0, 0.0))

    def test_af_05_unidentifiable_direction_is_not_shrunk(self) -> None:
        """The posterior of theta2 is its prior (mean 0, variance 1)."""
        post = af05_model().posterior(AF05_DATA)
        self.assertEqual(post.mean[1], 0.0)
        self.assertAlmostEqual(post.covariance[1][1], 1.0, delta=1e-15)


# --- a general 6 x 3 model with two shared sources ---------------------------

_SESSIONS = ("A", "A", "A", "B", "B", "B")
_H6 = (
    (1, 0, 1),
    (1, 1, 0),
    (1, 2, 1),
    (1, 3, 0),
    (1, 4, 1),
    (1, 5, 2),
)
_Y6 = (1.5, 0.5, 2.0, -1.0, 3.0, 2.5)
_M0 = (Fraction(1, 2), Fraction(0), Fraction(-1, 2))
_S0 = (
    (Fraction(1), Fraction(1, 2), Fraction(0)),
    (Fraction(1, 2), Fraction(2), Fraction(1, 4)),
    (Fraction(0), Fraction(1, 4), Fraction(1)),
)


def general_graph():
    """Return six readings in two sessions with a campaign and a session source.

    References:
        [EQ-MEAS-SRC-001]. No mathematical equation is evaluated.

    """
    sources = (
        MeasurementSource("offset", 0.5, scope=SourceScope.CAMPAIGN),
        MeasurementSource("drift", 0.25, scope=SourceScope.SESSION),
        MeasurementSource("noise", 1.0, scope=SourceScope.OBSERVATION),
    )
    obs = tuple(
        SourceObservation(
            f"r{i}",
            {"offset": 1.0, "drift": 1.0, "noise": 1.0},
            {"session": s},
        )
        for i, s in enumerate(_SESSIONS)
    )
    return SourceGraph(sources, obs)


def general_model():
    """Return the general model with its prior.

    References:
        [EQ-MEAS-SRC-024]. No mathematical equation is evaluated.

    """
    return LinearSourceModel(
        general_graph(),
        _H6,
        prior_mean=tuple(float(x) for x in _M0),
        prior_covariance=tuple(tuple(float(x) for x in r) for r in _S0),
    )


def general_exact():
    """Return exact R, posterior mean, precision and evidence of the model.

    The covariance is built from the definition (a shared variance of 1/4 for
    everyone, 1/16 within a session, 1 on the diagonal), not from the graph.

    References:
        [EQ-MEAS-SRC-025]. No mathematical equation is evaluated.

    """
    n = 6
    r = [
        [
            Fraction(1, 4)
            + (Fraction(1, 16) if _SESSIONS[i] == _SESSIONS[j] else 0)
            + (1 if i == j else 0)
            for j in range(n)
        ]
        for i in range(n)
    ]
    h = [[Fraction(x) for x in row] for row in _H6]
    y = [Fraction(v) for v in _Y6]
    ri = f_inverse(r)
    fisher = f_mul(f_t(h), f_mul(ri, h))
    s0i = f_inverse([list(row) for row in _S0])
    q = [[s0i[i][j] + fisher[i][j] for j in range(3)] for i in range(3)]
    rhs = [
        a + b
        for a, b in zip(f_vec(s0i, list(_M0)), f_vec(f_t(h), f_vec(ri, y)), strict=True)
    ]
    mean = f_vec(f_inverse(q), rhs)
    marg = [
        [
            r[i][j] + f_mul(h, f_mul([list(x) for x in _S0], f_t(h)))[i][j]
            for j in range(n)
        ]
        for i in range(n)
    ]
    d = [a - b for a, b in zip(y, f_vec(h, list(_M0)), strict=True)]
    quad = sum(
        (a * b for a, b in zip(d, f_vec(f_inverse(marg), d), strict=True)), Fraction(0)
    )
    evidence = -0.5 * (
        n * math.log(2 * math.pi) + math.log(float(f_det(marg))) + float(quad)
    )
    return r, ri, fisher, q, mean, evidence


class GeneralModelTests(unittest.TestCase):
    """The 6 x 3 model with a correlated prior against exact fractions."""

    def setUp(self) -> None:
        """Build the model, the data and the exact references."""
        self.model = general_model()
        self.data = SourceData(tuple(f"r{i}" for i in range(6)), _Y6)
        self.exact = general_exact()

    def test_covariance_is_the_definition(self) -> None:
        """The structured covariance applies the exact R to unit vectors."""
        r = self.exact[0]
        for j in range(6):
            unit = [1.0 if i == j else 0.0 for i in range(6)]
            close(self, self.model.covariance.apply(unit), [r[i][j] for i in range(6)])

    def test_fisher_posterior_and_evidence(self) -> None:
        """Fisher, posterior mean and precision, evidence against fractions."""
        _, _, fisher, q, mean, evidence = self.exact
        close(
            self,
            [v for row in self.model.fisher_information() for v in row],
            [v for row in fisher for v in row],
        )
        post = self.model.posterior(self.data)
        close(self, post.mean, mean)
        close(
            self,
            [v for row in post.precision for v in row],
            [v for row in q for v in row],
        )
        self.assertAlmostEqual(post.log_evidence, evidence, delta=1e-11)

    def test_three_gradient_routes_agree(self) -> None:
        """Analytic, central-difference and reverse-mode gradients agree."""
        theta = (0.7, -0.4, 1.1)
        a = self.model.gradient(self.data, theta, source="analytic")
        ad = self.model.gradient(self.data, theta, source="reverse_ad")
        fd = self.model.gradient(self.data, theta, source="finite_difference")
        close(self, ad, a, rel=1e-12)
        close(self, fd, a, rel=1e-6)
        with self.assertRaises(ValueError):
            self.model.gradient(self.data, theta, source="symbolic")  # type: ignore[arg-type]

    def test_gradient_is_the_score_plus_the_prior_term(self) -> None:
        """The analytic gradient equals score - S0^-1 (theta - m0), exactly."""
        theta = (0.7, -0.4, 1.1)
        h = [[Fraction(x) for x in row] for row in _H6]
        ri = self.exact[1]
        t = [Fraction(v) for v in theta]
        resid = [Fraction(y) - v for y, v in zip(_Y6, f_vec(h, t), strict=True)]
        score = f_vec(f_t(h), f_vec(ri, resid))
        s0i = f_inverse([list(row) for row in _S0])
        want = [
            s - p
            for s, p in zip(
                score,
                f_vec(s0i, [a - b for a, b in zip(t, _M0, strict=True)]),
                strict=True,
            )
        ]
        close(self, self.model.gradient(self.data, theta), want)

    def test_map_routes_agree_with_the_posterior_mean(self) -> None:
        """Newton and gradient iterations, three gradients, one MAP."""
        mean = self.exact[4]
        for method in ("newton", "gradient"):
            for source in ("analytic", "finite_difference", "reverse_ad"):
                est = self.model.map_estimate(
                    self.data, method=method, gradient=source, tolerance=1e-10
                )
                self.assertTrue(est.converged, (method, source))
                self.assertEqual(est.method, method)
                self.assertEqual(est.gradient_source, source)
                close(self, est.theta, mean, rel=1e-6)
                if method == "newton":
                    self.assertEqual(est.iterations, 1)
                else:
                    self.assertGreater(est.iterations, 1)
        est = self.model.map_estimate(self.data, tolerance=1e-12)
        close(self, est.theta, mean, rel=1e-11)

    def test_unconverged_gradient_iteration_is_flagged(self) -> None:
        """One step of gradient descent is not a MAP and says so."""
        est = self.model.map_estimate(self.data, method="gradient", max_iterations=1)
        self.assertFalse(est.converged)
        self.assertEqual(est.iterations, 1)

    def test_map_option_refusals(self) -> None:
        """Unknown options and bad tolerances are refused."""
        for kwargs in (
            {"method": "bfgs"},
            {"gradient": "symbolic"},
            {"tolerance": 0.0},
            {"max_iterations": 0},
        ):
            with self.assertRaises(ValueError):
                self.model.map_estimate(self.data, **kwargs)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            self.model.map_estimate(self.data, max_iterations=2.5)  # type: ignore[arg-type]

    def test_no_dense_covariance_is_formed(self) -> None:
        """Neither graph.covariance() nor to_dense() is called."""
        boom = AssertionError("dense path used")
        with (
            mock.patch.object(SourceGraph, "covariance", side_effect=boom),
            mock.patch.object(SourceGraph, "design_matrix", side_effect=boom),
            mock.patch.object(
                LowRankPlusDiagonalCovariance, "to_dense", side_effect=boom
            ),
        ):
            model = general_model()
            model.posterior(self.data)
            model.map_estimate(self.data, gradient="reverse_ad")
            model.log_likelihood(self.data, (0.0, 0.0, 0.0))
            model.score(self.data, (0.0, 0.0, 0.0))
            model.fisher_information()
            model.expected_information_gain((1.0, 0.0, 0.0))
            model.map_estimate(self.data, gradient="finite_difference")
            search_source_allocation(
                3, 1, 1, AllocationTests.factory, max_calibrations=1
            )

    def test_posterior_beats_nothing_on_a_wrong_diagonal_model(self) -> None:
        """Negative control: a diagonal-only covariance changes the posterior."""
        diag = LinearSourceModel(
            SourceGraph(
                (
                    MeasurementSource(
                        "noise", math.sqrt(1.3125), scope=SourceScope.OBSERVATION
                    ),
                ),
                tuple(SourceObservation(f"r{i}", {"noise": 1.0}) for i in range(6)),
            ),
            _H6,
            prior_mean=tuple(float(x) for x in _M0),
            prior_covariance=tuple(tuple(float(x) for x in r) for r in _S0),
        )
        wrong = diag.posterior(self.data).mean
        right = self.exact[4]
        self.assertGreater(
            max(abs(a - float(b)) for a, b in zip(wrong, right, strict=True)), 1e-3
        )


class Af02Tests(unittest.TestCase):
    """AF-02 through the model's covariance."""

    def graph(self):
        """Return four readings sharing an offset of u=2 with noise u=1.

        References:
            [EQ-MEAS-SRC-001]. No mathematical equation is evaluated.

        """
        sources = (
            MeasurementSource("offset", 2.0, scope=SourceScope.CAMPAIGN),
            MeasurementSource("noise", 1.0, scope=SourceScope.OBSERVATION),
        )
        obs = tuple(
            SourceObservation(f"o{i}", {"offset": 1.0, "noise": 1.0}) for i in range(4)
        )
        return SourceGraph(sources, obs)

    def test_af_02_solve_logdet_subset(self) -> None:
        """R = I + 4 11^T: solve of ones is 1/17, ln det 17, subset [3, 0]."""
        model = LinearSourceModel(
            self.graph(), ((1.0,),) * 4, prior_mean=(0.0,), prior_covariance=((1.0,),)
        )
        cov = model.covariance
        for x in cov.solve((1.0,) * 4):
            self.assertAlmostEqual(x, 1 / 17, delta=1e-15)
        self.assertAlmostEqual(cov.log_det(), math.log(17.0), delta=1e-13)
        sub = cov.subset([3, 0])
        self.assertEqual(sub.observation_ids, ("o3", "o0"))
        close(self, [v for r in sub.to_dense() for v in r], [5, 4, 4, 5])
        by_id = cov.subset_by_ids(["o3", "o0"])
        self.assertEqual(by_id.to_dense(), sub.to_dense())

    def test_af_02_variance_of_the_mean(self) -> None:
        """Var(mean) = 17/4 from the shared graph; diagonal-only gives 5/4."""
        model = LinearSourceModel(
            self.graph(), ((1.0,),) * 4, prior_mean=(0.0,), prior_covariance=((1.0,),)
        )
        # 1 / (1^T R^-1 1) is the variance of the generalized least-squares
        # mean; 1 is an eigenvector of R, so it equals the variance of the
        # plain mean 1^T R 1 / 16 = (4 * 5 + 12 * 4) / 16 = 17/4.
        self.assertAlmostEqual(
            1.0 / model.fisher_information()[0][0], 17 / 4, delta=1e-13
        )
        wrong = SourceGraph(
            (
                MeasurementSource(
                    "noise", math.sqrt(5.0), scope=SourceScope.OBSERVATION
                ),
            ),
            tuple(SourceObservation(f"o{i}", {"noise": 1.0}) for i in range(4)),
        )
        diag_only = LinearSourceModel(
            wrong, ((1.0,),) * 4, prior_mean=(0.0,), prior_covariance=((1.0,),)
        )
        value = 1.0 / diag_only.fisher_information()[0][0]
        self.assertAlmostEqual(value, 5 / 4, delta=1e-13)
        self.assertAlmostEqual(abs(value - 17 / 4), 3.0, delta=1e-12)

    def test_af_02_sessions_without_campaign_offset_are_block_diagonal(self) -> None:
        """Two sessions with a session offset only: cross blocks are zero."""
        sources = (
            MeasurementSource("session-offset", 2.0, scope=SourceScope.SESSION),
            MeasurementSource("noise", 1.0, scope=SourceScope.OBSERVATION),
        )
        obs = tuple(
            SourceObservation(
                f"o{i}",
                {"session-offset": 1.0, "noise": 1.0},
                {"session": "ab"[i // 2]},
            )
            for i in range(4)
        )
        cov = source_graph_covariance(SourceGraph(sources, obs)).to_dense()
        want = [[5, 4, 0, 0], [4, 5, 0, 0], [0, 0, 5, 4], [0, 0, 4, 5]]
        close(self, [v for r in cov for v in r], [v for r in want for v in r])

    def test_source_graph_covariance_unchanged_by_the_sparse_build(self) -> None:
        """Diagonal, factor and weights equal those of the dense design matrix."""
        sources = (
            MeasurementSource("a", 0.5, scope=SourceScope.CAMPAIGN),
            MeasurementSource("b", 0.3, scope=SourceScope.SESSION),
            MeasurementSource("c", 0.2, scope=SourceScope.REFERENCE),
            MeasurementSource("d", 1.0, scope=SourceScope.OBSERVATION),
            MeasurementSource("e", 0.0, scope=SourceScope.OBSERVATION),
            MeasurementSource("f", 0.0, scope=SourceScope.RUN),
            MeasurementSource("g", 0.7, scope=SourceScope.CHANNEL),
        )
        rng = random.Random(5)
        obs = []
        for i in range(12):
            sens = {
                "a": rng.uniform(-1, 1),
                "d": rng.uniform(-2, 2),
                "e": 1.0,
                "f": 1.0,
            }
            if i % 2:
                sens["b"] = rng.uniform(-1, 1)
            if i % 3:
                sens["c"] = rng.uniform(-1, 1)
            if i % 4 != 1:
                sens["g"] = 0.0 if i == 4 else rng.uniform(-1, 1)
            keys = {
                "session": f"s{i % 3}",
                "reference": f"r{i % 2}",
                "run": "x",
                "channel": f"c{i % 5}",
            }
            obs.append(SourceObservation(f"o{i}", sens, keys))
        graph = SourceGraph(sources, obs)
        # reference: the construction through the dense design matrix
        by_id = {s.source_id: s for s in graph.sources}
        instances, a = graph.design_matrix()
        n = len(a)
        diagonal = [0.0] * n
        columns, weights = [], []
        for j, key in enumerate(instances):
            sid, scope, _ = key.split("|", 2)
            variance = by_id[sid].standard_uncertainty ** 2
            if variance == 0.0:
                continue
            if scope == "observation":
                for i in range(n):
                    diagonal[i] += variance * a[i][j] ** 2
            else:
                columns.append(j)
                weights.append(variance)
        factor = tuple(tuple(a[i][j] for j in columns) for i in range(n))
        got = source_graph_covariance(graph)
        self.assertEqual(got.independent_variances, tuple(diagonal))
        self.assertEqual(got._f, factor)
        self.assertEqual(got._w, tuple(weights))
        dense = graph.covariance()
        for gi, wi in zip(got.to_dense(), dense, strict=True):
            close(self, gi, wi, rel=1e-13)


class AllocationTests(unittest.TestCase):
    """AF-03 and AF-10: allocation by this model against the design search."""

    @staticmethod
    def factory(n: int, k: int) -> LinearSourceModel:
        """Return the AF-03 model: v = 1, u(b) = 1/2, u(e) = 1, u(d) = 1/2.

        References:
            [EQ-MEAS-SRC-028]. No mathematical equation is evaluated.

        """
        return shared_offset_model(
            n,
            k,
            prior_variance=1.0,
            offset_uncertainty=0.5,
            noise_uncertainty=1.0,
            calibration_uncertainty=0.5,
        )

    def test_af_03_closed_forms(self) -> None:
        """EIG 0.5 ln 3 (n=4), 0.5 ln 5 floor, and 0.5 ln(11/3) with k=1."""

        def gain(n: int, k: int) -> float:
            model = self.factory(n, k)
            return model.expected_information_gain().expected_information_gain

        self.assertAlmostEqual(gain(4, 0), 0.5 * math.log(3.0), delta=1e-13)
        self.assertAlmostEqual(gain(4, 1), 0.5 * math.log(11 / 3), delta=1e-13)
        self.assertLess(gain(100, 0), 0.5 * math.log(5.0))
        # many readings approach but do not reach the floor 0.5 ln 5
        post = self.factory(400, 0).expected_information_gain()
        self.assertAlmostEqual(
            post.expected_information_gain,
            0.5 * math.log(1 + 1 / (0.25 + 1 / 400)),
            delta=1e-12,
        )
        self.assertLess(post.expected_information_gain, 0.5 * math.log(5.0))

    def test_af_10_enumeration_against_fractions(self) -> None:
        """Effective variances 1/2, 11/24, 7/12, 17/16; optimum (3, 1)."""
        search = search_source_allocation(4, 1, 1, self.factory)
        r_eff = {
            (4, 0): Fraction(1, 2),
            (3, 1): Fraction(11, 24),
            (2, 2): Fraction(7, 12),
            (1, 3): Fraction(17, 16),
        }
        by_pair = {(s.readings, s.calibrations): s for s in search.scored}
        for (n, k), r in r_eff.items():
            # r/n + 1 / (1/s + k/rc) with r = 1, s = 1/4, rc = 1/4
            self.assertEqual(Fraction(1, n) + 1 / (Fraction(4) + 4 * k), r)
            want = 0.5 * math.log(1 + 1 / float(r))
            self.assertAlmostEqual(by_pair[(n, k)].information_gain, want, delta=1e-13)
        self.assertEqual((search.best.readings, search.best.calibrations), (3, 1))
        self.assertAlmostEqual(
            search.best.information_gain, 0.5 * math.log(35 / 11), delta=1e-13
        )
        self.assertEqual(len(search.scored), 10)
        self.assertEqual(search.rejected, 10)
        self.assertEqual(search.ties, (search.best,))
        # two allocations tie exactly in value at 7/12 (3, 0) and (2, 2)
        self.assertAlmostEqual(
            by_pair[(3, 0)].information_gain,
            by_pair[(2, 2)].information_gain,
            delta=1e-13,
        )

    def test_agrees_with_the_design_search(self) -> None:
        """Same scores, best, ties and rejected count as the closed-form search."""
        cases = (
            (4, 1, 1, 1e-9),
            (9, 1, 1, 1e-9),
            (9, 2, 1, 1e-9),
            (4, 1, 1, 0.05),
            (7.5, 1.5, 1, 1e-9),
        )
        for budget, cr, cc, tie in cases:
            mine = search_source_allocation(
                budget, cr, cc, self.factory, tie_tolerance=tie
            )
            ref = search_calibration_allocation(
                budget,
                cr,
                cc,
                prior_variance=1.0,
                offset_variance=0.25,
                noise_variance=1.0,
                calibration_variance=0.25,
                tie_tolerance=tie,
            )
            self.assertEqual(len(mine.scored), len(ref.scored))
            ref_by = {(s.readings, s.calibrations): s for s in ref.scored}
            for s in mine.scored:
                other = ref_by[(s.readings, s.calibrations)]
                self.assertAlmostEqual(
                    s.information_gain, other.information_gain, delta=1e-12
                )
                self.assertEqual(s.cost, other.cost)
            self.assertEqual(
                (mine.best.readings, mine.best.calibrations),
                (ref.best.readings, ref.best.calibrations),
            )
            self.assertEqual(mine.rejected, ref.rejected)
            self.assertEqual(
                {(s.readings, s.calibrations) for s in mine.ties},
                {(s.readings, s.calibrations) for s in ref.ties},
            )

    def test_ties_are_reported_and_resolved_by_cost_then_fewer_calibrations(
        self,
    ) -> None:
        """With a wide tolerance (3, 1) and (4, 0) tie; fewer calibrations wins."""
        search = search_source_allocation(4, 1, 1, self.factory, tie_tolerance=0.05)
        self.assertEqual(
            {(s.readings, s.calibrations) for s in search.ties}, {(3, 1), (4, 0)}
        )
        self.assertEqual((search.best.readings, search.best.calibrations), (4, 0))

    def test_infeasible_and_invalid_budgets_are_refused(self) -> None:
        """No reading fits, or an argument is out of range."""
        with self.assertRaises(ValueError):
            search_source_allocation(0.5, 1, 1, self.factory)
        for args in ((0, 1, 1), (4, 0, 1), (4, 1, -1)):
            with self.assertRaises(ValueError):
                search_source_allocation(*args, self.factory)
        with self.assertRaises(ValueError):
            search_source_allocation(4, 1, 1, self.factory, tie_tolerance=-1.0)
        with self.assertRaises(ValueError):
            search_source_allocation(4, 1, 1, self.factory, max_calibrations=-1)
        capped = search_source_allocation(4, 1, 1, self.factory, max_calibrations=0)
        self.assertEqual({s.calibrations for s in capped.scored}, {0})

    def test_af_03_calibration_alone_has_no_information(self) -> None:
        """Calibration readings with a zero design column give a zero gain."""
        sources = (
            MeasurementSource("offset", 0.5, scope=SourceScope.CAMPAIGN),
            MeasurementSource("noise", 0.5, scope=SourceScope.OBSERVATION),
        )
        obs = tuple(
            SourceObservation(f"c{i}", {"offset": 1.0, "noise": 1.0}) for i in range(3)
        )
        model = LinearSourceModel(
            SourceGraph(sources, obs),
            ((0.0,),) * 3,
            prior_mean=(0.0,),
            prior_covariance=((1.0,),),
        )
        self.assertEqual(
            model.expected_information_gain().expected_information_gain, 0.0
        )

    def test_af_03_calibration_is_not_submodular(self) -> None:
        """A calibration reading adds nothing alone and something after a reading."""
        alone = self.factory(1, 0).expected_information_gain().expected_information_gain
        both = self.factory(1, 1).expected_information_gain().expected_information_gain
        self.assertGreater(both - alone, 1e-3)

    def test_model_factory_refusals(self) -> None:
        """Counts and uncertainties out of range are refused."""
        for args in ((0, 0), (1, -1), (True, 0), (1.5, 0)):
            with self.assertRaises(ValueError):
                shared_offset_model(
                    *args,
                    prior_variance=1.0,
                    offset_uncertainty=0.5,  # type: ignore[arg-type]
                    noise_uncertainty=1.0,
                    calibration_uncertainty=0.5,
                )
        with self.assertRaises(ValueError):
            shared_offset_model(
                1,
                0,
                prior_variance=1.0,
                offset_uncertainty=0.0,
                noise_uncertainty=1.0,
                calibration_uncertainty=0.5,
            )


class RefusalTests(unittest.TestCase):
    """Matching by identifier, singular covariance and data types."""

    def setUp(self) -> None:
        """Build the AF-05 model."""
        self.model = af05_model()

    def test_shuffled_ids_are_refused_not_reordered(self) -> None:
        """The same IDs in another order raise instead of being sorted."""
        shuffled = SourceData(("o2", "o1"), (2.0, 1.0))
        for call in (
            lambda: self.model.log_likelihood(shuffled, (0.0, 0.0)),
            lambda: self.model.posterior(shuffled),
            lambda: self.model.map_estimate(shuffled),
        ):
            with self.assertRaisesRegex(ValueError, "order"):
                call()

    def test_mismatched_ids_are_refused(self) -> None:
        """Different, missing or extra IDs raise."""
        for ids in (("o1", "x"), ("o1",), ("o1", "o2", "o3")):
            data = SourceData(ids, (1.0,) * len(ids))
            with self.assertRaisesRegex(ValueError, "IDs|match"):
                self.model.posterior(data)
        with self.assertRaises(TypeError):
            self.model.posterior((1.0, 2.0))  # type: ignore[arg-type]

    def test_zero_independent_variance_is_refused_without_a_dense_fallback(
        self,
    ) -> None:
        """A reading with only a shared error is refused at construction."""
        sources = (
            MeasurementSource("ref", 1.0, scope=SourceScope.CAMPAIGN),
            MeasurementSource("noise", 1.0, scope=SourceScope.OBSERVATION),
        )
        obs = (
            SourceObservation("a", {"ref": 1.0, "noise": 1.0}),
            SourceObservation("b", {"ref": 1.0}),
        )
        graph = SourceGraph(sources, obs)
        with mock.patch.object(
            LowRankPlusDiagonalCovariance,
            "to_dense",
            side_effect=AssertionError("dense path used"),
        ):
            with self.assertRaisesRegex(ValueError, "singular"):
                LinearSourceModel(
                    graph,
                    ((1.0,), (1.0,)),
                    prior_mean=(0.0,),
                    prior_covariance=((1.0,),),
                )
            cov = source_graph_covariance(graph)
            with self.assertRaisesRegex(ValueError, "singular"):
                LinearSourceModel(
                    cov,
                    ((1.0,), (1.0,)),
                    prior_mean=(0.0,),
                    prior_covariance=((1.0,),),
                )

    def test_data_that_are_not_finite_real_numbers_are_refused(self) -> None:
        """NaN, infinity, complex numbers, text, booleans and None."""
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                SourceData(("o1", "o2"), (1.0, bad))
        for bad in (1 + 2j, "1.0", True, None, b"1"):
            with self.assertRaises(TypeError):
                SourceData(("o1", "o2"), (1.0, bad))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            SourceData(("o1", "o1"), (1.0, 2.0))
        with self.assertRaises(ValueError):
            SourceData(("o1",), (1.0, 2.0))
        with self.assertRaises(TypeError):
            self.model.log_likelihood(AF05_DATA, (0.0, 1j))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            self.model.log_likelihood(AF05_DATA, (0.0, math.nan))
        with self.assertRaises(ValueError):
            self.model.log_likelihood(AF05_DATA, (0.0,))

    def test_integers_are_accepted_and_from_mapping_keeps_order(self) -> None:
        """Python ints are real numbers; the mapping order is kept."""
        data = SourceData.from_mapping({"o1": 1, "o2": 2})
        self.assertEqual(data.values, (1.0, 2.0))
        self.assertEqual(data.observation_ids, ("o1", "o2"))

    def test_model_construction_refusals(self) -> None:
        """Wrong shapes, bad priors and rectangular sources are refused."""
        graph = af05_graph()
        eye = ((1.0, 0.0), (0.0, 1.0))
        for design, prior_mean, prior_cov in (
            (((1.0, 0.0),), (0.0, 0.0), eye),
            (((1.0, 0.0), (1.0,)), (0.0, 0.0), eye),
            (((1.0, 0.0),) * 2, (0.0, 0.0), ((1.0, 0.0), (0.0, 1.0), (0.0, 0.0))),
            (((1.0, 0.0),) * 2, (0.0, 0.0), ((1.0, 0.5), (0.0, 1.0))),
            (((1.0, 0.0),) * 2, (0.0, 0.0), ((1.0, 2.0), (2.0, 1.0))),
            (((1.0, 0.0),) * 2, (0.0, 0.0), ((0.0, 0.0), (0.0, 0.0))),
            (((1.0, 0.0),) * 2, (), ()),
        ):
            with self.assertRaises(ValueError):
                LinearSourceModel(
                    graph, design, prior_mean=prior_mean, prior_covariance=prior_cov
                )
        with self.assertRaises(TypeError):
            LinearSourceModel(
                ((1.0,),),
                ((1.0,),),
                prior_mean=(0.0,),
                prior_covariance=((1.0,),),  # type: ignore[arg-type]
            )
        with self.assertRaises(TypeError):
            LinearSourceModel(
                graph,
                ((1.0, 0.0), (1.0, 1j)),  # type: ignore[arg-type]
                prior_mean=(0.0, 0.0),
                prior_covariance=eye,
            )
        rect = SourceGraph(
            (
                MeasurementSource(
                    "noise",
                    1.0,
                    scope=SourceScope.OBSERVATION,
                    law=SourceLaw.RECTANGULAR,
                ),
            ),
            (SourceObservation("o", {"noise": 1.0}),),
        )
        with self.assertRaisesRegex(ValueError, "not normal"):
            LinearSourceModel(
                rect, ((1.0,),), prior_mean=(0.0,), prior_covariance=((1.0,),)
            )
        accepted = LinearSourceModel(
            rect,
            ((1.0,),),
            prior_mean=(0.0,),
            prior_covariance=((1.0,),),
            allow_non_normal=True,
        )
        self.assertEqual(accepted.observation_ids, ("o",))


class SmallIndependentVarianceTests(unittest.TestCase):
    """A tiny positive independent variance ruins the Woodbury solve (refused)."""

    @staticmethod
    def exact(d0: float):
        """Return exact posterior mean and EIG for D = (d0, 1, 1), F = 1, H = 1.

        References:
            [EQ-MEAS-SRC-025]. No mathematical equation is evaluated.

        """
        r = [[Fraction(d0) + 1, 1, 1], [1, 2, 1], [1, 1, 2]]
        ri = f_inverse(r)
        h = [[Fraction(1)]] * 3
        fisher = f_mul(f_t(h), f_mul(ri, h))[0][0]
        g = f_vec(f_t(h), f_vec(ri, [Fraction(1), Fraction(2), Fraction(1, 2)]))[0]
        q = 1 + fisher
        return g / q, 0.5 * math.log(float(q))

    def build(self, d0: float) -> LinearSourceModel:
        """Return the model with the independent variance ``d0`` on reading a.

        References:
            [EQ-MEAS-SRC-024]. No mathematical equation is evaluated.

        """
        cov = SourceGraphCovariance(
            ("a", "b", "c"), (d0, 1.0, 1.0), ((1.0,), (1.0,), (1.0,)), (1.0,)
        )
        return LinearSourceModel(
            cov, ((1.0,),) * 3, prior_mean=(0.0,), prior_covariance=((1.0,),)
        )

    def test_exact_answers_of_the_case(self) -> None:
        """With d0 = 1e-16 the exact mean is 0.5 and the EIG 0.5 ln 2."""
        mean, eig = self.exact(1e-16)
        self.assertAlmostEqual(float(mean), 0.5, delta=1e-12)
        self.assertAlmostEqual(eig, 0.5 * math.log(2.0), delta=1e-12)

    def test_tiny_independent_variances_are_refused(self) -> None:
        """d0 = 1e-16 and 1e-14 would give silently wrong results: refused."""
        for d0 in (1e-16, 1e-14, 1e-10):
            with self.assertRaisesRegex(ValueError, "independent variance"):
                self.build(d0)

    def test_small_but_accepted_variance_is_accurate(self) -> None:
        """d0 = 1e-6 (ratio 5e-7) is accepted and within 1e-8 of the exact answer."""
        mean, eig = self.exact(1e-6)
        model = self.build(1e-6)
        data = SourceData(("a", "b", "c"), (1.0, 2.0, 0.5))
        self.assertAlmostEqual(model.posterior(data).mean[0], float(mean), delta=1e-8)
        self.assertAlmostEqual(
            model.expected_information_gain().expected_information_gain, eig, delta=1e-8
        )

    def test_refinement_keeps_the_posterior_mean_exact_near_the_threshold(self) -> None:
        """d0 = 1.5e-8 (ratio 1.5e-8): mean within 1e-13 of Fractions.

        Without the refinement step of the solves the same input has a mean
        error of 1e-9 (measured when the step was added).
        """
        d = (1.5e-8, 1.0, 1.0)
        design = ((1.0, 1.0, 0.0), (1.0, 0.0, 1.0), (1.0, 1.0, 1.0))
        y = (1.0, 2.0, 0.5)
        r = [
            [Fraction(d[i]) if i == j else Fraction(0) for j in range(3)]
            for i in range(3)
        ]
        r = [[r[i][j] + 1 for j in range(3)] for i in range(3)]
        ri = f_inverse(r)
        h = [[Fraction(x) for x in row] for row in design]
        q = [
            [Fraction(a == b) + v for b, v in enumerate(row)]
            for a, row in enumerate(f_mul(f_t(h), f_mul(ri, h)))
        ]
        mean = f_vec(f_inverse(q), f_vec(f_t(h), f_vec(ri, [Fraction(v) for v in y])))
        cov = SourceGraphCovariance(
            ("a", "b", "c"), d, ((1.0,), (1.0,), (1.0,)), (1.0,)
        )
        model = LinearSourceModel(
            cov,
            design,
            prior_mean=(0.0,) * 3,
            prior_covariance=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        )
        got = model.posterior(SourceData(("a", "b", "c"), y)).mean
        for g, m in zip(got, mean, strict=True):
            self.assertLess(abs(float((Fraction(g) - m) / m)), 1e-13)


class AllocationBoundaryTests(unittest.TestCase):
    """Budgets that are not exact multiples of the costs (design defect fixed)."""

    VARIANCES = {
        "prior_variance": 1.0,
        "offset_variance": 0.25,
        "noise_variance": 1.0,
        "calibration_variance": 0.25,
    }

    def test_design_search_keeps_the_allocation_at_the_boundary(self) -> None:
        """Budget 0.3, costs 0.1: 3 * 0.1 passes the cost test, so (3, 0) is scored."""
        ref = search_calibration_allocation(0.3, 0.1, 0.1, **self.VARIANCES)
        self.assertEqual((ref.best.readings, ref.best.calibrations), (3, 0))
        self.assertEqual((len(ref.scored), ref.rejected), (6, 6))

    def test_range_reaches_the_last_count_that_the_product_test_accepts(self) -> None:
        """Budget 4.299999999995699, cost 0.1: 43 * 0.1 passes, so (43, 0) is scored."""
        budget = 4.299999999995699
        self.assertLessEqual(43 * 0.1, budget * (1.0 + 1e-12))
        ref = search_calibration_allocation(
            budget, 0.1, 0.1, max_calibrations=0, **self.VARIANCES
        )
        mine = search_source_allocation(
            budget, 0.1, 0.1, AllocationTests.factory, max_calibrations=0
        )
        for result in (ref, mine):
            self.assertIn(43, {s.readings for s in result.scored})
            self.assertEqual(result.best.readings, 43)

    def test_agreement_over_random_non_multiple_budgets(self) -> None:
        """200 seeded cases: same scored set, best, ties and rejected count."""
        models: dict[tuple[int, int], LinearSourceModel] = {}

        def factory(n: int, k: int) -> LinearSourceModel:
            """Return the cached AF-03 model of an allocation.

            References:
                [EQ-MEAS-SRC-028]. No mathematical equation is evaluated.

            """
            if (n, k) not in models:
                models[(n, k)] = AllocationTests.factory(n, k)
            return models[(n, k)]

        rng = random.Random(20261204)
        for _ in range(200):
            cr = round(rng.uniform(0.2, 1.0), 2)
            cc = round(rng.uniform(0.1, 1.0), 2)
            budget = round(rng.uniform(max(cr, 0.3), 3.0), 2)
            tie = rng.choice((1e-9, 1e-3, 0.05))
            mine = search_source_allocation(budget, cr, cc, factory, tie_tolerance=tie)
            ref = search_calibration_allocation(
                budget, cr, cc, tie_tolerance=tie, **self.VARIANCES
            )
            key = (budget, cr, cc, tie)
            self.assertEqual(
                {(s.readings, s.calibrations) for s in mine.scored},
                {(s.readings, s.calibrations) for s in ref.scored},
                key,
            )
            self.assertEqual(
                (mine.best.readings, mine.best.calibrations),
                (ref.best.readings, ref.best.calibrations),
                key,
            )
            self.assertEqual(mine.rejected, ref.rejected, key)
            self.assertEqual(
                {(s.readings, s.calibrations) for s in mine.ties},
                {(s.readings, s.calibrations) for s in ref.ties},
                key,
            )


class RewriteOrderTests(unittest.TestCase):
    """Two observation-scope sources on one reading: accumulation order."""

    def test_diagonal_accumulates_in_the_old_order(self) -> None:
        """The diagonal equals the sum in first-use order, bit for bit."""
        sources = (
            MeasurementSource("n1", 0.1, scope=SourceScope.OBSERVATION),
            MeasurementSource("n2", 1e7, scope=SourceScope.OBSERVATION),
            MeasurementSource("n3", 0.3, scope=SourceScope.OBSERVATION),
            MeasurementSource("s", 0.5, scope=SourceScope.CAMPAIGN),
        )
        # the readings list their sources in the orders n2, n1, n3 and n1, n3,
        # n2; floating point addition of 0.09, 1e14 and 0.01 depends on that order
        obs = (
            SourceObservation("a", {"n2": 1.0, "n1": 1.0, "n3": 1.0, "s": 1.0}),
            SourceObservation("b", {"n1": 1.0, "n3": 1.0, "n2": 1.0, "s": 1.0}),
        )
        graph = SourceGraph(sources, obs)
        by_id = {s.source_id: s for s in graph.sources}
        instances, a = graph.design_matrix()
        want = [0.0, 0.0]
        for j, key in enumerate(instances):
            sid, scope, _ = key.split("|", 2)
            if scope == "observation":
                for i in range(2):
                    want[i] += by_id[sid].standard_uncertainty ** 2 * a[i][j] ** 2
        got = source_graph_covariance(graph).independent_variances
        self.assertEqual(got, tuple(want))
        self.assertNotEqual(want[0], want[1])


def large_graph(n: int) -> SourceGraph:
    """Return ``n`` readings with three shared sources and independent noise.

    References:
        [EQ-MEAS-SRC-001]. No mathematical equation is evaluated.

    """
    sources = (
        MeasurementSource("offset", 0.5, scope=SourceScope.CAMPAIGN),
        MeasurementSource("drift", 0.3, scope=SourceScope.SESSION),
        MeasurementSource("reference", 0.2, scope=SourceScope.REFERENCE),
        MeasurementSource("noise", 1.0, scope=SourceScope.OBSERVATION),
    )
    obs = tuple(
        SourceObservation(
            f"o{i}",
            {"offset": 1.0, "drift": 1.0, "reference": 1.0, "noise": 1.0},
            {"session": f"s{i % 2}", "reference": f"r{i % 3}"},
        )
        for i in range(n)
    )
    return SourceGraph(sources, obs)


def peak_bytes(n: int) -> tuple[int, float]:
    """Return the tracemalloc peak and the seconds of model, posterior, MAP.

    References:
        [EQ-MEAS-SRC-027]. No mathematical equation is evaluated.

    """
    graph = large_graph(n)
    rng = random.Random(1)
    design = tuple((1.0, (i % 7) / 7.0) for i in range(n))
    data = SourceData(
        graph.observation_ids, tuple(2.0 + rng.gauss(0, 1) for _ in range(n))
    )
    tracemalloc.start()
    started = time.perf_counter()
    try:
        model = LinearSourceModel(
            graph,
            design,
            prior_mean=(0.0, 0.0),
            prior_covariance=((1.0, 0.0), (0.0, 1.0)),
        )
        model.posterior(data)
        model.map_estimate(data)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak, time.perf_counter() - started


class ScaleTests(unittest.TestCase):
    """2000 readings with 3 shared sources: no n x n object, a few seconds."""

    def test_no_dense_path_memory_and_time(self) -> None:
        """Peak memory is below 10% of an n x n list of floats and grows linearly.

        A dense covariance as a list of lists takes at least 8 n^2 bytes
        (32 MB at n = 2000); the structured route keeps tuples of length
        n * (rank + parameters) and its peak was 1.8 MB (5.7%) when this
        bound was set. A quadratic route would multiply the peak by 4 when n
        doubles; the bound on the ratio is 3.
        """
        n = 2000
        peak, seconds = peak_bytes(n)
        self.assertLess(peak, 0.10 * 8 * n * n)
        # Wall time is reported by the notes (1.8 s measured); the bound only
        # catches a dense route (minutes) on a slow runner.
        self.assertLess(seconds, 60.0)
        half, _ = peak_bytes(n // 2)
        self.assertLess(peak / half, 3.0)

    def test_structured_model_matches_the_dense_likelihood(self) -> None:
        """At n = 60 the dense SourceLikelihood gives the same value and score."""
        n = 60
        graph = large_graph(n)
        rng = random.Random(2)
        design = tuple((1.0, (i % 7) / 7.0) for i in range(n))
        values = tuple(2.0 + rng.gauss(0, 1) for _ in range(n))
        mean_model = Transformation(
            "lin60",
            1,
            lambda t: tuple(r[0] * t[0] + r[1] * t[1] for r in design),
            lambda t: design,
            input_dim=2,
            output_dim=n,
        )
        dense = SourceLikelihood(graph, mean_model)
        model = LinearSourceModel(
            graph,
            design,
            prior_mean=(0.0, 0.0),
            prior_covariance=((1.0, 0.0), (0.0, 1.0)),
        )
        data = SourceData(graph.observation_ids, values)
        theta = (1.5, -0.2)
        want = dense.log_likelihood(theta, values)
        self.assertAlmostEqual(
            model.log_likelihood(data, theta) / want, 1.0, delta=1e-12
        )
        close(self, model.score(data, theta), dense.gradient(theta, values), rel=1e-11)
        fisher = dense.information(theta)
        close(
            self,
            [v for r in model.fisher_information() for v in r],
            [v for r in fisher for v in r],
            rel=1e-11,
        )


if __name__ == "__main__":
    unittest.main()
