"""Tests for the parameter-dependent covariance design side and the source wrapper.

No roadmap fixture states a number for these objects; every expected value is
recomputed from a definition by a route that does not share code with the
implementation: closed forms of independent readings, the negative Hessian of
the expected log-likelihood by Richardson-extrapolated central differences, a
dense Gauss-Jordan elimination for the normal density, central differences of
the log-density for the score, hashlib for the digests, and seeded simulation
within a few Monte Carlo standard errors for the score. Analytic values are
compared at relative 1e-12.

References:
    [REF-KAIPIO-SOMERSALO-2007], [REF-JCGM-100-2008], [REF-PUKELSHEIM-2006].

"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import random
import unittest

from uncertis.inverse import DifferentiableForward
from uncertis.measurement.design import (
    ParameterGaussianModel,
    fixed_covariance_model,
    gaussian_fisher_information,
    rank_designs,
)
from uncertis.uq import (
    MeasurementSource,
    SourceGraph,
    SourceLikelihood,
    SourceObservation,
    SourceScope,
    Transformation,
    default_transformations,
)
from uncertis.workflow import (
    SourceInverseRun,
    source_inverse_problem,
)

TIMES = (0.5, 1.0, 1.5, 2.0)


def dense_solve_det(a: list[list[float]], b: list[float]) -> tuple[list[float], float]:
    """Solve ``a x = b`` and return ``ln |det a|`` by Gauss-Jordan elimination.

    Args:
        a: Square matrix.
        b: Right-hand side.

    Returns:
        The solution and the log of the absolute determinant.

    References:
        [REF-KAIPIO-SOMERSALO-2007]. Textbook elimination, independent of
        the library factorisation.

    """
    n = len(a)
    m = [list(row) + [b[i]] for i, row in enumerate(a)]
    logdet = 0.0
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[piv] = m[piv], m[col]
        p = m[col][col]
        logdet += math.log(abs(p))
        m[col] = [v / p for v in m[col]]
        for r in range(n):
            if r != col:
                f = m[r][col]
                m[r] = [x - f * y for x, y in zip(m[r], m[col], strict=True)]
    return [m[i][n] for i in range(n)], logdet


def dense_logpdf(y: list[float], mean: list[float], cov: list[list[float]]) -> float:
    """Return the log-density of ``N(mean, cov)`` at ``y``.

    Args:
        y: Point.
        mean: Mean.
        cov: Covariance.

    Returns:
        ``-n/2 ln 2 pi - 1/2 ln det cov - 1/2 r' cov^-1 r``.

    References:
        [REF-KAIPIO-SOMERSALO-2007]. Textbook density.

    """
    r = [a - b for a, b in zip(y, mean, strict=True)]
    x, logdet = dense_solve_det(cov, r)
    quad = sum(a * b for a, b in zip(r, x, strict=True))
    return -0.5 * (len(y) * math.log(2.0 * math.pi) + logdet + quad)


def dense_trace_inv_product(
    sigma: list[list[float]], other: list[list[float]]
) -> float:
    """Return ``tr(sigma^-1 other)`` by solving one column at a time.

    Args:
        sigma: Square matrix.
        other: Square matrix of the same size.

    Returns:
        The trace.

    References:
        [REF-KAIPIO-SOMERSALO-2007]. Textbook linear algebra.

    """
    n = len(sigma)
    total = 0.0
    for j in range(n):
        col = [other[i][j] for i in range(n)]
        x, _ = dense_solve_det(sigma, col)
        total += x[j]
    return total


def add_scaled(
    base: list[list[float]], other: list[list[float]], scale: float
) -> list[list[float]]:
    """Return ``base + scale * other`` entrywise.

    Args:
        base: Matrix.
        other: Matrix of the same shape.
        scale: Factor.

    Returns:
        The sum.

    References:
        No mathematical equation is evaluated.

    """
    return [
        [a + scale * b for a, b in zip(r, s, strict=True)]
        for r, s in zip(base, other, strict=True)
    ]


def rel_close(
    test: unittest.TestCase, a: float, b: float, rel: float, scale: float | None = None
) -> None:
    """Assert ``|a - b| <= rel * scale`` with ``scale`` defaulting to ``|b|``.

    Args:
        test: The test case.
        a: Computed value.
        b: Expected value.
        rel: Relative tolerance.
        scale: Reference magnitude.

    References:
        No mathematical equation is evaluated.

    """
    ref = abs(b) if scale is None else scale
    test.assertLessEqual(abs(a - b), rel * ref, msg=f"{a!r} vs {b!r}")


# ---------------------------------------------------------------------------
# a model with a mean and a covariance that both depend on theta
# ---------------------------------------------------------------------------

KERNEL = [
    [math.exp(-abs(s - t) / 1.5) for t in TIMES] for s in TIMES
]  # exponential correlation, length scale 1.5


def mean_ab(theta: tuple[float, ...]) -> tuple[float, ...]:
    """Return ``a exp(-b t)`` at the four times.

    Args:
        theta: ``(a, b, s)``.

    Returns:
        The mean vector.

    References:
        No mathematical equation is evaluated.

    """
    a, b, _ = theta
    return tuple(a * math.exp(-b * t) for t in TIMES)


def cov_ab(theta: tuple[float, ...]) -> list[list[float]]:
    """Return ``s^2 K + (0.02 + 0.05 b^2) I``.

    Args:
        theta: ``(a, b, s)``.

    Returns:
        The covariance, which depends on ``b`` and ``s``.

    References:
        No mathematical equation is evaluated.

    """
    _, b, s = theta
    nug = 0.02 + 0.05 * b * b
    return [
        [s * s * KERNEL[i][j] + (nug if i == j else 0.0) for j in range(4)]
        for i in range(4)
    ]


def jac_ab(theta: tuple[float, ...]) -> list[list[float]]:
    """Return the exact Jacobian of :func:`mean_ab`.

    Args:
        theta: ``(a, b, s)``.

    Returns:
        Four rows of length three.

    References:
        Calculus.

    """
    a, b, _ = theta
    return [[math.exp(-b * t), -a * t * math.exp(-b * t), 0.0] for t in TIMES]


def dcov_ab(theta: tuple[float, ...]) -> list[list[list[float]]]:
    """Return the exact derivatives of :func:`cov_ab` in ``a``, ``b``, ``s``.

    Args:
        theta: ``(a, b, s)``.

    Returns:
        Three 4 by 4 matrices.

    References:
        Calculus.

    """
    _, b, s = theta
    zero = [[0.0] * 4 for _ in range(4)]
    d_b = [[0.1 * b if i == j else 0.0 for j in range(4)] for i in range(4)]
    d_s = [[2.0 * s * KERNEL[i][j] for j in range(4)] for i in range(4)]
    return [zero, d_b, d_s]


def make_model(exact: bool) -> ParameterGaussianModel:
    """Return the model with exact derivatives or with central differences.

    Args:
        exact: Whether to pass the exact derivatives.

    Returns:
        The model.

    References:
        No mathematical equation is evaluated.

    """
    if exact:
        return ParameterGaussianModel(
            mean_ab,
            cov_ab,
            3,
            mean_jacobian=jac_ab,
            covariance_derivatives=dcov_ab,
        )
    return ParameterGaussianModel(mean_ab, cov_ab, 3)


THETA0 = (2.0, 0.7, 0.4)


def expected_loglik(theta: tuple[float, ...]) -> float:
    """Return ``E_{theta0} log L(theta)`` in closed form.

    ``-n/2 ln 2 pi - 1/2 ln det S - 1/2 [tr(S^-1 S0) + d' S^-1 d]`` with
    ``S = R(theta)``, ``S0 = R(theta0)`` and ``d = mu0 - mu(theta)``.

    Args:
        theta: Parameter at which the model is evaluated.

    Returns:
        The expectation under the data law at ``THETA0``.

    References:
        [REF-KAIPIO-SOMERSALO-2007]. Expectation of a quadratic form.

    """
    s = cov_ab(theta)
    s0 = cov_ab(THETA0)
    d = [a - b for a, b in zip(mean_ab(THETA0), mean_ab(theta), strict=True)]
    x, logdet = dense_solve_det(s, d)
    quad = sum(a * b for a, b in zip(d, x, strict=True))
    return -0.5 * (
        4 * math.log(2.0 * math.pi) + logdet + dense_trace_inv_product(s, s0) + quad
    )


def richardson_hessian(f, x: tuple[float, ...], h0: float) -> list[list[float]]:
    """Return the Hessian of ``f`` at ``x`` by Richardson-extrapolated differences.

    Args:
        f: Scalar function of a tuple.
        x: Point.
        h0: Base step.

    Returns:
        ``p`` by ``p`` matrix, error of order ``h0^4``.

    References:
        Numerical differentiation (textbook), independent of the library.

    """
    p = len(x)

    def second(i: int, j: int, h: float) -> float:
        """Return the central second difference in coordinates ``i``, ``j``.

        Args:
            i: First coordinate.
            j: Second coordinate.
            h: Step.

        Returns:
            The difference quotient.

        References:
            Numerical differentiation (textbook).

        """

        def at(si: int, sj: int) -> float:
            """Evaluate ``f`` at ``x`` shifted by ``si h`` and ``sj h``.

            Args:
                si: Sign in coordinate ``i``.
                sj: Sign in coordinate ``j``.

            Returns:
                The value.

            References:
                No mathematical equation is evaluated.

            """
            y = list(x)
            y[i] += si * h
            y[j] += sj * h
            return f(tuple(y))

        if i == j:
            return (at(1, 0) - 2.0 * f(x) + at(-1, 0)) / (h * h)
        return (at(1, 1) - at(1, -1) - at(-1, 1) + at(-1, -1)) / (4.0 * h * h)

    out = [[0.0] * p for _ in range(p)]
    for i in range(p):
        for j in range(p):
            d1 = second(i, j, h0)
            d2 = second(i, j, h0 / 2.0)
            out[i][j] = (4.0 * d2 - d1) / 3.0
    return out


def sym_max(matrix) -> float:
    """Return the largest absolute entry of a matrix.

    Args:
        matrix: Rows.

    Returns:
        ``max |a_ij|``.

    References:
        No mathematical equation is evaluated.

    """
    return max(abs(v) for row in matrix for v in row)


class ParameterDependentInformationTests(unittest.TestCase):
    """Fisher information of a Gaussian model with parameter-dependent covariance."""

    def test_iid_normal_closed_forms(self) -> None:
        """Independent equal readings have diagonal information in closed form."""
        n = 5
        mu, s2 = 1.3, 0.8
        ident = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

        def cov_var(th: tuple[float, ...]) -> list[list[float]]:
            """Return ``s2 I`` for ``theta = (mu, s2)``.

            Args:
                th: Parameters.

            Returns:
                The covariance.

            References:
                No mathematical equation is evaluated.

            """
            return [[th[1] * v for v in row] for row in ident]

        def cov_sd(th: tuple[float, ...]) -> list[list[float]]:
            """Return ``s^2 I`` for ``theta = (mu, s)``.

            Args:
                th: Parameters.

            Returns:
                The covariance.

            References:
                No mathematical equation is evaluated.

            """
            return [[th[1] ** 2 * v for v in row] for row in ident]

        def ones(th: tuple[float, ...]) -> list[list[float]]:
            """Return the mean Jacobian ``(1, 0)`` per reading.

            Args:
                th: Parameters.

            Returns:
                ``n`` rows.

            References:
                No mathematical equation is evaluated.

            """
            return [[1.0, 0.0] for _ in range(n)]

        def d_var(th: tuple[float, ...]) -> list[list[list[float]]]:
            """Return the derivatives of ``s2 I``.

            Args:
                th: Parameters.

            Returns:
                Zero and ``I``.

            References:
                No mathematical equation is evaluated.

            """
            zero = [[0.0] * n for _ in range(n)]
            return [zero, ident]

        def d_sd(th: tuple[float, ...]) -> list[list[list[float]]]:
            """Return the derivatives of ``s^2 I``.

            Args:
                th: Parameters.

            Returns:
                Zero and ``2 s I``.

            References:
                No mathematical equation is evaluated.

            """
            zero = [[0.0] * n for _ in range(n)]
            return [zero, [[2.0 * th[1] * v for v in row] for row in ident]]

        def mean(th: tuple[float, ...]) -> tuple[float, ...]:
            """Return the constant mean.

            Args:
                th: Parameters.

            Returns:
                ``mu`` repeated.

            References:
                No mathematical equation is evaluated.

            """
            return (th[0],) * n

        var_model = ParameterGaussianModel(
            mean, cov_var, 2, mean_jacobian=ones, covariance_derivatives=d_var
        )
        info = var_model.information((mu, s2))
        rel_close(self, info[0][0], n / s2, 1e-12)
        rel_close(self, info[1][1], n / (2.0 * s2**2), 1e-12)
        self.assertEqual(info[0][1], 0.0)
        sd = math.sqrt(s2)
        sd_model = ParameterGaussianModel(
            mean, cov_sd, 2, mean_jacobian=ones, covariance_derivatives=d_sd
        )
        info = sd_model.information((mu, sd))
        rel_close(self, info[0][0], n / s2, 1e-12)
        rel_close(self, info[1][1], 2.0 * n / s2, 1e-12)
        # central differences only: accurate to about the step squared
        fd_model = ParameterGaussianModel(mean, cov_sd, 2)
        info = fd_model.information((mu, sd))
        rel_close(self, info[0][0], n / s2, 1e-7)
        rel_close(self, info[1][1], 2.0 * n / s2, 1e-7)

    def test_scalar_relative_noise_example(self) -> None:
        """For z ~ N(theta, c theta^2) the two terms are 1/(c theta^2) and 2/theta^2."""
        theta, c = 2.0, 0.25
        model = ParameterGaussianModel(
            lambda th: (th[0],),
            lambda th: [[c * th[0] ** 2]],
            1,
            mean_jacobian=lambda th: [[1.0]],
            covariance_derivatives=lambda th: [[[2.0 * c * th[0]]]],
        )
        parts = model.fisher((theta,))
        rel_close(self, parts.mean_term[0][0], 1.0 / (c * theta**2), 1e-12)
        rel_close(self, parts.variance_term[0][0], 2.0 / theta**2, 1e-12)
        rel_close(self, parts.total[0][0], 1.0 + 0.5, 1e-12)

    def test_information_equals_negative_hessian_of_expected_loglik(self) -> None:
        """I(theta0) is the negative Hessian of the expected log-likelihood."""
        hess = richardson_hessian(expected_loglik, THETA0, 5e-3)
        neg = [[-v for v in row] for row in hess]
        scale = sym_max(neg)
        for exact in (True, False):
            info = make_model(exact).information(THETA0)
            for i in range(3):
                for j in range(3):
                    self.assertLessEqual(
                        abs(info[i][j] - neg[i][j]),
                        2e-7 * scale,
                        msg=f"exact={exact} entry {i},{j}",
                    )
        # the covariance term is not negligible for this model
        parts = make_model(True).fisher(THETA0)
        self.assertGreater(abs(parts.variance_term[2][2]), 1.0)
        self.assertGreater(abs(parts.variance_term[1][1]), 1e-3)

    def test_exact_and_finite_difference_information_agree(self) -> None:
        """Central differences of mu and R reproduce the exact derivatives."""
        exact = make_model(True).information(THETA0)
        approx = make_model(False).information(THETA0)
        scale = sym_max(exact)
        for i in range(3):
            for j in range(3):
                self.assertLessEqual(abs(exact[i][j] - approx[i][j]), 1e-7 * scale)

    def test_log_likelihood_equals_dense_density(self) -> None:
        """The model log-likelihood is the dense normal density at 1e-12."""
        y = [1.3, 0.9, 0.7, 0.5]
        model = make_model(True)
        for th in (THETA0, (1.5, 0.4, 0.9)):
            rel_close(
                self,
                model.log_likelihood(th, y),
                dense_logpdf(y, list(mean_ab(th)), cov_ab(th)),
                1e-12,
            )

    def test_score_equals_central_differences_of_log_likelihood(self) -> None:
        """The derived score equals central differences of the dense log-density."""
        y = [1.3, 0.9, 0.7, 0.5]
        model = make_model(True)

        def loglik(th: tuple[float, ...]) -> float:
            """Return the dense log-density at ``th``.

            Args:
                th: Parameters.

            Returns:
                The value.

            References:
                [REF-KAIPIO-SOMERSALO-2007].

            """
            return dense_logpdf(y, list(mean_ab(th)), cov_ab(th))

        score = model.score(THETA0, y)
        for i in range(3):
            h = 1e-5 * (1.0 + abs(THETA0[i]))
            up = list(THETA0)
            dn = list(THETA0)
            up[i] += h
            dn[i] -= h
            fd = (loglik(tuple(up)) - loglik(tuple(dn))) / (2.0 * h)
            self.assertLessEqual(abs(score[i] - fd), 1e-6 * (1.0 + abs(fd)))

    def test_score_mean_and_covariance_by_simulation(self) -> None:
        """Seeded draws: the score has mean 0 and covariance I within MCSE."""
        model = make_model(True)
        rng = random.Random(20261203)
        reps = 6000
        scores = [model.score(THETA0, model.simulate(THETA0, rng)) for _ in range(reps)]
        info = model.information(THETA0)
        for i in range(3):
            mean_i = math.fsum(s[i] for s in scores) / reps
            var_i = math.fsum(s[i] ** 2 for s in scores) / reps
            mcse_mean = math.sqrt(var_i / reps)
            self.assertLessEqual(abs(mean_i), 4.5 * mcse_mean, msg=f"mean {i}")
            for j in range(i, 3):
                prods = [s[i] * s[j] for s in scores]
                est = math.fsum(prods) / reps
                sd = math.sqrt(math.fsum((v - est) ** 2 for v in prods) / (reps - 1))
                mcse = sd / math.sqrt(reps)
                self.assertLessEqual(
                    abs(est - info[i][j]), 4.5 * mcse, msg=f"cov {i},{j}"
                )

    def test_fixed_covariance_equals_source_likelihood_information(self) -> None:
        """A covariance free of theta gives J' Sigma^-1 J of the source likelihood."""
        graph = make_source_graph()
        like = SourceLikelihood(graph, exp_mean_model())
        model = fixed_covariance_model(like, 2)
        theta = (2.0, 0.7)
        self.assertFalse(model.depends_on_parameters(theta))
        parts = model.fisher(theta)
        expected = like.information(theta)
        scale = sym_max(expected)
        for i in range(2):
            for j in range(2):
                self.assertEqual(parts.variance_term[i][j], 0.0)
                self.assertLessEqual(
                    abs(parts.total[i][j] - expected[i][j]), 1e-12 * scale
                )
        data = [1.31, 0.92, 0.66, 0.41]
        rel_close(
            self,
            model.log_likelihood(theta, data),
            like.log_likelihood(theta, data),
            1e-12,
        )
        grad = like.gradient(theta, data)
        score = model.score(theta, data)
        for a, b in zip(score, grad, strict=True):
            self.assertLessEqual(abs(a - b), 1e-12 * (1.0 + abs(b)))
        # the same model through central differences of the mean only
        approx = ParameterGaussianModel(
            like.mean, lambda th: like.noise_matrix(), 2
        ).information(theta)
        for i in range(2):
            for j in range(2):
                self.assertLessEqual(abs(approx[i][j] - expected[i][j]), 1e-7 * scale)

    def test_the_library_function_is_the_trace_formula(self) -> None:
        """The wrapped formula equals a trace written out with dense solves."""
        model = make_model(True)
        sigma = cov_ab(THETA0)
        d = dcov_ab(THETA0)
        jac = jac_ab(THETA0)
        cols = [[row[i] for row in jac] for i in range(3)]
        info = model.information(THETA0)
        for i in range(3):
            for j in range(3):
                solved, _ = dense_solve_det(sigma, cols[j])
                mean_term = sum(a * b for a, b in zip(cols[i], solved, strict=True))
                prod_i = [
                    dense_solve_det(sigma, [d[i][r][c] for r in range(4)])[0]
                    for c in range(4)
                ]
                prod_j = [
                    dense_solve_det(sigma, [d[j][r][c] for r in range(4)])[0]
                    for c in range(4)
                ]
                # prod_x[c][r] = (S^-1 R_x)[r][c]; tr(A B) = sum A[r][c] B[c][r]
                tr = sum(
                    prod_i[c][r] * prod_j[r][c] for r in range(4) for c in range(4)
                )
                rel_close(self, info[i][j], mean_term + 0.5 * tr, 1e-10, sym_max(info))
        self.assertEqual(
            gaussian_fisher_information([tuple(c) for c in cols], sigma, d).total,
            info,
        )

    def test_refusals(self) -> None:
        """Wrong sizes and an invalid step are refused."""
        with self.assertRaises(ValueError):
            ParameterGaussianModel(mean_ab, cov_ab, 0)
        with self.assertRaises(ValueError):
            ParameterGaussianModel(mean_ab, cov_ab, 3, step=0.0)
        model = make_model(True)
        with self.assertRaises(ValueError):
            model.information((1.0, 2.0))
        with self.assertRaises(ValueError):
            model.log_likelihood(THETA0, [1.0, 2.0])
        with self.assertRaises(ValueError):
            model.score(THETA0, [1.0])
        bad = ParameterGaussianModel(
            mean_ab, cov_ab, 3, covariance_derivatives=lambda th: dcov_ab(th)[:2]
        )
        with self.assertRaises(ValueError):
            bad.information(THETA0)


# ---------------------------------------------------------------------------
# design ranking
# ---------------------------------------------------------------------------

GRID = (0.2, 0.6, 1.0, 1.5, 2.2)
KAPPA = 0.8
BETA, SIGMA = 1.2, 0.5


def readings_model(points: tuple[float, ...]) -> ParameterGaussianModel:
    """Return the model of independent readings at ``points``.

    Reading ``i`` is ``N(beta x_i, s^2 + kappa beta^2 x_i^2)``, so the noise
    level grows with the signal and the information depends on ``beta``
    through the covariance. ``theta = (beta, s)``.

    Args:
        points: The design points.

    Returns:
        The parameter model.

    References:
        No mathematical equation is evaluated.

    """
    n = len(points)

    def mean(th: tuple[float, ...]) -> tuple[float, ...]:
        """Return ``beta x_i``.

        Args:
            th: ``(beta, s)``.

        Returns:
            The means.

        References:
            No mathematical equation is evaluated.

        """
        return tuple(th[0] * x for x in points)

    def cov(th: tuple[float, ...]) -> list[list[float]]:
        """Return the diagonal covariance.

        Args:
            th: ``(beta, s)``.

        Returns:
            ``diag(s^2 + kappa beta^2 x_i^2)``.

        References:
            No mathematical equation is evaluated.

        """
        return [
            [
                th[1] ** 2 + KAPPA * th[0] ** 2 * points[i] ** 2 if i == j else 0.0
                for j in range(n)
            ]
            for i in range(n)
        ]

    def jac(th: tuple[float, ...]) -> list[list[float]]:
        """Return the exact mean Jacobian.

        Args:
            th: ``(beta, s)``.

        Returns:
            Rows ``(x_i, 0)``.

        References:
            Calculus.

        """
        return [[x, 0.0] for x in points]

    def dcov(th: tuple[float, ...]) -> list[list[list[float]]]:
        """Return the covariance derivatives.

        Args:
            th: ``(beta, s)``.

        Returns:
            Diagonal matrices ``2 kappa beta x_i^2`` and ``2 s``.

        References:
            Calculus.

        """
        d_beta = [
            [2.0 * KAPPA * th[0] * points[i] ** 2 if i == j else 0.0 for j in range(n)]
            for i in range(n)
        ]
        d_s = [[2.0 * th[1] if i == j else 0.0 for j in range(n)] for i in range(n)]
        return [d_beta, d_s]

    return ParameterGaussianModel(
        mean, cov, 2, mean_jacobian=jac, covariance_derivatives=dcov
    )


def readings_information(points: tuple[float, ...]) -> list[list[float]]:
    """Return the information of independent readings by scalar sums.

    With ``v_i = s^2 + kappa beta^2 x_i^2``: ``I_bb = sum [x_i^2 / v_i +
    (1/2) (2 kappa beta x_i^2)^2 / v_i^2]``, ``I_bs = sum (1/2)
    (2 kappa beta x_i^2)(2 s) / v_i^2``, ``I_ss = sum (1/2) (2 s)^2 / v_i^2``.

    Args:
        points: The design points.

    Returns:
        The 2 by 2 matrix.

    References:
        [EQ-MEAS-DES-002]. Scalar case of the formula, written out.

    """
    ibb = ibs = iss = 0.0
    for x in points:
        v = SIGMA**2 + KAPPA * BETA**2 * x * x
        dv_b = 2.0 * KAPPA * BETA * x * x
        dv_s = 2.0 * SIGMA
        ibb += x * x / v + 0.5 * dv_b * dv_b / (v * v)
        ibs += 0.5 * dv_b * dv_s / (v * v)
        iss += 0.5 * dv_s * dv_s / (v * v)
    return [[ibb, ibs], [ibs, iss]]


def det2(m: list[list[float]]) -> float:
    """Return the determinant of a 2 by 2 matrix.

    Args:
        m: The matrix.

    Returns:
        ``a d - b c``.

    References:
        No mathematical equation is evaluated.

    """
    return m[0][0] * m[1][1] - m[0][1] * m[1][0]


def trace_inverse2(m: list[list[float]]) -> float:
    """Return ``tr(m^-1)`` of a 2 by 2 matrix.

    Args:
        m: The matrix.

    Returns:
        ``(a + d) / det``.

    References:
        No mathematical equation is evaluated.

    """
    return (m[0][0] + m[1][1]) / det2(m)


class DesignRankingTests(unittest.TestCase):
    """D- and A-optimal choice among candidate designs."""

    def setUp(self) -> None:
        """Build every three-point subset of the grid as a candidate.

        References:
            [EQ-MEAS-SRC-021]. No mathematical equation is evaluated.

        """
        self.subsets = list(itertools.combinations(GRID, 3))
        self.candidates = {
            ",".join(f"{x:g}" for x in pts): readings_model(pts) for pts in self.subsets
        }

    def test_information_equals_scalar_sums(self) -> None:
        """Matrix information equals the scalar sums of independent readings."""
        for pts in self.subsets:
            info = readings_model(pts).information((BETA, SIGMA))
            expected = readings_information(pts)
            scale = sym_max(expected)
            for i in range(2):
                for j in range(2):
                    self.assertLessEqual(
                        abs(info[i][j] - expected[i][j]), 1e-12 * scale
                    )

    def test_d_ranking_equals_brute_force(self) -> None:
        """The D order and values equal sorting the closed-form determinants."""
        ranked = rank_designs(self.candidates, (BETA, SIGMA), criterion="D")
        brute = sorted(
            (math.log(det2(readings_information(p))), ",".join(f"{x:g}" for x in p))
            for p in self.subsets
        )[::-1]
        self.assertEqual([r.name for r in ranked], [b[1] for b in brute])
        for r, b in zip(ranked, brute, strict=True):
            rel_close(self, r.d_value, b[0], 1e-12)

    def test_a_ranking_equals_brute_force(self) -> None:
        """The A order and values equal sorting the closed-form traces."""
        ranked = rank_designs(self.candidates, (BETA, SIGMA), criterion="A")
        brute = sorted(
            (trace_inverse2(readings_information(p)), ",".join(f"{x:g}" for x in p))
            for p in self.subsets
        )
        self.assertEqual([r.name for r in ranked], [b[1] for b in brute])
        for r, b in zip(ranked, brute, strict=True):
            rel_close(self, r.a_value, b[0], 1e-12)

    def test_covariance_term_changes_the_choice(self) -> None:
        """Dropping the covariance term of beta and the cross term changes it."""
        full = rank_designs(self.candidates, (BETA, SIGMA), criterion="D")[0].name
        mean_only: dict[str, float] = {}
        for pts in self.subsets:
            v = [SIGMA**2 + KAPPA * BETA**2 * x * x for x in pts]
            ibb = sum(x * x / vi for x, vi in zip(pts, v, strict=True))
            iss = sum(2.0 * SIGMA**2 / vi**2 for vi in v)
            # theta = (beta, s): the mean term is only I_bb, the s term is I_ss
            mean_only[",".join(f"{x:g}" for x in pts)] = ibb * iss
        best_mean_only = max(mean_only, key=lambda k: mean_only[k])
        self.assertNotEqual(full, best_mean_only)

    def test_singular_information_never_wins(self) -> None:
        """A design that cannot identify both parameters scores -inf and inf."""
        like = SourceLikelihood(make_source_graph(), exp_mean_model())
        good = fixed_covariance_model(like, 2)

        singular = ParameterGaussianModel(
            lambda th: (th[0] + th[1], th[0] + th[1]),
            lambda th: [[1.0, 0.0], [0.0, 1.0]],
            2,
            mean_jacobian=lambda th: [[1.0, 1.0], [1.0, 1.0]],
            covariance_derivatives=lambda th: [
                [[0.0, 0.0], [0.0, 0.0]],
                [[0.0, 0.0], [0.0, 0.0]],
            ],
        )
        for crit in ("D", "A"):
            ranked = rank_designs(
                {"singular": singular, "good": good}, (2.0, 0.7), criterion=crit
            )
            self.assertEqual(ranked[0].name, "good")
            self.assertEqual(ranked[1].d_value, -math.inf)
            self.assertEqual(ranked[1].a_value, math.inf)

    def test_refusals(self) -> None:
        """An empty set and an unknown criterion are refused."""
        with self.assertRaises(ValueError):
            rank_designs({}, (1.0, 1.0))
        with self.assertRaises(ValueError):
            rank_designs(self.candidates, (BETA, SIGMA), criterion="E")


# ---------------------------------------------------------------------------
# the workflow wrapper
# ---------------------------------------------------------------------------


def make_source_graph(rep: float = 0.1) -> SourceGraph:
    """Return a graph with a shared reference, two runs and repeatability.

    Args:
        rep: Repeatability standard uncertainty.

    Returns:
        Four observations.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated.

    """
    sources = [
        MeasurementSource("ref", 0.3, scope=SourceScope.REFERENCE, unit="K"),
        MeasurementSource("run", 0.2, scope=SourceScope.RUN),
        MeasurementSource("rep", rep, scope=SourceScope.OBSERVATION),
    ]
    keys = [("R1", "A"), ("R1", "A"), ("R1", "B"), ("R2", "B")]
    obs = [
        SourceObservation(
            f"y{i + 1}",
            {"ref": 1.0, "run": 1.0, "rep": 1.0},
            {"reference": r, "run": u},
        )
        for i, (r, u) in enumerate(keys)
    ]
    return SourceGraph(sources, obs)


def exp_mean_model() -> Transformation:
    """Return the mean model ``m_i = a exp(-k t_i)`` with its Jacobian.

    Returns:
        A two-parameter, four-output transformation.

    References:
        Calculus.

    """

    def fn(theta: tuple[float, ...]) -> tuple[float, ...]:
        """Evaluate the model.

        Args:
            theta: ``(a, k)``.

        Returns:
            The four means.

        References:
            No mathematical equation is evaluated.

        """
        a, k = theta
        return tuple(a * math.exp(-k * t) for t in TIMES)

    def jac(theta: tuple[float, ...]) -> tuple[tuple[float, ...], ...]:
        """Evaluate the Jacobian.

        Args:
            theta: ``(a, k)``.

        Returns:
            Rows ``(exp(-k t), -a t exp(-k t))``.

        References:
            Calculus.

        """
        a, k = theta
        return tuple((math.exp(-k * t), -a * t * math.exp(-k * t)) for t in TIMES)

    return Transformation("exp_decay", 1, fn, jac, input_dim=2, output_dim=4)


def hand_covariance(rep: float = 0.1) -> list[list[float]]:
    """Return the covariance of :func:`make_source_graph` entry by entry.

    Args:
        rep: Repeatability standard uncertainty.

    Returns:
        The 4 by 4 covariance.

    References:
        [EQ-MEAS-SRC-001]. Recomputed from the definition.

    """
    ref_key = ["R1", "R1", "R1", "R2"]
    run_key = ["A", "A", "B", "B"]
    out = [[0.0] * 4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            v = 0.0
            if ref_key[i] == ref_key[j]:
                v += 0.3**2
            if run_key[i] == run_key[j]:
                v += 0.2**2
            if i == j:
                v += rep**2
            out[i][j] = v
    return out


DATA = [1.31, 0.92, 0.66, 0.41]


def fisher_scoring(like: SourceLikelihood, start: list[float]) -> list[float]:
    """Return the maximum-likelihood point by Fisher scoring on the likelihood.

    Args:
        like: The source likelihood.
        start: Initial parameters.

    Returns:
        The point where the gradient vanishes.

    References:
        [REF-KAIPIO-SOMERSALO-2007]. Textbook scoring iteration with a 2 by 2
        solve written out.

    """
    theta = list(start)
    for _ in range(60):
        g = like.gradient(theta, DATA)
        info = like.information(theta)
        det = info[0][0] * info[1][1] - info[0][1] * info[1][0]
        step = [
            (info[1][1] * g[0] - info[0][1] * g[1]) / det,
            (-info[1][0] * g[0] + info[0][0] * g[1]) / det,
        ]
        theta = [t + s for t, s in zip(theta, step, strict=True)]
        if max(abs(s) for s in step) < 1e-14:
            break
    return theta


def newton_on(f, start: list[float], h: float = 1e-4) -> list[float]:
    """Return a maximiser of ``f`` by Newton steps with differenced derivatives.

    Args:
        f: Scalar function of a list.
        start: Initial point (two coordinates).
        h: Difference step.

    Returns:
        The point after convergence.

    References:
        Numerical optimisation (textbook); uses only values of ``f``.

    """
    x = list(start)
    for _ in range(40):
        fx = f(x)
        g = []
        for i in range(2):
            up, dn = list(x), list(x)
            up[i] += h
            dn[i] -= h
            g.append((f(up) - f(dn)) / (2.0 * h))
        hess = [[0.0, 0.0], [0.0, 0.0]]
        for i in range(2):
            for j in range(2):
                a, b, c, d = list(x), list(x), list(x), list(x)
                a[i] += h
                a[j] += h
                b[i] += h
                b[j] -= h
                c[i] -= h
                c[j] += h
                d[i] -= h
                d[j] -= h
                hess[i][j] = (f(a) - f(b) - f(c) + f(d)) / (4.0 * h * h)
        det = hess[0][0] * hess[1][1] - hess[0][1] * hess[1][0]
        step = [
            -(hess[1][1] * g[0] - hess[0][1] * g[1]) / det,
            -(-hess[1][0] * g[0] + hess[0][0] * g[1]) / det,
        ]
        x = [a + s for a, s in zip(x, step, strict=True)]
        if max(abs(s) for s in step) < 1e-9 and f(x) >= fx - 1e-12:
            break
    return x


class SourceInverseWrapperTests(unittest.TestCase):
    """The wrapper from a source likelihood to the inverse study."""

    def setUp(self) -> None:
        """Build the likelihood, the graph and the wrapped problem.

        References:
            [EQ-MEAS-SRC-022]. No mathematical equation is evaluated.

        """
        self.graph = make_source_graph()
        self.like = SourceLikelihood(self.graph, exp_mean_model())
        self.wrapped = source_inverse_problem(
            self.like,
            self.graph,
            DATA,
            prior_mean=[1.5, 0.5],
            prior_sd=[2.0, 1.0],
            mean_model_id="exp_decay@1",
        )

    def test_graph_covariance_is_the_hand_assembly(self) -> None:
        """The wrapped noise matrix is the entry-by-entry covariance (precondition)."""
        hand = hand_covariance()
        sigma = self.like.noise_matrix()
        for i in range(4):
            for j in range(4):
                self.assertLessEqual(abs(sigma[i][j] - hand[i][j]), 1e-15)

    def test_forward_model_is_a_differentiable_forward(self) -> None:
        """The forward model has the protocol and consistent jvp, vjp."""
        fwd = self.wrapped.forward
        self.assertIsInstance(fwd, DifferentiableForward)
        self.assertEqual((fwd.input_dimension, fwd.output_dimension), (2, 4))
        x = (1.8, 0.6)
        v = (0.3, -0.7)
        w = (1.0, -2.0, 0.5, 0.25)
        jv = fwd.jvp(x, v)
        jtw = fwd.vjp(x, w)
        lhs = sum(a * b for a, b in zip(jv, w, strict=True))
        rhs = sum(a * b for a, b in zip(v, jtw, strict=True))
        rel_close(self, lhs, rhs, 1e-12)
        jac = fwd.jacobian(x)
        for row, a in zip(jac, jv, strict=True):
            rel_close(self, sum(p * q for p, q in zip(row, v, strict=True)), a, 1e-12)

    def test_round_trip_log_likelihood_without_transformation(self) -> None:
        """The normalized log-likelihood equals the source one and the dense density."""
        hand = hand_covariance()
        self.assertEqual(self.wrapped.log_jacobian, self.wrapped.log_jacobian)
        for th in ([1.5, 0.5], [2.0, 0.7], [1.1, 0.2], [3.0, 1.4]):
            expected = self.like.log_likelihood(th, DATA)
            got = self.wrapped.log_likelihood(th)
            rel_close(self, got, expected, 1e-12)
            mean = [th[0] * math.exp(-th[1] * t) for t in TIMES]
            rel_close(self, got, dense_logpdf(DATA, mean, hand), 1e-12)
        self.assertLessEqual(abs(self.wrapped.log_jacobian), 1e-12)

    def test_round_trip_with_a_data_transformation(self) -> None:
        """With T = log the data are ln y and the log-Jacobian is - sum ln y."""
        log = default_transformations().get("log@1")
        like = SourceLikelihood(self.graph, exp_mean_model(), data_transformation=log)
        wrapped = source_inverse_problem(
            like,
            self.graph,
            DATA,
            prior_mean=[0.0, 0.5],
            prior_sd=[1.0, 1.0],
            data_transformation_id=log.identifier,
        )
        hand = hand_covariance()
        for a, b in zip(
            wrapped.gaussian_data, [math.log(v) for v in DATA], strict=True
        ):
            rel_close(self, a, b, 1e-12)
        rel_close(self, wrapped.log_jacobian, -sum(math.log(v) for v in DATA), 1e-12)
        for th in ([0.0, 0.5], [0.4, 0.3], [-0.2, 0.9]):
            expected = like.log_likelihood(th, DATA)
            rel_close(self, wrapped.log_likelihood(th), expected, 1e-12)
            mean = [th[0] * math.exp(-th[1] * t) for t in TIMES]
            by_hand = dense_logpdf([math.log(v) for v in DATA], mean, hand) - sum(
                math.log(v) for v in DATA
            )
            rel_close(self, wrapped.log_likelihood(th), by_hand, 1e-12)

    def test_maximiser_is_unchanged(self) -> None:
        """Newton on the wrapper and scoring on the likelihood find one point."""
        mle = fisher_scoring(self.like, [1.5, 0.5])
        g = self.like.gradient(mle, DATA)
        self.assertLessEqual(max(abs(v) for v in g), 1e-9)
        by_wrapper = newton_on(self.wrapped.log_likelihood, [1.6, 0.55])
        for a, b in zip(by_wrapper, mle, strict=True):
            self.assertLessEqual(abs(a - b), 1e-6 * (1.0 + abs(b)))
        top = self.wrapped.log_likelihood(mle)
        rel_close(self, top, self.like.log_likelihood(mle, DATA), 1e-12)
        for d in ((0.01, 0.0), (-0.01, 0.0), (0.0, 0.01), (0.0, -0.01)):
            moved = [mle[0] + d[0], mle[1] + d[1]]
            self.assertLess(self.wrapped.log_likelihood(moved), top)

    def test_map_stage_solves_the_likelihood_plus_prior_equations(self) -> None:
        """The study's MAP zeroes the source gradient plus the prior gradient."""
        run = self.wrapped.run(seed=3)
        self.assertTrue(run.converged)
        x = list(run.map_point)
        g = self.like.gradient(x, DATA)
        prior = [
            -(a - m) / s**2
            for a, m, s in zip(
                x, self.wrapped.prior_mean, self.wrapped.prior_sd, strict=True
            )
        ]
        for a, b in zip(g, prior, strict=True):
            self.assertLessEqual(abs(a + b), 1e-6 * (1.0 + abs(a)))
        rel_close(
            self, run.log_likelihood_at_map, self.like.log_likelihood(x, DATA), 1e-12
        )

    def test_weak_prior_map_is_the_maximum_likelihood_point(self) -> None:
        """With prior sd 1e4 the MAP is within 1e-6 of the maximum-likelihood point."""
        weak = source_inverse_problem(
            self.like, self.graph, DATA, prior_mean=[1.5, 0.5], prior_sd=[1e4, 1e4]
        )
        run = weak.run()
        mle = fisher_scoring(self.like, [1.5, 0.5])
        for a, b in zip(run.map_point, mle, strict=True):
            self.assertLessEqual(abs(a - b), 1e-6)

    def test_run_record_hashes_the_source_records(self) -> None:
        """The run states the graph and data digests; any change moves its digest."""
        run = self.wrapped.run(seed=11, label="L")
        again = self.wrapped.run(seed=11, label="L")
        self.assertEqual(run.canonical_json(), again.canonical_json())
        self.assertEqual(run.run_digest, again.run_digest)
        # the data digest, recomputed with hashlib
        text = json.dumps(
            {"data": [float(v) for v in DATA]}, sort_keys=True, separators=(",", ":")
        )
        self.assertEqual(
            run.data_digest, "sha256:" + hashlib.sha256(text.encode()).hexdigest()
        )
        self.assertTrue(run.graph_digest.startswith("sha256:"))
        self.assertEqual(len(run.graph_digest), len("sha256:") + 64)
        self.assertTrue(run.matches(self.graph, DATA))
        self.assertFalse(run.matches(self.graph, [1.31, 0.92, 0.66, 0.42]))
        other_graph = make_source_graph(rep=0.11)
        self.assertFalse(run.matches(other_graph, DATA))
        # a different source uncertainty gives a different graph digest and run digest
        like2 = SourceLikelihood(other_graph, exp_mean_model())
        run2 = source_inverse_problem(
            like2,
            other_graph,
            DATA,
            prior_mean=[1.5, 0.5],
            prior_sd=[2.0, 1.0],
            mean_model_id="exp_decay@1",
        ).run(seed=11, label="L")
        self.assertNotEqual(run2.graph_digest, run.graph_digest)
        self.assertNotEqual(run2.run_digest, run.run_digest)
        self.assertEqual(run2.data_digest, run.data_digest)
        # every field moves the run digest
        base = run.to_dict()
        for key, value in (
            ("label", "M"),
            ("seed", 12),
            ("data_digest", "sha256:" + "0" * 64),
            ("graph_digest", "sha256:" + "0" * 64),
            ("mean_model", "other@1"),
            ("data_transformation", "log@1"),
            ("prior_mean", [1.5, 0.6]),
            ("prior_sd", [2.0, 1.1]),
            ("map", [1.0, 1.0]),
            ("log_likelihood_at_map", 0.0),
            ("converged", not run.converged),
        ):
            doc = copy.deepcopy(base)
            doc[key] = value
            doc.pop("run_digest")
            rebuilt = SourceInverseRun.create(
                label=doc["label"],
                seed=doc["seed"],
                graph_digest=doc["graph_digest"],
                data_digest=doc["data_digest"],
                mean_model=doc["mean_model"],
                data_transformation=doc["data_transformation"],
                prior_mean=doc["prior_mean"],
                prior_sd=doc["prior_sd"],
                map_point=doc["map"],
                log_likelihood_at_map=doc["log_likelihood_at_map"],
                converged=doc["converged"],
            )
            self.assertNotEqual(rebuilt.run_digest, run.run_digest, msg=key)

    def test_run_record_round_trip_and_tampering(self) -> None:
        """The record round-trips exactly and refuses tampered or foreign documents."""
        run = self.wrapped.run(seed=5)
        back = SourceInverseRun.from_json(run.canonical_json())
        self.assertEqual(back, run)
        doc = run.to_dict()
        tampered = dict(doc, map=[9.0, 9.0])
        with self.assertRaises(ValueError):
            SourceInverseRun.from_dict(tampered)
        with self.assertRaises(ValueError):
            SourceInverseRun.from_dict(dict(doc, kind="Other"))
        with self.assertRaises(ValueError):
            SourceInverseRun.from_dict(dict(doc, schema_version=999))
        with self.assertRaises(ValueError):
            SourceInverseRun.from_dict(dict(doc, extra=1))
        missing = dict(doc)
        missing.pop("seed")
        with self.assertRaises(ValueError):
            SourceInverseRun.from_dict(missing)
        with self.assertRaises(ValueError):
            SourceInverseRun.from_json("[1, 2]")

    def test_study_is_an_inverse_study(self) -> None:
        """The study runs the standard stages and reports."""
        study = self.wrapped.study(seed=2, label="source study")
        record = study.map()
        self.assertTrue(record.result.converged)
        self.assertIn("source study", study.report())

    def test_refusals(self) -> None:
        """A foreign graph, a wrong data length and an invalid prior are refused."""
        other = make_source_graph(rep=0.2)
        with self.assertRaises(ValueError):
            source_inverse_problem(
                self.like, other, DATA, prior_mean=[1.0, 1.0], prior_sd=[1.0, 1.0]
            )
        with self.assertRaises(ValueError):
            source_inverse_problem(
                self.like,
                self.graph,
                DATA[:3],
                prior_mean=[1.0, 1.0],
                prior_sd=[1.0, 1.0],
            )
        with self.assertRaises(ValueError):
            source_inverse_problem(
                self.like, self.graph, DATA, prior_mean=[1.0, 1.0], prior_sd=[1.0, 0.0]
            )
        with self.assertRaises(ValueError):
            source_inverse_problem(
                self.like, self.graph, DATA, prior_mean=[1.0, 1.0], prior_sd=[1.0]
            )


if __name__ == "__main__":
    unittest.main()
