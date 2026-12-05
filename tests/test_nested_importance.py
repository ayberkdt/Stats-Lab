"""Tests for Laplace importance sampling in the nested gain estimator.

Package wp18i of the measurement roadmap, part one (ADR-0285, derived here, no
novelty claim). No roadmap fixture covers this package, so no identifier of
the form ``FX-NN-...`` is used. The oracles are named here:

- ``closed_linear``: the evidence kernel ``Z(y) = E_p[exp(-|(y - g) / s|^2 /
  2)] = exp(-r' C^-1 r / 2) sqrt(det R / det C)`` of a linear-Gaussian
  experiment (``C = R + A S A'``, ``r = y - A m``), the posterior
  ``N(m + S A' C^-1 r, (S^-1 + A' R^-1 A)^-1)`` and the gain ``1/2 ln
  det(I + S A' R^-1 A)``, all recomputed here with the test's own Gauss-Jordan
  routine and cofactor determinant;
- ``quadrature_evidence``: the evidence of a reading of a nonlinear model by
  tensor Gauss-Hermite rules (checked against a finer rule and, in one
  dimension, a trapezoid rule);
- ``hermite_gain``: the exact gain of a one-parameter model with two readings
  by Gauss-Hermite rules over the outer coordinates and an inner rule for the
  evidence;
- ``library_nested``: ``design.nested_monte_carlo_eig`` with the same seed.

References:
    [EQ-MEAS-DES-100], [EQ-MEAS-DES-101], [EQ-MEAS-DES-102],
    [EQ-MEAS-DES-103], [EQ-OED-EIG-LIN-001], [EQ-DES-NOED-001].

"""

from __future__ import annotations

import functools
import itertools
import math
import random
import unittest
from collections.abc import Callable, Sequence

from uncertis.core.random_streams import resolve_stream
from uncertis.measurement.design import (
    NonlinearExperimentModel,
    exponential_decay_model,
    importance_evidence,
    importance_reduction_study,
    laplace_proposal,
    linear_gaussian_information_gain,
    nested_eig_importance,
    nested_monte_carlo_eig,
    prior_proposal,
)
from uncertis.uq.modeling.inputs import gauss_hermite as _gauss_hermite

gauss_hermite = functools.lru_cache(maxsize=None)(_gauss_hermite)

PRIOR = ((1.0, 0.3), (0.3, 0.5))
DESIGN = (0.0, 1.0, 2.0)
NOISE = 0.5
STUDY_DESIGN = (1.0, 2.0)


def linear_model() -> NonlinearExperimentModel:
    """Return the linear experiment ``y = theta_0 + theta_1 d + e``.

    Returns:
        The model with prior mean zero, covariance ``PRIOR`` and noise 0.5.

    References:
        [EQ-OED-EIG-LIN-001]. No mathematical equation is evaluated.

    """
    return NonlinearExperimentModel(
        lambda th, d: th[0] + d * th[1], (0.0, 0.0), PRIOR, NOISE
    )


def linear_gradient(theta: Sequence[float], d: float) -> tuple[float, float]:
    """Return the exact gradient ``(1, d)`` of the linear model.

    Args:
        theta: Parameters.
        d: Design point.

    Returns:
        ``(1, d)``.

    References:
        [EQ-OED-EIG-LIN-001]. No mathematical equation is evaluated.

    """
    return (1.0, d)


def decay_model() -> NonlinearExperimentModel:
    """Return the nonlinear model ``y = theta_0 exp(-theta_1 d) + e``.

    Returns:
        The model with a diagonal prior around ``(1.5, 0.5)`` and noise 0.2.

    References:
        [EQ-DES-NOED-001]. No mathematical equation is evaluated.

    """
    return NonlinearExperimentModel(
        lambda th, d: th[0] * math.exp(-th[1] * d),
        (1.5, 0.5),
        ((0.09, 0.0), (0.0, 0.0225)),
        0.2,
    )


def decay_gradient(theta: Sequence[float], d: float) -> tuple[float, float]:
    """Return the exact gradient of the two-parameter decay model.

    Args:
        theta: Parameters.
        d: Design point.

    Returns:
        ``(exp(-theta_1 d), -theta_0 d exp(-theta_1 d))``.

    References:
        [EQ-DES-NOED-001]. No mathematical equation is evaluated.

    """
    e = math.exp(-theta[1] * d)
    return (e, -theta[0] * d * e)


def solve_dense(
    matrix: Sequence[Sequence[float]], rhs: Sequence[Sequence[float]]
) -> list[list[float]]:
    """Solve ``matrix X = rhs`` by Gauss-Jordan elimination with pivoting.

    Args:
        matrix: Square matrix.
        rhs: Right-hand sides (columns).

    Returns:
        ``X``.

    References:
        [EQ-MEAS-DES-100]. Textbook elimination, an independent route.

    """
    n = len(matrix)
    aug = [list(matrix[i]) + list(rhs[i]) for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        div = aug[col][col]
        aug[col] = [v / div for v in aug[col]]
        for r in range(n):
            if r != col:
                f = aug[r][col]
                aug[r] = [a - f * b for a, b in zip(aug[r], aug[col], strict=True)]
    return [row[n:] for row in aug]


def determinant(matrix: Sequence[Sequence[float]]) -> float:
    """Return the determinant by cofactor expansion.

    Args:
        matrix: Square matrix of size at most four.

    Returns:
        The determinant.

    References:
        [EQ-MEAS-DES-101]. Textbook expansion, an independent route.

    """
    n = len(matrix)
    if n == 1:
        return matrix[0][0]
    return sum(
        (-1) ** j
        * matrix[0][j]
        * determinant([row[:j] + row[j + 1 :] for row in matrix[1:]])
        for j in range(n)
    )


def identity(n: int) -> list[list[float]]:
    """Return the identity matrix.

    Args:
        n: Size.

    Returns:
        ``I_n`` as nested lists.

    References:
        [EQ-MEAS-DES-100]. No mathematical equation is evaluated.

    """
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


class ClosedLinear:
    """Closed forms of the linear experiment at one design.

    Attributes:
        a: Design matrix rows ``(1, d_j)``.
        c: ``R + A S A'``.
        m: Number of readings.

    References:
        [EQ-MEAS-DES-101]. No mathematical equation is evaluated.

    """

    def __init__(self, design: Sequence[float]) -> None:
        """Build the matrices of the linear model.

        Args:
            design: Design points.

        References:
            [EQ-MEAS-DES-101]. No mathematical equation is evaluated.

        """
        self.design = tuple(design)
        self.a = [[1.0, d] for d in design]
        self.m = len(design)
        self.s_mat = [list(r) for r in PRIOR]
        self.r_mat = [
            [NOISE**2 if i == j else 0.0 for j in range(self.m)] for i in range(self.m)
        ]
        a_s = [
            [sum(self.a[i][k] * self.s_mat[k][j] for k in range(2)) for j in range(2)]
            for i in range(self.m)
        ]
        self.c = [
            [
                self.r_mat[i][j] + sum(a_s[i][k] * self.a[j][k] for k in range(2))
                for j in range(self.m)
            ]
            for i in range(self.m)
        ]

    def log_evidence(self, y: Sequence[float]) -> float:
        """Return ``ln Z(y)`` of the likelihood kernel.

        Args:
            y: Reading.

        Returns:
            ``-r' C^-1 r / 2 + (ln det R - ln det C) / 2``.

        References:
            [EQ-MEAS-DES-101]. Gaussian marginal, an independent route.

        """
        sol = solve_dense(self.c, [[v] for v in y])
        quad = sum(y[i] * sol[i][0] for i in range(self.m))
        return -0.5 * quad + 0.5 * (
            math.log(determinant(self.r_mat)) - math.log(determinant(self.c))
        )

    def posterior(self, y: Sequence[float]) -> tuple[list[float], list[list[float]]]:
        """Return the posterior mean and covariance.

        Args:
            y: Reading.

        Returns:
            ``(m + S A' C^-1 y, (S^-1 + A' R^-1 A)^-1)`` for a zero prior mean.

        References:
            [EQ-MEAS-DES-100]. Gaussian conjugacy, an independent route.

        """
        s_inv = solve_dense(self.s_mat, identity(2))
        r_inv = solve_dense(self.r_mat, identity(self.m))
        precision = [
            [
                s_inv[i][j]
                + sum(
                    self.a[k][i] * r_inv[k][q] * self.a[q][j]
                    for k in range(self.m)
                    for q in range(self.m)
                )
                for j in range(2)
            ]
            for i in range(2)
        ]
        cov = solve_dense(precision, identity(2))
        rhs = [
            [
                sum(
                    self.a[k][i] * r_inv[k][q] * y[q]
                    for k in range(self.m)
                    for q in range(self.m)
                )
            ]
            for i in range(2)
        ]
        mean = [sum(cov[i][j] * rhs[j][0] for j in range(2)) for i in range(2)]
        return mean, cov

    def gain(self) -> float:
        """Return ``1/2 ln det(I + S A' R^-1 A)``.

        Returns:
            The expected information gain of the design.

        References:
            [EQ-OED-EIG-LIN-001]. Closed form, an independent route.

        """
        r_inv = solve_dense(self.r_mat, identity(self.m))
        gram = [
            [
                sum(
                    self.a[k][i] * r_inv[k][q] * self.a[q][j]
                    for k in range(self.m)
                    for q in range(self.m)
                )
                for j in range(2)
            ]
            for i in range(2)
        ]
        prod = [
            [
                (1.0 if i == j else 0.0)
                + sum(self.s_mat[i][k] * gram[k][j] for k in range(2))
                for j in range(2)
            ]
            for i in range(2)
        ]
        return 0.5 * math.log(determinant(prod))


def kernel(y: Sequence[float], g: Sequence[float], s: float) -> float:
    """Return ``-|(y - g) / s|^2 / 2``.

    Args:
        y: Reading.
        g: Prediction.
        s: Noise standard deviation.

    Returns:
        The log likelihood kernel.

    References:
        [EQ-DES-NOED-001]. No mathematical equation is evaluated.

    """
    return -0.5 * sum(((a - b) / s) ** 2 for a, b in zip(y, g, strict=True))


def trapezoid_log_evidence(
    forward: Callable[[Sequence[float], float], float],
    mean: Sequence[float],
    sd: Sequence[float],
    design: Sequence[float],
    noise: float,
    y: Sequence[float],
    nodes: int,
) -> float:
    """Return ``ln E_p[L]`` for independent normal priors by a trapezoid rule.

    Args:
        forward: ``(theta, d) -> prediction``.
        mean: Prior means.
        sd: Prior standard deviations.
        design: Design points.
        noise: Noise standard deviation.
        y: Reading.
        nodes: Grid points per coordinate on ``[-9, 9]`` standard deviations.

    Returns:
        ``ln`` of the tensor trapezoid sum of ``phi(z) L(mean + sd z)``, which
        converges geometrically for a smooth integrand with Gaussian tails.

    References:
        [EQ-MEAS-DES-101]. Quadrature, an independent route.

    """
    h = 18.0 / (nodes - 1)
    grid = [-9.0 + h * k for k in range(nodes)]
    log_phi = [-0.5 * z * z - 0.5 * math.log(2.0 * math.pi) + math.log(h) for z in grid]
    terms = []
    for picks in itertools.product(range(nodes), repeat=len(mean)):
        theta = [m + s * grid[k] for m, s, k in zip(mean, sd, picks, strict=True)]
        g = [forward(theta, d) for d in design]
        terms.append(sum(log_phi[k] for k in picks) + kernel(y, g, noise))
    top = max(terms)
    return top + math.log(sum(math.exp(v - top) for v in terms))


def log_evidence_1d_gh(
    forward: Callable[[float, float], float],
    mean: float,
    sd: float,
    design: Sequence[float],
    noise: float,
    y: Sequence[float],
    order: int,
) -> float:
    """Return ``ln E_p[L]`` of a one-parameter model by Gauss-Hermite.

    Args:
        forward: ``(theta, d) -> prediction``.
        mean: Prior mean.
        sd: Prior standard deviation.
        design: Design points.
        noise: Noise standard deviation.
        y: Reading.
        order: Number of nodes.

    Returns:
        ``ln sum_k w_k L(mean + sd x_k)``.

    References:
        [EQ-MEAS-DES-101]. Quadrature, an independent route.

    """
    nodes, weights = gauss_hermite(order)
    terms = [
        math.log(w) + kernel(y, [forward(mean + sd * x, d) for d in design], noise)
        for x, w in zip(nodes, weights, strict=True)
    ]
    top = max(terms)
    return top + math.log(sum(math.exp(v - top) for v in terms))


def hermite_gain(
    forward: Callable[[float, float], float],
    mean: float,
    sd: float,
    design: Sequence[float],
    noise: float,
    outer: int,
    inner: int,
) -> float:
    """Return the exact gain of a one-parameter model by Gauss-Hermite rules.

    Args:
        forward: ``(theta, d) -> prediction``.
        mean: Prior mean.
        sd: Prior standard deviation.
        design: Design points.
        noise: Noise standard deviation.
        outer: Nodes per outer coordinate.
        inner: Nodes of the evidence rule.

    Returns:
        ``E[-|z_e|^2 / 2 - ln Z(y)]`` over the outer coordinates.

    References:
        [EQ-OED-EIG-001]. The definition of the gain, an independent route.

    """
    x_out, w_out = gauss_hermite(outer)
    total = 0.0
    for a, za in enumerate(x_out):
        center = [forward(mean + sd * za, d) for d in design]
        for picks in itertools.product(range(outer), repeat=len(design)):
            weight = w_out[a]
            for k in picks:
                weight *= w_out[k]
            z = [x_out[k] for k in picks]
            y = [c + noise * v for c, v in zip(center, z, strict=True)]
            total += weight * (
                -0.5 * sum(v * v for v in z)
                - log_evidence_1d_gh(forward, mean, sd, design, noise, y, inner)
            )
    return total


class LinearGaussianTests(unittest.TestCase):
    """The proposal equals the posterior and the inner estimate is exact."""

    def setUp(self) -> None:
        """Build the model and its closed forms.

        References:
            [EQ-MEAS-DES-100]. No mathematical equation is evaluated.

        """
        self.model = linear_model()
        self.closed = ClosedLinear(DESIGN)
        self.y = (0.7, -0.4, 1.9)

    def test_proposal_is_the_posterior(self) -> None:
        """Analytic and differenced Jacobians give the closed posterior."""
        mean, cov = self.closed.posterior(self.y)
        exact = laplace_proposal(self.model, DESIGN, self.y, jacobian=linear_gradient)
        approx = laplace_proposal(self.model, DESIGN, self.y)
        for fit, tol in ((exact, 1e-12), (approx, 1e-7)):
            self.assertTrue(fit.converged)
            for i in range(2):
                self.assertAlmostEqual(
                    fit.mean[i], mean[i], delta=tol * (1 + abs(mean[i]))
                )
                for j in range(2):
                    self.assertAlmostEqual(
                        fit.covariance[i][j],
                        cov[i][j],
                        delta=tol * (1 + abs(cov[i][j])),
                    )
        self.assertAlmostEqual(exact.log_det, math.log(determinant(cov)), delta=1e-12)

    def test_inflation_scales_the_covariance(self) -> None:
        """``inflation = a`` multiplies the covariance by ``a``."""
        base = laplace_proposal(self.model, DESIGN, self.y, jacobian=linear_gradient)
        wide = laplace_proposal(
            self.model, DESIGN, self.y, jacobian=linear_gradient, inflation=2.5
        )
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(
                    wide.covariance[i][j],
                    2.5 * base.covariance[i][j],
                    delta=1e-12 * (1 + abs(base.covariance[i][j])),
                )

    def test_evidence_has_zero_variance(self) -> None:
        """Every weight equals ``Z(y)``: the estimate is exact for any ``M``."""
        proposal = laplace_proposal(
            self.model, DESIGN, self.y, jacobian=linear_gradient
        )
        rng = random.Random(8)
        truth = self.closed.log_evidence(self.y)
        for m in (1, 2, 9):
            draws = [[rng.gauss(0.0, 1.0) for _ in range(2)] for _ in range(m)]
            ev = importance_evidence(self.model, DESIGN, self.y, proposal, draws)
            self.assertAlmostEqual(
                ev.log_evidence, truth, delta=1e-12 * (1 + abs(truth))
            )
            for w in ev.log_weights:
                self.assertAlmostEqual(w, truth, delta=1e-11 * (1 + abs(truth)))
            self.assertAlmostEqual(ev.effective_sample_size, m, delta=1e-9 * m)

    def test_terms_are_exact_for_any_inner_size(self) -> None:
        """Outer terms equal ``ln L - ln Z`` and do not depend on ``M``."""
        seed = 5
        one = nested_eig_importance(
            self.model, DESIGN, outer=12, inner=1, jacobian=linear_gradient, seed=seed
        )
        seven = nested_eig_importance(
            self.model, DESIGN, outer=12, inner=7, jacobian=linear_gradient, seed=seed
        )
        stream = resolve_stream(seed)
        theta_rng = stream.child("theta").generator()
        noise_rng = stream.child("noise").generator()
        factor = self.model._factor()
        for t1, t7 in zip(one.terms, seven.terms, strict=True):
            theta = self.model._draw(factor, theta_rng)
            center = self.model._predict(theta, DESIGN)
            y = [c + NOISE * noise_rng.gauss(0.0, 1.0) for c in center]
            expected = kernel(y, center, NOISE) - self.closed.log_evidence(y)
            self.assertAlmostEqual(t1, expected, delta=1e-11 * (1 + abs(expected)))
            self.assertAlmostEqual(t7, expected, delta=1e-11 * (1 + abs(expected)))
        self.assertEqual(one.converged_fraction, 1.0)

    def test_gain_equals_the_closed_form_within_mcse(self) -> None:
        """The estimator is unbiased with one inner draw in a linear model."""
        est = nested_eig_importance(
            self.model, DESIGN, outer=1500, inner=1, jacobian=linear_gradient, seed=21
        )
        gain = self.closed.gain()
        library = linear_gaussian_information_gain(
            [[1.0, d] for d in DESIGN], PRIOR, noise_variances=[NOISE**2] * 3
        )
        self.assertAlmostEqual(gain, library, delta=1e-12 * gain)
        self.assertLess(abs(est.value - gain), 4.0 * est.standard_error)

    def test_plain_inner_loop_is_biased_here(self) -> None:
        """One prior draw gives an upward bias of the gain that importance removes."""
        plain = nested_eig_importance(
            self.model, DESIGN, outer=1500, inner=1, proposal="prior", seed=21
        )
        gain = self.closed.gain()
        self.assertGreater(plain.value - gain, 4.0 * plain.standard_error)


class PriorProposalTests(unittest.TestCase):
    """The prior proposal reproduces the plain estimator."""

    def test_equal_to_the_library_estimator(self) -> None:
        """Value, terms' standard error and cost equal ``nested_monte_carlo_eig``."""
        model = decay_model()
        design = (0.0, 1.0, 2.0)
        library = nested_monte_carlo_eig(model, design, outer=40, inner=8, seed=5)
        ours = nested_eig_importance(
            model, design, outer=40, inner=8, proposal="prior", seed=5
        )
        self.assertEqual(ours.value, library.value)
        self.assertAlmostEqual(ours.standard_error, library.standard_error, delta=1e-12)
        self.assertEqual(ours.model_evaluations, library.model_evaluations)
        self.assertEqual(ours.converged_fraction, 1.0)
        prior = prior_proposal(model)
        self.assertEqual(prior.mean, model.prior_mean)
        self.assertEqual(prior.iterations, 0)

    def test_generic_path_with_the_prior_as_proposal(self) -> None:
        """``importance_evidence`` with ``q = p`` is the log-mean-exp of likelihoods."""
        model = decay_model()
        design = (0.0, 1.0, 2.0)
        rng = random.Random(4)
        y = (1.4, 1.0, 0.7)
        draws = [[rng.gauss(0.0, 1.0) for _ in range(2)] for _ in range(6)]
        ev = importance_evidence(model, design, y, prior_proposal(model), draws)
        factor = model._factor()
        logs = []
        for z in draws:
            theta = tuple(
                model.prior_mean[i] + sum(factor[i][j] * z[j] for j in range(i + 1))
                for i in range(2)
            )
            g = model._predict(theta, design)
            logs.append(kernel(y, g, 0.2))
        top = max(logs)
        expected = top + math.log(sum(math.exp(v - top) for v in logs) / len(logs))
        self.assertAlmostEqual(ev.log_evidence, expected, delta=1e-13)


class NonlinearTests(unittest.TestCase):
    """Unbiasedness of the evidence estimate and properties of the fit."""

    def test_laplace_mode_and_covariance(self) -> None:
        """The mode is stationary and the covariance is the Gauss-Newton inverse."""
        model = decay_model()
        design = (0.0, 1.0, 2.0, 3.0)
        y = (1.35, 0.98, 0.70, 0.49)
        fit = laplace_proposal(model, design, y, jacobian=decay_gradient)
        self.assertTrue(fit.converged)
        s_inv = solve_dense([list(r) for r in model.prior_covariance], identity(2))

        def objective(th: Sequence[float]) -> float:
            """Return the negative log posterior kernel.

            References:
                [EQ-MEAS-DES-100]. No mathematical equation is evaluated.

            """
            g = [th[0] * math.exp(-th[1] * d) for d in design]
            diff = [th[i] - model.prior_mean[i] for i in range(2)]
            quad = sum(
                diff[i] * s_inv[i][j] * diff[j] for i in range(2) for j in range(2)
            )
            return -kernel(y, g, 0.2) + 0.5 * quad

        for i in range(2):
            h = 1e-5

            def shifted(delta: float, index: int = i) -> float:
                """Return the objective with coordinate ``index`` shifted.

                References:
                    [EQ-MEAS-DES-100]. No mathematical equation is evaluated.

                """
                th = list(fit.mean)
                th[index] += delta
                return objective(th)

            grad = (
                8 * (shifted(h) - shifted(-h)) - (shifted(2 * h) - shifted(-2 * h))
            ) / (12 * h)
            # scaled by the posterior standard deviation: |g| sqrt(C_ii) < 1e-5
            self.assertLess(abs(grad) * math.sqrt(fit.covariance[i][i]), 1e-5)
        jac = [decay_gradient(fit.mean, d) for d in design]
        hess = [
            [
                s_inv[a][b] + sum(jac[j][a] * jac[j][b] for j in range(4)) / 0.2**2
                for b in range(2)
            ]
            for a in range(2)
        ]
        cov = solve_dense(hess, identity(2))
        for a in range(2):
            for b in range(2):
                self.assertAlmostEqual(
                    fit.covariance[a][b], cov[a][b], delta=1e-10 * (1 + abs(cov[a][b]))
                )
        # a numerical Jacobian gives the same proposal to 1e-6
        approx = laplace_proposal(model, design, y)
        for a in range(2):
            self.assertAlmostEqual(approx.mean[a], fit.mean[a], delta=1e-6)

    def test_iteration_cap_is_reported(self) -> None:
        """Zero iterations returns the prior mean, flagged as not converged."""
        model = decay_model()
        fit = laplace_proposal(
            model, (0.0, 1.0), (1.4, 1.0), jacobian=decay_gradient, max_iterations=0
        )
        self.assertFalse(fit.converged)
        self.assertEqual(fit.mean, model.prior_mean)
        self.assertEqual(fit.iterations, 0)

    def test_evidence_estimate_is_unbiased_one_parameter(self) -> None:
        """The mean of ``w / Z`` is one within four standard errors."""
        model = exponential_decay_model(
            amplitude=2.0, log_rate_mean=0.0, log_rate_std=0.5, noise_std=0.15
        )
        design = STUDY_DESIGN

        def forward(theta: float, d: float) -> float:
            """Return ``2 exp(-exp(theta) d)``.

            References:
                [EQ-DES-NOED-005]. No mathematical equation is evaluated.

            """
            return 2.0 * math.exp(-math.exp(theta) * d)

        y = (1.05, 0.62)
        wrapped = lambda th, d: forward(th[0], d)  # noqa: E731
        truth = trapezoid_log_evidence(wrapped, (0.0,), (0.5,), design, 0.15, y, 4001)
        coarse = trapezoid_log_evidence(wrapped, (0.0,), (0.5,), design, 0.15, y, 2001)
        self.assertAlmostEqual(truth, coarse, delta=1e-9)
        self._check_unbiased(model, design, y, truth, 3000)

    def test_evidence_estimate_is_unbiased_two_parameters(self) -> None:
        """The same check for the two-parameter decay model (2-D quadrature)."""
        model = decay_model()
        design = (0.0, 1.0, 2.0)
        y = (1.45, 0.95, 0.55)

        def forward(theta: Sequence[float], d: float) -> float:
            """Return ``theta_0 exp(-theta_1 d)``.

            References:
                [EQ-DES-NOED-001]. No mathematical equation is evaluated.

            """
            return theta[0] * math.exp(-theta[1] * d)

        args = ((1.5, 0.5), (0.3, 0.15), design, 0.2, y)
        truth = trapezoid_log_evidence(forward, *args, 601)
        self.assertAlmostEqual(
            truth, trapezoid_log_evidence(forward, *args, 401), delta=1e-9
        )
        self._check_unbiased(model, design, y, truth, 3000, jacobian=decay_gradient)

    def _check_unbiased(
        self,
        model: NonlinearExperimentModel,
        design: Sequence[float],
        y: Sequence[float],
        log_truth: float,
        replications: int,
        jacobian: Callable[[Sequence[float], float], Sequence[float]] | None = None,
    ) -> None:
        """Check ``E[w] = Z`` and the variance reduction for one reading.

        Args:
            model: Experiment model.
            design: Design points.
            y: Reading.
            log_truth: ``ln Z`` by quadrature.
            replications: Number of independent inner estimates.
            jacobian: Optional analytic gradient for the fit.

        References:
            [EQ-MEAS-DES-101]. Quadrature, an independent route.

        """
        fit = laplace_proposal(model, design, y, jacobian=jacobian)
        self.assertTrue(fit.converged)
        rng = random.Random(77)
        p = model.dimension
        for proposal in (fit, prior_proposal(model)):
            ratios = []
            logs = []
            sizes = []
            for _ in range(replications):
                draws = [[rng.gauss(0.0, 1.0) for _ in range(p)] for _ in range(4)]
                ev = importance_evidence(model, design, y, proposal, draws)
                ratios.append(math.exp(ev.log_evidence - log_truth))
                logs.append(ev.log_evidence - log_truth)
                sizes.append(ev.effective_sample_size)
                self.assertLessEqual(ev.effective_sample_size, 4.0 + 1e-9)
            mean = sum(ratios) / replications
            sd = math.sqrt(sum((r - mean) ** 2 for r in ratios) / (replications - 1))
            z = (mean - 1.0) / (sd / math.sqrt(replications))
            self.assertLess(abs(z), 4.0, msg=(proposal.iterations, mean, sd))
            if proposal is fit:
                laplace_log_bias = sum(logs) / replications
                laplace_sd = sd
            else:
                prior_log_bias = sum(logs) / replications
                prior_sd = sd
        # fewer samples are needed: smaller bias of the log and smaller spread
        self.assertLess(abs(laplace_log_bias), abs(prior_log_bias))
        self.assertLess(laplace_sd, prior_sd)


class StudyTests(unittest.TestCase):
    """Bias and variance over seeded repetitions, and validation."""

    def test_bias_and_variance_reduction(self) -> None:
        """The Laplace inner loop lowers the bias and the variance of the gain."""
        model = exponential_decay_model(
            amplitude=2.0, log_rate_mean=0.0, log_rate_std=0.5, noise_std=0.15
        )

        def forward(theta: float, d: float) -> float:
            """Return ``2 exp(-exp(theta) d)``.

            References:
                [EQ-DES-NOED-005]. No mathematical equation is evaluated.

            """
            return 2.0 * math.exp(-math.exp(theta) * d)

        exact = hermite_gain(forward, 0.0, 0.5, STUDY_DESIGN, 0.15, 16, 60)
        coarse = hermite_gain(forward, 0.0, 0.5, STUDY_DESIGN, 0.15, 12, 50)
        self.assertAlmostEqual(exact, coarse, delta=1e-4)
        study = importance_reduction_study(
            model,
            STUDY_DESIGN,
            outer=40,
            inner=4,
            repetitions=30,
            reference=exact,
            seed=11,
        )
        prior, laplace = study.rows
        self.assertEqual((prior.name, laplace.name), ("prior", "laplace"))
        assert prior.bias is not None and laplace.bias is not None
        self.assertGreater(prior.bias, 4.0 * prior.mean_mcse)
        self.assertLess(abs(laplace.bias), abs(prior.bias) / 4.0)
        self.assertLess(laplace.variance_ratio, 0.25)
        self.assertLess(
            laplace.variance_ratio
            + 3.0 * laplace.log_ratio_se * laplace.variance_ratio,
            1.0,
        )
        self.assertGreater(
            laplace.mean_effective_sample_size, prior.mean_effective_sample_size
        )
        self.assertEqual(prior.variance_ratio, 1.0)
        self.assertEqual(prior.log_ratio_se, 0.0)

    def test_validation(self) -> None:
        """Wrong inputs raise."""
        model = decay_model()
        with self.assertRaises(ValueError):
            nested_eig_importance(model, (1.0,), outer=1)
        with self.assertRaises(ValueError):
            nested_eig_importance(model, (1.0,), proposal="uniform")
        with self.assertRaises(ValueError):
            laplace_proposal(model, (1.0,), (1.0, 2.0))
        with self.assertRaises(ValueError):
            laplace_proposal(model, (1.0,), (1.0,), inflation=0.5)
        with self.assertRaises(ValueError):
            importance_reduction_study(model, (1.0,), repetitions=2)
        with self.assertRaises(ValueError):
            importance_evidence(model, (1.0,), (1.0,), prior_proposal(model), [])
        with self.assertRaises(TypeError):
            prior_proposal(object())  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
