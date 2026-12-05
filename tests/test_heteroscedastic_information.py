"""Tests for the Fisher information of a heteroscedastic Gaussian model.

Package wp18i of the measurement roadmap, part two (ADR-0285, derived here, no
novelty claim). No roadmap fixture covers this package, so no identifier of
the form ``FX-NN-...`` is used. The oracles are named here:

- ``dense_gaussian_information``: the information of the joint Gaussian
  density ``N(mu(theta), Sigma(theta))``, ``I_ab = d_a mu' Sigma^-1 d_b mu +
  tr(Sigma^-1 d_a Sigma Sigma^-1 d_b Sigma) / 2``, with the derivatives of
  the mean vector and of the dense covariance matrix by the test's own
  five-point central differences and the matrix algebra by the test's own
  Gauss-Jordan routine;
- ``hand_constant_cv``: for ``sigma = c mu`` the information is
  ``(1 + 2 c^2) d mu d mu' / (c mu)^2`` summed over the readings, recomputed
  here from exact gradients;
- ``hand_scale``: ``n`` readings of ``N(theta, phi^2)`` have information
  ``diag(n / phi^2, 2 n / phi^2)``;
- ``homoscedastic``: ``J' R^-1 J`` with the noise fixed;
- ``log_density_difference``: the score against central differences of the
  log density, and by simulation (mean zero and covariance equal to the
  information, with standard errors from the sample of products);
- ``brute_force_design``: every ordered tuple of candidate points, with the
  test's own determinant and inverse.

References:
    [EQ-MEAS-DES-104], [EQ-MEAS-DES-105], [EQ-MEAS-DES-106],
    [EQ-MEAS-DES-107].

"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from collections.abc import Sequence

from uncertis.measurement.design import (
    HeteroscedasticModel,
    best_heteroscedastic_design,
    heteroscedastic_information,
    heteroscedastic_log_density,
    heteroscedastic_score,
    noise_of_mean,
    point_information,
    simulate_readings,
)

THETA = (1.3, 0.45)
CV = 0.2
POINTS = (0.0, 0.5, 1.0, 2.5, 4.0)


def decay(theta: Sequence[float], d: float) -> float:
    """Return ``theta_0 exp(-theta_1 d)``.

    Args:
        theta: Parameters (at least two).
        d: Design point.

    Returns:
        The decay curve.

    References:
        [EQ-MEAS-DES-105]. No mathematical equation is evaluated.

    """
    return theta[0] * math.exp(-theta[1] * d)


def decay_gradient(theta: Sequence[float], d: float) -> tuple[float, ...]:
    """Return the exact gradient of :func:`decay` in its first two arguments.

    Args:
        theta: Parameters.
        d: Design point.

    Returns:
        ``(exp(-theta_1 d), -theta_0 d exp(-theta_1 d))`` followed by zeros
        for any further parameter.

    References:
        [EQ-MEAS-DES-105]. No mathematical equation is evaluated.

    """
    e = math.exp(-theta[1] * d)
    return (e, -theta[0] * d * e, *([0.0] * (len(theta) - 2)))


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
        [EQ-MEAS-DES-104]. Textbook elimination, used as an independent
        route.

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
    """Return the determinant by Laplace expansion (small matrices).

    Args:
        matrix: Square matrix of size at most four.

    Returns:
        The determinant.

    References:
        [EQ-MEAS-DES-107]. Textbook cofactor expansion.

    """
    n = len(matrix)
    if n == 1:
        return matrix[0][0]
    total = 0.0
    for j in range(n):
        minor = [row[:j] + row[j + 1 :] for row in matrix[1:]]
        total += (-1) ** j * matrix[0][j] * determinant(minor)
    return total


def dense_gaussian_information(
    model: HeteroscedasticModel, theta: Sequence[float], design: Sequence[float]
) -> list[list[float]]:
    """Return the information of the joint Gaussian density by dense algebra.

    Args:
        model: Heteroscedastic model (only its ``mean`` and ``noise_sd``
            functions are used).
        theta: Parameter vector.
        design: Design points.

    Returns:
        ``I_ab = d_a mu' S^-1 d_b mu + tr(S^-1 d_a S S^-1 d_b S) / 2``, with
        ``S = diag(sigma^2)`` built as a dense matrix.

    References:
        [EQ-MEAS-DES-104]. The Gaussian information identity (classical, not
        read), used as an independent route.

    """
    p, n = len(theta), len(design)

    def mu_vec(t: Sequence[float]) -> list[float]:
        """Return the mean vector.

        References:
            [EQ-MEAS-DES-104]. No mathematical equation is evaluated.

        """
        return [model.mean(tuple(t), d) for d in design]

    def cov_mat(t: Sequence[float]) -> list[list[float]]:
        """Return the dense covariance matrix.

        References:
            [EQ-MEAS-DES-104]. No mathematical equation is evaluated.

        """
        s2 = [model.noise_sd(tuple(t), d) ** 2 for d in design]
        return [[s2[i] if i == j else 0.0 for j in range(n)] for i in range(n)]

    def shifted(i: int, delta: float) -> list[float]:
        """Return ``theta`` with coordinate ``i`` shifted.

        References:
            [EQ-MEAS-DES-104]. No mathematical equation is evaluated.

        """
        out = list(theta)
        out[i] += delta
        return out

    h = 1e-3
    d_mu = []
    d_cov = []
    for i in range(p):
        step = h * max(1.0, abs(theta[i]))
        d_mu.append(
            [
                (
                    8 * (mu_vec(shifted(i, step))[k] - mu_vec(shifted(i, -step))[k])
                    - (
                        mu_vec(shifted(i, 2 * step))[k]
                        - mu_vec(shifted(i, -2 * step))[k]
                    )
                )
                / (12 * step)
                for k in range(n)
            ]
        )
        plus, minus = cov_mat(shifted(i, step)), cov_mat(shifted(i, -step))
        plus2, minus2 = cov_mat(shifted(i, 2 * step)), cov_mat(shifted(i, -2 * step))
        d_cov.append(
            [
                [
                    (8 * (plus[r][c] - minus[r][c]) - (plus2[r][c] - minus2[r][c]))
                    / (12 * step)
                    for c in range(n)
                ]
                for r in range(n)
            ]
        )
    sigma = cov_mat(theta)
    inv_d_cov = [solve_dense(sigma, dc) for dc in d_cov]
    info = [[0.0] * p for _ in range(p)]
    for a in range(p):
        sol = solve_dense(sigma, [[v] for v in d_mu[a]])
        for b in range(p):
            mean_term = sum(d_mu[b][k] * sol[k][0] for k in range(n))
            trace = sum(
                inv_d_cov[a][r][c] * inv_d_cov[b][c][r]
                for r in range(n)
                for c in range(n)
            )
            info[a][b] = mean_term + 0.5 * trace
    return info


def constant_cv_model(exact: bool) -> HeteroscedasticModel:
    """Return the decay model with the noise ``sigma = CV mu``.

    Args:
        exact: Whether to give exact gradients.

    Returns:
        The heteroscedastic model of dimension two.

    References:
        [EQ-MEAS-DES-105]. No mathematical equation is evaluated.

    """

    def mean(theta: Sequence[float], d: float) -> float:
        """Return the decay mean.

        References:
            [EQ-MEAS-DES-105]. No mathematical equation is evaluated.

        """
        return decay(theta, d)

    def noise(theta: Sequence[float], d: float) -> float:
        """Return ``CV * mean``.

        References:
            [EQ-MEAS-DES-105]. No mathematical equation is evaluated.

        """
        return CV * decay(theta, d)

    def noise_gradient(theta: Sequence[float], d: float) -> tuple[float, ...]:
        """Return the exact gradient of the noise.

        References:
            [EQ-MEAS-DES-105]. No mathematical equation is evaluated.

        """
        return tuple(CV * v for v in decay_gradient(theta, d))

    if exact:
        return HeteroscedasticModel(
            mean, noise, 2, mean_gradient=decay_gradient, noise_gradient=noise_gradient
        )
    return HeteroscedasticModel(mean, noise, 2)


def three_parameter_model() -> HeteroscedasticModel:
    """Return a model with ``sigma = exp(theta_2 + 0.3 theta_1 d)``.

    The noise depends on a parameter of the mean and on its own parameter.

    Returns:
        The heteroscedastic model of dimension three.

    References:
        [EQ-MEAS-DES-104]. No mathematical equation is evaluated.

    """
    return HeteroscedasticModel(
        lambda th, d: th[0] + th[1] * d,
        lambda th, d: math.exp(th[2] + 0.3 * th[1] * d),
        3,
    )


class InformationTests(unittest.TestCase):
    """Closed forms, the dense Gaussian information and the limits."""

    def test_constant_cv_hand_information(self) -> None:
        """``sigma = c mu``: ``(1 + 2 c^2) g g' / (c mu)^2`` with exact gradients."""
        model = constant_cv_model(exact=True)
        info = heteroscedastic_information(model, THETA, POINTS)
        for a in range(2):
            for b in range(2):
                expected = sum(
                    (1 + 2 * CV**2)
                    * decay_gradient(THETA, d)[a]
                    * decay_gradient(THETA, d)[b]
                    / (CV * decay(THETA, d)) ** 2
                    for d in POINTS
                )
                self.assertAlmostEqual(
                    info.total[a][b], expected, delta=1e-12 * abs(expected)
                )
                mean_part = sum(
                    decay_gradient(THETA, d)[a]
                    * decay_gradient(THETA, d)[b]
                    / (CV * decay(THETA, d)) ** 2
                    for d in POINTS
                )
                self.assertAlmostEqual(
                    info.mean_part[a][b], mean_part, delta=1e-12 * abs(mean_part)
                )
                self.assertAlmostEqual(
                    info.variance_part[a][b],
                    2 * CV**2 * mean_part,
                    delta=1e-12 * abs(mean_part),
                )

    def test_scale_parameter_hand_information(self) -> None:
        """``n`` readings of ``N(theta, phi^2)``: ``diag(n / phi^2, 2 n / phi^2)``."""
        phi = 0.7
        model = HeteroscedasticModel(
            lambda th, d: th[0],
            lambda th, d: th[1],
            2,
            mean_gradient=lambda th, d: (1.0, 0.0),
            noise_gradient=lambda th, d: (0.0, 1.0),
        )
        n = 6
        info = heteroscedastic_information(model, (0.3, phi), (0.0,) * n)
        self.assertAlmostEqual(info.total[0][0], n / phi**2, delta=1e-12 * n / phi**2)
        self.assertAlmostEqual(
            info.total[1][1], 2 * n / phi**2, delta=1e-12 * 2 * n / phi**2
        )
        self.assertEqual(info.total[0][1], 0.0)
        self.assertEqual(info.total[1][0], 0.0)

    def test_dense_gaussian_information_matches(self) -> None:
        """The two parts sum to the dense joint-Gaussian information."""
        cases = [
            (constant_cv_model(exact=False), THETA),
            (
                noise_of_mean(
                    lambda th, d: th[0] + th[1] * d,
                    lambda mu, phi, d: math.sqrt(phi[0] ** 2 + (phi[1] * mu) ** 2),
                    mean_parameters=2,
                    noise_parameters=2,
                ),
                (2.0, 0.8, 0.3, 0.15),
            ),
            (three_parameter_model(), (1.0, 0.6, -1.2)),
        ]
        for model, theta in cases:
            design = (0.0, 0.5, 1.0, 2.5, 4.0, 1.0)
            info = heteroscedastic_information(model, theta, design)
            dense = dense_gaussian_information(model, theta, design)
            scale = max(abs(v) for row in dense for v in row)
            for a in range(model.dimension):
                for b in range(model.dimension):
                    self.assertAlmostEqual(
                        info.total[a][b], dense[a][b], delta=1e-8 * scale
                    )
                    self.assertAlmostEqual(
                        info.total[a][b],
                        info.mean_part[a][b] + info.variance_part[a][b],
                        delta=1e-14 * scale,
                    )

    def test_central_differences_match_exact_gradients(self) -> None:
        """The five-point gradient reproduces the exact one at 1e-8."""
        exact = heteroscedastic_information(constant_cv_model(True), THETA, POINTS)
        approx = heteroscedastic_information(constant_cv_model(False), THETA, POINTS)
        for a in range(2):
            for b in range(2):
                self.assertAlmostEqual(
                    approx.total[a][b],
                    exact.total[a][b],
                    delta=1e-8 * abs(exact.total[a][b]),
                )

    def test_homoscedastic_limit(self) -> None:
        """A noise independent of ``theta`` gives ``J' R^-1 J`` and no variance part."""
        s_of = lambda d: 0.3 + 0.1 * d  # noqa: E731
        for exact in (True, False):
            model = HeteroscedasticModel(
                decay,
                lambda th, d: s_of(d),
                2,
                mean_gradient=decay_gradient if exact else None,
            )
            info = heteroscedastic_information(model, THETA, POINTS)
            for a in range(2):
                for b in range(2):
                    expected = sum(
                        decay_gradient(THETA, d)[a]
                        * decay_gradient(THETA, d)[b]
                        / s_of(d) ** 2
                        for d in POINTS
                    )
                    tol = 1e-12 if exact else 1e-8
                    self.assertAlmostEqual(
                        info.total[a][b], expected, delta=tol * abs(expected)
                    )
                    self.assertEqual(info.variance_part[a][b], 0.0)

    def test_additive_over_points(self) -> None:
        """Repeats are independent readings: the information adds."""
        model = three_parameter_model()
        theta = (1.0, 0.6, -1.2)
        whole = heteroscedastic_information(model, theta, (0.5, 0.5, 2.0))
        one = point_information(model, theta, 0.5)
        two = point_information(model, theta, 2.0)
        for a in range(3):
            for b in range(3):
                parts = 2 * (one[0][a][b] + one[1][a][b]) + two[0][a][b] + two[1][a][b]
                self.assertAlmostEqual(
                    whole.total[a][b], parts, delta=1e-12 * (1 + abs(parts))
                )

    def test_validation(self) -> None:
        """Wrong inputs raise."""
        model = constant_cv_model(True)
        with self.assertRaises(ValueError):
            heteroscedastic_information(model, THETA, ())
        with self.assertRaises(ValueError):
            heteroscedastic_information(model, (1.0,), POINTS)
        with self.assertRaises(TypeError):
            heteroscedastic_information(object(), THETA, POINTS)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            HeteroscedasticModel(decay, lambda th, d: -1.0, 2).moments(THETA, 0.0)
        with self.assertRaises(ValueError):
            best_heteroscedastic_design(model, THETA, POINTS, 2, criterion="E")


class ScoreTests(unittest.TestCase):
    """The score against differences of the log density and by simulation."""

    def test_score_matches_log_density_differences(self) -> None:
        """The analytic score equals five-point differences of the log density."""
        model = three_parameter_model()
        theta = (1.0, 0.6, -1.2)
        design = (0.0, 0.5, 1.0, 2.5)
        y = simulate_readings(model, theta, design, random.Random(3))
        score = heteroscedastic_score(model, theta, design, y)
        for i in range(3):

            def f(x: float, index: int = i) -> float:
                """Return the log density with coordinate ``index`` set to ``x``.

                References:
                    [EQ-MEAS-DES-106]. No mathematical equation is evaluated.

                """
                moved = list(theta)
                moved[index] = x
                return heteroscedastic_log_density(model, moved, design, y)

            h = 1e-3
            fd = (
                8 * (f(theta[i] + h) - f(theta[i] - h))
                - (f(theta[i] + 2 * h) - f(theta[i] - 2 * h))
            ) / (12 * h)
            self.assertAlmostEqual(score[i], fd, delta=1e-7 * (1 + abs(fd)))

    def test_score_moments_by_simulation(self) -> None:
        """Mean zero and covariance ``I`` within four standard errors."""
        model = three_parameter_model()
        theta = (1.0, 0.6, -1.2)
        design = (0.0, 0.5, 1.0, 2.5)
        info = heteroscedastic_information(model, theta, design).total
        rng = random.Random(20261203)
        n = 6000
        scores = [
            heteroscedastic_score(
                model, theta, design, simulate_readings(model, theta, design, rng)
            )
            for _ in range(n)
        ]
        for a in range(3):
            values = [s[a] for s in scores]
            mean = sum(values) / n
            sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
            self.assertLess(abs(mean) / (sd / math.sqrt(n)), 4.0)
            for b in range(a, 3):
                products = [s[a] * s[b] for s in scores]
                m = sum(products) / n
                se = math.sqrt(sum((v - m) ** 2 for v in products) / (n - 1) / n)
                self.assertLess(
                    abs(m - info[a][b]) / se, 4.0, msg=(a, b, m, info[a][b])
                )


class DesignTests(unittest.TestCase):
    """Exhaustive D and A designs against brute force."""

    def brute_force(
        self,
        model: HeteroscedasticModel,
        theta: Sequence[float],
        runs: int,
        criterion: str,
    ) -> tuple[float, tuple[float, ...]]:
        """Return the best criterion value over all ordered tuples.

        Args:
            model: Heteroscedastic model.
            theta: Parameter vector.
            runs: Number of readings.
            criterion: ``"D"`` or ``"A"``.

        Returns:
            The best value and the sorted points of the first best tuple.

        References:
            [EQ-MEAS-DES-107]. Brute force with the test's own algebra.

        """
        cand = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0)
        best: tuple[float, tuple[float, ...]] | None = None
        for picks in itertools.product(cand, repeat=runs):
            dense = dense_gaussian_information(model, theta, picks)
            det = determinant(dense)
            if criterion == "D":
                value = math.log(det) if det > 1e-300 else -math.inf
            else:
                value = (
                    sum(
                        solve_dense(
                            dense,
                            [
                                [1.0 if i == j else 0.0 for j in range(len(dense))]
                                for i in range(len(dense))
                            ],
                        )[i][i]
                        for i in range(len(dense))
                    )
                    if det > 1e-300
                    else math.inf
                )
            better = best is None or (
                value > best[0] if criterion == "D" else value < best[0]
            )
            if better:
                best = (value, tuple(sorted(picks)))
        assert best is not None
        return best

    def test_best_design_matches_brute_force(self) -> None:
        """D and A designs equal the exhaustive search over ordered tuples."""
        cand = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0)
        for model in (constant_cv_model(False), constant_cv_model(True)):
            for criterion in ("D", "A"):
                got = best_heteroscedastic_design(
                    model, THETA, cand, 3, criterion=criterion
                )
                value, points = self.brute_force(model, THETA, 3, criterion)
                self.assertAlmostEqual(got.value, value, delta=1e-7 * (1 + abs(value)))
                self.assertEqual(tuple(sorted(got.points)), points)
                self.assertEqual(got.evaluated, math.comb(len(cand) + 2, 3))

    def test_heteroscedastic_design_differs_from_constant_noise(self) -> None:
        """A noise proportional to the mean changes the optimal design."""
        cand = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0)
        constant = HeteroscedasticModel(
            decay, lambda th, d: CV, 2, mean_gradient=decay_gradient
        )
        for criterion in ("D", "A"):
            hom = best_heteroscedastic_design(
                constant, THETA, cand, 4, criterion=criterion
            )
            het = best_heteroscedastic_design(
                constant_cv_model(True), THETA, cand, 4, criterion=criterion
            )
            self.assertNotEqual(hom.points, het.points)
        het_d = best_heteroscedastic_design(
            constant_cv_model(True), THETA, cand, 4, criterion="D"
        )
        self.assertEqual(het_d.points, (0.0, 0.0, 4.0, 4.0))

    def test_singular_designs_are_never_preferred(self) -> None:
        """With ``sigma = c mu`` one reading has rank one, two readings rank two."""
        cand = (0.0, 1.0)
        for criterion, bad in (("D", -math.inf), ("A", math.inf)):
            one = best_heteroscedastic_design(
                constant_cv_model(True), THETA, cand, 1, criterion=criterion
            )
            self.assertEqual(one.value, bad)
            two = best_heteroscedastic_design(
                constant_cv_model(True), THETA, cand, 2, criterion=criterion
            )
            self.assertTrue(math.isfinite(two.value))


if __name__ == "__main__":
    unittest.main()
