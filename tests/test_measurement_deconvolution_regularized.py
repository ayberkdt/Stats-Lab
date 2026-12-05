"""Tests for regularized deconvolution, the Wiener filter and an uncertain operator.

No roadmap fixture prints values for these methods, so every expected number
is an analytic or exact-arithmetic result recomputed here without the code
under test (exact rational linear algebra for a small case, a dense Bayesian
posterior for the Wiener filter, central finite differences for the
sensitivity of the estimate), and Monte Carlo is only an independent check
within a few Monte Carlo standard errors with fixed seeds.

References:
    [EQ-MEAS-SIG-060], [EQ-MEAS-SIG-061], [EQ-MEAS-SIG-062],
    [EQ-MEAS-SIG-063].

"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction

from uncertis.measurement import (
    circulant_matrix,
    convolution_matrix,
    regularized_deconvolution,
    tikhonov_deconvolution,
    uncertain_operator_deconvolution,
    wiener_deconvolution,
)
from uncertis.numerics.linalg import (
    cholesky,
    inverse_spd,
    matmul,
    matvec,
    solve_spd,
    transpose,
)


def toeplitz(h: tuple[float, ...], n: int) -> list[list[float]]:
    """Return the causal convolution matrix built here, not by the library.

    Args:
        h: Impulse response.
        n: Record length.

    Returns:
        ``H[i][j] = h[i - j]``.

    References:
        [EQ-MEAS-SIG-060].

    """
    return [
        [h[i - j] if 0 <= i - j < len(h) else 0.0 for j in range(n)] for i in range(n)
    ]


def exact_inverse(matrix: list[list[Fraction]]) -> list[list[Fraction]]:
    """Return the inverse by Gauss-Jordan elimination in rational arithmetic.

    Args:
        matrix: Square matrix of fractions.

    Returns:
        The exact inverse.

    References:
        [EQ-MEAS-SIG-060].

    """
    n = len(matrix)
    aug = [
        list(row) + [Fraction(int(i == j)) for j in range(n)]
        for i, row in enumerate(matrix)
    ]
    for col in range(n):
        pivot = next(r for r in range(col, n) if aug[r][col] != 0)
        aug[col], aug[pivot] = aug[pivot], aug[col]
        scale = aug[col][col]
        aug[col] = [v / scale for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [a - factor * b for a, b in zip(aug[r], aug[col], strict=True)]
    return [row[n:] for row in aug]


def exact_matmul(
    a: list[list[Fraction]], b: list[list[Fraction]]
) -> list[list[Fraction]]:
    """Return the product of two fraction matrices.

    Args:
        a: Left factor.
        b: Right factor.

    Returns:
        ``a b``.

    References:
        [EQ-MEAS-SIG-060].

    """
    return [
        [sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))]
        for i in range(len(a))
    ]


def exact_transpose(a: list[list[Fraction]]) -> list[list[Fraction]]:
    """Return the transpose of a fraction matrix.

    Args:
        a: Matrix.

    Returns:
        ``a'``.

    References:
        [EQ-MEAS-SIG-060].

    """
    return [list(col) for col in zip(*a, strict=True)]


def gcv_value(
    h: tuple[float, ...], y: tuple[float, ...], lam: float, sigma: float
) -> float:
    """Return ``||r||^2 / (m - trace(Hat))^2`` in whitened units from the hat matrix.

    Args:
        h: Impulse response.
        y: Data.
        lam: Parameter in whitened units.
        sigma: Noise standard deviation.

    Returns:
        The generalized cross-validation function of the closed form.

    References:
        [EQ-MEAS-SIG-060].

    """
    n = len(y)
    hw = [[v / sigma for v in row] for row in toeplitz(h, n)]
    yw = [v / sigma for v in y]
    gram = matmul(transpose(hw), hw)
    normal = tuple(
        tuple(gram[i][j] + (lam * lam if i == j else 0.0) for j in range(n))
        for i in range(n)
    )
    hat = matmul(hw, matmul(inverse_spd(normal), transpose(hw)))
    resid = [yw[i] - matvec(hat, tuple(yw))[i] for i in range(n)]
    trace = sum(hat[i][i] for i in range(n))
    return sum(r * r for r in resid) / (n - trace) ** 2


class RegularizedDeconvolutionTests(unittest.TestCase):
    """Estimate, covariance, bias and parameter choice for a small case."""

    h = (1.0, 0.5, 0.25)
    x = (1.0, -0.5, 2.0)
    sigma = 0.5
    lam = 0.7

    def test_exact_rational_closed_form_n3(self) -> None:
        """Estimate, G S G', R and bias equal exact rational arithmetic (rel 1e-12)."""
        h = [Fraction(1), Fraction(1, 2), Fraction(1, 4)]
        n = 3
        hm = [
            [h[i - j] if 0 <= i - j < 3 else Fraction(0) for j in range(n)]
            for i in range(n)
        ]
        sigma2 = Fraction(1, 4)
        lam2 = Fraction(49, 100)
        x = [Fraction(1), Fraction(-1, 2), Fraction(2)]
        y_exact = [
            sum(hm[i][j] * x[j] for j in range(n)) + Fraction(i + 1, 10)
            for i in range(n)
        ]
        gram = exact_matmul(exact_transpose(hm), hm)
        normal = [
            [gram[i][j] / sigma2 + (lam2 if i == j else 0) for j in range(n)]
            for i in range(n)
        ]
        gain = exact_matmul(
            exact_inverse(normal),
            [[v / sigma2 for v in row] for row in exact_transpose(hm)],
        )
        est = [sum(gain[i][k] * y_exact[k] for k in range(n)) for i in range(n)]
        cov = exact_matmul(
            exact_matmul(
                gain,
                [
                    [sigma2 if i == j else Fraction(0) for j in range(n)]
                    for i in range(n)
                ],
            ),
            exact_transpose(gain),
        )
        res = exact_matmul(gain, hm)
        bias = [sum(res[i][k] * x[k] for k in range(n)) - x[i] for i in range(n)]
        out = regularized_deconvolution(
            self.h,
            tuple(float(v) for v in y_exact),
            true_signal=self.x,
            sigma=self.sigma,
            regularization=self.lam,
        )
        d = out.deconvolution
        for i in range(n):
            self.assertAlmostEqual(d.estimate[i] / float(est[i]), 1.0, delta=1e-12)
            self.assertAlmostEqual(out.bias[i] - float(bias[i]), 0.0, delta=1e-12)  # type: ignore[index]
            for j in range(n):
                self.assertAlmostEqual(
                    d.covariance[i][j],
                    float(cov[i][j]),
                    delta=1e-12 * abs(float(cov[i][j])) + 1e-15,
                )
                self.assertAlmostEqual(
                    d.resolution[i][j], float(res[i][j]), delta=1e-12
                )
        total = float(sum(cov[i][i] for i in range(n)))
        self.assertAlmostEqual(out.sampling_variance / total, 1.0, delta=1e-12)
        sq = float(sum(b * b for b in bias))
        self.assertAlmostEqual(out.squared_bias / sq, 1.0, delta=1e-12)  # type: ignore[operator]
        self.assertAlmostEqual(out.mean_squared_error / (total + sq), 1.0, delta=1e-12)  # type: ignore[operator]

    def test_simulation_mean_covariance_and_mse(self) -> None:
        """Seeded draws reproduce the mean R x, the covariance and the MSE."""
        rng = random.Random(20261203)
        h = (1.0, 0.8, 0.5, 0.2)
        n = 6
        x = (1.0, 2.0, 1.5, -1.0, 0.5, 0.0)
        sigma = 0.3
        lam = 1.2
        hm = toeplitz(h, n)
        clean = matvec(tuple(tuple(r) for r in hm), x)
        first = regularized_deconvolution(
            h, clean, true_signal=x, sigma=sigma, regularization=lam
        )
        d = first.deconvolution
        draws = 2500
        sums = [0.0] * n
        sq = [[0.0] * n for _ in range(n)]
        sse = 0.0
        estimates = []
        for _ in range(draws):
            y = tuple(c + rng.gauss(0.0, sigma) for c in clean)
            est = regularized_deconvolution(
                h, y, sigma=sigma, regularization=lam
            ).deconvolution.estimate
            estimates.append(est)
        mean_exact = matvec(d.resolution, x)
        for i in range(n):
            sums[i] = sum(e[i] for e in estimates) / draws
        for e in estimates:
            sse += sum((e[i] - x[i]) ** 2 for i in range(n))
            for i in range(n):
                for j in range(n):
                    sq[i][j] += (e[i] - mean_exact[i]) * (e[j] - mean_exact[j]) / draws
        for i in range(n):
            mcse = math.sqrt(d.covariance[i][i] / draws)
            self.assertLess(abs(sums[i] - mean_exact[i]), 4 * mcse)
            var_mcse = d.covariance[i][i] * math.sqrt(2.0 / draws)
            self.assertLess(abs(sq[i][i] - d.covariance[i][i]), 4 * var_mcse)
        var_total = sum(d.covariance[i][i] for i in range(n))
        sample_mse = sse / draws
        self.assertAlmostEqual(
            first.mean_squared_error, var_total + first.squared_bias, delta=1e-12
        )  # type: ignore[arg-type]
        # The per-draw squared error has variance at most 2 tr(C^2) + 4 b'Cb.
        cm = d.covariance
        tr2 = sum(cm[i][j] ** 2 for i in range(n) for j in range(n))
        bc = sum(
            first.bias[i] * cm[i][j] * first.bias[j] for i in range(n) for j in range(n)
        )  # type: ignore[index]
        mcse_mse = math.sqrt((2 * tr2 + 4 * bc) / draws)
        self.assertLess(abs(sample_mse - first.mean_squared_error), 4 * mcse_mse)  # type: ignore[operator]

    def test_gcv_choice_minimizes_closed_form_gcv(self) -> None:
        """The chosen parameter minimizes the independently computed GCV function."""
        h, y, sigma = self.smoothing_case(20, 0.2)
        out = regularized_deconvolution(
            h, y, sigma=sigma, method="generalized_cross_validation"
        )
        self.assertEqual(out.deconvolution.flags, ())
        lam = out.deconvolution.regularization
        chosen = gcv_value(h, y, lam, sigma)
        grid = [10 ** (-2 + 0.05 * k) for k in range(121)]
        best = min(gcv_value(h, y, g, sigma) for g in grid)
        self.assertLessEqual(chosen, best * (1.0 + 1e-6))
        self.assertEqual(out.deconvolution.method, "generalized_cross_validation")

    def test_gcv_minimum_below_the_grid_is_flagged(self) -> None:
        """A flat curve whose minimum lies below the singular values is flagged."""
        h, y, sigma = self.smoothing_case(20, 0.05)
        out = regularized_deconvolution(
            h, y, sigma=sigma, method="generalized_cross_validation"
        )
        self.assertIn("gcv_minimum_at_grid_boundary", out.deconvolution.flags)

    @staticmethod
    def smoothing_case(
        n: int, sigma: float
    ) -> tuple[tuple[float, ...], tuple[float, ...], float]:
        """Return a first-order smoothing operator, a boxcar and seeded data.

        Args:
            n: Record length.
            sigma: Noise standard deviation.

        Returns:
            Impulse response ``(1 - a) a^k`` with ``a = 0.9``, noisy data and
            ``sigma``.

        References:
            [EQ-MEAS-SIG-060].

        """
        rng = random.Random(7)
        h = tuple(0.1 * 0.9**k for k in range(n))
        x = tuple(1.0 if 5 <= i < 12 else 0.0 for i in range(n))
        clean = matvec(tuple(tuple(r) for r in toeplitz(h, n)), x)
        return h, tuple(c + rng.gauss(0.0, sigma) for c in clean), sigma

    def test_discrepancy_choice_attains_noise_norm(self) -> None:
        """The whitened residual norm equals sqrt(m) at the chosen parameter (1e-6)."""
        rng = random.Random(11)
        h = (1.0, 0.9, 0.6, 0.3)
        n = 12
        x = tuple(math.sin(2 * math.pi * i / n) + 0.5 for i in range(n))
        sigma = 0.1
        clean = matvec(tuple(tuple(r) for r in toeplitz(h, n)), x)
        y = tuple(c + rng.gauss(0.0, sigma) for c in clean)
        out = regularized_deconvolution(
            h, y, sigma=sigma, method="discrepancy_principle"
        )
        lam = out.deconvolution.regularization
        hw = [[v / sigma for v in row] for row in toeplitz(h, n)]
        gram = matmul(transpose(hw), hw)
        normal = tuple(
            tuple(gram[i][j] + (lam * lam if i == j else 0.0) for j in range(n))
            for i in range(n)
        )
        est = solve_spd(normal, matvec(transpose(hw), tuple(v / sigma for v in y)))
        resid = math.sqrt(
            sum((a - b / sigma) ** 2 for a, b in zip(matvec(hw, est), y, strict=True))
        )
        self.assertAlmostEqual(resid / math.sqrt(n), 1.0, delta=1e-6)


def circulant_from_spectrum(
    spectrum: tuple[float, ...],
) -> tuple[tuple[float, ...], ...]:
    """Return the circulant covariance with the given symmetric eigenvalues.

    Args:
        spectrum: Eigenvalues ``S_k = S_(N-k)``.

    Returns:
        The matrix with first column ``c_j = (1/N) sum_k S_k cos(2 pi j k / N)``.

    References:
        [EQ-MEAS-SIG-061].

    """
    n = len(spectrum)
    col = [
        sum(spectrum[k] * math.cos(2 * math.pi * j * k / n) for k in range(n)) / n
        for j in range(n)
    ]
    return tuple(tuple(col[(i - j) % n] for j in range(n)) for i in range(n))


class WienerTests(unittest.TestCase):
    """Wiener filter against Tikhonov, a dense Bayesian posterior and simulation."""

    def test_white_priors_equal_tikhonov_n8_and_n12(self) -> None:
        """White priors: the Wiener estimate is Tikhonov at lambda = 1/sigma_x."""
        rng = random.Random(3)
        for n in (8, 12):
            h = (1.0, 0.7, 0.3)
            sx, sn = 1.7, 0.4
            y = tuple(rng.gauss(0.0, 2.0) for _ in range(n))
            wiener = wiener_deconvolution(h, y, sx * sx, sn * sn)
            tik = tikhonov_deconvolution(
                circulant_matrix(h, n), y, sigma=sn, regularization=1.0 / sx
            )
            for a, b in zip(wiener.estimate, tik.estimate, strict=True):
                self.assertAlmostEqual(a, b, delta=1e-10 * (1.0 + abs(b)))
            # The posterior variance is the diagonal of (H'H/sn^2 + I/sx^2)^-1.
            self.assertAlmostEqual(
                wiener.sampling_variance,
                sum(tik.covariance[i][i] for i in range(n)) / n,
                delta=1e-10,
            )
            hm = tuple(tuple(r) for r in circulant_matrix(h, n))
            gram = matmul(transpose(hm), hm)
            post = inverse_spd(
                tuple(
                    tuple(
                        gram[i][j] / sn**2 + (1 / sx**2 if i == j else 0.0)
                        for j in range(n)
                    )
                    for i in range(n)
                )
            )
            self.assertAlmostEqual(
                wiener.posterior_variance,
                sum(post[i][i] for i in range(n)) / n,
                delta=1e-10,
            )

    def test_coloured_spectra_equal_dense_bayesian_posterior(self) -> None:
        """Coloured spectra: filter, bias and variances equal the dense route."""
        n = 10
        h = (0.9, 0.4, -0.2)
        sx = tuple(2.0 / (1.0 + min(k, n - k) ** 2) for k in range(n))
        sn = tuple(0.05 * (1.0 + 0.3 * min(k, n - k)) for k in range(n))
        rng = random.Random(5)
        y = tuple(rng.gauss(0.0, 1.0) for _ in range(n))
        out = wiener_deconvolution(h, y, sx, sn)
        cm = tuple(tuple(r) for r in circulant_matrix(h, n))
        cx, cn = circulant_from_spectrum(sx), circulant_from_spectrum(sn)
        cov_y = matmul(matmul(cm, cx), transpose(cm))
        cov_y = tuple(tuple(cov_y[i][j] + cn[i][j] for j in range(n)) for i in range(n))
        gain = matmul(matmul(cx, transpose(cm)), inverse_spd(cov_y))
        dense = matvec(gain, y)
        for a, b in zip(out.estimate, dense, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-10)
        sampling = matmul(matmul(gain, cn), transpose(gain))
        self.assertAlmostEqual(
            out.sampling_variance,
            sum(sampling[i][i] for i in range(n)) / n,
            delta=1e-12,
        )
        posterior = matmul(gain, matmul(cm, cx))
        post_cov = tuple(
            tuple(cx[i][j] - posterior[i][j] for j in range(n)) for i in range(n)
        )
        self.assertAlmostEqual(
            out.posterior_variance,
            sum(post_cov[i][i] for i in range(n)) / n,
            delta=1e-12,
        )
        x = tuple(math.cos(i) for i in range(n))
        resolution = matmul(gain, cm)
        bias = [sum(resolution[i][k] * x[k] for k in range(n)) - x[i] for i in range(n)]
        for a, b in zip(out.bias_at(x), bias, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-12)

    def test_simulated_posterior_error_within_mcse(self) -> None:
        """Seeded prior draws give a squared error of N posterior variances."""
        rng = random.Random(99)
        n = 8
        h = (1.0, 0.6)
        sx, sn = 1.5, 0.5
        draws = 3000
        total = []
        for _ in range(draws):
            x = tuple(rng.gauss(0.0, sx) for _ in range(n))
            clean = matvec(tuple(tuple(r) for r in circulant_matrix(h, n)), x)
            y = tuple(c + rng.gauss(0.0, sn) for c in clean)
            est = wiener_deconvolution(h, y, sx * sx, sn * sn).estimate
            total.append(sum((e - v) ** 2 for e, v in zip(est, x, strict=True)))
        expected = (
            n * wiener_deconvolution(h, (0.0,) * n, sx * sx, sn * sn).posterior_variance
        )
        mean = sum(total) / draws
        sd = math.sqrt(sum((t - mean) ** 2 for t in total) / (draws - 1))
        self.assertLess(abs(mean - expected), 4 * sd / math.sqrt(draws))

    def test_refusals(self) -> None:
        """Asymmetric spectrum, zero noise spectrum and long response are refused."""
        y = (1.0, 2.0, 3.0, 4.0)
        with self.assertRaises(ValueError):
            wiener_deconvolution((1.0,), y, (1.0, 2.0, 3.0, 4.0), 1.0)
        with self.assertRaises(ValueError):
            wiener_deconvolution((1.0,), y, 1.0, 0.0)
        with self.assertRaises(ValueError):
            wiener_deconvolution((1.0,) * 5, y, 1.0, 1.0)
        with self.assertRaises(ValueError):
            circulant_matrix((1.0,) * 5, 4)

    def test_circulant_matrix_matches_circular_convolution(self) -> None:
        """The matrix applies the circular convolution computed from its definition."""
        h = (1.0, 2.0, 3.0)
        x = (1.0, -1.0, 0.5, 2.0, 0.0)
        out = matvec(circulant_matrix(h, 5), x)
        for i in range(5):
            self.assertAlmostEqual(
                out[i], sum(h[k] * x[(i - k) % 5] for k in range(3)), delta=1e-14
            )


def fixed_lambda_estimate(
    h: tuple[float, ...], y: tuple[float, ...], sigma: float, lam: float
) -> tuple[float, ...]:
    """Return ``(H'H/s^2 + lam^2 I)^-1 H'y/s^2`` by a dense solve.

    Args:
        h: Impulse response.
        y: Data.
        sigma: Noise standard deviation.
        lam: Parameter in whitened units.

    Returns:
        The estimate.

    References:
        [EQ-MEAS-SIG-062].

    """
    n = len(y)
    hm = tuple(tuple(r) for r in toeplitz(h, n))
    gram = matmul(transpose(hm), hm)
    normal = tuple(
        tuple(gram[i][j] / sigma**2 + (lam * lam if i == j else 0.0) for j in range(n))
        for i in range(n)
    )
    return tuple(
        solve_spd(normal, tuple(v / sigma**2 for v in matvec(transpose(hm), y)))
    )


class UncertainOperatorTests(unittest.TestCase):
    """First-order propagation of the impulse-response covariance."""

    h = (1.0, 0.7, 0.4)
    n = 8
    sigma = 0.05
    lam = 0.4

    def data(self) -> tuple[float, ...]:
        """Return a noisy data record from a smooth signal.

        Returns:
            Data of length ``n``.

        References:
            [EQ-MEAS-SIG-062].

        """
        rng = random.Random(1)
        x = tuple(math.sin(0.7 * i) + 0.2 * i for i in range(self.n))
        clean = matvec(tuple(tuple(r) for r in toeplitz(self.h, self.n)), x)
        return tuple(c + rng.gauss(0.0, self.sigma) for c in clean)

    def test_jacobian_equals_central_differences(self) -> None:
        """The Jacobian equals central differences of the dense solve (rel 1e-7)."""
        y = self.data()
        u = ((0.01, 0.0, 0.0), (0.0, 0.01, 0.0), (0.0, 0.0, 0.01))
        out = uncertain_operator_deconvolution(
            self.h, u, y, sigma=self.sigma, regularization=self.lam
        )
        step = 1e-6
        for k in range(3):
            up = list(self.h)
            dn = list(self.h)
            up[k] += step
            dn[k] -= step
            plus = fixed_lambda_estimate(tuple(up), y, self.sigma, self.lam)
            minus = fixed_lambda_estimate(tuple(dn), y, self.sigma, self.lam)
            for i in range(self.n):
                fd = (plus[i] - minus[i]) / (2 * step)
                self.assertAlmostEqual(
                    out.jacobian[i][k], fd, delta=1e-7 * (1.0 + abs(fd))
                )

    def test_jacobian_with_full_noise_covariance_and_penalty(self) -> None:
        """The same check with a noise covariance and a first-difference penalty."""
        y = self.data()
        cov = tuple(
            tuple(0.0025 * (0.5 ** abs(i - j)) for j in range(self.n))
            for i in range(self.n)
        )
        u = ((0.01, 0.002, 0.0), (0.002, 0.01, 0.001), (0.0, 0.001, 0.01))
        out = uncertain_operator_deconvolution(
            self.h, u, y, covariance=cov, regularization=0.8, penalty="first_difference"
        )
        w = inverse_spd(cov)
        diff = tuple(
            tuple(-1.0 if j == i else 1.0 if j == i + 1 else 0.0 for j in range(self.n))
            for i in range(self.n - 1)
        )
        lt_l = matmul(transpose(diff), diff)

        def solve(hh: tuple[float, ...]) -> tuple[float, ...]:
            hm = tuple(tuple(r) for r in toeplitz(hh, self.n))
            base = matmul(matmul(transpose(hm), w), hm)
            normal = tuple(
                tuple(base[i][j] + 0.64 * lt_l[i][j] for j in range(self.n))
                for i in range(self.n)
            )
            return tuple(solve_spd(normal, matvec(matmul(transpose(hm), w), y)))

        step = 1e-6
        for k in range(3):
            up, dn = list(self.h), list(self.h)
            up[k] += step
            dn[k] -= step
            plus, minus = solve(tuple(up)), solve(tuple(dn))
            for i in range(self.n):
                fd = (plus[i] - minus[i]) / (2 * step)
                self.assertAlmostEqual(
                    out.jacobian[i][k], fd, delta=1e-6 * (1.0 + abs(fd))
                )

    def test_zero_operator_covariance_and_block_structure(self) -> None:
        """With U = 0 the total is the noise covariance; the joint is symmetric."""
        y = self.data()
        zero = ((0.0,) * 3,) * 3
        out = uncertain_operator_deconvolution(
            self.h, zero, y, sigma=self.sigma, regularization=self.lam
        )
        reference = regularized_deconvolution(
            self.h, y, sigma=self.sigma, regularization=self.lam
        )
        for i in range(self.n):
            for j in range(self.n):
                self.assertEqual(
                    out.total_covariance[i][j], reference.deconvolution.covariance[i][j]
                )
        u = ((0.01, 0.002, 0.0), (0.002, 0.01, 0.001), (0.0, 0.001, 0.01))
        full = uncertain_operator_deconvolution(
            self.h, u, y, sigma=self.sigma, regularization=self.lam
        )
        joint = full.joint_covariance
        size = self.n + 3
        self.assertEqual(len(joint), size)
        for i in range(size):
            for j in range(size):
                self.assertAlmostEqual(joint[i][j], joint[j][i], delta=1e-15)
        self.assertEqual(full.estimate, reference.deconvolution.estimate)
        chol = cholesky(tuple(tuple(r) for r in joint))
        self.assertEqual(len(chol), size)

    def test_chosen_parameter_is_flagged_as_held_fixed(self) -> None:
        """A data-chosen parameter carries the flag, a fixed one does not."""
        y = self.data()
        u = ((0.01, 0.0, 0.0), (0.0, 0.01, 0.0), (0.0, 0.0, 0.01))
        chosen = uncertain_operator_deconvolution(
            self.h, u, y, sigma=self.sigma, method="generalized_cross_validation"
        )
        self.assertIn("regularization_held_fixed", chosen.flags)
        fixed = uncertain_operator_deconvolution(
            self.h, u, y, sigma=self.sigma, regularization=self.lam
        )
        self.assertNotIn("regularization_held_fixed", fixed.flags)

    def test_refusals(self) -> None:
        """A long response and an invalid coefficient covariance are refused."""
        y = self.data()
        with self.assertRaises(ValueError):
            uncertain_operator_deconvolution(
                (1.0,) * 9, ((0.0,) * 9,) * 9, y, sigma=0.1, regularization=0.1
            )
        with self.assertRaises(ValueError):
            uncertain_operator_deconvolution(
                self.h,
                ((1.0, 0.5, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                y,
                sigma=0.1,
                regularization=0.1,
            )
        with self.assertRaises(ValueError):
            uncertain_operator_deconvolution(
                self.h,
                ((1.0, 2.0, 0.0), (2.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                y,
                sigma=0.1,
                regularization=0.1,
            )

    def test_monte_carlo_covariance_and_cross_covariance(self) -> None:
        """Seeded draws reproduce the total covariance and the cross-covariance."""
        rng = random.Random(2026)
        h_true = self.h
        n, sigma, lam = self.n, self.sigma, self.lam
        x = tuple(math.sin(0.7 * i) + 0.2 * i for i in range(n))
        clean = matvec(tuple(tuple(r) for r in toeplitz(h_true, n)), x)
        scale = 0.02
        u = tuple(
            tuple(scale * scale * (1.0 if i == j else 0.5) for j in range(3))
            for i in range(3)
        )
        chol = cholesky(u)
        out = uncertain_operator_deconvolution(
            h_true, u, clean, sigma=sigma, regularization=lam
        )
        draws = 6000
        est, coef = [], []
        for _ in range(draws):
            z = [rng.gauss(0.0, 1.0) for _ in range(3)]
            delta = [sum(chol[i][j] * z[j] for j in range(3)) for i in range(3)]
            h_hat = tuple(h_true[i] + delta[i] for i in range(3))
            y = tuple(c + rng.gauss(0.0, sigma) for c in clean)
            est.append(fixed_lambda_estimate(h_hat, y, sigma, lam))
            coef.append(tuple(delta))
        mean_est = [sum(e[i] for e in est) / draws for i in range(n)]
        zs = []
        for i in range(n):
            var = sum((e[i] - mean_est[i]) ** 2 for e in est) / (draws - 1)
            expected = out.total_covariance[i][i]
            zs.append((var - expected) / (expected * math.sqrt(2.0 / (draws - 1))))
            for k in range(3):
                cov = sum(
                    (e[i] - mean_est[i]) * c[k] for e, c in zip(est, coef, strict=True)
                ) / (draws - 1)
                target = out.cross_covariance[i][k]
                sd = math.sqrt(expected * u[k][k] + target**2) / math.sqrt(draws)
                self.assertLess(abs(cov - target), 4 * sd)
        self.assertLess(max(abs(z) for z in zs), 4.0)
        # The operator share is the dominant or a visible part of the variance.
        share = sum(out.operator_covariance[i][i] for i in range(n)) / sum(
            out.total_covariance[i][i] for i in range(n)
        )
        self.assertGreater(share, 0.05)
        self.assertLess(share, 0.99)

    def test_convolution_matrix_agrees_with_independent_toeplitz(self) -> None:
        """The library convolution matrix equals the matrix built in this file."""
        built = convolution_matrix(self.h, self.n)
        own = toeplitz(self.h, self.n)
        for i in range(self.n):
            for j in range(self.n):
                self.assertEqual(built[i][j], own[i][j])


if __name__ == "__main__":
    unittest.main()
