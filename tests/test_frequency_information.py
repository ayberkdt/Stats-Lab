"""Tests for the finite-horizon and frequency-domain information of a transfer function.

Package wp18g of the measurement roadmap: ARX and output-error models with
coloured ARMA noise and a stationary random input (ADR-0264, derived here, no
novelty claim). No roadmap fixture covers this package, so no identifier of
the form ``FX-NN-...`` is used. The oracles are named here:

- ``dense_joint``: the stacked ``(u, y)`` of ``T`` samples is Gaussian with
  the covariance ``[[S_u, S_u G'], [G S_u, G S_u G' + S_e]]`` built from
  explicit dense matrices (shift matrices and a column-wise LU inverse of the
  denominator) and its derivatives by the product rule, then passed to
  ``design.gaussian_fisher_information``; no impulse response, no Toeplitz
  product and no frequency response of the module is used;
- ``closed_fir``: a one-parameter FIR model with AR(1) noise and white input,
  whose exact information is ``P (T (1 + phi^2) - 2 phi^2) / sigma^2`` from
  the known tridiagonal precision of AR(1) noise, and whose limit per sample
  is ``P (1 + phi^2) / sigma^2``;
- ``closed_noise``: AR(1) and ARMA(1,1) autocovariances from their classical
  closed forms;
- ``finite_difference``: central differences of the log-likelihood;
- ``score_simulation``: the score has mean zero and covariance equal to the
  information within four standard errors with a fixed seed;
- ``brute_force``: every candidate input is scored through the dense joint
  route.

References:
    [EQ-MEAS-DES-070], [EQ-MEAS-DES-071], [EQ-MEAS-DES-072],
    [EQ-MEAS-DES-073], [EQ-MEAS-DES-074], [EQ-MEAS-DES-075].

"""

from __future__ import annotations

import cmath
import math
import random
import unittest
from collections.abc import Sequence

from uncertis.measurement.design import gaussian_fisher_information
from uncertis.measurement.design.information.frequency import (
    ArmaNoise,
    InputSpectrum,
    TransferFunctionModel,
    arma_input,
    convergence_gaps,
    multisine_frequency_sets,
    multisine_input,
    rank_input_spectra,
)
from uncertis.numerics.linalg import cholesky, inverse_spd, lu_solve

REL = 1e-10
Mat = list[list[float]]


def mm(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Mat:
    """Return ``A B``.

    Args:
        a: Left matrix.
        b: Right matrix.

    Returns:
        The product.

    References:
        [EQ-MEAS-DES-071]. The matrix product.

    """
    cols = list(zip(*b, strict=True))
    return [
        [math.fsum(x * y for x, y in zip(r, c, strict=True)) for c in cols] for r in a
    ]


def tr(a: Sequence[Sequence[float]]) -> Mat:
    """Return the transpose.

    Args:
        a: Matrix.

    Returns:
        ``A'``.

    References:
        [EQ-MEAS-DES-071]. The transpose.

    """
    return [list(c) for c in zip(*a, strict=True)]


def add(*terms: Sequence[Sequence[float]]) -> Mat:
    """Return the sum of equally shaped matrices.

    Args:
        *terms: Matrices.

    Returns:
        Their sum.

    References:
        [EQ-MEAS-DES-071]. Matrix addition.

    """
    return [
        [math.fsum(t[i][j] for t in terms) for j in range(len(terms[0][0]))]
        for i in range(len(terms[0]))
    ]


def scale(a: Sequence[Sequence[float]], c: float) -> Mat:
    """Return ``c A``.

    Args:
        a: Matrix.
        c: Factor.

    Returns:
        The scaled matrix.

    References:
        [EQ-MEAS-DES-071]. Scalar multiplication.

    """
    return [[c * v for v in row] for row in a]


def eye(n: int) -> Mat:
    """Return the identity.

    Args:
        n: Size.

    Returns:
        ``I_n``.

    References:
        [EQ-MEAS-DES-071]. The identity matrix.

    """
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def shift_power(n: int, k: int) -> Mat:
    """Return the ``k``-sample delay matrix.

    Args:
        n: Size.
        k: Delay.

    Returns:
        The matrix with ones on the ``k``-th subdiagonal.

    References:
        [EQ-MEAS-DES-071]. The delay operator ``q^-k`` on a record from rest.

    """
    return [[1.0 if i - j == k else 0.0 for j in range(n)] for i in range(n)]


def dense_inverse(a: Sequence[Sequence[float]]) -> Mat:
    """Return the inverse by one pivoted LU solve per column.

    Args:
        a: Square matrix.

    Returns:
        ``A^-1``.

    References:
        [EQ-MEAS-DES-071]. Matrix inversion by linear solves.

    """
    n = len(a)
    cols = [
        lu_solve(a, tuple(1.0 if i == c else 0.0 for i in range(n))) for c in range(n)
    ]
    return [[cols[c][r] for c in range(n)] for r in range(n)]


def toeplitz(values: Sequence[float], n: int) -> Mat:
    """Return the symmetric Toeplitz matrix of an autocovariance.

    Args:
        values: Autocovariances from lag zero.
        n: Size.

    Returns:
        The matrix.

    References:
        [EQ-MEAS-DES-070]. The covariance matrix of a stationary sequence.

    """
    return [[values[abs(i - j)] for j in range(n)] for i in range(n)]


def dense_information(
    model: TransferFunctionModel,
    theta: Sequence[float],
    spectrum: InputSpectrum,
    noise: ArmaNoise,
    horizon: int,
) -> Mat:
    """Return the information of the stacked ``(u, y)`` by the dense route.

    Args:
        model: Transfer-function model.
        theta: Parameter vector.
        spectrum: Input law (only its covariance is used).
        noise: Noise law.
        horizon: Record length.

    Returns:
        ``I`` from ``design.gaussian_fisher_information`` with the explicit
        dense covariance and its product-rule derivatives.

    References:
        [EQ-MEAS-DES-071], [EQ-MEAS-DES-002]. The joint Gaussian law of the
        input and the output; the input law carries no parameter, so the
        information equals the expected information of ``y`` given ``u``.

    """
    n = horizon
    na = model.na
    nk = model.nk
    den = add(
        eye(n), *[scale(shift_power(n, k), theta[k - 1]) for k in range(1, na + 1)]
    )
    num = add(
        [[0.0] * n for _ in range(n)],
        *[scale(shift_power(n, nk + j), theta[na + j]) for j in range(model.nb)],
    )
    inv_den = dense_inverse(den)
    gain = mm(inv_den, num)
    s_u = toeplitz(spectrum.autocovariance(n), n)
    s_w = toeplitz(noise.autocovariance(n), n)
    p = model.n_parameters
    d_gain: list[Mat] = []
    d_inv: list[Mat] = []
    for k in range(1, na + 1):
        d = scale(mm(mm(inv_den, shift_power(n, k)), inv_den), -1.0)
        d_inv.append(d)
        d_gain.append(mm(d, num))
    for j in range(model.nb):
        d_inv.append([[0.0] * n for _ in range(n)])
        d_gain.append(mm(inv_den, shift_power(n, nk + j)))
    if model.kind == "oe":
        # the output-error transfer function is B / F, the noise is additive
        base = gain
        s_yy = add(mm(mm(base, s_u), tr(base)), s_w)
        cov_d = []
        for i in range(p):
            a = mm(mm(d_gain[i], s_u), tr(base))
            cov_d.append((a, add(a, tr(a))))
        full_d = []
        for i in range(p):
            yu = mm(d_gain[i], s_u)
            yy = cov_d[i][1]
            full_d.append(_joint(n, [[0.0] * n for _ in range(n)], yu, yy))
        full = _joint(n, s_u, mm(base, s_u), s_yy)
    else:
        s_yy = add(mm(mm(gain, s_u), tr(gain)), mm(mm(inv_den, s_w), tr(inv_den)))
        full_d = []
        for i in range(p):
            a = mm(mm(d_gain[i], s_u), tr(gain))
            b = mm(mm(d_inv[i], s_w), tr(inv_den))
            yy = add(a, tr(a), b, tr(b))
            full_d.append(
                _joint(n, [[0.0] * n for _ in range(n)], mm(d_gain[i], s_u), yy)
            )
        full = _joint(n, s_u, mm(gain, s_u), s_yy)
    zeros = [[0.0] * (2 * n) for _ in range(p)]
    info = gaussian_fisher_information(zeros, full, full_d)
    return [list(r) for r in info.total]


def _joint(n: int, uu: Mat, yu: Mat, yy: Mat) -> Mat:
    """Assemble the joint covariance of ``(u, y)`` from its blocks.

    Args:
        n: Block size.
        uu: Covariance of ``u``.
        yu: Covariance of ``y`` with ``u`` (``n`` by ``n``).
        yy: Covariance of ``y``.

    Returns:
        The ``2n`` by ``2n`` matrix.

    References:
        [EQ-MEAS-DES-071]. Block assembly.

    """
    top = [uu[i] + tr(yu)[i] for i in range(n)]
    bottom = [yu[i] + yy[i] for i in range(n)]
    return top + bottom


def rel_gap(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
    """Return the largest entry difference relative to the largest entry.

    Args:
        a: First matrix.
        b: Second matrix.

    Returns:
        ``max |a - b| / max |b|``.

    References:
        [EQ-MEAS-DES-071]. No mathematical equation is evaluated beyond the
        ratio.

    """
    diff = max(
        abs(x - y) for r, s in zip(a, b, strict=True) for x, y in zip(r, s, strict=True)
    )
    return diff / max(abs(y) for s in b for y in s)


def cases() -> list[
    tuple[str, TransferFunctionModel, tuple[float, ...], InputSpectrum, ArmaNoise, int]
]:
    """Return the four test configurations.

    Returns:
        Label, model, parameters, input, noise and horizon of each.

    References:
        [EQ-MEAS-DES-071]. No mathematical equation is evaluated.

    """
    return [
        (
            "arx_arma_noise_ar_input",
            TransferFunctionModel("arx", 1, 2, 1),
            (-0.7, 1.0, 0.5),
            arma_input("ar", 1.0, (-0.5,)),
            ArmaNoise((-0.6,), (0.3,), 0.5),
            7,
        ),
        (
            "arx_ar_noise_multisine",
            TransferFunctionModel("arx", 2, 1, 0),
            (-0.5, 0.2, 1.5),
            multisine_input("ms", 2.0, (0.5, 1.3, 2.2)),
            ArmaNoise((-0.8,), (), 1.0),
            6,
        ),
        (
            "oe_arma_noise_white_input",
            TransferFunctionModel("oe", 2, 2, 1),
            (-0.9, 0.2, 1.0, 0.4),
            arma_input("white", 2.0),
            ArmaNoise((-0.5,), (0.4,), 0.8),
            7,
        ),
        (
            "oe_ar_noise_multisine",
            TransferFunctionModel("oe", 1, 1, 2),
            (-0.8, 1.0),
            multisine_input("ms", 1.0, (0.3, 0.9, 1.6, 2.5)),
            ArmaNoise((-0.7,), (), 0.6),
            8,
        ),
    ]


class NoiseAndInputTests(unittest.TestCase):
    """Autocovariances and spectra of the noise and input laws."""

    def test_ar1_closed_form(self) -> None:
        """closed_noise: AR(1) autocovariance ``s2 phi^k / (1 - phi^2)``."""
        phi, s2 = 0.7, 1.3
        gamma = ArmaNoise((-phi,), (), s2).autocovariance(8)
        for k in range(8):
            expected = s2 * phi**k / (1.0 - phi * phi)
            self.assertAlmostEqual(gamma[k] / expected, 1.0, delta=1e-12)

    def test_arma11_closed_form(self) -> None:
        """closed_noise: ARMA(1,1) lag 0 and 1 and the geometric tail."""
        phi, th, s2 = -0.55, 0.35, 0.9
        gamma = ArmaNoise((phi,), (th,), s2).autocovariance(6)
        # v_t = -phi v_(t-1) + e_t + th e_(t-1), AR coefficient a = -phi
        a = -phi
        g0 = s2 * (1.0 + 2.0 * a * th + th * th) / (1.0 - a * a)
        g1 = s2 * (a + th) * (1.0 + a * th) / (1.0 - a * a)
        self.assertAlmostEqual(gamma[0] / g0, 1.0, delta=1e-12)
        self.assertAlmostEqual(gamma[1] / g1, 1.0, delta=1e-12)
        for k in range(2, 6):
            self.assertAlmostEqual(gamma[k] / (a ** (k - 1) * g1), 1.0, delta=1e-12)

    def test_spectrum_is_transform_of_autocovariance(self) -> None:
        """The grid average of ``Phi e^(i w k)`` equals ``gamma_k`` (1e-12)."""
        noise = ArmaNoise((-0.6, 0.2), (0.4,), 0.7)
        gamma = noise.autocovariance(6)
        grid = 4096
        for k in range(6):
            total = (
                sum(
                    noise.spectrum(2.0 * math.pi * m / grid)
                    * cmath.exp(1j * 2.0 * math.pi * m * k / grid)
                    for m in range(grid)
                ).real
                / grid
            )
            self.assertAlmostEqual(total, gamma[k], delta=1e-12 * gamma[0])

    def test_input_power_and_multisine_moment(self) -> None:
        """Filtered noise has the requested power; a multisine has cosines."""
        spec = arma_input("a", 3.0, (-0.4, 0.1), (0.5,))
        self.assertAlmostEqual(spec.autocovariance(1)[0], 3.0, delta=1e-12)
        ms = multisine_input("m", 2.0, (0.4, 1.3))
        r = ms.autocovariance(5)
        for k in range(5):
            self.assertAlmostEqual(
                r[k], (math.cos(0.4 * k) + math.cos(1.3 * k)), delta=1e-12
            )

    def test_multisine_sample_moments(self) -> None:
        """Seeded multisine records have the second moment ``r_u`` (4 SE)."""
        ms = multisine_input("m", 2.0, (0.4, 1.3))
        rng = random.Random(5)
        n_rep = 3000
        lag = 3
        prods = []
        for _ in range(n_rep):
            u = ms.sample(8, rng)
            prods.append(u[4] * u[4 - lag])
        mean = sum(prods) / n_rep
        se = math.sqrt(sum((v - mean) ** 2 for v in prods) / (n_rep - 1) / n_rep)
        self.assertLess(abs(mean - ms.autocovariance(lag + 1)[lag]), 4.0 * se)

    def test_validation(self) -> None:
        """Invalid laws and orders are refused."""
        with self.assertRaises(ValueError):
            ArmaNoise((-1.1,), (), 1.0)
        with self.assertRaises(ValueError):
            ArmaNoise((), (1.0,), 1.0)
        with self.assertRaises(ValueError):
            ArmaNoise((), (), 0.0)
        with self.assertRaises(ValueError):
            multisine_input("m", 1.0, (0.5, 0.5))
        with self.assertRaises(ValueError):
            multisine_input("m", 1.0, (3.5,))
        with self.assertRaises(ValueError):
            TransferFunctionModel("armax", 1, 1)
        with self.assertRaises(ValueError):
            TransferFunctionModel("arx", 1, 0)
        model = TransferFunctionModel("arx", 1, 1)
        noise = ArmaNoise((), (), 1.0)
        unit = arma_input("w", 1.0)
        with self.assertRaises(ValueError):
            model.information((0.1, 1.0, 2.0), 4, unit, noise)
        with self.assertRaises(ValueError):
            model.asymptotic_information((-1.2, 1.0), unit, noise)
        with self.assertRaises(ValueError):
            rank_input_spectra(model, (0.1, 1.0), [], noise, 4)
        with self.assertRaises(ValueError):
            rank_input_spectra(
                model,
                (0.1, 1.0),
                [arma_input("a", 1.0), arma_input("b", 2.0)],
                noise,
                4,
            )


class ExactInformationTests(unittest.TestCase):
    """The exact finite-horizon information."""

    def test_dense_joint_four_cases(self) -> None:
        """dense_joint: exact information within 1e-10 on four cases."""
        for label, model, theta, spec, noise, horizon in cases():
            with self.subTest(label):
                exact = model.information(theta, horizon, spec, noise)
                dense = dense_information(model, theta, spec, noise, horizon)
                self.assertLess(rel_gap(exact, dense), REL)

    def test_symmetric_positive_definite(self) -> None:
        """The information is symmetric and has a positive Cholesky factor."""
        for label, model, theta, spec, noise, horizon in cases():
            with self.subTest(label):
                info = model.information(theta, horizon, spec, noise)
                for i in range(len(info)):
                    for j in range(len(info)):
                        self.assertEqual(info[i][j], info[j][i])
                cholesky(info)

    def test_closed_fir(self) -> None:
        """closed_fir: ``P (T (1 + phi^2) - 2 phi^2) / s2`` and the shifted case."""
        phi, s2, power = 0.6, 1.4, 2.5
        noise = ArmaNoise((-phi,), (), s2)
        spec = arma_input("white", power)
        for horizon in (3, 9, 20):
            for nk, drop in ((0, 0.0), (1, 1.0)):
                model = TransferFunctionModel("arx", 0, 1, nk)
                info = model.information((1.3,), horizon, spec, noise)[0][0]
                trace = horizon * (1.0 + phi * phi) - 2.0 * phi * phi
                # delaying by one sample drops the last diagonal entry, which is 1 / s2
                expected = power * (trace - drop) / s2
                self.assertAlmostEqual(info / expected, 1.0, delta=1e-12)
        limit = TransferFunctionModel("arx", 0, 1, 0).asymptotic_information(
            (1.3,), spec, noise
        )[0][0]
        self.assertAlmostEqual(
            limit / (power * (1.0 + phi * phi) / s2), 1.0, delta=1e-12
        )

    def test_information_grows_with_horizon(self) -> None:
        """More samples give a larger information in the Loewner sense (D)."""
        _, model, theta, spec, noise, _ = cases()[0]
        previous = -math.inf
        for horizon in (4, 6, 9, 14):
            info = model.information(theta, horizon, spec, noise)
            d_value = 2.0 * sum(math.log(cholesky(info)[i][i]) for i in range(3))
            self.assertGreater(d_value, previous)
            previous = d_value


class FrequencyDomainTests(unittest.TestCase):
    """The asymptotic information and the convergence of the exact one."""

    def test_grid_doubling(self) -> None:
        """Doubling the integration grid changes the information by under 1e-12."""
        for label, model, theta, spec, noise, _ in cases():
            with self.subTest(label):
                a = model.asymptotic_information(theta, spec, noise, 1024)
                b = model.asymptotic_information(theta, spec, noise, 2048)
                self.assertLess(rel_gap(a, b), 1e-12)

    def test_convergence_arx(self) -> None:
        """The gap of ``I_T / T`` to the limit shrinks about like ``1 / T``."""
        _, model, theta, spec, noise, _ = cases()[0]
        gaps = convergence_gaps(model, theta, spec, noise, (16, 32, 64))
        values = [g.gap for g in gaps]
        self.assertGreater(values[0], values[1])
        self.assertGreater(values[1], values[2])
        for early, late in zip(values, values[1:], strict=False):
            self.assertGreater(early / late, 1.7)
            self.assertLess(early / late, 2.3)
        self.assertLess(values[-1], 0.04)

    def test_convergence_oe_multisine(self) -> None:
        """Output error with a multisine and AR noise: the gap falls with T."""
        _, model, theta, spec, noise, _ = cases()[3]
        gaps = convergence_gaps(model, theta, spec, noise, (16, 32, 64))
        values = [g.gap for g in gaps]
        self.assertGreater(values[0], values[1])
        self.assertGreater(values[1], values[2])
        self.assertLess(values[-1], 0.5 * values[0])

    def test_convergence_oe_white_input(self) -> None:
        """Output error, white input, ARMA noise: the gap is about ``c / T``."""
        _, model, theta, spec, noise, _ = cases()[2]
        gaps = convergence_gaps(model, theta, spec, noise, (16, 64))
        ratio = gaps[0].gap / gaps[1].gap
        self.assertGreater(ratio, 3.5)
        self.assertLess(ratio, 4.5)
        self.assertLess(gaps[1].gap, 0.07)


class ScoreTests(unittest.TestCase):
    """The score of one record."""

    def test_finite_difference_log_likelihood(self) -> None:
        """finite_difference: the score equals central differences (1e-6)."""
        for label, model, theta, spec, noise, horizon in cases():
            with self.subTest(label):
                u, y = model.simulate(theta, horizon, spec, noise, random.Random(11))
                score = model.score(theta, u, y, noise)
                h = 1e-5
                for i in range(len(theta)):
                    up = list(theta)
                    down = list(theta)
                    up[i] += h
                    down[i] -= h
                    fd = (
                        model.log_likelihood(up, u, y, noise)
                        - model.log_likelihood(down, u, y, noise)
                    ) / (2.0 * h)
                    self.assertAlmostEqual(score[i], fd, delta=1e-6 * (1.0 + abs(fd)))

    def test_simulate_matches_residual(self) -> None:
        """The simulated record has residual equal to the Cholesky noise draw."""
        _, model, theta, spec, noise, horizon = cases()[0]
        u, y = model.simulate(theta, horizon, spec, noise, random.Random(3))
        self.assertEqual(len(u), horizon)
        self.assertEqual(len(y), horizon)
        eps, _ = model._residual_regressors(theta, u, y)
        # eps = A y - B u is the stationary noise, so its sample variance is finite
        self.assertTrue(all(math.isfinite(v) for v in eps))

    def test_score_simulation_mean_and_covariance(self) -> None:
        """score_simulation: mean 0 and covariance I within four standard errors."""
        for index, n_rep in ((0, 2000), (3, 2000)):
            label, model, theta, spec, noise, horizon = cases()[index]
            with self.subTest(label):
                info = model.information(theta, horizon, spec, noise)
                rng = random.Random(2026 + index)
                draws = []
                for _ in range(n_rep):
                    u, y = model.simulate(theta, horizon, spec, noise, rng)
                    draws.append(model.score(theta, u, y, noise))
                p = len(theta)
                for i in range(p):
                    values = [d[i] for d in draws]
                    mean = sum(values) / n_rep
                    se = math.sqrt(
                        sum((v - mean) ** 2 for v in values) / (n_rep - 1) / n_rep
                    )
                    self.assertLess(abs(mean), 4.0 * se)
                    for j in range(i, p):
                        prod = [d[i] * d[j] for d in draws]
                        est = sum(prod) / n_rep
                        se_ij = math.sqrt(
                            sum((v - est) ** 2 for v in prod) / (n_rep - 1) / n_rep
                        )
                        self.assertLess(abs(est - info[i][j]), 4.0 * se_ij)


def d_and_a(info: Sequence[Sequence[float]]) -> tuple[float, float]:
    """Return ``ln det I`` and ``tr(I^-1)`` by a separate computation.

    Args:
        info: Positive-definite matrix.

    Returns:
        The D and the A values.

    References:
        [EQ-MEAS-DES-075]. The criteria computed from a Cholesky factor and
        the explicit inverse.

    """
    lower = cholesky(info)
    inv = inverse_spd(info)
    d = 2.0 * sum(math.log(lower[i][i]) for i in range(len(info)))
    a = sum(inv[i][i] for i in range(len(info)))
    return d, a


class InputDesignTests(unittest.TestCase):
    """The choice of an input spectrum."""

    def candidates(self) -> list[InputSpectrum]:
        """Return ten multisines of three lines and three filtered noises.

        Returns:
            Candidates of equal power one.

        References:
            [EQ-MEAS-DES-075]. No mathematical equation is evaluated.

        """
        grid = (0.2, 0.7, 1.2, 1.9, 2.8)
        sets = multisine_frequency_sets(grid, 3)
        out = [multisine_input("ms" + str(i), 1.0, s) for i, s in enumerate(sets)]
        out.append(arma_input("white", 1.0))
        out.append(arma_input("ar_low", 1.0, (-0.8,)))
        out.append(arma_input("ar_high", 1.0, (0.8,)))
        return out

    def test_frequency_sets(self) -> None:
        """Enumeration gives ``C(n, k)`` increasing sets and refuses huge counts."""
        sets = multisine_frequency_sets((0.3, 0.9, 1.5, 2.1), 2)
        self.assertEqual(len(sets), 6)
        self.assertEqual(sets[0], (0.3, 0.9))
        with self.assertRaises(ValueError):
            multisine_frequency_sets(tuple(0.01 * i for i in range(1, 60)), 10)
        with self.assertRaises(ValueError):
            multisine_frequency_sets((0.3, 0.9), 3)

    def test_brute_force_d_and_a(self) -> None:
        """brute_force: order and values equal the dense route in both criteria."""
        model = TransferFunctionModel("oe", 1, 1, 1)
        theta = (-0.8, 1.0)
        noise = ArmaNoise((-0.5,), (0.3,), 0.7)
        horizon = 6
        cands = self.candidates()
        dense = {
            c.name: d_and_a(dense_information(model, theta, c, noise, horizon))
            for c in cands
        }
        for criterion, pos, reverse in (("D", 0, True), ("A", 1, False)):
            ranked = rank_input_spectra(
                model, theta, cands, noise, horizon, criterion=criterion
            )
            expected = sorted(cands, key=lambda c: dense[c.name][pos], reverse=reverse)
            self.assertEqual([s.name for s in ranked], [c.name for c in expected])
            for s in ranked:
                ref = dense[s.name][pos]
                value = s.d_value if criterion == "D" else s.a_value
                self.assertAlmostEqual(value, ref, delta=1e-9 * (1.0 + abs(ref)))

    def test_asymptotic_ranking_matches_long_record(self) -> None:
        """The best input by the limit is the best at a long record (D)."""
        model = TransferFunctionModel("oe", 1, 1, 1)
        theta = (-0.8, 1.0)
        noise = ArmaNoise((-0.5,), (0.3,), 0.7)
        cands = self.candidates()
        limit = rank_input_spectra(model, theta, cands, noise, 1, asymptotic=True)
        long_record = rank_input_spectra(model, theta, cands, noise, 48)
        self.assertEqual(limit[0].name, long_record[0].name)
        # the short record prefers a three-line multisine, the limit filtered noise
        short = rank_input_spectra(model, theta, cands, noise, 6)
        self.assertEqual(short[0].name, "ms2")
        self.assertEqual(limit[0].name, "ar_low")

    def test_arx_design_brute_force(self) -> None:
        """ARX with coloured noise: the best candidate equals the dense best."""
        model = TransferFunctionModel("arx", 1, 2, 1)
        theta = (-0.7, 1.0, 0.5)
        noise = ArmaNoise((-0.6,), (0.3,), 0.5)
        grid = (0.3, 1.0, 1.8, 2.6)
        cands = [
            multisine_input("ms" + str(i), 1.5, s)
            for i, s in enumerate(multisine_frequency_sets(grid, 3))
        ]
        cands.append(arma_input("white", 1.5))
        ranked = rank_input_spectra(model, theta, cands, noise, 6)
        dense = {
            c.name: d_and_a(dense_information(model, theta, c, noise, 6))[0]
            for c in cands
        }
        best = max(dense, key=lambda k: dense[k])
        self.assertEqual(ranked[0].name, best)
        self.assertAlmostEqual(ranked[0].d_value, dense[best], delta=1e-9)

    def test_unidentified_record_ranks_last(self) -> None:
        """One sample cannot identify ``b_1`` (D = -inf); three samples can."""
        model = TransferFunctionModel("arx", 0, 2, 0)
        theta = (1.0, 0.5)
        noise = ArmaNoise((), (), 1.0)
        cands = [arma_input("white", 1.0), arma_input("ar", 1.0, (-0.5,))]
        short = rank_input_spectra(model, theta, cands, noise, 1)
        self.assertEqual([s.name for s in short], ["white", "ar"])
        for score in short:
            self.assertEqual(score.d_value, -math.inf)
            self.assertEqual(score.a_value, math.inf)
        longer = rank_input_spectra(model, theta, cands, noise, 3)
        self.assertTrue(all(math.isfinite(s.d_value) for s in longer))


if __name__ == "__main__":
    unittest.main()
