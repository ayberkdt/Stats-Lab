"""Tests for quantized-reading and AR(1)-reading Fisher information.

No roadmap fixture covers these formulas; every oracle is named without the
``FX-`` prefix. Analytic values are recomputed here from the formula, dense
objects (a dense inverse of the AR(1) covariance, finite differences of the
multinomial log-likelihood, a separate Simpson quadrature) are independent
routes, and the seeded simulations are checks within a few standard errors,
never expected values.

References:
    [EQ-MEAS-DES-130], [EQ-MEAS-DES-131], [EQ-MEAS-DES-132],
    [EQ-MEAS-DES-133], [EQ-MEAS-DES-134], [EQ-MEAS-DES-135],
    [EQ-MEAS-DES-136].

"""

from __future__ import annotations

import itertools
import math
import random
import unittest

from uncertis.measurement.design import (
    HeteroscedasticModel,
    Quantizer,
    ar1_covariance,
    ar1_information,
    ar1_precision,
    best_ar1_ordering,
    best_ar1_spacing,
    best_dither_width,
    best_quantized_design,
    bin_probabilities,
    quantized_information,
    quantized_point_information,
    quantized_score,
    relative_information_loss,
    simulate_quantized_readings,
    subtractive_density,
)
from uncertis.numerics.linalg import inverse_spd, log_det_spd


def cdf(x: float) -> float:
    """Return the standard normal distribution function.

    References:
        [EQ-MEAS-DES-130].

    """
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def model() -> HeteroscedasticModel:
    """Return ``mu = a + b d``, ``sigma = c (1 + 0.3 d)`` with exact gradients.

    References:
        [EQ-MEAS-DES-104].

    """
    return HeteroscedasticModel(
        lambda th, d: th[0] + th[1] * d,
        lambda th, d: th[2] * (1.0 + 0.3 * d),
        3,
        mean_gradient=lambda th, d: (1.0, d, 0.0),
        noise_gradient=lambda th, d: (0.0, 0.0, 1.0 + 0.3 * d),
    )


THETA = (0.2, 0.7, 0.5)
DESIGN = (-1.0, 0.6)


def box_density(t: float, mu: float, s: float, w: float) -> float:
    """Return the Gaussian smoothed by a box of width ``w`` (``w = 0``: plain).

    References:
        [EQ-MEAS-DES-131].

    """
    if w == 0.0:
        return math.exp(-0.5 * ((t - mu) / s) ** 2) / (s * math.sqrt(2 * math.pi))
    return (cdf((t + w / 2 - mu) / s) - cdf((t - w / 2 - mu) / s)) / w


def bin_prob_quadrature(mu: float, s: float, q: float, w: float, k: int) -> float:
    """Return the bin probability by Simpson quadrature of the density.

    References:
        [EQ-MEAS-DES-131].

    """
    n = 400
    lo = (k - 0.5) * q
    h = q / n
    acc = 0.0
    for i in range(n + 1):
        weight = 1.0 if i in (0, n) else (4.0 if i % 2 else 2.0)
        acc += weight * box_density(lo + i * h, mu, s, w)
    return acc * h / 3.0


def bin_prob_model(theta: tuple[float, ...], d: float, q: float, w: float, k: int):
    """Return a bin probability of the test model by the quadrature route.

    References:
        [EQ-MEAS-DES-131].

    """
    mu = theta[0] + theta[1] * d
    s = theta[2] * (1.0 + 0.3 * d)
    if w == 0.0:
        return cdf((k + 0.5) * q / s - mu / s) - cdf((k - 0.5) * q / s - mu / s)
    return bin_prob_quadrature(mu, s, q, w, k)


def multinomial_information_by_differences(q: float, w: float) -> list[list[float]]:
    """Return ``-Hessian`` of the expected multinomial log-likelihood.

    ``L(t) = sum_j sum_k p_kj(theta) log p_kj(t)``, differentiated twice by
    central differences of step 1e-3.

    References:
        [EQ-MEAS-DES-130].

    """
    kmax = 14
    base = {
        (j, k): bin_prob_model(THETA, d, q, w, k)
        for j, d in enumerate(DESIGN)
        for k in range(-kmax, kmax + 1)
    }

    def value(t: tuple[float, ...]) -> float:
        """Return the expected log-likelihood at ``t``."""
        total = 0.0
        for (j, k), p in base.items():
            if p > 1e-14:
                total += p * math.log(bin_prob_model(t, DESIGN[j], q, w, k))
        return total

    h = 1e-3
    p = 3
    out = [[0.0] * p for _ in range(p)]
    centre = value(THETA)
    for i in range(p):
        for j in range(i, p):

            def at(si: float, sj: float, i=i, j=j) -> float:
                """Value at a shifted point."""
                t = list(THETA)
                t[i] += si
                t[j] += sj
                return value(tuple(t))

            if i == j:
                hess = (at(h, 0.0) - 2 * centre + at(-h, 0.0)) / h**2
            else:
                hess = (at(h, h) - at(h, -h) - at(-h, h) + at(-h, -h)) / (4 * h**2)
            out[i][j] = out[j][i] = -hess
    return out


def max_rel(a, b) -> float:
    """Return the largest entry difference over the largest entry.

    References:
        [EQ-MEAS-DES-130].

    """
    scale = max(abs(v) for row in b for v in row)
    return (
        max(abs(a[i][j] - b[i][j]) for i in range(len(b)) for j in range(len(b)))
        / scale
    )


def safe_log_det(matrix) -> float:
    """Return ``ln det`` of an information matrix, ``-inf`` if singular.

    References:
        [EQ-MEAS-DES-107].

    """
    try:
        return log_det_spd(matrix)
    except ValueError:
        return -math.inf


def safe_trace_inverse(matrix) -> float:
    """Return ``tr inverse`` of an information matrix, ``inf`` if singular.

    References:
        [EQ-MEAS-DES-107].

    """
    try:
        inv = inverse_spd(matrix)
    except ValueError:
        return math.inf
    return sum(inv[i][i] for i in range(len(inv)))


class QuantizedInformationTests(unittest.TestCase):
    """Bin law, information, limit, score and designs of a quantizer."""

    def test_bin_probabilities_against_quadrature(self) -> None:
        """EQ-MEAS-DES-131: bin laws equal the quadrature of the box density."""
        for w in (0.0, 0.7, 1.3):
            q = 1.1
            law = bin_probabilities(
                0.37,
                0.6,
                Quantizer(q, "none" if w == 0 else "non_subtractive", w or None),
            )
            worst = 0.0
            for k, p in zip(law.indices, law.probabilities, strict=True):
                worst = max(worst, abs(p - bin_prob_quadrature(0.37, 0.6, q, w, k)))
            self.assertLess(worst, 1e-11)
            self.assertAlmostEqual(math.fsum(law.probabilities), 1.0, delta=1e-12)

    def test_bin_derivatives_against_differences(self) -> None:
        """EQ-MEAS-DES-131: analytic derivatives equal central differences."""
        for w in (0.0, 0.9):
            qz = Quantizer(1.0, "none" if w == 0 else "non_subtractive", w or None)
            law = bin_probabilities(0.2, 0.7, qz)
            h = 1e-5
            up = bin_probabilities(0.2 + h, 0.7, qz)
            dn = bin_probabilities(0.2 - h, 0.7, qz)
            up_s = bin_probabilities(0.2, 0.7 + h, qz)
            dn_s = bin_probabilities(0.2, 0.7 - h, qz)

            def table(b, k):
                """Return the probability of bin ``k`` of a bin law."""
                return b.probabilities[b.indices.index(k)]

            for i, k in enumerate(law.indices):
                if abs(k) > 4:
                    continue
                self.assertAlmostEqual(
                    law.d_mean[i],
                    (table(up, k) - table(dn, k)) / (2 * h),
                    delta=1e-8,
                )
                self.assertAlmostEqual(
                    law.d_sd[i],
                    (table(up_s, k) - table(dn_s, k)) / (2 * h),
                    delta=1e-8,
                )

    def test_information_against_multinomial_differences(self) -> None:
        """EQ-MEAS-DES-130/131: dense differences of the multinomial likelihood."""
        for w, kind in ((0.0, "none"), (1.0, "non_subtractive")):
            q = 1.0
            qz = Quantizer(q, kind, w or None)
            info = quantized_information(model(), THETA, DESIGN, qz).total
            dense = multinomial_information_by_differences(q, w)
            self.assertLess(max_rel(info, dense), 1e-5, msg=kind)

    def test_subtractive_information_against_separate_quadrature(self) -> None:
        """EQ-MEAS-DES-132: Simpson over two grids and the density as a convolution."""
        q, s = 1.0, 0.6
        a = quantized_point_information(0.0, s, Quantizer(q, "subtractive"))
        b = quantized_point_information(
            0.0, s, Quantizer(q, "subtractive"), panels=9000
        )
        self.assertLess(max_rel(a, b), 1e-9)
        # The density integrates to one.
        reach = 9 * s + q
        n = 4000
        h = 2 * reach / n
        mass = (
            sum(
                (1.0 if i in (0, n) else (4.0 if i % 2 else 2.0))
                * subtractive_density(-reach + i * h, 0.0, s, q)[0]
                for i in range(n + 1)
            )
            * h
            / 3.0
        )
        self.assertAlmostEqual(mass, 1.0, delta=1e-10)
        # It does not depend on the mean.
        shifted = quantized_point_information(0.31, s, Quantizer(q, "subtractive"))
        self.assertLess(max_rel(a, shifted), 1e-13)

    def test_limit_and_rate(self) -> None:
        """EQ-MEAS-DES-133: tends to 1/s^2 and 2/s^2, loss of order q^2."""
        s = 1.0
        for kind, coef in (
            ("none", 1.0),
            ("subtractive", 1.0),
            ("non_subtractive", 2.0),
        ):
            losses = []
            steps = (0.2, 0.4)
            for q in steps:
                loss_mu, loss_sd = relative_information_loss(
                    0.13, s, Quantizer(q, kind)
                )
                losses.append(loss_mu)
                x = coef * q * q / 12.0
                self.assertAlmostEqual(loss_mu, x / (1.0 + x), delta=2e-4 * x, msg=kind)
                self.assertGreater(loss_sd, 0.0)
            slope = math.log(losses[1] / losses[0]) / math.log(steps[1] / steps[0])
            self.assertAlmostEqual(slope, 2.0, delta=0.05, msg=kind)
        info = quantized_point_information(0.3, 1.0, Quantizer(0.01))
        self.assertAlmostEqual(info[0][0], 1.0, delta=1e-4)
        self.assertAlmostEqual(info[1][1], 2.0, delta=2e-4)

    def test_undithered_depends_on_offset_dither_reduces_it(self) -> None:
        """EQ-MEAS-DES-131: a coarse step makes the information offset-dependent.

        The non-subtractive dither narrows the spread of the information over
        the offsets by more than a factor of five (0.60 against 3.96 here).
        """
        s, q = 0.4, 3.0
        centre = quantized_point_information(0.0, s, Quantizer(q))[0][0]
        edge = quantized_point_information(1.5, s, Quantizer(q))[0][0]
        self.assertLess(centre, 0.05)
        self.assertGreater(edge, 1.0)
        self.assertGreater(edge / centre, 50.0)
        dith = [
            quantized_point_information(mu, s, Quantizer(q, "non_subtractive"))[0][0]
            for mu in (0.0, 0.7, 1.5)
        ]
        self.assertLess(max(dith) - min(dith), (edge - centre) / 5)
        self.assertLess(0.4, min(dith))

    def test_score_against_differences_and_simulation(self) -> None:
        """EQ-MEAS-DES-134: score by differences and by simulation."""
        m = model()
        for kind in ("none", "non_subtractive", "subtractive"):
            qz = Quantizer(1.0, kind)
            info = quantized_information(m, THETA, DESIGN, qz).total
            rng = random.Random(20261203)
            records = [
                simulate_quantized_readings(m, THETA, DESIGN, qz, rng)
                for _ in range(3000)
            ]
            scores = [quantized_score(m, THETA, DESIGN, r, qz) for r in records]
            n = len(scores)
            for i in range(3):
                col = [s[i] for s in scores]
                mean = sum(col) / n
                se = math.sqrt(sum((v - mean) ** 2 for v in col) / (n - 1) / n)
                self.assertLess(abs(mean), 4 * se, msg=f"{kind} mean {i}")
                for j in range(i, 3):
                    prod = [s[i] * s[j] for s in scores]
                    pm = sum(prod) / n
                    pse = math.sqrt(sum((v - pm) ** 2 for v in prod) / (n - 1) / n)
                    self.assertLess(abs(pm - info[i][j]), 4 * pse, msg=f"{kind} {i}{j}")
            # Score of one record against differences of the log probability.
            record = records[0]
            analytic = quantized_score(m, THETA, DESIGN, record, qz)
            h = 1e-6
            for i in range(3):

                def logp(shift: float, i=i, record=record, kind=kind, qz=qz) -> float:
                    """Log probability (or density) of the record at a shifted theta."""
                    t = list(THETA)
                    t[i] += shift
                    total = 0.0
                    for d, r in zip(DESIGN, record, strict=True):
                        mu, s = m.moments(t, d)
                        if kind == "subtractive":
                            total += math.log(subtractive_density(r, mu, s, 1.0)[0])
                        else:
                            law = bin_probabilities(mu, s, qz)
                            total += math.log(
                                law.probabilities[law.indices.index(int(r))]
                            )
                    return total

                self.assertAlmostEqual(
                    analytic[i], (logp(h) - logp(-h)) / (2 * h), delta=2e-6
                )

    def test_subtractive_dither_error_is_uniform(self) -> None:
        """EQ-MEAS-DES-132: the subtractive output is y plus a uniform error."""
        m = HeteroscedasticModel(lambda th, d: th[0], lambda th, d: 0.5, 1)
        rng = random.Random(7)
        qz = Quantizer(2.0, "subtractive")
        values = [
            simulate_quantized_readings(m, (0.0,), (0.0,), qz, rng)[0]
            for _ in range(20000)
        ]
        mean = sum(values) / len(values)
        var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
        target = 0.25 + 4.0 / 12.0
        se_var = target * math.sqrt(2.0 / len(values))
        self.assertLess(abs(var - target), 6 * se_var)

    def test_design_against_brute_force(self) -> None:
        """EQ-MEAS-DES-134: exhaustive multisets against a scan of ordered designs."""
        m = model()
        cands = (-1.0, -0.3, 0.4, 1.0)
        for kind in ("none", "non_subtractive", "subtractive"):
            qz = Quantizer(1.0, kind)
            best = best_quantized_design(m, THETA, cands, 3, qz)
            scan = max(
                (
                    safe_log_det(quantized_information(m, THETA, d, qz).total),
                    tuple(sorted(d)),
                )
                for d in itertools.product(cands, repeat=3)
            )
            self.assertAlmostEqual(best.value, scan[0], delta=1e-10)
            self.assertEqual(tuple(sorted(best.points)), scan[1])
            self.assertEqual(best.evaluated, math.comb(6, 3))
            a_best = best_quantized_design(m, THETA, cands, 3, qz, criterion="A")
            a_scan = min(
                (
                    safe_trace_inverse(quantized_information(m, THETA, d, qz).total),
                    tuple(sorted(d)),
                )
                for d in itertools.product(cands, repeat=3)
            )
            self.assertAlmostEqual(a_best.value, a_scan[0], delta=1e-10)

    def test_dither_width_by_brute_force(self) -> None:
        """EQ-MEAS-DES-134: the best width on a grid, against an independent scan."""
        m = HeteroscedasticModel(
            lambda th, d: th[0],
            lambda th, d: 0.4,
            1,
            mean_gradient=lambda th, d: (1.0,),
            noise_gradient=lambda th, d: (0.0,),
        )
        grid = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
        for mu in (0.0, 0.5):
            width, value, values = best_dither_width(m, (mu,), (0.0,), 3.0, grid)
            own = []
            for w in grid:
                qz = Quantizer(3.0) if w == 0 else Quantizer(3.0, "non_subtractive", w)
                own.append(math.log(quantized_point_information(mu, 0.4, qz)[0][0]))
            self.assertEqual(width, grid[own.index(max(own))])
            for a, b in zip(values, own, strict=True):
                self.assertAlmostEqual(a, b, delta=1e-10)
            self.assertGreater(width, 0.0)
            self.assertGreater(value, values[0])

    def test_validation(self) -> None:
        """Invalid quantizers, bins and designs are refused."""
        with self.assertRaises(ValueError):
            Quantizer(0.0)
        with self.assertRaises(ValueError):
            Quantizer(1.0, "none", 0.5)
        with self.assertRaises(ValueError):
            Quantizer(1.0, "subtractive", 0.5)
        with self.assertRaises(ValueError):
            Quantizer(1.0, "other")
        with self.assertRaises(ValueError):
            bin_probabilities(0.0, 1.0, Quantizer(1.0, "subtractive"))
        with self.assertRaises(ValueError):
            bin_probabilities(0.0, -1.0, Quantizer(1.0))
        with self.assertRaises(ValueError):
            quantized_information(model(), THETA, (), Quantizer(1.0))
        with self.assertRaises(ValueError):
            best_quantized_design(
                model(), THETA, (0.0,), 2, Quantizer(1.0), criterion="E"
            )


def dense_information(rows, rho, sigma, times=None):
    """Return ``F' Sigma^-1 F`` from a dense inverse of the covariance.

    References:
        [EQ-MEAS-DES-135].

    """
    n = len(rows)
    inv = inverse_spd(ar1_covariance(n, rho, sigma, times))
    p = len(rows[0])
    return [
        [
            sum(rows[a][i] * inv[a][b] * rows[b][j] for a in range(n) for b in range(n))
            for j in range(p)
        ]
        for i in range(p)
    ]


class Ar1InformationTests(unittest.TestCase):
    """Information of AR(1)-correlated readings."""

    ROWS = [(1.0, x) for x in (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5)]

    def test_precision_is_the_inverse(self) -> None:
        """EQ-MEAS-DES-135: the tridiagonal precision equals the dense inverse."""
        for rho, times in (
            (0.6, None),
            (-0.4, None),
            (0.7, [0.0, 0.5, 1.7, 2.0, 4.1, 5.0]),
        ):
            cov = ar1_covariance(6, rho, 1.3, times)
            inv = inverse_spd(cov)
            prec = ar1_precision(6, rho, 1.3, times)
            self.assertLess(max_rel(prec, inv), 1e-12)

    def test_information_against_dense_inverse(self) -> None:
        """EQ-MEAS-DES-135: prewhitened information equals F' inv(Sigma) F at 1e-12."""
        for rho, times in (
            (0.6, None),
            (-0.4, None),
            (0.7, [0.0, 0.5, 1.7, 2.0, 4.1, 5.0]),
        ):
            fast = ar1_information(self.ROWS, rho, 1.3, times)
            dense = dense_information(self.ROWS, rho, 1.3, times)
            self.assertLess(max_rel(fast, dense), 1e-12)

    def test_independent_limit(self) -> None:
        """EQ-MEAS-DES-136: rho = 0 gives F'F / sigma^2 at 1e-12."""
        sigma = 0.8
        info = ar1_information(self.ROWS, 0.0, sigma)
        for i in range(2):
            for j in range(2):
                expected = sum(r[i] * r[j] for r in self.ROWS) / sigma**2
                self.assertLessEqual(
                    abs(info[i][j] - expected), 1e-12 * abs(expected) + 1e-15
                )
        timed = ar1_information(self.ROWS, 0.0, sigma, [0, 1, 2, 3, 4, 9])
        self.assertLess(max_rel(timed, info), 1e-12)

    def test_correlation_changes_the_information(self) -> None:
        """EQ-MEAS-DES-135: positive correlation lowers the level information."""
        level = [(1.0,)] * 5
        # Constant column, prewhitened by hand:
        # (1 + rho + (n - 1)(1 - rho)) / (1 + rho).
        for rho in (0.3, 0.8):
            info = ar1_information(level, rho, 1.0)[0][0]
            self.assertAlmostEqual(
                info, (1 + rho + 4 * (1 - rho)) / (1 + rho), delta=1e-12 * 5
            )

    def test_best_ordering_against_brute_force(self) -> None:
        """EQ-MEAS-DES-136: exhaustive ordering equals a dense scan of 720."""
        for rho in (0.0, 0.7, -0.6):
            best = best_ar1_ordering(self.ROWS, rho, 1.0)
            scan = max(
                (
                    log_det_spd(
                        dense_information([self.ROWS[i] for i in perm], rho, 1.0)
                    ),
                    perm,
                )
                for perm in itertools.permutations(range(6))
            )
            self.assertAlmostEqual(best.value, scan[0], delta=1e-10)
            self.assertEqual(best.evaluated, 720)
            own = log_det_spd(
                dense_information([self.ROWS[i] for i in best.order], rho, 1.0)
            )
            self.assertAlmostEqual(own, best.value, delta=1e-10)
        sorted_value = log_det_spd(ar1_information(self.ROWS, 0.7, 1.0))
        self.assertGreater(best_ar1_ordering(self.ROWS, 0.7, 1.0).value, sorted_value)
        # Repeated rows are counted once.
        rep = best_ar1_ordering(
            [(1.0, 0.0), (1.0, 0.0), (1.0, 1.0), (1.0, -1.0)], 0.5, 1.0
        )
        self.assertEqual(rep.evaluated, 12)

    def test_best_spacing_against_brute_force(self) -> None:
        """EQ-MEAS-DES-136: exhaustive spacing equals a dense scan of 210."""
        cand = [(float(t), (1.0, float(t))) for t in range(10)]
        for rho in (0.0, 0.8):
            best = best_ar1_spacing(cand, 4, rho, 1.0)
            scan = max(
                (
                    log_det_spd(
                        dense_information(
                            [cand[i][1] for i in s], rho, 1.0, [cand[i][0] for i in s]
                        )
                    ),
                    s,
                )
                for s in itertools.combinations(range(10), 4)
            )
            self.assertAlmostEqual(best.value, scan[0], delta=1e-10)
            self.assertEqual(best.order, scan[1])
            self.assertEqual(best.evaluated, 210)

    def test_validation(self) -> None:
        """Invalid coefficients, times and rows are refused."""
        with self.assertRaises(ValueError):
            ar1_information(self.ROWS, 1.0, 1.0)
        with self.assertRaises(ValueError):
            ar1_information(self.ROWS, -0.2, 1.0, [0, 1, 2, 3, 4, 5])
        with self.assertRaises(ValueError):
            ar1_information(self.ROWS, 0.2, 1.0, [0, 1, 1, 3, 4, 5])
        with self.assertRaises(ValueError):
            ar1_information([], 0.2, 1.0)
        with self.assertRaises(ValueError):
            ar1_covariance(3, 0.2, 0.0)
        with self.assertRaises(ValueError):
            best_ar1_spacing([(0.0, (1.0,)), (1.0, (1.0,))], 3, 0.2, 1.0)


if __name__ == "__main__":
    unittest.main()
