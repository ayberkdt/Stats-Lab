"""Tests for the bootstrap covariance of the feasible GLS gain and offset.

No roadmap fixture covers this package, so no ``FX-`` identifier is used; each
oracle is named in the test. The scheme is derived here and checked by
independent routes: a dense simulation of the same bootstrap world written in
this module (closed-form line fit, another generator, another seed) compared
within the combined Monte Carlo standard errors, the analytic known-weights
variance of a line with the true variances for very large ``r_j``, seed
reproducibility and refusals. The coverage tests are regression guards of the
simulation (a seed and a design), not theorems.

References:
    [EQ-MEAS-CAL-115], [EQ-MEAS-CAL-116].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.measurement import (
    separate_bootstrap_coverage_study,
    separate_covariance_bootstrap,
    separate_covariance_fit,
)

DESIGN = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)
SDS = (0.05, 0.1, 0.2, 0.4, 0.8, 1.6)
COVS = [[[s * s]] for s in SDS]


def draw(rng: random.Random, reps: int) -> list[list[float]]:
    """Return replicate readings of ``y = 2 x + 0.5`` at the design.

    Args:
        rng: Source of normal draws.
        reps: Replicates per standard.

    Returns:
        Readings of each standard.

    """
    return [
        [2.0 * x + 0.5 + sd * rng.gauss(0.0, 1.0) for _ in range(reps)]
        for x, sd in zip(DESIGN, SDS, strict=True)
    ]


def line_fit(
    groups: list[list[float]],
) -> tuple[float, float, list[float], list[float]]:
    """Fit a line with weights ``r / s^2`` by closed forms.

    Args:
        groups: Readings of each standard.

    Returns:
        Slope, offset, the standard means and the sample variances.

    """
    means, variances, w = [], [], []
    for g in groups:
        m = math.fsum(g) / len(g)
        s2 = math.fsum((v - m) ** 2 for v in g) / (len(g) - 1)
        means.append(m)
        variances.append(s2)
        w.append(len(g) / s2)
    sw = math.fsum(w)
    swx = math.fsum(a * x for a, x in zip(w, DESIGN, strict=True))
    swxx = math.fsum(a * x * x for a, x in zip(w, DESIGN, strict=True))
    swy = math.fsum(a * y for a, y in zip(w, means, strict=True))
    swxy = math.fsum(a * x * y for a, x, y in zip(w, DESIGN, means, strict=True))
    det = sw * swxx - swx * swx
    slope = (sw * swxy - swx * swy) / det
    offset = (swxx * swy - swx * swxy) / det
    return slope, offset, means, variances


def known_variances(variances: list[float], reps: int) -> tuple[float, float]:
    """Return the slope and offset variances for known weights.

    Args:
        variances: Variance of one reading of each standard.
        reps: Replicates per standard.

    Returns:
        ``(var slope, var offset)`` of ``(sum w z z')^-1``.

    """
    w = [reps / v for v in variances]
    sw = math.fsum(w)
    swx = math.fsum(a * x for a, x in zip(w, DESIGN, strict=True))
    swxx = math.fsum(a * x * x for a, x in zip(w, DESIGN, strict=True))
    det = sw * swxx - swx * swx
    return sw / det, swxx / det


class TestBootstrapDraws(unittest.TestCase):
    """The bootstrap world against a dense independent simulation."""

    def test_fit_matches_the_closed_form_line(self) -> None:
        """Dense closed-form line fit: coefficients to 1e-9 of the module's."""
        data = draw(random.Random(3), 5)
        res = separate_covariance_bootstrap(DESIGN, data, n_boot=50, seed=1)
        slope, offset, _, _ = line_fit(data)
        self.assertAlmostEqual(res.gain[0][0], slope, delta=1e-9 * abs(slope))
        self.assertAlmostEqual(res.offset[0], offset, delta=1e-9 * abs(offset))

    def test_bootstrap_covariance_against_dense_simulation(self) -> None:
        """Variances and correlation within 4 combined Monte Carlo errors.

        The independent simulation redraws from ``N(a x + b, s_j^2)`` with
        closed-form refits, another generator and seed.
        """
        data = draw(random.Random(3), 5)
        boots = 3000
        res = separate_covariance_bootstrap(DESIGN, data, n_boot=boots, seed=5)
        slope, offset, _, variances = line_fit(data)
        rng = random.Random(7)
        pairs = []
        for _ in range(boots):
            sim = [
                [
                    slope * x + offset + math.sqrt(v) * rng.gauss(0.0, 1.0)
                    for _ in range(5)
                ]
                for x, v in zip(DESIGN, variances, strict=True)
            ]
            s, o, _, _ = line_fit(sim)
            pairs.append((s, o))
        ms = math.fsum(p[0] for p in pairs) / boots
        mo = math.fsum(p[1] for p in pairs) / boots
        vs = math.fsum((p[0] - ms) ** 2 for p in pairs) / (boots - 1)
        vo = math.fsum((p[1] - mo) ** 2 for p in pairs) / (boots - 1)
        cso = math.fsum((p[0] - ms) * (p[1] - mo) for p in pairs) / (boots - 1)
        m4 = math.fsum((p[0] - ms) ** 4 for p in pairs) / boots
        m2 = math.fsum((p[0] - ms) ** 2 for p in pairs) / boots
        rel_d = math.sqrt(max(m4 / (m2 * m2) - 1.0, 0.0) / boots)
        self.assertLess(
            abs(res.covariance[0][0] - vs),
            4.0 * math.hypot(res.variance_mcse[0], vs * rel_d),
        )
        # the offset variance: same relative error scale as the module reports
        rel_o = res.variance_mcse[1] / res.covariance[1][1]
        self.assertLess(
            abs(res.covariance[1][1] - vo), 4.0 * vo * math.hypot(rel_o, rel_o)
        )
        rho_m = res.covariance[0][1] / math.sqrt(
            res.covariance[0][0] * res.covariance[1][1]
        )
        rho_d = cso / math.sqrt(vs * vo)
        self.assertLess(
            abs(rho_m - rho_d), 4.0 * (1.0 - rho_d**2) * math.sqrt(2.0 / boots)
        )
        # the bootstrap variance is larger than the known-weights one at r = 5
        self.assertGreater(res.variance_ratio[0], 1.2)

    def test_seed_reproducibility(self) -> None:
        """The same seed gives identical output, another seed does not."""
        data = draw(random.Random(3), 4)
        a = separate_covariance_bootstrap(DESIGN, data, n_boot=60, seed=9)
        b = separate_covariance_bootstrap(DESIGN, data, n_boot=60, seed=9)
        c = separate_covariance_bootstrap(DESIGN, data, n_boot=60, seed=10)
        self.assertEqual(a.covariance, b.covariance)
        self.assertEqual(a.variance_mcse, b.variance_mcse)
        self.assertNotEqual(a.covariance, c.covariance)

    def test_known_covariance_is_the_fit_covariance(self) -> None:
        """``known_covariance`` is the covariance of the existing fit."""
        data = draw(random.Random(3), 4)
        res = separate_covariance_bootstrap(DESIGN, data, n_boot=50, seed=2)
        fit = separate_covariance_fit(DESIGN, data)
        self.assertEqual(res.known_covariance, fit.covariance)
        self.assertEqual(res.replicates, (4,) * 6)
        self.assertEqual(res.n_boot, 50)

    def test_mcse_shrinks_with_more_draws(self) -> None:
        """The relative Monte Carlo error of the variance falls like B^-1/2."""
        data = draw(random.Random(3), 5)
        small = separate_covariance_bootstrap(DESIGN, data, n_boot=100, seed=4)
        large = separate_covariance_bootstrap(DESIGN, data, n_boot=1600, seed=4)
        rs = small.variance_mcse[0] / small.covariance[0][0]
        rl = large.variance_mcse[0] / large.covariance[0][0]
        self.assertGreater(rs / rl, 2.0)
        self.assertLess(rs / rl, 8.0)


class TestLargeReplicates(unittest.TestCase):
    """With very large ``r_j`` the weights are known to a good approximation."""

    def test_approaches_the_known_weights_variance(self) -> None:
        """Replicates 250: bootstrap variance against the analytic one (true SDs).

        Window: 4 relative Monte Carlo errors plus 0.05 for the error of the
        estimated ``S_j`` in the fitted world (250 replicates give a few percent).
        """
        reps = 250
        data = draw(random.Random(8), reps)
        res = separate_covariance_bootstrap(DESIGN, data, n_boot=300, seed=6)
        true_s, true_o = known_variances([s * s for s in SDS], reps)
        for i, truth in enumerate((true_s, true_o)):
            rel = res.variance_mcse[i] / res.covariance[i][i]
            self.assertLess(abs(res.covariance[i][i] / truth - 1.0), 4.0 * rel + 0.05)
            self.assertLess(abs(res.variance_ratio[i] - 1.0), 4.0 * rel + 0.05)


class TestRefusals(unittest.TestCase):
    """Invalid inputs are refused with ValueError or TypeError."""

    def test_refusals(self) -> None:
        """Small B, non-integer B, short, NaN, infinite and ragged readings."""
        data = draw(random.Random(3), 4)
        with self.assertRaises(ValueError):
            separate_covariance_bootstrap(DESIGN, data, n_boot=49, seed=1)
        with self.assertRaises(TypeError):
            separate_covariance_bootstrap(DESIGN, data, n_boot=100.0, seed=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            separate_covariance_bootstrap(DESIGN, data, n_boot=True, seed=1)  # type: ignore[arg-type]
        short = [list(g) for g in data]
        short[2] = short[2][:1]
        with self.assertRaises(ValueError):
            separate_covariance_bootstrap(DESIGN, short, n_boot=50, seed=1)
        for bad in (float("nan"), float("inf")):
            held = [list(g) for g in data]
            held[1][0] = bad
            with self.assertRaises(ValueError):
                separate_covariance_bootstrap(DESIGN, held, n_boot=50, seed=1)
        with self.assertRaises(ValueError):
            separate_covariance_bootstrap(DESIGN[:5], data, n_boot=50, seed=1)
        two = [[[1.0, 2.0], [1.1, 2.1]] * 2 for _ in DESIGN]
        with self.assertRaises(ValueError):
            separate_covariance_bootstrap(DESIGN, two, n_boot=50, seed=1)
        ragged = [[[1.0, 2.0], [1.1]] for _ in DESIGN]
        with self.assertRaises(ValueError):
            separate_covariance_bootstrap(DESIGN, ragged, n_boot=50, seed=1)

    def test_study_refusals(self) -> None:
        """Bad level, counts, replicates and shapes are refused."""
        base = ([[2.0]], [0.5], DESIGN, COVS, 4)
        ok = dict(replications=20, n_boot=50, seed=1)
        with self.assertRaises(ValueError):
            separate_bootstrap_coverage_study(*base, level=1.0, **ok)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            separate_bootstrap_coverage_study(*base, level=float("nan"), **ok)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            separate_bootstrap_coverage_study(*base, replications=19, n_boot=50, seed=1)
        with self.assertRaises(TypeError):
            separate_bootstrap_coverage_study(
                *base,
                replications=20.0,
                n_boot=50,
                seed=1,  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            separate_bootstrap_coverage_study(*base, replications=20, n_boot=10, seed=1)
        args = ([[2.0]], [0.5], DESIGN, COVS, 1)
        with self.assertRaises(ValueError):
            separate_bootstrap_coverage_study(*args, **ok)  # type: ignore[arg-type]
        args = ([[2.0]], [0.5], DESIGN, COVS[:3], 4)
        with self.assertRaises(ValueError):
            separate_bootstrap_coverage_study(*args, **ok)  # type: ignore[arg-type]


class TestCoverage(unittest.TestCase):
    """Regression guards of the seeded simulation (not theorems)."""

    def _study(self, r: int, reps: int, boot: int, seed: int):  # noqa: ANN202
        """Run the scalar study.

        Args:
            r: Replicates per standard.
            reps: Replications.
            boot: Bootstrap size.
            seed: Seed.

        Returns:
            The study.

        """
        return separate_bootstrap_coverage_study(
            [[2.0]],
            [0.5],
            DESIGN,
            COVS,
            r,
            replications=reps,
            n_boot=boot,
            seed=seed,
        )

    def test_study_is_reproducible(self) -> None:
        """The same seed gives the same shares."""
        a = self._study(4, 20, 50, 3)
        b = self._study(4, 20, 50, 3)
        self.assertEqual(a.bootstrap_coverage, b.bootstrap_coverage)
        self.assertEqual(a.variance_ratio, b.variance_ratio)
        self.assertEqual(a.replicates, (4,) * 6)

    def test_small_r_bootstrap_widens_the_region(self) -> None:
        """Guard (seed 11, 150 replications, B = 100): r = 3 covers more with it.

        The known-weights region covers about half of the time and the
        bootstrap one more often, but still below the nominal 0.95 because the
        fitted ``S_j`` at r = 3 are themselves far from the true variances.
        """
        st = self._study(3, 150, 100, 11)
        self.assertGreater(st.bootstrap_coverage, st.known_coverage + 0.05)
        self.assertLess(st.bootstrap_coverage, 0.90)
        self.assertGreater(st.variance_ratio[0], 1.5)

    def test_many_replicates_cover_near_nominal(self) -> None:
        """Guard (seed 11, 80 replications, B = 50): r = 30 covers 0.85 to 0.99."""
        st = self._study(30, 80, 50, 11)
        for share in (st.bootstrap_coverage, st.known_coverage):
            self.assertGreater(share, 0.85)
            self.assertLess(share, 0.99)
        self.assertLess(abs(st.variance_ratio[0] - 1.0), 0.35)
