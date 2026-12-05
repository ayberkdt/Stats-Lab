"""Tests for Bayesian gauge intervals, unit-level resampling and estimated-baseline ARL.

Expected numbers come from the stored fixture FX-06-GRR-BALANCED (the
crossed study and its method-of-moments components) or from closed forms
recomputed here by a different route: brute-force normalisation of every
full conditional on a grid, the exact two-dimensional marginal posterior of
the one-way model and a dense restricted-likelihood matrix computation,
enumeration of all resamples of a three-part study, the Brook-Evans Markov
chain of the existing EWMA monitor and the geometric run length of the
Shewhart chart. Simulation is an independent check with a stated standard
error and a fixed seed, never an expected value.

References:
    [EQ-MEAS-MSA-024], [EQ-MEAS-MSA-025], [EQ-MEAS-MSA-026],
    [EQ-MEAS-MSA-001], [EQ-MEAS-QC-012].

"""

from __future__ import annotations

import itertools
import math
import random
import unittest

from uncertis.measurement import (
    GibbsState,
    InverseGammaPrior,
    crossed_cluster_bootstrap,
    crossed_gauge_study,
    crossed_layout,
    ewma_arl,
    ewma_arl_estimated,
    ewma_conditional_arl,
    full_conditional_laws,
    gibbs_variance_components,
    log_joint_density,
    one_way_layout,
    shewhart_arl_estimated,
    shewhart_conditional_arl,
)
from uncertis.measurement.quality_control.msa_bayes_arl import (
    _crossed_components,
    _finite_condition,
)

REPORT: dict[str, object] = {}  # numbers of the last run, read by the report script

GRR = [
    [[10.1, 10.3], [10.4, 10.2], [10.0, 10.1]],
    [[12.2, 12.0], [12.5, 12.6], [12.1, 12.2]],
    [[9.4, 9.6], [9.9, 9.8], [9.5, 9.3]],
    [[11.0, 11.2], [11.4, 11.3], [10.9, 11.1]],
    [[13.1, 12.9], [13.4, 13.3], [13.0, 13.2]],
]  # FX-06-GRR-BALANCED


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal number as stored or printed.

    Returns:
        ``0.5 * 10**(-decimals)``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


def _phi_tail(x: float) -> float:
    """Return ``1 - Phi(x)`` by the complementary error function.

    Args:
        x: Argument.

    Returns:
        ``erfc(x / sqrt 2) / 2``.

    References:
        [EQ-MEAS-MSA-026]. Evaluates the normal tail.

    """
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def _ig(rng: random.Random, shape: float, scale: float) -> float:
    """Draw an inverse-gamma variate.

    Args:
        rng: Random generator.
        shape: Shape.
        scale: Scale.

    Returns:
        ``scale / Gamma(shape, 1)``.

    References:
        [EQ-MEAS-MSA-024]. Evaluates the inverse-gamma transformation.

    """
    return scale / rng.gammavariate(shape, 1.0)


# ------------------------------------------------------------- Gibbs sampler


class FullConditionalTests(unittest.TestCase):
    """Each full conditional against brute-force normalisation on a grid."""

    def setUp(self) -> None:
        """Build the fixture layout, a state and priors."""
        self.layout = crossed_layout(GRR)  # FX-06-GRR-BALANCED
        rng = random.Random(3)
        p, o = 5, 3
        self.state = GibbsState(
            10.8,
            {
                "part": tuple(rng.gauss(0, 1.2) for _ in range(p)),
                "operator": tuple(rng.gauss(0, 0.2) for _ in range(o)),
                "interaction": tuple(rng.gauss(0, 0.1) for _ in range(p * o)),
            },
            {"part": 1.5, "operator": 0.05, "interaction": 0.02, "error": 0.03},
        )
        self.priors = {
            "part": InverseGammaPrior(2.0, 1.0),
            "operator": InverseGammaPrior(2.5, 0.2),
            "interaction": InverseGammaPrior(3.0, 0.1),
            "error": InverseGammaPrior(1.5, 0.05),
        }
        self.mu_prior = (10.0, 25.0)
        self.laws = full_conditional_laws(
            self.layout, self.state, priors=self.priors, mu_prior=self.mu_prior
        )

    def _grid_moments(
        self, make_state: object, lo: float, hi: float, points: int
    ) -> tuple[float, float]:
        """Return the mean and variance of a normalised grid density.

        Args:
            make_state: Callable mapping a coordinate to a :class:`GibbsState`.
            lo: Lower end of the grid.
            hi: Upper end of the grid.
            points: Number of grid points.

        Returns:
            Mean and variance of the density proportional to the joint.

        References:
            [EQ-MEAS-MSA-024]. Trapezoid normalisation of the log joint.

        """
        xs = [lo + (hi - lo) * i / (points - 1) for i in range(points)]
        lj = [
            log_joint_density(
                self.layout,
                make_state(x),  # type: ignore[operator]
                priors=self.priors,
                mu_prior=self.mu_prior,
            )
            for x in xs
        ]
        top = max(lj)
        w = [math.exp(v - top) for v in lj]
        h = (hi - lo) / (points - 1)
        wt = [h * (0.5 if i in (0, points - 1) else 1.0) for i in range(points)]
        z = sum(a * b for a, b in zip(w, wt, strict=True))
        mean = sum(a * b * x for a, b, x in zip(w, wt, xs, strict=True)) / z
        var = (
            sum(a * b * (x - mean) ** 2 for a, b, x in zip(w, wt, xs, strict=True)) / z
        )
        return mean, var

    def test_mu_conditional_is_normal_with_stated_moments(self) -> None:
        """The conditional of ``mu`` is the normal law of the grid density."""
        law = self.laws["mu"]
        sd = math.sqrt(law.second)
        mean, var = self._grid_moments(
            lambda x: GibbsState(x, self.state.effects, self.state.variances),
            law.first - 12 * sd,
            law.first + 12 * sd,
            4001,
        )
        self.assertEqual(law.family, "normal")
        self.assertAlmostEqual(mean, law.first, delta=1e-9)
        self.assertAlmostEqual(var / law.second, 1.0, delta=1e-7)

    def test_effect_conditionals_are_normal_with_stated_moments(self) -> None:
        """One effect of each factor: grid mean and variance match the law."""
        for factor, level in (("part", 2), ("operator", 1), ("interaction", 7)):
            law = self.laws[f"effect:{factor}:{level}"]
            sd = math.sqrt(law.second)

            def make(x: float, factor: str = factor, level: int = level) -> GibbsState:
                """Return the state with one effect replaced.

                Args:
                    x: New value of the effect.
                    factor: Factor name.
                    level: Level index.

                Returns:
                    The modified state.

                References:
                    [EQ-MEAS-MSA-024]. No mathematical equation is evaluated.

                """
                eff = dict(self.state.effects)
                row = list(eff[factor])
                row[level] = x
                eff[factor] = tuple(row)
                return GibbsState(self.state.mu, eff, self.state.variances)

            mean, var = self._grid_moments(
                make, law.first - 12 * sd, law.first + 12 * sd, 4001
            )
            self.assertEqual(law.family, "normal")
            self.assertAlmostEqual(mean, law.first, delta=1e-9, msg=factor)
            self.assertAlmostEqual(var / law.second, 1.0, delta=1e-7, msg=factor)

    def test_variance_conditionals_are_inverse_gamma(self) -> None:
        """Each variance: the log joint minus the stated density is constant.

        The mean of the stated density on a log-scale grid also equals
        ``scale / (shape - 1)``.
        """
        for name in ("part", "operator", "interaction", "error"):
            law = self.laws[name]
            self.assertEqual(law.family, "inverse_gamma")
            target = InverseGammaPrior(law.first, law.second)
            mode = law.second / (law.first + 1.0)
            ts = [math.log(mode) - 8.0 + 16.0 * i / 4000 for i in range(4001)]
            diffs = []
            for t in ts:
                var = dict(self.state.variances)
                var[name] = math.exp(t)
                lj = log_joint_density(
                    self.layout,
                    GibbsState(self.state.mu, self.state.effects, var),
                    priors=self.priors,
                    mu_prior=self.mu_prior,
                )
                diffs.append(lj - target.log_pdf(math.exp(t)))
            self.assertLess(max(diffs) - min(diffs), 1e-9, msg=name)
            # normalise on the log scale (density of t = log x is f(x) x)
            logf = [
                target.log_pdf(math.exp(t)) + t for t in ts
            ]  # grid normalisation of the stated density
            top = max(logf)
            w = [math.exp(v - top) for v in logf]
            h = 16.0 / 4000
            z = h * (sum(w) - 0.5 * (w[0] + w[-1]))
            self.assertAlmostEqual(
                h
                * (
                    sum(a * math.exp(t) for a, t in zip(w, ts, strict=True))
                    - 0.5 * (w[0] * math.exp(ts[0]) + w[-1] * math.exp(ts[-1]))
                )
                / z
                / (law.second / (law.first - 1.0)),
                1.0,
                delta=1e-6,
                msg=name,
            )


def _one_way_marginal_grid(
    y: list[list[float]], pa: InverseGammaPrior, pe: InverseGammaPrior
) -> tuple[list[float], list[float], list[list[float]]]:
    """Return the exact posterior of the variances of the one-way model.

    With a flat prior on ``mu`` the latent group effects and ``mu`` integrate
    out and the posterior of ``(sigma_a^2, sigma_e^2)`` is proportional to
    ``IG(va) IG(ve) ve^(-a(n-1)/2) exp(-SSW / 2 ve) lambda^(-(a-1)/2)
    exp(-Sb / 2 lambda)`` with ``lambda = va + ve / n``.

    Args:
        y: Balanced groups.
        pa: Prior of the between variance.
        pe: Prior of the within variance.

    Returns:
        Log-spaced grids of both variances and the normalised cell masses
        (density times the log-scale cell area).

    References:
        [EQ-MEAS-MSA-024]. Derived here; checked against the dense
        restricted likelihood in the tests.

    """
    a, n = len(y), len(y[0])
    gm = [sum(r) / n for r in y]
    grand = sum(gm) / a
    ssw = sum((v - gm[i]) ** 2 for i, r in enumerate(y) for v in r)
    sb = n * sum((m - grand) ** 2 for m in gm) / n  # sum of (ybar_i - ybar)^2 * n / n
    sb = sum((m - grand) ** 2 for m in gm)
    size = 400
    ta = [
        math.log(1e-3) + (math.log(1e3) - math.log(1e-3)) * i / (size - 1)
        for i in range(size)
    ]
    te = [
        math.log(1e-4) + (math.log(1e2) - math.log(1e-4)) * i / (size - 1)
        for i in range(size)
    ]
    logs = []
    for t1 in ta:
        va = math.exp(t1)
        row = []
        for t2 in te:
            ve = math.exp(t2)
            lam = va + ve / n
            lp = (
                pa.log_pdf(va)
                + t1
                + pe.log_pdf(ve)
                + t2
                - 0.5 * a * (n - 1) * math.log(ve)
                - ssw / (2 * ve)
                - 0.5 * (a - 1) * math.log(lam)
                - sb / (2 * lam)
            )
            row.append(lp)
        logs.append(row)
    top = max(max(r) for r in logs)
    mass = [[math.exp(v - top) for v in r] for r in logs]
    total = sum(sum(r) for r in mass)
    return ta, te, [[v / total for v in r] for r in mass]


def _cholesky_logdet_solve(
    a: list[list[float]], b: list[float]
) -> tuple[float, list[float]]:
    """Return ``log det A`` and ``A^-1 b`` of a positive definite matrix.

    Args:
        a: Symmetric positive definite matrix.
        b: Right-hand side.

    Returns:
        The log determinant and the solution.

    References:
        [EQ-MEAS-MSA-024]. Cholesky factorisation.

    """
    n = len(a)
    low = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = a[i][j] - sum(low[i][k] * low[j][k] for k in range(j))
            low[i][j] = math.sqrt(s) if i == j else s / low[j][j]
    logdet = 2.0 * sum(math.log(low[i][i]) for i in range(n))
    z = [0.0] * n
    for i in range(n):
        z[i] = (b[i] - sum(low[i][k] * z[k] for k in range(i))) / low[i][i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (z[i] - sum(low[k][i] * x[k] for k in range(i + 1, n))) / low[i][i]
    return logdet, x


class OneWayPosteriorTests(unittest.TestCase):
    """The Gibbs sampler against the exact marginal posterior."""

    Y = [GRR[i][0] + GRR[i][1] + GRR[i][2] for i in range(5)]  # FX-06-GRR-BALANCED

    def test_marginal_formula_equals_dense_restricted_likelihood(self) -> None:
        """The closed form differs from the dense REML log density by a constant."""
        y = [row[:3] for row in self.Y[:3]]
        a, n = 3, 3
        gm = [sum(r) / n for r in y]
        grand = sum(gm) / a
        ssw = sum((v - gm[i]) ** 2 for i, r in enumerate(y) for v in r)
        sb = sum((m - grand) ** 2 for m in gm)
        flat = [v for r in y for v in r]

        def closed(va: float, ve: float) -> float:
            """Return the closed-form log marginal (no prior).

            Args:
                va: Between variance.
                ve: Within variance.

            Returns:
                The log density up to a constant.

            References:
                [EQ-MEAS-MSA-024]. Evaluates the marginal formula.

            """
            lam = va + ve / n
            return (
                -0.5 * a * (n - 1) * math.log(ve)
                - ssw / (2 * ve)
                - 0.5 * (a - 1) * math.log(lam)
                - sb / (2 * lam)
            )

        def dense(va: float, ve: float) -> float:
            """Return the dense restricted log likelihood.

            Args:
                va: Between variance.
                ve: Within variance.

            Returns:
                ``-(log|S| + log(1' S^-1 1) + r' S^-1 r) / 2`` with the
                generalised-least-squares residual ``r``.

            References:
                [EQ-MEAS-MSA-024]. Matrix evaluation of the same density.

            """
            size = a * n
            sig = [
                [
                    (ve if i == j else 0.0) + (va if i // n == j // n else 0.0)
                    for j in range(size)
                ]
                for i in range(size)
            ]
            logdet, sy = _cholesky_logdet_solve(sig, flat)
            _, s1 = _cholesky_logdet_solve(sig, [1.0] * size)
            one_s_one = sum(s1)
            gls = sum(s1[i] * flat[i] for i in range(size)) / one_s_one
            res = [v - gls for v in flat]
            _, sr = _cholesky_logdet_solve(sig, res)
            quad = sum(r * s for r, s in zip(res, sr, strict=True))
            del sy
            return -0.5 * (logdet + math.log(one_s_one) + quad)

        pairs = [(0.4, 0.07), (1.7, 0.2), (0.05, 0.9), (3.0, 0.01)]
        base = closed(*pairs[0]) - dense(*pairs[0])
        for pr in pairs[1:]:
            self.assertAlmostEqual(closed(*pr) - dense(*pr), base, delta=1e-9)

    def test_gibbs_matches_exact_posterior_within_batch_mean_error(self) -> None:
        """Posterior means of log variances and of the ICC against the grid."""
        pa = InverseGammaPrior(2.0, 0.5)
        pe = InverseGammaPrior(2.0, 0.05)
        ta, te, mass = _one_way_marginal_grid(self.Y, pa, pe)
        ex_la = sum(mass[i][j] * ta[i] for i in range(len(ta)) for j in range(len(te)))
        ex_le = sum(mass[i][j] * te[j] for i in range(len(ta)) for j in range(len(te)))
        ex_icc = sum(
            mass[i][j] * math.exp(ta[i]) / (math.exp(ta[i]) + math.exp(te[j]))
            for i in range(len(ta))
            for j in range(len(te))
        )
        res = gibbs_variance_components(
            one_way_layout(self.Y),
            priors={"group": pa, "error": pe},
            draws=24000,
            burn_in=500,
            seed=20261203,
        )
        for name, exact, series in (
            ("log between", ex_la, [math.log(v) for v in res.chains["between"]]),
            ("log within", ex_le, [math.log(v) for v in res.chains["within"]]),
            ("icc", ex_icc, list(res.chains["icc"])),
        ):
            batches = [series[k * 1200 : (k + 1) * 1200] for k in range(20)]
            means = [sum(b) / len(b) for b in batches]
            grand = sum(means) / 20
            mcse = math.sqrt(sum((m - grand) ** 2 for m in means) / 19 / 20)
            self.assertLess(abs(grand - exact), 4.0 * mcse, msg=f"{name}: {mcse}")


class GibbsCoverageTests(unittest.TestCase):
    """Seeded coverage of the credible intervals with its standard error."""

    def test_prior_averaged_coverage_one_way(self) -> None:
        """Parameters drawn from the prior are covered at the nominal share."""
        rng = random.Random(101)
        pri = InverseGammaPrior(3.0, 2.0)
        reps = 80
        hit = {"between": 0, "within": 0, "icc": 0}
        for rep in range(reps):
            va, ve = _ig(rng, 3.0, 2.0), _ig(rng, 3.0, 2.0)
            mu = rng.gauss(0.0, 2.0)
            y = [
                [mu + g + rng.gauss(0.0, math.sqrt(ve)) for _ in range(3)]
                for g in (rng.gauss(0.0, math.sqrt(va)) for _ in range(8))
            ]
            res = gibbs_variance_components(
                one_way_layout(y),
                priors=pri,
                mu_prior=(0.0, 4.0),
                draws=400,
                burn_in=100,
                seed=rep,
            )
            truth = {"between": va, "within": ve, "icc": va / (va + ve)}
            for k in hit:
                iv = res.intervals[k]
                hit[k] += iv.lower <= truth[k] <= iv.upper
        mcse = math.sqrt(0.95 * 0.05 / reps)
        REPORT["sbc_one_way"] = ({k: v / reps for k, v in hit.items()}, reps, mcse)
        for k, v in hit.items():
            self.assertLess(
                abs(v / reps - 0.95), 4 * mcse + 0.02, msg=f"{k}: {v / reps}"
            )

    def test_prior_averaged_coverage_crossed(self) -> None:
        """Same for the four variances of the crossed model."""
        rng = random.Random(202)
        pri = InverseGammaPrior(3.0, 2.0)
        names = ("part", "operator", "interaction", "repeatability")
        reps = 50
        hit = dict.fromkeys(names, 0)
        for rep in range(reps):
            v = {k: _ig(rng, 3.0, 2.0) for k in names}
            mu = rng.gauss(0.0, 2.0)
            pe = [rng.gauss(0.0, math.sqrt(v["part"])) for _ in range(4)]
            oe = [rng.gauss(0.0, math.sqrt(v["operator"])) for _ in range(3)]
            y = []
            for i in range(4):
                row = []
                for j in range(3):
                    c = mu + pe[i] + oe[j] + rng.gauss(0.0, math.sqrt(v["interaction"]))
                    row.append(
                        [
                            c + rng.gauss(0.0, math.sqrt(v["repeatability"]))
                            for _ in range(2)
                        ]
                    )
                y.append(row)
            res = gibbs_variance_components(
                crossed_layout(y),
                priors=pri,
                mu_prior=(0.0, 4.0),
                draws=300,
                burn_in=100,
                seed=rep,
            )
            for k in names:
                iv = res.intervals[k]
                hit[k] += iv.lower <= v[k] <= iv.upper
        mcse = math.sqrt(0.95 * 0.05 / reps)
        REPORT["sbc_crossed"] = ({k: v / reps for k, v in hit.items()}, reps, mcse)
        for k, h in hit.items():
            self.assertLess(
                abs(h / reps - 0.95), 4 * mcse + 0.03, msg=f"{k}: {h / reps}"
            )

    def test_frequentist_coverage_fixed_truth_one_way(self) -> None:
        """At fixed true variances the share is reported, not nominal.

        With ten groups of three readings, ``sigma_a^2 = 1``,
        ``sigma_e^2 = 0.25`` and the default weak prior, the intervals of the
        within variance are close to nominal and that of the between
        variance and the ICC are below it.
        """
        rng = random.Random(303)
        reps = 80
        hit = {"between": 0, "within": 0, "icc": 0}
        for rep in range(reps):
            y = [
                [5.0 + g + rng.gauss(0.0, 0.5) for _ in range(3)]
                for g in (rng.gauss(0.0, 1.0) for _ in range(10))
            ]
            res = gibbs_variance_components(
                one_way_layout(y), draws=400, burn_in=100, seed=rep
            )
            truth = {"between": 1.0, "within": 0.25, "icc": 0.8}
            for k in hit:
                iv = res.intervals[k]
                hit[k] += iv.lower <= truth[k] <= iv.upper
        share = {k: v / reps for k, v in hit.items()}
        mcse = math.sqrt(0.9 * 0.1 / reps)
        REPORT["freq_one_way"] = (share, reps, mcse)
        self.assertGreater(share["within"], 0.95 - 4 * mcse - 0.05)
        for k in ("between", "icc"):
            self.assertGreater(share[k], 0.70, msg=f"{k}: {share[k]}")

    def test_fixture_run_is_ordered_and_seeded(self) -> None:
        """FX-06-GRR-BALANCED: intervals ordered, reproducible, validated."""
        lay = crossed_layout(GRR)
        a = gibbs_variance_components(lay, draws=300, burn_in=50, seed=7)
        b = gibbs_variance_components(lay, draws=300, burn_in=50, seed=7)
        self.assertEqual(a.chains["part"], b.chains["part"])
        for k, iv in a.intervals.items():
            self.assertLess(iv.lower, iv.upper, msg=k)
            self.assertIn("Gibbs", iv.method)
        self.assertGreater(
            a.intervals["part"].estimate, a.intervals["repeatability"].estimate
        )
        with self.assertRaises(ValueError):
            gibbs_variance_components(lay, draws=10)
        with self.assertRaises(ValueError):
            gibbs_variance_components(lay, level=1.0)
        with self.assertRaises(ValueError):
            one_way_layout([[1.0, 2.0], [3.0]])
        with self.assertRaises(ValueError):
            crossed_layout([[[1.0, 2.0]], [[3.0, 4.0]]])
        with self.assertRaises(ValueError):
            gibbs_variance_components(lay, priors={"nope": InverseGammaPrior(1.0, 1.0)})


# ------------------------------------------------------ unit-level resampling


class ClusterBootstrapTests(unittest.TestCase):
    """The part-level bootstrap and its comparison with resampled readings."""

    def test_fx_06_grr_balanced_kernel_equals_study_components(self) -> None:
        """FX-06-GRR-BALANCED: the resampling kernel reproduces the ANOVA."""
        comp = _crossed_components(GRR, range(5), 3, 2)
        study = crossed_gauge_study(GRR).components
        for got, key in zip(
            comp, ("repeatability", "interaction", "operator", "part"), strict=True
        ):
            self.assertAlmostEqual(got, study[key], delta=1e-12 * max(1.0, abs(got)))
        for got, text in zip(
            comp,
            ("0.014", "-0.0007916666667", "0.03329166667", "2.139875"),
            strict=True,
        ):
            self.assertLessEqual(abs(got - float(text)), half_unit(text))

    def test_resampled_parts_equal_the_duplicated_study(self) -> None:
        """Drawing parts ``[0, 0, 2, 4, 4]`` equals the ANOVA of that array."""
        rows = [0, 0, 2, 4, 4]
        comp = _crossed_components(GRR, rows, 3, 2)
        study = crossed_gauge_study([GRR[i] for i in rows]).components
        for got, key in zip(
            comp, ("repeatability", "interaction", "operator", "part"), strict=True
        ):
            self.assertAlmostEqual(got, study[key], delta=1e-12 * max(1.0, abs(got)))

    def test_repeatability_is_unbiased_over_all_resamples(self) -> None:
        """Enumeration of the 27 resamples of three parts (derived identity).

        The residual sum of squares is additive over parts and its divisor
        is proportional to the number of parts, so the mean of the
        repeatability over all equally likely resamples is ``MS_E``.
        """
        y3 = GRR[:3]
        mse = crossed_gauge_study(y3).mean_squares["E"]
        vals = [
            _crossed_components(y3, rows, 3, 2)[0]
            for rows in itertools.product(range(3), repeat=3)
        ]
        self.assertEqual(len(vals), 27)
        self.assertAlmostEqual(sum(vals) / 27, mse, delta=1e-12)

    def test_interface(self) -> None:
        """Labels, seeding and validation of the bootstrap."""
        a = crossed_cluster_bootstrap(GRR, replicates=150, seed=4)
        b = crossed_cluster_bootstrap(GRR, replicates=150, seed=4)
        c = crossed_cluster_bootstrap(GRR, resample="readings", replicates=150, seed=4)
        self.assertEqual(a.intervals["part"].lower, b.intervals["part"].lower)
        self.assertIn("by parts", a.intervals["part"].method)
        self.assertIn("naive", c.intervals["part"].method)
        self.assertAlmostEqual(
            a.intervals["part"].estimate, crossed_gauge_study(GRR).components["part"]
        )
        with self.assertRaises(ValueError):
            crossed_cluster_bootstrap(GRR, resample="cells")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            crossed_cluster_bootstrap(GRR, replicates=10)

    def test_coverage_against_the_true_sampling_distribution(self) -> None:
        """Parts as units cover better than readings on a known model.

        Known model: 20 parts, 3 operators with fixed effects (-0.3, 0, 0.3),
        two readings; ``sigma_P = 1``, ``sigma_PO = 0.1``, ``sigma_e = 0.15``.
        The estimands are the limits of the estimators: ``GRR = sigma_e^2 +
        0.09 + sigma_PO^2`` (the fixed-effect variance with divisor
        ``o - 1``), the part variance 1 and 100 GRR / (GRR + 1).
        """
        shares = coverage_known_model(reps=60, replicates=149)
        mcse = math.sqrt(0.9 * 0.1 / 60)
        REPORT["cluster"] = (shares, 60, mcse)
        self.assertGreater(shares["parts"]["grr_variance"], 0.95 - 5 * mcse - 0.05)
        for k in ("grr_variance", "percent_contribution", "part"):
            self.assertLess(shares["readings"][k] + 3 * mcse, shares["parts"][k], msg=k)
        self.assertLess(shares["readings"]["part"], 0.5)
        self.assertLess(shares["readings"]["percent_contribution"], 0.6)


def coverage_known_model(*, reps: int, replicates: int) -> dict[str, dict[str, float]]:
    """Return the coverage shares of both resampling schemes on a known model.

    Args:
        reps: Simulated studies.
        replicates: Bootstrap replicates per study.

    Returns:
        Shares of the 95 % intervals that contain the true value, by scheme
        and quantity.

    References:
        [EQ-MEAS-MSA-025]. Simulation of the sampling distribution.

    """
    parts, ops, rep = 20, 3, 2
    beta = (-0.3, 0.0, 0.3)
    s_p, s_po, s_e = 1.0, 0.1, 0.15
    s_o = sum(b * b for b in beta) / (ops - 1)
    grr = s_e**2 + s_o + s_po**2
    truth = {
        "grr_variance": grr,
        "percent_contribution": 100.0 * grr / (grr + s_p**2),
        "part": s_p**2,
    }
    rng = random.Random(5)
    hits = {m: dict.fromkeys(truth, 0) for m in ("parts", "readings")}
    for k in range(reps):
        pe = [rng.gauss(0.0, s_p) for _ in range(parts)]
        y = []
        for i in range(parts):
            row = []
            for j in range(ops):
                c = 10.0 + pe[i] + beta[j] + rng.gauss(0.0, s_po)
                row.append([c + rng.gauss(0.0, s_e) for _ in range(rep)])
            y.append(row)
        for scheme in hits:
            res = crossed_cluster_bootstrap(
                y,
                resample=scheme,  # type: ignore[arg-type]
                replicates=replicates,
                seed=k,
            )
            for q in truth:
                iv = res.intervals[q]
                hits[scheme][q] += iv.lower <= truth[q] <= iv.upper
    return {m: {q: v / reps for q, v in d.items()} for m, d in hits.items()}


# ------------------------------------------------ run lengths, estimated baseline


class ShewhartEstimatedArlTests(unittest.TestCase):
    """Shewhart chart with centre and standard deviation estimated."""

    def test_conditional_arl_is_the_reciprocal_signal_probability(self) -> None:
        """At known parameters the run length is ``1 / (2 Q(L))``."""
        for big_l in (2.0, 3.0, 3.5):
            self.assertAlmostEqual(
                shewhart_conditional_arl(0.0, 1.0, n=4, width=big_l),
                1.0 / (2.0 * _phi_tail(big_l)),
                delta=1e-12 / (2.0 * _phi_tail(big_l)),
            )

    def test_conditional_arl_matches_simulated_geometric_runs(self) -> None:
        """Fixed estimates ``z = 0.3``, ``w = 0.8``, shift 1: simulation."""
        z, w, n, big_l, shift = 0.3, 0.8, 4, 2.5, 1.0
        exact = shewhart_conditional_arl(z, w, n=n, width=big_l, shift=shift)
        rng = random.Random(8)
        runs = 12000
        lengths = []
        a = math.sqrt(n) * (shift - z)
        for _ in range(runs):
            t = 1
            while abs(rng.gauss(a, 1.0)) <= big_l * w:
                t += 1
            lengths.append(t)
        mean = sum(lengths) / runs
        sd = math.sqrt(sum((v - mean) ** 2 for v in lengths) / (runs - 1))
        REPORT["cond_geometric"] = (mean, exact, sd / math.sqrt(runs))
        self.assertLess(abs(mean - exact), 4.0 * sd / math.sqrt(runs))

    def test_known_parameter_value_and_limit_in_m(self) -> None:
        """Equal to the known-parameter run length as ``m`` grows."""
        errs = []
        for m in (50, 500, 5000, 100000):
            res = shewhart_arl_estimated(m, n=5, width=3.0)
            errs.append(
                abs(res.value - res.known_parameter_arl) / res.known_parameter_arl
            )
            self.assertAlmostEqual(
                res.known_parameter_arl, 1.0 / (2.0 * _phi_tail(3.0)), delta=1e-9
            )
            self.assertLess(res.relative_change, 1e-8)
            self.assertTrue(res.finite_expectation)
        self.assertTrue(all(a > b for a, b in itertools.pairwise(errs)), msg=str(errs))
        self.assertLess(errs[-1], 5e-4)

    def test_average_matches_direct_simulation(self) -> None:
        """Estimated centre and pooled variance from raw reference readings."""
        m, n, big_l = 10, 5, 2.0
        res = shewhart_arl_estimated(m, n=n, width=big_l)
        rng = random.Random(21)
        runs = 20000
        lengths = []
        df = m * (n - 1)
        for _ in range(runs):
            groups = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(m)]
            gm = [sum(g) / n for g in groups]
            centre = sum(gm) / m
            s2 = sum((v - gm[i]) ** 2 for i, g in enumerate(groups) for v in g) / df
            half = big_l * math.sqrt(s2 / n)
            t = 1
            while abs(rng.gauss(0.0, 1.0 / math.sqrt(n)) - centre) <= half:
                t += 1
            lengths.append(t)
        mean = sum(lengths) / runs
        sd = math.sqrt(sum((v - mean) ** 2 for v in lengths) / (runs - 1))
        REPORT["shewhart_direct"] = (mean, res.value, sd / math.sqrt(runs))
        self.assertLess(abs(mean - res.value), 4.0 * sd / math.sqrt(runs))
        self.assertEqual(res.variance_df, df)

    def test_average_matches_monte_carlo_over_the_estimates(self) -> None:
        """Mean of the conditional run length over drawn estimates."""
        m, n, big_l, shift = 30, 3, 3.0, 1.0
        res = shewhart_arl_estimated(m, n=n, width=big_l, shift=shift)
        rng = random.Random(33)
        reps = 40000
        df = m * (n - 1)
        vals = []
        for _ in range(reps):
            z = rng.gauss(0.0, 1.0 / math.sqrt(m * n))
            w = math.sqrt(rng.gammavariate(df / 2.0, 2.0) / df)
            vals.append(shewhart_conditional_arl(z, w, n=n, width=big_l, shift=shift))
        mean = sum(vals) / reps
        sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (reps - 1))
        REPORT["shewhart_mc"] = (mean, res.value, sd / math.sqrt(reps))
        self.assertLess(abs(mean - res.value), 4.0 * sd / math.sqrt(reps))

    def test_tail_exponent_of_the_run_length(self) -> None:
        """``log(1 / p) ~ (L w - a)^2 / 2`` in the tail (finiteness argument)."""
        big_l = 3.0
        for w in (5.0, 7.0, 9.0):
            val = math.log(shewhart_conditional_arl(0.0, w, n=1, width=big_l))
            self.assertAlmostEqual(val / ((big_l * w) ** 2 / 2.0), 1.0, delta=0.05)

    def test_finite_expectation_condition(self) -> None:
        """The condition is the negative definiteness of the tail quadratic form."""
        self.assertFalse(_finite_condition(10, 9, 3.0, 1.0))  # df = L^2
        self.assertFalse(_finite_condition(1, 100, 3.0, 1.0))  # m <= kappa^2
        self.assertTrue(_finite_condition(50, 245, 3.0, 1.0))
        # the determinant criterion on a grid agrees with a direct eigenvalue test
        for m, df in itertools.product((2, 3, 5, 12, 40), (5, 10, 14, 30, 100)):
            big_l, kappa = 3.0, 1.0
            a11 = df - big_l**2
            a12 = -big_l * kappa / math.sqrt(m)
            a22 = 1.0 - kappa**2 / m
            tr, det = a11 + a22, a11 * a22 - a12 * a12
            disc = math.sqrt(max(tr * tr / 4.0 - det, 0.0))
            positive = tr / 2.0 - disc > 0.0
            self.assertEqual(_finite_condition(m, df, big_l, kappa), positive)
        small = shewhart_arl_estimated(3, n=1, width=3.0)
        self.assertFalse(small.finite_expectation)
        self.assertTrue(any("tail condition" in s for s in small.notes))

    def test_validation(self) -> None:
        """Out-of-range inputs raise."""
        with self.assertRaises(ValueError):
            shewhart_arl_estimated(1)
        with self.assertRaises(ValueError):
            shewhart_arl_estimated(10, width=0.0)
        with self.assertRaises(ValueError):
            shewhart_conditional_arl(0.0, -1.0, n=1, width=3.0)


class EwmaEstimatedArlTests(unittest.TestCase):
    """EWMA chart with centre and standard deviation estimated."""

    def test_lambda_one_is_the_shewhart_chart(self) -> None:
        """With ``lambda = 1`` the Nystrom solution equals ``1 / p``."""
        for z, w, shift in ((0.0, 1.0, 0.0), (0.2, 0.9, 0.5), (-0.1, 1.2, 1.0)):
            ew = ewma_conditional_arl(
                z, w, n=3, smoothing=1.0, width=2.8, shift=shift, nodes=40
            )
            sh = shewhart_conditional_arl(z, w, n=3, width=2.8, shift=shift)
            self.assertAlmostEqual(ew / sh, 1.0, delta=1e-8)

    def test_conditional_arl_matches_brook_evans(self) -> None:
        """Nystrom against the Markov chain of the existing monitor."""
        for z, w, shift in ((0.0, 1.0, 0.0), (0.3, 0.8, 0.0), (-0.2, 1.1, 0.7)):
            n, lam, big_l = 2, 0.2, 2.7
            a = math.sqrt(n) * (shift - z)
            mine = ewma_conditional_arl(
                z, w, n=n, smoothing=lam, width=big_l, shift=shift
            )
            ref = ewma_arl(lam, big_l * w, shift=a, n_states=151)
            self.assertAlmostEqual(mine / ref, 1.0, delta=2e-3, msg=f"{z},{w}")

    def test_average_matches_direct_simulation(self) -> None:
        """EWMA of individual readings with estimated centre and sd."""
        m, lam, big_l = 25, 0.2, 2.5
        res = ewma_arl_estimated(m, smoothing=lam, width=big_l)
        self.assertTrue(res.finite_expectation)
        self.assertLess(res.relative_change, 1e-4)
        rng = random.Random(55)
        runs = 4000
        lengths = []
        coef = big_l * math.sqrt(lam / (2.0 - lam))
        for _ in range(runs):
            ref = [rng.gauss(0.0, 1.0) for _ in range(m)]
            centre = sum(ref) / m
            sd = math.sqrt(sum((v - centre) ** 2 for v in ref) / (m - 1))
            limit = coef * sd
            s = 0.0
            t = 0
            while True:
                t += 1
                s = lam * (rng.gauss(0.0, 1.0) - centre) + (1.0 - lam) * s
                if abs(s) > limit:
                    break
            lengths.append(t)
        mean = sum(lengths) / runs
        sd_len = math.sqrt(sum((v - mean) ** 2 for v in lengths) / (runs - 1))
        REPORT["ewma_direct"] = (mean, res.value, sd_len / math.sqrt(runs))
        self.assertLess(abs(mean - res.value), 4.0 * sd_len / math.sqrt(runs))
        self.assertEqual(res.variance_df, m - 1)

    def test_known_parameter_limit_in_m(self) -> None:
        """The average approaches the known-parameter run length with ``m``."""
        known = ewma_arl(0.2, 2.5, n_states=201)
        errs = []
        for m in (60, 6000):
            res = ewma_arl_estimated(
                m, smoothing=0.2, width=2.5, nodes=16, panels=(2, 3), order=8
            )
            errs.append(abs(res.value - known) / known)
            self.assertAlmostEqual(res.known_parameter_arl / known, 1.0, delta=3e-4)
        self.assertGreater(errs[0], 20.0 * errs[1])  # error shrinks like 1 / m
        self.assertLess(errs[1], 5e-3)

    def test_validation(self) -> None:
        """Out-of-range inputs raise."""
        with self.assertRaises(ValueError):
            ewma_arl_estimated(10, smoothing=0.0, width=2.5)
        with self.assertRaises(ValueError):
            ewma_conditional_arl(0.0, 1.0, n=1, smoothing=0.2, width=2.5, nodes=4)


if __name__ == "__main__":
    unittest.main()
