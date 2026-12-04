"""Tests of the calibration benchmark for MCMC, SBC and multilevel Monte Carlo.

Reference values come from routes written here: exact ``fractions.Fraction``
arithmetic for the mean of the Euler payoff of geometric Brownian motion and
for the precision matrix of the correlated normal target, the exact binomial
mass function for the power of the verdict rule, a Wilson interval and a
chi-square survival function rewritten from their formulas, and a by-hand
replay of the first random numbers of a stream for the coupling of the level
sampler. The stored result files of ``benchmarks/mcmc_mlmc_calibration.py`` are
checked against the protocol digest written out below, and every coverage,
verdict, ratio and pooled test statistic is recomputed from the stored
columns. A few replicates are rerun from their seeds. No test asserts an
expected outcome of the calibration rows: the stored verdicts are results.

References:
    [EQ-MCMC-MCSE-001], [EQ-MC-MLMC-001], [EQ-SBC-RANK-001],
    [REF-WILSON-1927].

"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import mcmc_mlmc_calibration as bench  # noqa: E402
from probstat.foundations import RandomStream  # noqa: E402
from probstat.inference import adaptive_metropolis  # noqa: E402

RESULTS = ROOT / "benchmarks" / "results"
HAS_SCIPY = importlib.util.find_spec("scipy") is not None


def _wilson(hits: int, n: int) -> tuple[float, float]:
    """Return the 95 percent Wilson limits, written out here.

    References:
        [REF-WILSON-1927]. The formula is rewritten, not imported.

    """
    z = 1.959963984540054
    share = hits / n
    centre = (share + z * z / (2 * n)) / (1 + z * z / n)
    half = (
        z * math.sqrt(share * (1 - share) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    )
    return max(0.0, centre - half), min(1.0, centre + half)


def _chi_square_sf(statistic: float, df: int) -> float:
    """Return ``P(chi2_df > statistic)`` as the upper regularized gamma function.

    The lower function is summed by its power series for
    ``statistic < df / 2 + 1`` and the upper function by a continued fraction
    otherwise (both rewritten here from the standard expansions).

    References:
        Classical expansions of the incomplete gamma function; no registry
        key.

    """
    a = df / 2.0
    x = statistic / 2.0
    log_prefactor = a * math.log(x) - x - math.lgamma(a)
    if x < a + 1.0:
        term = 1.0 / a
        total = term
        n = a
        while abs(term) > 1e-17 * abs(total):
            n += 1.0
            term *= x / n
            total += term
        return 1.0 - total * math.exp(log_prefactor)
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-16:
            break
    return math.exp(log_prefactor) * h


def _quantile7(values: list[float], probability: float) -> float:
    """Return the type-7 quantile, written out here.

    References:
        [EQ-STAT-QUANT-001].

    """
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (position - low) * (ordered[high] - ordered[low])


_LITERAL_PAYLOAD = {
    "units": [
        ["gauss1d-d200", "mcmc", 0, "gauss1d", 200],
        ["gauss1d-d1000", "mcmc", 1, "gauss1d", 1000],
        ["gauss1d-d5000", "mcmc", 2, "gauss1d", 5000],
        ["gauss2d-d200", "mcmc", 3, "gauss2d", 200],
        ["gauss2d-d1000", "mcmc", 4, "gauss2d", 1000],
        ["gauss2d-d5000", "mcmc", 5, "gauss2d", 5000],
        ["gamma1d-d200", "mcmc", 6, "gamma1d", 200],
        ["gamma1d-d1000", "mcmc", 7, "gamma1d", 1000],
        ["gamma1d-d5000", "mcmc", 8, "gamma1d", 5000],
        ["nc-accept-gamma-d200", "mcmc", 9, "nc-accept-gamma", 200],
        ["nc-accept-gamma-d1000", "mcmc", 10, "nc-accept-gamma", 1000],
        ["nc-accept-gamma-d5000", "mcmc", 11, "nc-accept-gamma", 5000],
        ["nc-rate-gamma-d200", "mcmc", 12, "nc-rate-gamma", 200],
        ["nc-rate-gamma-d1000", "mcmc", 13, "nc-rate-gamma", 1000],
        ["nc-rate-gamma-d5000", "mcmc", 14, "nc-rate-gamma", 5000],
        ["mlmc-L3-n500", "mlmc", 15, "mlmc-L3-n500", 0],
        ["mlmc-L3-n4000", "mlmc", 16, "mlmc-L3-n4000", 0],
        ["mlmc-L5-n4000", "mlmc", 17, "mlmc-L5-n4000", 0],
        ["sbc-exact", "sbc", 18, "sbc-exact", 0],
        ["sbc-rwm-thin10", "sbc", 19, "sbc-rwm-thin10", 0],
        ["sbc-rwm-thin1", "sbc", 20, "sbc-rwm-thin1", 0],
        ["sbc-nc-accept", "sbc", 21, "sbc-nc-accept", 0],
        ["sbc-nc-misspec", "sbc", 22, "sbc-nc-misspec", 0],
    ],
    "bases": {"development": 4000000, "validation": 8000000},
    "block": 10000,
    "replicates": 400,
    "z_se": 2.0,
    "nominal": 0.9545,
    "draw_grid": [200, 1000, 5000],
    "chains": 4,
    "warmup": 1000,
    "wrong_rule_sd": 2.0,
    "gamma": [3.0, 1.5, 1.65],
    "gauss1d": [2.0, 1.5],
    "gauss2d": [[1.0, -2.0], [[1.0, 1.8], [1.8, 4.0]]],
    "targets": [
        ["gauss1d", "library", [2.0], [[7.0], [4.0], [0.0], [-2.0]]],
        [
            "gauss2d",
            "library",
            [1.0, -2.0],
            [[-2.0, -6.0], [3.0, -6.0], [-2.0, 2.0], [4.0, 3.0]],
        ],
        ["gamma1d", "library", [2.0], [[0.5], [1.0], [3.0], [5.0]]],
        ["nc-accept-gamma", "wrong-accept", [2.0], [[0.5], [1.0], [3.0], [5.0]]],
        ["nc-rate-gamma", "library", [2.0], [[0.5], [1.0], [3.0], [5.0]]],
    ],
    "negative": ["nc-accept-gamma", "nc-rate-gamma"],
    "mlmc": {
        "mu": 1.0,
        "sigma": 0.5,
        "specs": [
            ["mlmc-L3-n500", 3, 500],
            ["mlmc-L3-n4000", 3, 4000],
            ["mlmc-L5-n4000", 5, 4000],
        ],
    },
    "sbc": {
        "configs": [
            "sbc-exact",
            "sbc-rwm-thin10",
            "sbc-rwm-thin1",
            "sbc-nc-accept",
            "sbc-nc-misspec",
        ],
        "calibrated": ["sbc-exact", "sbc-rwm-thin10"],
        "runs": 20,
        "replicates": 300,
        "draws": 99,
        "warmup": 100,
        "thin": 10,
        "observations": 5,
        "misspec_noise": 1.25,
        "pooled_level": 0.01,
        "run_level": 0.05,
    },
    "rhat_thresholds": [1.01, 1.1],
    "verdict_rule": "wilson upper limit below nominal is below 0.9545",
}


class ProtocolTests(unittest.TestCase):
    """The protocol is a table of literals that agrees with its closed forms."""

    def test_digest_matches_the_literal_payload(self) -> None:
        """The digest of the module equals that of the payload written here."""
        text = json.dumps(_LITERAL_PAYLOAD, sort_keys=True)
        expected = hashlib.sha256(text.encode("utf-8")).hexdigest()
        self.assertEqual(bench.protocol_fingerprint(), expected)

    def test_seed_blocks_are_disjoint_and_follow_the_formula(self) -> None:
        """Unit ``c``, replicate ``i`` has seed ``base + 10000 c + i``."""
        bench.assert_disjoint_partitions()
        for unit in bench.UNITS:
            for name, base in (("development", 4000000), ("validation", 8000000)):
                block = bench.seed_block(unit, name, 3)
                self.assertEqual(
                    list(block), [base + 10000 * unit.number + i for i in range(3)]
                )
        with self.assertRaises(ValueError):
            bench.seed_block(bench.UNITS[0], "validation", bench.BLOCK + 1)
        self.assertEqual([u.number for u in bench.UNITS], list(range(23)))

    def test_power_of_the_rule_is_an_exact_binomial_sum(self) -> None:
        """The figures quoted in the protocol follow from the mass function."""
        m = 400
        refuse = [h for h in range(m + 1) if _wilson(h, m)[1] < 0.9545]
        self.assertEqual(refuse, list(range(max(refuse) + 1)))
        for p, low, high in (
            (0.9545, 0.027, 0.029),
            (0.9245, 0.75, 0.76),
            (0.9045, 0.98, 0.99),
            (0.8545, 0.9999, 1.0),
        ):
            exact = sum(math.comb(m, h) * p**h * (1 - p) ** (m - h) for h in refuse)
            self.assertAlmostEqual(bench.power_of_rule(m, p), exact, places=10)
            self.assertTrue(low < exact <= high, (p, exact))

    def test_closed_forms_of_the_targets(self) -> None:
        """Exact means, the precision matrix and the wrong-rule mean."""
        # Level means of the Euler payoff are (1 + mu / 2^l)^(2^l).
        for level in range(6):
            exact = (1 + Fraction(1, 2**level)) ** (2**level)
            self.assertAlmostEqual(
                bench.finest_level_mean(level), float(exact), delta=1e-14 * float(exact)
            )
        # The inverse of [[1, 9/5], [9/5, 4]] is [[4, -9/5], [-9/5, 1]] / (19/25).
        sigma = [[Fraction(1), Fraction(9, 5)], [Fraction(9, 5), Fraction(4)]]
        det = sigma[0][0] * sigma[1][1] - sigma[0][1] ** 2
        self.assertEqual(det, Fraction(19, 25))
        inverse = [
            [sigma[1][1] / det, -sigma[0][1] / det],
            [-sigma[0][1] / det, sigma[0][0] / det],
        ]
        for x0, x1 in ((1.0, -2.0), (2.5, 0.25), (-1.0, -6.0)):
            d = (Fraction(x0) - 1, Fraction(x1) + 2)
            quad = sum(d[i] * inverse[i][j] * d[j] for i in range(2) for j in range(2))
            self.assertAlmostEqual(
                bench._log_gauss2d((x0, x1)), -0.5 * float(quad), places=12
            )
        # p^(1/2) of Gamma(3, 3/2) is proportional to x exp(-3x/4): Gamma(2, 3/4).
        self.assertEqual(Fraction(2) / Fraction(3, 4), Fraction(8, 3))
        self.assertEqual(Fraction(3) / Fraction(3, 2), Fraction(2))
        self.assertEqual(Fraction(3) / Fraction(33, 20), Fraction(20, 11))


class SamplerTests(unittest.TestCase):
    """The pieces of the benchmark do what the protocol says."""

    def test_level_zero_and_one_replay_by_hand(self) -> None:
        """The level sampler uses ``1 + mu h + sigma dW`` with coupled increments."""
        stream = RandomStream(11)
        fine, coarse = bench.gbm_level_sampler(0, 2, stream)
        gen = RandomStream(11).generator()
        z = [gen.gauss(0.0, 1.0) for _ in range(2)]
        self.assertEqual(fine, [1.0 + 1.0 + 0.5 * v for v in z])
        self.assertEqual(coarse, [0.0, 0.0])
        fine, coarse = bench.gbm_level_sampler(1, 2, RandomStream(12))
        gen = RandomStream(12).generator()
        root = math.sqrt(0.5)
        for index in range(2):
            a = root * gen.gauss(0.0, 1.0)
            b = root * gen.gauss(0.0, 1.0)
            expected_fine = (1.0 + 0.5 + 0.5 * a) * (1.0 + 0.5 + 0.5 * b)
            expected_coarse = 1.0 + 1.0 + 0.5 * (a + b)
            self.assertAlmostEqual(fine[index], expected_fine, places=14)
            self.assertAlmostEqual(coarse[index], expected_coarse, places=14)

    def test_level_means_are_the_closed_form_within_four_standard_errors(self) -> None:
        """Fixed seed: the sample mean of the fine payoff matches ``(1+mu h)^N``."""
        for level in (1, 3):
            fine, _ = bench.gbm_level_sampler(level, 20000, RandomStream(5 + level))
            mean = math.fsum(fine) / len(fine)
            var = math.fsum((v - mean) ** 2 for v in fine) / (len(fine) - 1)
            exact = float((1 + Fraction(1, 2**level)) ** (2**level))
            self.assertLess(abs(mean - exact), 4 * math.sqrt(var / len(fine)))

    def test_wrong_rule_chain_targets_the_square_root_density(self) -> None:
        """A fixed-seed chain has mean near 8/3 (not 2), the law of ``p^(1/2)``."""
        chains = bench.wrong_acceptance_chains(
            bench._log_gamma(1.5),
            ((0.5,), (1.0,), (3.0,), (5.0,)),
            draws=6000,
            warmup=500,
            proposal_sd=2.0,
            seed=3,
        )
        self.assertEqual([len(c) for c in chains], [6000] * 4)
        pooled = [v for c in chains for v in c]
        mean = math.fsum(pooled) / len(pooled)
        # Gamma(2, 3/4) has variance 2 / (3/4)^2 = 32/9; the autocorrelation time
        # of a random walk with this step is below 10, so 4 sigma is generous.
        tolerance = 4 * math.sqrt((32 / 9) * 10 / len(pooled))
        self.assertLess(abs(mean - 8 / 3), tolerance)
        self.assertGreater(abs(mean - 2.0), 2 * tolerance)

    def test_warmup_is_discarded_and_not_counted(self) -> None:
        """Each chain keeps ``draws`` states; warm-up iterations are extra."""
        result = adaptive_metropolis(
            bench._log_gamma(1.5),
            [[0.5], [1.0], [3.0], [5.0]],
            draws=50,
            warmup=1000,
            chains=4,
            seed=1,
            check_convergence=False,
        )
        for chain in result.chains:
            self.assertEqual(len(chain.samples), 50)
            self.assertEqual(chain.evaluations, 1 + 1000 + 50)
        columns = bench._mcmc_chains(bench.TARGETS[2], 50, 1)
        self.assertEqual([len(c) for c in columns[0]], [50] * 4)
        wrong = bench._mcmc_chains(bench.TARGETS[3], 50, 1)
        self.assertEqual([len(c) for c in wrong[0]], [50] * 4)

    def test_unknown_names_are_refused(self) -> None:
        """Unknown units and configurations raise."""
        with self.assertRaises(ValueError):
            bench.run_suite("development", only=["nope"])
        with self.assertRaises(ValueError):
            bench._sbc_sampler("nope", [])


class StoredResultTests(unittest.TestCase):
    """The committed validation record is consistent with the protocol."""

    @classmethod
    def setUpClass(cls) -> None:
        """Load the stored summary and replicate files.

        References:
            No mathematical equation is evaluated.

        """
        stem = "mcmc-mlmc-calibration-validation"
        cls.summary = json.loads(
            (RESULTS / f"{stem}-summary.json").read_text(encoding="utf-8")
        )
        cls.replicates = json.loads(
            (RESULTS / f"{stem}-replicates.json").read_text(encoding="utf-8")
        )
        cls.rows = {
            (row["unit"], row.get("coordinate", 0)): row for row in cls.summary["rows"]
        }

    def test_digest_and_header(self) -> None:
        """Both files carry the digest of the literal protocol, run once."""
        text = json.dumps(_LITERAL_PAYLOAD, sort_keys=True)
        expected = hashlib.sha256(text.encode("utf-8")).hexdigest()
        for stored in (self.summary, self.replicates):
            self.assertEqual(stored["protocol_sha256"], expected)
            self.assertEqual(stored["partition"], "validation")
            self.assertEqual(stored["scale"], 1.0)
        self.assertEqual(len(self.summary["rows"]), 26)
        self.assertEqual(
            sorted(self.replicates["columns_by_unit"]),
            sorted(u.name for u in bench.UNITS),
        )

    def test_mcmc_rows_follow_from_the_columns(self) -> None:
        """Hits, Wilson limits, verdicts, ratios, ESS and R-hat are recomputed."""
        count = 0
        for unit in bench.UNITS:
            if unit.kind != "mcmc":
                continue
            target = next(t for t in bench.TARGETS if t.name == unit.target)
            coordinates = self.replicates["columns_by_unit"][unit.name]["coordinates"]
            for k, truth in enumerate(target.truths):
                row = self.rows[(unit.name, k)]
                cols = coordinates[k]
                m = len(cols["mean"])
                self.assertEqual(m, 400)
                self.assertEqual(row["replicates"], m)
                self.assertEqual(row["truth"], truth)
                self.assertEqual(row["draws_per_chain"], unit.draws)
                hits = sum(
                    1
                    for e, se in zip(cols["mean"], cols["mcse"], strict=True)
                    if se is not None and abs(e - truth) <= 2.0 * se
                )
                self.assertEqual(row["hits"], hits)
                self.assertAlmostEqual(row["coverage"], hits / m, places=12)
                lower, upper = _wilson(hits, m)
                self.assertAlmostEqual(row["coverage_wilson_lower"], lower, places=9)
                self.assertAlmostEqual(row["coverage_wilson_upper"], upper, places=9)
                verdict = (
                    "below 0.9545" if upper < 0.9545 else "consistent with >= 0.9545"
                )
                self.assertEqual(row["verdict"], verdict)
                self.assertEqual(row["flagged_by_coverage"], upper < 0.9545)
                expected_role = (
                    "negative control"
                    if unit.target in bench.NEGATIVE
                    else "calibration"
                )
                self.assertEqual(row["role"], expected_role)
                means = cols["mean"]
                avg = math.fsum(means) / m
                sd = math.sqrt(math.fsum((e - avg) ** 2 for e in means) / (m - 1))
                ses = [se for se in cols["mcse"] if se is not None]
                mean_se = math.fsum(ses) / len(ses)
                self.assertAlmostEqual(row["empirical_sd"], sd, delta=1e-9 * sd)
                self.assertAlmostEqual(
                    row["sd_over_mean_se"], sd / mean_se, delta=1e-9 * sd / mean_se
                )
                self.assertAlmostEqual(
                    row["mean_error"], avg - truth, delta=1e-9 * max(1.0, abs(truth))
                )
                ess = [v for v in cols["ess"] if v is not None]
                for label, level in (("q05", 0.05), ("q50", 0.5), ("q95", 0.95)):
                    self.assertAlmostEqual(
                        row[f"ess_{label}"],
                        _quantile7(ess, level),
                        delta=1e-9 * _quantile7(ess, level),
                    )
                rhat = [v for v in cols["rhat"] if v is not None]
                self.assertAlmostEqual(row["rhat_max"], max(rhat), places=12)
                for label, level in (("q50", 0.5), ("q95", 0.95)):
                    self.assertAlmostEqual(
                        row[f"rhat_{label}"], _quantile7(rhat, level), places=9
                    )
                self.assertAlmostEqual(row["mean_reported_se"], mean_se, places=9)
                self.assertEqual(
                    row["nonfinite_mcse"], sum(1 for se in cols["mcse"] if se is None)
                )
                self.assertAlmostEqual(
                    row["mean_error_in_se_of_mean"],
                    (avg - truth) / (sd / math.sqrt(m)),
                    delta=1e-7 * max(1.0, abs(row["mean_error_in_se_of_mean"])),
                )
                self.assertAlmostEqual(
                    row["share_rhat_above_1_01"],
                    sum(r > 1.01 for r in rhat) / len(rhat),
                    places=12,
                )
                self.assertAlmostEqual(
                    row["share_rhat_above_1_1"],
                    sum(r > 1.1 for r in rhat) / len(rhat),
                    places=12,
                )
                count += 1
        self.assertEqual(count, 18)

    def test_mlmc_rows_follow_from_the_columns(self) -> None:
        """Coverage of the finest-level mean and of the continuum are recomputed."""
        for spec in bench.MLMC:
            row = self.rows[(spec.name, 0)]
            cols = self.replicates["columns_by_unit"][spec.name]
            m = len(cols["estimate"])
            self.assertEqual(m, 400)
            sizes = [max(2, spec.base // 2**level) for level in range(spec.finest + 1)]
            self.assertEqual(row["samples"], sizes)
            finest = float((1 + Fraction(1, 2**spec.finest)) ** (2**spec.finest))
            self.assertAlmostEqual(row["truth"], finest, delta=1e-14 * finest)
            self.assertAlmostEqual(row["continuum_limit"], math.e, places=14)
            self.assertAlmostEqual(row["exact_bias"], math.e - finest, places=13)
            est, se = cols["estimate"], cols["se"]
            hits = sum(
                1 for e, s in zip(est, se, strict=True) if abs(e - finest) <= 2.0 * s
            )
            self.assertEqual(row["hits"], hits)
            lower, upper = _wilson(hits, m)
            self.assertAlmostEqual(row["coverage"], hits / m, places=12)
            self.assertAlmostEqual(row["coverage_wilson_lower"], lower, places=9)
            self.assertAlmostEqual(row["coverage_wilson_upper"], upper, places=9)
            self.assertEqual(
                row["verdict"],
                "below 0.9545" if upper < 0.9545 else "consistent with >= 0.9545",
            )
            avg = math.fsum(est) / m
            sd = math.sqrt(math.fsum((e - avg) ** 2 for e in est) / (m - 1))
            mean_se = math.fsum(se) / m
            self.assertAlmostEqual(row["empirical_sd"], sd, delta=1e-9 * sd)
            self.assertAlmostEqual(row["mean_reported_se"], mean_se, places=12)
            self.assertAlmostEqual(row["sd_over_mean_se"], sd / mean_se, places=9)
            # rmse_estimate is sqrt(se^2 + bias^2), a missing bias read as 0.
            for s_, b_, r_ in zip(
                se, cols["bias_estimate"], cols["rmse_estimate"], strict=True
            ):
                bias_value = 0.0 if b_ is None else b_
                self.assertAlmostEqual(
                    r_, math.sqrt(s_ * s_ + bias_value * bias_value), places=12
                )
            for label, widths in (
                ("continuum_with_se", se),
                ("continuum_with_rmse_estimate", cols["rmse_estimate"]),
            ):
                c_hits = sum(
                    1
                    for e, s in zip(est, widths, strict=True)
                    if abs(e - math.e) <= 2.0 * s
                )
                self.assertAlmostEqual(row[f"coverage_{label}"], c_hits / m, places=12)
                c_lower, c_upper = _wilson(c_hits, m)
                self.assertAlmostEqual(
                    row[f"coverage_{label}_wilson_lower"], c_lower, places=9
                )
                self.assertAlmostEqual(
                    row[f"coverage_{label}_wilson_upper"], c_upper, places=9
                )
            bias = math.e - finest
            ratios = [b / bias for b in cols["bias_estimate"] if b is not None]
            self.assertEqual(row["bias_estimate_defined"], len(ratios))
            self.assertAlmostEqual(
                row["bias_ratio_mean"], math.fsum(ratios) / len(ratios), places=9
            )
            for label, level in (("q10", 0.1), ("q50", 0.5), ("q90", 0.9)):
                self.assertAlmostEqual(
                    row[f"bias_ratio_{label}"], _quantile7(ratios, level), places=9
                )
            alphas = [a for a in cols["alpha"] if a is not None]
            self.assertAlmostEqual(
                row["alpha_mean"], math.fsum(alphas) / len(alphas), places=9
            )

    def test_sbc_rows_follow_from_the_histograms(self) -> None:
        """The pooled chi-square test and the flag are recomputed from the ranks."""
        for name in bench.SBC:
            row = self.rows[(name, 0)]
            runs = self.replicates["columns_by_unit"][name]["runs"]
            self.assertEqual(len(runs), 20)
            self.assertEqual(row["runs"], 20)
            pooled = [sum(r["histogram"][b] for r in runs) for b in range(20)]
            self.assertEqual(row["pooled_histogram"], pooled)
            self.assertEqual(sum(pooled), 20 * 300)
            # Ranks 0..99 fall into 20 bins of exactly five ranks each.
            expected = 20 * 300 / 20
            self.assertEqual(row["pooled_expected"], [expected] * 20)
            statistic = math.fsum((o - expected) ** 2 / expected for o in pooled)
            self.assertAlmostEqual(row["pooled_chi_square"], statistic, places=9)
            p_value = _chi_square_sf(statistic, 19)
            self.assertAlmostEqual(
                row["pooled_p_value"], p_value, delta=1e-9 + 1e-7 * p_value
            )
            self.assertEqual(row["flagged"], p_value < 0.01)
            for run in runs:
                self.assertEqual(sum(run["histogram"]), 300)
                stat = math.fsum((o - 15.0) ** 2 / 15.0 for o in run["histogram"])
                self.assertAlmostEqual(run["chi_square"], stat, places=9)
                self.assertAlmostEqual(
                    run["p_value"],
                    _chi_square_sf(stat, 19),
                    delta=1e-9 + 1e-7 * run["p_value"],
                )
            share = sum(r["p_value"] < 0.05 for r in runs) / 20
            self.assertAlmostEqual(row["share_runs_p_below_0_05"], share, places=12)
            lower, upper = _wilson(round(share * 20), 20)
            self.assertAlmostEqual(row["share_runs_wilson_upper"], upper, places=9)
            self.assertAlmostEqual(row["share_runs_wilson_lower"], lower, places=9)
            ratios = [r["mean_ess_ratio"] for r in runs]
            self.assertAlmostEqual(
                row["mean_ess_ratio"], math.fsum(ratios) / len(ratios), places=9
            )
            self.assertEqual(
                row["role"],
                "calibration"
                if name in bench.SBC_CALIBRATED
                else ("report only" if name == "sbc-rwm-thin1" else "negative control"),
            )

    @unittest.skipUnless(HAS_SCIPY, "SciPy is not installed")
    def test_chi_square_survival_function_against_scipy(self) -> None:
        """The survival function written here agrees with SciPy (optional)."""
        from scipy.stats import chi2

        for statistic in (3.0, 12.5, 18.0, 30.0, 52.0):
            self.assertAlmostEqual(
                _chi_square_sf(statistic, 19),
                float(chi2.sf(statistic, 19)),
                delta=1e-12 + 1e-9 * float(chi2.sf(statistic, 19)),
            )

    def test_stored_replicates_reproduce_from_their_seeds(self) -> None:
        """Rerun replicates of five units and three SBC runs from their seeds.

        Estimates are compared with a tolerance that covers drift of the
        floating-point arithmetic between platforms. It cannot absorb a
        flipped accept decision, which would make a chain diverge; such a
        flip is a failure of this test. Histograms are compared exactly.
        """
        by_name = {u.name: u for u in bench.UNITS}
        for name, count in (
            ("gauss1d-d200", 2),
            ("nc-accept-gamma-d200", 2),
            ("gamma1d-d200", 2),
            ("gauss2d-d200", 1),
        ):
            unit = by_name[name]
            target = next(t for t in bench.TARGETS if t.name == unit.target)
            coordinates = self.replicates["columns_by_unit"][name]["coordinates"]
            for i, seed in enumerate(bench.seed_block(unit, "validation", count)):
                runs = bench.run_mcmc_replicate(target, unit.draws, seed)
                self.assertEqual(len(runs), len(coordinates))
                for k, run in enumerate(runs):
                    for key in ("mean", "mcse", "ess", "rhat"):
                        self.assertAlmostEqual(
                            run[key],
                            coordinates[k][key][i],
                            delta=1e-9 * max(1.0, abs(run[key])),
                        )
        spec = bench.MLMC[0]
        cols = self.replicates["columns_by_unit"][spec.name]
        for i, seed in enumerate(bench.seed_block(by_name[spec.name], "validation", 3)):
            run = bench.run_mlmc_replicate(spec, seed)
            for key in ("estimate", "se", "bias_estimate", "alpha", "rmse_estimate"):
                self.assertAlmostEqual(run[key], cols[key][i], places=10, msg=key)
        for name in ("sbc-exact", "sbc-rwm-thin10", "sbc-nc-accept"):
            seed = bench.seed_block(by_name[name], "validation", 1)[0]
            again = bench.run_sbc_once(name, seed, 300)
            stored = self.replicates["columns_by_unit"][name]["runs"][0]
            self.assertEqual(again["histogram"], stored["histogram"], name)
            self.assertAlmostEqual(again["chi_square"], stored["chi_square"], places=9)
            self.assertAlmostEqual(again["p_value"], stored["p_value"], places=9)


if __name__ == "__main__":
    unittest.main()
