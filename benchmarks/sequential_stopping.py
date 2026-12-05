"""Coverage of a Monte Carlo stopping rule under optional stopping.

A fixed-sample 95 percent interval covers the mean 95 percent of the time at
a sample size chosen before the data. A run that looks after every batch and
stops at the first interval that is narrow enough has a data-dependent sample
size, and the coverage of its final interval is not guaranteed. This script
measures that, for the confidence-sequence rule of
``design.sequential_bounded_mean`` and for two naive rules that stop on a
nominal interval, on bounded integrands with known means. It is a standalone
laboratory script, not part of the installed package and not a test; the fast
regression test ``tests/test_sequential_stopping.py`` checks the stored
result file and the protocol digest. It does not touch the protocol, the
cases or the digest of ``benchmarks/stochastic_calibration.py``.

PREREGISTERED PROTOCOL (numbers fixed before the validation run)
================================================================
(The paragraph headed "Disclosure" was added after the validation run.)

Rules
-----
All three rules draw in batches of 20 from one seeded stream, look after
every batch (the first look is at 20 draws), stop at the first look whose
interval half-width is at most the goal, and otherwise stop at 20000 draws.
The goal is the case target (absolute), or the case target times the absolute
sample mean (relative).

``cs``
    ``design.sequential_bounded_mean``: the predictable plug-in
    empirical-Bernstein confidence sequence (``prpl-eb``) at level
    ``alpha = 0.05`` for draws declared to lie in ``[0, 1]``; the interval is
    the sequence at the stopping look; the half-width is half its width.
``naive-z``
    Stops on the nominal normal interval ``mean +- 1.959963984540054 s /
    sqrt(n)`` (sample standard deviation ``s``); the interval at stopping is
    reported.
``naive-t``
    Stops on the nominal Student interval ``mean +- t(0.975, n - 1) s /
    sqrt(n)``; the interval at stopping is reported.

Cases (``CASES`` below holds the same numbers; every mean is analytic)
-----------------------------------------------------------------------
``S1-bernoulli-abs``
    Bernoulli draws with probability 0.3 (mean 0.3); absolute goal 0.05.
``S2-beta-abs``
    Beta(2, 5) draws (mean 2/7); absolute goal 0.03.
``S3-u8-abs``
    ``U^8`` with ``U`` uniform on (0, 1) (mean 1/9); absolute goal 0.02.
``S4-bernoulli-rel``
    Bernoulli draws with probability 0.3; goal 0.2 times the absolute sample
    mean.

Seed partition and replicates
-----------------------------
Replicate ``i`` of case number ``c`` uses the integer seed
``base + c * 10000 + i``, drawn through ``random.Random(seed)``; the three
rules of one replicate see the same seed, so they consume the same stream.
The development partition has ``base = 2000000`` and the validation
partition ``base = 6000000``; at most 10000 replicates per case keep all
seed blocks disjoint, and ``assert_disjoint_partitions`` checks it before
every run. The ``cs`` rule is expensive (it re-evaluates the sequence at
every look) and runs ``M_CS = 1000`` replicates (seeds ``i = 0..999``); the
naive rules are cheap and run ``M_NAIVE = 10000`` (seeds ``i = 0..9999``,
the first 1000 shared with ``cs``). The standard error of a coverage near
0.95 is 0.0069 for 1000 replicates and 0.0022 for 10000; a shortfall of
about 0.02 can be detected at 1000 and of about 0.007 at 10000, a smaller
shortfall cannot be excluded or shown. Development seeds are for writing and
debugging the code; the recorded numbers come from the validation seeds.

Primary endpoint and verdicts
-----------------------------
Primary endpoint: empirical coverage of the nominal 95 percent interval at
the stopping look, over all replicates (a replicate that ended at the
maximum counts with the interval it had). Each coverage gets a Wilson 95
percent interval (``inference.wilson_score_interval``).

* ``cs``: the verdict is ``consistent with >= 0.95`` when the upper Wilson
  limit is at least 0.95, and ``COVERAGE BELOW 0.95`` otherwise. The
  confidence sequence is conservative, so a coverage well above 0.95 is
  expected; the run does not claim it is sharp.
* naive rules: the verdict is ``shortfall detected`` when the upper Wilson
  limit is below 0.95, and ``no shortfall detected`` otherwise. The
  preregistered expectation is a coverage below 0.95 for both naive rules;
  its size is not preregistered. ``no shortfall detected`` does not show
  that the rule is valid.

Also recorded per case and rule: the share of replicates that reached the
goal before the maximum, the mean and median number of draws, the mean
interval width, the share of replicates that stopped with a zero-width
interval (naive rules only), and the wall time. Multiplicity: 12 coverages
are reported with no adjustment. For ``cs`` the guaranteed coverage is at
least 0.95, so a refuted verdict has probability about 0.025 per case even
for a coverage of exactly 0.95. A failing outcome is reported as it is and
not rerun with another seed.

Disclosure (added after the validation run). A development run with 60
confidence-sequence and 2000 naive replicates was used to measure the cost
of the design; no number of this protocol was changed afterwards, and the
validation partition was run once. Its results are in
``docs/adr/ADR-0360-*.md`` and the summary file under
``benchmarks/results/``; the verdict lines were written from that file.
The protocol text, this paragraph and the results are in one commit, so the
order is the author's statement. The naive rules stopped at the first look
(``n = 20``) on a degenerate sample, always uncovered, in S1 (10 replicates
per rule), S3 (106 for ``naive-z``, 91 for ``naive-t``) and S4 (8 per rule);
without them the S1 coverage is 0.9454 (Wilson upper 0.9497), S3 0.9341 and
0.9360, S4 0.9501 and 0.9483. The sample mean returned by the ``cs`` rule can
lie outside its interval (2 of 1000 in S1 and in S4).

Usage (from the repository root)::

    python benchmarks/sequential_stopping.py --partition validation
    python benchmarks/sequential_stopping.py --partition development \
        --replicates-cs 100 --replicates-naive 1000 --out-dir <dir>

The exit status is 1 when a ``cs`` coverage is refuted below 0.95.

References:
    [REF-WAUDBY-SMITH-RAMDAS-2024], [REF-WILSON-1927],
    [REF-MORRIS-WHITE-CROWTHER-2019, Table 6] (performance measures, as
    cited in ``docs/references.md``; not read for this script).

"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import platform
import random
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from uncertis.measurement.design import sequential_bounded_mean  # noqa: E402
from uncertis.stats.descriptive import RunningMoments  # noqa: E402
from uncertis.stats.inference import (  # noqa: E402
    student_t_quantile,
    wilson_score_interval,
)

#: Two-sided 95 percent normal quantile, written out (its value is the 15
#: digits printed in the literature) so that the protocol does not depend on
#: a library call.
Z95 = 1.959963984540054
#: Replicate seeds of one case occupy a block of this size.
BLOCK = 10_000
#: First seed of each partition.
PARTITION_BASE = {"development": 2_000_000, "validation": 6_000_000}
#: Replicates of the confidence-sequence rule and of the naive rules.
M_CS = 1000
M_NAIVE = 10000
#: Draws per batch and per look, and the maximum number of draws.
BATCH = 20
MAX_SAMPLES = 20000
#: Miscoverage level of the confidence sequence and nominal level of the
#: naive intervals.
ALPHA = 0.05
NOMINAL = 0.95
#: The rules, in report order.
RULES = ("cs", "naive-z", "naive-t")


@dataclass(frozen=True, slots=True)
class CaseSpec:
    """The preregistered description of one case.

    Args:
        name: Case identifier.
        number: Case number used in the seed block.
        integrand: ``"bernoulli"``, ``"beta-2-5"`` or ``"u8"``.
        mean: Analytic mean (a literal).
        target: Goal half-width (absolute) or fraction of ``|mean|``.
        relative: Whether the goal is relative to the sample mean.

    References:
        [REF-MORRIS-WHITE-CROWTHER-2019, Table 6]. No mathematical equation
        is evaluated.

    """

    name: str
    number: int
    integrand: str
    mean: float
    target: float
    relative: bool


#: Means are written as literals (2/7 and 1/9 to 16 digits) so that the digest
#: contains no computed value.
CASES: tuple[CaseSpec, ...] = (
    CaseSpec("S1-bernoulli-abs", 1, "bernoulli", 0.3, 0.05, False),
    CaseSpec("S2-beta-abs", 2, "beta-2-5", 0.2857142857142857, 0.03, False),
    CaseSpec("S3-u8-abs", 3, "u8", 0.1111111111111111, 0.02, False),
    CaseSpec("S4-bernoulli-rel", 4, "bernoulli", 0.3, 0.2, True),
)


@dataclass(frozen=True, slots=True)
class Outcome:
    """The result of one replicate under one rule.

    Args:
        n: Draws used.
        estimate: Sample mean.
        lower: Lower interval limit at stopping.
        upper: Upper interval limit at stopping.
        met: Whether the goal was reached before the maximum.

    References:
        [REF-MORRIS-WHITE-CROWTHER-2019, Table 6]. No mathematical equation
        is evaluated.

    """

    n: int
    estimate: float
    lower: float
    upper: float
    met: bool

    def covers(self, target: float) -> bool:
        """Return whether the interval contains ``target``.

        Args:
            target: Value to test.

        Returns:
            ``lower <= target <= upper``.

        References:
            No mathematical equation is evaluated.

        """
        return self.lower <= target <= self.upper


def make_sampler(integrand: str, rng: random.Random) -> Callable[[], float]:
    """Return a zero-argument sampler of the named integrand.

    Args:
        integrand: ``"bernoulli"`` (probability 0.3), ``"beta-2-5"`` or
            ``"u8"``.
        rng: Seeded generator.

    Returns:
        The sampler; every draw lies in ``[0, 1]``.

    Raises:
        ValueError: If the integrand is unknown.

    References:
        No mathematical equation is evaluated.

    """
    if integrand == "bernoulli":
        return lambda: 1.0 if rng.random() < 0.3 else 0.0
    if integrand == "beta-2-5":
        return lambda: rng.betavariate(2.0, 5.0)
    if integrand == "u8":
        return lambda: rng.random() ** 8
    raise ValueError(f"unknown integrand {integrand!r}")


def run_cs(spec: CaseSpec, seed: int) -> Outcome:
    """Run the confidence-sequence rule on one seeded stream.

    Args:
        spec: Case description.
        seed: Integer seed.

    Returns:
        The outcome of ``design.sequential_bounded_mean``.

    References:
        [EQ-MEAS-PLAN-031], [EQ-MLAB-MCSE-006].

    """
    sampler = make_sampler(spec.integrand, random.Random(seed))
    result = sequential_bounded_mean(
        sampler,
        bounds=(0.0, 1.0),
        target_half_width=spec.target,
        max_samples=MAX_SAMPLES,
        batch_size=BATCH,
        relative=spec.relative,
        alpha=ALPHA,
        method="prpl-eb",
    )
    return Outcome(
        result.n, result.estimate, result.lower, result.upper, result.target_met
    )


def run_naive(spec: CaseSpec, seed: int, quantile: Callable[[int], float]) -> Outcome:
    """Run a naive rule that stops on a nominal interval.

    Args:
        spec: Case description.
        seed: Integer seed.
        quantile: Maps the number of draws ``n`` to the multiplier ``q`` of
            ``mean +- q s / sqrt(n)``.

    Returns:
        The interval at the first look whose half-width is within the goal,
        or at the maximum.

    References:
        [REF-ROBERT-CASELLA-2004, Chapters 3-4]. The normal and Student
        intervals are the textbook ones.

    """
    sampler = make_sampler(spec.integrand, random.Random(seed))
    moments = RunningMoments()
    while True:
        for _ in range(BATCH):
            moments.push(sampler())
        n = moments.count
        mean = moments.mean
        half = quantile(n) * moments.standard_error()
        goal = spec.target * abs(mean) if spec.relative else spec.target
        met = half <= goal
        if met or n >= MAX_SAMPLES:
            return Outcome(n, mean, mean - half, mean + half, met)


def seed_block(spec: CaseSpec, partition: str, replicates: int) -> range:
    """Return the replicate seeds of one case in one partition.

    Args:
        spec: Case description.
        partition: ``"development"`` or ``"validation"``.
        replicates: Number of replicates, in ``[2, BLOCK]``.

    Returns:
        The integer seeds ``base + number * BLOCK + i``.

    Raises:
        ValueError: If the partition is unknown or ``replicates`` is out of
            range.

    References:
        Project reporting policy [REF-UNCERTIS-REPORTING]. No mathematical
        equation is evaluated.

    """
    if partition not in PARTITION_BASE:
        raise ValueError(f"unknown partition {partition!r}")
    if not 2 <= replicates <= BLOCK:
        raise ValueError(f"replicates must lie in [2, {BLOCK}]")
    start = PARTITION_BASE[partition] + spec.number * BLOCK
    return range(start, start + replicates)


def assert_disjoint_partitions(
    cases: Sequence[CaseSpec] = CASES,
    bases: dict[str, int] | None = None,
) -> None:
    """Refuse a design in which two whole seed blocks share a seed.

    Args:
        cases: Cases whose seed blocks are checked.
        bases: First seed of each partition; the module constants by
            default.

    Raises:
        ValueError: If two cases share a name or a number, or any two blocks
            of ``BLOCK`` seeds (different cases or partitions) overlap.

    References:
        Project reporting policy [REF-UNCERTIS-REPORTING]. No mathematical
        equation is evaluated.

    """
    table = PARTITION_BASE if bases is None else bases
    if len({spec.name for spec in cases}) != len(cases):
        raise ValueError("two cases have the same name")
    if len({spec.number for spec in cases}) != len(cases):
        raise ValueError("two cases have the same number")
    spans = sorted(
        (base + spec.number * BLOCK, base + spec.number * BLOCK + BLOCK)
        for base in table.values()
        for spec in cases
    )
    for (_, stop), (start, _) in itertools.pairwise(spans):
        if start < stop:
            raise ValueError("seed blocks of two cases or partitions overlap")


def _t_multiplier(n: int) -> float:
    """Return the two-sided 95 percent Student multiplier for ``n`` draws.

    References:
        [EQ-DIST-T-001]. The quantile is the library's.

    """
    return student_t_quantile(0.975, n - 1)


def run_rule(
    rule: str, spec: CaseSpec, partition: str, replicates: int
) -> list[Outcome]:
    """Run every replicate of one case under one rule.

    Args:
        rule: One of ``RULES``.
        spec: Case description.
        partition: ``"development"`` or ``"validation"``.
        replicates: Number of replicates.

    Returns:
        One outcome per replicate, in seed order.

    Raises:
        ValueError: If the rule is unknown.

    References:
        [REF-MORRIS-WHITE-CROWTHER-2019, Table 6]. No mathematical equation
        is evaluated.

    """
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}")
    assert_disjoint_partitions()
    seeds = seed_block(spec, partition, replicates)
    if rule == "cs":
        return [run_cs(spec, seed) for seed in seeds]
    cache: dict[int, float] = {}

    def multiplier(n: int) -> float:
        """Return the cached Student multiplier of ``n`` draws.

        References:
            [EQ-DIST-T-001].

        """
        if n not in cache:
            cache[n] = _t_multiplier(n)
        return cache[n]

    quantile: Callable[[int], float] = (
        multiplier if rule == "naive-t" else lambda _n: Z95
    )
    return [run_naive(spec, seed, quantile) for seed in seeds]


def summarize(
    spec: CaseSpec, rule: str, outcomes: Sequence[Outcome], wall_time_s: float
) -> dict[str, Any]:
    """Apply the preregistered verdict rule to one case and rule.

    Args:
        spec: Case description.
        rule: One of ``RULES``.
        outcomes: One outcome per replicate.
        wall_time_s: Wall time of the replicates.

    Returns:
        Coverage with its Wilson interval, the verdict and the other
        recorded quantities.

    References:
        [REF-WILSON-1927], [REF-MORRIS-WHITE-CROWTHER-2019, Table 6].

    """
    m = len(outcomes)
    hits = sum(1 for o in outcomes if o.covers(spec.mean))
    wilson = wilson_score_interval(hits, m, confidence=NOMINAL)
    refuted = wilson.upper < NOMINAL
    if rule == "cs":
        verdict = "COVERAGE BELOW 0.95" if refuted else "consistent with >= 0.95"
    else:
        verdict = "shortfall detected" if refuted else "no shortfall detected"
    return {
        "case": spec.name,
        "rule": rule,
        "replicates": m,
        "hits": hits,
        "coverage": hits / m,
        "coverage_wilson_lower": wilson.lower,
        "coverage_wilson_upper": wilson.upper,
        "verdict": verdict,
        "share_target_met": sum(1 for o in outcomes if o.met) / m,
        "mean_n": statistics.fmean(o.n for o in outcomes),
        "median_n": statistics.median(o.n for o in outcomes),
        "mean_width": statistics.fmean(o.upper - o.lower for o in outcomes),
        "share_zero_width": sum(1 for o in outcomes if o.upper == o.lower) / m,
        "wall_time_s": wall_time_s,
    }


def protocol_fingerprint() -> str:
    """Return a SHA-256 digest of the preregistered numbers.

    Returns:
        Hex digest of the case table, the seed bases and block size, the
        replicate counts, the batch size, the maximum, the levels, the rule
        names and the verdict thresholds, all of which are literals; no
        value that a library function computes enters the hash. The rule
        code, the integrand samplers and the confidence-sequence method are
        pinned by the git commit.

    References:
        No mathematical equation is evaluated.

    """
    payload = {
        "cases": [asdict(spec) for spec in CASES],
        "bases": PARTITION_BASE,
        "block": BLOCK,
        "m_cs": M_CS,
        "m_naive": M_NAIVE,
        "batch": BATCH,
        "max_samples": MAX_SAMPLES,
        "alpha": ALPHA,
        "nominal": NOMINAL,
        "z95": Z95,
        "rules": list(RULES),
        "cs_method": "prpl-eb",
        "bounds": [0.0, 1.0],
        "verdict_rule": "wilson upper limit below nominal is a shortfall",
    }
    text = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run_suite(
    partition: str,
    replicates_cs: int,
    replicates_naive: int,
    only: Sequence[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, list[Outcome]]]]:
    """Run every selected case under every rule.

    Args:
        partition: ``"development"`` or ``"validation"``.
        replicates_cs: Replicates of the confidence-sequence rule.
        replicates_naive: Replicates of each naive rule.
        only: Case names to run; all by default.

    Returns:
        The summaries and the outcomes, keyed by case name and rule.

    Raises:
        ValueError: If a name in ``only`` is not a case.

    References:
        [REF-MORRIS-WHITE-CROWTHER-2019, Table 6]. No mathematical equation
        is evaluated.

    """
    unknown = sorted(set(only or ()) - {spec.name for spec in CASES})
    if unknown:
        raise ValueError(f"unknown case(s): {', '.join(unknown)}")
    summaries: list[dict[str, Any]] = []
    raw: dict[str, dict[str, list[Outcome]]] = {}
    for spec in CASES:
        if only and spec.name not in only:
            continue
        raw[spec.name] = {}
        for rule in RULES:
            count = replicates_cs if rule == "cs" else replicates_naive
            start = time.perf_counter()
            outcomes = run_rule(rule, spec, partition, count)
            elapsed = time.perf_counter() - start
            raw[spec.name][rule] = outcomes
            summaries.append(summarize(spec, rule, outcomes, elapsed))
    return summaries, raw


def format_table(summaries: Sequence[dict[str, Any]]) -> str:
    """Return a plain-text table of the summaries.

    Args:
        summaries: Output of :func:`run_suite`.

    Returns:
        One line per case and rule.

    References:
        No mathematical equation is evaluated.

    """
    head = (
        f"{'case':<18}{'rule':<9}{'M':>6}{'cover':>8}{'wilson 95%':>17}"
        f"{'met':>6}{'mean n':>9}{'time s':>8}  verdict"
    )
    lines = [head]
    for s in summaries:
        band = f"[{s['coverage_wilson_lower']:.3f}, {s['coverage_wilson_upper']:.3f}]"
        lines.append(
            f"{s['case']:<18}{s['rule']:<9}{s['replicates']:>6}"
            f"{s['coverage']:>8.4f}{band:>17}{s['share_target_met']:>6.2f}"
            f"{s['mean_n']:>9.0f}{s['wall_time_s']:>8.1f}  {s['verdict']}"
        )
    return "\n".join(lines)


def _environment() -> dict[str, str]:
    """Return the platform description stored with a recorded run.

    References:
        No mathematical equation is evaluated.

    """
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }


def _columns(outcomes: Sequence[Outcome], target: float, full: bool) -> dict[str, Any]:
    """Return the stored columns of one rule.

    Args:
        outcomes: Outcomes in seed order.
        target: Analytic mean, for the coverage flags.
        full: Keep estimate and limits (confidence-sequence rule) or only
            ``n``, coverage flag and goal flag (naive rules).

    Returns:
        Column lists.

    References:
        No mathematical equation is evaluated.

    """
    columns: dict[str, Any] = {
        "n": [o.n for o in outcomes],
        "covered": [int(o.covers(target)) for o in outcomes],
        "met": [int(o.met) for o in outcomes],
    }
    if full:
        columns["estimate"] = [o.estimate for o in outcomes]
        columns["lower"] = [o.lower for o in outcomes]
        columns["upper"] = [o.upper for o in outcomes]
    return columns


def main(argv: Sequence[str] | None = None) -> int:
    """Run the benchmark from the command line.

    Args:
        argv: Arguments (``sys.argv[1:]`` by default).

    Returns:
        ``0`` unless a ``cs`` coverage is refuted below 0.95, then ``1``.

    References:
        No mathematical equation is evaluated.

    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--partition", choices=sorted(PARTITION_BASE), default="validation"
    )
    parser.add_argument("--replicates-cs", type=int, default=M_CS)
    parser.add_argument("--replicates-naive", type=int, default=M_NAIVE)
    parser.add_argument("--only", action="append", default=None)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "benchmarks" / "results")
    args = parser.parse_args(argv)
    summaries, raw = run_suite(
        args.partition, args.replicates_cs, args.replicates_naive, args.only
    )
    print(format_table(summaries))
    stamp = {
        "partition": args.partition,
        "replicates_cs": args.replicates_cs,
        "replicates_naive": args.replicates_naive,
        "protocol_sha256": protocol_fingerprint(),
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "environment": _environment(),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"sequential-stopping-{args.partition}"
    summary_path = args.out_dir / f"{stem}-summary.json"
    summary_path.write_text(
        json.dumps({**stamp, "cases": summaries}, indent=2) + "\n", encoding="utf-8"
    )
    by_name = {spec.name: spec for spec in CASES}
    columns = {
        name: {
            rule: _columns(outcomes, by_name[name].mean, rule == "cs")
            for rule, outcomes in rules.items()
        }
        for name, rules in raw.items()
    }
    replicate_path = args.out_dir / f"{stem}-replicates.json"
    replicate_path.write_text(
        json.dumps({**stamp, "replicates_by_case": columns}) + "\n", encoding="utf-8"
    )
    print(f"wrote {summary_path} and {replicate_path}")
    bad = [
        s
        for s in summaries
        if s["rule"] == "cs" and s["verdict"].startswith("COVERAGE")
    ]
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
