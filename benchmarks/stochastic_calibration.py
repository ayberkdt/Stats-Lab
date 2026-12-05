"""Stochastic calibration suite with a preregistered coverage protocol.

A Monte Carlo estimate can be accurate on a lucky seed and still carry wrong
error bars. This script measures, for each case below, whether the interval
that a library estimator reports covers a known target as often as it
claims, and whether the estimator is unbiased within its Monte Carlo
standard error (MCSE). It is a standalone laboratory script, not part of the
installed package, and it is not a test: the fast regression test
``tests/test_stochastic_calibration.py`` runs the same cases with few
replicates and asserts only robust properties.

PREREGISTERED PROTOCOL (numbers fixed before the validation run)
================================================================
(The paragraphs headed "Disclosure" were added after the validation run.)

Design
------
Every case has an analytic target. One *replicate* draws a fresh data set
from a seed, applies one estimator and records the point estimate, the
reported standard error, the interval and whether the interval contains the
target. The estimators and intervals are those of the library
(``monte_carlo.estimate_mean``, ``monte_carlo.estimate_probability``,
``design.importance_sampling_normal_mean``, ``sampling.rqmc_mean``) unless a
row says otherwise. The nominal level is 0.95 in every case. The number of
replicates is ``M = 1000`` for the recorded run.

Cases (``CASES`` below holds the same numbers)
----------------------------------------------
``C1-skewed-bounded-mean``
    Mean of ``U^8``, ``U`` uniform on ``(0, 1)``; target ``1/9``; ``n = 100``
    draws; normal-theory interval of the sample mean.
``C2-pareto-mean-small-n``
    Mean of a Pareto law with shape 3 and scale 1 (finite variance, infinite
    fourth moment); target ``3/2``; ``n = 50`` draws; normal-theory interval.
    Undercoverage at small ``n`` is expected to be possible and is to be
    reported, not tuned away.
``C3-rare-event-wilson``
    Bernoulli probability ``p = 1e-3``; ``n = 2000`` draws (about two
    events); Wilson score interval.
``C3-rare-event-wald``
    The same replicates (same seeds) with the Wald interval
    ``p_hat +- z sqrt(p_hat (1 - p_hat) / n)``. It is a comparison; its exact
    coverage is computed in advance by summing binomial probabilities and is
    reported next to the empirical figure.
``C4-importance-normal-tail``
    ``P(Z > 4)``, ``Z`` standard normal; target ``erfc(4 / sqrt 2) / 2``;
    ordinary (not self-normalized) importance sampling with the proposal
    ``N(4, 1)``; ``n = 2000`` draws; normal-theory interval from the
    reported plain standard error.
``C5-rqmc-smooth``
    ``int_[0,1]^3 exp(x1 + x2 + x3) dx = (e - 1)^3`` by randomized QMC (Sobol
    net with Owen scrambling), ``n = 64`` points, ``R = 10`` independent
    randomizations; interval of the library (Student t over the ``R``
    replicate means; the standard error is replicate-based, not IID).
``C5-rqmc-discontinuous``
    ``P(x1 + x2 + x3 < 3/2) = 1/2`` over the unit cube (an indicator, hence
    discontinuous), with the same rule and sizes as ``C5-rqmc-smooth``.
``C6-ar1-treated-as-iid``
    NEGATIVE CONTROL that must fail. Mean of a stationary AR(1) chain,
    ``rho = 0.9``, unit marginal variance; target 0; ``n = 200``; the
    interval treats the chain as IID. The preregistered expectation is a
    coverage far below 0.95.
(``C3-rare-event-wald`` is also expected to fail the rule and is labelled a
negative control; the rule is applied to it all the same.)

Seed partition
--------------
Replicate ``i`` of case number ``c`` uses the integer seed
``base + c * 10000 + i``; the Wilson and Wald rare-event cases share the
number 3, so that they see the same data. The development partition has
``base = 1000000`` and the validation partition ``base = 5000000``; with at
most 10000 replicates per case the seed blocks of different cases and of the
two partitions are disjoint, and ``assert_disjoint_partitions`` refuses an
overlap. Two different cases may share a case number only if the pair is
declared in ``PAIRED_CASES``. Development seeds were used while the code was
written and debugged; the recorded numbers come from the validation seeds.

Disclosure (added after the validation run). No target, sample size,
estimator, nominal level, replicate count or acceptance rule was changed
after a validation result was seen. One case number was corrected: the
Wald case had been given its own seed block, contrary to the text above
("same replicates"), which a regression test caught; the suite was then
rerun on the validation seeds and every other case reproduced its first
result exactly. The case number is part of the hashed protocol, so the
digest changed; the digest of the table before that correction was not
recorded in a committed file. A second, later change was a harness fix that
leaves every seed, size and estimator as it was: the generators now read
their sample sizes from ``CASES``, the declaration of the paired cases and
four generator constants were added to the digest (not hashed: the normal
quantile, the confidence level, the importance-sampling proposal and
threshold, the RQMC method name and the estimator code, which the git
commit pins), and a rerun of the
validation partition reproduced the recorded per-replicate outputs
exactly. Details and both digests are in
``docs/research/stochastic-calibration.md``.

Primary endpoint and acceptance rule
------------------------------------
Primary endpoint: empirical coverage of the nominal 0.95 interval. A case
PASSES when both hold:

1. the Wilson 95 percent interval of the empirical coverage
   (``hits / M``) contains 0.95 (verdict ``not refuted`` of
   ``methodlab.interval_verdict`` with no tolerance), and
2. the bias ``mean(estimate) - target`` has magnitude at most 4 MCSE, with
   MCSE ``sd(estimate) / sqrt(M)``.

A case FAILS otherwise. For a negative control the expected outcome is
FAIL; the suite DETECTS it when the case fails. A replicate whose estimator
raises is a failure: it counts as a miss in the coverage and is left out of
the bias, and the number of such replicates is reported.

Multiplicity: the rule is applied to each case separately at the 95 percent
level, with no adjustment. An ideally calibrated case therefore fails its
coverage condition with probability about 0.05 and its bias condition with
probability about 6e-5, so with six calibration cases roughly 0.3 false
failures are expected by chance alone. A failed calibration case is
reported as a failure and is not rerun with another seed.

Metrics recorded per case: bias and its MCSE, empirical SD, RMSE, empirical
coverage with the Wilson interval, mean and median interval width, the root
mean square of the reported standard error against the empirical SD (with
the Monte Carlo standard error of that comparison), the SD of the standardized errors
``(estimate - target) / reported_se``, the failure fraction and the wall
time. Peak memory is not measured. Per-replicate outputs are kept.

Usage (from the repository root)::

    python benchmarks/stochastic_calibration.py --partition validation
    python benchmarks/stochastic_calibration.py --partition development \
        --replicates 200
    python benchmarks/stochastic_calibration.py --only C6-ar1-treated-as-iid

The exit status is 1 when a calibration case fails its rule or a negative
control is not detected, so a failure cannot be missed in a script.

References:
    [REF-MORRIS-WHITE-CROWTHER-2019, Table 6] (performance measures and
    their Monte Carlo standard errors, as cited in ``docs/references.md``;
    the paper itself was not read for this script), [REF-WILSON-1927],
    [REF-OWEN-2013], [REF-LECUYER-NAKAYAMA-OWEN-TUFFIN-2023].

"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import platform
import random
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import NormalDist
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from uncertis.measurement.design import importance_sampling_normal_mean  # noqa: E402
from uncertis.methodlab import interval_verdict, performance_measures  # noqa: E402
from uncertis.stats.inference import wilson_score_interval  # noqa: E402
from uncertis.uq.monte_carlo import estimate_mean, estimate_probability  # noqa: E402
from uncertis.uq.sampling import rqmc_mean  # noqa: E402

#: Two-sided 95 percent normal quantile.
Z95 = NormalDist().inv_cdf(0.975)
#: Replicate seeds of one case occupy a block of this size.
BLOCK = 10_000
#: First seed of each partition (see the seed-partition paragraph above).
PARTITION_BASE = {"development": 1_000_000, "validation": 5_000_000}
#: Replicates of the recorded run.
RECORDED_REPLICATES = 1000
#: Bias tolerance of the acceptance rule, in MCSE.
BIAS_LIMIT_MCSE = 4.0


@dataclass(frozen=True, slots=True)
class CaseSpec:
    """The preregistered description of one case.

    Args:
        name: Case identifier.
        number: Case number used in the seed block.
        kind: ``"calibration"``, ``"comparison"`` or ``"negative-control"``.
        estimand: The estimand in words.
        target: Analytic value of the estimand.
        estimator: The estimator and interval in words.
        sample_size: Draws (or points) per replicate.
        nominal: Nominal coverage.

    References:
        [REF-MORRIS-WHITE-CROWTHER-2019, Table 6]. No mathematical equation
        is evaluated.

    """

    name: str
    number: int
    kind: str
    estimand: str
    target: float
    estimator: str
    sample_size: int
    nominal: float = 0.95


@dataclass(frozen=True, slots=True)
class Replicate:
    """The output of one replicate.

    Args:
        seed: Integer seed of the replicate.
        estimate: Point estimate, or ``nan`` after a failure.
        standard_error: Reported standard error, or ``nan``.
        lower: Lower interval limit, or ``nan``.
        upper: Upper interval limit, or ``nan``.
        failed: Whether the estimator raised.

    References:
        [REF-MORRIS-WHITE-CROWTHER-2019, Table 6]. No mathematical equation
        is evaluated.

    """

    seed: int
    estimate: float
    standard_error: float
    lower: float
    upper: float
    failed: bool

    def covers(self, target: float) -> bool:
        """Return whether the interval contains ``target``.

        Args:
            target: Value to test.

        Returns:
            ``False`` for a failed replicate.

        References:
            [REF-MORRIS-WHITE-CROWTHER-2019, Table 6]. No mathematical
            equation is evaluated.

        """
        return not self.failed and self.lower <= target <= self.upper


# ---------------------------------------------------------------------------
# Analytic targets and exact figures (independent of the estimators)
# ---------------------------------------------------------------------------

#: ``erfc(4 / sqrt 2) / 2`` as ``0.5 * math.erfc(4.0 / math.sqrt(2.0))``
#: evaluated on the platform of the recorded run. The value is written out
#: because the protocol digest hashes it and ``math.erfc`` is not the same
#: on every platform (the CI runner gave 3.167124183311997e-05, one ulp
#: higher). The exact value is 3.16712418331199212537...e-05
#: (50-digit mpmath); the relative difference, 1.4e-15, is far below any
#: coverage effect.
TAIL_TARGET = 3.1671241833119965e-05
#: ``(e - 1)^3`` as ``(math.e - 1.0) ** 3``, written out for the same reason;
#: the exact value is 5.07321411177285276531...
RQMC_SMOOTH_TARGET = 5.0732141117728515
AR1_RHO = 0.9
PARETO_SHAPE = 3.0
RARE_P = 1e-3
RARE_N = 2000
#: Randomizations of the RQMC cases (the ``R`` of the estimator).
RQMC_RANDOMIZATIONS = 10
#: Cases that share one seed block on purpose (same replicates, two intervals).
PAIRED_CASES: tuple[tuple[str, str], ...] = (
    ("C3-rare-event-wilson", "C3-rare-event-wald"),
)

CASES: tuple[CaseSpec, ...] = (
    CaseSpec(
        "C1-skewed-bounded-mean",
        1,
        "calibration",
        "E[U^8], U uniform on (0, 1)",
        1.0 / 9.0,
        "sample mean, normal interval (monte_carlo.estimate_mean)",
        100,
    ),
    CaseSpec(
        "C2-pareto-mean-small-n",
        2,
        "calibration",
        "mean of Pareto(shape 3, scale 1)",
        1.5,
        "sample mean, normal interval (monte_carlo.estimate_mean)",
        50,
    ),
    CaseSpec(
        "C3-rare-event-wilson",
        3,
        "calibration",
        "Bernoulli probability 1e-3",
        RARE_P,
        "event frequency, Wilson interval (monte_carlo.estimate_probability)",
        RARE_N,
    ),
    CaseSpec(
        "C3-rare-event-wald",
        3,
        "negative-control",
        "Bernoulli probability 1e-3",
        RARE_P,
        "event frequency, Wald interval (same replicates as the Wilson case)",
        RARE_N,
    ),
    CaseSpec(
        "C4-importance-normal-tail",
        5,
        "calibration",
        "P(Z > 4), Z standard normal",
        TAIL_TARGET,
        "ordinary importance sampling, proposal N(4, 1), normal interval "
        "(design.importance_sampling_normal_mean)",
        2000,
    ),
    CaseSpec(
        "C5-rqmc-smooth",
        6,
        "calibration",
        "integral of exp(x1 + x2 + x3) over the unit cube",
        RQMC_SMOOTH_TARGET,
        "Owen-scrambled Sobol net, 10 randomizations, Student t over the "
        "replicate means (sampling.rqmc_mean)",
        64,
    ),
    CaseSpec(
        "C5-rqmc-discontinuous",
        7,
        "calibration",
        "P(x1 + x2 + x3 < 3/2) over the unit cube",
        0.5,
        "Owen-scrambled Sobol net, 10 randomizations, Student t over the "
        "replicate means (sampling.rqmc_mean)",
        64,
    ),
    CaseSpec(
        "C6-ar1-treated-as-iid",
        8,
        "negative-control",
        "stationary mean of an AR(1) chain, rho = 0.9",
        0.0,
        "sample mean, normal interval that assumes IID draws "
        "(monte_carlo.estimate_mean)",
        200,
    ),
)

SPECS: dict[str, CaseSpec] = {spec.name: spec for spec in CASES}


def _size(name: str) -> int:
    """Return the declared sample size of a case.

    References:
        [REF-MORRIS-WHITE-CROWTHER-2019, Table 6]. No mathematical equation
        is evaluated.

    """
    return SPECS[name].sample_size


def pareto_variance() -> float:
    """Return the variance of the Pareto law of case C2.

    Returns:
        ``alpha / ((alpha - 1)^2 (alpha - 2))`` for shape ``alpha = 3`` and
        scale 1.

    References:
        [EQ-MLAB-MCSE-003]. Classical closed form, not read in a source.

    """
    a = PARETO_SHAPE
    return a / ((a - 1.0) ** 2 * (a - 2.0))


def ar1_mean_variance(rho: float, size: int) -> float:
    """Return the exact variance of the mean of a stationary AR(1) chain.

    Args:
        rho: Autoregression coefficient with magnitude below one.
        size: Chain length.

    Returns:
        ``(1 / n) (1 + 2 sum_{k=1}^{n-1} (1 - k / n) rho^k)`` for unit
        marginal variance.

    References:
        [EQ-MLAB-MCSE-004]. Derived here by summing the autocovariances
        ``rho^|k|``.

    """
    inner = math.fsum((1.0 - k / size) * rho**k for k in range(1, size))
    return (1.0 + 2.0 * inner) / size


def _binomial_pmf(k: int, n: int, p: float) -> float:
    """Return the binomial probability ``P(K = k)`` through log-gamma.

    References:
        [EQ-MLAB-MCSE-005]. Classical closed form, not read in a source.

    """
    log_pmf = (
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        + k * math.log(p)
        + (n - k) * math.log1p(-p)
    )
    return math.exp(log_pmf)


def exact_binomial_coverage(
    interval: Callable[[int, int], tuple[float, float]], n: int, p: float
) -> float:
    """Return the exact coverage of a binomial interval procedure.

    Args:
        interval: Maps ``(count, n)`` to ``(lower, upper)``.
        n: Number of Bernoulli trials.
        p: True success probability.

    Returns:
        ``sum_k P(K = k) 1{lower(k) <= p <= upper(k)}`` for ``K`` binomial.

    References:
        [EQ-MLAB-MCSE-005]. Classical definition of coverage, not read in a
        source.

    """
    total = 0.0
    for count in range(n + 1):
        lower, upper = interval(count, n)
        if lower <= p <= upper:
            total += _binomial_pmf(count, n, p)
    return total


def _wilson(count: int, n: int) -> tuple[float, float]:
    """Return the Wilson 95 percent interval of the library.

    References:
        [REF-WILSON-1927]. No further equation is evaluated here.

    """
    interval = wilson_score_interval(count, n, confidence=0.95)
    return interval.lower, interval.upper


def _wald(count: int, n: int) -> tuple[float, float]:
    """Return the Wald 95 percent interval ``p_hat +- z se``.

    References:
        [REF-ROBERT-CASELLA-2004, Chapter 3]. The plug-in standard error is
        the one of ``monte_carlo.ProbabilityEstimate``.

    """
    share = count / n
    half = Z95 * math.sqrt(share * (1.0 - share) / n)
    return share - half, share + half


# ---------------------------------------------------------------------------
# Replicate generators: seed -> Replicate
# ---------------------------------------------------------------------------


def _from_mean(seed: int, sample: Sequence[float]) -> Replicate:
    """Return the replicate of a normal-theory mean estimate.

    References:
        [REF-ROBERT-CASELLA-2004, Chapters 3-4].

    """
    estimate = estimate_mean(sample, confidence=0.95)
    interval = estimate.confidence_interval
    return Replicate(
        seed,
        estimate.estimate,
        estimate.standard_error,
        interval.lower,
        interval.upper,
        False,
    )


def replicate_skewed_bounded(seed: int) -> Replicate:
    """Run one replicate of case C1.

    Args:
        seed: Integer seed.

    Returns:
        Replicate of the mean of ``n = 100`` values of ``U^8``.

    References:
        [REF-ROBERT-CASELLA-2004, Chapters 3-4].

    """
    rng = random.Random(seed)
    return _from_mean(
        seed, [rng.random() ** 8 for _ in range(_size("C1-skewed-bounded-mean"))]
    )


def replicate_pareto(seed: int) -> Replicate:
    """Run one replicate of case C2.

    Args:
        seed: Integer seed.

    Returns:
        Replicate of the mean of ``n = 50`` Pareto(3, 1) values drawn by
        inversion, ``(1 - U)^(-1/3)``.

    References:
        [REF-ROBERT-CASELLA-2004, Chapters 3-4]; inversion of the survival
        function ``x^(-3)``, classical, not read.

    """
    rng = random.Random(seed)
    return _from_mean(
        seed,
        [
            (1.0 - rng.random()) ** (-1.0 / PARETO_SHAPE)
            for _ in range(_size("C2-pareto-mean-small-n"))
        ],
    )


def _rare_events(seed: int) -> tuple[int, float]:
    """Return the event count of the declared trials and the plug-in error.

    References:
        [REF-ROBERT-CASELLA-2004, Chapter 3].

    """
    rng = random.Random(seed)
    estimate = estimate_probability(
        (rng.random() < RARE_P for _ in range(_size("C3-rare-event-wilson"))),
        confidence=0.95,
    )
    return estimate.successes, estimate.standard_error


def replicate_rare_wilson(seed: int) -> Replicate:
    """Run one replicate of case C3 with the Wilson interval.

    Args:
        seed: Integer seed.

    Returns:
        Replicate whose interval is the Wilson interval of the count.

    References:
        [REF-WILSON-1927].

    """
    count, error = _rare_events(seed)
    n = _size("C3-rare-event-wilson")
    lower, upper = _wilson(count, n)
    return Replicate(seed, count / n, error, lower, upper, False)


def replicate_rare_wald(seed: int) -> Replicate:
    """Run one replicate of case C3 with the Wald interval.

    Args:
        seed: Integer seed; the same seed gives the same count as
            :func:`replicate_rare_wilson`.

    Returns:
        Replicate whose interval is the Wald interval of the count.

    References:
        [REF-ROBERT-CASELLA-2004, Chapter 3].

    """
    count, error = _rare_events(seed)
    n = _size("C3-rare-event-wald")
    lower, upper = _wald(count, n)
    return Replicate(seed, count / n, error, lower, upper, False)


def replicate_importance_tail(seed: int) -> Replicate:
    """Run one replicate of case C4.

    Args:
        seed: Integer seed.

    Returns:
        Replicate of the plain importance-sampling estimate of ``P(Z > 4)``
        with the proposal ``N(4, 1)``, interval ``estimate +- z se``.

    References:
        [REF-OWEN-2013]. The plain (unnormalized) estimate is unbiased; the
        self-normalized ratio of the same function is not used here.

    """

    def indicator(point: Sequence[float]) -> float:
        """Return one when the coordinate exceeds four.

        References:
            [REF-OWEN-2013]. No mathematical equation is evaluated.

        """
        return 1.0 if point[0] > 4.0 else 0.0

    result = importance_sampling_normal_mean(
        indicator,
        1,
        _size("C4-importance-normal-tail"),
        shift=4.0,
        scale=1.0,
        seed=seed,
    )
    half = Z95 * result.plain_standard_error
    return Replicate(
        seed,
        result.plain_value,
        result.plain_standard_error,
        result.plain_value - half,
        result.plain_value + half,
        False,
    )


def _rqmc(
    seed: int, function: Callable[[Sequence[float]], float], size: int
) -> Replicate:
    """Return the replicate of an RQMC mean over the 3-cube.

    References:
        [REF-OWEN-1995], [REF-LECUYER-NAKAYAMA-OWEN-TUFFIN-2023].

    """
    result = rqmc_mean(
        function,
        3,
        size,
        replicates=RQMC_RANDOMIZATIONS,
        method="sobol-owen",
        seed=seed,
    )
    if result.interval is None or result.standard_error is None:
        raise ValueError("the mean estimator must report an interval")
    return Replicate(
        seed,
        result.estimate,
        result.standard_error,
        result.interval[0],
        result.interval[1],
        False,
    )


def replicate_rqmc_smooth(seed: int) -> Replicate:
    """Run one replicate of case C5 with the smooth integrand.

    Args:
        seed: Integer seed.

    Returns:
        Replicate of ``int exp(x1 + x2 + x3)`` over the unit cube.

    References:
        [REF-OWEN-1995], [REF-LECUYER-NAKAYAMA-OWEN-TUFFIN-2023].

    """

    def integrand(point: Sequence[float]) -> float:
        """Return ``exp(x1 + x2 + x3)``.

        References:
            [REF-OWEN-1995]. No mathematical equation is evaluated beyond
            the integrand.

        """
        return math.exp(point[0] + point[1] + point[2])

    return _rqmc(seed, integrand, _size("C5-rqmc-smooth"))


def replicate_rqmc_discontinuous(seed: int) -> Replicate:
    """Run one replicate of case C5 with the indicator integrand.

    Args:
        seed: Integer seed.

    Returns:
        Replicate of ``P(x1 + x2 + x3 < 3/2)`` over the unit cube.

    References:
        [REF-OWEN-1995], [REF-LECUYER-NAKAYAMA-OWEN-TUFFIN-2023].

    """

    def integrand(point: Sequence[float]) -> float:
        """Return the indicator that the coordinate sum is below 3/2.

        References:
            [REF-OWEN-1995]. No mathematical equation is evaluated beyond
            the integrand.

        """
        return 1.0 if point[0] + point[1] + point[2] < 1.5 else 0.0

    return _rqmc(seed, integrand, _size("C5-rqmc-discontinuous"))


def replicate_ar1_as_iid(seed: int) -> Replicate:
    """Run one replicate of the negative control C6.

    Args:
        seed: Integer seed.

    Returns:
        Replicate of the mean of a stationary AR(1) chain of length 200
        with the interval of an IID sample.

    References:
        [REF-ROBERT-CASELLA-2004, Chapters 3-4] for the IID interval that
        is misapplied on purpose; [EQ-MLAB-MCSE-004] for the true variance.

    """
    rng = random.Random(seed)
    innovation = math.sqrt(1.0 - AR1_RHO**2)
    value = rng.gauss(0.0, 1.0)
    chain = [value]
    for _ in range(_size("C6-ar1-treated-as-iid") - 1):
        value = AR1_RHO * value + innovation * rng.gauss(0.0, 1.0)
        chain.append(value)
    return _from_mean(seed, chain)


GENERATORS: dict[str, Callable[[int], Replicate]] = {
    "C1-skewed-bounded-mean": replicate_skewed_bounded,
    "C2-pareto-mean-small-n": replicate_pareto,
    "C3-rare-event-wilson": replicate_rare_wilson,
    "C3-rare-event-wald": replicate_rare_wald,
    "C4-importance-normal-tail": replicate_importance_tail,
    "C5-rqmc-smooth": replicate_rqmc_smooth,
    "C5-rqmc-discontinuous": replicate_rqmc_discontinuous,
    "C6-ar1-treated-as-iid": replicate_ar1_as_iid,
}


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


def seed_block(spec: CaseSpec, partition: str, replicates: int) -> range:
    """Return the replicate seeds of one case in one partition.

    Args:
        spec: Case description.
        partition: ``"development"`` or ``"validation"``.
        replicates: Number of replicates, at most ``BLOCK``.

    Returns:
        The integer seeds ``base + number * BLOCK + i``.

    Raises:
        ValueError: If the partition is unknown or ``replicates`` is not in
            ``[2, BLOCK]``.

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
    replicates: int = BLOCK,
    bases: dict[str, int] | None = None,
) -> None:
    """Refuse a design in which two different seed blocks share a seed.

    Two cases with the same case number have the same block, so they are
    refused unless the pair is declared in ``PAIRED_CASES``. Blocks of
    different numbers, and blocks of the two partitions, are compared as
    ranges of ``replicates`` seeds.

    Args:
        cases: Cases whose seed blocks are checked.
        replicates: Replicates per case (the whole block by default).
        bases: First seed of each partition; the module constants by
            default.

    Raises:
        ValueError: If two cases share a name, a declared pair has different
            numbers, two undeclared cases share a number, or if any two
            blocks of different numbers or of different partitions overlap.

    References:
        Project reporting policy [REF-UNCERTIS-REPORTING]. No mathematical
        equation is evaluated.

    """
    table = PARTITION_BASE if bases is None else bases
    names = [spec.name for spec in cases]
    if len(set(names)) != len(names):
        raise ValueError("two cases have the same name")
    by_name = {spec.name: spec for spec in cases}
    for first, second in PAIRED_CASES:
        if (
            first in by_name
            and second in by_name
            and by_name[first].number != by_name[second].number
        ):
            raise ValueError(f"declared pair {first}, {second} must share a number")
    owner: dict[int, str] = {}
    for spec in cases:
        other = owner.setdefault(spec.number, spec.name)
        if other != spec.name and not any(
            {other, spec.name} == set(pair) for pair in PAIRED_CASES
        ):
            raise ValueError(
                f"cases {other} and {spec.name} share the number {spec.number} "
                "but are not a declared pair"
            )
    spans = sorted(
        (base + number * BLOCK, base + number * BLOCK + replicates, name)
        for name, base in table.items()
        for number in owner
    )
    for (_, stop, _), (start, _, _) in itertools.pairwise(spans):
        if start < stop:
            raise ValueError("seed blocks of two cases or partitions overlap")


def run_replicates(spec: CaseSpec, partition: str, replicates: int) -> list[Replicate]:
    """Run every replicate of one case.

    Args:
        spec: Case description.
        partition: ``"development"`` or ``"validation"``.
        replicates: Number of replicates.

    Returns:
        One record per replicate, in seed order; an estimator that raises
        leaves a failed record.

    References:
        [REF-MORRIS-WHITE-CROWTHER-2019, Table 6]. No mathematical equation
        is evaluated.

    """
    assert_disjoint_partitions(replicates=replicates)
    generator = GENERATORS[spec.name]
    records: list[Replicate] = []
    for seed in seed_block(spec, partition, replicates):
        try:
            records.append(generator(seed))
        except Exception:  # noqa: BLE001 - any raise is a failure, per protocol
            nan = math.nan
            records.append(Replicate(seed, nan, nan, nan, nan, True))
    return records


def _median(values: Sequence[float]) -> float:
    """Return the median of ``values``.

    References:
        No mathematical equation is evaluated.

    """
    return statistics.median(values) if values else math.nan


def summarize_case(
    spec: CaseSpec, records: Sequence[Replicate], wall_time_s: float
) -> dict[str, Any]:
    """Apply the preregistered rule to the replicates of one case.

    Args:
        spec: Case description.
        records: Replicate outputs of the case.
        wall_time_s: Time spent on the replicates.

    Returns:
        A JSON-serializable summary including the outcome, ``"pass"`` or
        ``"fail"`` for the rule, and, for a negative control, whether the
        suite ``"detected"`` it.

    References:
        [REF-MORRIS-WHITE-CROWTHER-2019, Table 6], [REF-WILSON-1927],
        [EQ-MLAB-MCSE-001].

    """
    count = len(records)
    good = [r for r in records if not r.failed]
    hits = sum(1 for r in records if r.covers(spec.target))
    coverage_interval = wilson_score_interval(hits, count, confidence=0.95)
    coverage_verdict = interval_verdict(
        coverage_interval.lower, coverage_interval.upper, spec.nominal, None
    )
    nan = math.nan
    sorted_good = sorted(good, key=lambda r: r.standard_error)
    quarter = sorted_good[: len(sorted_good) // 4]
    if len(good) >= 2:
        measures = performance_measures(
            [r.estimate for r in good],
            spec.target,
            standard_errors=[r.standard_error for r in good],
            intervals=[(r.lower, r.upper) for r in good],
        )
    else:
        # Fewer than two usable replicates: coverage counts the failures as
        # misses, and every other measure is undefined.
        measures = {
            "bias": (nan, nan),
            "empirical_se": (nan, nan),
            "mse": (nan, nan),
            "relative_error_model_se": (nan, nan),
        }
    bias, mcse = measures["bias"]
    empirical_sd = measures["empirical_se"][0]
    z_scores = [
        (r.estimate - spec.target) / r.standard_error
        for r in good
        if r.standard_error > 0.0
    ]
    widths = [r.upper - r.lower for r in good]
    bias_ok = len(good) >= 2 and abs(bias) <= BIAS_LIMIT_MCSE * mcse
    rule_pass = coverage_verdict == "not refuted" and bias_ok
    summary: dict[str, Any] = {
        "case": spec.name,
        "kind": spec.kind,
        "estimand": spec.estimand,
        "estimator": spec.estimator,
        "target": spec.target,
        "nominal": spec.nominal,
        "sample_size": spec.sample_size,
        "replicates": count,
        "failures": count - len(good),
        "coverage": hits / count,
        "coverage_wilson_lower": coverage_interval.lower,
        "coverage_wilson_upper": coverage_interval.upper,
        "coverage_verdict": coverage_verdict,
        "misses_below": sum(1 for r in good if r.upper < spec.target),
        "misses_above": sum(1 for r in good if r.lower > spec.target),
        "coverage_lowest_se_quartile": (
            sum(1 for r in quarter if r.covers(spec.target)) / len(quarter)
            if quarter
            else nan
        ),
        "bias": bias,
        "bias_mcse": mcse,
        "bias_in_mcse": bias / mcse if mcse > 0.0 else nan,
        "bias_ok": bias_ok,
        "empirical_sd": empirical_sd,
        "rmse": math.sqrt(measures["mse"][0]) if good else nan,
        "rms_reported_se": (
            math.sqrt(math.fsum(r.standard_error**2 for r in good) / len(good))
            if good
            else nan
        ),
        "model_se_relative_error": measures["relative_error_model_se"][0],
        "model_se_relative_error_mcse": measures["relative_error_model_se"][1],
        "standardized_error_count": len(z_scores),
        "standardized_error_sd": statistics.stdev(z_scores)
        if len(z_scores) > 1
        else nan,
        "mean_width": math.fsum(widths) / len(widths) if widths else nan,
        "median_width": _median(widths),
        "wall_time_s": wall_time_s,
        "rule": "pass" if rule_pass else "fail",
    }
    if len(good) < 2:
        summary["outcome"] = "FAIL"
    elif spec.kind == "negative-control":
        summary["outcome"] = "detected" if not rule_pass else "NOT DETECTED"
    else:
        summary["outcome"] = "pass" if rule_pass else "FAIL"
    summary.update(_analytic_figures(spec))
    return summary


def _analytic_figures(spec: CaseSpec) -> dict[str, float]:
    """Return the analytic cross-checks that exist for one case.

    References:
        [EQ-MLAB-MCSE-003], [EQ-MLAB-MCSE-004], [EQ-MLAB-MCSE-005].

    """
    if spec.name == "C2-pareto-mean-small-n":
        return {
            "analytic_sd_of_estimate": math.sqrt(pareto_variance() / spec.sample_size)
        }
    if spec.name == "C3-rare-event-wilson":
        return {
            "exact_coverage": exact_binomial_coverage(_wilson, spec.sample_size, RARE_P)
        }
    if spec.name == "C3-rare-event-wald":
        return {
            "exact_coverage": exact_binomial_coverage(_wald, spec.sample_size, RARE_P)
        }
    if spec.name == "C6-ar1-treated-as-iid":
        return {
            "analytic_sd_of_estimate": math.sqrt(
                ar1_mean_variance(AR1_RHO, spec.sample_size)
            )
        }
    return {}


def protocol_fingerprint(replicates: int = RECORDED_REPLICATES) -> str:
    """Return a SHA-256 digest of the preregistered numbers.

    Args:
        replicates: Replicate count of the recorded run.

    Returns:
        Hex digest of the case table (whose sample sizes the generators
        read), the seed bases, block size, rule constants, replicate count,
        paired cases and four generator constants (RQMC randomizations,
        rare-event probability, AR(1) coefficient, Pareto shape). The
        normal quantile, the confidence level, the importance-sampling
        proposal and threshold, the RQMC method name and the estimator code
        are not hashed; the git commit pins them.

    References:
        No mathematical equation is evaluated.

    """
    payload = {
        "cases": [asdict(spec) for spec in CASES],
        "bases": PARTITION_BASE,
        "block": BLOCK,
        "bias_limit_mcse": BIAS_LIMIT_MCSE,
        "replicates": replicates,
        "paired_cases": [list(pair) for pair in PAIRED_CASES],
        "rqmc_randomizations": RQMC_RANDOMIZATIONS,
        "rare_event_probability": RARE_P,
        "ar1_rho": AR1_RHO,
        "pareto_shape": PARETO_SHAPE,
    }
    text = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run_suite(
    partition: str,
    replicates: int,
    only: Sequence[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, list[Replicate]]]:
    """Run the selected cases and summarize each.

    Args:
        partition: ``"development"`` or ``"validation"``.
        replicates: Replicates per case.
        only: Case names to run; all cases by default.

    Returns:
        The summaries and the per-replicate records, keyed by case name.

    Raises:
        ValueError: If a name in ``only`` is not a case.

    References:
        [REF-MORRIS-WHITE-CROWTHER-2019, Table 6]. No mathematical equation
        is evaluated.

    """
    names = {spec.name for spec in CASES}
    unknown = sorted(set(only or ()) - names)
    if unknown:
        raise ValueError(f"unknown case(s): {', '.join(unknown)}")
    summaries: list[dict[str, Any]] = []
    raw: dict[str, list[Replicate]] = {}
    for spec in CASES:
        if only and spec.name not in only:
            continue
        start = time.perf_counter()
        records = run_replicates(spec, partition, replicates)
        elapsed = time.perf_counter() - start
        raw[spec.name] = records
        summaries.append(summarize_case(spec, records, elapsed))
    return summaries, raw


def format_table(summaries: Sequence[dict[str, Any]]) -> str:
    """Return a plain-text table of the case summaries.

    Args:
        summaries: Output of :func:`run_suite`.

    Returns:
        One line per case.

    References:
        No mathematical equation is evaluated.

    """
    head = (
        f"{'case':<28}{'cover':>7}{'wilson 95%':>17}{'bias/MCSE':>10}"
        f"{'se ratio':>9}{'time s':>8}  outcome"
    )
    lines = [head]
    for s in summaries:
        ratio = s["rms_reported_se"] / s["empirical_sd"]
        low, high = s["coverage_wilson_lower"], s["coverage_wilson_upper"]
        band = f"[{low:.3f}, {high:.3f}]"
        lines.append(
            f"{s['case']:<28}{s['coverage']:>7.3f}{band:>17}"
            f"{s['bias_in_mcse']:>10.2f}{ratio:>9.3f}{s['wall_time_s']:>8.1f}"
            f"  {s['outcome']}"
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


def main(argv: Sequence[str] | None = None) -> int:
    """Run the suite from the command line.

    Args:
        argv: Arguments (``sys.argv[1:]`` by default).

    Returns:
        ``0`` when every calibration case passes and every negative control
        is detected, otherwise ``1``.

    References:
        No mathematical equation is evaluated.

    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--partition", choices=sorted(PARTITION_BASE), default="validation"
    )
    parser.add_argument("--replicates", type=int, default=RECORDED_REPLICATES)
    parser.add_argument("--only", action="append", default=None)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "benchmarks" / "results")
    args = parser.parse_args(argv)
    summaries, raw = run_suite(args.partition, args.replicates, args.only)
    print(format_table(summaries))
    stamp = {
        "partition": args.partition,
        "replicates": args.replicates,
        "protocol_sha256": protocol_fingerprint(),
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "environment": _environment(),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"stochastic-calibration-{args.partition}"
    summary_path = args.out_dir / f"{stem}-summary.json"
    summary_path.write_text(
        json.dumps({**stamp, "cases": summaries}, indent=2) + "\n", encoding="utf-8"
    )
    columns = {
        name: {
            "seed": [r.seed for r in records],
            "estimate": [r.estimate for r in records],
            "standard_error": [r.standard_error for r in records],
            "lower": [r.lower for r in records],
            "upper": [r.upper for r in records],
            "failed": [r.failed for r in records],
        }
        for name, records in raw.items()
    }
    replicate_path = args.out_dir / f"{stem}-replicates.json"
    replicate_path.write_text(
        json.dumps({**stamp, "replicates_by_case": columns}) + "\n", encoding="utf-8"
    )
    print(f"wrote {summary_path} and {replicate_path}")
    bad = [s for s in summaries if s["outcome"] in ("FAIL", "NOT DETECTED")]
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
