"""Calibration of the uncertainty that MCMC and multilevel estimators report.

``inference.monte_carlo_standard_error`` attaches a Monte Carlo standard error
(MCSE) to a posterior mean from the effective sample size of the chains, and
``monte_carlo.multilevel_monte_carlo`` attaches a sampling standard error to a
telescoping estimate of a finest-level expectation. This script measures, on
targets whose mean is known in closed form, how often ``estimate +/- 2 SE``
covers that mean, how well the reported standard error matches the spread of
the estimates, and whether the diagnostics of the library flag samplers that
are wrong on purpose. It is a standalone laboratory script, not part of the
installed package and not a test; the fast regression test
``tests/test_mcmc_mlmc_calibration.py`` checks the stored result files, the
protocol digest and a few replicates rerun from their seeds.

PREREGISTERED PROTOCOL (numbers fixed before the validation run)
================================================================

Design
------
A *unit* is one combination of target (or sampler configuration) and size.
A *replicate* of a unit draws everything from one integer seed. The nominal
level of an interval ``estimate +/- 2 SE`` is ``0.9545`` (``2 Phi(2) - 1``,
rounded to four digits). Coverage is the share of replicates whose interval
contains the exact value (a replicate whose standard error is not a finite
number counts as a miss). Its Wilson 95 percent interval is computed with the
function of the library. The verdict of a row reads ``"below 0.9545"`` when the
Wilson upper limit is below 0.9545 and ``"consistent with >= 0.9545"``
otherwise. No outcome is expected in advance for the calibration rows; every
row is reported. With ``M = 400`` replicates the rule has a false-refutation
probability of 2.8 percent when the true coverage is exactly 0.9545, and it
refutes with probability 0.98 when the true coverage is 0.9045 (a shortfall of
five points) and with probability above 0.999 when it is 0.8545 (ten points);
these are exact binomial figures for ``M = 400``, computed by
``power_of_rule``. With 30 or so calibration rows, one or two spurious
refutations are therefore expected by chance; the report says so.

Part 1: MCMC (adaptive Metropolis of the library, four chains)
-------------------------------------------------------------
Targets (``TARGETS`` holds the same numbers):

``gauss1d``
    ``N(2, 1.5^2)``; exact mean 2. Chain starts 7, 4, 0 and -2 (over-
    dispersed).
``gauss2d``
    Bivariate normal with means ``(1, -2)``, standard deviations ``(1, 2)``
    and correlation 0.9 (covariance ``[[1, 1.8], [1.8, 4]]``); exact means 1
    and -2, two coordinates reported. Starts ``(-2, -6)``, ``(3, -6)``,
    ``(-2, 2)`` and ``(4, 3)``.
``gamma1d``
    ``Gamma(shape 3, rate 1.5)``, a skewed target with density proportional
    to ``x^2 exp(-1.5 x)`` on ``x > 0``; exact mean 2. Starts 0.5, 1, 3, 5.

Chain lengths: 200, 1000 and 5000 kept draws per chain, four chains, a warm-up
of 1000 iterations per chain with the adaptation of the library, no thinning.
Warm-up draws are discarded; they enter neither the estimate, nor the MCSE,
nor the ESS, nor the R-hat. ``M = 400`` replicates per unit. Per replicate the
estimate is the pooled mean of the kept draws of one coordinate, the MCSE is
``monte_carlo_standard_error`` of the four chains of that coordinate, the ESS
is ``effective_sample_size`` and the R-hat is ``split_rhat``.

Recorded per row: coverage with its Wilson interval and verdict; the mean
signed error and that error in units of its own standard error
(``empirical SD / sqrt(M)``); the empirical standard deviation of the
estimates over the mean reported MCSE (1 is right, above 1 means the MCSE is
too small); the 5th, 50th and 95th percentiles of the ESS; the median, 95th
percentile and maximum of the split R-hat and the shares above 1.01 and 1.1.

Part 2: negative controls (``NEGATIVE`` below)
----------------------------------------------
Both run on the ``gamma1d`` mean (exact mean 2) with the same chain lengths,
chain starts and warm-up, and ``M = 400``. The claimed exact value stays 2.
``nc-accept-gamma``
    A random-walk Metropolis sampler, written in this file and not in the
    library, with a deliberately wrong acceptance rule: a proposal is accepted
    when ``log(1 - U) < (log p(x') - log p(x)) / 2`` instead of the full
    difference. It leaves ``p^(1/2)`` invariant, which for this target is
    ``Gamma(2, 0.75)`` with mean ``8/3``. Fixed proposal standard deviation 2,
    no adaptation (same warm-up length).
``nc-rate-gamma``
    The library sampler run on a misspecified target ``Gamma(3, 1.65)`` (rate
    10 percent too large; its mean is ``60/33``), compared with the claimed
    mean 2.
A negative control is *flagged by the coverage rule* when the verdict of its
row is ``"below 0.9545"``; the report lists whether it is, per chain length.

Part 3: simulation-based calibration (``SBC`` below)
----------------------------------------------------
Model: ``theta ~ N(0, 1)`` and five observations ``y_i | theta ~ N(theta, 1)``;
the posterior is ``N(sum(y) / 6, 1/6)``. One SBC run is
``inference.simulation_based_calibration`` with ``N = 300`` replicates,
``L = 99`` posterior draws per replicate and the default 20 bins. Posterior
samplers (a fresh chain per replicate, started at 0, warm-up 100):

``sbc-exact``
    Independent draws from the exact posterior (a control of the harness).
``sbc-rwm-thin10``
    The library ``random_walk_metropolis`` (one chain, proposal variance
    ``2.38^2 / 6``), keeping every 10th state. Thinning is how dependence is
    handled: the draws of SBC should be nearly independent, and the share
    ``ESS / L`` of the thinned draws is recorded.
``sbc-rwm-thin1``
    The same sampler without thinning. A report-only configuration that shows
    the effect of dependence on the rank test.
``sbc-nc-accept``
    The wrong acceptance rule of Part 2 (half the log difference) on this
    posterior, thinned by 10. A negative control.
``sbc-nc-misspec``
    The library sampler on the posterior of a misspecified model that
    assumes observation noise 1.25 instead of 1, thinned by 10. A negative
    control.

Each configuration is run ``K = 20`` times with different seeds. Recorded: the
chi-square statistic and p-value of every run as the library reports them; the
share of runs with p below 0.05 (Wilson interval); and the pooled test, the
rank histograms of the 20 runs added bin by bin (6000 ranks) and a chi-square
test with 19 degrees of freedom against the exact expected counts. A
configuration is *flagged* when the pooled p-value is below 0.01. The
calibration configurations are ``sbc-exact`` and ``sbc-rwm-thin10``.

Part 4: multilevel Monte Carlo (``MLMC`` below)
-----------------------------------------------
Euler-Maruyama paths of geometric Brownian motion ``dS = mu S dt + sigma S dW``,
``S_0 = 1``, ``T = 1``, ``mu = 1``, ``sigma = 0.5``, payoff ``P = S_T``.
Level ``l`` has ``2^l`` steps (level 0 has one), the coarse path of level
``l`` sums pairs of the fine Brownian increments. The mean of the level-``l``
payoff is exactly ``(1 + mu / 2^l)^(2^l)`` (the steps are independent with
mean ``1 + mu h``), so the finest-level target ``E[P_L]`` and the continuum
limit ``E[S_T] = e^mu`` are both known, and their difference is the exact
bias of the finest level. Fixed allocations ``N_l = max(2, base // 2^l)`` for
``l = 0..L`` with ``multilevel_monte_carlo`` (default refinement 2):

``mlmc-L3-n500``   ``L = 3``, ``base = 500``.
``mlmc-L3-n4000``  ``L = 3``, ``base = 4000``.
``mlmc-L5-n4000``  ``L = 5``, ``base = 4000``.

``M = 400`` replicates each. Primary endpoint: coverage of ``E[P_L]`` by
``estimate +/- 2 standard_error`` (the quantity the standard error is about).
Also recorded, and labelled as such: the coverage of the continuum limit
``e^mu`` by the same interval and by ``estimate +/- 2 rmse_estimate`` of the
library (which adds the extrapolated bias in quadrature); the mean ratio of
the empirical standard deviation to the mean reported standard error; and the
extrapolated ``bias_estimate`` against the exact bias ``e^mu - E[P_L]``
(mean, 10th, 50th and 90th percentiles of the ratio, and the mean fitted weak
rate ``alpha``). The adaptive driver is not exercised.

Seeds
-----
Unit number ``c`` (the order of ``UNITS``, from 0) and replicate (or run)
``i`` use the integer seed ``base + c * 10000 + i``. The development partition
has ``base = 4000000`` and the validation partition ``base = 8000000``;
``assert_disjoint_partitions`` refuses an overlap. Development seeds are for
checking that the harness runs and for timing; the recorded figures come from
the validation seeds, run once. The protocol digest ``protocol_fingerprint``
hashes literals only (no value computed by a library function).

Disclosure. The exit status is always 0: a shortfall is a finding, not a
failure of the script.

Usage (from the repository root)::

    python benchmarks/mcmc_mlmc_calibration.py --partition validation
    python benchmarks/mcmc_mlmc_calibration.py --partition development \
        --scale 0.1 --out-dir <dir>

References:
    [REF-WILSON-1927], [REF-VEHTARI-ETAL-2021], [REF-TALTS-ETAL-2018],
    [REF-GILES-2008], [REF-GILES-2015], [REF-MORRIS-WHITE-CROWTHER-2019,
    Table 6] (performance measures, as cited in ``docs/references.md``; not
    read for this script).

"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from uncertis.core import RandomStream  # noqa: E402
from uncertis.stats.distributions import ChiSquare  # noqa: E402
from uncertis.stats.inference import (  # noqa: E402
    adaptive_metropolis,
    effective_sample_size,
    monte_carlo_standard_error,
    random_walk_metropolis,
    simulation_based_calibration,
    split_rhat,
    wilson_score_interval,
)
from uncertis.uq.monte_carlo import multilevel_monte_carlo  # noqa: E402

#: Replicate seeds of one unit occupy a block of this size.
BLOCK = 10_000
#: First seed of each partition.
PARTITION_BASE = {"development": 4_000_000, "validation": 8_000_000}
#: Replicates of one coverage unit (MCMC and MLMC).
REPLICATES = 400
#: Half-width multiplier of the interval and its nominal level.
Z_SE = 2.0
NOMINAL = 0.9545
#: Kept draws per chain, chains per run, warm-up iterations per chain.
DRAW_GRID = (200, 1000, 5000)
CHAINS = 4
WARMUP = 1000
#: The negative-control sampler: proposal standard deviation and acceptance.
WRONG_RULE_SD = 2.0
#: Exact mean of the gamma target and the misspecified rate.
GAMMA_SHAPE = 3.0
GAMMA_RATE = 1.5
GAMMA_WRONG_RATE = 1.65
#: Normal targets.
GAUSS1D_MEAN = 2.0
GAUSS1D_SD = 1.5
GAUSS2D_MEAN = (1.0, -2.0)
GAUSS2D_COVARIANCE = ((1.0, 1.8), (1.8, 4.0))
#: MLMC problem.
GBM_MU = 1.0
GBM_SIGMA = 0.5
#: SBC design.
SBC_RUNS = 20
SBC_REPLICATES = 300
SBC_DRAWS = 99
SBC_WARMUP = 100
SBC_THIN = 10
SBC_OBSERVATIONS = 5
SBC_MISSPEC_NOISE = 1.25
SBC_POOLED_LEVEL = 0.01
SBC_RUN_LEVEL = 0.05
#: Rule thresholds of the quality columns.
RHAT_THRESHOLDS = (1.01, 1.1)


@dataclass(frozen=True)
class McmcTarget:
    """One MCMC target of the protocol.

    Attributes:
        name: Target name.
        sampler: ``"library"`` (adaptive Metropolis) or ``"wrong-accept"``.
        truths: Exact means claimed for each coordinate.
        starts: One start per chain.

    References:
        No mathematical equation is evaluated.

    """

    name: str
    sampler: str
    truths: tuple[float, ...]
    starts: tuple[tuple[float, ...], ...]


TARGETS = (
    McmcTarget("gauss1d", "library", (2.0,), ((7.0,), (4.0,), (0.0,), (-2.0,))),
    McmcTarget(
        "gauss2d",
        "library",
        (1.0, -2.0),
        ((-2.0, -6.0), (3.0, -6.0), (-2.0, 2.0), (4.0, 3.0)),
    ),
    McmcTarget("gamma1d", "library", (2.0,), ((0.5,), (1.0,), (3.0,), (5.0,))),
    McmcTarget(
        "nc-accept-gamma",
        "wrong-accept",
        (2.0,),
        ((0.5,), (1.0,), (3.0,), (5.0,)),
    ),
    McmcTarget("nc-rate-gamma", "library", (2.0,), ((0.5,), (1.0,), (3.0,), (5.0,))),
)
NEGATIVE = ("nc-accept-gamma", "nc-rate-gamma")


@dataclass(frozen=True)
class MlmcSpec:
    """One multilevel allocation of the protocol.

    Attributes:
        name: Unit name.
        finest: Finest level ``L``.
        base: ``N_0``; ``N_l = max(2, base // 2^l)``.

    References:
        No mathematical equation is evaluated.

    """

    name: str
    finest: int
    base: int

    def sizes(self) -> tuple[int, ...]:
        """Return ``(N_0, ..., N_L)``.

        Returns:
            The sample sizes.

        References:
            [REF-GILES-2008]. No equation is evaluated.

        """
        return tuple(max(2, self.base // 2**level) for level in range(self.finest + 1))


MLMC = (
    MlmcSpec("mlmc-L3-n500", 3, 500),
    MlmcSpec("mlmc-L3-n4000", 3, 4000),
    MlmcSpec("mlmc-L5-n4000", 5, 4000),
)
SBC = (
    "sbc-exact",
    "sbc-rwm-thin10",
    "sbc-rwm-thin1",
    "sbc-nc-accept",
    "sbc-nc-misspec",
)
SBC_CALIBRATED = ("sbc-exact", "sbc-rwm-thin10")


@dataclass(frozen=True)
class Unit:
    """One numbered unit of the protocol.

    Attributes:
        name: Unit name.
        kind: ``"mcmc"``, ``"mlmc"`` or ``"sbc"``.
        number: Position in ``UNITS``, used in the seed formula.
        target: Target name (``mcmc``), spec name (``mlmc``) or
            configuration (``sbc``).
        draws: Kept draws per chain (``mcmc``), else 0.

    References:
        No mathematical equation is evaluated.

    """

    name: str
    kind: str
    number: int
    target: str
    draws: int


def _build_units() -> tuple[Unit, ...]:
    """Return the numbered units: MCMC, then MLMC, then SBC.

    Returns:
        The units in protocol order.

    References:
        No mathematical equation is evaluated.

    """
    rows: list[tuple[str, str, str, int]] = []
    for target in TARGETS:
        for draws in DRAW_GRID:
            rows.append((f"{target.name}-d{draws}", "mcmc", target.name, draws))
    for spec in MLMC:
        rows.append((spec.name, "mlmc", spec.name, 0))
    for name in SBC:
        rows.append((name, "sbc", name, 0))
    return tuple(
        Unit(name, kind, number, target, draws)
        for number, (name, kind, target, draws) in enumerate(rows)
    )


UNITS = _build_units()


def seed_block(unit: Unit, partition: str, count: int) -> range:
    """Return the seeds of a unit.

    Args:
        unit: The unit.
        partition: ``"development"`` or ``"validation"``.
        count: Number of replicates (or SBC runs).

    Returns:
        The seed range.

    Raises:
        ValueError: If ``count`` exceeds the block size.

    References:
        No mathematical equation is evaluated.

    """
    if count > BLOCK:
        raise ValueError("count must not exceed the seed block")
    start = PARTITION_BASE[partition] + unit.number * BLOCK
    return range(start, start + count)


def assert_disjoint_partitions() -> None:
    """Check that no two units or partitions share a seed.

    Raises:
        AssertionError: If two seed ranges intersect.

    References:
        No mathematical equation is evaluated.

    """
    ranges = [
        seed_block(unit, partition, BLOCK)
        for partition in PARTITION_BASE
        for unit in UNITS
    ]
    ranges.sort(key=lambda r: r.start)
    for first, second in zip(ranges, ranges[1:], strict=False):
        assert first.stop <= second.start, "seed ranges intersect"


def power_of_rule(replicates: int, true_coverage: float) -> float:
    """Return the probability that the verdict rule refutes a true coverage.

    The rule refutes when the Wilson upper limit of the observed coverage is
    below ``NOMINAL``. The probability is an exact binomial sum.

    Args:
        replicates: Replicates ``M``.
        true_coverage: True coverage of the interval.

    Returns:
        ``P(Wilson upper limit < NOMINAL)`` for ``X ~ Binomial(M, p)``.

    References:
        [REF-WILSON-1927]. The binomial law is evaluated by its mass function.

    """
    total = 0.0
    p = true_coverage
    for hits in range(replicates + 1):
        if wilson_score_interval(hits, replicates, confidence=0.95).upper < NOMINAL:
            total += math.exp(
                math.lgamma(replicates + 1)
                - math.lgamma(hits + 1)
                - math.lgamma(replicates - hits + 1)
                + (hits * math.log(p) if hits else 0.0)
                + ((replicates - hits) * math.log1p(-p) if hits < replicates else 0.0)
            )
    return total


# ---------------------------------------------------------------------------
# Part 1 and 2: MCMC
# ---------------------------------------------------------------------------


def _log_gauss1d(x: Sequence[float]) -> float:
    """Return the log-density of ``N(2, 1.5^2)`` up to a constant.

    References:
        [EQ-MCMC-MH-001].

    """
    return -0.5 * ((x[0] - GAUSS1D_MEAN) / GAUSS1D_SD) ** 2


def _log_gauss2d(x: Sequence[float]) -> float:
    """Return the log-density of the correlated bivariate normal up to a constant.

    The precision matrix is ``[[4, -1.8], [-1.8, 1]] / 0.76``.

    References:
        [EQ-MCMC-MH-001].

    """
    d0 = x[0] - GAUSS2D_MEAN[0]
    d1 = x[1] - GAUSS2D_MEAN[1]
    return -0.5 * (4.0 * d0 * d0 - 3.6 * d0 * d1 + d1 * d1) / 0.76


def _log_gamma(rate: float) -> Callable[[Sequence[float]], float]:
    """Return the log-density of ``Gamma(3, rate)`` up to a constant.

    Args:
        rate: Rate parameter.

    Returns:
        A callable that is ``-inf`` for a non-positive argument.

    References:
        [EQ-MCMC-MH-001].

    """

    def log_density(x: Sequence[float]) -> float:
        """Return ``2 log x - rate x`` for ``x > 0``.

        References:
            [EQ-MCMC-MH-001].

        """
        if x[0] <= 0.0:
            return -math.inf
        return (GAMMA_SHAPE - 1.0) * math.log(x[0]) - rate * x[0]

    return log_density


def wrong_acceptance_chains(
    log_density: Callable[[Sequence[float]], float],
    starts: Sequence[Sequence[float]],
    *,
    draws: int,
    warmup: int,
    proposal_sd: float,
    seed: int | RandomStream,
    thin: int = 1,
) -> list[list[float]]:
    """Run scalar Metropolis chains with a deliberately wrong acceptance rule.

    A proposal ``x' = x + sd Z`` is accepted when ``log(1 - U) < (log p(x') -
    log p(x)) / 2``. The correct rule uses the full difference. With the half
    difference the acceptance probability is ``min(1, sqrt(p(x') / p(x)))``,
    which satisfies detailed balance for ``p^(1/2)``, so the chain targets the
    wrong density. This function exists only inside the benchmark.

    Args:
        log_density: Target log-density of a one-dimensional state.
        starts: One start per chain.
        draws: Kept draws per chain.
        warmup: Discarded iterations per chain.
        proposal_sd: Standard deviation of the Gaussian proposal.
        seed: Integer seed or stream; chain ``k`` uses its ``k``-th spawned
            stream.
        thin: Keep every ``thin``-th post-warm-up state.

    Returns:
        One list of kept draws per chain.

    References:
        [EQ-MCMC-MH-001] (the rule that this function violates on purpose).

    """
    root = seed if isinstance(seed, RandomStream) else RandomStream(seed)
    out: list[list[float]] = []
    for start, stream in zip(
        starts, root.spawn(len(starts), label="wrong-rule-chain"), strict=True
    ):
        generator = stream.generator()
        state = (float(start[0]),)
        current = log_density(state)
        kept: list[float] = []
        for iteration in range(warmup + draws * thin):
            proposal = (state[0] + proposal_sd * generator.gauss(0.0, 1.0),)
            proposed = log_density(proposal)
            if math.log(1.0 - generator.random()) < 0.5 * (proposed - current):
                state, current = proposal, proposed
            if iteration >= warmup and (iteration - warmup + 1) % thin == 0:
                kept.append(state[0])
        out.append(kept)
    return out


def _mcmc_chains(target: McmcTarget, draws: int, seed: int) -> list[list[list[float]]]:
    """Return the kept draws of one replicate, indexed ``[coordinate][chain]``.

    Args:
        target: Target description.
        draws: Kept draws per chain.
        seed: Replicate seed.

    Returns:
        The columns of every coordinate by chain.

    Raises:
        ValueError: If the target name is unknown.

    References:
        [EQ-MCMC-MH-001], [EQ-MCMC-AM-001].

    """
    if target.name == "nc-accept-gamma":
        columns = wrong_acceptance_chains(
            _log_gamma(GAMMA_RATE),
            target.starts,
            draws=draws,
            warmup=WARMUP,
            proposal_sd=WRONG_RULE_SD,
            seed=seed,
        )
        return [columns]
    density: Callable[[Sequence[float]], float]
    if target.name == "gauss1d":
        density = _log_gauss1d
    elif target.name == "gauss2d":
        density = _log_gauss2d
    elif target.name == "gamma1d":
        density = _log_gamma(GAMMA_RATE)
    elif target.name == "nc-rate-gamma":
        density = _log_gamma(GAMMA_WRONG_RATE)
    else:
        raise ValueError(f"unknown target: {target.name}")
    result = adaptive_metropolis(
        density,
        [list(s) for s in target.starts],
        draws=draws,
        warmup=WARMUP,
        chains=CHAINS,
        seed=seed,
        check_convergence=False,
    )
    return [
        [list(chain.column(k)) for chain in result.chains]
        for k in range(len(target.truths))
    ]


def run_mcmc_replicate(
    target: McmcTarget, draws: int, seed: int
) -> list[dict[str, float]]:
    """Run one replicate and return, per coordinate, estimate and diagnostics.

    Args:
        target: Target description.
        draws: Kept draws per chain.
        seed: Replicate seed.

    Returns:
        Per coordinate: pooled ``mean``, ``mcse``, ``ess`` and ``rhat``
        (``nan`` where the library returns ``nan``).

    References:
        [EQ-MCMC-MCSE-001], [EQ-MCMC-ESS-001], [EQ-MCMC-RHAT-001].

    """
    out: list[dict[str, float]] = []
    for columns in _mcmc_chains(target, draws, seed):
        pooled = [value for chain in columns for value in chain]
        out.append(
            {
                "mean": math.fsum(pooled) / len(pooled),
                "mcse": monte_carlo_standard_error(columns),
                "ess": effective_sample_size(columns),
                "rhat": split_rhat(columns),
            }
        )
    return out


# ---------------------------------------------------------------------------
# Part 4: MLMC
# ---------------------------------------------------------------------------


def gbm_level_sampler(
    level: int, count: int, stream: RandomStream
) -> tuple[list[float], list[float]]:
    """Return coupled Euler payoffs ``(P_l, P_{l-1})`` of geometric Brownian motion.

    The fine path has ``2^level`` steps of ``h = 2^-level``; the coarse path
    steps with the sum of consecutive pairs of fine increments. At level 0 the
    coarse values are zeros and are ignored by the library.

    Args:
        level: Level ``l``.
        count: Number of coupled samples.
        stream: Random stream of the batch.

    Returns:
        Fine and coarse payoffs ``S_T`` of the two discretisations.

    References:
        [EQ-MC-MLMC-001], [REF-GILES-2008].

    """
    generator = stream.generator()
    steps = 2**level
    h = 1.0 / steps
    root_h = math.sqrt(h)
    fine_out: list[float] = []
    coarse_out: list[float] = []
    for _ in range(count):
        fine = 1.0
        coarse = 1.0
        pair = 0.0
        for k in range(steps):
            dw = root_h * generator.gauss(0.0, 1.0)
            fine *= 1.0 + GBM_MU * h + GBM_SIGMA * dw
            pair += dw
            if level > 0 and k % 2 == 1:
                coarse *= 1.0 + GBM_MU * 2.0 * h + GBM_SIGMA * pair
                pair = 0.0
        fine_out.append(fine)
        coarse_out.append(coarse if level > 0 else 0.0)
    return fine_out, coarse_out


def finest_level_mean(finest: int) -> float:
    """Return ``E[P_L] = (1 + mu 2^-L)^(2^L)``, the exact mean of the Euler payoff.

    Args:
        finest: Finest level ``L``.

    Returns:
        The exact mean of the finest-level payoff.

    References:
        Closed form of the product of independent step factors with mean
        ``1 + mu h``; no registry key.

    """
    steps = 2**finest
    return float((1.0 + GBM_MU / steps) ** steps)


def run_mlmc_replicate(spec: MlmcSpec, seed: int) -> dict[str, float]:
    """Run one fixed-allocation multilevel estimate.

    Args:
        spec: Allocation.
        seed: Replicate seed.

    Returns:
        ``estimate``, ``se``, ``bias_estimate`` (``nan`` if undefined),
        ``alpha`` and ``rmse_estimate``.

    References:
        [EQ-MC-MLMC-001], [EQ-MC-MLMC-003].

    """
    result = multilevel_monte_carlo(gbm_level_sampler, spec.sizes(), seed=seed)
    return {
        "estimate": result.estimate,
        "se": result.standard_error,
        "bias_estimate": result.bias_estimate,
        "alpha": result.alpha,
        "rmse_estimate": result.rmse_estimate,
    }


# ---------------------------------------------------------------------------
# Part 3: SBC
# ---------------------------------------------------------------------------


def _posterior_log_density(
    data: Sequence[float], noise: float
) -> Callable[[Sequence[float]], float]:
    """Return the log-posterior of the conjugate normal model with noise ``noise``.

    Args:
        data: Observations.
        noise: Observation standard deviation assumed by the sampler.

    Returns:
        ``theta -> -theta^2 / 2 - sum (y - theta)^2 / (2 noise^2)``.

    References:
        [EQ-MCMC-MH-001].

    """
    total = math.fsum(data)
    square = math.fsum(y * y for y in data)
    n = len(data)

    def log_density(theta: Sequence[float]) -> float:
        """Return the log-posterior up to a constant.

        References:
            [EQ-MCMC-MH-001].

        """
        t = theta[0]
        return -0.5 * t * t - (square - 2.0 * t * total + n * t * t) / (
            2.0 * noise * noise
        )

    return log_density


def _sbc_sampler(
    config: str, ess_ratios: list[float]
) -> Callable[[object, RandomStream], list[tuple[float, ...]]]:
    """Return the posterior sampler of an SBC configuration.

    Args:
        config: One of ``SBC``.
        ess_ratios: List that receives ``ESS / L`` of every set of draws.

    Returns:
        ``(data, stream) -> draws`` as the library expects.

    Raises:
        ValueError: If the configuration is unknown.

    References:
        [EQ-SBC-RANK-001], [REF-TALTS-ETAL-2018].

    """
    proposal = ((2.38**2 / (SBC_OBSERVATIONS + 1.0),),)
    thin = 1 if config == "sbc-rwm-thin1" else SBC_THIN

    def sample(data: Any, stream: RandomStream) -> list[tuple[float, ...]]:
        """Return ``L`` posterior draws for one simulated data set.

        References:
            [EQ-SBC-RANK-001].

        """
        observations: tuple[float, ...] = tuple(data)
        if config == "sbc-exact":
            generator = stream.generator()
            mean = math.fsum(observations) / (len(observations) + 1.0)
            sd = math.sqrt(1.0 / (len(observations) + 1.0))
            draws: list[tuple[float, ...]] = [
                (generator.gauss(mean, sd),) for _ in range(SBC_DRAWS)
            ]
        elif config == "sbc-nc-accept":
            columns = wrong_acceptance_chains(
                _posterior_log_density(observations, 1.0),
                ((0.0,),),
                draws=SBC_DRAWS,
                warmup=SBC_WARMUP,
                proposal_sd=math.sqrt(proposal[0][0]),
                seed=stream,
                thin=thin,
            )
            draws = [(v,) for v in columns[0]]
        else:
            noise = SBC_MISSPEC_NOISE if config == "sbc-nc-misspec" else 1.0
            result = random_walk_metropolis(
                _posterior_log_density(observations, noise),
                (0.0,),
                proposal_covariance=proposal,
                draws=SBC_DRAWS,
                warmup=SBC_WARMUP,
                thin=thin,
                chains=1,
                seed=stream,
                check_convergence=False,
            )
            draws = [tuple(s) for s in result.chains[0].samples]
        ess = effective_sample_size([[d[0] for d in draws]])
        ess_ratios.append(ess / len(draws) if math.isfinite(ess) else math.nan)
        return draws

    if config not in SBC:
        raise ValueError(f"unknown SBC configuration: {config}")
    return sample


def _sbc_prior(generator: Any) -> tuple[float, ...]:
    """Return one prior draw ``theta ~ N(0, 1)``.

    References:
        [EQ-SBC-RANK-001].

    """
    return (generator.gauss(0.0, 1.0),)


def _sbc_simulator(theta: Sequence[float], generator: Any) -> tuple[float, ...]:
    """Return five observations ``y_i ~ N(theta, 1)``.

    References:
        [EQ-SBC-RANK-001].

    """
    return tuple(generator.gauss(theta[0], 1.0) for _ in range(SBC_OBSERVATIONS))


def run_sbc_once(config: str, seed: int, replicates: int) -> dict[str, Any]:
    """Run one SBC run of a configuration.

    Args:
        config: One of ``SBC``.
        seed: Seed of the run.
        replicates: Simulated data sets ``N``.

    Returns:
        The histogram, chi-square statistic and p-value of the library, the
        expected counts, and the mean ``ESS / L`` of the posterior draws.

    References:
        [EQ-SBC-RANK-001], [EQ-INF-CHI2-GOF-001], [REF-TALTS-ETAL-2018].

    """
    ratios: list[float] = []
    result = simulation_based_calibration(
        _sbc_prior,
        _sbc_simulator,
        _sbc_sampler(config, ratios),
        replicates=replicates,
        seed=seed,
    )
    finite = [r for r in ratios if math.isfinite(r)]
    return {
        "histogram": list(result.histograms[0]),
        "expected": list(result.expected),
        "chi_square": result.chi_square[0],
        "p_value": result.p_values[0],
        "mean_ess_ratio": math.fsum(finite) / len(finite) if finite else None,
    }


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------


def _quantile(values: Sequence[float], probability: float) -> float:
    """Return the type-7 quantile of finite values.

    References:
        [EQ-STAT-QUANT-001].

    """
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (position - low) * (ordered[high] - ordered[low])


def _verdict(upper: float) -> str:
    """Return the verdict of a Wilson upper limit.

    References:
        [REF-WILSON-1927]. No equation is evaluated.

    """
    return f"below {NOMINAL}" if upper < NOMINAL else f"consistent with >= {NOMINAL}"


def coverage_columns(
    estimates: Sequence[float], errors: Sequence[float], truth: float
) -> dict[str, Any]:
    """Return coverage, its Wilson interval, verdict and calibration ratios.

    Args:
        estimates: One estimate per replicate.
        errors: Reported standard error of each estimate (``nan`` allowed).
        truth: Exact value.

    Returns:
        Coverage, Wilson limits, verdict, mean signed error and its size in
        standard errors of the mean, empirical standard deviation, mean
        reported standard error and their ratio.

    References:
        [REF-WILSON-1927], [REF-MORRIS-WHITE-CROWTHER-2019, Table 6].

    """
    m = len(estimates)
    hits = sum(
        1
        for e, se in zip(estimates, errors, strict=True)
        if math.isfinite(se) and abs(e - truth) <= Z_SE * se
    )
    wilson = wilson_score_interval(hits, m, confidence=0.95)
    center = math.fsum(e - truth for e in estimates) / m
    mean_est = math.fsum(estimates) / m
    spread = math.sqrt(math.fsum((e - mean_est) ** 2 for e in estimates) / (m - 1))
    finite = [se for se in errors if math.isfinite(se)]
    mean_se = math.fsum(finite) / len(finite) if finite else math.nan
    return {
        "hits": hits,
        "coverage": hits / m,
        "coverage_wilson_lower": wilson.lower,
        "coverage_wilson_upper": wilson.upper,
        "verdict": _verdict(wilson.upper),
        "mean_error": center,
        "mean_error_in_se_of_mean": center / (spread / math.sqrt(m))
        if spread > 0.0
        else None,
        "empirical_sd": spread,
        "mean_reported_se": mean_se,
        "sd_over_mean_se": spread / mean_se if mean_se > 0.0 else None,
    }


def _clean(value: float) -> float | None:
    """Return ``None`` for a non-finite float so the JSON stays valid.

    References:
        No mathematical equation is evaluated.

    """
    return value if math.isfinite(value) else None


def summarize_mcmc(
    unit: Unit, target: McmcTarget, runs: Sequence[list[dict[str, float]]], wall: float
) -> list[dict[str, Any]]:
    """Return one summary row per coordinate of an MCMC unit.

    Args:
        unit: The unit.
        target: Its target.
        runs: Output of :func:`run_mcmc_replicate` per replicate.
        wall: Wall time of the unit.

    Returns:
        Coverage rows with ESS and R-hat distributions.

    References:
        [REF-VEHTARI-ETAL-2021], [REF-WILSON-1927].

    """
    rows: list[dict[str, Any]] = []
    for k, truth in enumerate(target.truths):
        estimates = [run[k]["mean"] for run in runs]
        errors = [run[k]["mcse"] for run in runs]
        ess = [run[k]["ess"] for run in runs if math.isfinite(run[k]["ess"])]
        rhat = [run[k]["rhat"] for run in runs if math.isfinite(run[k]["rhat"])]
        row: dict[str, Any] = {
            "unit": unit.name,
            "kind": "mcmc",
            "target": target.name,
            "role": "negative control" if target.name in NEGATIVE else "calibration",
            "coordinate": k,
            "draws_per_chain": unit.draws,
            "chains": CHAINS,
            "warmup": WARMUP,
            "truth": truth,
            "replicates": len(runs),
            "ess_q05": _quantile(ess, 0.05),
            "ess_q50": _quantile(ess, 0.5),
            "ess_q95": _quantile(ess, 0.95),
            "rhat_q50": _quantile(rhat, 0.5),
            "rhat_q95": _quantile(rhat, 0.95),
            "rhat_max": max(rhat),
            "share_rhat_above_1_01": sum(r > RHAT_THRESHOLDS[0] for r in rhat)
            / len(rhat),
            "share_rhat_above_1_1": sum(r > RHAT_THRESHOLDS[1] for r in rhat)
            / len(rhat),
            "nonfinite_mcse": sum(1 for e in errors if not math.isfinite(e)),
            "wall_time_s": wall,
        }
        row.update(coverage_columns(estimates, errors, truth))
        row["flagged_by_coverage"] = row["verdict"].startswith("below")
        rows.append(row)
    return rows


def summarize_mlmc(
    unit: Unit, spec: MlmcSpec, runs: Sequence[dict[str, float]], wall: float
) -> dict[str, Any]:
    """Return the summary row of an MLMC unit.

    Args:
        unit: The unit.
        spec: Its allocation.
        runs: Output of :func:`run_mlmc_replicate` per replicate.
        wall: Wall time of the unit.

    Returns:
        Coverage of the finest-level mean (primary), of the continuum limit
        (two intervals) and the comparison of the bias estimate with the
        exact bias.

    References:
        [EQ-MC-MLMC-001], [EQ-MC-MLMC-003], [REF-GILES-2015].

    """
    finest_mean = finest_level_mean(spec.finest)
    continuum = math.exp(GBM_MU)
    bias = continuum - finest_mean
    estimates = [r["estimate"] for r in runs]
    errors = [r["se"] for r in runs]
    row: dict[str, Any] = {
        "unit": unit.name,
        "kind": "mlmc",
        "role": "calibration",
        "finest_level": spec.finest,
        "samples": list(spec.sizes()),
        "truth": finest_mean,
        "continuum_limit": continuum,
        "exact_bias": bias,
        "replicates": len(runs),
        "wall_time_s": wall,
    }
    row.update(coverage_columns(estimates, errors, finest_mean))
    for label, columns in (
        ("continuum_with_se", errors),
        ("continuum_with_rmse_estimate", [r["rmse_estimate"] for r in runs]),
    ):
        hits = sum(
            1
            for e, se in zip(estimates, columns, strict=True)
            if abs(e - continuum) <= Z_SE * se
        )
        wilson = wilson_score_interval(hits, len(runs), confidence=0.95)
        row[f"coverage_{label}"] = hits / len(runs)
        row[f"coverage_{label}_wilson_lower"] = wilson.lower
        row[f"coverage_{label}_wilson_upper"] = wilson.upper
    ratios = [
        r["bias_estimate"] / bias for r in runs if math.isfinite(r["bias_estimate"])
    ]
    alphas = [r["alpha"] for r in runs if math.isfinite(r["alpha"])]
    row["bias_estimate_defined"] = len(ratios)
    row["bias_ratio_mean"] = math.fsum(ratios) / len(ratios)
    row["bias_ratio_q10"] = _quantile(ratios, 0.1)
    row["bias_ratio_q50"] = _quantile(ratios, 0.5)
    row["bias_ratio_q90"] = _quantile(ratios, 0.9)
    row["alpha_mean"] = math.fsum(alphas) / len(alphas)
    return row


def summarize_sbc(
    unit: Unit, runs: Sequence[dict[str, Any]], wall: float
) -> dict[str, Any]:
    """Return the summary row of an SBC configuration.

    Args:
        unit: The unit.
        runs: Output of :func:`run_sbc_once` per run.
        wall: Wall time of the unit.

    Returns:
        Per-run flag rate with its Wilson interval, the pooled chi-square
        test and the flag.

    References:
        [EQ-SBC-RANK-001], [EQ-INF-CHI2-GOF-001], [REF-TALTS-ETAL-2018].

    """
    bins = len(runs[0]["histogram"])
    pooled = [sum(run["histogram"][b] for run in runs) for b in range(bins)]
    expected = [len(runs) * e for e in runs[0]["expected"]]
    statistic = math.fsum(
        (o - e) ** 2 / e for o, e in zip(pooled, expected, strict=True)
    )
    p_value = ChiSquare(bins - 1).sf(statistic)
    p_values = [run["p_value"] for run in runs]
    flagged_runs = sum(p < SBC_RUN_LEVEL for p in p_values)
    wilson = wilson_score_interval(flagged_runs, len(runs), confidence=0.95)
    ratios = [
        run["mean_ess_ratio"] for run in runs if run["mean_ess_ratio"] is not None
    ]
    return {
        "unit": unit.name,
        "kind": "sbc",
        "role": "calibration"
        if unit.target in SBC_CALIBRATED
        else ("report only" if unit.target == "sbc-rwm-thin1" else "negative control"),
        "runs": len(runs),
        "replicates_per_run": SBC_REPLICATES,
        "draws": SBC_DRAWS,
        "bins": bins,
        "thin": 1 if unit.target == "sbc-rwm-thin1" else SBC_THIN,
        "pooled_histogram": pooled,
        "pooled_expected": expected,
        "pooled_chi_square": statistic,
        "pooled_p_value": p_value,
        "flagged": p_value < SBC_POOLED_LEVEL,
        "run_p_values": p_values,
        "share_runs_p_below_0_05": flagged_runs / len(runs),
        "share_runs_wilson_lower": wilson.lower,
        "share_runs_wilson_upper": wilson.upper,
        "mean_ess_ratio": math.fsum(ratios) / len(ratios) if ratios else None,
        "wall_time_s": wall,
    }


def protocol_fingerprint() -> str:
    """Return a SHA-256 digest of the preregistered numbers.

    Returns:
        Hex digest of the unit table, the targets, starts, truths and
        constants, the chain lengths, warm-up, replicate counts, seed bases
        and block size, the interval multiplier and nominal level, the MLMC
        problem and allocations and the SBC design, all of which are
        literals; no value that a library function computes enters the hash.
        The sampler code is pinned by the git commit.

    References:
        No mathematical equation is evaluated.

    """
    payload = {
        "units": [[u.name, u.kind, u.number, u.target, u.draws] for u in UNITS],
        "bases": PARTITION_BASE,
        "block": BLOCK,
        "replicates": REPLICATES,
        "z_se": Z_SE,
        "nominal": NOMINAL,
        "draw_grid": list(DRAW_GRID),
        "chains": CHAINS,
        "warmup": WARMUP,
        "wrong_rule_sd": WRONG_RULE_SD,
        "gamma": [GAMMA_SHAPE, GAMMA_RATE, GAMMA_WRONG_RATE],
        "gauss1d": [GAUSS1D_MEAN, GAUSS1D_SD],
        "gauss2d": [list(GAUSS2D_MEAN), [list(r) for r in GAUSS2D_COVARIANCE]],
        "targets": [
            [t.name, t.sampler, list(t.truths), [list(s) for s in t.starts]]
            for t in TARGETS
        ],
        "negative": list(NEGATIVE),
        "mlmc": {
            "mu": GBM_MU,
            "sigma": GBM_SIGMA,
            "specs": [[s.name, s.finest, s.base] for s in MLMC],
        },
        "sbc": {
            "configs": list(SBC),
            "calibrated": list(SBC_CALIBRATED),
            "runs": SBC_RUNS,
            "replicates": SBC_REPLICATES,
            "draws": SBC_DRAWS,
            "warmup": SBC_WARMUP,
            "thin": SBC_THIN,
            "observations": SBC_OBSERVATIONS,
            "misspec_noise": SBC_MISSPEC_NOISE,
            "pooled_level": SBC_POOLED_LEVEL,
            "run_level": SBC_RUN_LEVEL,
        },
        "rhat_thresholds": list(RHAT_THRESHOLDS),
        "verdict_rule": "wilson upper limit below nominal is below 0.9545",
    }
    text = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run_suite(
    partition: str,
    scale: float = 1.0,
    only: Sequence[str] | None = None,
    progress: Callable[[str], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run every selected unit.

    Args:
        partition: ``"development"`` or ``"validation"``.
        scale: Factor on the replicate and run counts (1 for the protocol).
        only: Unit names to run; all by default.
        progress: Optional callback receiving one line per finished unit.

    Returns:
        The summary rows and the raw columns keyed by unit name.

    Raises:
        ValueError: If a name in ``only`` is not a unit.

    References:
        [REF-MORRIS-WHITE-CROWTHER-2019, Table 6]. No mathematical equation
        is evaluated.

    """
    unknown = sorted(set(only or ()) - {u.name for u in UNITS})
    if unknown:
        raise ValueError(f"unknown unit(s): {', '.join(unknown)}")
    assert_disjoint_partitions()
    targets = {t.name: t for t in TARGETS}
    specs = {s.name: s for s in MLMC}
    rows: list[dict[str, Any]] = []
    raw: dict[str, Any] = {}
    for unit in UNITS:
        if only and unit.name not in only:
            continue
        start = time.perf_counter()
        if unit.kind == "mcmc":
            count = max(2, round(REPLICATES * scale))
            runs = [
                run_mcmc_replicate(targets[unit.target], unit.draws, seed)
                for seed in seed_block(unit, partition, count)
            ]
            wall = time.perf_counter() - start
            rows.extend(summarize_mcmc(unit, targets[unit.target], runs, wall))
            raw[unit.name] = {
                "coordinates": [
                    {
                        key: [_clean(run[k][key]) for run in runs]
                        for key in ("mean", "mcse", "ess", "rhat")
                    }
                    for k in range(len(targets[unit.target].truths))
                ]
            }
        elif unit.kind == "mlmc":
            count = max(2, round(REPLICATES * scale))
            mruns = [
                run_mlmc_replicate(specs[unit.target], seed)
                for seed in seed_block(unit, partition, count)
            ]
            wall = time.perf_counter() - start
            rows.append(summarize_mlmc(unit, specs[unit.target], mruns, wall))
            raw[unit.name] = {
                key: [_clean(r[key]) for r in mruns]
                for key in ("estimate", "se", "bias_estimate", "alpha", "rmse_estimate")
            }
        else:
            count = max(2, round(SBC_RUNS * scale))
            sruns = [
                run_sbc_once(unit.target, seed, SBC_REPLICATES)
                for seed in seed_block(unit, partition, count)
            ]
            wall = time.perf_counter() - start
            rows.append(summarize_sbc(unit, sruns, wall))
            raw[unit.name] = {"runs": sruns}
        if progress is not None:
            progress(f"{unit.name} {wall:.1f}s")
    return rows, raw


def format_table(rows: Sequence[dict[str, Any]]) -> str:
    """Return a plain-text table of the summary rows.

    Args:
        rows: Output of :func:`run_suite`.

    Returns:
        One line per row.

    References:
        No mathematical equation is evaluated.

    """
    lines = [
        f"{'unit':<24}{'role':<17}{'coord':>6}{'cover':>8}{'wilson 95%':>17}  verdict"
    ]
    for row in rows:
        if row["kind"] == "sbc":
            lines.append(
                f"{row['unit']:<24}{row['role']:<17}{'':>6}"
                f"{row['pooled_p_value']:>8.4f}{'(pooled p)':>17}  "
                f"{'flagged' if row['flagged'] else 'not flagged'}; "
                f"runs p<0.05: {row['share_runs_p_below_0_05']:.2f}"
            )
            continue
        band = (
            f"[{row['coverage_wilson_lower']:.3f}, {row['coverage_wilson_upper']:.3f}]"
        )
        coord = row.get("coordinate", "")
        lines.append(
            f"{row['unit']:<24}{row['role']:<17}{coord!s:>6}"
            f"{row['coverage']:>8.3f}{band:>17}  {row['verdict']}"
            f"  sd/se {row['sd_over_mean_se']:.2f}"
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
    """Run the benchmark from the command line.

    Args:
        argv: Arguments (``sys.argv[1:]`` by default).

    Returns:
        Always ``0``.

    References:
        No mathematical equation is evaluated.

    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--partition", choices=sorted(PARTITION_BASE), default="validation"
    )
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--only", action="append", default=None)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "benchmarks" / "results")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    rows, raw = run_suite(
        args.partition,
        args.scale,
        args.only,
        progress=lambda line: print(line, file=sys.stderr, flush=True),
    )
    print(format_table(rows))
    stamp = {
        "partition": args.partition,
        "scale": args.scale,
        "protocol_sha256": protocol_fingerprint(),
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "total_wall_time_s": time.perf_counter() - started,
        "environment": _environment(),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"mcmc-mlmc-calibration-{args.partition}"
    summary_path = args.out_dir / f"{stem}-summary.json"
    summary_path.write_text(
        json.dumps({**stamp, "rows": rows}, indent=2) + "\n", encoding="utf-8"
    )
    paths = [summary_path]
    if args.partition == "validation":
        replicate_path = args.out_dir / f"{stem}-replicates.json"
        replicate_path.write_text(
            json.dumps({**stamp, "columns_by_unit": raw}) + "\n", encoding="utf-8"
        )
        paths.append(replicate_path)
    print("wrote " + " and ".join(str(p) for p in paths))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
