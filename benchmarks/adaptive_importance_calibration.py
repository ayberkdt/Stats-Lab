"""Calibration of the uncertainty that adaptive importance sampling reports.

The adaptive importance-sampling estimators of ``uncertis.engineering.reliability``
(``cross_entropy_importance_sampling``, ``improved_cross_entropy`` and
``sequential_importance_sampling``) return a failure probability with a
standard error, and the first two also return Kish effective sample sizes and
weight-degeneracy flags. Unit tests check the arithmetic of each estimator.
Nothing measured whether ``estimate +/- 2 SE`` covers the true probability as
often as it claims, whether the reported standard error matches the spread of
the estimates, or whether the effective sample size and the flags warn when
the interval is wrong. This script measures it on limit states whose failure
probability is known in closed form. It is a standalone laboratory script, not
part of the installed package and not a test; the fast regression test
``tests/test_adaptive_importance_calibration.py`` checks the stored result
files, the protocol digest and a few replicates rerun from their seeds.

PREREGISTERED PROTOCOL (numbers fixed before the validation run)
================================================================

Design
------
A *unit* is one combination of estimator, problem and sample size. A
*replicate* of a unit runs the estimator once from one integer seed. The
reported interval is ``estimate +/- 2 SE`` with the ``standard_error`` field of
the estimator; its nominal level is ``0.9545`` (``2 Phi(2) - 1`` to four
digits). Coverage is the share of replicates whose interval contains the exact
failure probability. A replicate whose standard error is not a finite number,
or that raises ``ValueError`` inside the library, counts as a miss and is
counted separately (``nonfinite_se`` and ``failed``); an unconverged run is
kept and counted (``share_unconverged``), never dropped and never rerun. The
Wilson 95 percent interval of the coverage is computed with the function of
the library. The verdict of a row reads ``"below 0.9545"`` when the Wilson
upper limit is below 0.9545 and ``"consistent with >= 0.9545"`` otherwise. No
outcome is stated in advance for the calibration rows; every row is reported,
including the ones where the interval fails. No unit is dropped, rerun or
resized after a result is seen.

Power of the rule. With ``M = 400`` replicates the rule refutes with the exact
binomial probabilities that ``power_of_rule`` computes: 0.0285 when the true
coverage is exactly 0.9545, 0.754 at 0.9245 (three points short), 0.981 at
0.9045 (five points) and above 0.9999 at 0.8545 (ten points). With 23
calibration rows the expected number of refutations by chance alone is
``23 * 0.0285 = 0.66`` and the probability of at least one is about 0.49 (the
rows use disjoint seeds, so they are independent given the true coverages).
A single refuted row therefore does not show a defect.

Problems
--------
All problems are in two-dimensional independent standard-normal space ``u``
(the one-dimensional unit ``fixed-narrow`` excepted), as a limit state
``g(u) <= 0`` of ``reliability.ModelLimitState`` with threshold 0 and
``failure="below"``. The exact value is computed in this file from
``math.erfc`` (not from any ``uncertis`` function).

``tail-b2``, ``tail-b3``, ``tail-b4``, ``tail-b5``
    ``g = beta - (u1 + u2) / sqrt(2)`` with ``beta`` = 2, 3, 4, 5. The
    failure probability is ``Phi(-beta)``: 2.275e-2, 1.350e-3, 3.167e-5 and
    2.867e-7.
``corner``
    ``g = max(2.5 - u1, 3 - u2)``; failure when ``u1 >= 2.5`` and
    ``u2 >= 3``; probability ``Phi(-2.5) Phi(-3)`` (about 8.4e-6). One
    non-smooth design point, a closed form with a product structure.
``twobranch``
    ``g = 3 - |u1|``; failure when ``|u1| >= 3``; probability
    ``2 Phi(-3) = erfc(3 / sqrt 2)`` (about 2.7e-3). Two failure regions on
    opposite sides of the origin.
``fixed-narrow``
    ``P(Z > 4)`` for ``Z ~ N(0, 1)`` (3.167e-5), by ordinary importance
    sampling with the fixed proposal ``N(4, 0.5^2)``.

Estimators (``method``) and options
-----------------------------------
``ce``
    ``cross_entropy_importance_sampling(state, samples_per_level=N,
    seed=seed)``; defaults otherwise (mean-shift proposal, final sample
    ``N``).
``ice``
    ``improved_cross_entropy(state, samples_per_level=N, seed=seed)``;
    defaults otherwise (single Gaussian).
``sis``
    ``sequential_importance_sampling(state, samples_per_level=N,
    seed=seed)``; defaults otherwise.
``ce-unguarded``
    ``cross_entropy_importance_sampling(state, samples_per_level=N,
    adapt_covariance=True, covariance_floor=None, seed=seed)``: the adapted
    covariance without the guard that keeps the weights of finite variance.
``ice-mixture2``
    ``improved_cross_entropy(state, samples_per_level=N, family="mixture",
    components=2, seed=seed)``.
``fixed-narrow``
    ``monte_carlo.estimate_importance_sampling`` of the indicator of
    ``x > 4`` with target ``N(0, 1)`` and proposal ``N(4, 0.5^2)``,
    ``sample_size = N`` (normal interval and weight-only effective size of the
    library). The proposal has a variance below ``1/2``, so the weights have
    infinite variance.

Units (the numbering is the order below, from 0)
------------------------------------------------
Calibration rows (23):

* ``ce-n200-b2`` .. ``ce-n200-b5``, ``ce-n1000-b2`` .. ``ce-n1000-b5``
  (method ``ce``, ``N`` = 200 and 1000 samples per level, problems
  ``tail-b2`` .. ``tail-b5``): 8 units.
* ``ice-n200-b2`` .. ``ice-n1000-b5`` (method ``ice``, same grid): 8 units.
* ``sis-n1000-b2`` .. ``sis-n1000-b5`` (method ``sis``, ``N = 1000``): 4
  units.
* ``ce-n1000-corner``, ``ice-n1000-corner``, ``sis-n1000-corner`` (problem
  ``corner``): 3 units.

Negative controls (4), each built so that the reported uncertainty should be
wrong; a control is *flagged* when its verdict reads ``"below 0.9545"``, and
the report says whether it is, so the power of the rule against that fault is
measured:

* ``nc-ce-unguarded-b4``: method ``ce-unguarded`` on ``tail-b4``, ``N`` =
  1000.
* ``nc-ce-twobranch``: method ``ce`` on ``twobranch``, ``N`` = 1000 (a
  single Gaussian proposal for two regions).
* ``nc-ice-twobranch``: method ``ice`` on ``twobranch``, ``N`` = 1000.
* ``nc-fixed-narrow``: method ``fixed-narrow``, ``N`` = 2000.

Report-only rows (2), not part of the calibration count or the chance
calculation: ``ro-ice-mixture2-twobranch`` (method ``ice-mixture2`` on
``twobranch``, ``N`` = 1000) and ``ro-sis-twobranch`` (method ``sis`` on
``twobranch``, ``N`` = 1000).

``M = 400`` replicates per unit.

Recorded per row
----------------
Coverage with its Wilson interval and verdict; the number of misses on each
side (``miss_estimate_below_truth``: the truth lies above the upper limit;
``miss_estimate_above_truth``); the mean relative error ``estimate / truth -
1`` and that error in units of its own standard error (``empirical SD /
sqrt(M)``) and the median of ``estimate / truth``; the empirical standard
deviation of the estimates, the mean reported standard error, their ratio
``mean_se_over_sd`` (1 is right, below 1 means the standard error is too
small), the ratio ``median_se_over_sd`` of the median reported standard error
to the empirical standard deviation, and the relative standard error of the
empirical standard deviation ``sqrt((kurtosis - 1) / (4 M))`` (a guide: it
assumes a finite fourth moment and is unreliable exactly when the estimator
has heavy tails). The 5th, 50th and 95th percentiles of the Kish effective
sample size of all weights and of the failure weights (where the estimator
reports them); the share of runs that set a weight-degeneracy flag
(``weights_degenerate`` for ``ce``, ``weights_heavy_tailed`` for ``ice``), the
share with ``multiple_failure_regions_suspected`` (``ce``), the share
unconverged, the share that emitted a ``UserWarning`` and the median number of
model evaluations. The split by effective sample size: the coverage among
replicates whose failure-weight effective size (the all-weights size where
there is no failure-weight size) is at least ``ESS_SPLIT = 30`` and among those
below it (the threshold 30 is a convention chosen here, not a library value),
with the counts, so that the report can say whether a low effective sample
size warned of a bad interval.

Seeds
-----
Unit number ``c`` (the order above, from 0) and replicate ``i`` use the integer
seed ``base + c * 10000 + i``. The development partition has ``base =
12000000`` and the validation partition ``base = 16000000``;
``assert_disjoint_partitions`` refuses an overlap. Development seeds are for
checking that the harness runs and for timing; the recorded figures come from
the validation seeds, run once. The protocol digest ``protocol_fingerprint``
hashes literals only (no value computed by a library function).

Order of work. This file is committed before any validation seed is run and is
not edited afterwards; an error found later is recorded in the decision record
as an erratum.

Disclosure. The exit status is always 0: a shortfall is a finding, not a
failure of the script.

Usage (from the repository root; a validation run takes about an hour in one
process and prints one progress line per unit to the error stream; with
``--workers`` the replicates of a unit run in several processes and give
identical records)::

    python benchmarks/adaptive_importance_calibration.py --partition validation
    python benchmarks/adaptive_importance_calibration.py --workers 8
    python benchmarks/adaptive_importance_calibration.py --partition development \
        --scale 0.1 --out-dir <dir>

References:
    [REF-WILSON-1927], [REF-RUBINSTEIN-KROESE-2004],
    [REF-PAPAIOANNOU-GEYER-STRAUB-2019],
    [REF-PAPAIOANNOU-PAPADIMITRIOU-STRAUB-2016],
    [REF-MORRIS-WHITE-CROWTHER-2019, Table 6] (performance measures, as cited
    in ``docs/references.md``; not read for this script).

"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import repeat
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from uncertis.engineering.reliability import (  # noqa: E402
    ModelLimitState,
    cross_entropy_importance_sampling,
    improved_cross_entropy,
    sequential_importance_sampling,
)
from uncertis.stats.distributions import Normal  # noqa: E402
from uncertis.stats.inference import wilson_score_interval  # noqa: E402
from uncertis.uq import QuantityOfInterest  # noqa: E402
from uncertis.uq.modeling import (  # noqa: E402
    JointInput,
    ProbabilisticModel,
    RandomInput,
)
from uncertis.uq.monte_carlo import estimate_importance_sampling  # noqa: E402

#: Replicate seeds of one unit occupy a block of this size.
BLOCK = 10_000
#: First seed of each partition.
PARTITION_BASE = {"development": 12_000_000, "validation": 16_000_000}
#: Replicates of one unit.
REPLICATES = 400
#: Half-width multiplier of the interval and its nominal level.
Z_SE = 2.0
NOMINAL = 0.9545
#: Effective sample size that splits the replicates of a row (a convention).
ESS_SPLIT = 30.0
#: Dimension of the limit states and the ``twobranch`` and ``corner`` constants.
DIMENSION = 2
CORNER = (2.5, 3.0)
TWOBRANCH_LEVEL = 3.0
#: The ``fixed-narrow`` proposal.
FIXED_TARGET_LEVEL = 4.0
FIXED_PROPOSAL_MEAN = 4.0
FIXED_PROPOSAL_SD = 0.5
#: Roles of the units.
CALIBRATION = "calibration"
NEGATIVE = "negative control"
REPORT_ONLY = "report only"

#: Problem name -> (kind, parameter).
PROBLEMS: dict[str, tuple[str, float]] = {
    "tail-b2": ("tail", 2.0),
    "tail-b3": ("tail", 3.0),
    "tail-b4": ("tail", 4.0),
    "tail-b5": ("tail", 5.0),
    "corner": ("corner", 0.0),
    "twobranch": ("twobranch", TWOBRANCH_LEVEL),
    "fixed-tail-b4": ("fixed", FIXED_TARGET_LEVEL),
}
METHODS = (
    "ce",
    "ice",
    "sis",
    "ce-unguarded",
    "ice-mixture2",
    "fixed-narrow",
)


@dataclass(frozen=True)
class Unit:
    """One numbered unit of the protocol.

    Attributes:
        name: Unit name.
        role: ``"calibration"``, ``"negative control"`` or ``"report only"``.
        number: Position in ``UNITS``, used in the seed formula.
        method: One of ``METHODS``.
        problem: Key of ``PROBLEMS``.
        size: Samples per level (or the sample size of ``fixed-narrow``).

    References:
        No mathematical equation is evaluated.

    """

    name: str
    role: str
    number: int
    method: str
    problem: str
    size: int


def _build_units() -> tuple[Unit, ...]:
    """Return the numbered units in protocol order.

    Returns:
        The units.

    References:
        No mathematical equation is evaluated.

    """
    rows: list[tuple[str, str, str, str, int]] = []
    for method in ("ce", "ice"):
        for size in (200, 1000):
            for beta in (2, 3, 4, 5):
                rows.append(
                    (
                        f"{method}-n{size}-b{beta}",
                        CALIBRATION,
                        method,
                        f"tail-b{beta}",
                        size,
                    )
                )
    for beta in (2, 3, 4, 5):
        rows.append((f"sis-n1000-b{beta}", CALIBRATION, "sis", f"tail-b{beta}", 1000))
    for method in ("ce", "ice", "sis"):
        rows.append((f"{method}-n1000-corner", CALIBRATION, method, "corner", 1000))
    rows.append(("nc-ce-unguarded-b4", NEGATIVE, "ce-unguarded", "tail-b4", 1000))
    rows.append(("nc-ce-twobranch", NEGATIVE, "ce", "twobranch", 1000))
    rows.append(("nc-ice-twobranch", NEGATIVE, "ice", "twobranch", 1000))
    rows.append(("nc-fixed-narrow", NEGATIVE, "fixed-narrow", "fixed-tail-b4", 2000))
    rows.append(
        ("ro-ice-mixture2-twobranch", REPORT_ONLY, "ice-mixture2", "twobranch", 1000)
    )
    rows.append(("ro-sis-twobranch", REPORT_ONLY, "sis", "twobranch", 1000))
    return tuple(
        Unit(name, role, number, method, problem, size)
        for number, (name, role, method, problem, size) in enumerate(rows)
    )


UNITS = _build_units()


def seed_block(unit: Unit, partition: str, count: int) -> range:
    """Return the seeds of a unit.

    Args:
        unit: The unit.
        partition: ``"development"`` or ``"validation"``.
        count: Number of replicates.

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
        true_coverage: True coverage of the interval, in ``[0, 1]``.

    Returns:
        ``P(Wilson upper limit < NOMINAL)`` for ``X ~ Binomial(M, p)``.

    References:
        [REF-WILSON-1927]. The binomial law is evaluated by its mass function.

    """
    p = true_coverage
    total = 0.0
    for hits in range(replicates + 1):
        if wilson_score_interval(hits, replicates, confidence=0.95).upper >= NOMINAL:
            continue
        if p <= 0.0:
            total += 1.0 if hits == 0 else 0.0
        elif p >= 1.0:
            total += 1.0 if hits == replicates else 0.0
        else:
            total += math.exp(
                math.lgamma(replicates + 1)
                - math.lgamma(hits + 1)
                - math.lgamma(replicates - hits + 1)
                + hits * math.log(p)
                + (replicates - hits) * math.log1p(-p)
            )
    return total


# ---------------------------------------------------------------------------
# Problems
# ---------------------------------------------------------------------------


def exact_probability(problem: str) -> float:
    """Return the exact failure probability of a problem.

    Args:
        problem: Key of ``PROBLEMS``.

    Returns:
        The closed form, from ``math.erfc``.

    Raises:
        ValueError: If the problem is unknown.

    References:
        Closed forms of the standard normal tail ``Phi(-x) = erfc(x /
        sqrt 2) / 2``; no registry key.

    """
    if problem not in PROBLEMS:
        raise ValueError(f"unknown problem: {problem}")
    kind, parameter = PROBLEMS[problem]
    root2 = math.sqrt(2.0)
    if kind in ("tail", "fixed"):
        return 0.5 * math.erfc(parameter / root2)
    if kind == "corner":
        return (0.5 * math.erfc(CORNER[0] / root2)) * (
            0.5 * math.erfc(CORNER[1] / root2)
        )
    return math.erfc(parameter / root2)


def _limit_function(problem: str) -> Callable[[tuple[float, ...]], float]:
    """Return the limit-state function ``g(u)`` of a problem.

    References:
        [EQ-REL-MLS-001].

    """
    kind, parameter = PROBLEMS[problem]
    root2 = math.sqrt(2.0)
    if kind == "tail":
        return lambda u: parameter - (u[0] + u[1]) / root2
    if kind == "corner":
        return lambda u: max(CORNER[0] - u[0], CORNER[1] - u[1])
    if kind == "twobranch":
        return lambda u: parameter - abs(u[0])
    raise ValueError(f"problem has no limit-state function: {problem}")


def make_limit_state(problem: str) -> ModelLimitState:
    """Return the two-dimensional limit state ``g(u) <= 0`` of a problem.

    Args:
        problem: Key of ``PROBLEMS`` of kind ``tail``, ``corner`` or
            ``twobranch``.

    Returns:
        A limit state on independent standard-normal inputs ``u1`` and
        ``u2``, failing when ``g <= 0``.

    References:
        [EQ-REL-MLS-001].

    """
    function = _limit_function(problem)
    names = tuple(f"u{i + 1}" for i in range(DIMENSION))

    def response(parameters: Mapping[str, float]) -> Mapping[str, float]:
        """Evaluate ``g`` from the named inputs.

        References:
            [EQ-REL-MLS-001].

        """
        return {"y": function(tuple(parameters[name] for name in names))}

    inputs = JointInput.independent(*(RandomInput(n, Normal(0.0, 1.0)) for n in names))
    model = ProbabilisticModel(inputs, response, (QuantityOfInterest("y", "g"),))
    return ModelLimitState(model, "y", 0.0, "below", name=problem)


# ---------------------------------------------------------------------------
# One replicate
# ---------------------------------------------------------------------------

#: Keys of the per-replicate record.
RECORD_KEYS = (
    "estimate",
    "se",
    "ess",
    "failure_ess",
    "degenerate",
    "multiple_regions",
    "converged",
    "warnings",
    "evaluations",
    "failed",
)


def _normal_pdf(x: float, mean: float, sd: float) -> float:
    """Return the normal density.

    References:
        Classical normal density; no registry key.

    """
    z = (x - mean) / sd
    return math.exp(-0.5 * z * z) / (sd * math.sqrt(2.0 * math.pi))


def _fixed_narrow(size: int, seed: int) -> dict[str, Any]:
    """Run the fixed-proposal importance-sampling estimate of ``P(Z > 4)``.

    Args:
        size: Sample size.
        seed: Replicate seed.

    Returns:
        The raw record fields.

    References:
        [EQ-MC-IS-001], [EQ-MC-ESS-001].

    """
    result = estimate_importance_sampling(
        lambda x: 1.0 if x > FIXED_TARGET_LEVEL else 0.0,
        lambda x: _normal_pdf(x, 0.0, 1.0),
        lambda x: _normal_pdf(x, FIXED_PROPOSAL_MEAN, FIXED_PROPOSAL_SD),
        lambda rng: rng.gauss(FIXED_PROPOSAL_MEAN, FIXED_PROPOSAL_SD),
        sample_size=size,
        seed=seed,
    )
    return {
        "estimate": result.estimate.estimate,
        "se": result.estimate.standard_error,
        "ess": result.effective_sample_size,
        "failure_ess": math.nan,
        "degenerate": False,
        "multiple_regions": False,
        "converged": True,
        "evaluations": result.estimate.evaluations,
    }


def _library_run(unit: Unit, seed: int) -> dict[str, Any]:
    """Run one library estimator of a unit.

    Args:
        unit: The unit (method, problem and size).
        seed: Replicate seed.

    Returns:
        The raw record fields.

    Raises:
        ValueError: If the method is unknown (or the library refuses).

    References:
        [EQ-REL-ICE-005], [EQ-REL-SIS-001], [REF-RUBINSTEIN-KROESE-2004].

    """
    state = make_limit_state(unit.problem)
    size = unit.size
    if unit.method in ("ce", "ce-unguarded"):
        if unit.method == "ce":
            ce = cross_entropy_importance_sampling(
                state, samples_per_level=size, seed=seed
            )
        else:
            ce = cross_entropy_importance_sampling(
                state,
                samples_per_level=size,
                adapt_covariance=True,
                covariance_floor=None,
                seed=seed,
            )
        return {
            "estimate": ce.probability,
            "se": ce.standard_error,
            "ess": ce.effective_sample_size,
            "failure_ess": ce.failure_effective_sample_size,
            "degenerate": ce.weights_degenerate,
            "multiple_regions": ce.multiple_failure_regions_suspected,
            "converged": ce.converged,
            "evaluations": ce.evaluations,
        }
    if unit.method in ("ice", "ice-mixture2"):
        if unit.method == "ice":
            ice = improved_cross_entropy(state, samples_per_level=size, seed=seed)
        else:
            ice = improved_cross_entropy(
                state,
                samples_per_level=size,
                family="mixture",
                components=2,
                seed=seed,
            )
        return {
            "estimate": ice.probability,
            "se": ice.standard_error,
            "ess": ice.effective_sample_size,
            "failure_ess": ice.failure_effective_sample_size,
            "degenerate": ice.weights_heavy_tailed,
            "multiple_regions": False,
            "converged": ice.converged,
            "evaluations": ice.evaluations,
        }
    if unit.method == "sis":
        sis = sequential_importance_sampling(state, samples_per_level=size, seed=seed)
        return {
            "estimate": sis.probability,
            "se": sis.standard_error,
            "ess": math.nan,
            "failure_ess": math.nan,
            "degenerate": False,
            "multiple_regions": False,
            "converged": sis.converged,
            "evaluations": sis.evaluations,
        }
    raise ValueError(f"unknown method: {unit.method}")


def run_replicate(unit: Unit, seed: int) -> dict[str, Any]:
    """Run one replicate of a unit and return its record.

    A ``ValueError`` raised inside the library is recorded as ``failed`` with a
    ``nan`` estimate. ``UserWarning`` messages are counted, not printed.

    Args:
        unit: The unit.
        seed: Replicate seed.

    Returns:
        The record with the keys of ``RECORD_KEYS``.

    References:
        [EQ-REL-ICE-005], [EQ-REL-SIS-001], [EQ-MC-IS-001],
        [REF-RUBINSTEIN-KROESE-2004].

    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            if unit.method == "fixed-narrow":
                record = _fixed_narrow(unit.size, seed)
            else:
                record = _library_run(unit, seed)
            record["failed"] = False
        except ValueError:
            record = {
                "estimate": math.nan,
                "se": math.nan,
                "ess": math.nan,
                "failure_ess": math.nan,
                "degenerate": False,
                "multiple_regions": False,
                "converged": False,
                "evaluations": 0,
                "failed": True,
            }
    record["warnings"] = sum(1 for w in caught if issubclass(w.category, UserWarning))
    return record


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------


def _quantile(values: Sequence[float], probability: float) -> float | None:
    """Return the type-7 quantile of values, or ``None`` when there are none.

    References:
        [EQ-STAT-QUANT-001].

    """
    if not values:
        return None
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


def _clean(value: float) -> float | None:
    """Return ``None`` for a non-finite float so the JSON stays valid.

    References:
        No mathematical equation is evaluated.

    """
    return value if math.isfinite(value) else None


def _hit(estimate: float, se: float, truth: float) -> bool:
    """Return whether ``estimate +/- Z_SE se`` covers ``truth``.

    A ``nan`` or infinite estimate or standard error is a miss.

    References:
        [REF-WILSON-1927]. No equation is evaluated.

    """
    return (
        math.isfinite(estimate)
        and math.isfinite(se)
        and abs(estimate - truth) <= Z_SE * se
    )


def summarize_unit(
    unit: Unit, records: Sequence[Mapping[str, Any]], wall: float
) -> dict[str, Any]:
    """Return the summary row of a unit.

    Args:
        unit: The unit.
        records: Output of :func:`run_replicate` per replicate.
        wall: Wall time of the unit in seconds.

    Returns:
        Coverage, verdict, error and ratio columns, effective-sample-size
        quantiles, flag shares and the split by effective sample size, as
        listed in the protocol.

    References:
        [REF-WILSON-1927], [REF-MORRIS-WHITE-CROWTHER-2019, Table 6].

    """
    truth = exact_probability(unit.problem)
    m = len(records)
    estimates = [float(r["estimate"]) for r in records]
    errors = [float(r["se"]) for r in records]
    hits_flags = [_hit(e, s, truth) for e, s in zip(estimates, errors, strict=True)]
    hits = sum(hits_flags)
    wilson = wilson_score_interval(hits, m, confidence=0.95)
    usable = [e for e in estimates if math.isfinite(e)]
    k = len(usable)
    mean_est = math.fsum(usable) / k
    variance = math.fsum((e - mean_est) ** 2 for e in usable) / (k - 1)
    spread = math.sqrt(variance)
    m2 = math.fsum((e - mean_est) ** 2 for e in usable) / k
    m4 = math.fsum((e - mean_est) ** 4 for e in usable) / k
    kurtosis = m4 / (m2 * m2) if m2 > 0.0 else math.nan
    finite_se = [s for s in errors if math.isfinite(s)]
    mean_se = math.fsum(finite_se) / len(finite_se) if finite_se else math.nan
    median_se = _quantile(finite_se, 0.5)
    mean_error = (mean_est - truth) / truth
    ess = [float(r["ess"]) for r in records if math.isfinite(float(r["ess"]))]
    fess = [
        float(r["failure_ess"])
        for r in records
        if math.isfinite(float(r["failure_ess"]))
    ]
    splits: list[tuple[bool, float]] = []
    for r, flag in zip(records, hits_flags, strict=True):
        value = float(r["failure_ess"])
        if not math.isfinite(value):
            value = float(r["ess"])
        if math.isfinite(value):
            splits.append((flag, value))
    high = [flag for flag, value in splits if value >= ESS_SPLIT]
    low = [flag for flag, value in splits if value < ESS_SPLIT]
    row: dict[str, Any] = {
        "unit": unit.name,
        "role": unit.role,
        "method": unit.method,
        "problem": unit.problem,
        "size": unit.size,
        "truth": truth,
        "replicates": m,
        "hits": hits,
        "coverage": hits / m,
        "coverage_wilson_lower": wilson.lower,
        "coverage_wilson_upper": wilson.upper,
        "verdict": _verdict(wilson.upper),
        "flagged_by_coverage": _verdict(wilson.upper).startswith("below"),
        "miss_estimate_below_truth": sum(
            1
            for e, s in zip(estimates, errors, strict=True)
            if math.isfinite(e) and math.isfinite(s) and truth - e > Z_SE * s
        ),
        "miss_estimate_above_truth": sum(
            1
            for e, s in zip(estimates, errors, strict=True)
            if math.isfinite(e) and math.isfinite(s) and e - truth > Z_SE * s
        ),
        "nonfinite_se": sum(1 for s in errors if not math.isfinite(s)),
        "failed": sum(1 for r in records if r["failed"]),
        "mean_relative_error": mean_error,
        "mean_relative_error_in_se_of_mean": (
            mean_error / (spread / truth / math.sqrt(k)) if spread > 0.0 else None
        ),
        "median_estimate_over_truth": (_quantile(usable, 0.5) or 0.0) / truth,
        "empirical_sd": spread,
        "mean_reported_se": mean_se,
        "median_reported_se": median_se,
        "mean_se_over_sd": mean_se / spread if spread > 0.0 else None,
        "median_se_over_sd": (
            median_se / spread if spread > 0.0 and median_se is not None else None
        ),
        "sd_relative_se": (
            math.sqrt((kurtosis - 1.0) / (4.0 * k)) if math.isfinite(kurtosis) else None
        ),
        "ess_q05": _quantile(ess, 0.05),
        "ess_q50": _quantile(ess, 0.5),
        "ess_q95": _quantile(ess, 0.95),
        "failure_ess_q05": _quantile(fess, 0.05),
        "failure_ess_q50": _quantile(fess, 0.5),
        "failure_ess_q95": _quantile(fess, 0.95),
        "share_degenerate_flag": sum(1 for r in records if r["degenerate"]) / m,
        "share_multiple_regions_flag": sum(1 for r in records if r["multiple_regions"])
        / m,
        "share_unconverged": sum(1 for r in records if not r["converged"]) / m,
        "share_warned": sum(1 for r in records if r["warnings"] > 0) / m,
        "evaluations_median": _quantile(
            [float(r["evaluations"]) for r in records if not r["failed"]], 0.5
        ),
        "split_threshold": ESS_SPLIT,
        "split_high_count": len(high),
        "split_high_hits": sum(high),
        "split_low_count": len(low),
        "split_low_hits": sum(low),
        "wall_time_s": wall,
    }
    return row


def protocol_fingerprint() -> str:
    """Return a SHA-256 digest of the preregistered numbers.

    Returns:
        Hex digest of the unit table, the problems and their constants, the
        method list, replicate count, seed bases and block size, the interval
        multiplier, the nominal level and the effective-size threshold, all of
        which are literals; no value that a library function computes enters
        the hash. The estimator code is pinned by the git commit.

    References:
        No mathematical equation is evaluated.

    """
    payload = {
        "units": [
            [u.name, u.role, u.number, u.method, u.problem, u.size] for u in UNITS
        ],
        "bases": PARTITION_BASE,
        "block": BLOCK,
        "replicates": REPLICATES,
        "z_se": Z_SE,
        "nominal": NOMINAL,
        "ess_split": ESS_SPLIT,
        "dimension": DIMENSION,
        "corner": list(CORNER),
        "twobranch_level": TWOBRANCH_LEVEL,
        "fixed": [FIXED_TARGET_LEVEL, FIXED_PROPOSAL_MEAN, FIXED_PROPOSAL_SD],
        "problems": {k: [v[0], v[1]] for k, v in sorted(PROBLEMS.items())},
        "methods": list(METHODS),
        "verdict_rule": "wilson upper limit below nominal is below 0.9545",
    }
    text = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run_suite(
    partition: str,
    scale: float = 1.0,
    only: Sequence[str] | None = None,
    progress: Callable[[str], None] | None = None,
    workers: int = 1,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run every selected unit.

    Args:
        partition: ``"development"`` or ``"validation"``.
        scale: Factor on the replicate count (1 for the protocol).
        only: Unit names to run; all by default.
        progress: Optional callback receiving one line per finished unit.
        workers: Worker processes for the replicates of a unit (1 runs them in
            this process). Every replicate depends only on its seed, so the
            records do not depend on the number of workers; only the wall
            time does.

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
    if workers < 1:
        raise ValueError("workers must be at least 1")
    rows: list[dict[str, Any]] = []
    raw: dict[str, Any] = {}
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    for unit in UNITS:
        if only and unit.name not in only:
            continue
        start = time.perf_counter()
        count = max(2, round(REPLICATES * scale))
        seeds = seed_block(unit, partition, count)
        if pool is None:
            records = [run_replicate(unit, seed) for seed in seeds]
        else:
            records = list(pool.map(run_replicate, repeat(unit), seeds, chunksize=4))
        wall = time.perf_counter() - start
        rows.append(summarize_unit(unit, records, wall))
        raw[unit.name] = {
            key: [
                _clean(r[key]) if isinstance(r[key], float) else r[key] for r in records
            ]
            for key in RECORD_KEYS
        }
        if progress is not None:
            progress(f"{unit.name} {wall:.1f}s")
    if pool is not None:
        pool.shutdown()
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
        f"{'unit':<28}{'role':<17}{'cover':>8}{'wilson 95%':>17}  {'se/sd':>6}  verdict"
    ]
    for row in rows:
        band = (
            f"[{row['coverage_wilson_lower']:.3f}, {row['coverage_wilson_upper']:.3f}]"
        )
        ratio = row["mean_se_over_sd"]
        text = f"{ratio:.2f}" if ratio is not None else "n/a"
        lines.append(
            f"{row['unit']:<28}{row['role']:<17}{row['coverage']:>8.3f}"
            f"{band:>17}  {text:>6}  {row['verdict']}"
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
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument(
        "--partition", choices=sorted(PARTITION_BASE), default="validation"
    )
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--only", action="append", default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "benchmarks" / "results")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    rows, raw = run_suite(
        args.partition,
        args.scale,
        args.only,
        progress=lambda line: print(line, file=sys.stderr, flush=True),
        workers=args.workers,
    )
    print(format_table(rows))
    stamp = {
        "partition": args.partition,
        "scale": args.scale,
        "workers": args.workers,
        "protocol_sha256": protocol_fingerprint(),
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "total_wall_time_s": time.perf_counter() - started,
        "environment": _environment(),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"adaptive-importance-calibration-{args.partition}"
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
