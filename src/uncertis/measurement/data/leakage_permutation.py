"""Permutation test of information shared between training and test folds.

The run-level check of :func:`uncertis.measurement.check_run_leakage`
reports shared identifiers only. A model can also profit from a training
group that is not named in the test set under the same label, or from a
shared condition the identifiers do not record; the symptom is that test
records of groups seen in training are predicted better than test records of
groups never seen. This module tests that symptom.

Each test group is reduced to the mean prediction error of its test records
(the unit of the permutation is the group, so the correlation of records
within a group is kept). Groups with at least one record in the training
folds are the within-group (seen) side and the others the across-group
(unseen) side. The statistic is the mean of the seen group errors minus the
mean of the unseen group errors; leakage makes it negative. Under the null
hypothesis that the group errors are exchangeable with respect to the seen
or unseen label, every assignment of the label to the groups is equally
likely, so the permutation distribution is exact [EQ-MEAS-INT-063]. The
p-value is the exact tail over all assignments when they can be enumerated
and a seeded sample otherwise [EQ-MEAS-INT-064].

The test says nothing about the cause: exchangeability can fail without
leakage when seen and unseen groups differ in difficulty, and a large
p-value does not prove that the folds are independent.

Experimental (unreleased; ADR-0241).

References:
    [EQ-MEAS-INT-063], [EQ-MEAS-INT-064]; the identifier check is
    [EQ-MEAS-QC-016].

"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import combinations

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core._checks import (
    integer_seed,
    known_labels,
    positive_int,
    seeded_generator,
)

__all__ = ["LeakagePermutationResult", "leakage_permutation_test"]

_REL_TOL = 1e-12


@dataclass(frozen=True)
class LeakagePermutationResult:
    """Result of the permutation test for leakage between folds.

    Attributes:
        statistic: Mean error of seen groups minus mean error of unseen
            groups; negative values point to leakage.
        p_value: One-sided p-value ``P(T_perm <= T_obs)``.
        exact: Whether all label assignments were enumerated.
        n_permutations: Number of assignments used (all of them when exact,
            the sampled number otherwise).
        n_seen_groups: Test groups that also occur in training.
        n_unseen_groups: Test groups that do not.
        mean_error_seen: Mean of the seen group errors.
        mean_error_unseen: Mean of the unseen group errors.

    References:
        [EQ-MEAS-INT-064]. No mathematical equation is evaluated.

    """

    statistic: float
    p_value: float
    exact: bool
    n_permutations: int
    n_seen_groups: int
    n_unseen_groups: int
    mean_error_seen: float
    mean_error_unseen: float


@_equation("EQ-MEAS-INT-063")
def _group_means(
    errors: Sequence[float], groups: Sequence[object]
) -> tuple[list[object], list[float]]:
    """Return the groups in order of appearance and their mean errors.

    Args:
        errors: Prediction errors of the test records.
        groups: Group identifier of each record.

    Returns:
        ``(labels, means)``.

    Raises:
        ValueError: If the lengths differ, there are no records or an error
            is not finite.

    References:
        [EQ-MEAS-INT-063].

    """
    if len(errors) != len(groups):
        raise ValueError("errors and groups must have the same length")
    if not errors:
        raise ValueError("at least one test record is required")
    sums: dict[object, list[float]] = {}
    for err, grp in zip(errors, groups, strict=True):
        value = float(err)
        if not math.isfinite(value):
            raise ValueError("errors must be finite")
        sums.setdefault(grp, []).append(value)
    labels = list(sums)
    return labels, [math.fsum(sums[g]) / len(sums[g]) for g in labels]


@_equation("EQ-MEAS-INT-063")
@_equation("EQ-MEAS-INT-064")
@_scientific_method(
    "uncertis.leakage_permutation_test",
    operation="measurement.validation.group_leakage_test",
)
def leakage_permutation_test(
    errors: Sequence[float],
    groups: Sequence[object],
    train_groups: Iterable[object],
    *,
    max_exact: int = 200_000,
    n_permutations: int = 10_000,
    seed: int = 0,
) -> LeakagePermutationResult:
    """Test whether groups seen in training are predicted better.

    Args:
        errors: Prediction errors of the test records (absolute or squared
            errors; smaller is better).
        groups: Group identifier (run, batch, specimen) of each test record.
        train_groups: Group identifiers that occur in the training folds.
        max_exact: Largest number of label assignments enumerated; above it
            ``n_permutations`` assignments are sampled.
        n_permutations: Number of sampled assignments when not exact.
        seed: Seed of the sampler.

    Returns:
        The statistic, the one-sided p-value and the group counts. The exact
        p-value is the share of the ``C(G, k)`` assignments whose statistic
        is at most the observed one; the sampled one is
        ``(1 + count) / (B + 1)``.

    Raises:
        ValueError: If the inputs are inconsistent, or all or none of the
            test groups are seen in training (no contrast exists), or the
            sampler settings are not positive.

    Equation:
        [EQ-MEAS-INT-063], [EQ-MEAS-INT-064].

    References:
        [EQ-MEAS-INT-063], [EQ-MEAS-INT-064] (derived here).

    """
    integer_seed(seed)
    positive_int(max_exact, "max_exact")
    positive_int(n_permutations, "n_permutations")
    known_labels(groups, "groups")
    labels, means = _group_means(errors, groups)
    trained = set(train_groups)
    known_labels(trained, "train_groups")
    seen = [i for i, g in enumerate(labels) if g in trained]
    n_g, k = len(labels), len(seen)
    if k == 0 or k == n_g:
        raise ValueError("test groups must include both seen and unseen groups")
    total = math.fsum(means)
    s_obs = math.fsum(means[i] for i in seen)
    scale = math.fsum(abs(m) for m in means)
    tol = _REL_TOL * scale
    mean_seen = s_obs / k
    mean_unseen = (total - s_obs) / (n_g - k)
    n_all = math.comb(n_g, k)
    if n_all <= max_exact:
        count = sum(
            1
            for idx in combinations(range(n_g), k)
            if math.fsum(means[i] for i in idx) <= s_obs + tol
        )
        p_value = count / n_all
        used, exact = n_all, True
    else:
        rng = seeded_generator(seed)
        count = 0
        for _ in range(n_permutations):
            idx = rng.sample(range(n_g), k)
            if math.fsum(means[i] for i in idx) <= s_obs + tol:
                count += 1
        p_value = (1 + count) / (n_permutations + 1)
        used, exact = n_permutations, False
    return LeakagePermutationResult(
        statistic=mean_seen - mean_unseen,
        p_value=p_value,
        exact=exact,
        n_permutations=used,
        n_seen_groups=k,
        n_unseen_groups=n_g - k,
        mean_error_seen=mean_seen,
        mean_error_unseen=mean_unseen,
    )
