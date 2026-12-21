"""Partially balanced incomplete blocks and inter-block recovery.

Two groups of standard-library tools extend the balanced incomplete block
designs of :mod:`uncertis.measurement.design.blocking.incomplete_blocks`:

* group divisible partially balanced incomplete block designs with two
  associate classes: ``v = m n`` treatments in ``m`` groups of ``n``, two
  treatments of the same group concurring in ``lambda_1`` blocks and two
  treatments of different groups in ``lambda_2`` blocks. The defining
  conditions are verified by counting concurrences [EQ-MEAS-DOE-070]; the
  information matrix has two nonzero eigenvalues, hence two efficiency
  factors, one for contrasts within groups and one for contrasts between
  groups [EQ-MEAS-DOE-071]; two constructions are provided, a transversal
  design from lines of a finite plane of prime order and the cyclic
  development of base blocks, both verified by the counting check
  [EQ-MEAS-DOE-072];
* the analysis of any incomplete block design, with blocks of unequal size
  and treatments of unequal replication allowed: the intra-block estimate
  from the reduced normal equations [EQ-MEAS-DOE-073], and the combined
  estimate that recovers inter-block information with random block effects
  [EQ-MEAS-DOE-074], whose block variance ratio is estimated by restricted
  maximum likelihood [EQ-MEAS-DOE-075]; a seeded study compares the variances
  of the two estimators [EQ-MEAS-DOE-076].

Assumptions:
    Treatment and block effects are additive, errors are independent with a
    common variance, and in the combined analysis the block effects are
    independent normal with a common variance. The standard errors of the
    combined estimate are conditional on the estimated block variance ratio
    and do not account for its uncertainty.

Common pitfalls:
    - With two associate classes the two efficiency factors differ; the
      single factor ``lambda v / (r k)`` of a balanced design does not
      apply, and the larger variance of the contrasts between the classes
      with the smaller eigenvalue is the one that matters.
    - The block variance is estimable only from the inter-block stratum,
      which has ``b - v`` degrees of freedom for a connected design of
      ``b`` blocks and ``v`` treatments; with ``b <= v`` the ratio must be
      supplied.
    - The REML objective can be flat or multimodal in the ratio; the search
      scans a grid before refining, and a boundary estimate of zero reduces
      the combined estimate to the pooled analysis of blocks as fixed
      effects of a model without block variance.

References:
    [REF-MONTGOMERY-2017], [REF-PATTERSON-THOMPSON-1971],
    [REF-BATES-ETAL-2015], [EQ-MEAS-DOE-070], [EQ-MEAS-DOE-071],
    [EQ-MEAS-DOE-072], [EQ-MEAS-DOE-073], [EQ-MEAS-DOE-074],
    [EQ-MEAS-DOE-075], [EQ-MEAS-DOE-076].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import RandomStream, require_finite_real, resolve_stream
from uncertis.measurement.design.blocking._shared import is_prime as _is_prime
from uncertis.numerics.linalg import inverse_spd, log_det_spd, numerical_rank, solve_spd
from uncertis.stats.inference import f_sf

__all__ = [
    "CombinedIncompleteBlockFit",
    "GroupDivisibleCheck",
    "GroupDivisibleDesign",
    "GroupDivisibleEfficiency",
    "GroupDivisibleParameters",
    "IncompleteBlockStudy",
    "IntrablockFit",
    "analyze_ibd_combined",
    "analyze_ibd_intrablock",
    "check_group_divisible",
    "cyclic_group_divisible",
    "ibd_concurrence_matrix",
    "ibd_information_matrix",
    "ibd_recovery_study",
    "ibd_reml_objective",
    "transversal_group_divisible",
]

# A refined ratio below this value is a boundary estimate and is set to zero.
_ZERO_RATIO = 1e-8

_GRID = (
    0.0,
    *(10.0 ** (-3.0 + 0.5 * i) for i in range(13)),
    1.0e4,
    1.0e5,
    1.0e6,
)

# ======================================================================
# Incidence helpers
# ======================================================================


@_equation("EQ-MEAS-DOE-070")
def _incidence(
    blocks: Sequence[Sequence[Hashable]],
    treatments: Sequence[Hashable] | None = None,
) -> tuple[tuple[Hashable, ...], list[list[int]]]:
    """Index the treatments of the blocks.

    Args:
        blocks: Treatment labels of each block.
        treatments: Optional fixed order of the treatment labels; by
            default the order of first appearance.

    Returns:
        The treatment labels and, for each block, the treatment indices.

    Raises:
        ValueError: If there are no blocks, a block is empty, a treatment
            repeats within a block, or a label is missing from
            ``treatments``.

    References:
        [EQ-MEAS-DOE-070]. No mathematical equation is evaluated.

    """
    rows = [tuple(block) for block in blocks]
    if not rows or any(len(block) == 0 for block in rows):
        raise ValueError("every block must contain at least one treatment")
    for block in rows:
        if len(set(block)) != len(block):
            raise ValueError("a treatment appears twice in one block")
    if treatments is None:
        order: list[Hashable] = []
        seen: set[Hashable] = set()
        for block in rows:
            for t in block:
                if t not in seen:
                    seen.add(t)
                    order.append(t)
    else:
        order = list(treatments)
        if len(set(order)) != len(order):
            raise ValueError("treatment labels must be distinct")
    index = {t: i for i, t in enumerate(order)}
    try:
        idx = [[index[t] for t in block] for block in rows]
    except KeyError as exc:
        raise ValueError(
            f"treatment {exc.args[0]!r} is not in the treatment list"
        ) from exc
    return tuple(order), idx


@_equation("EQ-MEAS-DOE-070")
@_scientific_method(
    "uncertis.ibd_concurrence_matrix",
    operation="measurement.design.incomplete_block_concurrence",
)
def ibd_concurrence_matrix(
    blocks: Sequence[Sequence[Hashable]],
    treatments: Sequence[Hashable] | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Return the concurrence matrix ``N N'`` of an incomplete block design.

    The entry ``(i, j)`` counts the blocks containing both treatments, and
    the diagonal entry is the replication ``r_i`` [EQ-MEAS-DOE-070].

    Args:
        blocks: Treatment labels of each block.
        treatments: Optional treatment order (default: first appearance).

    Returns:
        The symmetric integer matrix of concurrences.

    Raises:
        ValueError: On an empty block, a repeated treatment in a block or an
            unknown label.

    References:
        [EQ-MEAS-DOE-070].

    """
    order, idx = _incidence(blocks, treatments)
    v = len(order)
    counts = [[0] * v for _ in range(v)]
    for block in idx:
        for a in block:
            for b in block:
                counts[a][b] += 1
    return tuple(tuple(row) for row in counts)


@_equation("EQ-MEAS-DOE-070")
@_source("REF-MONTGOMERY-2017", where=None, relation="background")
@_scientific_method(
    "uncertis.ibd_information_matrix",
    operation="measurement.design.incomplete_block_information",
)
def ibd_information_matrix(
    blocks: Sequence[Sequence[Hashable]],
    treatments: Sequence[Hashable] | None = None,
) -> tuple[tuple[float, ...], ...]:
    """Return the intra-block information matrix ``C = R - N K^-1 N'``.

    ``R`` holds the replications and ``K`` the block sizes; the row sums of
    ``C`` vanish, and ``C / sigma^2`` is the information about the
    treatment effects after eliminating the blocks [EQ-MEAS-DOE-070].

    Args:
        blocks: Treatment labels of each block.
        treatments: Optional treatment order (default: first appearance).

    Returns:
        The symmetric ``v x v`` matrix.

    Raises:
        ValueError: On an empty block, a repeated treatment in a block or an
            unknown label.

    References:
        [EQ-MEAS-DOE-070], [REF-MONTGOMERY-2017].

    """
    order, idx = _incidence(blocks, treatments)
    v = len(order)
    c = [[0.0] * v for _ in range(v)]
    for block in idx:
        k = len(block)
        for a in block:
            c[a][a] += 1.0
            for b in block:
                c[a][b] -= 1.0 / k
    return tuple(tuple(row) for row in c)


# ======================================================================
# Group divisible designs
# ======================================================================


@dataclass(frozen=True, slots=True)
class GroupDivisibleParameters:
    """Parameters of a group divisible design with two associate classes.

    Attributes:
        v: Number of treatments, ``m n``.
        b: Number of blocks.
        r: Replication of every treatment.
        k: Block size.
        m: Number of groups.
        n: Treatments per group.
        lambda1: Concurrence of two treatments of the same group (first
            associates).
        lambda2: Concurrence of two treatments of different groups (second
            associates).

    References:
        [EQ-MEAS-DOE-070].

    """

    v: int
    b: int
    r: int
    k: int
    m: int
    n: int
    lambda1: int
    lambda2: int


@dataclass(frozen=True, slots=True)
class GroupDivisibleCheck:
    """Result of the counting check of a group divisible design.

    Attributes:
        is_group_divisible: Whether every condition holds.
        parameters: The parameters, or ``None`` when a condition fails.
        violations: One message per failed condition.

    References:
        [EQ-MEAS-DOE-070].

    """

    is_group_divisible: bool
    parameters: GroupDivisibleParameters | None
    violations: tuple[str, ...]


@_equation("EQ-MEAS-DOE-070")
@_scientific_method(
    "uncertis.check_group_divisible",
    operation="measurement.design.group_divisible_check",
)
def check_group_divisible(
    blocks: Sequence[Sequence[int]], groups: Sequence[int]
) -> GroupDivisibleCheck:
    """Check by counting that blocks form a group divisible design.

    The treatments are ``0 .. v - 1`` and ``groups[i]`` is the group of
    treatment ``i``. The design is group divisible when the groups have the
    same size ``n >= 2``, there are ``m >= 2`` of them, every block has the
    same size ``k`` without repeated treatments, every treatment is
    replicated ``r`` times, every pair of treatments of one group concurs in
    the same number ``lambda_1`` of blocks and every pair from different
    groups in the same number ``lambda_2`` [EQ-MEAS-DOE-070]. With
    ``lambda_1 = lambda_2`` the design is balanced.

    Args:
        blocks: Treatments of each block.
        groups: Group label of each treatment.

    Returns:
        The check with the parameters when every condition holds.

    References:
        [EQ-MEAS-DOE-070].

    """
    violations: list[str] = []
    v = len(groups)
    rows = [tuple(block) for block in blocks]
    if v < 4 or not rows:
        return GroupDivisibleCheck(
            False, None, ("need at least 4 treatments and 1 block",)
        )
    labels = sorted(set(groups))
    sizes = {g: sum(1 for x in groups if x == g) for g in labels}
    m, n = len(labels), sizes[labels[0]]
    if m < 2 or n < 2 or any(s != n for s in sizes.values()):
        violations.append("groups must be at least two, of one size of at least two")
    if any(not 0 <= t < v for block in rows for t in block):
        violations.append("treatments must be integers 0 .. v - 1")
        return GroupDivisibleCheck(False, None, tuple(violations))
    if any(len(set(block)) != len(block) for block in rows):
        violations.append("a treatment appears twice in one block")
    k = len(rows[0])
    if any(len(block) != k for block in rows):
        violations.append("blocks must have one size")
    if violations:
        return GroupDivisibleCheck(False, None, tuple(violations))
    counts = [[0] * v for _ in range(v)]
    for block in rows:
        for a in block:
            for c in block:
                counts[a][c] += 1
    reps = {counts[i][i] for i in range(v)}
    if len(reps) != 1:
        violations.append(f"replications differ: {sorted(reps)}")
    first: set[int] = set()
    second: set[int] = set()
    for i, j in itertools.combinations(range(v), 2):
        (first if groups[i] == groups[j] else second).add(counts[i][j])
    if len(first) != 1:
        violations.append(f"concurrences within groups differ: {sorted(first)}")
    if len(second) != 1:
        violations.append(f"concurrences between groups differ: {sorted(second)}")
    if violations:
        return GroupDivisibleCheck(False, None, tuple(violations))
    r = reps.pop()
    params = GroupDivisibleParameters(
        v, len(rows), r, k, m, n, first.pop(), second.pop()
    )
    return GroupDivisibleCheck(True, params, ())


@dataclass(frozen=True, slots=True)
class GroupDivisibleEfficiency:
    """The two efficiency factors of a group divisible design.

    Each factor is an eigenvalue of the information matrix divided by the
    replication ``r``, the ratio of the variance of a contrast in a complete
    block design with the same replication to its variance here.

    Attributes:
        within_group: Factor of the contrasts between treatments of one
            group, multiplicity ``m (n - 1)``.
        between_groups: Factor of the contrasts between group means,
            multiplicity ``m - 1``.
        average: Harmonic mean of the factors over all ``v - 1`` contrasts;
            zero when a factor is zero.
        within_multiplicity: ``m (n - 1)``.
        between_multiplicity: ``m - 1``.

    References:
        [EQ-MEAS-DOE-071].

    """

    within_group: float
    between_groups: float
    average: float
    within_multiplicity: int
    between_multiplicity: int


@dataclass(frozen=True, slots=True)
class GroupDivisibleDesign:
    """A group divisible partially balanced incomplete block design.

    Args:
        v: Number of treatments.
        groups: Group label of each treatment ``0 .. v - 1``.
        blocks: Blocks as sorted tuples of treatment indices.
        name: Short description of the construction.

    Raises:
        ValueError: If the counting check of
            :func:`check_group_divisible` fails.

    References:
        [EQ-MEAS-DOE-070].

    """

    v: int
    groups: tuple[int, ...]
    blocks: tuple[tuple[int, ...], ...]
    name: str = ""

    @_equation("EQ-MEAS-DOE-070")
    def __post_init__(self) -> None:
        """Validate and normalise the design.

        Raises:
            ValueError: If a condition of :func:`check_group_divisible`
                fails or ``groups`` does not have ``v`` entries.

        References:
            [EQ-MEAS-DOE-070]. No mathematical equation is evaluated.

        """
        groups = tuple(self.groups)
        blocks = tuple(tuple(sorted(b)) for b in self.blocks)
        if len(groups) != self.v:
            raise ValueError("groups must have one entry per treatment")
        found = check_group_divisible(blocks, groups)
        if not found.is_group_divisible:
            raise ValueError("not group divisible: " + "; ".join(found.violations))
        object.__setattr__(self, "groups", groups)
        object.__setattr__(self, "blocks", blocks)

    @property
    @_equation("EQ-MEAS-DOE-070")
    def parameters(self) -> GroupDivisibleParameters:
        """Return ``(v, b, r, k, m, n, lambda_1, lambda_2)``.

        Returns:
            The parameters found by counting.

        References:
            [EQ-MEAS-DOE-070]. No mathematical equation is evaluated.

        """
        found = check_group_divisible(self.blocks, self.groups).parameters
        if found is None:  # pragma: no cover - validated at construction
            raise ValueError("design is not group divisible")
        return found

    @property
    @_equation("EQ-MEAS-DOE-071")
    def is_balanced(self) -> bool:
        """Return whether ``lambda_1 = lambda_2`` (a balanced design).

        Returns:
            ``True`` when the two concurrences are equal.

        References:
            [EQ-MEAS-DOE-071]. No mathematical equation is evaluated.

        """
        p = self.parameters
        return p.lambda1 == p.lambda2

    @property
    @_equation("EQ-MEAS-DOE-070")
    def concurrence_matrix(self) -> tuple[tuple[int, ...], ...]:
        """Return the concurrence matrix ``N N'``.

        Returns:
            The ``v x v`` matrix of concurrences.

        References:
            [EQ-MEAS-DOE-070].

        """
        return ibd_concurrence_matrix(self.blocks, range(self.v))

    @property
    @_equation("EQ-MEAS-DOE-070")
    def information_matrix(self) -> tuple[tuple[float, ...], ...]:
        """Return the information matrix ``C = r I - N N' / k``.

        Returns:
            The ``v x v`` matrix.

        References:
            [EQ-MEAS-DOE-070].

        """
        return ibd_information_matrix(self.blocks, range(self.v))

    @property
    @_equation("EQ-MEAS-DOE-071")
    def efficiency(self) -> GroupDivisibleEfficiency:
        """Return the two efficiency factors and their harmonic mean.

        The nonzero eigenvalues of the information matrix are
        ``r - (r - lambda_1) / k`` on contrasts within groups and
        ``r - (r + (n - 1) lambda_1 - n lambda_2) / k`` on contrasts between
        groups; dividing by ``r`` gives the factors [EQ-MEAS-DOE-071].

        Returns:
            The factors, multiplicities and the harmonic mean.

        References:
            [EQ-MEAS-DOE-071].

        """
        p = self.parameters
        within = (p.r - (p.r - p.lambda1) / p.k) / p.r
        between = (p.r - (p.r + (p.n - 1) * p.lambda1 - p.n * p.lambda2) / p.k) / p.r
        mw, mb = p.m * (p.n - 1), p.m - 1
        if within > 1e-12 and between > 1e-12:
            average = (p.v - 1) / (mw / within + mb / between)
        else:
            average = 0.0
        return GroupDivisibleEfficiency(within, between, average, mw, mb)


@_equation("EQ-MEAS-DOE-072")
@_scientific_method(
    "uncertis.transversal_group_divisible",
    operation="measurement.design.group_divisible_construction",
)
def transversal_group_divisible(n: int, m: int) -> GroupDivisibleDesign:
    """Build the transversal group divisible design of a prime order.

    The treatments are the pairs ``(g, x)`` with ``g`` in ``0 .. m - 1`` and
    ``x`` in ``Z_n``, numbered ``g n + x``. For every ``(a, c)`` in
    ``Z_n^2`` the block is ``{(g, a + g c mod n)}``: the points of the
    "line" with intercept ``a`` and slope ``c`` on the first ``m`` vertical
    classes of the affine plane of order ``n``. Two treatments of one group
    never share a block and two of different groups share exactly one, so
    the design has ``b = n^2``, ``r = n``, ``k = m``, ``lambda_1 = 0`` and
    ``lambda_2 = 1`` [EQ-MEAS-DOE-072].

    Args:
        n: Prime group size.
        m: Number of groups, ``2 <= m <= n``.

    Returns:
        The verified design.

    Raises:
        ValueError: If ``n`` is not prime or ``m`` is outside ``[2, n]``.

    References:
        [EQ-MEAS-DOE-072].

    """
    if isinstance(n, bool) or not isinstance(n, int) or not _is_prime(n):
        raise ValueError("n must be a prime")
    if isinstance(m, bool) or not isinstance(m, int) or not 2 <= m <= n:
        raise ValueError("m must satisfy 2 <= m <= n")
    blocks = tuple(
        tuple(g * n + (a + g * c) % n for g in range(m))
        for a in range(n)
        for c in range(n)
    )
    groups = tuple(i // n for i in range(m * n))
    return GroupDivisibleDesign(m * n, groups, blocks, f"transversal n={n} m={m}")


@_equation("EQ-MEAS-DOE-072")
@_scientific_method(
    "uncertis.cyclic_group_divisible",
    operation="measurement.design.group_divisible_construction",
)
def cyclic_group_divisible(
    m: int, n: int, base_blocks: Sequence[Sequence[int]]
) -> GroupDivisibleDesign:
    """Develop base blocks cyclically into a group divisible design.

    The treatments are ``Z_v`` with ``v = m n`` and treatment ``i`` is in
    group ``i mod m``. Each base block ``B`` is developed into the ``v``
    blocks ``B + s mod v``. A pair of treatments with difference ``d`` then
    concurs as often as ``d`` occurs among the differences of the base
    blocks, so the result is group divisible exactly when the occurrences
    are constant over ``d`` divisible by ``m`` (but not zero) and constant
    over the other nonzero ``d``; the counting check decides
    [EQ-MEAS-DOE-072].

    Args:
        m: Number of groups.
        n: Treatments per group.
        base_blocks: Base blocks of distinct residues modulo ``m n``.

    Returns:
        The verified design with ``v`` blocks per base block.

    Raises:
        ValueError: If a base block repeats a residue or the developed
            blocks are not a group divisible design.

    References:
        [EQ-MEAS-DOE-072].

    """
    v = m * n
    if v < 4:
        raise ValueError("need at least 4 treatments")
    blocks: list[tuple[int, ...]] = []
    for base in base_blocks:
        residues = [x % v for x in base]
        if len(set(residues)) != len(residues):
            raise ValueError("a base block repeats a residue")
        blocks.extend(tuple(sorted((x + s) % v for x in residues)) for s in range(v))
    groups = tuple(i % m for i in range(v))
    return GroupDivisibleDesign(v, groups, tuple(blocks), f"cyclic m={m} n={n}")


# ======================================================================
# Intra-block analysis of an arbitrary incomplete block design
# ======================================================================


@dataclass(frozen=True, slots=True)
class IntrablockFit:
    """Intra-block analysis of an incomplete block design.

    Attributes:
        treatments: Treatment labels in the order of the matrices.
        block_sizes: Size of each block.
        replications: Replication of each treatment.
        grand_mean: Mean of all responses.
        adjusted_totals: ``Q = T - N K^-1 B``.
        information: ``C = R - N K^-1 N'``.
        covariance_factor: ``C^+``; ``Var(tau_hat) = sigma^2 C^+``.
        effects: Treatment effects ``tau_hat = C^+ Q`` summing to zero.
        ss_total: Total sum of squares about the grand mean.
        ss_blocks: Block sum of squares, unadjusted.
        ss_treatments: Treatment sum of squares adjusted for blocks.
        ss_error: Residual sum of squares.
        df_blocks: ``b - 1``.
        df_treatments: ``v - 1``.
        df_error: ``N - b - v + 1``.
        ms_error: Residual mean square.
        f_treatments: F ratio of the adjusted treatment mean square.
        p_value: Upper-tail probability of ``f_treatments``.

    References:
        [EQ-MEAS-DOE-073].

    """

    treatments: tuple[Hashable, ...]
    block_sizes: tuple[int, ...]
    replications: tuple[int, ...]
    grand_mean: float
    adjusted_totals: tuple[float, ...]
    information: tuple[tuple[float, ...], ...]
    covariance_factor: tuple[tuple[float, ...], ...]
    effects: tuple[float, ...]
    ss_total: float
    ss_blocks: float
    ss_treatments: float
    ss_error: float
    df_blocks: int
    df_treatments: int
    df_error: int
    ms_error: float
    f_treatments: float
    p_value: float

    @_equation("EQ-MEAS-DOE-073")
    def variance_factor(self, first: Hashable, second: Hashable) -> float:
        """Return ``(e_i - e_j)' C^+ (e_i - e_j)`` for two treatments.

        Args:
            first: Treatment label.
            second: Treatment label.

        Returns:
            The variance of ``tau_i - tau_j`` divided by ``sigma^2``.

        References:
            [EQ-MEAS-DOE-073].

        """
        i, j = self.treatments.index(first), self.treatments.index(second)
        cp = self.covariance_factor
        return cp[i][i] + cp[j][j] - 2.0 * cp[i][j]

    @_equation("EQ-MEAS-DOE-073")
    def se_difference(self, first: Hashable, second: Hashable) -> float:
        """Return the standard error of ``tau_i - tau_j``.

        Args:
            first: Treatment label.
            second: Treatment label.

        Returns:
            ``sqrt(ms_error * variance_factor)``.

        References:
            [EQ-MEAS-DOE-073].

        """
        return math.sqrt(self.ms_error * self.variance_factor(first, second))


@_equation("EQ-MEAS-DOE-073")
def _checked_response(
    idx: Sequence[Sequence[int]], response: Sequence[Sequence[float]]
) -> list[list[float]]:
    """Validate and copy a ragged response array.

    Args:
        idx: Treatment indices of each block.
        response: Responses aligned with the blocks.

    Returns:
        The finite responses as floats.

    Raises:
        ValueError: If the shapes differ or a response is not finite.

    References:
        [EQ-MEAS-DOE-073]. No mathematical equation is evaluated.

    """
    if len(response) != len(idx) or any(
        len(y) != len(b) for y, b in zip(response, idx, strict=True)
    ):
        raise ValueError("response must have the same shape as the blocks")
    return [[require_finite_real(v, name="response") for v in row] for row in response]


@_equation("EQ-MEAS-DOE-073")
def _connected(idx: Sequence[Sequence[int]], v: int) -> bool:
    """Return whether the blocks connect all treatments.

    Args:
        idx: Treatment indices of each block.
        v: Number of treatments.

    Returns:
        ``True`` when the treatment-block graph is connected.

    References:
        [EQ-MEAS-DOE-073]. No mathematical equation is evaluated.

    """
    parent = list(range(v))

    def find(x: int) -> int:
        """Return the representative of ``x`` with path halving.

        Args:
            x: Treatment index.

        Returns:
            The root of its component.

        References:
            [EQ-MEAS-DOE-073]. No mathematical equation is evaluated.

        """
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for block in idx:
        root = find(block[0])
        for t in block[1:]:
            parent[find(t)] = root
    return len({find(t) for t in range(v)}) == 1


@_equation("EQ-MEAS-DOE-073")
def _pseudo_inverse_information(
    c: Sequence[Sequence[float]],
) -> list[list[float]]:
    """Return ``C^+`` of a connected design from ``(C + J / v)^-1 - J / v``.

    Args:
        c: Information matrix with zero row sums and rank ``v - 1``.

    Returns:
        The Moore-Penrose inverse.

    References:
        [EQ-MEAS-DOE-073].

    """
    v = len(c)
    shifted = [[c[i][j] + 1.0 / v for j in range(v)] for i in range(v)]
    inv = inverse_spd(tuple(tuple(r) for r in shifted))
    return [[inv[i][j] - 1.0 / v for j in range(v)] for i in range(v)]


@_equation("EQ-MEAS-DOE-073")
@_source("REF-MONTGOMERY-2017", where=None, relation="background")
@_scientific_method(
    "uncertis.analyze_ibd_intrablock",
    operation="measurement.design.incomplete_block_analysis",
)
def analyze_ibd_intrablock(
    blocks: Sequence[Sequence[Hashable]],
    response: Sequence[Sequence[float]],
    treatments: Sequence[Hashable] | None = None,
) -> IntrablockFit:
    """Analyse an incomplete block design by the intra-block method.

    With treatment totals ``T``, block totals ``B``, incidence ``N`` and
    block sizes ``K``, the adjusted totals are ``Q = T - N K^-1 B`` and the
    reduced normal equations ``C tau = Q`` with ``C = R - N K^-1 N'`` are
    solved on the contrasts by ``tau_hat = C^+ Q``. Then
    ``SS_Trt = Q' tau_hat`` and ``SS_E = SS_T - SS_B - SS_Trt`` on
    ``N - b - v + 1`` degrees of freedom [EQ-MEAS-DOE-073]. Blocks may have
    unequal sizes and treatments unequal replication.

    Args:
        blocks: Treatment labels of each block.
        response: Responses aligned with ``blocks``.
        treatments: Optional treatment order (default: first appearance).

    Returns:
        The intra-block estimates, decomposition and F test.

    Raises:
        ValueError: If the shapes differ, a response is not finite, the
            treatments are not connected through the blocks, or no error
            degrees of freedom remain.

    References:
        [EQ-MEAS-DOE-073], [REF-MONTGOMERY-2017].

    """
    order, idx = _incidence(blocks, treatments)
    y = _checked_response(idx, response)
    v, b = len(order), len(idx)
    if not _connected(idx, v):
        raise ValueError(
            "treatments are not connected through the blocks; the intra-block "
            "analysis cannot compare them"
        )
    n_runs = sum(len(block) for block in idx)
    df_e = n_runs - b - v + 1
    if df_e <= 0:
        raise ValueError("no error degrees of freedom remain")
    c = ibd_information_matrix(blocks, order)
    block_totals = [math.fsum(row) for row in y]
    totals = [0.0] * v
    in_block = [0.0] * v
    for block, row, bt in zip(idx, y, block_totals, strict=True):
        for t, value in zip(block, row, strict=True):
            totals[t] += value
            in_block[t] += bt / len(block)
    q = [totals[t] - in_block[t] for t in range(v)]
    cp = _pseudo_inverse_information(c)
    tau = [math.fsum(cp[i][j] * q[j] for j in range(v)) for i in range(v)]
    grand_total = math.fsum(block_totals)
    correction = grand_total**2 / n_runs
    ss_total = math.fsum(value * value for row in y for value in row) - correction
    ss_blocks = (
        math.fsum(
            bt * bt / len(block) for bt, block in zip(block_totals, idx, strict=True)
        )
        - correction
    )
    ss_trt = math.fsum(tau[i] * q[i] for i in range(v))
    ss_error = max(ss_total - ss_blocks - ss_trt, 0.0)
    ms_e = ss_error / df_e
    ms_t = ss_trt / (v - 1)
    if ms_e > 0.0:
        f_stat = ms_t / ms_e
        p_value = f_sf(f_stat, v - 1, df_e)
    elif ms_t > 0.0:
        f_stat, p_value = math.inf, 0.0
    else:
        f_stat, p_value = math.nan, 1.0
    reps = [0] * v
    for block in idx:
        for t in block:
            reps[t] += 1
    return IntrablockFit(
        treatments=order,
        block_sizes=tuple(len(block) for block in idx),
        replications=tuple(reps),
        grand_mean=grand_total / n_runs,
        adjusted_totals=tuple(q),
        information=c,
        covariance_factor=tuple(tuple(row) for row in cp),
        effects=tuple(tau),
        ss_total=ss_total,
        ss_blocks=ss_blocks,
        ss_treatments=ss_trt,
        ss_error=ss_error,
        df_blocks=b - 1,
        df_treatments=v - 1,
        df_error=df_e,
        ms_error=ms_e,
        f_treatments=f_stat,
        p_value=p_value,
    )


# ======================================================================
# Combined estimate with REML for the block variance
# ======================================================================


@dataclass(frozen=True, slots=True)
class CombinedIncompleteBlockFit:
    """Combined intra- and inter-block estimate of an incomplete block design.

    Attributes:
        treatments: Treatment labels in the order of the effects.
        block_variance_ratio: ``rho = sigma_b^2 / sigma^2`` used.
        sigma2: Error variance, the restricted maximum-likelihood estimate
            at ``rho``.
        block_variance: ``rho sigma2``.
        method: ``"reml"`` when ``rho`` was estimated, ``"fixed"`` when it
            was supplied.
        boundary: ``"interior"``, ``"zero"`` or ``"upper"`` for an
            estimated ratio, ``"fixed"`` otherwise.
        reml_objective: The profiled REML objective (without constants) at
            ``rho``.
        intercept: Estimate of the overall level (the mean of the last
            treatment is the intercept; see ``effects`` for contrasts).
        effects: Treatment effects centred to sum to zero.
        covariance_factor: ``Cov(effects) / sigma2`` given ``rho``.
        df_residual: ``n - v``, the residual degrees of freedom of the
            fixed-effect model.

    References:
        [EQ-MEAS-DOE-074], [EQ-MEAS-DOE-075].

    """

    treatments: tuple[Hashable, ...]
    block_variance_ratio: float
    sigma2: float
    block_variance: float
    method: str
    boundary: str
    reml_objective: float
    intercept: float
    effects: tuple[float, ...]
    covariance_factor: tuple[tuple[float, ...], ...]
    df_residual: int

    @_equation("EQ-MEAS-DOE-074")
    def variance_factor(self, first: Hashable, second: Hashable) -> float:
        """Return the variance of ``tau_i - tau_j`` divided by ``sigma^2``.

        Args:
            first: Treatment label.
            second: Treatment label.

        Returns:
            ``(e_i - e_j)' F (e_i - e_j)`` with ``F`` the covariance factor.

        References:
            [EQ-MEAS-DOE-074].

        """
        i, j = self.treatments.index(first), self.treatments.index(second)
        cf = self.covariance_factor
        return cf[i][i] + cf[j][j] - 2.0 * cf[i][j]

    @_equation("EQ-MEAS-DOE-074")
    def se_difference(self, first: Hashable, second: Hashable) -> float:
        """Return the standard error of ``tau_i - tau_j`` given ``rho``.

        Args:
            first: Treatment label.
            second: Treatment label.

        Returns:
            ``sqrt(sigma2 * variance_factor)``.

        References:
            [EQ-MEAS-DOE-074].

        """
        return math.sqrt(self.sigma2 * self.variance_factor(first, second))


@dataclass(frozen=True, slots=True)
class _ResponseStats:
    """Block means and within-block sums of a response.

    Attributes:
        ybar: Mean of each block.
        wy: ``sum_ij d_ij (y_ij - ybar_j)`` with ``d_ij`` the within-block
            deviation of the design row.
        syy: ``sum_ij (y_ij - ybar_j)^2``.

    References:
        [EQ-MEAS-DOE-074].

    """

    ybar: list[float]
    wy: list[float]
    syy: float


@dataclass(frozen=True, slots=True)
class _Solution:
    """Generalized least-squares solution at one block variance ratio.

    Attributes:
        rho: Block variance ratio.
        beta: Coefficients ``(mu, tau_0 - tau_last, ...)``.
        r2: Weighted residual sum of squares.
        log_det: ``log |X' V0^-1 X|``.
        objective: Profiled REML objective.
        precision: ``X' V0^-1 X``.

    References:
        [EQ-MEAS-DOE-074], [EQ-MEAS-DOE-075].

    """

    rho: float
    beta: Sequence[float]
    r2: float
    log_det: float
    objective: float
    precision: list[list[float]]


class _BlockModel:
    """Within/between decomposition of the design ``[1, treatment dummies]``.

    The last treatment is the reference, so the coefficient vector is
    ``(mu, tau_0 - tau_{v-1}, ..., tau_{v-2} - tau_{v-1})`` of length ``v``.

    References:
        [EQ-MEAS-DOE-074].

    """

    @_equation("EQ-MEAS-DOE-074")
    def __init__(self, idx: Sequence[Sequence[int]], v: int) -> None:
        """Precompute the block means and the within-block scatter.

        Args:
            idx: Treatment indices of each block.
            v: Number of treatments.

        Raises:
            ValueError: If the inter-block stratum of the design has no
                residual (reported later, when the ratio is estimated).

        References:
            [EQ-MEAS-DOE-074]. No mathematical equation is evaluated.

        """
        self.idx = [list(block) for block in idx]
        self.v = v
        self.p = v
        self.b = len(self.idx)
        self.sizes = [len(block) for block in self.idx]
        self.n = sum(self.sizes)
        self.rows: list[list[list[float]]] = []
        self.xbar: list[list[float]] = []
        self.dev: list[list[list[float]]] = []
        for block in self.idx:
            rows = [self._row(t) for t in block]
            mean = [math.fsum(r[a] for r in rows) / len(rows) for a in range(self.p)]
            self.rows.append(rows)
            self.xbar.append(mean)
            self.dev.append([[r[a] - mean[a] for a in range(self.p)] for r in rows])
        self.within = [[0.0] * self.p for _ in range(self.p)]
        for devs in self.dev:
            for d in devs:
                for a in range(self.p):
                    if d[a] != 0.0:
                        for c in range(self.p):
                            self.within[a][c] += d[a] * d[c]
        self.between_rank = numerical_rank(tuple(tuple(x) for x in self.xbar))

    @_equation("EQ-MEAS-DOE-074")
    def _row(self, t: int) -> list[float]:
        """Return the design row of treatment ``t``.

        Args:
            t: Treatment index.

        Returns:
            ``(1, [t == 0], ..., [t == v - 2])``.

        References:
            [EQ-MEAS-DOE-074]. No mathematical equation is evaluated.

        """
        row = [0.0] * self.p
        row[0] = 1.0
        if t < self.v - 1:
            row[1 + t] = 1.0
        return row

    @_equation("EQ-MEAS-DOE-074")
    def precision(self, rho: float) -> list[list[float]]:
        """Return ``M = W + sum_j omega_j xbar_j xbar_j'`` at ``rho``.

        Args:
            rho: Block variance ratio, at least zero.

        Returns:
            The matrix ``X' V0^-1 X`` with ``V0 = I + rho Z Z'``.

        References:
            [EQ-MEAS-DOE-074].

        """
        p = self.p
        m = [list(row) for row in self.within]
        for j, k in enumerate(self.sizes):
            omega = k / (1.0 + k * rho)
            xb = self.xbar[j]
            for a in range(p):
                for c in range(p):
                    m[a][c] += omega * xb[a] * xb[c]
        return m

    @_equation("EQ-MEAS-DOE-074")
    def stats(self, y: Sequence[float]) -> _ResponseStats:
        """Summarise a response by its block means and within-block sums.

        Args:
            y: Responses in block order.

        Returns:
            The block means, ``sum_ij d_ij dy_ij`` and the within-block
            sum of squares.

        References:
            [EQ-MEAS-DOE-074]. No mathematical equation is evaluated.

        """
        p = self.p
        ybar: list[float] = []
        wy = [0.0] * p
        syy = 0.0
        pos = 0
        for j, k in enumerate(self.sizes):
            seg = y[pos : pos + k]
            pos += k
            mean = math.fsum(seg) / k
            ybar.append(mean)
            for d, value in zip(self.dev[j], seg, strict=True):
                dyi = value - mean
                syy += dyi * dyi
                for a in range(p):
                    wy[a] += d[a] * dyi
        return _ResponseStats(ybar, wy, syy)

    @_equation("EQ-MEAS-DOE-074")
    @_equation("EQ-MEAS-DOE-075")
    def solve(self, stats: _ResponseStats, rho: float) -> _Solution:
        """Solve the generalized least-squares problem at ``rho``.

        With ``omega_j = k_j / (1 + k_j rho)`` the normal equations are
        ``M beta = h`` for ``M = W + sum_j omega_j xbar_j xbar_j'`` and
        ``h = w_y + sum_j omega_j xbar_j ybar_j``; the weighted residual sum
        of squares is ``S_yy - 2 beta' w_y + beta' W beta + sum_j omega_j
        (ybar_j - xbar_j' beta)^2`` [EQ-MEAS-DOE-074].

        Args:
            stats: Summary of the response from :meth:`stats`.
            rho: Block variance ratio, at least zero.

        Returns:
            The coefficients, the weighted residual sum of squares, the log
            determinant of ``M`` and the REML objective.

        Raises:
            ValueError: If ``M`` is not positive definite or the weighted
                residual sum of squares is not positive.

        References:
            [EQ-MEAS-DOE-074], [EQ-MEAS-DOE-075].

        """
        p = self.p
        m = self.precision(rho)
        rhs = list(stats.wy)
        for j, k in enumerate(self.sizes):
            omega = k / (1.0 + k * rho)
            xb = self.xbar[j]
            for a in range(p):
                rhs[a] += omega * xb[a] * stats.ybar[j]
        try:
            beta = solve_spd(tuple(tuple(r) for r in m), tuple(rhs))
            log_det = log_det_spd(tuple(tuple(r) for r in m))
        except ValueError as exc:
            raise ValueError(
                "the information matrix is not positive definite at this "
                "block variance ratio"
            ) from exc
        r2 = stats.syy - 2.0 * math.fsum(beta[a] * stats.wy[a] for a in range(p))
        r2 += math.fsum(
            beta[a] * self.within[a][c] * beta[c] for a in range(p) for c in range(p)
        )
        for j, k in enumerate(self.sizes):
            omega = k / (1.0 + k * rho)
            xb = self.xbar[j]
            fit_mean = math.fsum(xb[a] * beta[a] for a in range(p))
            r2 += omega * (stats.ybar[j] - fit_mean) ** 2
        dof = self.n - p
        if dof <= 0 or r2 <= 0.0:
            raise ValueError(
                "no residual degrees of freedom or a perfect fit: the REML "
                "objective is undefined"
            )
        log_v = math.fsum(math.log1p(k * rho) for k in self.sizes)
        objective = dof * math.log(r2 / dof) + log_v + log_det
        return _Solution(rho, beta, r2, log_det, objective, m)

    @_equation("EQ-MEAS-DOE-075")
    def estimate(self, stats: _ResponseStats) -> tuple[_Solution, str]:
        """Estimate the block variance ratio by REML.

        The objective is evaluated on a grid (zero and a half-decade grid
        from ``1e-3`` to ``1e3`` and three more decades to ``1e6``) and
        refined by golden-section search between the neighbours of the best
        grid point [EQ-MEAS-DOE-075].

        Args:
            stats: Summary of the response from :meth:`stats`.

        Returns:
            The solution at the estimate and its boundary label.

        Raises:
            ValueError: If the inter-block stratum has no residual degrees
                of freedom, ``b - rank(xbar) < 1``.

        References:
            [EQ-MEAS-DOE-075].

        """
        if self.b - self.between_rank < 1:
            raise ValueError(
                "the block variance is not estimable: the inter-block stratum has "
                "no residual degrees of freedom (need more blocks than treatments); "
                "supply block_variance_ratio"
            )
        sols = [self.solve(stats, rho) for rho in _GRID]
        best = min(range(len(sols)), key=lambda i: sols[i].objective)
        lo = _GRID[max(best - 1, 0)]
        hi = _GRID[min(best + 1, len(_GRID) - 1)]

        def objective(rho: float) -> float:
            """Return the REML objective at ``rho``.

            Args:
                rho: Block variance ratio.

            Returns:
                The profiled objective.

            References:
                [EQ-MEAS-DOE-075].

            """
            return self.solve(stats, rho).objective

        refined = _golden(objective, lo, hi)
        chosen = sols[best]
        if refined is not None:
            candidate = self.solve(stats, refined)
            if candidate.objective < chosen.objective:
                chosen = candidate
        if 0.0 < chosen.rho < _ZERO_RATIO:
            chosen = self.solve(stats, 0.0)
        if chosen.rho == 0.0:
            label = "zero"
        elif chosen.rho >= _GRID[-1] * (1.0 - 1e-9):
            label = "upper"
        else:
            label = "interior"
        return chosen, label


@_equation("EQ-MEAS-DOE-075")
def _golden(
    function: Callable[[float], float], lower: float, upper: float
) -> float | None:
    """Minimize a unimodal function on an interval by golden section.

    Args:
        function: Finite-valued function.
        lower: Left end.
        upper: Right end.

    Returns:
        The minimizer found, the left end when it is the smaller of the end
        values, or ``None`` for an empty interval.

    References:
        [EQ-MEAS-DOE-075]. The golden-section recursion is classical and was
        not read for this change.

    """
    if not lower < upper:
        return None
    g = 0.5 * (math.sqrt(5.0) - 1.0)
    a, b = lower, upper
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = function(c), function(d)
    for _ in range(200):
        if b - a <= 1e-13 * b + 1e-16:
            break
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = function(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = function(d)
    x = 0.5 * (a + b)
    ends = {lower: function(lower), x: function(x)}
    return min(ends, key=lambda t: ends[t])


@_equation("EQ-MEAS-DOE-074")
def _centred_effects(beta: Sequence[float], v: int) -> list[float]:
    """Return the effects centred to sum to zero from the coefficients.

    Args:
        beta: Coefficients ``(mu, tau_0 - tau_last, ...)``.
        v: Number of treatments.

    Returns:
        ``beta_i - mean(beta)`` for ``i < v - 1`` followed by
        ``-mean(beta)``.

    References:
        [EQ-MEAS-DOE-074].

    """
    beta_t = list(beta[1:])
    mean_beta = math.fsum(beta_t) / v
    return [bt - mean_beta for bt in beta_t] + [-mean_beta]


@_equation("EQ-MEAS-DOE-074")
def _effects_from(
    model: _BlockModel, beta: Sequence[float], precision: Sequence[Sequence[float]]
) -> tuple[float, list[float], list[list[float]]]:
    """Return the centred effects and their covariance factor.

    With ``beta_t`` the contrasts against the last treatment, the centred
    effects are ``H beta_t`` with ``e_i = beta_i - mean(beta)`` for
    ``i < v - 1`` and ``e_{v-1} = -mean(beta)``, and the covariance factor
    is ``H (M^-1)_tt H'`` [EQ-MEAS-DOE-074].

    Args:
        model: The block model.
        beta: Coefficients of the normal equations.
        precision: The matrix ``M`` of the normal equations.

    Returns:
        The intercept, the effects and the covariance factor.

    References:
        [EQ-MEAS-DOE-074].

    """
    v = model.v
    effects = _centred_effects(beta, v)
    inv = inverse_spd(tuple(tuple(r) for r in precision))
    sub = [row[1:] for row in inv[1:]]
    h = [
        [(1.0 if i == j else 0.0) - 1.0 / v for j in range(v - 1)] for i in range(v - 1)
    ]
    h.append([-1.0 / v] * (v - 1))
    hs = [[math.fsum(h[i][a] * sub[a][c] for a in range(v - 1)) for c in range(v - 1)]
          for i in range(v)]  # fmt: skip
    cov = [[math.fsum(hs[i][a] * h[j][a] for a in range(v - 1)) for j in range(v)]
           for i in range(v)]  # fmt: skip
    return beta[0], effects, cov


@_equation("EQ-MEAS-DOE-074")
def _build_model(
    blocks: Sequence[Sequence[Hashable]],
    response: Sequence[Sequence[float]],
    treatments: Sequence[Hashable] | None,
) -> tuple[tuple[Hashable, ...], _BlockModel, list[float]]:
    """Index the treatments, validate the response and build the model.

    Args:
        blocks: Treatment labels of each block.
        response: Responses aligned with ``blocks``.
        treatments: Optional treatment order.

    Returns:
        The treatment labels, the block model and the flattened response.

    Raises:
        ValueError: If a treatment appears once and only once overall so
            that fewer than two treatments exist, or the inputs are invalid.

    References:
        [EQ-MEAS-DOE-074]. No mathematical equation is evaluated.

    """
    order, idx = _incidence(blocks, treatments)
    y = _checked_response(idx, response)
    if len(order) < 2:
        raise ValueError("at least two treatments are required")
    model = _BlockModel(idx, len(order))
    flat = [value for row in y for value in row]
    return order, model, flat


@_equation("EQ-LMM-004")
@_equation("EQ-MEAS-DOE-075")
@_scientific_method(
    "uncertis.ibd_reml_objective", operation="stats.estimation.reml_objective"
)
def ibd_reml_objective(
    blocks: Sequence[Sequence[Hashable]],
    response: Sequence[Sequence[float]],
    block_variance_ratio: float,
    treatments: Sequence[Hashable] | None = None,
) -> float:
    """Return the profiled REML objective at a block variance ratio.

    ``(n - v) log(r^2 / (n - v)) + sum_j log(1 + k_j rho) + log |X' V0^-1 X|``
    with ``V0 = I + rho Z Z'`` and ``r^2`` the weighted residual sum of
    squares of the generalized least-squares fit; it is ``-2`` times the
    restricted log-likelihood profiled over the error variance, without
    constants [EQ-MEAS-DOE-075].

    Args:
        blocks: Treatment labels of each block.
        response: Responses aligned with ``blocks``.
        block_variance_ratio: ``rho = sigma_b^2 / sigma^2``, at least zero.
        treatments: Optional treatment order.

    Returns:
        The objective.

    Raises:
        ValueError: If the ratio is negative or not finite or the model is
            undefined at it.

    References:
        [EQ-MEAS-DOE-075], [EQ-LMM-004].

    """
    rho = require_finite_real(block_variance_ratio, name="block_variance_ratio")
    if rho < 0.0:
        raise ValueError("block_variance_ratio must be non-negative")
    _, model, y = _build_model(blocks, response, treatments)
    return model.solve(model.stats(y), rho).objective


@_equation("EQ-LMM-004")
@_equation("EQ-MEAS-DOE-074")
@_equation("EQ-MEAS-DOE-075")
@_source(
    "REF-PATTERSON-THOMPSON-1971",
    where="Section 5, Eq. (34)",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived copy saved by hand.",
)
@_scientific_method(
    "uncertis.analyze_ibd_combined",
    operation="measurement.design.incomplete_block_combined_estimate",
)
def analyze_ibd_combined(
    blocks: Sequence[Sequence[Hashable]],
    response: Sequence[Sequence[float]],
    *,
    block_variance_ratio: float | None = None,
    treatments: Sequence[Hashable] | None = None,
) -> CombinedIncompleteBlockFit:
    """Estimate treatment effects combining intra- and inter-block information.

    The model is ``y = mu + tau_t + b_j + e`` with independent
    ``b_j ~ N(0, sigma_b^2)`` and ``e ~ N(0, sigma^2)``. At the ratio
    ``rho = sigma_b^2 / sigma^2`` the generalized least-squares estimate
    weights the within-block deviations by one and the block means by
    ``omega_j = k_j / (1 + k_j rho)`` [EQ-MEAS-DOE-074]. When
    ``block_variance_ratio`` is ``None`` the ratio is estimated by
    restricted maximum likelihood [EQ-MEAS-DOE-075] (derived here), and the
    error variance is ``r^2 / (n - v)``. A large ratio reproduces the
    intra-block estimate of :func:`analyze_ibd_intrablock`; a ratio of zero
    pools the blocks as if there were no block effect. Treatments need not
    be connected through the blocks: the inter-block information then links
    them, provided the block means identify the model.

    Args:
        blocks: Treatment labels of each block.
        response: Responses aligned with ``blocks``.
        block_variance_ratio: Known ratio, or ``None`` to estimate it.
        treatments: Optional treatment order (default: first appearance).

    Returns:
        The combined estimate with its covariance factor.

    Raises:
        ValueError: If the inputs are invalid, the ratio is negative, the
            ratio is to be estimated but the inter-block stratum has no
            residual degrees of freedom, or the normal equations are
            singular.

    References:
        [EQ-MEAS-DOE-074], [EQ-MEAS-DOE-075], [EQ-LMM-004],
        [REF-PATTERSON-THOMPSON-1971, Section 5, Eq. (34)].

    """
    order, model, y = _build_model(blocks, response, treatments)
    if block_variance_ratio is None:
        sol, boundary = model.estimate(model.stats(y))
        method = "reml"
    else:
        rho = require_finite_real(block_variance_ratio, name="block_variance_ratio")
        if rho < 0.0:
            raise ValueError("block_variance_ratio must be non-negative")
        sol, boundary, method = model.solve(model.stats(y), rho), "fixed", "fixed"
    dof = model.n - model.p
    sigma2 = sol.r2 / dof
    mu, effects, cov = _effects_from(model, sol.beta, sol.precision)
    return CombinedIncompleteBlockFit(
        treatments=order,
        block_variance_ratio=sol.rho,
        sigma2=sigma2,
        block_variance=sol.rho * sigma2,
        method=method,
        boundary=boundary,
        reml_objective=sol.objective,
        intercept=mu,
        effects=tuple(effects),
        covariance_factor=tuple(tuple(r) for r in cov),
        df_residual=dof,
    )


# ======================================================================
# Seeded comparison of the two estimators
# ======================================================================


@dataclass(frozen=True, slots=True)
class IncompleteBlockStudy:
    """Seeded comparison of the intra-block and the combined estimator.

    Attributes:
        replications: Number of simulated experiments.
        contrast: The contrast coefficients over the treatments.
        true_value: The true value of the contrast.
        intra_mean_error: Mean error of the intra-block estimate.
        combined_mean_error: Mean error of the combined estimate.
        intra_variance: Mean squared error of the intra-block estimate
            about the true contrast.
        combined_variance: The same for the combined estimate with REML.
        intra_mcse: Monte Carlo standard error of ``intra_variance``,
            ``variance * sqrt(2 / replications)``.
        combined_mcse: The same for ``combined_variance``.
        theory_intra: ``sigma^2 c' C^+ c``.
        theory_known_ratio: Variance of the combined estimate at the true
            ratio, ``sigma^2 c' F(rho) c``.
        paired_difference: Mean of ``err_intra^2 - err_combined^2``.
        paired_mcse: Standard error of ``paired_difference``.
        zero_ratio_count: Replications whose estimated ratio was zero.

    References:
        [EQ-MEAS-DOE-076].

    """

    replications: int
    contrast: tuple[float, ...]
    true_value: float
    intra_mean_error: float
    combined_mean_error: float
    intra_variance: float
    combined_variance: float
    intra_mcse: float
    combined_mcse: float
    theory_intra: float
    theory_known_ratio: float
    paired_difference: float
    paired_mcse: float
    zero_ratio_count: int


@_equation("EQ-MEAS-DOE-074")
@_equation("EQ-MEAS-DOE-075")
@_equation("EQ-MEAS-DOE-076")
@_scientific_method(
    "uncertis.ibd_recovery_study",
    operation="measurement.design.incomplete_block_recovery_study",
)
def ibd_recovery_study(
    blocks: Sequence[Sequence[Hashable]],
    effects: Sequence[float],
    *,
    sigma: float,
    block_sigma: float,
    contrast: Sequence[float],
    replications: int,
    seed: int | RandomStream | None = None,
    treatments: Sequence[Hashable] | None = None,
) -> IncompleteBlockStudy:
    """Compare the variance of the intra-block and the combined estimate.

    Responses are ``tau_t + b_j + e`` with normal block effects of standard
    deviation ``block_sigma`` and normal errors of standard deviation
    ``sigma``. Each replication computes the intra-block estimate of the
    contrast and the combined estimate with REML, and the study reports the
    mean squared errors about the true contrast beside the theoretical
    variances of the intra-block estimator and of the combined estimator at
    the true ratio [EQ-MEAS-DOE-076].

    Args:
        blocks: Treatment labels of each block (a connected design).
        effects: True treatment effects in the order of the treatments.
        sigma: Error standard deviation, positive.
        block_sigma: Block standard deviation, zero or more.
        contrast: Coefficients over the treatments, summing to zero.
        replications: Number of replications, at least two.
        seed: Integer seed or stream.
        treatments: Optional treatment order.

    Returns:
        The summary of the comparison.

    Raises:
        ValueError: If an argument is invalid or the design is not
            connected or has no inter-block residual.

    References:
        [EQ-MEAS-DOE-076], [EQ-MEAS-DOE-074], [EQ-MEAS-DOE-075].

    """
    order, idx = _incidence(blocks, treatments)
    v = len(order)
    if len(effects) != v or len(contrast) != v:
        raise ValueError("effects and contrast need one entry per treatment")
    s = require_finite_real(sigma, name="sigma")
    sb = require_finite_real(block_sigma, name="block_sigma")
    if s <= 0.0 or sb < 0.0:
        raise ValueError("sigma must be positive and block_sigma non-negative")
    if isinstance(replications, bool) or not isinstance(replications, int):
        raise TypeError("replications must be an integer")
    if replications < 2:
        raise ValueError("replications must be at least 2")
    cvec = [require_finite_real(x, name="contrast") for x in contrast]
    if abs(math.fsum(cvec)) > 1e-12:
        raise ValueError("contrast coefficients must sum to zero")
    tau = [require_finite_real(x, name="effects") for x in effects]
    if not _connected(idx, v):
        raise ValueError("the design must be connected")
    model = _BlockModel(idx, v)
    if model.b - model.between_rank < 1:
        raise ValueError("the block variance is not estimable for this design")
    c = ibd_information_matrix(blocks, order)
    cp = _pseudo_inverse_information(c)
    cpc = [math.fsum(cp[i][j] * cvec[j] for j in range(v)) for i in range(v)]
    theory_intra = s * s * math.fsum(cvec[i] * cpc[i] for i in range(v))
    rho_true = (sb / s) ** 2
    _, _, cov = _effects_from(model, [0.0] * v, model.precision(rho_true))
    theory_known = (
        s
        * s
        * math.fsum(cvec[i] * cov[i][j] * cvec[j] for i in range(v) for j in range(v))
    )
    true_value = math.fsum(cvec[i] * tau[i] for i in range(v))
    gen = resolve_stream(seed).generator()
    err_intra: list[float] = []
    err_comb: list[float] = []
    zeros = 0
    for _ in range(replications):
        y: list[float] = []
        for block in idx:
            shift = sb * gen.gauss(0.0, 1.0)
            y.extend(tau[t] + shift + s * gen.gauss(0.0, 1.0) for t in block)
        totals = [0.0] * v
        in_block = [0.0] * v
        pos = 0
        for block in idx:
            seg = y[pos : pos + len(block)]
            pos += len(block)
            bt = math.fsum(seg)
            for t, value in zip(block, seg, strict=True):
                totals[t] += value
                in_block[t] += bt / len(block)
        q = [totals[t] - in_block[t] for t in range(v)]
        est_intra = math.fsum(cpc[i] * q[i] for i in range(v))
        sol, _ = model.estimate(model.stats(y))
        zeros += 1 if sol.rho == 0.0 else 0
        eff = _centred_effects(sol.beta, v)
        est_comb = math.fsum(cvec[i] * eff[i] for i in range(v))
        err_intra.append(est_intra - true_value)
        err_comb.append(est_comb - true_value)
    nrep = replications
    mse_i = math.fsum(e * e for e in err_intra) / nrep
    mse_c = math.fsum(e * e for e in err_comb) / nrep
    diffs = [a * a - b * b for a, b in zip(err_intra, err_comb, strict=True)]
    dm = math.fsum(diffs) / nrep
    dv = math.fsum((d - dm) ** 2 for d in diffs) / (nrep - 1)
    return IncompleteBlockStudy(
        replications=nrep,
        contrast=tuple(cvec),
        true_value=true_value,
        intra_mean_error=math.fsum(err_intra) / nrep,
        combined_mean_error=math.fsum(err_comb) / nrep,
        intra_variance=mse_i,
        combined_variance=mse_c,
        intra_mcse=mse_i * math.sqrt(2.0 / nrep),
        combined_mcse=mse_c * math.sqrt(2.0 / nrep),
        theory_intra=theory_intra,
        theory_known_ratio=theory_known,
        paired_difference=dm,
        paired_mcse=math.sqrt(dv / nrep),
        zero_ratio_count=zeros,
    )
