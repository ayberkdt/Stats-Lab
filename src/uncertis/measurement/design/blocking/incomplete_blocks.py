"""Balanced incomplete blocks, Graeco-Latin squares, constrained mixtures, run sheets.

This module extends the restricted-randomization plans of
:mod:`uncertis.measurement.design.blocking.protocols` and the mixture designs of
:mod:`uncertis.measurement.design.factorial.mixtures`:

* balanced incomplete block designs (BIBDs): exact constructions (all
  ``k``-subsets, cyclic difference sets, affine planes of prime order), a
  check of the defining conditions ``b k = v r`` and
  ``r (k - 1) = lambda (v - 1)`` [EQ-MEAS-DOE-015], a seeded randomization
  with a record [EQ-MEAS-DOE-016] and the intrablock analysis with adjusted
  treatment means and the efficiency factor [EQ-MEAS-DOE-017];
* Graeco-Latin squares from two orthogonal Latin squares of prime order and
  of order 4 (a finite field of four elements), with a seeded randomization
  [EQ-MEAS-DOE-018] and the four-way analysis of variance
  [EQ-MEAS-DOE-019]; the orders 2 and 6 are refused because no pair of
  orthogonal Latin squares exists there;
* mixtures with lower and upper bounds on the components: feasibility,
  extreme vertices [EQ-MEAS-DOE-020] and the vertex centroid and facet
  centroids of the constrained region [EQ-MEAS-DOE-021], in exact rational
  arithmetic;
* run sheets: the randomized plan of a protocol exported as CSV and as
  Markdown text, both carrying the protocol fingerprint [EQ-MEAS-DOE-022].

Assumptions:
    Plans are generated before any outcome is seen and never re-randomized
    afterwards. The intrablock analysis assumes additive block and
    treatment effects with independent equal-variance errors and treats
    blocks as fixed; it does not recover inter-block information.

Common pitfalls:
    - A BIBD of ``k < v`` treatments per block estimates treatment
      differences with variance ``2 k sigma^2 / (lambda v)``, larger than
      the complete-block ``2 sigma^2 / r`` by the factor ``1 / E`` with the
      efficiency factor ``E = lambda v / (r k) < 1``; comparing unadjusted
      treatment means is biased by the block effects.
    - Randomizing a BIBD permutes its blocks and treatment labels, so only
      designs isomorphic to the standard one are reachable.
    - The centroid returned for a constrained mixture is the average of the
      extreme vertices, not the centre of mass of the region.

References:
    [REF-MONTGOMERY-2017], [REF-FISHER-1930], [REF-CORNELL-2002],
    [REF-NIST-FIPS-180-4], [EQ-MEAS-DOE-015], [EQ-MEAS-DOE-016],
    [EQ-MEAS-DOE-017], [EQ-MEAS-DOE-018], [EQ-MEAS-DOE-019],
    [EQ-MEAS-DOE-020], [EQ-MEAS-DOE-021], [EQ-MEAS-DOE-022].

"""

from __future__ import annotations

import csv
import io
import itertools
import math
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from fractions import Fraction

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import RandomStream, require_finite_real
from uncertis.measurement.design.blocking._shared import checked_int as _check_int
from uncertis.measurement.design.blocking._shared import is_prime as _is_prime
from uncertis.measurement.design.blocking.protocols import (
    ExperimentProtocol,
    RandomizationRecord,
    _checked_labels,
    _checked_seed,
    _shuffled,
    audit_randomization,
    is_latin_square,
)
from uncertis.stats.inference import f_sf

__all__ = [
    "DIFFERENCE_SETS",
    "METHOD_BIBD",
    "METHOD_GRAECO_LATIN",
    "BalancedIncompleteBlockDesign",
    "BibdAnova",
    "BibdCheck",
    "BibdParameters",
    "BibdPlan",
    "BibdRun",
    "ConstrainedMixtureDesign",
    "FaceCentroid",
    "GraecoLatinAnova",
    "GraecoLatinPlan",
    "MixtureFeasibility",
    "affine_plane_bibd",
    "all_subsets_bibd",
    "analyze_bibd",
    "analyze_bibd_plan",
    "analyze_graeco_latin_square",
    "audit_blocks_ext_randomization",
    "bibd_parameters",
    "check_bibd",
    "constrained_mixture_design",
    "constrained_mixture_feasibility",
    "cyclic_bibd",
    "difference_set_bibd",
    "extreme_vertices",
    "is_graeco_latin_square",
    "orthogonal_latin_squares",
    "randomized_bibd",
    "randomized_graeco_latin",
    "reproduce_blocks_ext_randomization",
    "run_sheet_csv",
    "run_sheet_markdown",
    "run_sheet_rows",
]

METHOD_BIBD = "balanced-incomplete-block/fisher-yates/v1"
METHOD_GRAECO_LATIN = "graeco-latin/orthogonal-squares/v1"

_MAX_SUBSET_BLOCKS = 20000
_MAX_MIXTURE_COMPONENTS = 14

Square = tuple[tuple[int, ...], ...]

# ======================================================================
# Balanced incomplete block designs
# ======================================================================


@dataclass(frozen=True)
class BibdCheck:
    """Result of checking the conditions of a balanced incomplete block design.

    Args:
        treatments: Number of distinct treatments ``v`` found.
        blocks: Number of blocks ``b``.
        block_size: Common block size ``k`` (``0`` when sizes differ).
        replication: Common replication ``r`` (``0`` when it differs).
        concurrence: Common pair concurrence ``lambda`` (``0`` when it
            differs).
        is_bibd: ``True`` when every condition holds.
        violations: One sentence per violated condition.

    References:
        [EQ-MEAS-DOE-015]. No mathematical equation is evaluated.

    """

    treatments: int
    blocks: int
    block_size: int
    replication: int
    concurrence: int
    is_bibd: bool
    violations: tuple[str, ...]


@_equation("EQ-MEAS-DOE-015")
@_source(
    "REF-MONTGOMERY-2017",
    where="9th edition, Section 4.4",
    review="locator_checked",
    relation="background",
)
@_scientific_method(
    "uncertis.check_bibd",
    operation="measurement.design.balanced_incomplete_block_check",
)
def check_bibd(blocks: Sequence[Sequence[Hashable]]) -> BibdCheck:
    """Check the conditions of a balanced incomplete block design.

    A BIBD with ``v`` treatments in ``b`` blocks of size ``k < v`` has no
    treatment twice in a block, every treatment in ``r`` blocks and every
    pair of treatments together in ``lambda`` blocks; then
    ``b k = v r`` and ``r (k - 1) = lambda (v - 1)`` [EQ-MEAS-DOE-015]. The
    counts are tested by enumeration and the two identities are tested as
    well.

    Args:
        blocks: Each block as the treatments it contains.

    Returns:
        The parameters found and the list of violations (empty for a BIBD).

    Raises:
        ValueError: If no block is given or a block is empty.

    References:
        [EQ-MEAS-DOE-015], [REF-MONTGOMERY-2017].

    """
    if len(blocks) == 0 or any(len(b) == 0 for b in blocks):
        raise ValueError("blocks must be non-empty and hold at least one treatment")
    treatments: list[Hashable] = []
    for block in blocks:
        for t in block:
            if t not in treatments:
                treatments.append(t)
    v, b = len(treatments), len(blocks)
    problems: list[str] = []
    if any(len(set(block)) != len(block) for block in blocks):
        problems.append("a treatment occurs twice in a block (design not binary)")
    sizes = {len(set(block)) for block in blocks}
    k = sizes.pop() if len(sizes) == 1 else 0
    if k == 0:
        problems.append("blocks have different sizes")
    reps = {t: sum(1 for block in blocks if t in block) for t in treatments}
    r_values = set(reps.values())
    r = r_values.pop() if len(r_values) == 1 else 0
    if r == 0:
        problems.append("treatments are replicated unequally")
    pair: dict[tuple[int, int], int] = {}
    index = {t: i for i, t in enumerate(treatments)}
    for block in blocks:
        for a, c in itertools.combinations(sorted({index[t] for t in block}), 2):
            pair[(a, c)] = pair.get((a, c), 0) + 1
    lam_values = {pair.get((a, c), 0) for a, c in itertools.combinations(range(v), 2)}
    lam = lam_values.pop() if len(lam_values) == 1 else 0
    if len(lam_values) > 0 or (v >= 2 and lam == 0):
        problems.append("pairs of treatments occur together unequally often")
    if k and k >= v:
        problems.append("blocks are complete (k = v), not incomplete")
    if k and r and b * k != v * r:
        problems.append(f"b k = {b * k} differs from v r = {v * r}")
    if k and r and lam and r * (k - 1) != lam * (v - 1):
        problems.append(
            f"r (k - 1) = {r * (k - 1)} differs from lambda (v - 1) = {lam * (v - 1)}"
        )
    return BibdCheck(v, b, k, r, lam, not problems, tuple(problems))


@dataclass(frozen=True)
class BibdParameters:
    """Parameters ``(v, b, r, k, lambda)`` of a balanced incomplete block design.

    Args:
        v: Number of treatments.
        b: Number of blocks.
        r: Replications of each treatment.
        k: Block size.
        lam: Number of blocks containing each pair of treatments.

    References:
        [EQ-MEAS-DOE-015]. No mathematical equation is evaluated.

    """

    v: int
    b: int
    r: int
    k: int
    lam: int


@_equation("EQ-MEAS-DOE-015")
@_source(
    "REF-MONTGOMERY-2017",
    where="9th edition, Section 4.4",
    review="locator_checked",
    relation="background",
)
@_scientific_method(
    "uncertis.bibd_parameters",
    operation="measurement.design.balanced_incomplete_block_parameters",
)
def bibd_parameters(v: int, k: int, lam: int) -> BibdParameters:
    """Derive ``r`` and ``b`` from ``(v, k, lambda)`` and test the necessary conditions.

    ``r = lambda (v - 1) / (k - 1)`` and ``b = v r / k`` must be integers, and
    Fisher's inequality ``b >= v`` must hold [EQ-MEAS-DOE-015]. These are
    necessary conditions only: a parameter set that passes may still have no
    design.

    Args:
        v: Number of treatments, at least 3.
        k: Block size, ``2 <= k < v``.
        lam: Pair concurrence, positive.

    Returns:
        The parameters.

    Raises:
        TypeError: If an argument is not an integer.
        ValueError: If a range is violated or ``r`` or ``b`` is not an
            integer.

    References:
        [EQ-MEAS-DOE-015], [REF-MONTGOMERY-2017].

    """
    _check_int(v, "v")
    _check_int(k, "k")
    _check_int(lam, "lambda")
    if v < 3 or not 2 <= k < v or lam < 1:
        raise ValueError("need v >= 3, 2 <= k < v and lambda >= 1")
    if (lam * (v - 1)) % (k - 1) != 0:
        raise ValueError("r = lambda (v - 1) / (k - 1) is not an integer")
    r = lam * (v - 1) // (k - 1)
    if (v * r) % k != 0:
        raise ValueError("b = v r / k is not an integer")
    b = v * r // k
    if b < v:
        raise ValueError("Fisher's inequality b >= v fails")
    return BibdParameters(v, b, r, k, lam)


@dataclass(frozen=True)
class BalancedIncompleteBlockDesign:
    """A BIBD on the treatments ``0 .. v - 1``.

    Args:
        v: Number of treatments.
        blocks: Blocks as sorted tuples of treatment indices.
        name: Short description of the construction.

    Raises:
        ValueError: If the blocks do not form a BIBD on ``0 .. v - 1``.

    References:
        [EQ-MEAS-DOE-015].

    """

    v: int
    blocks: tuple[tuple[int, ...], ...]
    name: str = ""

    @_equation("EQ-MEAS-DOE-015")
    def __post_init__(self) -> None:
        """Validate that the blocks form a BIBD.

        Raises:
            ValueError: If a condition of :func:`check_bibd` fails or a
                treatment is outside ``0 .. v - 1``.

        References:
            [EQ-MEAS-DOE-015]. No mathematical equation is evaluated.

        """
        blocks = tuple(tuple(sorted(b)) for b in self.blocks)
        found = check_bibd(blocks)
        if not found.is_bibd:
            raise ValueError("not a BIBD: " + "; ".join(found.violations))
        used = {t for b in blocks for t in b}
        if used != set(range(self.v)):
            raise ValueError("blocks must use exactly the treatments 0 .. v - 1")
        object.__setattr__(self, "blocks", blocks)

    @property
    @_equation("EQ-MEAS-DOE-015")
    def parameters(self) -> BibdParameters:
        """Return ``(v, b, r, k, lambda)``.

        Returns:
            The parameters of the design.

        References:
            [EQ-MEAS-DOE-015]. No mathematical equation is evaluated.

        """
        c = check_bibd(self.blocks)
        return BibdParameters(c.treatments, c.blocks, c.replication, c.block_size,
                              c.concurrence)  # fmt: skip

    @property
    @_equation("EQ-MEAS-DOE-017")
    def efficiency(self) -> float:
        """Return the efficiency factor ``lambda v / (r k)``.

        Returns:
            The ratio of the variance of a treatment difference in a
            complete block design with the same ``r`` to that of this
            design; below one.

        References:
            [EQ-MEAS-DOE-017].

        """
        p = self.parameters
        return p.lam * p.v / (p.r * p.k)


@_equation("EQ-MEAS-DOE-015")
@_source(
    "REF-MONTGOMERY-2017",
    where="9th edition, Section 4.4",
    review="locator_checked",
    relation="background",
)
@_scientific_method(
    "uncertis.all_subsets_bibd",
    operation="measurement.design.balanced_incomplete_block_construction",
)
def all_subsets_bibd(v: int, k: int) -> BalancedIncompleteBlockDesign:
    """Return the BIBD of all ``k``-subsets of ``v`` treatments.

    It has ``b = C(v, k)``, ``r = C(v - 1, k - 1)`` and
    ``lambda = C(v - 2, k - 2)`` [EQ-MEAS-DOE-015].

    Args:
        v: Number of treatments, at least 3.
        k: Block size, ``2 <= k < v``.

    Returns:
        The design, blocks in lexicographic order.

    Raises:
        TypeError: If an argument is not an integer.
        ValueError: If the ranges fail or the design would exceed 20000
            blocks.

    References:
        [EQ-MEAS-DOE-015], [REF-MONTGOMERY-2017].

    """
    _check_int(v, "v")
    _check_int(k, "k")
    if v < 3 or not 2 <= k < v:
        raise ValueError("need v >= 3 and 2 <= k < v")
    if math.comb(v, k) > _MAX_SUBSET_BLOCKS:
        raise ValueError(f"C({v}, {k}) blocks exceed {_MAX_SUBSET_BLOCKS}")
    blocks = tuple(itertools.combinations(range(v), k))
    return BalancedIncompleteBlockDesign(v, blocks, f"all {k}-subsets of {v}")


DIFFERENCE_SETS: dict[tuple[int, int, int], tuple[int, ...]] = {
    (7, 3, 1): (0, 1, 3),
    (7, 4, 2): (0, 1, 2, 4),
    (11, 5, 2): (1, 3, 4, 5, 9),
    (13, 4, 1): (0, 1, 3, 9),
    (15, 7, 3): (0, 1, 2, 4, 5, 8, 10),
    (19, 9, 4): (1, 4, 5, 6, 7, 9, 11, 16, 17),
    (21, 5, 1): (3, 6, 7, 12, 14),
    (23, 11, 5): (1, 2, 3, 4, 6, 8, 9, 12, 13, 16, 18),
}
"""Base blocks of cyclic ``(v, k, lambda)`` difference sets, keyed by that triple.

Each is verified when a design is built: the constructor of
:class:`BalancedIncompleteBlockDesign` refuses a base block whose translates
do not form a BIBD.
"""


@_equation("EQ-MEAS-DOE-015")
@_source(
    "REF-MONTGOMERY-2017",
    where="9th edition, Section 4.4",
    review="locator_checked",
    relation="background",
)
@_scientific_method(
    "uncertis.cyclic_bibd",
    operation="measurement.design.balanced_incomplete_block_construction",
)
def cyclic_bibd(v: int, base_block: Sequence[int]) -> BalancedIncompleteBlockDesign:
    """Develop a base block modulo ``v`` into a BIBD.

    The blocks are the ``v`` translates ``{d + i mod v : d in D}`` of the base
    block ``D``. They form a BIBD exactly when every non-zero residue is a
    difference of two elements of ``D`` the same number ``lambda`` of times,
    that is, when ``D`` is a ``(v, k, lambda)`` difference set
    [EQ-MEAS-DOE-015].

    Args:
        v: Modulus and number of treatments, at least 3.
        base_block: Distinct residues in ``0 .. v - 1``, between 2 and
            ``v - 1`` of them.

    Returns:
        The design with ``b = v``.

    Raises:
        ValueError: If the base block is invalid or not a difference set.

    References:
        [EQ-MEAS-DOE-015], [REF-MONTGOMERY-2017].

    """
    _check_int(v, "v")
    base = tuple(_check_int(d, "base block element") for d in base_block)
    if v < 3 or len(set(base)) != len(base) or not 2 <= len(base) < v:
        raise ValueError("need v >= 3 and 2 <= k < v distinct base elements")
    if any(not 0 <= d < v for d in base):
        raise ValueError("base block elements must lie in 0 .. v - 1")
    blocks = tuple(tuple(sorted((d + i) % v for d in base)) for i in range(v))
    return BalancedIncompleteBlockDesign(v, blocks, f"cyclic, base {sorted(base)}")


@_equation("EQ-MEAS-DOE-015")
@_scientific_method(
    "uncertis.difference_set_bibd", operation="measurement.design.bibd_construction"
)
def difference_set_bibd(v: int, k: int, lam: int) -> BalancedIncompleteBlockDesign:
    """Build a BIBD from the listed cyclic difference set ``(v, k, lambda)``.

    Args:
        v: Number of treatments.
        k: Block size.
        lam: Pair concurrence.

    Returns:
        The design, built by :func:`cyclic_bibd` from
        :data:`DIFFERENCE_SETS`.

    Raises:
        ValueError: If the triple is not listed.

    References:
        [EQ-MEAS-DOE-015].

    """
    try:
        base = DIFFERENCE_SETS[(v, k, lam)]
    except (KeyError, TypeError):
        raise ValueError(
            f"no difference set is listed for (v, k, lambda) = ({v}, {k}, {lam}); "
            f"listed: {sorted(DIFFERENCE_SETS)}"
        ) from None
    return cyclic_bibd(v, base)


@_equation("EQ-MEAS-DOE-015")
@_scientific_method(
    "uncertis.affine_plane_bibd",
    operation="measurement.design.balanced_incomplete_block_construction",
)
def affine_plane_bibd(p: int) -> BalancedIncompleteBlockDesign:
    """Return the affine plane of prime order ``p`` as a BIBD.

    Treatments are the points ``(x, y)`` of ``Z_p x Z_p``, numbered
    ``x p + y``; blocks are the lines ``y = m x + c`` and ``x = c``. Then
    ``v = p^2``, ``k = p``, ``r = p + 1``, ``lambda = 1`` and
    ``b = p^2 + p`` [EQ-MEAS-DOE-015].

    Args:
        p: A prime, at least 2.

    Returns:
        The design.

    Raises:
        ValueError: If ``p`` is not prime.

    References:
        [EQ-MEAS-DOE-015].

    """
    _check_int(p, "p")
    if not _is_prime(p):
        raise ValueError("the affine plane construction needs a prime order")
    lines: list[tuple[int, ...]] = []
    for m in range(p):
        for c in range(p):
            lines.append(tuple(x * p + (m * x + c) % p for x in range(p)))
    for c in range(p):
        lines.append(tuple(c * p + y for y in range(p)))
    return BalancedIncompleteBlockDesign(
        p * p, tuple(lines), f"affine plane of order {p}"
    )


# ----------------------------------------------------------- randomization


@dataclass(frozen=True)
class BibdRun:
    """One run of a BIBD plan.

    Args:
        position: Zero-based position in the execution order.
        block: Physical block label.
        treatment: Treatment label.

    References:
        [EQ-MEAS-DOE-016]. No mathematical equation is evaluated.

    """

    position: int
    block: str
    treatment: str


@dataclass(frozen=True)
class BibdPlan:
    """Randomized BIBD plan with its randomization record.

    Args:
        design: The standard design that was randomized.
        treatments: Treatment labels, in the order of the design symbols.
        block_labels: Physical block labels in execution order.
        block_permutation: Standard block used for each physical block.
        treatment_permutation: Treatment label index given to each standard
            symbol.
        runs: Runs in execution order.
        record: The randomization record.

    References:
        [EQ-MEAS-DOE-016].

    """

    design: BalancedIncompleteBlockDesign
    treatments: tuple[str, ...]
    block_labels: tuple[str, ...]
    block_permutation: tuple[int, ...]
    treatment_permutation: tuple[int, ...]
    runs: tuple[BibdRun, ...]
    record: RandomizationRecord

    @_equation("EQ-MEAS-DOE-016")
    def to_rows(self) -> list[dict[str, object]]:
        """Return the plan as JSON-compatible rows in execution order.

        Returns:
            One mapping per run.

        References:
            [EQ-MEAS-DOE-016]. No mathematical equation is evaluated.

        """
        return [
            {"position": r.position, "block": r.block, "treatment": r.treatment}
            for r in self.runs
        ]

    @_equation("EQ-MEAS-DOE-016")
    def blocks_in_run_order(self) -> tuple[tuple[str, ...], ...]:
        """Return the treatments of each block in the order they are run.

        Returns:
            One tuple per physical block, blocks in declared order.

        References:
            [EQ-MEAS-DOE-016]. No mathematical equation is evaluated.

        """
        return tuple(
            tuple(r.treatment for r in self.runs if r.block == label)
            for label in self.block_labels
        )


@_equation("EQ-MEAS-DOE-016")
@_source("REF-FISHER-1930", where=None, relation="background")
@_source(
    "REF-MONTGOMERY-2017",
    where="9th edition, Section 4.4",
    review="locator_checked",
    relation="background",
)
@_scientific_method(
    "uncertis.randomized_bibd",
    operation="measurement.design.balanced_incomplete_block_randomization",
)
def randomized_bibd(
    design: BalancedIncompleteBlockDesign,
    seed: int,
    *,
    treatments: Sequence[str] | None = None,
    block_labels: Sequence[str] | None = None,
) -> BibdPlan:
    """Randomize a BIBD: blocks, treatment labels and the order inside blocks.

    Three independent seeded Fisher-Yates permutations (child streams
    ``treatments``, ``blocks`` and ``order/<block label>``) give the
    label of each standard symbol, the standard block run in each physical
    block, and the run order inside each block [EQ-MEAS-DOE-016]. Relabelling
    and permuting blocks keeps the pair concurrence, so the plan is a BIBD.

    Args:
        design: The standard design.
        seed: Non-negative integer seed chosen before any outcome.
        treatments: ``v`` distinct treatment labels; default
            ``T1 .. Tv``.
        block_labels: ``b`` distinct physical block labels; default
            ``B1 .. Bb``.

    Returns:
        The plan and its record.

    Raises:
        TypeError: If the seed is not an integer.
        ValueError: If the label counts do not match the design.

    References:
        [EQ-MEAS-DOE-016], [REF-FISHER-1930], [REF-MONTGOMERY-2017].

    """
    p = design.parameters
    labels = _checked_labels(
        treatments if treatments is not None else [f"T{i + 1}" for i in range(p.v)],
        "treatments",
        2,
    )
    blabels = _checked_labels(
        block_labels if block_labels is not None else [f"B{j + 1}" for j in range(p.b)],
        "blocks",
        1,
    )
    if len(labels) != p.v or len(blabels) != p.b:
        raise ValueError(f"the design needs {p.v} treatments and {p.b} blocks")
    root = RandomStream(_checked_seed(seed))
    sigma = _shuffled(range(p.v), root.child("treatments").generator())
    pi = _shuffled(range(p.b), root.child("blocks").generator())
    runs: list[BibdRun] = []
    for j, label in enumerate(blabels):
        members = [labels[sigma[s]] for s in design.blocks[pi[j]]]
        for t in _shuffled(members, root.child("order", label).generator()):
            runs.append(BibdRun(len(runs), label, t))
    params = {
        "block_labels": list(blabels),
        "blocks": [list(b) for b in design.blocks],
        "treatments": list(labels),
        "v": p.v,
    }
    record = RandomizationRecord.create(
        METHOD_BIBD, seed, params, [(r.block, r.treatment) for r in runs]
    )
    return BibdPlan(
        design, labels, blabels, tuple(pi), tuple(sigma), tuple(runs), record
    )


# ---------------------------------------------------------------- analysis


@dataclass(frozen=True)
class BibdAnova:
    """Intrablock analysis of a balanced incomplete block design.

    Attributes:
        parameters: ``(v, b, r, k, lambda)``.
        efficiency: ``lambda v / (r k)``.
        treatments: Treatment labels in order of first appearance.
        grand_mean: Mean of all ``b k`` responses.
        treatment_totals: Raw total of each treatment.
        block_totals: Total of each block.
        adjusted_totals: ``Q_i = T_i - (1/k) sum_j n_ij B_j``.
        treatment_effects: ``tau_i = k Q_i / (lambda v)``, summing to zero.
        adjusted_means: ``grand_mean + tau_i``.
        unadjusted_means: Raw treatment means (biased by blocks).
        ss_total: Total sum of squares.
        ss_blocks: Block sum of squares, unadjusted.
        ss_treatments: Treatment sum of squares adjusted for blocks.
        ss_error: Residual sum of squares.
        df_blocks: ``b - 1``.
        df_treatments: ``v - 1``.
        df_error: ``b k - b - v + 1``.
        ms_treatments: Adjusted treatment mean square.
        ms_error: Error mean square.
        f_treatments: ``ms_treatments / ms_error``.
        p_value: Upper-tail probability of ``f_treatments``.
        se_difference: Standard error of a difference of two treatment
            effects, ``sqrt(2 k MS_E / (lambda v))``.

    References:
        [EQ-MEAS-DOE-017].

    """

    parameters: BibdParameters
    efficiency: float
    treatments: tuple[str, ...]
    grand_mean: float
    treatment_totals: tuple[float, ...]
    block_totals: tuple[float, ...]
    adjusted_totals: tuple[float, ...]
    treatment_effects: tuple[float, ...]
    adjusted_means: tuple[float, ...]
    unadjusted_means: tuple[float, ...]
    ss_total: float
    ss_blocks: float
    ss_treatments: float
    ss_error: float
    df_blocks: int
    df_treatments: int
    df_error: int
    ms_treatments: float
    ms_error: float
    f_treatments: float
    p_value: float
    se_difference: float


@_equation("EQ-MEAS-DOE-017")
@_source(
    "REF-MONTGOMERY-2017",
    where="9th edition, Section 4.4",
    review="locator_checked",
    relation="background",
)
@_scientific_method(
    "uncertis.analyze_bibd", operation="measurement.design.incomplete_block_anova"
)
def analyze_bibd(
    blocks: Sequence[Sequence[str]], response: Sequence[Sequence[float]]
) -> BibdAnova:
    """Analyse a balanced incomplete block design by the intrablock method.

    With treatment totals ``T_i``, block totals ``B_j``, incidence
    ``n_ij`` and grand total ``G`` over ``N = b k`` runs,
    ``Q_i = T_i - (1/k) sum_j n_ij B_j``, ``tau_i = k Q_i / (lambda v)``,
    ``SS_Trt(adj) = k sum_i Q_i^2 / (lambda v)``,
    ``SS_B = sum_j B_j^2 / k - G^2 / N`` and
    ``SS_E = SS_T - SS_B - SS_Trt(adj)`` on ``N - b - v + 1`` degrees of
    freedom [EQ-MEAS-DOE-017]. Adjusted means are the grand mean plus
    ``tau_i``.

    Args:
        blocks: Treatment labels of each block.
        response: Responses aligned with ``blocks``.

    Returns:
        The decomposition, adjusted means, efficiency factor and the F
        test of treatments.

    Raises:
        ValueError: If the blocks are not a BIBD, the shapes differ, a
            response is not finite, or no error degrees of freedom remain.

    References:
        [EQ-MEAS-DOE-017], [REF-MONTGOMERY-2017].

    """
    labels = [[str(t) for t in block] for block in blocks]
    found = check_bibd(labels)
    if not found.is_bibd:
        raise ValueError("not a BIBD: " + "; ".join(found.violations))
    if len(response) != len(labels) or any(
        len(y) != len(b) for y, b in zip(response, labels, strict=True)
    ):
        raise ValueError("response must have the same shape as the blocks")
    y = [[require_finite_real(v, name="response") for v in row] for row in response]
    v, b, r, k, lam = (
        found.treatments,
        found.blocks,
        found.replication,
        found.block_size,
        found.concurrence,
    )
    n_runs = b * k
    df_e = n_runs - b - v + 1
    if df_e <= 0:
        raise ValueError("no error degrees of freedom remain")
    order: list[str] = []
    for block in labels:
        for t in block:
            if t not in order:
                order.append(t)
    totals = dict.fromkeys(order, 0.0)
    for block, row in zip(labels, y, strict=True):
        for t, value in zip(block, row, strict=True):
            totals[t] += value
    block_totals = [math.fsum(row) for row in y]
    grand_total = math.fsum(block_totals)
    q = []
    for t in order:
        in_block = math.fsum(
            block_totals[j] for j, block in enumerate(labels) if t in block
        )
        q.append(totals[t] - in_block / k)
    tau = [k * qi / (lam * v) for qi in q]
    grand = grand_total / n_runs
    correction = grand_total**2 / n_runs
    ss_total = math.fsum(value * value for row in y for value in row) - correction
    ss_blocks = math.fsum(bt * bt for bt in block_totals) / k - correction
    ss_trt = k * math.fsum(qi * qi for qi in q) / (lam * v)
    ss_error = max(ss_total - ss_blocks - ss_trt, 0.0)
    ms_t = ss_trt / (v - 1)
    ms_e = ss_error / df_e
    if ms_e > 0.0:
        f_stat = ms_t / ms_e
        p_value = f_sf(f_stat, v - 1, df_e)
    elif ms_t > 0.0:
        f_stat, p_value = math.inf, 0.0
    else:
        f_stat, p_value = math.nan, 1.0
    return BibdAnova(
        parameters=BibdParameters(v, b, r, k, lam),
        efficiency=lam * v / (r * k),
        treatments=tuple(order),
        grand_mean=grand,
        treatment_totals=tuple(totals[t] for t in order),
        block_totals=tuple(block_totals),
        adjusted_totals=tuple(q),
        treatment_effects=tuple(tau),
        adjusted_means=tuple(grand + ti for ti in tau),
        unadjusted_means=tuple(totals[t] / r for t in order),
        ss_total=ss_total,
        ss_blocks=ss_blocks,
        ss_treatments=ss_trt,
        ss_error=ss_error,
        df_blocks=b - 1,
        df_treatments=v - 1,
        df_error=df_e,
        ms_treatments=ms_t,
        ms_error=ms_e,
        f_treatments=f_stat,
        p_value=p_value,
        se_difference=math.sqrt(2.0 * k * ms_e / (lam * v)),
    )


@_equation("EQ-MEAS-DOE-017")
@_scientific_method(
    "uncertis.analyze_bibd_plan",
    operation="measurement.design.bibd_intrablock_analysis",
)
def analyze_bibd_plan(
    plan: BibdPlan, response_by_position: Sequence[float]
) -> BibdAnova:
    """Analyse responses recorded in the execution order of a plan.

    Args:
        plan: The randomized plan.
        response_by_position: One response per run, in execution order.

    Returns:
        The intrablock analysis, see :func:`analyze_bibd`.

    Raises:
        ValueError: If the number of responses differs from the number of
            runs.

    References:
        [EQ-MEAS-DOE-017].

    """
    if len(response_by_position) != len(plan.runs):
        raise ValueError("one response per run is required")
    blocks = plan.blocks_in_run_order()
    responses: list[list[float]] = []
    cursor = 0
    for block in blocks:
        responses.append(list(response_by_position[cursor : cursor + len(block)]))
        cursor += len(block)
    return analyze_bibd(blocks, responses)


# ======================================================================
# Graeco-Latin squares
# ======================================================================

_GF4_REDUCTION = 0b111


@_equation("EQ-MEAS-DOE-018")
def _gf4_multiply(a: int, b: int) -> int:
    """Multiply two elements of GF(4) = GF(2)[x] / (x^2 + x + 1).

    Args:
        a: Element ``0 .. 3`` read as the polynomial with those bits.
        b: Element ``0 .. 3``.

    Returns:
        The product, reduced modulo ``x^2 + x + 1``.

    References:
        [EQ-MEAS-DOE-018]. No other equation is evaluated.

    """
    product = 0
    for bit in range(2):
        if (b >> bit) & 1:
            product ^= a << bit
    if product & 0b100:
        product ^= _GF4_REDUCTION
    return product


@_equation("EQ-MEAS-DOE-018")
@_source(
    "REF-MONTGOMERY-2017",
    where="9th edition, Section 4.3",
    review="locator_checked",
    relation="background",
)
@_scientific_method(
    "uncertis.orthogonal_latin_squares",
    operation="measurement.design.orthogonal_latin_square_pair",
)
def orthogonal_latin_squares(n: int) -> tuple[Square, Square]:
    """Return two orthogonal Latin squares of order ``n``.

    For an odd prime ``n`` the squares are ``L_1(i, j) = (i + j) mod n`` and
    ``L_2(i, j) = (2 i + j) mod n``; for ``n = 4`` they are
    ``L_c(i, j) = c i + j`` over GF(4) with ``c = 2`` and ``c = 3``, where
    addition is bitwise exclusive or [EQ-MEAS-DOE-018]. The pair is checked
    to be orthogonal before it is returned.

    Args:
        n: Order; an odd prime or 4.

    Returns:
        Two Latin squares with symbols ``0 .. n - 1``.

    Raises:
        TypeError: If ``n`` is not an integer.
        ValueError: If no pair exists (``n = 2`` and ``n = 6``), or the
            order is not supported by a construction here.

    References:
        [EQ-MEAS-DOE-018], [REF-MONTGOMERY-2017].

    """
    _check_int(n, "n")
    if n in (2, 6):
        raise ValueError(
            f"no pair of orthogonal Latin squares of order {n} exists, so there "
            "is no Graeco-Latin square of this order"
        )
    if n == 4:
        first = tuple(
            tuple(_gf4_multiply(2, i) ^ j for j in range(4)) for i in range(4)
        )
        second = tuple(
            tuple(_gf4_multiply(3, i) ^ j for j in range(4)) for i in range(4)
        )
    elif n >= 3 and _is_prime(n):
        first = tuple(tuple((i + j) % n for j in range(n)) for i in range(n))
        second = tuple(tuple((2 * i + j) % n for j in range(n)) for i in range(n))
    else:
        raise ValueError(
            f"order {n} is not supported: only odd primes and 4 are constructed"
        )
    if not is_graeco_latin_square(first, second):
        raise RuntimeError("the constructed squares are not orthogonal")
    return first, second


@_equation("EQ-MEAS-DOE-018")
@_scientific_method(
    "uncertis.is_graeco_latin_square",
    operation="measurement.design.graeco_latin_verification",
)
def is_graeco_latin_square(
    latin: Sequence[Sequence[Hashable]], greek: Sequence[Sequence[Hashable]]
) -> bool:
    """Return whether two squares are Latin and orthogonal to each other.

    Args:
        latin: First square.
        greek: Second square.

    Returns:
        ``True`` when both are Latin squares of the same order and the
        ``n^2`` pairs of symbols (Latin, Greek) are all distinct.

    References:
        [EQ-MEAS-DOE-018]. No mathematical equation is evaluated.

    """
    n = len(latin)
    if not is_latin_square(latin) or not is_latin_square(greek) or len(greek) != n:
        return False
    pairs = {(latin[i][j], greek[i][j]) for i in range(n) for j in range(n)}
    return len(pairs) == n * n


@dataclass(frozen=True)
class GraecoLatinPlan:
    """Randomized Graeco-Latin square with its record.

    Args:
        latin: Rows of Latin treatment labels.
        greek: Rows of Greek treatment labels.
        latin_labels: The Latin labels.
        greek_labels: The Greek labels.
        record: The randomization record; its order holds cells
            ``"latin/greek"``.

    References:
        [EQ-MEAS-DOE-018].

    """

    latin: tuple[tuple[str, ...], ...]
    greek: tuple[tuple[str, ...], ...]
    latin_labels: tuple[str, ...]
    greek_labels: tuple[str, ...]
    record: RandomizationRecord


@_equation("EQ-MEAS-DOE-018")
@_source("REF-FISHER-1930", where=None, relation="background")
@_source(
    "REF-MONTGOMERY-2017",
    where="9th edition, Section 4.3",
    review="locator_checked",
    relation="background",
)
@_scientific_method(
    "uncertis.randomized_graeco_latin",
    operation="measurement.design.graeco_latin_square_randomization",
)
def randomized_graeco_latin(
    latin_labels: Sequence[str] | int,
    seed: int,
    *,
    greek_labels: Sequence[str] | None = None,
) -> GraecoLatinPlan:
    """Randomize a Graeco-Latin square.

    The standard pair of :func:`orthogonal_latin_squares` has its rows,
    columns, Latin symbols and Greek symbols permuted by four independent
    seeded Fisher-Yates permutations; permutations keep orthogonality
    [EQ-MEAS-DOE-018].

    Args:
        latin_labels: Latin treatment labels, or an order ``n`` giving
            ``L1 .. Ln``.
        seed: Non-negative integer seed chosen before any outcome.
        greek_labels: Greek treatment labels (same count, distinct); default
            ``G1 .. Gn``. Labels must not contain ``/``.

    Returns:
        The plan and its record.

    Raises:
        TypeError: If the seed or the order is not an integer.
        ValueError: If the order is 2 or 6 (no pair exists), unsupported, or
            the labels are invalid.

    References:
        [EQ-MEAS-DOE-018], [REF-FISHER-1930], [REF-MONTGOMERY-2017].

    """
    if isinstance(latin_labels, int):
        n = _check_int(latin_labels, "order")
        first, second = orthogonal_latin_squares(n)
        lat = tuple(f"L{i + 1}" for i in range(n))
    else:
        lat = _checked_labels(latin_labels, "latin labels", 2)
        n = len(lat)
        first, second = orthogonal_latin_squares(n)
    gre = _checked_labels(
        greek_labels if greek_labels is not None else [f"G{i + 1}" for i in range(n)],
        "greek labels",
        2,
    )
    if len(gre) != n:
        raise ValueError("Latin and Greek labels must have the same count")
    if any("/" in s for s in (*lat, *gre)):
        raise ValueError("labels must not contain '/'")
    root = RandomStream(_checked_seed(seed))
    rho = _shuffled(range(n), root.child("rows").generator())
    gamma = _shuffled(range(n), root.child("columns").generator())
    sl = _shuffled(range(n), root.child("latin").generator())
    sg = _shuffled(range(n), root.child("greek").generator())
    latin = tuple(
        tuple(lat[sl[first[rho[i]][gamma[j]]]] for j in range(n)) for i in range(n)
    )
    greek = tuple(
        tuple(gre[sg[second[rho[i]][gamma[j]]]] for j in range(n)) for i in range(n)
    )
    if not is_graeco_latin_square(latin, greek):
        raise RuntimeError("the permuted squares are not orthogonal Latin squares")
    cells = [[f"{latin[i][j]}/{greek[i][j]}" for j in range(n)] for i in range(n)]
    record = RandomizationRecord.create(
        METHOD_GRAECO_LATIN,
        seed,
        {"greek_labels": list(gre), "latin_labels": list(lat)},
        cells,
    )
    return GraecoLatinPlan(latin, greek, lat, gre, record)


@dataclass(frozen=True)
class GraecoLatinAnova:
    """Analysis of variance of a Graeco-Latin square.

    Attributes:
        n: Order.
        grand_mean: Mean of the ``n^2`` responses.
        latin_labels: Latin symbols in order of first appearance.
        greek_labels: Greek symbols in order of first appearance.
        latin_means: Mean of each Latin treatment.
        greek_means: Mean of each Greek treatment.
        ss_rows: Row sum of squares.
        ss_columns: Column sum of squares.
        ss_latin: Latin treatment sum of squares.
        ss_greek: Greek treatment sum of squares.
        ss_error: Residual sum of squares.
        ss_total: Total sum of squares.
        df_effect: ``n - 1`` for each of the four effects.
        df_error: ``(n - 1)(n - 3)``.
        f_latin: F statistic of the Latin treatments.
        p_latin: Its upper-tail probability.
        f_greek: F statistic of the Greek treatments.
        p_greek: Its upper-tail probability.

    References:
        [EQ-MEAS-DOE-019].

    """

    n: int
    grand_mean: float
    latin_labels: tuple[str, ...]
    greek_labels: tuple[str, ...]
    latin_means: tuple[float, ...]
    greek_means: tuple[float, ...]
    ss_rows: float
    ss_columns: float
    ss_latin: float
    ss_greek: float
    ss_error: float
    ss_total: float
    df_effect: int
    df_error: int
    f_latin: float
    p_latin: float
    f_greek: float
    p_greek: float


@_equation("EQ-MEAS-DOE-019")
@_source(
    "REF-MONTGOMERY-2017",
    where="9th edition, Section 4.3",
    review="locator_checked",
    relation="background",
)
@_scientific_method(
    "uncertis.analyze_graeco_latin_square",
    operation="measurement.design.graeco_latin_anova",
)
def analyze_graeco_latin_square(
    latin: Sequence[Sequence[str | int]],
    greek: Sequence[Sequence[str | int]],
    response: Sequence[Sequence[float]],
) -> GraecoLatinAnova:
    """Split the total sum of squares of a Graeco-Latin square response.

    With ``S(g)`` the sum of squares of the group totals of a classification
    divided by ``n`` minus ``G^2 / n^2``, the model is additive in rows,
    columns, Latin and Greek treatments:
    ``SS_E = SS_T - SS_R - SS_C - SS_L - SS_G`` on ``(n - 1)(n - 3)``
    degrees of freedom [EQ-MEAS-DOE-019].

    Args:
        latin: Latin treatment of each cell.
        greek: Greek treatment of each cell.
        response: ``n x n`` responses aligned with the cells.

    Returns:
        The decomposition and the two treatment F tests.

    Raises:
        ValueError: If the squares are not orthogonal Latin squares, the
            order is below 4 (no error degrees of freedom), the shapes
            differ or a response is not finite.

    References:
        [EQ-MEAS-DOE-019], [REF-MONTGOMERY-2017].

    """
    if not is_graeco_latin_square(latin, greek):
        raise ValueError("latin and greek are not orthogonal Latin squares")
    n = len(latin)
    if n < 4:
        raise ValueError("a Graeco-Latin square needs n >= 4 for an error estimate")
    if len(response) != n or any(len(r) != n for r in response):
        raise ValueError("response must have the same shape as the squares")
    y = [[require_finite_real(v, name="response") for v in row] for row in response]
    grand_total = math.fsum(math.fsum(row) for row in y)
    grand = grand_total / (n * n)

    def effect_ss(groups: dict[str, float]) -> float:
        """Return ``n sum (group mean - grand mean)^2`` for group totals.

        Args:
            groups: Total of the ``n`` responses of each group.

        Returns:
            The sum of squares of the classification.

        References:
            [EQ-MEAS-DOE-019].

        """
        return n * math.fsum((total / n - grand) ** 2 for total in groups.values())

    rows = {str(i): math.fsum(y[i]) for i in range(n)}
    cols = {str(j): math.fsum(y[i][j] for i in range(n)) for j in range(n)}
    lat_t: dict[str, float] = {}
    gre_t: dict[str, float] = {}
    for i in range(n):
        for j in range(n):
            lat_t[str(latin[i][j])] = lat_t.get(str(latin[i][j]), 0.0) + y[i][j]
            gre_t[str(greek[i][j])] = gre_t.get(str(greek[i][j]), 0.0) + y[i][j]
    ss_r, ss_c = effect_ss(rows), effect_ss(cols)
    ss_l, ss_g = effect_ss(lat_t), effect_ss(gre_t)
    ss_tot = math.fsum((v - grand) ** 2 for row in y for v in row)
    ss_e = max(ss_tot - ss_r - ss_c - ss_l - ss_g, 0.0)
    df, df_e = n - 1, (n - 1) * (n - 3)
    ms_e = ss_e / df_e

    def test(ss: float) -> tuple[float, float]:
        """Return the F statistic and p value of one treatment effect.

        Args:
            ss: Sum of squares of the effect on ``n - 1`` degrees of freedom.

        Returns:
            ``(F, p)``; infinite ``F`` when the error mean square is zero.

        References:
            [EQ-MEAS-DOE-019].

        """
        ms = ss / df
        if ms_e > 0.0:
            return ms / ms_e, f_sf(ms / ms_e, df, df_e)
        return (math.inf, 0.0) if ms > 0.0 else (math.nan, 1.0)

    f_l, p_l = test(ss_l)
    f_g, p_g = test(ss_g)
    return GraecoLatinAnova(
        n=n,
        grand_mean=grand,
        latin_labels=tuple(lat_t),
        greek_labels=tuple(gre_t),
        latin_means=tuple(t / n for t in lat_t.values()),
        greek_means=tuple(t / n for t in gre_t.values()),
        ss_rows=ss_r,
        ss_columns=ss_c,
        ss_latin=ss_l,
        ss_greek=ss_g,
        ss_error=ss_e,
        ss_total=ss_tot,
        df_effect=df,
        df_error=df_e,
        f_latin=f_l,
        p_latin=p_l,
        f_greek=f_g,
        p_greek=p_g,
    )


# ======================================================================
# Constrained mixtures
# ======================================================================


@_equation("EQ-MEAS-DOE-020")
def _exact(value: float | int | Fraction, name: str) -> Fraction:
    """Convert a bound to an exact fraction.

    A float is read through its shortest decimal representation, so ``0.1``
    means one tenth.

    Args:
        value: Bound as an int, a float or a ``Fraction``.
        name: Name used in messages.

    Returns:
        The exact rational value.

    Raises:
        TypeError: If ``value`` is a bool or not a real number.
        ValueError: If it is not finite.

    References:
        [EQ-MEAS-DOE-020]. No other equation is evaluated.

    """
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real number")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    x = require_finite_real(value, name=name)
    return Fraction(repr(x))


@dataclass(frozen=True)
class MixtureFeasibility:
    """Feasibility of bounds on mixture components.

    Args:
        feasible: ``True`` when the region ``{L <= x <= U, sum x = 1}`` is
            not empty.
        messages: One sentence per violated condition.
        lower: The stated lower bounds.
        upper: The stated upper bounds.
        effective_lower: Lower bounds tightened by the others,
            ``max(L_i, 1 - sum_{j != i} U_j)``.
        effective_upper: Upper bounds tightened by the others,
            ``min(U_i, 1 - sum_{j != i} L_j)``.

    References:
        [EQ-MEAS-DOE-020]. No mathematical equation is evaluated.

    """

    feasible: bool
    messages: tuple[str, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    effective_lower: tuple[float, ...]
    effective_upper: tuple[float, ...]


@_equation("EQ-MEAS-DOE-020")
def _bounds(
    lower: Sequence[float | int | Fraction], upper: Sequence[float | int | Fraction]
) -> tuple[list[Fraction], list[Fraction]]:
    """Validate and convert the bounds to exact fractions.

    Args:
        lower: Lower bounds.
        upper: Upper bounds.

    Returns:
        The two lists of fractions.

    Raises:
        ValueError: If the lengths differ, fewer than two or more than 14
            components are given, or a bound lies outside ``[0, 1]`` or
            ``lower > upper``.

    References:
        [EQ-MEAS-DOE-020]. No other equation is evaluated.

    """
    if len(lower) != len(upper):
        raise ValueError("lower and upper must have the same length")
    q = len(lower)
    if not 2 <= q <= _MAX_MIXTURE_COMPONENTS:
        raise ValueError(f"2 to {_MAX_MIXTURE_COMPONENTS} components are supported")
    lo = [_exact(v, "lower bound") for v in lower]
    hi = [_exact(v, "upper bound") for v in upper]
    for i, (a, b) in enumerate(zip(lo, hi, strict=True)):
        if not 0 <= a <= b <= 1:
            raise ValueError(f"component {i}: need 0 <= lower <= upper <= 1")
    return lo, hi


@_equation("EQ-MEAS-DOE-020")
@_source("REF-CORNELL-2002", where=None, relation="background")
@_scientific_method(
    "uncertis.constrained_mixture_feasibility",
    operation="measurement.design.bounded_mixture_feasibility",
)
def constrained_mixture_feasibility(
    lower: Sequence[float | int | Fraction], upper: Sequence[float | int | Fraction]
) -> MixtureFeasibility:
    """Check that bounds on mixture components leave a non-empty region.

    The region ``{x : L_i <= x_i <= U_i, sum_i x_i = 1}`` is non-empty
    exactly when ``sum L_i <= 1 <= sum U_i``; the bounds are also reported
    after tightening each by the others [EQ-MEAS-DOE-020]. Arithmetic is
    exact: floats are read as their shortest decimal.

    Args:
        lower: Lower bound of each component.
        upper: Upper bound of each component.

    Returns:
        The verdict with a message per violated condition.

    Raises:
        ValueError: If the bounds are malformed (see the module notes).

    References:
        [EQ-MEAS-DOE-020], [REF-CORNELL-2002].

    """
    lo, hi = _bounds(lower, upper)
    sum_lo, sum_hi = sum(lo, Fraction(0)), sum(hi, Fraction(0))
    messages: list[str] = []
    if sum_lo > 1:
        messages.append(f"the lower bounds sum to {float(sum_lo):g}, above 1")
    if sum_hi < 1:
        messages.append(f"the upper bounds sum to {float(sum_hi):g}, below 1")
    eff_lo = [max(a, 1 - (sum_hi - b)) for a, b in zip(lo, hi, strict=True)]
    eff_hi = [min(b, 1 - (sum_lo - a)) for a, b in zip(lo, hi, strict=True)]
    return MixtureFeasibility(
        not messages,
        tuple(messages),
        tuple(float(a) for a in lo),
        tuple(float(b) for b in hi),
        tuple(float(a) for a in eff_lo),
        tuple(float(b) for b in eff_hi),
    )


@_equation("EQ-MEAS-DOE-020")
def _vertices(lo: list[Fraction], hi: list[Fraction]) -> list[tuple[Fraction, ...]]:
    """Enumerate the extreme vertices of a feasible bounded mixture region.

    For each component taken as free, the other ``q - 1`` are set to their
    lower or upper bound in every combination and the free one is the
    remainder; the point is kept when the remainder is within its bounds.

    Args:
        lo: Lower bounds.
        hi: Upper bounds.

    Returns:
        Distinct vertices in lexicographic order.

    References:
        [EQ-MEAS-DOE-020].

    """
    q = len(lo)
    found: set[tuple[Fraction, ...]] = set()
    for free in range(q):
        others = [i for i in range(q) if i != free]
        for choice in itertools.product((0, 1), repeat=q - 1):
            point = [Fraction(0)] * q
            for i, side in zip(others, choice, strict=True):
                point[i] = hi[i] if side else lo[i]
            point[free] = 1 - sum((point[i] for i in others), Fraction(0))
            if lo[free] <= point[free] <= hi[free]:
                found.add(tuple(point))
    return sorted(found)


@_equation("EQ-MEAS-DOE-021")
def _affine_dimension(points: Sequence[Sequence[Fraction]]) -> int:
    """Return the dimension of the affine hull of exact points.

    Args:
        points: Points with exact coordinates.

    Returns:
        The rank of the differences from the first point.

    References:
        [EQ-MEAS-DOE-021]. No other equation is evaluated.

    """
    if not points:
        return -1
    base = points[0]
    rows = [[a - b for a, b in zip(p, base, strict=True)] for p in points[1:]]
    rank = 0
    ncols = len(base)
    for col in range(ncols):
        pivot = next((i for i in range(rank, len(rows)) if rows[i][col] != 0), None)
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        for i in range(len(rows)):
            if i != rank and rows[i][col] != 0:
                factor = rows[i][col] / rows[rank][col]
                rows[i] = [
                    a - factor * b for a, b in zip(rows[i], rows[rank], strict=True)
                ]
        rank += 1
    return rank


@dataclass(frozen=True)
class FaceCentroid:
    """Centroid of a facet of a constrained mixture region.

    Args:
        component: Index of the component held at a bound on the facet.
        side: ``"lower"`` or ``"upper"``.
        n_vertices: Number of extreme vertices on the facet.
        centroid: Average of those vertices.

    References:
        [EQ-MEAS-DOE-021]. No mathematical equation is evaluated.

    """

    component: int
    side: str
    n_vertices: int
    centroid: tuple[float, ...]


@dataclass(frozen=True)
class ConstrainedMixtureDesign:
    """Extreme vertices and centroids of a constrained mixture region.

    Args:
        lower: Lower bounds.
        upper: Upper bounds.
        vertices: Extreme vertices as proportion rows, lexicographic.
        vertices_exact: The same vertices as exact fractions.
        dimension: Dimension of the region (at most ``q - 1``).
        overall_centroid: Average of all extreme vertices.
        facet_centroids: Average of the vertices of each facet.

    References:
        [EQ-MEAS-DOE-020], [EQ-MEAS-DOE-021].

    """

    lower: tuple[float, ...]
    upper: tuple[float, ...]
    vertices: tuple[tuple[float, ...], ...]
    vertices_exact: tuple[tuple[Fraction, ...], ...]
    dimension: int
    overall_centroid: tuple[float, ...]
    facet_centroids: tuple[FaceCentroid, ...]

    @_equation("EQ-MEAS-DOE-021")
    def design_points(self) -> tuple[tuple[float, ...], ...]:
        """Return the vertices, the facet centroids and the overall centroid.

        Returns:
            Distinct points, the usual candidate set of an extreme-vertices
            design.

        References:
            [EQ-MEAS-DOE-021]. No mathematical equation is evaluated.

        """
        points = list(self.vertices)
        for f in self.facet_centroids:
            if f.centroid not in points:
                points.append(f.centroid)
        if self.overall_centroid not in points:
            points.append(self.overall_centroid)
        return tuple(points)


@_equation("EQ-MEAS-DOE-020")
@_equation("EQ-MEAS-DOE-021")
@_source("REF-CORNELL-2002", where=None, relation="background")
@_scientific_method(
    "uncertis.constrained_mixture_design",
    operation="measurement.design.bounded_mixture_extreme_vertices",
)
def constrained_mixture_design(
    lower: Sequence[float | int | Fraction], upper: Sequence[float | int | Fraction]
) -> ConstrainedMixtureDesign:
    """Build the extreme vertices and centroids of a bounded mixture region.

    Extreme vertices are found by setting ``q - 1`` components to a bound
    and taking the last as the remainder, keeping the points that respect
    its bounds [EQ-MEAS-DOE-020]. The overall centroid is the average of the
    vertices and the centroid of a facet ``x_i = L_i`` or ``x_i = U_i`` the
    average of its vertices [EQ-MEAS-DOE-021]. Facets are the faces one
    dimension below the region; edge and lower-dimensional face centroids
    are not generated.

    Args:
        lower: Lower bound of each component, in ``[0, 1]``.
        upper: Upper bound of each component.

    Returns:
        The design.

    Raises:
        ValueError: If the bounds are malformed or the region is empty
            (the message names the violated condition).

    References:
        [EQ-MEAS-DOE-020], [EQ-MEAS-DOE-021], [REF-CORNELL-2002].

    """
    verdict = constrained_mixture_feasibility(lower, upper)
    if not verdict.feasible:
        raise ValueError("infeasible mixture bounds: " + "; ".join(verdict.messages))
    lo, hi = _bounds(lower, upper)
    verts = _vertices(lo, hi)
    q = len(lo)
    dim = _affine_dimension(verts)
    centroid = tuple(sum(v[i] for v in verts) / len(verts) for i in range(q))
    faces: list[FaceCentroid] = []
    seen: set[frozenset[tuple[Fraction, ...]]] = set()
    for i in range(q):
        for side, bound in (("lower", lo[i]), ("upper", hi[i])):
            on_face = [v for v in verts if v[i] == bound]
            key = frozenset(on_face)
            if key in seen or not on_face or _affine_dimension(on_face) != dim - 1:
                continue
            seen.add(key)
            mean = tuple(
                float(sum(v[c] for v in on_face) / len(on_face)) for c in range(q)
            )
            faces.append(FaceCentroid(i, side, len(on_face), mean))
    return ConstrainedMixtureDesign(
        verdict.lower,
        verdict.upper,
        tuple(tuple(float(x) for x in v) for v in verts),
        tuple(verts),
        dim,
        tuple(float(c) for c in centroid),
        tuple(faces),
    )


@_equation("EQ-MEAS-DOE-020")
@_source("REF-CORNELL-2002", where=None, relation="background")
@_scientific_method(
    "uncertis.extreme_vertices", operation="measurement.design.bounded_mixture_vertices"
)
def extreme_vertices(
    lower: Sequence[float | int | Fraction], upper: Sequence[float | int | Fraction]
) -> tuple[tuple[float, ...], ...]:
    """Return the extreme vertices of a bounded mixture region.

    Args:
        lower: Lower bound of each component.
        upper: Upper bound of each component.

    Returns:
        Proportion rows summing to one, lexicographic order.

    Raises:
        ValueError: If the bounds are malformed or infeasible.

    References:
        [EQ-MEAS-DOE-020], [REF-CORNELL-2002].

    """
    return constrained_mixture_design(lower, upper).vertices


# ======================================================================
# Run sheets
# ======================================================================

_SHEET_TAIL = ("actual_setting", "response", "notes")


@_equation("EQ-MEAS-DOE-016")
@_equation("EQ-MEAS-DOE-018")
@_equation("EQ-MEAS-DOE-022")
def reproduce_blocks_ext_randomization(
    record: RandomizationRecord,
) -> RandomizationRecord:
    """Regenerate a BIBD or Graeco-Latin record from its seed and parameters.

    Only the two generators of this module run; nothing stored in the record
    is executed.

    Args:
        record: A record whose method is :data:`METHOD_BIBD` or
            :data:`METHOD_GRAECO_LATIN`.

    Returns:
        A new record built from the method, seed and parameters.

    Raises:
        ValueError: If the method is not one of the two or a parameter is
            missing.

    References:
        [EQ-MEAS-DOE-016], [EQ-MEAS-DOE-018], [EQ-MEAS-DOE-022].

    """
    p = record.parameters
    try:
        if record.method == METHOD_BIBD:
            design = BalancedIncompleteBlockDesign(
                p["v"], tuple(tuple(b) for b in p["blocks"])
            )
            return randomized_bibd(
                design,
                record.seed,
                treatments=p["treatments"],
                block_labels=p["block_labels"],
            ).record
        if record.method == METHOD_GRAECO_LATIN:
            return randomized_graeco_latin(
                p["latin_labels"], record.seed, greek_labels=p["greek_labels"]
            ).record
    except KeyError as exc:
        raise ValueError(f"missing parameter {exc}") from exc
    raise ValueError(f"unknown randomization method {record.method!r}")


@_equation("EQ-MEAS-DOE-014")
@_equation("EQ-MEAS-DOE-022")
@_scientific_method(
    "uncertis.audit_blocks_ext_randomization",
    operation="measurement.design.randomization_audit",
)
def audit_blocks_ext_randomization(record: RandomizationRecord) -> bool:
    """Return whether a record is unedited and reproducible from its seed.

    The record may use a method of this module or one of
    :mod:`uncertis.measurement.design.blocking.protocols`.

    Args:
        record: The record to audit.

    Returns:
        ``True`` when the digest matches and regeneration gives the stored
        order.

    Raises:
        ValueError: If the method is unknown to both modules.

    References:
        [EQ-MEAS-DOE-014], [EQ-MEAS-DOE-022].

    """
    if record.method in (METHOD_BIBD, METHOD_GRAECO_LATIN):
        if not record.verify():
            return False
        return reproduce_blocks_ext_randomization(record).order == record.order
    return audit_randomization(record)


@_equation("EQ-MEAS-DOE-014")
@_equation("EQ-MEAS-DOE-022")
@_scientific_method(
    "uncertis.run_sheet_rows", operation="measurement.design.experiment_run_sheet"
)
def run_sheet_rows(protocol: ExperimentProtocol) -> tuple[tuple[str, ...], ...]:
    """Return the run sheet of a protocol as a header and data rows.

    Columns are ``protocol_fingerprint``, ``run``, the design columns of the
    randomization method, and the blanks ``actual_setting``, ``response``
    and ``notes`` to be filled during the experiment. Block plans give
    ``block`` and ``treatment`` in execution order; Latin squares give
    ``row``, ``column`` and ``treatment`` in row-major order (the square
    fixes no order inside it); Graeco-Latin squares give ``row``,
    ``column``, ``latin`` and ``greek`` [EQ-MEAS-DOE-022].

    Args:
        protocol: A protocol that carries a randomization record.

    Returns:
        The header row followed by one row per run, all text.

    Raises:
        ValueError: If the protocol has no randomization record, the record
            fails the audit (edited or not reproducible), or its method has
            no run sheet layout.

    References:
        [EQ-MEAS-DOE-022], [EQ-MEAS-DOE-014].

    """
    record = protocol.randomization
    if record is None:
        raise ValueError("the protocol has no randomization record to export")
    if not audit_blocks_ext_randomization(record):
        raise ValueError("the randomization record fails its audit")
    fingerprint = protocol.fingerprint()
    method = record.method
    header: tuple[str, ...]
    body: list[tuple[str, ...]] = []
    if method in ("randomized-complete-block/fisher-yates/v1", METHOD_BIBD):
        header = ("block", "treatment")
        body = [tuple(row) for row in record.order]
    elif method == "latin-square/cyclic-row-column-symbol/v1":
        header = ("row", "column", "treatment")
        for i, row in enumerate(record.order):
            for j, cell in enumerate(row):
                body.append((str(i + 1), str(j + 1), cell))
    elif method == METHOD_GRAECO_LATIN:
        header = ("row", "column", "latin", "greek")
        for i, row in enumerate(record.order):
            for j, cell in enumerate(row):
                latin, greek = cell.split("/")
                body.append((str(i + 1), str(j + 1), latin, greek))
    else:
        raise ValueError(f"no run sheet layout for method {method!r}")
    blanks = ("",) * len(_SHEET_TAIL)
    head = ("protocol_fingerprint", "run", *header, *_SHEET_TAIL)
    rows = [(fingerprint, str(n + 1), *cells, *blanks) for n, cells in enumerate(body)]
    return (head, *rows)


@_equation("EQ-MEAS-DOE-022")
@_scientific_method(
    "uncertis.run_sheet_csv", operation="measurement.design.run_sheet_export"
)
def run_sheet_csv(protocol: ExperimentProtocol) -> str:
    """Export the run sheet of a protocol as CSV text.

    Every row repeats the protocol fingerprint, so a sheet separated from
    its header can still be matched to the protocol. Fields are quoted by
    the standard :mod:`csv` writer and lines end in a line feed [EQ-MEAS-DOE-022].

    Args:
        protocol: A protocol that carries a randomization record.

    Returns:
        CSV text with a header row.

    Raises:
        ValueError: As :func:`run_sheet_rows`.

    References:
        [EQ-MEAS-DOE-022].

    """
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerows(run_sheet_rows(protocol))
    return buffer.getvalue()


@_equation("EQ-MEAS-DOE-022")
def _cell(text: str) -> str:
    """Escape text for a Markdown table cell.

    Args:
        text: Cell text.

    Returns:
        The text with pipes escaped and line breaks replaced by spaces.

    References:
        [EQ-MEAS-DOE-022]. No mathematical equation is evaluated.

    """
    return " ".join(text.split()).replace("|", "\\|")


@_equation("EQ-MEAS-DOE-022")
@_scientific_method(
    "uncertis.run_sheet_markdown", operation="measurement.design.run_sheet_export"
)
def run_sheet_markdown(protocol: ExperimentProtocol) -> str:
    """Export the run sheet of a protocol as Markdown text.

    The sheet opens with the protocol name, version, fingerprint,
    randomization method, seed and record digest, the response and the
    declared analysis, followed by the table of runs [EQ-MEAS-DOE-022].

    Args:
        protocol: A protocol that carries a randomization record.

    Returns:
        Markdown text ending in a newline.

    Raises:
        ValueError: As :func:`run_sheet_rows`.

    References:
        [EQ-MEAS-DOE-022].

    """
    rows = run_sheet_rows(protocol)
    record = protocol.randomization
    assert record is not None  # run_sheet_rows refused None
    lines = [
        f"# Run sheet: {_cell(protocol.name)}",
        "",
        f"- Protocol fingerprint: `{protocol.fingerprint()}`",
        f"- Protocol version: {protocol.version}",
        f"- Randomization method: `{record.method}`",
        f"- Seed: {record.seed}",
        f"- Randomization digest: `{record.digest}`",
        f"- Response: {_cell(protocol.response)}",
        f"- Declared analysis: {_cell(protocol.analysis)}",
        "",
    ]
    head, *body = rows
    lines.append("| " + " | ".join(_cell(h) for h in head[1:]) + " |")
    lines.append("|" + "|".join("---" for _ in head[1:]) + "|")
    for row in body:
        lines.append("| " + " | ".join(_cell(c) for c in row[1:]) + " |")
    return "\n".join(lines) + "\n"
