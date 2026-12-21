"""Blocked and Latin-square plans, protocol records and randomization audit.

A physical experiment is only as valid as the way its units were assigned
to treatments. This module generates two restricted-randomization plans and
records how they were generated so that the assignment can be audited and
reproduced:

* :func:`randomized_complete_block` puts every treatment (``r`` times) in
  every block and randomizes the order inside each block with a seeded
  Fisher-Yates shuffle [EQ-MEAS-DOE-011];
* :func:`randomized_latin_square` starts from the cyclic standard square
  and permutes its rows, columns and symbols with a seeded generator; the
  result is checked to be a Latin square [EQ-MEAS-DOE-012];
* :func:`analyze_latin_square` splits the total sum of squares of a
  response on a Latin square into row, column, treatment and error parts
  [EQ-MEAS-DOE-013].

:class:`ExperimentProtocol` states factors, levels, blocking, the
randomization restriction, the response and the declared analysis before
the data exist; :class:`RandomizationRecord` stores the seed, the method,
the generated order and a SHA-256 digest of the canonical JSON of all of
them. The digest of the protocol is its fingerprint, so a later amendment
is a new, versioned record and not a silent edit [EQ-MEAS-DOE-014].
:func:`audit_randomization` recomputes the digest and regenerates the order
from the seed and the parameters; it never executes anything stored in a
record.

Assumptions:
    Units within a block are exchangeable before treatment; the row and
    column classifications of a Latin square do not interact with
    treatments. The seed is chosen before any outcome is seen, and a plan is
    never re-randomized afterwards.

Common pitfalls:
    - Permuting the rows, columns and symbols of the cyclic square reaches
      only the squares isotopic to it, not every Latin square of order
      ``n``; this is a valid randomization of the cyclic design, not a
      uniform draw from all Latin squares.
    - A Latin square has ``(n - 1)(n - 2)`` error degrees of freedom, so
      ``n = 2`` cannot be analysed and ``n = 3`` has two.
    - The digest proves that a stored record was not edited; it does not
      prove that the experiment was run in that order.

References:
    [REF-MONTGOMERY-2017], [REF-FISHER-1930], [REF-NIST-FIPS-180-4],
    [EQ-MEAS-DOE-011], [EQ-MEAS-DOE-012], [EQ-MEAS-DOE-013],
    [EQ-MEAS-DOE-014].

"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import RandomStream, require_finite_real
from uncertis.stats.inference import f_sf

__all__ = [
    "METHOD_LATIN_SQUARE",
    "METHOD_RANDOMIZED_BLOCKS",
    "BlockRun",
    "ExperimentProtocol",
    "LatinSquareAnova",
    "LatinSquarePlan",
    "ProtocolFactor",
    "RandomizationRecord",
    "RandomizedBlockPlan",
    "analyze_latin_square",
    "audit_randomization",
    "cyclic_latin_square",
    "is_complete_block",
    "is_latin_square",
    "randomized_complete_block",
    "randomized_latin_square",
    "reproduce_randomization",
]

METHOD_RANDOMIZED_BLOCKS = "randomized-complete-block/fisher-yates/v1"
METHOD_LATIN_SQUARE = "latin-square/cyclic-row-column-symbol/v1"
_SCHEMA_VERSION = 1
_RESTRICTIONS = (
    "complete",
    "within blocks",
    "latin square rows and columns",
    "within whole plots",
)

# ----------------------------------------------------------- canonical JSON


@_equation("EQ-MEAS-DOE-014")
def _canonical_json(payload: object) -> str:
    """Serialize ``payload`` as canonical JSON.

    Args:
        payload: JSON-compatible object.

    Returns:
        Text with sorted keys, no whitespace and no ASCII escaping.

    Raises:
        ValueError: If the payload holds a non-finite number.
        TypeError: If it holds a value JSON cannot represent.

    References:
        [EQ-MEAS-DOE-014]. No mathematical equation is evaluated.

    """
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    )  # fmt: skip


@_equation("EQ-MEAS-DOE-014")
@_source(
    "REF-NIST-FIPS-180-4",
    where="Section 6.2",
    review="locator_checked",
    relation="background",
)
def _sha256(text: str) -> str:
    """Return the SHA-256 hexadecimal digest of UTF-8 text.

    Args:
        text: Text to hash.

    Returns:
        Lower-case hexadecimal digest.

    References:
        [REF-NIST-FIPS-180-4], [EQ-MEAS-DOE-014].

    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@_equation("EQ-MEAS-DOE-014")
def _checked_seed(seed: int) -> int:
    """Validate a randomization seed.

    Args:
        seed: Candidate seed.

    Returns:
        The seed.

    Raises:
        TypeError: If the seed is not an integer.
        ValueError: If it is negative.

    References:
        [EQ-MEAS-DOE-014]. No mathematical equation is evaluated.

    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer; a plan is never unseeded")
    if seed < 0:
        raise ValueError("seed must be non-negative")
    return seed


@_equation("EQ-MEAS-DOE-011")
def _checked_labels(values: Sequence[str], name: str, minimum: int) -> tuple[str, ...]:
    """Validate distinct non-empty text labels.

    Args:
        values: Candidate labels.
        name: Name used in messages.
        minimum: Smallest allowed count.

    Returns:
        The labels as a tuple.

    Raises:
        ValueError: If a label is not non-empty text, labels repeat or fewer
            than ``minimum`` are given.

    References:
        [EQ-MEAS-DOE-011]. No mathematical equation is evaluated.

    """
    labels = tuple(values)
    if any(not isinstance(v, str) or not v.strip() for v in labels):
        raise ValueError(f"{name} must be non-empty text")
    if len(set(labels)) != len(labels):
        raise ValueError(f"{name} must be distinct")
    if len(labels) < minimum:
        raise ValueError(f"at least {minimum} {name} are needed")
    return labels


@_equation("EQ-MEAS-DOE-011")
@_source("REF-FISHER-1930", where=None, relation="background")
def _shuffled(items: Sequence[Any], generator: random.Random) -> list[Any]:
    """Return a Fisher-Yates permutation of ``items``.

    Args:
        items: Items to permute.
        generator: Seeded generator; ``randrange`` supplies each index.

    Returns:
        A new list; every permutation is equally likely.

    References:
        [EQ-MEAS-DOE-011], [REF-FISHER-1930].

    """
    out = list(items)
    for i in range(len(out) - 1, 0, -1):
        j = generator.randrange(i + 1)
        out[i], out[j] = out[j], out[i]
    return out


# --------------------------------------------------------------- the record


@dataclass(frozen=True)
class RandomizationRecord:
    """Seed, method and generated order of a randomization, with a digest.

    Args:
        method: Identifier of the generator, one of
            :data:`METHOD_RANDOMIZED_BLOCKS` and :data:`METHOD_LATIN_SQUARE`.
        seed: Non-negative integer seed fixed before any outcome.
        parameters: JSON-compatible inputs of the generator (labels and
            counts) that, with the seed, reproduce the order.
        order: The generated order, as rows of labels.
        digest: SHA-256 of the canonical JSON of the other fields.
        schema_version: Version of this record layout.

    Raises:
        ValueError: If the method is empty or the digest is not 64
            hexadecimal characters.
        TypeError: If the seed is not an integer.

    References:
        [EQ-MEAS-DOE-014], [REF-NIST-FIPS-180-4].

    """

    method: str
    seed: int
    parameters: Mapping[str, Any]
    order: tuple[tuple[str, ...], ...]
    digest: str
    schema_version: int = _SCHEMA_VERSION

    @_equation("EQ-MEAS-DOE-014")
    def __post_init__(self) -> None:
        """Validate the fields and normalize ``order`` to nested tuples.

        Raises:
            ValueError: If a field is malformed.

        References:
            [EQ-MEAS-DOE-014]. No mathematical equation is evaluated.

        """
        if not isinstance(self.method, str) or not self.method:
            raise ValueError("method must be non-empty text")
        _checked_seed(self.seed)
        if len(self.digest) != 64 or any(
            c not in "0123456789abcdef" for c in self.digest
        ):
            raise ValueError("digest must be 64 lower-case hexadecimal characters")
        object.__setattr__(
            self, "order", tuple(tuple(str(x) for x in row) for row in self.order)
        )
        object.__setattr__(self, "parameters", dict(self.parameters))

    @classmethod
    @_equation("EQ-MEAS-DOE-014")
    def create(
        cls,
        method: str,
        seed: int,
        parameters: Mapping[str, Any],
        order: Sequence[Sequence[str]],
    ) -> RandomizationRecord:
        """Build a record and compute its digest.

        Args:
            method: Generator identifier.
            seed: Integer seed.
            parameters: JSON-compatible generator inputs.
            order: Generated order as rows of labels.

        Returns:
            The record, with ``digest`` set.

        References:
            [EQ-MEAS-DOE-014].

        """
        rows = tuple(tuple(str(x) for x in row) for row in order)
        content = {
            "method": method,
            "order": [list(r) for r in rows],
            "parameters": dict(parameters),
            "schema_version": _SCHEMA_VERSION,
            "seed": _checked_seed(seed),
        }
        return cls(method, seed, parameters, rows, _sha256(_canonical_json(content)))

    @_equation("EQ-MEAS-DOE-014")
    def content(self) -> dict[str, Any]:
        """Return the hashed content (every field except the digest).

        Returns:
            A JSON-compatible mapping.

        References:
            [EQ-MEAS-DOE-014]. No mathematical equation is evaluated.

        """
        return {
            "method": self.method,
            "order": [list(r) for r in self.order],
            "parameters": dict(self.parameters),
            "schema_version": self.schema_version,
            "seed": self.seed,
        }

    @_equation("EQ-MEAS-DOE-014")
    def canonical_json(self) -> str:
        """Return the canonical JSON of the content.

        Returns:
            Text with sorted keys and no whitespace.

        References:
            [EQ-MEAS-DOE-014]. No mathematical equation is evaluated.

        """
        return _canonical_json(self.content())

    @_equation("EQ-MEAS-DOE-014")
    @_source(
        "REF-NIST-FIPS-180-4",
        where="Section 6.2",
        review="locator_checked",
        relation="background",
    )
    def recompute_digest(self) -> str:
        """Return the SHA-256 of the canonical JSON of the content.

        Returns:
            Lower-case hexadecimal digest.

        References:
            [EQ-MEAS-DOE-014], [REF-NIST-FIPS-180-4].

        """
        return _sha256(self.canonical_json())

    @_equation("EQ-MEAS-DOE-014")
    def verify(self) -> bool:
        """Return whether the stored digest matches the content.

        Returns:
            ``True`` when the record is unchanged since it was created.

        References:
            [EQ-MEAS-DOE-014]. No mathematical equation is evaluated.

        """
        return self.digest == self.recompute_digest()

    @_equation("EQ-MEAS-DOE-014")
    def to_dict(self) -> dict[str, Any]:
        """Return the record, digest included, as a JSON-compatible mapping.

        Returns:
            A mapping that :meth:`from_dict` reads back.

        References:
            [EQ-MEAS-DOE-014]. No mathematical equation is evaluated.

        """
        return {**self.content(), "digest": self.digest}

    @classmethod
    @_equation("EQ-MEAS-DOE-014")
    def from_dict(cls, data: Mapping[str, Any]) -> RandomizationRecord:
        """Read a record from a mapping without checking the digest.

        Args:
            data: Mapping written by :meth:`to_dict`.

        Returns:
            The record; call :meth:`verify` to audit it.

        Raises:
            ValueError: If a required key is missing or the schema version
                is not supported.

        References:
            [EQ-MEAS-DOE-014]. No mathematical equation is evaluated.

        """
        needed = ("method", "seed", "parameters", "order", "digest")
        missing = [k for k in needed if k not in data]
        if missing:
            raise ValueError(f"missing keys: {missing}")
        version = data.get("schema_version", _SCHEMA_VERSION)
        if version != _SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version {version}")
        return cls(
            str(data["method"]),
            data["seed"],
            data["parameters"],
            tuple(tuple(r) for r in data["order"]),
            str(data["digest"]),
            version,
        )


# ------------------------------------------------------------ the protocol


@dataclass(frozen=True)
class ProtocolFactor:
    """A factor of an experiment protocol.

    Args:
        name: Factor name.
        levels: Distinct allowed levels, at least two (text or numbers).
        unit: Unit symbol of a quantitative factor, ``""`` otherwise.
        role: ``treatment``, ``block`` or ``noise``.

    Raises:
        ValueError: If the name is empty, fewer than two levels are given,
            levels repeat or are not finite, or the role is unknown.

    References:
        [REF-MONTGOMERY-2017], [EQ-MEAS-DOE-014]. No mathematical equation
        is evaluated.

    """

    name: str
    levels: tuple[str | float, ...]
    unit: str = ""
    role: str = "treatment"

    @_equation("EQ-MEAS-DOE-014")
    def __post_init__(self) -> None:
        """Validate the fields.

        Raises:
            ValueError: If a field is invalid.

        References:
            [EQ-MEAS-DOE-014]. No mathematical equation is evaluated.

        """
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("factor name must be non-empty text")
        levels = tuple(self.levels)
        if len(levels) < 2 or len(set(levels)) != len(levels):
            raise ValueError(f"{self.name}: at least two distinct levels needed")
        for v in levels:
            if not isinstance(v, str):
                require_finite_real(v, name="level")
        if self.role not in ("treatment", "block", "noise"):
            raise ValueError("role must be treatment, block or noise")
        object.__setattr__(self, "levels", levels)


@dataclass(frozen=True)
class ExperimentProtocol:
    """Prospective statement of an experiment, fingerprinted before running.

    Args:
        name: Protocol name.
        factors: Factors with their levels.
        response: Name (and unit) of the measured response.
        analysis: The declared analysis, for example ``"Latin square
            ANOVA of the response on treatments"``.
        blocking: Names of the blocking factors, each a factor of the
            protocol.
        randomization_restriction: One of ``complete``, ``within blocks``,
            ``latin square rows and columns`` and ``within whole plots``.
        version: Positive integer; an amendment increments it.
        amendment_reason: Required justification when ``version > 1``.

    Raises:
        ValueError: If a field is invalid, a blocking name is not a factor,
            or an amendment gives no reason.

    References:
        [EQ-MEAS-DOE-014], [REF-MONTGOMERY-2017].

    """

    name: str
    factors: tuple[ProtocolFactor, ...]
    response: str
    analysis: str
    blocking: tuple[str, ...] = ()
    randomization_restriction: str = "complete"
    version: int = 1
    amendment_reason: str = ""
    randomization: RandomizationRecord | None = field(default=None, compare=True)

    @_equation("EQ-MEAS-DOE-014")
    def __post_init__(self) -> None:
        """Validate the fields.

        Raises:
            ValueError: If a field is invalid.

        References:
            [EQ-MEAS-DOE-014]. No mathematical equation is evaluated.

        """
        for label, text in (
            ("name", self.name),
            ("response", self.response),
            ("analysis", self.analysis),
        ):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"{label} must be non-empty text")
        factors = tuple(self.factors)
        names = [f.name for f in factors]
        if not factors or len(set(names)) != len(names):
            raise ValueError("factors must be non-empty with distinct names")
        blocking = tuple(self.blocking)
        if any(b not in names for b in blocking):
            raise ValueError("every blocking name must be a factor")
        if self.randomization_restriction not in _RESTRICTIONS:
            raise ValueError(f"restriction must be one of {_RESTRICTIONS}")
        if self.randomization_restriction == "within blocks" and not blocking:
            raise ValueError("'within blocks' needs at least one blocking factor")
        if isinstance(self.version, bool) or self.version < 1:
            raise ValueError("version must be a positive integer")
        if self.version > 1 and not self.amendment_reason.strip():
            raise ValueError("an amended protocol must state its reason")
        object.__setattr__(self, "factors", factors)
        object.__setattr__(self, "blocking", blocking)

    @_equation("EQ-MEAS-DOE-014")
    def to_dict(self) -> dict[str, Any]:
        """Return the protocol as a JSON-compatible mapping.

        Returns:
            A mapping that includes the randomization record, if any.

        References:
            [EQ-MEAS-DOE-014]. No mathematical equation is evaluated.

        """
        return {
            "amendment_reason": self.amendment_reason,
            "analysis": self.analysis,
            "blocking": list(self.blocking),
            "factors": [
                {
                    "levels": list(f.levels),
                    "name": f.name,
                    "role": f.role,
                    "unit": f.unit,
                }
                for f in self.factors
            ],
            "name": self.name,
            "randomization": (
                None if self.randomization is None else self.randomization.to_dict()
            ),
            "randomization_restriction": self.randomization_restriction,
            "response": self.response,
            "schema_version": _SCHEMA_VERSION,
            "version": self.version,
        }

    @_equation("EQ-MEAS-DOE-014")
    def canonical_json(self) -> str:
        """Return the canonical JSON of the protocol.

        Returns:
            Text with sorted keys and no whitespace.

        References:
            [EQ-MEAS-DOE-014]. No mathematical equation is evaluated.

        """
        return _canonical_json(self.to_dict())

    @_equation("EQ-MEAS-DOE-014")
    @_source(
        "REF-NIST-FIPS-180-4",
        where="Section 6.2",
        review="locator_checked",
        relation="background",
    )
    def fingerprint(self) -> str:
        """Return the SHA-256 fingerprint of the canonical JSON.

        Returns:
            Lower-case hexadecimal digest; any change of a factor, level,
            restriction, analysis, version or randomization changes it.

        References:
            [EQ-MEAS-DOE-014], [REF-NIST-FIPS-180-4].

        """
        return _sha256(self.canonical_json())


# --------------------------------------------------- randomized block plans


@dataclass(frozen=True)
class BlockRun:
    """One run of a block plan.

    Args:
        position: Zero-based position in the execution order.
        block: Block label.
        treatment: Treatment label.

    References:
        [EQ-MEAS-DOE-011]. No mathematical equation is evaluated.

    """

    position: int
    block: str
    treatment: str


@dataclass(frozen=True)
class RandomizedBlockPlan:
    """Randomized complete block plan with its randomization record.

    Args:
        blocks: Block labels in declared order (blocks are run in this
            order; randomize their order separately when it matters).
        treatments: Treatment labels.
        replicates: Runs of each treatment inside each block.
        runs: Runs in execution order.
        record: The randomization record.

    References:
        [EQ-MEAS-DOE-011].

    """

    blocks: tuple[str, ...]
    treatments: tuple[str, ...]
    replicates: int
    runs: tuple[BlockRun, ...]
    record: RandomizationRecord

    @_equation("EQ-MEAS-DOE-011")
    def to_rows(self) -> list[dict[str, object]]:
        """Return the plan as JSON-compatible rows in execution order.

        Returns:
            One mapping per run.

        References:
            [EQ-MEAS-DOE-011]. No mathematical equation is evaluated.

        """
        return [
            {"position": r.position, "block": r.block, "treatment": r.treatment}
            for r in self.runs
        ]


@_equation("EQ-MEAS-DOE-011")
@_equation("EQ-MEAS-DOE-014")
def _block_plan(
    blocks: tuple[str, ...], treatments: tuple[str, ...], replicates: int, seed: int
) -> RandomizedBlockPlan:
    """Generate the plan for already validated inputs.

    Args:
        blocks: Block labels.
        treatments: Treatment labels.
        replicates: Runs per treatment per block.
        seed: Integer seed.

    Returns:
        The plan and its record.

    References:
        [EQ-MEAS-DOE-011], [EQ-MEAS-DOE-014].

    """
    root = RandomStream(seed)
    runs: list[BlockRun] = []
    for block in blocks:
        gen = root.child("block", block).generator()
        for treatment in _shuffled(list(treatments) * replicates, gen):
            runs.append(BlockRun(len(runs), block, treatment))
    params = {
        "blocks": list(blocks),
        "replicates": replicates,
        "treatments": list(treatments),
    }
    record = RandomizationRecord.create(
        METHOD_RANDOMIZED_BLOCKS, seed, params, [(r.block, r.treatment) for r in runs]
    )
    return RandomizedBlockPlan(blocks, treatments, replicates, tuple(runs), record)


@_equation("EQ-MEAS-DOE-011")
@_source("REF-FISHER-1930", where=None, relation="background")
@_source(
    "REF-MONTGOMERY-2017",
    where="9th edition, Section 4.1",
    review="locator_checked",
    relation="background",
)
@_scientific_method(
    "uncertis.randomized_complete_block",
    operation="measurement.design.randomized_block_plan",
)
def randomized_complete_block(
    treatments: Sequence[str],
    blocks: Sequence[str],
    seed: int,
    *,
    replicates: int = 1,
) -> RandomizedBlockPlan:
    """Generate a randomized complete block plan.

    Every block receives every treatment ``replicates`` times; the order of
    the ``t r`` runs inside each block is an independent seeded Fisher-Yates
    permutation, with a child stream per block label so that adding a block
    does not change the order of the others.

    Args:
        treatments: At least two distinct treatment labels.
        blocks: At least one distinct block label.
        seed: Non-negative integer seed chosen before any outcome.
        replicates: Runs of each treatment per block (positive).

    Returns:
        The plan with a :class:`RandomizationRecord`.

    Raises:
        ValueError: If labels are invalid or ``replicates`` is not positive.
        TypeError: If the seed or ``replicates`` is not an integer.

    References:
        [EQ-MEAS-DOE-011], [REF-FISHER-1930], [REF-MONTGOMERY-2017].

    """
    t = _checked_labels(treatments, "treatments", 2)
    b = _checked_labels(blocks, "blocks", 1)
    if isinstance(replicates, bool) or not isinstance(replicates, int):
        raise TypeError("replicates must be an integer")
    if replicates < 1:
        raise ValueError("replicates must be positive")
    return _block_plan(b, t, replicates, _checked_seed(seed))


@_equation("EQ-MEAS-DOE-011")
@_scientific_method(
    "uncertis.is_complete_block", operation="measurement.design.completeness_check"
)
def is_complete_block(
    runs: Sequence[BlockRun],
    blocks: Sequence[str],
    treatments: Sequence[str],
) -> bool:
    """Return whether every block holds every treatment equally often.

    Args:
        runs: Runs of a plan.
        blocks: Declared blocks.
        treatments: Declared treatments.

    Returns:
        ``True`` when each (block, treatment) pair occurs the same positive
        number of times and no other label occurs.

    References:
        [EQ-MEAS-DOE-011]. No mathematical equation is evaluated.

    """
    counts: dict[tuple[str, str], int] = {}
    for r in runs:
        key = (r.block, r.treatment)
        counts[key] = counts.get(key, 0) + 1
    expected = {(b, t) for b in blocks for t in treatments}
    if set(counts) != expected:
        return False
    return len(set(counts.values())) == 1


# ------------------------------------------------------------ Latin squares


@_equation("EQ-MEAS-DOE-012")
@_scientific_method(
    "uncertis.cyclic_latin_square",
    operation="measurement.design.latin_square_generation",
)
def cyclic_latin_square(n: int) -> tuple[tuple[int, ...], ...]:
    """Return the cyclic standard Latin square ``L[i][j] = (i + j) mod n``.

    Args:
        n: Order, at least 2.

    Returns:
        The square, with symbols ``0 .. n - 1``.

    Raises:
        ValueError: If ``n < 2``.
        TypeError: If ``n`` is not an integer.

    References:
        [EQ-MEAS-DOE-012].

    """
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError("n must be an integer")
    if n < 2:
        raise ValueError("n must be at least 2")
    return tuple(tuple((i + j) % n for j in range(n)) for i in range(n))


@_equation("EQ-MEAS-DOE-012")
@_scientific_method(
    "uncertis.is_latin_square", operation="measurement.design.latin_square_check"
)
def is_latin_square(square: Sequence[Sequence[object]]) -> bool:
    """Return whether ``square`` is a Latin square.

    Args:
        square: Rows of hashable symbols.

    Returns:
        ``True`` when the matrix is ``n x n`` and every row and every column
        holds ``n`` distinct symbols from one common set of ``n`` symbols.

    References:
        [EQ-MEAS-DOE-012]. No mathematical equation is evaluated.

    """
    n = len(square)
    if n == 0 or any(len(row) != n for row in square):
        return False
    symbols = set(square[0])
    if len(symbols) != n:
        return False
    rows_ok = all(set(row) == symbols and len(set(row)) == n for row in square)
    cols_ok = all({square[i][j] for i in range(n)} == symbols for j in range(n))
    return rows_ok and cols_ok


@dataclass(frozen=True)
class LatinSquarePlan:
    """Randomized Latin square with the permutations that produced it.

    Args:
        square: Rows of symbol labels; cell ``(i, j)`` is the treatment of
            row ``i`` and column ``j``.
        symbols: The treatment labels.
        row_permutation: Standard-square row used for each output row.
        column_permutation: Standard-square column used for each output
            column.
        symbol_permutation: Label given to each standard symbol.
        record: The randomization record (its order is ``square``).

    References:
        [EQ-MEAS-DOE-012].

    """

    square: tuple[tuple[str, ...], ...]
    symbols: tuple[str, ...]
    row_permutation: tuple[int, ...]
    column_permutation: tuple[int, ...]
    symbol_permutation: tuple[int, ...]
    record: RandomizationRecord


@_equation("EQ-MEAS-DOE-012")
@_equation("EQ-MEAS-DOE-014")
def _latin_plan(symbols: tuple[str, ...], seed: int) -> LatinSquarePlan:
    """Generate a plan for validated symbols.

    Args:
        symbols: Treatment labels.
        seed: Integer seed.

    Returns:
        The plan.

    Raises:
        RuntimeError: If the permuted square is not a Latin square.

    References:
        [EQ-MEAS-DOE-012], [EQ-MEAS-DOE-014].

    """
    n = len(symbols)
    root = RandomStream(seed)
    rows = _shuffled(range(n), root.child("rows").generator())
    cols = _shuffled(range(n), root.child("columns").generator())
    syms = _shuffled(range(n), root.child("symbols").generator())
    base = cyclic_latin_square(n)
    square = tuple(
        tuple(symbols[syms[base[rows[i]][cols[j]]]] for j in range(n)) for i in range(n)
    )
    if not is_latin_square(square):
        raise RuntimeError("the permuted square is not a Latin square")
    record = RandomizationRecord.create(
        METHOD_LATIN_SQUARE, seed, {"symbols": list(symbols)}, square
    )
    return LatinSquarePlan(
        square, symbols, tuple(rows), tuple(cols), tuple(syms), record
    )


@_equation("EQ-MEAS-DOE-012")
@_source("REF-FISHER-1930", where=None, relation="background")
@_source(
    "REF-MONTGOMERY-2017",
    where="9th edition, Section 4.2",
    review="locator_checked",
    relation="background",
)
@_scientific_method(
    "uncertis.randomized_latin_square",
    operation="measurement.design.randomized_latin_square_plan",
)
def randomized_latin_square(symbols: Sequence[str] | int, seed: int) -> LatinSquarePlan:
    """Randomize the cyclic Latin square by permuting rows, columns, symbols.

    The output cell ``(i, j)`` carries the label of standard symbol
    ``(rho(i) + gamma(j)) mod n`` mapped through ``sigma``, where ``rho``,
    ``gamma`` and ``sigma`` are independent seeded Fisher-Yates permutations.
    The result is checked to be a Latin square.

    Args:
        symbols: Treatment labels (at least two, distinct) or an integer
            order ``n`` giving labels ``"T1" .. "Tn"``.
        seed: Non-negative integer seed chosen before any outcome.

    Returns:
        The plan with a :class:`RandomizationRecord`.

    Raises:
        ValueError: If the labels are invalid or ``n < 2``.
        TypeError: If the seed is not an integer.

    References:
        [EQ-MEAS-DOE-012], [REF-FISHER-1930], [REF-MONTGOMERY-2017].

    """
    if isinstance(symbols, bool):
        raise TypeError("symbols must be labels or an integer order")
    if isinstance(symbols, int):
        if symbols < 2:
            raise ValueError("n must be at least 2")
        labels = tuple(f"T{k + 1}" for k in range(symbols))
    else:
        labels = _checked_labels(symbols, "symbols", 2)
    return _latin_plan(labels, _checked_seed(seed))


# --------------------------------------------------- reproduction and audit


@_equation("EQ-MEAS-DOE-011")
@_equation("EQ-MEAS-DOE-012")
@_equation("EQ-MEAS-DOE-014")
@_scientific_method(
    "uncertis.reproduce_randomization",
    operation="measurement.design.randomization_reproduction",
)
def reproduce_randomization(record: RandomizationRecord) -> RandomizationRecord:
    """Regenerate a record from its method, seed and parameters.

    Only registered generators run; nothing stored in the record is
    executed.

    Args:
        record: A record to reproduce.

    Returns:
        A new record built from ``record.method``, ``record.seed`` and
        ``record.parameters`` alone.

    Raises:
        ValueError: If the method is unknown or a parameter is missing.

    References:
        [EQ-MEAS-DOE-014], [EQ-MEAS-DOE-011], [EQ-MEAS-DOE-012].

    """
    p = record.parameters
    try:
        if record.method == METHOD_RANDOMIZED_BLOCKS:
            plan = randomized_complete_block(
                p["treatments"],
                p["blocks"],
                record.seed,
                replicates=p["replicates"],
            )
            return plan.record
        if record.method == METHOD_LATIN_SQUARE:
            return randomized_latin_square(p["symbols"], record.seed).record
    except KeyError as exc:
        raise ValueError(f"missing parameter {exc}") from exc
    from . import (
        incomplete_blocks as blocks_ext,  # deferred: blocks_ext imports this module
    )

    if record.method in (blocks_ext.METHOD_BIBD, blocks_ext.METHOD_GRAECO_LATIN):
        return blocks_ext.reproduce_blocks_ext_randomization(record)
    raise ValueError(f"unknown randomization method {record.method!r}")


@_equation("EQ-MEAS-DOE-014")
@_scientific_method(
    "uncertis.audit_randomization", operation="measurement.design.randomization_audit"
)
def audit_randomization(record: RandomizationRecord) -> bool:
    """Return whether a record is unedited and reproducible from its seed.

    Args:
        record: The record to audit.

    Returns:
        ``True`` when the stored digest matches the content and the order
        regenerated from the seed and parameters equals the stored order.

    References:
        [EQ-MEAS-DOE-014]. No mathematical equation is evaluated.

    """
    if not record.verify():
        return False
    return reproduce_randomization(record).order == record.order


# ------------------------------------------------------ Latin-square ANOVA


@dataclass(frozen=True)
class LatinSquareAnova:
    """Analysis of variance of a response on a Latin square.

    Attributes:
        n: Order of the square.
        grand_mean: Mean of all ``n^2`` responses.
        row_sums: Sum of each row.
        column_sums: Sum of each column.
        treatment_sums: Sum for each treatment, in ``treatments`` order.
        treatments: Treatment labels in order of first appearance.
        treatment_means: Mean of each treatment.
        ss_rows: Row sum of squares.
        ss_columns: Column sum of squares.
        ss_treatments: Treatment sum of squares.
        ss_error: Residual sum of squares.
        ss_total: Total sum of squares about the grand mean.
        df_rows: ``n - 1``.
        df_columns: ``n - 1``.
        df_treatments: ``n - 1``.
        df_error: ``(n - 1)(n - 2)``.
        ms_treatments: Treatment mean square.
        ms_error: Error mean square.
        f_treatments: ``ms_treatments / ms_error`` (infinite when the error
            mean square is zero and the numerator is positive).
        p_value: Upper-tail probability of ``f_treatments``.

    References:
        [EQ-MEAS-DOE-013].

    """

    n: int
    grand_mean: float
    row_sums: tuple[float, ...]
    column_sums: tuple[float, ...]
    treatment_sums: tuple[float, ...]
    treatments: tuple[str, ...]
    treatment_means: tuple[float, ...]
    ss_rows: float
    ss_columns: float
    ss_treatments: float
    ss_error: float
    ss_total: float
    df_rows: int
    df_columns: int
    df_treatments: int
    df_error: int
    ms_treatments: float
    ms_error: float
    f_treatments: float
    p_value: float


@_equation("EQ-MEAS-DOE-013")
@_source(
    "REF-MONTGOMERY-2017",
    where="9th edition, Section 4.2",
    review="locator_checked",
    relation="background",
)
@_scientific_method(
    "uncertis.analyze_latin_square", operation="measurement.design.latin_square_anova"
)
def analyze_latin_square(
    square: Sequence[Sequence[str | int]],
    response: Sequence[Sequence[float]],
) -> LatinSquareAnova:
    """Split the total sum of squares of a Latin-square response.

    With row sums ``R_i``, column sums ``C_j``, treatment sums ``T_k`` and
    grand total ``G``: ``SS_R = sum R_i^2 / n - G^2 / n^2``, likewise for
    ``SS_C`` and ``SS_Trt``, ``SS_T = sum y^2 - G^2 / n^2`` and
    ``SS_E = SS_T - SS_R - SS_C - SS_Trt`` on ``(n - 1)(n - 2)`` degrees of
    freedom. The model is additive, without row, column or treatment
    interactions.

    Args:
        square: The Latin square of treatment labels.
        response: ``n x n`` responses aligned with the cells of ``square``.

    Returns:
        The decomposition, the treatment F statistic and its p value.

    Raises:
        ValueError: If ``square`` is not a Latin square of order at least 3,
            the shapes differ or a response is not finite.

    References:
        [EQ-MEAS-DOE-013], [REF-MONTGOMERY-2017].

    """
    if not is_latin_square(square):
        raise ValueError("square is not a Latin square")
    n = len(square)
    if n < 3:
        raise ValueError("a Latin square needs n >= 3 for an error estimate")
    if len(response) != n or any(len(r) != n for r in response):
        raise ValueError("response must have the same shape as the square")
    y = [[require_finite_real(v, name="response") for v in row] for row in response]
    total = math.fsum(math.fsum(row) for row in y)
    grand = total / (n * n)
    row_sums = tuple(math.fsum(row) for row in y)
    col_sums = tuple(math.fsum(y[i][j] for i in range(n)) for j in range(n))
    treatments = tuple(str(s) for s in square[0])
    t_sums = {t: 0.0 for t in treatments}
    for i in range(n):
        for j in range(n):
            t_sums[str(square[i][j])] += y[i][j]
    ss_r = n * math.fsum((r / n - grand) ** 2 for r in row_sums)
    ss_c = n * math.fsum((c / n - grand) ** 2 for c in col_sums)
    ss_t = n * math.fsum((t_sums[t] / n - grand) ** 2 for t in treatments)
    ss_tot = math.fsum((v - grand) ** 2 for row in y for v in row)
    ss_e = max(ss_tot - ss_r - ss_c - ss_t, 0.0)
    df = n - 1
    df_e = (n - 1) * (n - 2)
    ms_t = ss_t / df
    ms_e = ss_e / df_e
    if ms_e > 0.0:
        f_stat = ms_t / ms_e
        p_value = f_sf(f_stat, df, df_e)
    elif ms_t > 0.0:
        f_stat, p_value = math.inf, 0.0
    else:
        f_stat, p_value = math.nan, 1.0
    return LatinSquareAnova(
        n,
        grand,
        row_sums,
        col_sums,
        tuple(t_sums[t] for t in treatments),
        treatments,
        tuple(t_sums[t] / n for t in treatments),
        ss_r,
        ss_c,
        ss_t,
        ss_e,
        ss_tot,
        df,
        df,
        df,
        df_e,
        ms_t,
        ms_e,
        f_stat,
        p_value,
    )
