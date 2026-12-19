"""Private helpers shared by modules of ``uncertis.uq.modeling``."""

from __future__ import annotations

from collections.abc import Sequence

from uncertis._scimeta import source as _source
from uncertis.core.validation import require_non_negative_integer


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def indices(indices: Sequence[int], dimension: int) -> tuple[int, ...]:
    """Validate a non-empty sequence of distinct coordinate indices.

    Raises:
        ValueError: If it is empty, repeats, or leaves the range.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    chosen = tuple(require_non_negative_integer(i, name="index") for i in indices)
    if not chosen or len(set(chosen)) != len(chosen):
        raise ValueError("indices must be a non-empty set of distinct indices")
    if max(chosen) >= dimension:
        raise ValueError("an index exceeds the copula dimension")
    return chosen
