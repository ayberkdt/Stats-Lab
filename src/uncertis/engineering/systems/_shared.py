"""Private helpers shared by modules of ``uncertis.engineering.systems``."""

from __future__ import annotations

from uncertis._scimeta import source as _source


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def clip(value: float) -> float:
    """Clamp a probability computed with rounding error into ``[0, 1]``.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    return min(1.0, max(0.0, value))
