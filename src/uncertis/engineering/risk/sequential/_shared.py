"""Private helpers shared by modules of ``uncertis.engineering.risk.sequential``."""

from __future__ import annotations

from collections.abc import Sequence

from uncertis._scimeta import source as _source


@_source(
    "REF-RUSSO-ETAL-2018",
    where="Algorithm 3.1",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
def argmax(values: Sequence[float]) -> int:
    """Return the first index of the largest value.

    References:
        [REF-RUSSO-ETAL-2018, Algorithm 3.1]. No equation is evaluated.

    """
    best = 0
    for index in range(1, len(values)):
        if values[index] > values[best]:
            best = index
    return best
