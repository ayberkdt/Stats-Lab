"""Private helpers shared by modules of ``uncertis.numerics.implicit``."""

from __future__ import annotations

from collections.abc import Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source


@_source(
    "REF-PYTHON-DATAMODEL",
    where="Section 3.2.5",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (docs.python.org).",
)
def is_sequence(value: object) -> bool:
    """Return whether ``value`` is a sequence that is not text.

    Args:
        value: Candidate.

    Returns:
        ``True`` for a list, tuple or similar sequence.

    References:
        No mathematical equation is evaluated. [REF-PYTHON-DATAMODEL, Section 3.2.5].

    """
    return isinstance(value, Sequence) and not isinstance(value, str | bytes)


@_equation("EQ-IMPL-KKT-003")
def scaled(numerator: float, scale: float) -> float:
    """Return ``numerator / scale``, or ``numerator`` for a zero scale.

    Args:
        numerator: Non-negative residual norm.
        scale: Non-negative scale.

    Returns:
        The scaled residual.

    References:
        [EQ-IMPL-KKT-003].

    """
    return numerator / scale if scale > 0.0 else numerator
