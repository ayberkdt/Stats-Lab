"""Private helpers shared by modules of ``uncertis.uq``."""

from __future__ import annotations

import math
from collections.abc import Sequence

from uncertis._scimeta import source as _source


@_source(
    "REF-PYTHON-MATH",
    where="Python 3.12 math: math.fsum",
    review="locator_checked",
    relation="background",
    note="Documented behavior of directly called math primitives.",
)
def fsum_product(left: Sequence[float], right: Sequence[float]) -> float:
    """Return ``sum l_i r_i`` with ``math.fsum`` (fallback for Python 3.11).

    References:
        [REF-PYTHON-MATH]. No equation is evaluated.

    """
    return math.fsum(a * b for a, b in zip(left, right, strict=False))
