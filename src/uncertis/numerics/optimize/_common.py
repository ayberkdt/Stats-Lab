"""Callable aliases, machine epsilon, and value validation shared by the solvers.

Private to :mod:`uncertis.numerics.optimize`; the public names are the ones the
package re-exports.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from uncertis.core.validation import require_finite_real
from uncertis.numerics.linalg import Vector

ScalarFunction = Callable[[Vector], float]
VectorFunction = Callable[[Vector], Sequence[float]]


def _finite_value(value: object, name: str) -> float:
    """Validate one finite objective or residual value.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is evaluated.

    """
    return require_finite_real(value, name=name)


_EPS = 2.0**-52
