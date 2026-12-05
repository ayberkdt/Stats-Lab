"""Callable aliases, machine epsilon, and value validation shared by the solvers.

Private to :mod:`uncertis.numerics.optimize`; the public names are the ones the
package re-exports.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from uncertis.numerics.linalg import Vector

ScalarFunction = Callable[[Vector], float]
VectorFunction = Callable[[Vector], Sequence[float]]


_EPS = 2.0**-52
