"""Search for polynomials that satisfy several conditions at once.

The unknown numbers enter every condition linearly: ``P_k = sum_i y_i P_ki`` has to be a
sum of squares, plus sums of squares times the polynomials that describe a region. The
semidefinite program is solved over the moments, and the numbers ``y`` are the
multipliers of its equations.

References:
    [REF-PARRILO-2003], [REF-PRAJNA-JADBABAIE-PAPPAS-2007].

"""

from __future__ import annotations

from collections.abc import Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.optimize.convex.cones import Cone
from uncertis.numerics.optimize.convex.conic import solve_conic
from uncertis.numerics.optimize.polynomial.algebra import Polynomial
from uncertis.numerics.optimize.polynomial.sums_of_squares import (
    CertificateError,
    MomentProblem,
)

Parts = Sequence[Sequence[Polynomial]]


class _Program:
    """The moments of all conditions as one vector, with their cones.

    References:
        [EQ-DYN-BARRIER-003], [REF-PARRILO-2003]. No other equation is evaluated.

    """

    @_equation("EQ-DYN-BARRIER-003")
    @_source("REF-PARRILO-2003", where=None, relation="background")
    def __init__(
        self, parts: Parts, problems: Sequence[MomentProblem], shift: bool
    ) -> None:
        """Give every moment a place and lay out the rows of the cones.

        References:
            [EQ-DYN-BARRIER-003], [REF-PARRILO-2003]. No other equation is evaluated.

        """
        self.places: list[dict[tuple[int, ...], int]] = []
        self.starts: list[int] = []
        at = int(shift)
        for k, problem in enumerate(problems):
            # A monomial that no square can produce gets a free unknown of its own,
            # which makes its coefficient vanish.
            own = dict(problem.places)
            for row in parts:
                for key in row[k].coefficients:
                    own.setdefault(key, len(own))
            self.places.append(own)
            self.starts.append(at)
            at += len(own)
        self.size = at
        # On a border ``h = 0`` the moments of all multiples of ``h`` are zero.
        self.zeros: list[list[float]] = []
        for problem, own, start in zip(problems, self.places, self.starts, strict=True):
            for _, _, entries in problem.multiples:
                line = [0.0] * at
                for key, value in entries.items():
                    line[start + own[key]] += float(value)
                self.zeros.append(line)
        self.rows: list[list[float]] = []
        self.cones: list[Cone] = []
        self.trace = [0.0] * at
        for problem, start in zip(problems, self.starts, strict=True):
            table, blocks = problem.rows()
            place = 0
            for cone in blocks:
                for j in range(cone.size):
                    for i in range(j, cone.size):
                        line = [0.0] * at
                        line[start : start + len(problem.places)] = table[place]
                        if shift and i == j:
                            line[0] = -1.0
                            self.trace = [
                                a - b for a, b in zip(self.trace, line, strict=True)
                            ]
                        self.rows.append(line)
                        place += 1
            self.cones += blocks

    @_equation("EQ-DYN-BARRIER-003")
    @_source("REF-PARRILO-2003", where=None, relation="background")
    def line(self, row: Sequence[Polynomial]) -> list[float]:
        """Return the moments of one polynomial per condition as a row.

        References:
            [EQ-DYN-BARRIER-003], [REF-PARRILO-2003]. No other equation is evaluated.

        """
        found = [0.0] * self.size
        for polynomial, own, start in zip(row, self.places, self.starts, strict=True):
            for key, value in polynomial.coefficients.items():
                found[start + own[key]] += float(value)
        return found


@_equation("EQ-DYN-BARRIER-003")
@_source("REF-PARRILO-2003", where=None, relation="background")
def centred(
    parts: Parts, problems: Sequence[MomentProblem]
) -> tuple[list[float], float]:
    """Return numbers ``y`` for which all matrices are as far from singular as possible.

    All conditions are homogeneous in ``y``; the sum of the traces of the matrices is
    one.

    Args:
        parts: ``parts[i][k]`` is the polynomial ``P_ki``.
        problems: The region and the order of every condition.

    Returns:
        The numbers and the smallest eigenvalue of the matrices.

    Raises:
        CertificateError: If there are no such numbers with regular matrices.

    References:
        [EQ-DYN-BARRIER-003], [REF-PARRILO-2003]. No other equation is evaluated.

    """
    program = _Program(parts, problems, shift=True)
    outcome = solve_conic(
        [1.0, *([0.0] * (program.size - 1))],
        program.rows,
        [0.0] * len(program.rows),
        program.cones,
        equality=[program.trace, *map(program.line, parts), *program.zeros],
        level=[1.0, *([0.0] * (len(parts) + len(program.zeros)))],
    )
    if outcome.status in ("primal_infeasible", "dual_infeasible") or not (
        outcome.dual_value > 1e-9
    ):
        raise CertificateError("no polynomials of this degree satisfy the conditions")
    return list(outcome.equality_multipliers[1 : 1 + len(parts)]), outcome.dual_value


@_equation("EQ-DYN-BARRIER-003")
@_source("REF-PARRILO-2003", where=None, relation="background")
def optimized(
    parts: Parts,
    fixed: Sequence[Polynomial],
    cost: Sequence[float],
    problems: Sequence[MomentProblem],
) -> list[float]:
    """Return numbers ``y`` with the smallest ``sum c_i y_i``.

    The conditions are ``P_k0 + sum_i y_i P_ki``. The matrices of the best numbers are
    singular, so there is no proof for these numbers themselves.

    Args:
        parts: ``parts[i][k]`` is the polynomial ``P_ki``.
        fixed: The polynomials ``P_k0``.
        cost: The numbers ``c_i``.
        problems: The region and the order of every condition.

    Raises:
        CertificateError: If the program has no solution.

    References:
        [EQ-DYN-BARRIER-003], [REF-PARRILO-2003]. No other equation is evaluated.

    """
    program = _Program([*parts, fixed], problems, shift=False)
    outcome = solve_conic(
        program.line(fixed),
        program.rows,
        [0.0] * len(program.rows),
        program.cones,
        equality=[*map(program.line, parts), *program.zeros],
        level=[*cost, *([0.0] * len(program.zeros))],
        tolerance=1e-8,
    )
    if outcome.status in ("primal_infeasible", "dual_infeasible"):
        raise CertificateError("no polynomials of this degree satisfy the conditions")
    return list(outcome.equality_multipliers[: len(parts)])


@_equation("EQ-DYN-BARRIER-003")
@_source("REF-PARRILO-2003", where=None, relation="background")
def rate_of(function: Polynomial, rates: Sequence[Polynomial]) -> Polynomial:
    """Return the rate of a function along the solutions, ``sum_i B_(x_i) f_i``.

    The right-hand sides may depend on more variables than the function.

    References:
        [EQ-DYN-BARRIER-003], [REF-PARRILO-2003]. No other equation is evaluated.

    """
    n, total = function.dimension, rates[0].dimension
    found = Polynomial(total, {})
    extra = (0,) * (total - n)
    for i, f in enumerate(rates):
        slope = function.derivative(i)
        lifted = Polynomial(
            total, {index + extra: v for index, v in slope.coefficients.items()}
        )
        found = found + lifted * f
    return found
