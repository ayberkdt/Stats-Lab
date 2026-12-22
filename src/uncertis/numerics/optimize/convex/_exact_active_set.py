"""Convex quadratic programs in exact rational arithmetic.

:func:`refine` continues the active-set method of
:mod:`uncertis.numerics.optimize.convex.inequality_qp` on the stored data with
:class:`fractions.Fraction`. The floating-point method resolves a component of
``x`` only to a few ulps of the largest one. Next to a variable of ``1e12``, a
variable of size one can therefore end away from its bound with every global
residual small. In exact arithmetic the sizes do not matter: the working set
that ends the iteration is optimal, and rounding the solution leaves every row
within a few ulps of its own terms.

The arithmetic is slow and is meant for small dense data and for the few
iterations that a warm start leaves.

References:
    [EQ-OPT-QP-002], [REF-NOCEDAL-WRIGHT-2006, Section 16.5].

"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.linalg._rational import (
    Row,
    independent_rows,
    product,
    project_on_null_space,
    project_on_rows,
    rational_rows,
    solve_exact,
)
from uncertis.numerics.linalg.dense import Matrix, Vector

_ZERO = Fraction(0)


@_source("REF-NOCEDAL-WRIGHT-2006", where=None, relation="background")
def exact_feasible_point(
    ae: Matrix,
    be: Vector,
    ai: Matrix,
    bi: Vector,
    x: Vector,
    near: Sequence[int],
) -> tuple[Fraction, ...] | None:
    """Return a point that satisfies all constraints EXACTLY, near ``x``.

    ``x`` is converted exactly and projected (in rational arithmetic) on the
    affine set of the equality rows together with the inequality rows in
    ``near`` (those active within the tolerance), then on the equality rows
    alone; the first projection that satisfies every row of the stored data
    exactly is returned, otherwise ``None``.

    References:
        [REF-NOCEDAL-WRIGHT-2006]. No named equation is evaluated.

    """
    point = [Fraction(v) for v in x]
    eq_rows, eq_rhs = rational_rows(ae), [Fraction(v) for v in be]
    in_rows, in_rhs = rational_rows(ai), [Fraction(v) for v in bi]
    for chosen in (list(near), []):
        rows = eq_rows + [in_rows[i] for i in chosen]
        rhs = eq_rhs + [in_rhs[i] for i in chosen]
        candidate = project_on_rows(rows, rhs, point)
        if all(
            product(r, candidate) == b for r, b in zip(rows, rhs, strict=True)
        ) and all(
            product(r, candidate) <= b for r, b in zip(in_rows, in_rhs, strict=True)
        ):
            return tuple(candidate)
    return None


@dataclass(frozen=True, slots=True)
class ExactOptimum:
    """An exact solution of a convex QP and the iterations it took.

    Attributes:
        x: The solution.
        equality_multipliers: ``lambda`` (zero for redundant rows).
        inequality_multipliers: ``nu >= 0``, zero outside the working set.
        working: Inequality rows held at the end.
        iterations: Steps of the exact iteration, both phases.

    References:
        [EQ-OPT-QP-002].

    """

    x: tuple[Fraction, ...]
    equality_multipliers: tuple[Fraction, ...]
    inequality_multipliers: tuple[Fraction, ...]
    working: tuple[int, ...]
    iterations: int


@dataclass(slots=True)
class _ExactProgram:
    """The data of a program with independent equality rows.

    References:
        [EQ-OPT-QP-001]. No equation is evaluated.

    """

    h: list[Row]
    q: Row
    e: list[Row]
    g: list[Row]
    b: Row

    @_equation("EQ-OPT-QP-002")
    @_source("REF-NOCEDAL-WRIGHT-2006", where="Section 16.5", relation="background")
    @_source("REF-BLAND-1977", where=None, relation="background")
    def minimise(
        self, x: Row, working: list[int], limit: int, *, until_negative: bool = False
    ) -> tuple[Row, Row, Row, list[int], int] | None:
        """Run the primal active-set method from an exactly feasible point.

        Each iteration minimises on the face of the working set. A nonzero
        step stops at the first row it meets, which joins the set; at the
        minimiser of the face a row with a negative multiplier leaves, the one
        with the lowest index. A face without a minimiser gives a ray.

        Args:
            x: A feasible point.
            working: Independent rows that hold with equality at ``x``.
            limit: Largest number of iterations.
            until_negative: Stop as soon as the last variable is not positive
                (the first phase).

        Returns:
            ``(x, lambda, nu, working, iterations)``, or ``None`` when the
            program is unbounded or the limit is reached.

        References:
            [EQ-OPT-QP-002], [REF-NOCEDAL-WRIGHT-2006, Section 16.5],
            [REF-BLAND-1977].

        """
        n, m = len(x), len(self.e)
        e_rhs = [product(row, x) for row in self.e]
        for count in range(limit):
            if until_negative and x[-1] <= 0:
                return x, [_ZERO] * m, [_ZERO] * len(self.g), working, count
            # The minimiser of the face does not depend on x, whose fractions
            # are long; the system is solved for it and not for the step.
            rows = self.e + [self.g[i] for i in working]
            solution = solve_exact(
                [[*self.h[i], *(row[i] for row in rows)] for i in range(n)]
                + [[*row, *([_ZERO] * len(rows))] for row in rows],
                [-c for c in self.q] + e_rhs + [self.b[i] for i in working],
            )
            if solution is None:
                descent = [
                    -(product(row, x) + c)
                    for row, c in zip(self.h, self.q, strict=True)
                ]
                direction = project_on_null_space(self.h + rows, descent)
                longest: Fraction | None = None
            else:
                direction = [z - a for z, a in zip(solution, x, strict=False)]
                longest = Fraction(1)
            if not any(direction):
                assert solution is not None
                multipliers = solution[n:]
                negative = [
                    i for i, v in zip(working, multipliers[m:], strict=True) if v < 0
                ]
                if not negative:
                    nu = [_ZERO] * len(self.g)
                    for i, v in zip(working, multipliers[m:], strict=True):
                        nu[i] = v
                    return x, multipliers[:m], nu, working, count
                working = [i for i in working if i != min(negative)]
                continue
            blocker = -1
            for i, row in enumerate(self.g):
                rate = _ZERO if i in working else product(row, direction)
                if rate > 0:
                    reach = (self.b[i] - product(row, x)) / rate
                    if longest is None or reach < longest:
                        longest, blocker = reach, i
            if longest is None:
                return None
            x = [a + longest * d if d else a for a, d in zip(x, direction, strict=True)]
            if blocker >= 0:
                working = [*working, blocker]
        return None


@_equation("EQ-OPT-QP-002")
@_source("REF-NOCEDAL-WRIGHT-2006", where="Section 16.5", relation="background")
def refine(
    h: Matrix,
    q: Vector,
    ae: Matrix,
    be: Vector,
    ai: Matrix,
    bi: Vector,
    x: Vector,
    near: Sequence[int],
    limit: int,
) -> ExactOptimum | None:
    """Return the exact optimum of the stored data from a nearby point.

    The start is the exact projection of ``x`` on the rows in ``near``. When
    that violates another row, a first phase lowers the largest violation in
    exact arithmetic.

    Args:
        h: Symmetric positive semidefinite ``H``.
        q: Linear term.
        ae: Equality rows.
        be: Their right-hand sides.
        ai: Inequality rows of ``A_in x <= b_in``.
        bi: Their right-hand sides.
        x: Approximate solution.
        near: Inequality rows that the caller found active.
        limit: Largest number of iterations of each phase.

    Returns:
        The optimum, or ``None`` when the stored data have no feasible point
        (constraints that hold only to rounding), the program is unbounded or
        the limit is reached.

    Equation:
        [EQ-OPT-QP-002].

    References:
        [EQ-OPT-QP-002], [REF-NOCEDAL-WRIGHT-2006, Section 16.5].

    """
    e_all, e_rhs = rational_rows(ae), [Fraction(v) for v in be]
    kept = independent_rows(e_all)
    e = [e_all[i] for i in kept]
    g, b = rational_rows(ai), [Fraction(v) for v in bi]
    spent = 0
    found = exact_feasible_point(ae, be, ai, bi, x, near)
    if found is None:
        point = project_on_rows(e_all, e_rhs, [Fraction(v) for v in x])
        if any(product(r, point) != v for r, v in zip(e_all, e_rhs, strict=True)):
            return None
        violation = max(
            (product(r, point) - v for r, v in zip(g, b, strict=True)), default=_ZERO
        )
        size = len(q) + 1
        first = _ExactProgram(
            [[_ZERO] * size for _ in range(size)],
            [_ZERO] * len(q) + [Fraction(1)],
            [[*row, _ZERO] for row in e],
            [[*row, Fraction(-1)] for row in g] + [[_ZERO] * len(q) + [Fraction(-1)]],
            [*b, Fraction(1)],
        )
        outcome = first.minimise([*point, violation], [], limit, until_negative=True)
        if outcome is None or outcome[0][-1] > 0:
            return None
        start, spent = outcome[0][:-1], outcome[4]
    else:
        start = list(found)
    touching = [i for i in range(len(g)) if product(g[i], start) == b[i]]
    order = [i for i in near if i in touching]
    chosen = independent_rows(e + [g[i] for i in order])
    working = [order[k - len(e)] for k in chosen if k >= len(e)]
    program = _ExactProgram(rational_rows(h), [Fraction(v) for v in q], e, g, b)
    result = program.minimise(start, working, limit)
    if result is None:
        return None
    solution, lam, nu, working, count = result
    multipliers = [_ZERO] * len(ae)
    for i, v in zip(kept, lam, strict=True):
        multipliers[i] = v
    return ExactOptimum(
        tuple(solution), tuple(multipliers), tuple(nu), tuple(working), spent + count
    )
