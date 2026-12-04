"""Independent producer of the mathematical-infrastructure fixtures MI-01 .. MI-58.

Every expected value of this module is computed from the definition of the
problem alone: exact ``fractions.Fraction`` arithmetic (including a small
exact linear solver, an exact conjugate-gradient recursion, an exact
least-squares solve over a Krylov space and an exact enumeration of the
vertices of a linear program), closed forms derived in the comment of the
fixture, or 60-digit ``decimal`` evaluation that is rounded once to a float.
The module imports nothing from ``probstat``, NumPy or SciPy; a meta-test in
``tests/test_math_infra_contracts.py`` checks that by syntax tree and by a
clean interpreter, so other test modules can import it without a cycle.

The fixtures MI-01 to MI-58 are the fixtures M01 to M58 of the mathematical
infrastructure specification, renamed because ``M01`` to ``M23`` already name
measurement benchmark rows. A fixture function takes no argument and returns
a fresh ``dict`` whose ``"id"`` entry is the identifier. The keys name the
quantity. Nothing here is the output of the library under test, and no value
was copied from a specification table without being recomputed (the places
where a specification value was corrected or made more precise say so).

Data conventions:
    * an exact rational is a ``Fraction``; a vector is a ``tuple`` and a
      matrix a ``tuple`` of row ``tuple`` objects;
    * a quantity that is irrational is a ``float`` obtained from a 60-digit
      ``decimal`` evaluation (rounded once) or from a closed form in
      ``math`` functions, and its key says so (``_float``);
    * a callable entry (a function of the unknowns) is exact on ``Fraction``
      arguments.

Each fixture function also verifies its own algebra (a solve against its
residual, a closed form against an enumeration) and raises
``AssertionError`` if the producer disagrees with itself.

References:
    [REF-GOLUB-VANLOAN-2013, Section 4.2], [REF-NOCEDAL-WRIGHT-2006],
    [REF-BOYD-ETAL-2011]. The derivations are written in the comments of the
    fixtures; formulas that are classical and were not read say so.

"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Callable, Sequence
from decimal import Decimal, localcontext
from fractions import Fraction
from typing import Any

Q = Fraction
Vec = tuple[Fraction, ...]
Mat = tuple[tuple[Fraction, ...], ...]

_PRECISION = 60


# ---------------------------------------------------------------------------
# Exact helpers: no dependence on any library under test
# ---------------------------------------------------------------------------


def vec(values: Sequence[Any]) -> Vec:
    """Return a vector of ``Fraction`` entries."""
    return tuple(Fraction(v) for v in values)


def mat(rows: Sequence[Sequence[Any]]) -> Mat:
    """Return a matrix of ``Fraction`` entries from row sequences."""
    return tuple(tuple(Fraction(v) for v in row) for row in rows)


def dot(a: Sequence[Fraction], b: Sequence[Fraction]) -> Fraction:
    """Return the exact inner product ``a'b``."""
    return sum((x * y for x, y in zip(a, b, strict=True)), Q(0))


def mat_vec(a: Mat, v: Sequence[Fraction]) -> Vec:
    """Return the exact product ``A v``."""
    return tuple(dot(row, v) for row in a)


def mat_mul(a: Mat, b: Mat) -> Mat:
    """Return the exact product ``A B``."""
    cols = tuple(zip(*b, strict=True))
    return tuple(tuple(dot(row, col) for col in cols) for row in a)


def transpose(a: Mat) -> Mat:
    """Return ``A'``."""
    return tuple(zip(*a, strict=True))


def identity(n: int) -> Mat:
    """Return the ``n x n`` identity."""
    return tuple(tuple(Q(int(i == j)) for j in range(n)) for i in range(n))


def diag(values: Sequence[Any]) -> Mat:
    """Return the diagonal matrix of ``values``."""
    n = len(values)
    return tuple(
        tuple(Fraction(values[i]) if i == j else Q(0) for j in range(n))
        for i in range(n)
    )


def seeded_integer_matrix(seed: int, rows: int, cols: int, bound: int = 5) -> Mat:
    """Return a reproducible ``rows x cols`` matrix of integers in ``[-bound, bound]``.

    The integers come from ``random.Random(seed)``; every entry is an exact
    ``Fraction``, so a product with another seeded vector is exact.
    """
    rng = random.Random(seed)
    return tuple(
        tuple(Q(rng.randint(-bound, bound)) for _ in range(cols)) for _ in range(rows)
    )


def seeded_integer_vector(seed: int, n: int, bound: int = 5) -> Vec:
    """Return a reproducible vector of ``n`` integers in ``[-bound, bound]``."""
    rng = random.Random(seed)
    return tuple(Q(rng.randint(-bound, bound)) for _ in range(n))


def axpy(alpha: Fraction, x: Sequence[Fraction], y: Sequence[Fraction]) -> Vec:
    """Return ``alpha x + y``."""
    return tuple(alpha * a + b for a, b in zip(x, y, strict=True))


def sub(a: Sequence[Fraction], b: Sequence[Fraction]) -> Vec:
    """Return ``a - b``."""
    return tuple(x - y for x, y in zip(a, b, strict=True))


def scale(alpha: Fraction, a: Sequence[Fraction]) -> Vec:
    """Return ``alpha a``."""
    return tuple(alpha * x for x in a)


def solve(a: Mat, b: Sequence[Fraction]) -> Vec:
    """Solve ``A x = b`` exactly by Gauss-Jordan elimination with row swaps.

    Raises:
        ZeroDivisionError: If ``A`` is singular.

    """
    n = len(a)
    aug = [list(row) + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = next((r for r in range(col, n) if aug[r][col] != 0), None)
        if pivot is None:
            raise ZeroDivisionError("singular matrix")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        p = aug[col][col]
        aug[col] = [v / p for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                f = aug[r][col]
                aug[r] = [v - f * w for v, w in zip(aug[r], aug[col], strict=True)]
    return tuple(aug[i][n] for i in range(n))


def inverse(a: Mat) -> Mat:
    """Return ``A^-1`` exactly."""
    n = len(a)
    cols = [solve(a, tuple(Q(int(i == j)) for i in range(n))) for j in range(n)]
    return transpose(tuple(cols))


def determinant(a: Mat) -> Fraction:
    """Return the exact determinant by cofactor-free elimination."""
    n = len(a)
    m = [list(row) for row in a]
    det = Q(1)
    for col in range(n):
        pivot = next((r for r in range(col, n) if m[r][col] != 0), None)
        if pivot is None:
            return Q(0)
        if pivot != col:
            m[col], m[pivot] = m[pivot], m[col]
            det = -det
        det *= m[col][col]
        for r in range(col + 1, n):
            f = m[r][col] / m[col][col]
            m[r] = [v - f * w for v, w in zip(m[r], m[col], strict=True)]
    return det


def norm2_squared(a: Sequence[Fraction]) -> Fraction:
    """Return ``||a||_2^2`` exactly."""
    return dot(a, a)


def tridiagonal(n: int, lower: Any, diagonal: Any, upper: Any) -> Mat:
    """Return the ``n x n`` Toeplitz tridiagonal matrix (exact)."""
    lo, di, up = Fraction(lower), Fraction(diagonal), Fraction(upper)
    return tuple(
        tuple(
            di if i == j else lo if i == j + 1 else up if j == i + 1 else Q(0)
            for j in range(n)
        )
        for i in range(n)
    )


def inertia(a: Mat) -> tuple[int, int, int]:
    """Return ``(positive, negative, zero)`` eigenvalue counts of symmetric ``A``.

    Uses the exact ``L D L'`` factorization with symmetric pivoting on a
    nonzero diagonal entry, and a 2 x 2 block when only zero diagonal entries
    remain: by Sylvester's law of inertia the signs of the pivots count the
    eigenvalue signs.
    """
    m = [list(row) for row in a]
    n = len(m)
    pos = neg = zero = 0
    active = list(range(n))
    while active:
        pivot = next((i for i in active if m[i][i] != 0), None)
        if pivot is not None:
            d = m[pivot][pivot]
            pos += d > 0
            neg += d < 0
            active.remove(pivot)
            for i in active:
                f = m[i][pivot] / d
                for j in active:
                    m[i][j] -= f * m[pivot][j]
            continue
        pair = next(
            ((i, j) for i in active for j in active if i < j and m[i][j] != 0), None
        )
        if pair is None:
            zero += len(active)
            break
        i, j = pair
        # A 2 x 2 block [[0, c], [c, 0]] has one positive and one negative
        # eigenvalue; eliminate it with the block pivot.
        pos += 1
        neg += 1
        active.remove(i)
        active.remove(j)
        c = m[i][j]
        for r in active:
            for s in active:
                # Schur complement of the block: -[m_ri m_rj] B^-1 [m_si; m_sj]
                # with B^-1 = [[0, 1/c], [1/c, 0]].
                m[r][s] -= (m[r][i] * m[s][j] + m[r][j] * m[s][i]) / c
    return pos, neg, zero


# ---------------------------------------------------------------------------
# Exact iterative recursions (independent re-implementations)
# ---------------------------------------------------------------------------


def cg_exact(
    a: Mat,
    b: Sequence[Fraction],
    x0: Sequence[Fraction] | None = None,
    preconditioner: Mat | None = None,
    max_steps: int | None = None,
) -> dict[str, object]:
    """Run preconditioned conjugate gradients in exact arithmetic.

    The recursion is the textbook one for ``M^-1`` given as the matrix
    ``preconditioner``: ``z = M^-1 r``, ``p = z``, ``alpha = r'z / p'Ap``,
    ``x += alpha p``, ``r -= alpha A p``, ``beta = r_new'z_new / r_old'z_old``.

    Returns:
        A dict with ``iterates`` (``x`` after each step, including ``x0``),
        ``residual_norms_squared`` (``||r||^2`` of each iterate),
        ``curvatures`` (``p'Ap`` of each direction used) and ``reason`` in
        ``{"exact", "max_steps", "nonpositive_curvature"}``.

    """
    n = len(b)
    x = tuple(x0) if x0 is not None else (Q(0),) * n
    r = sub(b, mat_vec(a, x))
    iterates = [x]
    rnorms = [norm2_squared(r)]
    curvatures: list[Fraction] = []
    limit = max_steps if max_steps is not None else 4 * n + 4
    if rnorms[0] == 0:
        return {
            "iterates": iterates,
            "residual_norms_squared": rnorms,
            "curvatures": curvatures,
            "reason": "exact",
        }
    z = mat_vec(preconditioner, r) if preconditioner is not None else r
    p = z
    rz = dot(r, z)
    for _ in range(limit):
        ap = mat_vec(a, p)
        curv = dot(p, ap)
        curvatures.append(curv)
        if curv <= 0:
            return {
                "iterates": iterates,
                "residual_norms_squared": rnorms,
                "curvatures": curvatures,
                "reason": "nonpositive_curvature",
            }
        alpha = rz / curv
        x = axpy(alpha, p, x)
        r = axpy(-alpha, ap, r)
        iterates.append(x)
        rnorms.append(norm2_squared(r))
        if rnorms[-1] == 0:
            return {
                "iterates": iterates,
                "residual_norms_squared": rnorms,
                "curvatures": curvatures,
                "reason": "exact",
            }
        z = mat_vec(preconditioner, r) if preconditioner is not None else r
        rz_new = dot(r, z)
        p = axpy(rz_new / rz, p, z)
        rz = rz_new
    return {
        "iterates": iterates,
        "residual_norms_squared": rnorms,
        "curvatures": curvatures,
        "reason": "max_steps",
    }


def minimal_residual_over_krylov(
    a: Mat, b: Sequence[Fraction], x0: Sequence[Fraction], k: int
) -> tuple[Vec, Fraction]:
    """Return the exact minimizer of ``||b - A x||_2`` over ``x0 + K_k(A, r0)``.

    ``K_k(A, r0) = span{r0, A r0, ..., A^(k-1) r0}``; the least-squares
    problem is solved by its normal equations in exact arithmetic (a
    singular Gram matrix, which happens when the Krylov space is smaller
    than ``k``, is reduced to an independent subset of the basis first).
    This is the quantity GMRES(k) with ``x0`` produces in exact arithmetic
    (definition of the method, not its Arnoldi implementation).

    Returns:
        ``(x, ||b - A x||^2)``.

    """
    r0 = sub(b, mat_vec(a, x0))
    basis: list[Vec] = []
    v = r0
    for _ in range(k):
        candidate = v
        if all(c == 0 for c in candidate):
            break
        basis.append(candidate)
        v = mat_vec(a, v)
    # Keep an independent subset (exact rank test by a Gram determinant).
    kept: list[Vec] = []
    for cand in basis:
        trial = kept + [cand]
        gram = mat([[dot(u, w) for w in trial] for u in trial])
        if determinant(gram) != 0:
            kept = trial
    if not kept:
        return tuple(x0), norm2_squared(r0)
    av = [mat_vec(a, u) for u in kept]
    gram = mat([[dot(u, w) for w in av] for u in av])
    rhs = tuple(dot(u, r0) for u in av)
    coeff = solve(gram, rhs)
    x = tuple(x0)
    for c, u in zip(coeff, kept, strict=True):
        x = axpy(c, u, x)
    residual = sub(b, mat_vec(a, x))
    return x, norm2_squared(residual)


def restarted_minimal_residual(
    a: Mat, b: Sequence[Fraction], m: int, cycles: int
) -> list[Fraction]:
    """Return ``||r||^2`` after each restart cycle of exact GMRES(m), ``x0 = 0``."""
    x: Vec = (Q(0),) * len(b)
    history = [norm2_squared(b)]
    for _ in range(cycles):
        x, res = minimal_residual_over_krylov(a, b, x, m)
        history.append(res)
        if res == 0:
            break
    return history


# ---------------------------------------------------------------------------
# High-precision helpers (decimal): pi, erf, the normal law, KL
# ---------------------------------------------------------------------------


def _atan_inverse(n: int) -> Decimal:
    """Return ``atan(1/n)`` by its Taylor series in the current context."""
    x = Decimal(1) / Decimal(n)
    x2 = x * x
    term = x
    total = x
    k = 1
    eps = Decimal(10) ** (-(_PRECISION + 10))
    while abs(term) > eps:
        term = -term * x2
        k += 2
        total += term / k
    return total


def decimal_pi() -> Decimal:
    """Return pi from Machin's formula ``16 atan(1/5) - 4 atan(1/239)``."""
    with localcontext() as ctx:
        ctx.prec = _PRECISION + 20
        return 16 * _atan_inverse(5) - 4 * _atan_inverse(239)


def decimal_erf(z: Decimal) -> Decimal:
    """Return ``erf(z)`` from its Maclaurin series (use for ``|z| <= 8``)."""
    with localcontext() as ctx:
        ctx.prec = _PRECISION + 40
        total = Decimal(0)
        term = z
        k = 0
        eps = Decimal(10) ** (-(_PRECISION + 20))
        z2 = z * z
        while True:
            total += term / (2 * k + 1)
            k += 1
            term = -term * z2 / k
            if abs(term / (2 * k + 1)) < eps and k > 5:
                break
        return 2 * total / decimal_pi().sqrt()


def decimal_normal_cdf(x: Decimal) -> Decimal:
    """Return the standard normal distribution function ``Phi(x)``."""
    with localcontext() as ctx:
        ctx.prec = _PRECISION + 40
        return (1 + decimal_erf(x / Decimal(2).sqrt())) / 2


def decimal_normal_quantile(p: Decimal) -> Decimal:
    """Return ``Phi^-1(p)`` by bisection on ``Phi`` (``1e-12 <= p <= 1 - 1e-12``)."""
    with localcontext() as ctx:
        ctx.prec = _PRECISION + 40
        lo, hi = Decimal(-8), Decimal(8)
        for _ in range(260):
            mid = (lo + hi) / 2
            if decimal_normal_cdf(mid) < p:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2


def to_float(x: Decimal | Fraction) -> float:
    """Round a ``Decimal`` or ``Fraction`` once to the nearest float."""
    if isinstance(x, Fraction):
        return float(x)
    return float(x)


def fraction_of_decimal(x: Decimal) -> Fraction:
    """Return the exact rational value of a ``Decimal``."""
    return Fraction(x)


# ---------------------------------------------------------------------------
# Exact linear programming by vertex enumeration (for MI-56)
# ---------------------------------------------------------------------------


def lp_maximum_by_enumeration(
    objective: Sequence[Fraction],
    equality_rows: Sequence[Sequence[Fraction]],
    right_hand_side: Sequence[Fraction],
) -> tuple[Fraction, Vec]:
    """Maximize ``c'x`` over ``{x >= 0 : E x = rhs}`` by enumerating all bases.

    Every basic feasible solution is found by solving each square subsystem
    exactly; for a bounded nonempty polytope the maximum of a linear
    objective is attained at one of them. Only meant for a handful of
    variables.

    Returns:
        The optimal value and one optimal vertex.

    Raises:
        ValueError: If no basic feasible solution exists.

    """
    rows = len(equality_rows)
    cols = len(objective)
    best: tuple[Fraction, Vec] | None = None
    for basis in itertools.combinations(range(cols), rows):
        sub_matrix = tuple(
            tuple(equality_rows[i][j] for j in basis) for i in range(rows)
        )
        if determinant(sub_matrix) == 0:
            continue
        values = solve(sub_matrix, tuple(right_hand_side))
        if any(v < 0 for v in values):
            continue
        point = [Q(0)] * cols
        for j, v in zip(basis, values, strict=True):
            point[j] = v
        value = dot(objective, point)
        if best is None or value > best[0]:
            best = (value, tuple(point))
    if best is None:
        raise ValueError("no basic feasible solution")
    return best


# ---------------------------------------------------------------------------
# Document 01: operators, derivatives, scaling (MI-01 .. MI-05)
# ---------------------------------------------------------------------------


def mi_01() -> dict[str, object]:
    """MI-01: ``A = [[1, 2, 0], [0, -1, 3]]``, adjoint action and dot test.

    Derivation: ``A x = (1 + 4, -2 + 9) = (5, 7)``; ``A' y = (2, 4 + 1, -3)``;
    ``y'(A x) = 10 - 7 = 3`` and ``(A' y)'x = 2 + 10 - 9 = 3``.
    """
    a = mat([[1, 2, 0], [0, -1, 3]])
    x, y = vec([1, 2, 3]), vec([2, -1])
    ax, aty = mat_vec(a, x), mat_vec(transpose(a), y)
    assert ax == vec([5, 7]) and aty == vec([2, 5, -3])
    assert dot(y, ax) == dot(aty, x) == 3
    return {
        "id": "MI-01",
        "matrix": a,
        "x": x,
        "y": y,
        "Ax": ax,
        "Aty": aty,
        "dot": dot(y, ax),
    }


def mi_02() -> dict[str, object]:
    """MI-02: ``f = 1/2 x'Qx``, ``Q = [[4, 1], [1, 3]]``, at ``x = (2, -1)``.

    Derivation: ``g = Q x = (8 - 1, 2 - 3) = (7, -1)``, ``f = (14 + 1)/2 =
    15/2``, ``H = Q`` so ``H v = Q v`` for every ``v`` (``f`` is quadratic and
    the second-order Taylor expansion is exact).
    """
    q = mat([[4, 1], [1, 3]])
    x = vec([2, -1])
    directions = (vec([1, 0]), vec([0, 1]), vec([3, -2]), vec([1, 1]))

    def value(point: Sequence[Fraction]) -> Fraction:
        """Return ``f`` exactly."""
        return dot(point, mat_vec(q, point)) / 2

    assert mat_vec(q, x) == vec([7, -1]) and value(x) == Q(15, 2)
    return {
        "id": "MI-02",
        "Q": q,
        "x": x,
        "value": value(x),
        "gradient": mat_vec(q, x),
        "directions": directions,
        "hessian_vector_products": tuple(mat_vec(q, v) for v in directions),
        "function": value,
        "gradient_function": lambda p: mat_vec(q, p),
    }


def mi_03() -> dict[str, object]:
    """MI-03: ``F(x) = (x1^2 + x2, x1 x2)`` at ``(2, 3)``.

    Derivation: ``F = (7, 6)``; ``J = [[2 x1, 1], [x2, x1]] = [[4, 1], [3,
    2]]``. For ``v = (1, -2)``: ``J v = (2, -1)``; for ``w = (1, 2)``:
    ``J' w = (4 + 6, 1 + 4) = (10, 5)``; ``w'(J v) = 0 = v'(J' w)``.
    """
    x = vec([2, 3])
    jac = mat([[4, 1], [3, 2]])
    v, w = vec([1, -2]), vec([1, 2])

    def function(p: Sequence[Fraction]) -> Vec:
        """Return ``F`` exactly."""
        return (p[0] * p[0] + p[1], p[0] * p[1])

    assert function(x) == vec([7, 6])
    jvp, vjp = mat_vec(jac, v), mat_vec(transpose(jac), w)
    assert jvp == vec([2, -1]) and vjp == vec([10, 5])
    assert dot(w, jvp) == dot(v, vjp) == 0
    return {
        "id": "MI-03",
        "x": x,
        "value": function(x),
        "jacobian": jac,
        "v": v,
        "w": w,
        "jvp": jvp,
        "vjp": vjp,
        "dot": dot(w, jvp),
        "function": function,
    }


def mi_04() -> dict[str, object]:
    """MI-04: variable scaling ``S = diag(1e-3, 1e3)`` with ``x = S z``.

    The objective of MI-02 is used unchanged. Derivation: ``f_z(z) =
    f(S z)``; ``grad f_z = S' grad f = S g_x``, ``H_z = S' H S``, ``J_z = J
    S`` (chain rule). With ``Q`` and ``x = (2, -1)``: ``z = S^-1 x = (2000,
    -1/1000)``, ``g_z = (7/1000, -1000)``, ``H_z = [[4/10^6, 1], [1, 3 *
    10^6]]`` (entries ``s_i s_j Q_ij``). The Jacobian of MI-03 gives ``J_z =
    [[4/1000, 1000], [3/1000, 2000]]`` (column ``j`` times ``s_j``).
    Constraint scaling: ``c_hat = T c`` with ``T = diag(10^6)`` for the
    constraint ``x1 + x2 = 3`` of MI-18 and its multiplier ``-4`` gives
    ``lambda_hat = lambda / 10^6`` (``lambda = T' lambda_hat``, objective
    unchanged). If the objective is also scaled, ``f_hat = omega f``, then
    ``lambda = T' lambda_hat / omega`` (derived here: stationarity of
    ``omega f + lambda_hat' T c`` is ``omega grad f + J' T' lambda_hat = 0``).
    With ``omega = 5`` and ``T =
    10^6`` the scaled multiplier of the original ``-4`` is ``lambda_hat =
    omega lambda / T = -1/50000``, and ``T lambda_hat / omega = -4`` again (the
    original multiplier does not depend on the scaling).
    """
    s = vec([Q(1, 1000), Q(1000)])
    q = mat([[4, 1], [1, 3]])
    x = vec([2, -1])
    z = tuple(xi / si for xi, si in zip(x, s, strict=True))
    g_x = mat_vec(q, x)
    g_z = tuple(si * gi for si, gi in zip(s, g_x, strict=True))
    h_z = tuple(tuple(s[i] * q[i][j] * s[j] for j in range(2)) for i in range(2))
    jac_x = mat([[4, 1], [3, 2]])
    jac_z = tuple(tuple(jac_x[i][j] * s[j] for j in range(2)) for i in range(2))
    assert z == vec([2000, Q(-1, 1000)])
    assert g_z == vec([Q(7, 1000), -1000])
    assert h_z == mat([[Q(4, 10**6), 1], [1, 3 * 10**6]])
    assert jac_z == mat([[Q(4, 1000), 1000], [Q(3, 1000), 2000]])
    row_scale = Q(10**6)
    return {
        "id": "MI-04",
        "S": s,
        "Q": q,
        "x": x,
        "z": z,
        "gradient_x": g_x,
        "gradient_z": g_z,
        "hessian_z": h_z,
        "jacobian_x": jac_x,
        "jacobian_z": jac_z,
        "row_scale": row_scale,
        "multiplier": Q(-4),
        "scaled_multiplier": Q(-4) / row_scale,
        "objective_scale": Q(5),
        "scaled_multiplier_with_scaled_objective": Q(5) * Q(-4) / row_scale,
    }


def mi_05() -> dict[str, object]:
    """MI-05: wrong transpose, stale cache and NaN callback.

    Derivation: take ``A`` of MI-01 and the wrong transpose ``B' =
    [[1, 0], [2, 1], [0, 3]]`` (the entry ``A_22 = -1`` entered with the
    wrong sign). Then ``B' y = (2, 4 - 1, -3) = (2, 3, -3)``, ``(B'y)'x = 2
    + 6 - 9 = -1`` against ``y'(A x) = 3``: the two inner products differ by
    4, so the dot test fails whatever the tolerance below ``4 / scale`` with
    ``scale = ||A x|| ||y|| + ||x|| ||B' y||``. A NaN output is a failure of
    the evaluation, never a result.
    """
    a = mat([[1, 2, 0], [0, -1, 3]])
    wrong_transpose = mat([[1, 0], [2, 1], [0, 3]])
    x, y = vec([1, 2, 3]), vec([2, -1])
    forward = dot(y, mat_vec(a, x))
    backward = dot(mat_vec(wrong_transpose, y), x)
    assert forward == 3 and backward == -1
    scale_float = math.hypot(*map(float, mat_vec(a, x))) * math.hypot(
        *map(float, y)
    ) + math.hypot(*map(float, x)) * math.hypot(
        *map(float, mat_vec(wrong_transpose, y))
    )
    return {
        "id": "MI-05",
        "matrix": a,
        "wrong_transpose": wrong_transpose,
        "x": x,
        "y": y,
        "forward_inner": forward,
        "wrong_transpose_inner": backward,
        "relative_error_float": float(abs(forward - backward)) / scale_float,
        "scale_float": scale_float,
    }


# ---------------------------------------------------------------------------
# Document 02: sparse storage (MI-06)
# ---------------------------------------------------------------------------


def poisson_matrix(n: int) -> Mat:
    """Return the 1D Dirichlet Poisson matrix ``tridiag(-1, 2, -1)`` (exact)."""
    return tridiagonal(n, -1, 2, -1)


def poisson_eigenvalues_float(n: int) -> tuple[float, ...]:
    """Return ``2 - 2 cos(j pi / (n + 1))`` for ``j = 1 .. n`` (ascending).

    Derivation: ``v_k = sin(j pi k / (n + 1))`` satisfies ``-v_(k-1) + 2 v_k -
    v_(k+1) = (2 - 2 cos(j pi / (n + 1))) v_k`` by the sum-to-product
    identity, with ``v_0 = v_(n+1) = 0``.
    """
    return tuple(2.0 - 2.0 * math.cos(j * math.pi / (n + 1)) for j in range(1, n + 1))


def laplacian_2d(m: int) -> Mat:
    """Return the five-point Laplacian on an ``m x m`` interior grid (exact).

    Kronecker sum ``T (x) I + I (x) T`` with ``T = tridiag(-1, 2, -1)`` of
    size ``m``; unknown ``(i, j)`` has index ``i m + j`` and the Dirichlet
    boundary rows are removed (they are not unknowns).
    """
    t = poisson_matrix(m)
    size = m * m
    rows = []
    for i1 in range(m):
        for j1 in range(m):
            row = [Q(0)] * size
            for i2 in range(m):
                for j2 in range(m):
                    value = Q(0)
                    if i1 == i2:
                        value += t[j1][j2]
                    if j1 == j2:
                        value += t[i1][i2]
                    row[i2 * m + j2] = value
            rows.append(tuple(row))
    return tuple(rows)


def laplacian_2d_nnz(m: int) -> int:
    """Return the nonzeros ``5 m^2 - 4 m`` of the ``m x m`` five-point Laplacian.

    Derivation: the diagonal contributes ``m^2``; each of the four neighbour
    directions contributes ``m (m - 1)`` entries, ``4 m (m - 1)`` in all.
    """
    return m * m + 4 * m * (m - 1)


def bar_element_matrix(n_elements: int, stiffness: Sequence[Any]) -> Mat:
    """Return the free-free stiffness assembled from ``EA/h [[1, -1], [-1, 1]]``.

    ``stiffness[e]`` is the element stiffness ``k_e = E_e A_e / h_e``; node
    ``e`` and ``e + 1`` are the ends of element ``e``.
    """
    n = n_elements + 1
    k = [[Q(0)] * n for _ in range(n)]
    for e, ke in enumerate(stiffness):
        ke = Fraction(ke)
        k[e][e] += ke
        k[e + 1][e + 1] += ke
        k[e][e + 1] -= ke
        k[e + 1][e] -= ke
    return tuple(tuple(row) for row in k)


def mi_06() -> dict[str, object]:
    """MI-06: sparse storage worked example of the specification.

    Triplets ``(0,0,2), (0,0,1), (0,2,-1), (1,1,4), (2,0,5), (2,2,2)`` sum
    the duplicate ``(0,0)`` to 3 and represent ``A = [[3,0,-1],[0,4,0],
    [5,0,2]]``. Row-compressed storage: ``indptr = (0, 2, 3, 5)``, ``indices =
    (0, 2, 1, 0, 2)``, ``data = (3, -1, 4, 5, 2)`` (the order of the entries
    inside a row is by column). For ``x = (1, 2, 3)``: ``A x = (3 - 3, 8,
    5 + 6) = (0, 8, 11)`` and ``A' x = (3 + 15, 8, -1 + 6) = (18, 8, 5)``.
    ``det A = 3 (4 * 2) + (-1)(0 - 4 * 5) = 24 + 20 = 44``. Further cases:
    a ``2 x 5`` matrix with an empty row, a duplicate that cancels exactly,
    unsorted input, and the Poisson counts of document 02.
    """
    triplets = (
        (0, 0, Q(2)),
        (0, 0, Q(1)),
        (0, 2, Q(-1)),
        (1, 1, Q(4)),
        (2, 0, Q(5)),
        (2, 2, Q(2)),
    )
    a = mat([[3, 0, -1], [0, 4, 0], [5, 0, 2]])
    x = vec([1, 2, 3])
    ax = mat_vec(a, x)
    atx = mat_vec(transpose(a), x)
    assert ax == vec([0, 8, 11]) and atx == vec([18, 8, 5])
    assert determinant(a) == 44 and solve(a, ax) == x
    summed = [[Q(0)] * 3 for _ in range(3)]
    for i, j, v in triplets:
        summed[i][j] += v
    assert mat(summed) == a
    # Rectangular 2 x 5 with an empty first row.
    rect = mat([[0, 0, 0, 0, 0], [1, 0, 0, 0, -2]])
    rect_x = vec([1, 2, 3, 4, 5])
    rect_y = vec([7, 3])
    assert mat_vec(rect, rect_x) == vec([0, -9])
    assert mat_vec(transpose(rect), rect_y) == vec([3, 0, 0, 0, -6])
    # A duplicate pair that cancels: (1, 1, 2) and (1, 1, -2) leave an
    # explicit zero before the policy is applied, and no entry after it.
    cancelling = ((0, 0, Q(1)), (1, 1, Q(2)), (1, 1, Q(-2)), (1, 0, Q(3)))
    return {
        "id": "MI-06",
        "triplets": triplets,
        "matrix": a,
        "indptr": (0, 2, 3, 5),
        "indices": (0, 2, 1, 0, 2),
        "data": vec([3, -1, 4, 5, 2]),
        "x": x,
        "Ax": ax,
        "Atx": atx,
        "determinant": determinant(a),
        "rectangular": rect,
        "rectangular_indptr": (0, 0, 2),
        "rectangular_indices": (0, 4),
        "rectangular_data": vec([1, -2]),
        "rectangular_x": rect_x,
        "rectangular_Ax": mat_vec(rect, rect_x),
        "rectangular_y": rect_y,
        "rectangular_Aty": mat_vec(transpose(rect), rect_y),
        "cancelling_triplets": cancelling,
        "cancelling_dense": mat([[1, 0], [3, 0]]),
        "poisson_nnz": lambda n: 3 * n - 2,
        "laplacian_2d_nnz": laplacian_2d_nnz,
    }


# ---------------------------------------------------------------------------
# Document 03: Krylov solvers (MI-07 .. MI-11)
# ---------------------------------------------------------------------------


def mi_07() -> dict[str, object]:
    """MI-07: SPD ``A = [[4, 1], [1, 3]]``, ``b = (1, 2)``, ``x = (1/11, 7/11)``.

    Derivation: ``det A = 11``, ``A^-1 = (1/11) [[3, -1], [-1, 4]]``, ``x =
    (3 - 2, -1 + 8)/11``. Conjugate gradients terminate in at most two
    steps on a 2 x 2 SPD matrix; the exact recursion is run here with and
    without the Jacobi preconditioner ``M^-1 = diag(1/4, 1/3)``. ``b = 0``
    and ``x0 = x`` give residual 0 and no step.
    """
    a = mat([[4, 1], [1, 3]])
    b = vec([1, 2])
    x = vec([Q(1, 11), Q(7, 11)])
    assert mat_vec(a, x) == b
    jacobi = mat([[Q(1, 4), 0], [0, Q(1, 3)]])
    plain = cg_exact(a, b)
    pre = cg_exact(a, b, preconditioner=jacobi)
    zero_rhs = cg_exact(a, vec([0, 0]))
    exact_start = cg_exact(a, b, x0=x)
    assert plain["iterates"][-1] == x and pre["iterates"][-1] == x  # type: ignore[index]
    assert zero_rhs["iterates"] == [vec([0, 0])]
    assert exact_start["iterates"] == [x]
    return {
        "id": "MI-07",
        "matrix": a,
        "b": b,
        "x": x,
        "jacobi_inverse": jacobi,
        "cg": plain,
        "pcg": pre,
        "zero_rhs": zero_rhs,
        "exact_start": exact_start,
        "inverse": inverse(a),
    }


def mi_08() -> dict[str, object]:
    """MI-08: symmetric indefinite ``[[0, 1], [1, 0]]``, ``b = (2, 3)``.

    Derivation: ``A`` swaps the two entries, so ``x = (3, 2)``; the
    eigenvalues are ``+-1`` with eigenvectors ``(1, +-1)/sqrt 2``. The
    curvature of ``(1, -1)`` is ``p'Ap = -2 < 0``, so conjugate gradients
    started so that ``p0`` has a component along it meets nonpositive
    curvature; the exact recursion records which step. ``A = diag(1, -1)``
    with ``b = (1, 1)`` gives ``p0'Ap0 = 1 - 1 = 0`` at the very first
    direction, a zero curvature, and the solution ``x = (1, -1)``.
    """
    a = mat([[0, 1], [1, 0]])
    b = vec([2, 3])
    x = vec([3, 2])
    assert mat_vec(a, x) == b
    cg_run = cg_exact(a, b)
    negative_direction = vec([1, -1])
    negative_curvature = dot(negative_direction, mat_vec(a, negative_direction))
    assert negative_curvature == -2
    cg_negative_start = cg_exact(a, vec([1, -1]))
    assert cg_negative_start["reason"] == "nonpositive_curvature"
    d = mat([[1, 0], [0, -1]])
    bd = vec([1, 1])
    zero_run = cg_exact(d, bd)
    assert (
        zero_run["curvatures"] == [0] and zero_run["reason"] == "nonpositive_curvature"
    )
    assert mat_vec(d, vec([1, -1])) == bd
    return {
        "id": "MI-08",
        "matrix": a,
        "b": b,
        "x": x,
        "inertia": inertia(a),
        "cg_run": cg_run,
        "negative_direction": negative_direction,
        "negative_curvature": negative_curvature,
        "rhs_with_negative_first_direction": vec([1, -1]),
        "cg_negative_start": cg_negative_start,
        "zero_curvature_matrix": d,
        "zero_curvature_b": bd,
        "zero_curvature_solution": vec([1, -1]),
        "zero_curvature_run": zero_run,
    }


def mi_09() -> dict[str, object]:
    """MI-09: nonnormal ``A = [[1, 10, 0], [0, 1, 10], [0, 0, 1]]``.

    Derivation: ``b = A (1, 2, 3) = (1 + 20, 2 + 30, 3) = (21, 32, 3)``. ``A``
    is unit upper triangular, so ``(A - I)^3 = 0`` and the minimal polynomial
    is ``(t - 1)^3``: the Krylov space of ``b`` fills ``R^3`` at step 3 and
    GMRES with full dimension is exact at step 3 and not before. The squared
    residual norms of the exact minimal-residual iterates ``k = 0 .. 3`` and
    of restarted GMRES(1) over several cycles are computed by the exact
    least-squares definition. ``b = e1`` is an eigenvector (``A e1 = e1``),
    so the Krylov space is one-dimensional: an exact (happy) breakdown at
    step 1 with ``x = e1``.
    """
    a = mat([[1, 10, 0], [0, 1, 10], [0, 0, 1]])
    x = vec([1, 2, 3])
    b = mat_vec(a, x)
    assert b == vec([21, 32, 3])
    zero = vec([0, 0, 0])
    full = [minimal_residual_over_krylov(a, b, zero, k) for k in range(0, 4)]
    assert full[3][0] == x and full[3][1] == 0
    assert full[2][1] > 0 and full[1][1] > 0
    assert all(full[k + 1][1] <= full[k][1] for k in range(3))
    restart_one = restarted_minimal_residual(a, b, 1, 4)
    assert all(restart_one[k + 1] <= restart_one[k] for k in range(4))
    # Stagnation: after the first cycle the squared residual stays above 770
    # (from 1474), a reduction of under 1% per cycle.
    assert restart_one[1] < 800 and restart_one[-1] > 770
    e1 = vec([1, 0, 0])
    breakdown = minimal_residual_over_krylov(a, e1, zero, 3)
    assert breakdown[0] == e1 and breakdown[1] == 0
    return {
        "id": "MI-09",
        "matrix": a,
        "x": x,
        "b": b,
        "residual_norms_squared_by_dimension": tuple(r[1] for r in full),
        "iterates_by_dimension": tuple(r[0] for r in full),
        "restart_one_residual_norms_squared": tuple(restart_one),
        "breakdown_rhs": e1,
        "breakdown_solution": e1,
        "krylov_dimension_of_b": 3,
        "krylov_dimension_of_e1": 1,
    }


def mi_10() -> dict[str, object]:
    """MI-10: rectangular ``A = [[1, 0], [0, 1], [1, 1]]``, ``b = (1, 2, 4)``.

    Derivation: ``A'A = [[2, 1], [1, 2]]``, ``A'b = (5, 6)``, ``x = (1/3)
    [[2, -1], [-1, 2]] (5, 6) = (4/3, 7/3)``; ``r = b - A x = (-1/3, -1/3,
    1/3)`` with ``||r||^2 = 1/3`` and ``A'r = 0``. Damped problem ``min
    ||A x - b||^2 + delta^2 ||x||^2`` with ``delta^2 = 1/4`` has the normal
    equations ``(A'A + delta^2 I) x = A'b``, checked by the singular value
    decomposition of ``A`` (singular values ``sqrt 3`` and ``1``, from the
    eigenvalues ``3, 1`` of ``A'A``). A rank-one matrix ``[[1, 1], [2, 2]]``
    with ``b = (1, 3)`` has the minimum-norm least-squares solution ``(7/10,
    7/10)`` (derived from ``A+ = v u' / (||u||^2 ||v||^2)`` with ``u = (1,
    2)``, ``v = (1, 1)``).
    """
    a = mat([[1, 0], [0, 1], [1, 1]])
    b = vec([1, 2, 4])
    at = transpose(a)
    gram = mat_mul(at, a)
    x = solve(gram, mat_vec(at, b))
    assert x == vec([Q(4, 3), Q(7, 3)])
    residual = sub(b, mat_vec(a, x))
    assert residual == vec([Q(-1, 3), Q(-1, 3), Q(1, 3)])
    assert mat_vec(at, residual) == vec([0, 0])
    assert norm2_squared(residual) == Q(1, 3)
    damping_squared = Q(1, 4)
    damped_gram = tuple(
        tuple(gram[i][j] + (damping_squared if i == j else 0) for j in range(2))
        for i in range(2)
    )
    damped = solve(damped_gram, mat_vec(at, b))
    # Independent route: SVD of A. A'A has eigenpairs (3, (1,1)/sqrt2) and
    # (1, (1,-1)/sqrt2); right singular vectors v_i, left u_i = A v_i/sigma_i;
    # x = sum sigma_i/(sigma_i^2 + delta^2) (u_i'b) v_i.
    s2 = math.sqrt(2.0)
    damped_float = [0.0, 0.0]
    bf = [float(t) for t in b]
    for sigma2, v in ((3.0, (1 / s2, 1 / s2)), (1.0, (1 / s2, -1 / s2))):
        sigma = math.sqrt(sigma2)
        av = (v[0], v[1], v[0] + v[1])
        ub = sum(avi * bi for avi, bi in zip(av, bf, strict=True)) / sigma
        coeff = sigma / (sigma2 + 0.25) * ub
        damped_float[0] += coeff * v[0]
        damped_float[1] += coeff * v[1]
    assert all(abs(float(damped[i]) - damped_float[i]) < 1e-14 for i in range(2))
    rank_one = mat([[1, 1], [2, 2]])
    rank_one_b = vec([1, 3])
    min_norm = vec([Q(7, 10), Q(7, 10)])
    # Check: it solves the normal equations and is orthogonal to null(A) = (1,-1).
    ra = transpose(rank_one)
    assert mat_vec(mat_mul(ra, rank_one), min_norm) == mat_vec(ra, rank_one_b)
    assert dot(min_norm, vec([1, -1])) == 0
    return {
        "id": "MI-10",
        "matrix": a,
        "b": b,
        "x": x,
        "residual": residual,
        "residual_norm_squared": norm2_squared(residual),
        "normal_residual": mat_vec(at, residual),
        "damping_squared": damping_squared,
        "damped_solution": damped,
        "damped_solution_float": tuple(damped_float),
        "rank_one_matrix": rank_one,
        "rank_one_b": rank_one_b,
        "rank_one_minimum_norm_solution": min_norm,
        "rank_one_rank": 1,
    }


def convection_diffusion_matrix(n: int, peclet: Any) -> Mat:
    """Return ``tridiag(-(1 + p), 2, -(1 - p))`` (centred scheme, cell Peclet ``p``).

    Derivation: ``-u'' + c u'`` discretized by central differences and
    multiplied by ``h^2`` is ``-(u_(i-1) - 2 u_i + u_(i+1)) + (p)(u_(i+1) -
    u_(i-1))`` with ``p = c h / 2``, so the sub-diagonal is ``-(1 + p)`` and
    the super-diagonal ``-(1 - p)`` (dimensionless).
    """
    p = Fraction(peclet)
    return tridiagonal(n, -(1 + p), 2, -(1 - p))


def mi_11() -> dict[str, object]:
    """MI-11: the Krylov test matrices of document 03.

    Derivations. (a) Poisson ``T = tridiag(-1, 2, -1)``: eigenvalues
    ``2 - 2 cos(j pi/(n + 1))`` (see ``poisson_eigenvalues_float``). (b)
    Shifted indefinite ``T - s I``: eigenvalues shifted by ``-s``; with ``n
    = 5`` and ``s = 3/2`` the eigenvalues ``2 - 2 cos(j pi/6) - 3/2`` are
    ``-1.232, -0.5, 0.5, 1.5, 2.232``: two negative and three positive, none
    zero, inertia ``(3, 2, 0)`` (checked by the exact pivot signs). (c)
    Convection-diffusion ``tridiag(-(1+p), 2, -(1-p))``: a Toeplitz
    tridiagonal matrix with off-diagonal product ``(1+p)(1-p) > 0`` has the
    real eigenvalues ``2 + 2 sqrt((1+p)(1-p)) cos(j pi/(n + 1))``
    (the classical formula for Toeplitz tridiagonal matrices, not read; it
    is checked here against the exact characteristic polynomial value at
    each eigenvalue, to float accuracy). (d) The diagonal ``(1, 1e-4, 1e-8,
    1e-12)`` has condition number ``1e12`` exactly. (e) Scaling ``A -> c A``
    and ``b -> c b`` leaves ``x`` unchanged for every ``c != 0``. The exact
    solutions are manufactured: ``x_k = k`` and ``b = A x``.
    """
    n = 5
    t = poisson_matrix(n)
    x = vec(list(range(1, n + 1)))
    shift = Q(3, 2)
    shifted = tuple(
        tuple(t[i][j] - (shift if i == j else 0) for j in range(n)) for i in range(n)
    )
    shifted_eigenvalues = tuple(e - 1.5 for e in poisson_eigenvalues_float(n))
    assert inertia(shifted) == (3, 2, 0)
    p = Q(1, 2)
    cd = convection_diffusion_matrix(n, p)
    cd_eigs = tuple(
        2.0
        + 2.0 * math.sqrt(float((1 + p) * (1 - p))) * math.cos(j * math.pi / (n + 1))
        for j in range(1, n + 1)
    )
    # Verify the Toeplitz eigenvalue formula by the determinant of (CD - e I).
    for e in cd_eigs:
        shifted_cd = [
            [float(cd[i][j]) - (e if i == j else 0.0) for j in range(n)]
            for i in range(n)
        ]
        assert abs(_float_determinant(shifted_cd)) < 1e-10
    ill = diag([1, Q(1, 10**4), Q(1, 10**8), Q(1, 10**12)])
    ill_x = vec([1, 1, 1, 1])
    return {
        "id": "MI-11",
        "n": n,
        "poisson": t,
        "poisson_eigenvalues_float": poisson_eigenvalues_float(n),
        "x": x,
        "poisson_b": mat_vec(t, x),
        "shift": shift,
        "shifted": shifted,
        "shifted_b": mat_vec(shifted, x),
        "shifted_eigenvalues_float": shifted_eigenvalues,
        "shifted_negative_eigenvalue_count": sum(
            1 for e in shifted_eigenvalues if e < 0
        ),
        "shifted_inertia": inertia(shifted),
        "peclet": p,
        "convection_diffusion": cd,
        "convection_diffusion_b": mat_vec(cd, x),
        "convection_diffusion_eigenvalues_float": tuple(sorted(cd_eigs)),
        "ill_conditioned_diagonal": ill,
        "ill_conditioned_condition_number": Q(10**12),
        "ill_conditioned_x": ill_x,
        "ill_conditioned_b": mat_vec(ill, ill_x),
        "scale_factors": (1e100, 1e-100),
    }


def _float_determinant(m: list[list[float]]) -> float:
    """Return a floating-point determinant by partial pivoting (for checks)."""
    n = len(m)
    a = [row[:] for row in m]
    det = 1.0
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        if a[pivot][col] == 0.0:
            return 0.0
        if pivot != col:
            a[col], a[pivot] = a[pivot], a[col]
            det = -det
        det *= a[col][col]
        for r in range(col + 1, n):
            f = a[r][col] / a[col][col]
            for c in range(col, n):
                a[r][c] -= f * a[col][c]
    return det


# ---------------------------------------------------------------------------
# Document 04: smooth, least-squares and bound-constrained optimization
# ---------------------------------------------------------------------------


def mi_12() -> dict[str, object]:
    """MI-12: ``f = 1/2 x' diag(1, 10, 100) x - b'x``, ``b = (1, 2, 3)``.

    Derivation: the gradient ``D x - b`` vanishes at ``x_i = b_i / d_i = (1,
    1/5, 3/100)``; ``f* = -b'x*/2 = -(1 + 2/5 + 9/100)/2 = -149/200``; the
    condition number is 100.
    """
    d = vec([1, 10, 100])
    b = vec([1, 2, 3])
    x = tuple(bi / di for bi, di in zip(b, d, strict=True))
    f_star = -dot(b, x) / 2
    assert x == vec([1, Q(1, 5), Q(3, 100)]) and f_star == Q(-149, 200)

    def value(p: Sequence[Fraction]) -> Fraction:
        """Return ``f``."""
        return sum((di * pi * pi for di, pi in zip(d, p, strict=True)), Q(0)) / 2 - dot(
            b, p
        )

    def gradient(p: Sequence[Fraction]) -> Vec:
        """Return ``D p - b``."""
        return tuple(di * pi - bi for di, pi, bi in zip(d, p, b, strict=True))

    assert value(x) == f_star and gradient(x) == vec([0, 0, 0])
    return {
        "id": "MI-12",
        "diagonal": d,
        "b": b,
        "x": x,
        "value": f_star,
        "condition_number": Q(100),
        "function": value,
        "gradient_function": gradient,
    }


def project_box(
    point: Sequence[Fraction], lower: Sequence[Fraction], upper: Sequence[Fraction]
) -> Vec:
    """Return the Euclidean projection on the box (exact)."""
    return tuple(
        min(max(p, lo), hi) for p, lo, hi in zip(point, lower, upper, strict=True)
    )


def mi_13() -> dict[str, object]:
    """MI-13: ``f = 1/2 ||x - (2, -1)||^2`` on ``[0, 1]^2``.

    Derivation: the minimizer is the projection of ``(2, -1)`` on the box,
    ``x = (1, 0)``, with ``g = x - (2, -1) = (-1, 1)``. At an upper bound
    (``x1 = 1``) a minimum needs ``g1 <= 0`` and at a lower bound (``x2 =
    0``) ``g2 >= 0``: both hold. The projected-gradient mapping ``G_t(x) =
    (x - P(x - t g)) / t`` is zero at ``x`` for every ``t > 0``; at ``x =
    (1/2, 1/2)`` with ``g = (-3/2, 3/2)`` and ``t = 1`` it is ``(1/2 - 1,
    1/2 - 0) = (-1/2, 1/2)``. ``f* = 1``.
    """
    target = vec([2, -1])
    lower, upper = vec([0, 0]), vec([1, 1])
    x = project_box(target, lower, upper)
    g = sub(x, target)
    assert x == vec([1, 0]) and g == vec([-1, 1])

    def mapping(point: Sequence[Fraction], t: Fraction) -> Vec:
        """Return the projected-gradient mapping at ``point``."""
        grad = sub(point, target)
        moved = project_box(sub(point, scale(t, grad)), lower, upper)
        return tuple((p - m) / t for p, m in zip(point, moved, strict=True))

    assert all(mapping(x, t) == vec([0, 0]) for t in (Q(1, 8), Q(1), Q(7)))
    interior = vec([Q(1, 2), Q(1, 2)])
    assert mapping(interior, Q(1)) == vec([Q(-1, 2), Q(1, 2)])
    return {
        "id": "MI-13",
        "target": target,
        "lower": lower,
        "upper": upper,
        "x": x,
        "gradient": g,
        "value": norm2_squared(g) / 2,
        "bound_signs": ("upper", "lower"),
        "projected_gradient_mapping": mapping,
        "interior_point": interior,
        "interior_mapping_t1": mapping(interior, Q(1)),
    }


def mi_14() -> dict[str, object]:
    """MI-14: ``f = -x^2/2`` at ``x = 1``, trust radius ``1/2``.

    Derivation: ``g = -1``, ``H = -1``. The model ``m(p) = f + g p + H p^2/2
    = -1/2 - p - p^2/2`` decreases for all ``p > -1``, so on ``|p| <= 1/2``
    the minimizer is the boundary point ``p = +1/2`` (negative curvature: go
    to the boundary along the descent direction). Predicted reduction ``m(0)
    - m(p) = 1/2 + 1/8 = 5/8 = 0.625``. ``f`` is quadratic, so the actual
    reduction ``f(1) - f(3/2) = -1/2 + 9/8 = 5/8`` equals the predicted one
    and ``rho = 1``. Negative curvature is not a convexity certificate.
    """
    x, g, h, radius = Q(1), Q(-1), Q(-1), Q(1, 2)

    def model(p: Fraction) -> Fraction:
        """Return the quadratic model value ``g p + h p^2 / 2``."""
        return g * p + h * p * p / 2

    candidates = [Q(k, 64) for k in range(-32, 33)]
    best = min(candidates, key=model)
    assert best == radius
    predicted = -model(radius)

    def f(point: Fraction) -> Fraction:
        """Return ``-x^2 / 2``."""
        return -point * point / 2

    actual = f(x) - f(x + radius)
    assert predicted == Q(5, 8) and actual == predicted
    return {
        "id": "MI-14",
        "x": x,
        "gradient": g,
        "curvature": h,
        "radius": radius,
        "step": radius,
        "predicted_reduction": predicted,
        "actual_reduction": actual,
        "ratio": actual / predicted,
    }


def mi_15() -> dict[str, object]:
    """MI-15: residual ``r(x) = (x^2 - 4, x - 2)``, ``x0 = 1``.

    Derivation: ``J = (2 x, 1)'``. The exact root is ``x = 2`` (objective
    ``1/2 ||r||^2 = 0``). Gauss-Newton step ``p = -(J'J)^-1 J'r``; from ``x0 =
    1``: ``r = (-3, -1)``, ``J = (2, 1)'``, ``J'J = 5``, ``J'r = -7``, ``p =
    7/5``, ``x1 = 12/5``. The central difference of ``x^2`` is exact for
    every ``h`` (``((x + h)^2 - (x - h)^2)/(2h) = 2 x``), so the analytic
    ``J`` and the central difference agree to rounding.
    """

    def residual(x: Fraction) -> Vec:
        """Return ``r(x)``."""
        return (x * x - 4, x - 2)

    def jacobian(x: Fraction) -> Vec:
        """Return the column ``J(x)``."""
        return (2 * x, Q(1))

    def gauss_newton_step(x: Fraction) -> Fraction:
        """Return the exact Gauss-Newton step."""
        r, j = residual(x), jacobian(x)
        return -dot(j, r) / dot(j, j)

    x0 = Q(1)
    iterates = [x0]
    for _ in range(6):
        iterates.append(iterates[-1] + gauss_newton_step(iterates[-1]))
    assert iterates[1] == Q(12, 5)
    objective = [norm2_squared(residual(x)) / 2 for x in iterates]
    assert all(objective[k + 1] < objective[k] for k in range(6))
    return {
        "id": "MI-15",
        "x0": x0,
        "root": Q(2),
        "objective_at_root": Q(0),
        "residual_at_x0": residual(x0),
        "jacobian_at_x0": jacobian(x0),
        "gauss_newton_step_at_x0": gauss_newton_step(x0),
        "gauss_newton_iterates": tuple(iterates),
        "gauss_newton_objectives": tuple(objective),
        "residual": residual,
        "jacobian": jacobian,
    }


def rosenbrock_value(x: Sequence[Fraction]) -> Fraction:
    """Return the extended Rosenbrock function (pairs of coordinates), exact.

    ``sum_i 100 (x_(2i) - x_(2i-1)^2)^2 + (1 - x_(2i-1))^2`` over the pairs;
    the standard function is the case of two coordinates.
    """
    total = Q(0)
    for k in range(0, len(x), 2):
        total += 100 * (x[k + 1] - x[k] ** 2) ** 2 + (1 - x[k]) ** 2
    return total


def rosenbrock_gradient(x: Sequence[Fraction]) -> Vec:
    """Return the exact gradient of the extended Rosenbrock function."""
    out: list[Fraction] = []
    for k in range(0, len(x), 2):
        out.append(-400 * x[k] * (x[k + 1] - x[k] ** 2) - 2 * (1 - x[k]))
        out.append(200 * (x[k + 1] - x[k] ** 2))
    return tuple(out)


def mi_16() -> dict[str, object]:
    """MI-16: Rosenbrock, extended Rosenbrock, ill-scaled quadratic, rank-deficient LS.

    Derivations. Every term of the Rosenbrock sum is nonnegative and zero
    only at ``x_(2i-1) = 1`` and ``x_(2i) = x_(2i-1)^2 = 1``, so the global
    minimum is the vector of ones with value 0. At the standard start ``(-1.2,
    1)`` the value is ``24.2`` and the gradient is ``(-215.6, -88)``
    (computed here by the exact formula). The ill-scaled quadratic
    ``sum s_i (x_i - 1)^2`` with ``s = (1, 100, 10^4)`` has minimum 0 at the
    ones. The rank-deficient least squares problem is
    ``[[1, 1], [2, 2]] x = (1, 3)``: its rank is 1, the least-squares
    solutions form the line ``x1 + x2 = 7/5`` (normal equations ``5 (x1 + x2)
    = 7``), the minimum-norm one is ``(7/10, 7/10)`` and the residual norm
    squared is ``(1 - 7/5)^2 + (3 - 14/5)^2 = 4/25 + 1/25 = 1/5``.
    A solver must not report full column rank for it.
    """
    start = vec([Q(-6, 5), 1])
    assert rosenbrock_value(start) == Q(121, 5)
    assert rosenbrock_gradient(start) == vec([Q(-1078, 5), -88])
    ones4 = vec([1, 1, 1, 1])
    assert rosenbrock_value(ones4) == 0 and rosenbrock_gradient(ones4) == vec([0] * 4)
    extended_start = vec([Q(-6, 5), 1, Q(-6, 5), 1])
    s = vec([1, 100, 10**4])

    def quadratic(p: Sequence[Fraction]) -> Fraction:
        """Return ``sum s_i (p_i - 1)^2``."""
        return sum((si * (pi - 1) ** 2 for si, pi in zip(s, p, strict=True)), Q(0))

    a = mat([[1, 1], [2, 2]])
    b = vec([1, 3])
    line_point = vec([Q(7, 10), Q(7, 10)])
    residual = sub(b, mat_vec(a, line_point))
    assert norm2_squared(residual) == Q(1, 5)
    return {
        "id": "MI-16",
        "rosenbrock_start": start,
        "rosenbrock_start_value": rosenbrock_value(start),
        "rosenbrock_start_gradient": rosenbrock_gradient(start),
        "rosenbrock_minimizer": vec([1, 1]),
        "rosenbrock_minimum": Q(0),
        "extended_rosenbrock_start": extended_start,
        "extended_rosenbrock_start_value": rosenbrock_value(extended_start),
        "extended_rosenbrock_minimizer": ones4,
        "ill_scaled_weights": s,
        "ill_scaled_minimizer": vec([1, 1, 1]),
        "ill_scaled_function": quadratic,
        "rank_deficient_matrix": a,
        "rank_deficient_b": b,
        "rank_deficient_rank": 1,
        "rank_deficient_minimum_norm": line_point,
        "rank_deficient_residual_norm_squared": norm2_squared(residual),
        "rank_deficient_solution_line_sum": Q(7, 5),
        "rosenbrock_value": rosenbrock_value,
        "rosenbrock_gradient": rosenbrock_gradient,
    }


def mi_17() -> dict[str, object]:
    """MI-17: ``n = 10^5`` diagonal quadratic, operator only.

    Definition: ``f = 1/2 sum d_i x_i^2 - sum b_i x_i`` with ``d_i = 1 + (i
    mod 10)`` and ``b_i = 1`` (``i = 0 .. n - 1``). The minimizer is ``x_i =
    1/d_i`` and ``f* = -1/2 sum 1/d_i``; for ``n`` a multiple of 10 each block
    of ten contributes the harmonic number ``H_10 = 7381/2520``, so ``f* =
    -(n/20) (7381/2520)``. The gradient at ``x = 0`` is ``-1`` in every entry
    with norm ``sqrt n``. The number of stored vectors of a limited-memory
    method with history ``m`` is ``2 m`` of length ``n``, never ``n^2``.
    """
    h10 = sum((Q(1, k) for k in range(1, 11)), Q(0))
    assert h10 == Q(7381, 2520)

    def diagonal_entry(i: int) -> int:
        """Return ``d_i``."""
        return 1 + (i % 10)

    def optimal_value(n: int) -> Fraction:
        """Return ``f*`` exactly for ``n`` a multiple of 10."""
        if n % 10:
            raise ValueError("n must be a multiple of 10")
        return -Q(n, 20) * h10

    small = 20
    direct = -sum((Q(1, diagonal_entry(i)) for i in range(small)), Q(0)) / 2
    assert direct == optimal_value(small)
    return {
        "id": "MI-17",
        "diagonal_entry": diagonal_entry,
        "optimal_value": optimal_value,
        "optimal_entry": lambda i: Q(1, diagonal_entry(i)),
        "initial_gradient_norm_squared": lambda n: Q(n),
        "dense_entries_forbidden": lambda n: n * n,
    }


# ---------------------------------------------------------------------------
# Document 05: KKT and quadratic programming (MI-18 .. MI-22)
# ---------------------------------------------------------------------------


def kkt_matrix(h: Mat, a: Mat) -> Mat:
    """Return the symmetric KKT matrix ``[[H, A'], [A, 0]]`` (exact)."""
    n, m = len(h), len(a)
    at = transpose(a)
    top = tuple(tuple(h[i]) + tuple(at[i]) for i in range(n))
    bottom = tuple(tuple(a[i]) + (Q(0),) * m for i in range(m))
    return top + bottom


def mi_18() -> dict[str, object]:
    """MI-18: equality QP ``H = diag(2, 4)``, ``q = 0``, ``A = (1, 1)``, ``b = 3``.

    Sign convention ``L = f + lambda'(A x - b)``. Derivation: stationarity
    ``H x + q + A'lambda = 0``. Schur complement ``S = A H^-1 A' = 1/2 + 1/4 =
    3/4``; ``S lambda = -b - A H^-1 q = -3`` gives ``lambda = -4``; ``x = -H^-1
    (q + A'lambda) = -(1/2, 1/4)(-4) = (2, 1)``; ``f = (2 * 4 + 4 * 1)/2 =
    6``. The KKT matrix has the inertia ``(n, m, 0) = (2, 1, 0)`` because
    ``H`` is positive definite and the Schur complement ``-S`` is negative
    (Haynsworth inertia additivity, classical, not read; checked here by the
    exact ``L D L'`` pivot signs).
    """
    h = mat([[2, 0], [0, 4]])
    q = vec([0, 0])
    a = mat([[1, 1]])
    b = vec([3])
    h_inv = inverse(h)
    s = mat_mul(mat_mul(a, h_inv), transpose(a))
    rhs_schur = tuple(
        -bi - dot(row, mat_vec(h_inv, q)) for row, bi in zip(a, b, strict=True)
    )
    lam = solve(s, rhs_schur)
    stationarity_rhs = tuple(
        qi + dot(col, lam) for qi, col in zip(q, transpose(a), strict=True)
    )
    x = scale(Q(-1), mat_vec(h_inv, stationarity_rhs))
    assert s == mat([[Q(3, 4)]]) and lam == vec([-4]) and x == vec([2, 1])
    k = kkt_matrix(h, a)
    rhs = tuple(-qi for qi in q) + tuple(b)
    assert solve(k, rhs) == x + lam
    value = dot(x, mat_vec(h, x)) / 2 + dot(q, x)
    assert value == 6
    assert inertia(k) == (2, 1, 0)
    return {
        "id": "MI-18",
        "H": h,
        "q": q,
        "A": a,
        "b": b,
        "schur_complement": s,
        "multiplier": lam,
        "x": x,
        "value": value,
        "kkt_matrix": k,
        "kkt_rhs": rhs,
        "kkt_inertia": inertia(k),
        "stationarity_residual": tuple(
            hx + qi + dot(col, lam)
            for hx, qi, col in zip(mat_vec(h, x), q, transpose(a), strict=True)
        ),
        "equality_residual": sub(mat_vec(a, x), b),
    }


def mi_19() -> dict[str, object]:
    """MI-19: ``min 1/2 ||x - (2, 0)||^2`` subject to ``x1 + x2 <= 1``.

    Derivation: project ``p = (2, 0)`` on the half-space ``a'x <= c`` with
    ``a = (1, 1)``, ``c = 1``: ``x = p - max(0, (a'p - c)/||a||^2) a``; ``(2 -
    1)/2 = 1/2`` so ``x = (3/2, -1/2)`` and ``nu = 1/2``. Stationarity ``x - p
    + nu a = (-1/2 + 1/2, -1/2 + 1/2) = 0``; complementarity ``nu (a'x - c) =
    0``; ``f = (1/4 + 1/4)/2 = 1/4``. With ``c = 3`` the constraint is
    inactive: ``x = (2, 0)``, ``nu = 0``, ``f = 0``.
    """
    p = vec([2, 0])
    a = vec([1, 1])

    def solution(c: Fraction) -> tuple[Vec, Fraction]:
        """Return ``(x, nu)`` for the bound ``c``."""
        nu = max(Q(0), (dot(a, p) - c) / dot(a, a))
        return sub(p, scale(nu, a)), nu

    x, nu = solution(Q(1))
    assert x == vec([Q(3, 2), Q(-1, 2)]) and nu == Q(1, 2)
    assert sub(x, p) == scale(-nu, a) and dot(a, x) == 1
    x_inactive, nu_inactive = solution(Q(3))
    assert x_inactive == p and nu_inactive == 0
    return {
        "id": "MI-19",
        "target": p,
        "a": a,
        "bound": Q(1),
        "x": x,
        "multiplier": nu,
        "value": norm2_squared(sub(x, p)) / 2,
        "inactive_bound": Q(3),
        "inactive_x": x_inactive,
        "inactive_multiplier": nu_inactive,
        "inactive_value": Q(0),
    }


def mi_20() -> dict[str, object]:
    """MI-20: inconsistent and redundant equality constraints.

    Inconsistent: ``x = 1`` and ``x = 2``, i.e. ``A = [[1], [1]]``, ``b = (1,
    2)``. Farkas-type certificate for the equalities: ``y`` with ``A'y = 0``
    and ``b'y != 0``; ``y = (1, -1)`` gives ``A'y = 1 - 1 = 0`` and ``b'y =
    1 - 2 = -1``, so no ``x`` can satisfy ``A x = b`` (it would give ``0 =
    y'A x = y'b = -1``). Redundant: ``x = 1`` and ``2 x = 2``, ``A = [[1],
    [2]]``, ``b = (1, 2)``, consistent with the single solution ``x = 1``;
    for ``f = x^2/2`` stationarity is ``x + lambda_1 + 2 lambda_2 = 0``, i.e.
    ``lambda_1 + 2 lambda_2 = -1``: a one-parameter family, the minimum-norm
    multiplier ``-(1, 2)/5``. The constraint Jacobian has rank 1 < 2 rows.
    """
    a_bad = mat([[1], [1]])
    b_bad = vec([1, 2])
    y = vec([1, -1])
    assert mat_vec(transpose(a_bad), y) == vec([0]) and dot(b_bad, y) == -1
    a_red = mat([[1], [2]])
    b_red = vec([1, 2])
    x = vec([1])
    assert mat_vec(a_red, x) == b_red
    min_norm_multiplier = scale(Q(-1, 5), vec([1, 2]))
    assert dot(vec([1, 2]), min_norm_multiplier) == -1
    family = [(Q(-1) - 2 * t, t) for t in (Q(0), Q(1), Q(-3, 2))]
    assert all(l1 + 2 * l2 == -1 for l1, l2 in family)
    return {
        "id": "MI-20",
        "inconsistent_matrix": a_bad,
        "inconsistent_b": b_bad,
        "certificate": y,
        "certificate_residual": mat_vec(transpose(a_bad), y),
        "certificate_rhs": dot(b_bad, y),
        "redundant_matrix": a_red,
        "redundant_b": b_red,
        "redundant_solution": x,
        "redundant_rank": 1,
        "redundant_multiplier_sum_condition": Q(-1),
        "redundant_multiplier_examples": tuple(family),
        "redundant_minimum_norm_multiplier": min_norm_multiplier,
    }


def mi_21() -> dict[str, object]:
    """MI-21: indefinite ``H = diag(-1, 2)`` with the constraint ``x1 = 0``.

    Data: ``q = (1, -2)``, ``A = [[1, 0]]``, ``b = 0``. The null space of
    ``A`` is spanned by ``Z = (0, 1)`` and ``Z'HZ = 2 > 0``: the reduced
    Hessian is positive definite, so the equality-constrained minimum
    exists. Derivation: ``x = (0, x2)``, ``2 x2 - 2 = 0``, ``x2 = 1``;
    stationarity in ``x1``: ``-x1 + q1 + lambda = 0`` so ``lambda = -1``;
    ``f = 2/2 - 2 = -1``. Without the constraint ``e1'He1 = -1 < 0``: ``f``
    is unbounded below along ``e1``. The KKT matrix has inertia ``(n, m, 0)
    = (2, 1, 0)`` (inertia of the reduced Hessian plus ``(m, m, 0)``,
    classical, not read; checked by the exact pivot signs) although ``H``
    itself has a negative eigenvalue, so conjugate gradients cannot be used
    on the whole matrix: ``e3'K e3 = 0`` and ``e1'K e1 = -1``.
    """
    h = mat([[-1, 0], [0, 2]])
    q = vec([1, -2])
    a = mat([[1, 0]])
    b = vec([0])
    k = kkt_matrix(h, a)
    rhs = tuple(-qi for qi in q) + tuple(b)
    sol = solve(k, rhs)
    assert sol == vec([0, 1, -1])
    x, lam = sol[:2], sol[2:]
    value = dot(x, mat_vec(h, x)) / 2 + dot(q, x)
    assert value == -1
    z = vec([0, 1])
    reduced = dot(z, mat_vec(h, z))
    assert reduced == 2
    assert inertia(k) == (2, 1, 0) and inertia(h) == (1, 1, 0)
    e1 = vec([1, 0, 0])
    e3 = vec([0, 0, 1])
    curvature_e1 = dot(e1, mat_vec(k, e1))
    curvature_e3 = dot(e3, mat_vec(k, e3))
    assert curvature_e1 == -1 and curvature_e3 == 0
    cg_run = cg_exact(k, rhs)
    return {
        "id": "MI-21",
        "H": h,
        "q": q,
        "A": a,
        "b": b,
        "x": x,
        "multiplier": lam,
        "value": value,
        "null_space_basis": z,
        "reduced_hessian": reduced,
        "unconstrained_negative_direction": vec([1, 0]),
        "unconstrained_curvature": dot(vec([1, 0]), mat_vec(h, vec([1, 0]))),
        "kkt_matrix": k,
        "kkt_rhs": rhs,
        "kkt_inertia": inertia(k),
        "h_inertia": inertia(h),
        "kkt_curvature_e1": curvature_e1,
        "kkt_curvature_e3": curvature_e3,
        "cg_on_kkt": cg_run,
    }


def saddle_system(blocks: int) -> dict[str, object]:
    """Build the manufactured saddle system of MI-22 with ``2 * blocks`` unknowns.

    ``H = tridiag(-1, 3, -1)`` (SPD, strictly diagonally dominant), ``A`` has
    rows ``e_(2j) - e_(2j+1)`` (``blocks`` rows, full row rank), ``x_i = (i
    mod 5) - 2`` and ``lambda_j = j mod 3 - 1`` are chosen and the right-hand
    side ``[H x + A'lambda; A x]`` is built from them exactly.
    """
    n = 2 * blocks
    h = tridiagonal(n, -1, 3, -1)
    rows = []
    for j in range(blocks):
        row = [Q(0)] * n
        row[2 * j] = Q(1)
        row[2 * j + 1] = Q(-1)
        rows.append(tuple(row))
    a = tuple(rows)
    x = vec([(i % 5) - 2 for i in range(n)])
    lam = vec([(j % 3) - 1 for j in range(blocks)])
    top = tuple(
        hx + al
        for hx, al in zip(mat_vec(h, x), mat_vec(transpose(a), lam), strict=True)
    )
    bottom = mat_vec(a, x)
    return {"H": h, "A": a, "x": x, "lambda": lam, "rhs": top + bottom}


def mi_22() -> dict[str, object]:
    """MI-22: manufactured sparse saddle system, block-diagonal preconditioning.

    Construction in ``saddle_system``: choose ``(x, lambda)`` and build the
    right-hand side, so the solution is known without a solve. Derived here:
    with the block-diagonal preconditioner ``P = diag(H, S)``, ``S = A H^-1
    A'``, the eigenvalues ``mu`` of ``P^-1 K`` satisfy either ``mu = 1`` (when
    ``A'y = 0``, ``y = 0``) or ``mu^2 - mu - 1 = 0`` (substitute ``x =
    H^-1 A' y / (mu - 1)`` into ``A x = mu S y``), i.e. ``mu in {1, (1 +-
    sqrt 5)/2}``. The small system of three blocks is solved exactly and its
    spectrum of ``P^-1 K`` is checked to lie in that set through the
    characteristic polynomial (a float determinant at each value).
    """
    small = saddle_system(3)
    h, a, x, lam, rhs = (
        small["H"],
        small["A"],
        small["x"],
        small["lambda"],
        small["rhs"],
    )
    k = kkt_matrix(h, a)  # type: ignore[arg-type]
    exact = solve(k, rhs)  # type: ignore[arg-type]
    assert exact == tuple(x) + tuple(lam)  # type: ignore[arg-type]
    n_x, m_x = len(h), len(a)  # type: ignore[arg-type]
    assert inertia(k) == (n_x, m_x, 0)
    s = mat_mul(mat_mul(a, inverse(h)), transpose(a))  # type: ignore[arg-type]
    precond = tuple(
        tuple(h[i]) + (Q(0),) * m_x
        for i in range(n_x)  # type: ignore[index]
    ) + tuple((Q(0),) * n_x + tuple(s[i]) for i in range(m_x))
    pk = mat_mul(inverse(precond), k)
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    candidate = (1.0, phi, 1.0 - phi)
    size = n_x + m_x
    for mu in candidate:
        shifted = [
            [float(pk[i][j]) - (mu if i == j else 0.0) for j in range(size)]
            for i in range(size)
        ]
        assert abs(_float_determinant(shifted)) < 1e-9
    return {
        "id": "MI-22",
        "builder": saddle_system,
        "H": h,
        "A": a,
        "x": x,
        "lambda": lam,
        "rhs": rhs,
        "kkt_inertia": inertia(k),
        "schur_complement": s,
        "preconditioned_eigenvalue_candidates_float": candidate,
        "residual_scale_note": "residual of the unscaled system",
    }


# ---------------------------------------------------------------------------
# Document 06: constrained nonlinear programs (MI-23 .. MI-30)
# ---------------------------------------------------------------------------


def mi_23() -> dict[str, object]:
    """MI-23: ``min (x - 2)^2`` subject to ``x <= 1``.

    Derivation: the unconstrained minimizer 2 is infeasible, so the bound is
    active, ``x = 1``; stationarity ``2 (x - 2) + nu = 0`` gives ``nu =
    2 > 0``; ``f = 1``.
    """
    x = Q(1)
    nu = -2 * (x - 2)
    assert nu == 2
    return {"id": "MI-23", "x": x, "multiplier": nu, "value": (x - 2) ** 2}


def mi_24() -> dict[str, object]:
    """MI-24: ``min x^2 + y^2`` subject to ``x + y = 1``, ``L = f + lambda c``.

    Derivation: ``2 x + lambda = 0`` and ``2 y + lambda = 0`` give ``x = y``;
    ``x + y = 1`` gives ``(1/2, 1/2)``, ``lambda = -1``, ``f = 1/2``.
    """
    x = (Q(1, 2), Q(1, 2))
    lam = -2 * x[0]
    assert lam == -1 and sum(x) == 1
    return {"id": "MI-24", "x": x, "multiplier": lam, "value": x[0] ** 2 + x[1] ** 2}


def mi_25() -> dict[str, object]:
    """MI-25: ``min (x - 2)^2 + y^2`` on ``x^2 + y^2 <= 1``.

    Derivation (``g = x^2 + y^2 - 1``, ``L = f + nu g``): the closest point
    of the disc to ``(2, 0)`` is ``(1, 0)``; ``2 (x - 2) + 2 nu x = 0`` at
    ``x = 1`` gives ``nu = 1``; the Hessian of the Lagrangian is ``2 I +
    nu 2 I = 2 I + 2 nu I = 4 I``; ``f = 1``.
    """
    x = (Q(1), Q(0))
    nu = Q(1)
    grad_f = (2 * (x[0] - 2), 2 * x[1])
    grad_g = (2 * x[0], 2 * x[1])
    assert all(gf + nu * gg == 0 for gf, gg in zip(grad_f, grad_g, strict=True))
    hessian = mat([[2 + 2 * nu, 0], [0, 2 + 2 * nu]])
    assert hessian == mat([[4, 0], [0, 4]])
    return {
        "id": "MI-25",
        "x": x,
        "multiplier": nu,
        "value": (x[0] - 2) ** 2 + x[1] ** 2,
        "lagrangian_hessian": hessian,
        "lagrangian_hessian_formula": "2 I + 2 nu I",
    }


def mi_26() -> dict[str, object]:
    """MI-26: ``min x^2`` subject to ``x^2 = 1``.

    Derivation: the feasible set is ``{-1, 1}``; ``f = 1`` at both. With ``L =
    x^2 + lambda (x^2 - 1)``: ``2 x (1 + lambda) = 0`` gives ``lambda =
    -1``. The tangent space of the feasible set at either point is ``{0}``,
    so the second-order condition is vacuous there; both points are local
    minimizers of equal value, and no uniqueness may be asserted.
    """
    roots = (Q(-1), Q(1))
    assert all(r * r == 1 for r in roots)
    return {
        "id": "MI-26",
        "local_solutions": roots,
        "multiplier": Q(-1),
        "value": Q(1),
        "jacobian_at_solutions": tuple(2 * r for r in roots),
    }


def mi_27() -> dict[str, object]:
    """MI-27: ``min x^2`` subject to ``x >= 1`` and ``x <= 0``.

    Write the constraints as ``A x <= d`` with ``A = [[-1], [1]]`` and ``d =
    (-1, 0)``. Certificate of infeasibility (Farkas, classical, not read; the
    check below is the one-line derivation): ``y = (1, 1) >= 0`` with ``A'y =
    -1 + 1 = 0`` and ``d'y = -1 < 0``. If a feasible ``x`` existed then ``0 =
    y'A x <= y'd = -1``, a contradiction.
    """
    a = mat([[-1], [1]])
    d = vec([-1, 0])
    y = vec([1, 1])
    assert mat_vec(transpose(a), y) == vec([0]) and dot(d, y) == -1
    assert all(t >= 0 for t in y)
    return {
        "id": "MI-27",
        "A": a,
        "d": d,
        "certificate": y,
        "certificate_residual": mat_vec(transpose(a), y),
        "certificate_rhs": dot(d, y),
    }


def mi_28() -> dict[str, object]:
    """MI-28: ``min x^2`` subject to ``x^2 = 0``.

    Derivation: the feasible set is ``{0}``; at ``x = 0`` the constraint
    gradient ``2 x = 0`` vanishes, so the Jacobian is rank deficient (LICQ
    fails) and ``grad f + lambda grad c = 0`` holds for every ``lambda``:
    the multiplier is not unique and a derivative of the solution built from
    the KKT matrix ``[[2 + 2 lambda, 0], [0, 0]]`` is singular.
    """
    return {
        "id": "MI-28",
        "x": Q(0),
        "value": Q(0),
        "jacobian": Q(0),
        "stationarity_for_any_multiplier": all(
            2 * Q(0) + lam * 2 * Q(0) == 0 for lam in (Q(-3), Q(0), Q(7, 2))
        ),
        "kkt_matrix_at_lambda": lambda lam: mat([[2 + 2 * lam, 0], [0, 0]]),
        "jacobian_rank": 0,
    }


def mi_29() -> dict[str, object]:
    """MI-29: ``min -log x`` on ``0 < x <= 2``.

    Derivation: ``f' = -1/x < 0``, so ``f`` decreases to the bound ``x = 2``;
    ``L = -log x + nu (x - 2)``: ``-1/x + nu = 0`` gives ``nu = 1/2``; ``f =
    -log 2`` (a float, from 60 digits). A trial ``x <= 0`` is outside the
    domain.
    """
    with localcontext() as ctx:
        ctx.prec = _PRECISION
        value = -Decimal(2).ln()
    return {
        "id": "MI-29",
        "x": Q(2),
        "multiplier": Q(1, 2),
        "value_float": to_float(value),
        "domain": "x > 0",
    }


def mi_30() -> dict[str, object]:
    """MI-30: redundant constraints, a weakly active bound, tiny scaled rows.

    Problem: ``min 1/2 x1^2 + 1/2 (x2 - 1)^2`` subject to ``x1 + x2 = 1``,
    ``(1e-6)(x1 + x2) = 1e-6`` (the same constraint scaled by ``1e-6``) and
    ``x1 >= 0``. The solution is ``x = (0, 1)`` with value 0. The bound is
    active with multiplier ``nu = 0`` (weakly active: constraint active, zero
    multiplier). Stationarity with ``g = -x1 <= 0``: ``(x1, x2 - 1) +
    (lambda_1 + 1e-6 lambda_2)(1, 1) + nu (-1, 0) = 0`` gives ``lambda_1 +
    1e-6 lambda_2 = 0`` and ``nu = 0``: a one-parameter family of
    multipliers; the Jacobian of the two equalities has rank 1 < 2.
    """
    eps = Q(1, 10**6)
    jac_eq = mat([[1, 1], [eps, eps]])
    x = vec([0, 1])
    assert mat_vec(jac_eq, x) == vec([1, eps])
    family = [(-eps * t, t) for t in (Q(0), Q(1), Q(-5))]
    stationarity = [
        (x[0] + (l1 + eps * l2) - 0, x[1] - 1 + (l1 + eps * l2)) for l1, l2 in family
    ]
    assert all(s == (0, 0) for s in stationarity)
    return {
        "id": "MI-30",
        "x": x,
        "value": Q(0),
        "equality_jacobian": jac_eq,
        "equality_rank": 1,
        "bound_multiplier": Q(0),
        "bound_value": x[0],
        "multiplier_family": tuple(family),
        "row_scale": eps,
    }


# ---------------------------------------------------------------------------
# Document 07: implicit differentiation of optimization solutions (MI-31 .. MI-36)
# ---------------------------------------------------------------------------


def mi_31() -> dict[str, object]:
    """MI-31: ridge ``min 1/2 (x - theta)^2 + lambda x^2 / 2``.

    Derivation: ``(x - theta) + lambda x = 0`` gives ``x* = theta/(1 +
    lambda)``; ``dx/dtheta = 1/(1 + lambda)``, ``dx/dlambda = -theta/(1 +
    lambda)^2``. Outer ``Q = (x - y)^2 / 2``: ``dQ/dtheta = (x - y)
    dx/dtheta``, ``dQ/dlambda = (x - y) dx/dlambda``. Values at ``theta =
    2``, ``lambda = 1/2``, ``y = 1``: ``x* = 4/3``, ``dx/dtheta = 2/3``,
    ``dx/dlambda = -8/9``, ``Q = 1/18``, ``dQ/dtheta = 2/9``, ``dQ/dlambda =
    -8/27``. If ``y`` depends explicitly on ``theta`` the chain rule adds
    ``-(x - y) dy/dtheta``.
    """
    theta, lam, y = Q(2), Q(1, 2), Q(1)
    x = theta / (1 + lam)
    dx_dtheta = 1 / (1 + lam)
    dx_dlambda = -theta / (1 + lam) ** 2
    outer = (x - y) ** 2 / 2
    assert (x, dx_dtheta, dx_dlambda) == (Q(4, 3), Q(2, 3), Q(-8, 9))
    assert outer == Q(1, 18)
    return {
        "id": "MI-31",
        "theta": theta,
        "lambda": lam,
        "y": y,
        "x": x,
        "dx_dtheta": dx_dtheta,
        "dx_dlambda": dx_dlambda,
        "outer_value": outer,
        "outer_gradient": ((x - y) * dx_dtheta, (x - y) * dx_dlambda),
        "solution": lambda t, lam_: t / (1 + lam_),
    }


def mi_32() -> dict[str, object]:
    """MI-32: ``min (x1^2 + x2^2)/2`` subject to ``x1 + x2 = theta``.

    Derivation (``L = f + lambda (x1 + x2 - theta)``): ``x_i + lambda = 0``,
    so ``x = (theta/2, theta/2)``, ``lambda = -theta/2``. Differentiating the
    KKT residual ``R = (x1 + lambda, x2 + lambda, x1 + x2 - theta)``: ``K dz =
    -R_theta dtheta`` with ``K = [[1, 0, 1], [0, 1, 1], [1, 1, 0]]`` and
    ``R_theta = (0, 0, -1)``, solution ``dz/dtheta = (1/2, 1/2, -1/2)``,
    and ``dx1 + dx2 = 1``.
    """
    k = mat([[1, 0, 1], [0, 1, 1], [1, 1, 0]])
    r_theta = vec([0, 0, -1])
    dz = solve(k, scale(Q(-1), r_theta))
    assert dz == vec([Q(1, 2), Q(1, 2), Q(-1, 2)]) and dz[0] + dz[1] == 1
    theta = Q(3)
    return {
        "id": "MI-32",
        "kkt_matrix": k,
        "residual_theta": r_theta,
        "dz_dtheta": dz,
        "theta": theta,
        "x": (theta / 2, theta / 2),
        "multiplier": -theta / 2,
    }


def mi_33() -> dict[str, object]:
    """MI-33: ``min (x - theta)^2 / 2`` subject to ``x >= 0``.

    Derivation (``g = -x <= 0``, ``L = f + nu g``): ``x* = max(theta, 0)``.
    For ``theta > 0`` the bound is inactive, ``dx/dtheta = 1``, ``nu = 0``.
    For ``theta < 0`` it is active, ``x = 0`` (``dx/dtheta = 0``) and ``nu =
    x - theta = -theta`` (``d nu/d theta = -1``). At ``theta = 0`` the bound
    is weakly active (``nu = 0``, ``g = 0``): the left and right derivatives
    differ (0 and 1), so the classical derivative does not exist.
    """

    def solution(theta: Fraction) -> tuple[Fraction, Fraction]:
        """Return ``(x*, nu)``."""
        x = max(theta, Q(0))
        return x, x - theta

    assert solution(Q(2)) == (2, 0) and solution(Q(-3)) == (0, 3)
    return {
        "id": "MI-33",
        "solution": solution,
        "derivative_positive_theta": Q(1),
        "derivative_negative_theta": Q(0),
        "multiplier_derivative_negative_theta": Q(-1),
        "left_derivative_at_zero": Q(0),
        "right_derivative_at_zero": Q(1),
        "classical_derivative_at_zero_exists": False,
    }


def mi_34() -> dict[str, object]:
    """MI-34: ``min (x - theta)^4``; singular inner Hessian.

    Derivation: the minimizer is ``x* = theta`` for every ``theta``, a smooth
    map with ``dx/dtheta = 1``, but ``f'' = 12 (x - theta)^2 = 0`` at the
    solution, so the implicit system ``f'' dx = -f_(x theta) dtheta`` is
    ``0 * dx = 0``: the certificate cannot certify the derivative (singular),
    which must be reported as unsupported or singular, not as an
    impossibility of the derivative.
    """
    return {
        "id": "MI-34",
        "solution": lambda theta: theta,
        "true_derivative": Q(1),
        "hessian_at_solution": Q(0),
        "mixed_derivative_at_solution": Q(0),
        "implicit_system_is_singular": True,
    }


def mi_35() -> dict[str, object]:
    """MI-35: ``min ||x - (theta, 0)||^2 / 2`` subject to ``||x||^2 <= 1``.

    Derivation (``g = ||x||^2 - 1``, ``L = f + nu g``): for ``theta > 1`` the
    solution is ``x = (1, 0)`` and ``(x1 - theta) + 2 nu x1 = 0`` gives ``nu =
    (theta - 1)/2``; so ``dx/dtheta = 0`` and ``d nu/d theta = 1/2``. For
    ``theta < 1`` the constraint is inactive: ``x = (theta, 0)``, ``nu = 0``
    and ``dx/dtheta = (1, 0)``. At ``theta = 1`` ``nu = 0`` and ``g = 0``:
    the derivative has different one-sided values.
    """

    def solution(theta: Fraction) -> tuple[Vec, Fraction]:
        """Return ``(x, nu)``."""
        if theta > 1:
            return (Q(1), Q(0)), (theta - 1) / 2
        return (theta, Q(0)), Q(0)

    x, nu = solution(Q(3, 2))
    assert x == (1, 0) and nu == Q(1, 4)
    return {
        "id": "MI-35",
        "solution": solution,
        "theta_active": Q(3, 2),
        "x_active": x,
        "multiplier_active": nu,
        "dx_dtheta_active": vec([0, 0]),
        "dmultiplier_dtheta_active": Q(1, 2),
        "dx_dtheta_inactive": vec([1, 0]),
        "switch_theta": Q(1),
    }


def mi_36() -> dict[str, object]:
    """MI-36: nonsymmetric residual ``R(z, theta) = A(theta) z - b``.

    Data: ``A(theta) = [[2, theta], [1, 3]]``, ``b = (1, 2)``. Derivation: ``det
    A = 6 - theta`` and ``z = A^-1 b = (3 - 2 theta, 3)/(6 - theta)``. Tangent:
    ``dz/dtheta = -A^-1 A_theta z`` with ``A_theta = [[0, 1], [0, 0]]``; the
    closed form from differentiating ``z`` is ``dz/dtheta = (-9, 3)/(6 -
    theta)^2``. Adjoint for a goal ``w'z`` with ``w = (1, 1)``: solve ``A' a =
    w`` and the gradient is ``-a'A_theta z``; it equals ``w'dz/dtheta``.
    Values at ``theta = 2`` (where ``A`` is not symmetric, so the transpose
    matters): ``z = (-1/4, 3/4)``, ``dz/dtheta = (-9/16, 3/16)``, goal
    derivative ``-3/8``. Using ``A`` instead of ``A'`` in the adjoint solve
    gives a different number (returned as the wrong-transpose value).
    """
    theta = Q(2)
    b = vec([1, 2])
    w = vec([1, 1])

    def matrix(t: Fraction) -> Mat:
        """Return ``A(theta)``."""
        return mat([[2, t], [1, 3]])

    a = matrix(theta)
    z = solve(a, b)
    a_theta = mat([[0, 1], [0, 0]])
    dz = solve(a, scale(Q(-1), mat_vec(a_theta, z)))
    assert z == vec([Q(-1, 4), Q(3, 4)]) and dz == vec([Q(-9, 16), Q(3, 16)])
    adjoint = solve(transpose(a), w)
    gradient = -dot(adjoint, mat_vec(a_theta, z))
    assert gradient == dot(w, dz) == Q(-3, 8)
    wrong_adjoint = solve(a, w)
    wrong_gradient = -dot(wrong_adjoint, mat_vec(a_theta, z))
    assert wrong_gradient != gradient
    return {
        "id": "MI-36",
        "theta": theta,
        "matrix": a,
        "matrix_derivative": a_theta,
        "b": b,
        "goal_weights": w,
        "z": z,
        "dz_dtheta": dz,
        "adjoint": adjoint,
        "goal_derivative": gradient,
        "wrong_transpose_adjoint": wrong_adjoint,
        "wrong_transpose_goal_derivative": wrong_gradient,
        "matrix_function": matrix,
    }


# ---------------------------------------------------------------------------
# Document 08: PDE/ODE-constrained problems and posterior (MI-37 .. MI-41)
# ---------------------------------------------------------------------------


def mi_37() -> dict[str, object]:
    """MI-37: 1D Poisson control, ``-u'' = m sin(pi x)``, ``u(0) = u(1) = 0``.

    Continuous derivation: ``u = m sin(pi x)/pi^2``. With ``u_d = beta sin(pi
    x)``, ``J = 1/2 int (u - u_d)^2 dx + alpha m^2/2 = (m/pi^2 - beta)^2/4 +
    alpha m^2 / 2`` (``int sin^2 = 1/2``), ``dJ/dm = (m/pi^2 - beta)/(2 pi^2)
    + alpha m`` and ``m* = beta pi^2/(1 + 2 alpha pi^4)``. Discrete version on
    the ``n`` interior nodes ``x_i = i h``, ``h = 1/(n + 1)``, with the
    central second difference: ``v_i = sin(pi x_i)`` is an eigenvector of the
    difference operator with eigenvalue ``lam_h = (2 - 2 cos(pi h))/h^2 = 4
    sin^2(pi h / 2)/h^2`` (sum-to-product identity), so ``u_i = m v_i /
    lam_h`` and, with the quadrature weight ``h`` and ``h sum v_i^2 = 1/2``
    (exact for the sine on this grid), ``J_h(m) = (m/lam_h - beta)^2/4 +
    alpha m^2/2``, ``m*_h = beta lam_h/(1 + 2 alpha lam_h^2)``. ``lam_h ->
    pi^2`` at second order, ``lam_h = pi^2 - pi^4 h^2/12 + O(h^4)``.
    """
    alpha, beta = 0.01, 1.0

    def lam_h(n: int) -> float:
        """Return the discrete eigenvalue ``4 sin^2(pi h/2)/h^2``."""
        h = 1.0 / (n + 1)
        return 4.0 * math.sin(math.pi * h / 2.0) ** 2 / (h * h)

    def j_cont(m: float) -> float:
        """Return the continuous objective."""
        return (m / math.pi**2 - beta) ** 2 / 4.0 + alpha * m * m / 2.0

    def grad_cont(m: float) -> float:
        """Return the continuous gradient."""
        return (m / math.pi**2 - beta) / (2.0 * math.pi**2) + alpha * m

    def j_disc(m: float, n: int) -> float:
        """Return the discrete objective ``J_h``."""
        lam = lam_h(n)
        return (m / lam - beta) ** 2 / 4.0 + alpha * m * m / 2.0

    def grad_disc(m: float, n: int) -> float:
        """Return the discrete gradient."""
        lam = lam_h(n)
        return (m / lam - beta) / (2.0 * lam) + alpha * m

    def m_star_disc(n: int) -> float:
        """Return the discrete optimum ``beta lam_h/(1 + 2 alpha lam_h^2)``."""
        lam = lam_h(n)
        return beta * lam / (1.0 + 2.0 * alpha * lam * lam)

    m_star = beta * math.pi**2 / (1.0 + 2.0 * alpha * math.pi**4)
    assert abs(grad_cont(m_star)) < 1e-14
    for n in (31, 63):
        h = 1.0 / (n + 1)
        # The eigenvector claim, checked on the stencil residual.
        v = [math.sin(math.pi * i * h) for i in range(0, n + 2)]
        worst = max(
            abs((-v[i - 1] + 2 * v[i] - v[i + 1]) / (h * h) - lam_h(n) * v[i])
            for i in range(1, n + 1)
        )
        assert worst < 1e-8
        assert abs(h * sum(t * t for t in v[1 : n + 1]) - 0.5) < 1e-14
        assert abs(grad_disc(m_star_disc(n), n)) < 1e-12
    return {
        "id": "MI-37",
        "alpha": alpha,
        "beta": beta,
        "mesh_sizes": (31, 63, 127, 255),
        "optimum_float": m_star,
        "continuous_objective": j_cont,
        "continuous_gradient": grad_cont,
        "discrete_eigenvalue": lam_h,
        "discrete_objective": j_disc,
        "discrete_gradient": grad_disc,
        "discrete_optimum": m_star_disc,
        "expected_order": 2,
    }


def mi_38() -> dict[str, object]:
    """MI-38: distributed thermal inverse problem on three nodes, all exact.

    ``A = tridiag(-1, 2, -1)`` (size 3), ``B = I``, state ``u = A^-1 m``,
    observations ``y = C u`` at nodes 1 and 3 (``C = [[1, 0, 0], [0, 0, 1]]``),
    noise covariance ``Gamma_e = I/4`` and prior ``m ~ N(0, I)``. With ``G =
    C A^-1``: the posterior precision is ``H = G' Gamma_e^-1 G + I``, the
    MAP is ``H^-1 G' Gamma_e^-1 y`` and the posterior covariance ``H^-1``;
    a goal ``c'm`` with ``c = (1, 1, 1)`` has variance ``c' H^-1 c``. The data
    are the exact observations of ``m_true = (1, 0, 2)`` plus the fixed
    perturbation ``(1/10, -1/10)`` (synthetic). The observation matrix of the
    two sensors leaves one direction of ``m`` unobserved by the data, which
    the prior alone stabilizes: the data-only normal matrix is singular
    (rank 2 of 3) while ``H`` is not.
    """
    a = poisson_matrix(3)
    a_inv = inverse(a)
    c = mat([[1, 0, 0], [0, 0, 1]])
    g = mat_mul(c, a_inv)
    m_true = vec([1, 0, 2])
    y = tuple(
        t + dy
        for t, dy in zip(mat_vec(g, m_true), vec([Q(1, 10), Q(-1, 10)]), strict=True)
    )
    noise_precision = Q(4)
    gt = transpose(g)
    data_normal = tuple(
        tuple(noise_precision * v for v in row) for row in mat_mul(gt, g)
    )
    h = tuple(
        tuple(data_normal[i][j] + (1 if i == j else 0) for j in range(3))
        for i in range(3)
    )
    rhs = tuple(noise_precision * v for v in mat_vec(gt, y))
    m_map = solve(h, rhs)
    cov = inverse(h)
    goal = vec([1, 1, 1])
    goal_variance = dot(goal, mat_vec(cov, goal))
    assert determinant(data_normal) == 0 and determinant(h) != 0
    assert mat_vec(h, m_map) == rhs
    return {
        "id": "MI-38",
        "A": a,
        "G": g,
        "m_true": m_true,
        "data": y,
        "noise_precision": noise_precision,
        "posterior_precision": h,
        "posterior_covariance": cov,
        "map": m_map,
        "goal": goal,
        "goal_mean": dot(goal, m_map),
        "goal_variance": goal_variance,
        "data_only_normal_matrix_determinant": determinant(data_normal),
        "state_of_map": mat_vec(a_inv, m_map),
    }


def mi_39() -> dict[str, object]:
    """MI-39: static bar with an end load, compliance and its gradient.

    Continuous: ``u(L) = F L/(E A)``, ``Q = F u(L) = F^2 L/(E A)``, ``dQ/dA =
    -F^2 L/(E A^2)``. Discrete: ``n`` elements of length ``h`` with element
    stiffness ``k_e = E A_e/h`` assembled from ``k_e [[1, -1], [-1, 1]]``, the
    first node eliminated (fixed end); the load ``F`` at the last node gives
    the nodal displacements ``u_i = F sum_(e < i) 1/k_e`` (each element
    carries the force ``F``), so the tip displacement is ``F sum_e h/(E A_e)``
    (exact for one-dimensional elements), ``Q = F^2 sum_e h/(E A_e)`` and
    ``dQ/dA_e = -F^2 h/(E A_e^2)``. Free-free, the assembled matrix is
    singular with the rigid mode ``(1, ..., 1)``.
    """
    n_elements = 4
    youngs, force, length = Q(2), Q(3), Q(1)
    h = length / n_elements
    areas = vec([1, 2, Q(1, 2), 4])
    k_e = [youngs * ae / h for ae in areas]
    free_free = bar_element_matrix(n_elements, k_e)
    rigid = vec([1] * (n_elements + 1))
    assert mat_vec(free_free, rigid) == vec([0] * (n_elements + 1))
    assert determinant(free_free) == 0
    constrained = tuple(tuple(row[1:]) for row in free_free[1:])
    load = vec([0] * (n_elements - 1) + [force])
    u = solve(constrained, load)
    expected_u = []
    acc = Q(0)
    for ke in k_e:
        acc += force / ke
        expected_u.append(acc)
    assert u == tuple(expected_u)
    compliance = dot(load, u)
    closed = force**2 * sum((h / (youngs * ae) for ae in areas), Q(0))
    assert compliance == closed
    gradient = tuple(-(force**2) * h / (youngs * ae**2) for ae in areas)
    # Central difference of the closed form is exact up to the h^2 term of
    # 1/A, so check the gradient by a symmetric difference with a tiny step.
    d = Q(1, 10**6)

    def compliance_of(ar: Sequence[Fraction]) -> Fraction:
        """Return ``F^2 sum h/(E A_e)`` for the areas ``ar``."""
        return force**2 * sum((h / (youngs * a) for a in ar), Q(0))

    for e in range(n_elements):
        up = list(areas)
        dn = list(areas)
        up[e] += d
        dn[e] -= d
        approx = (compliance_of(up) - compliance_of(dn)) / (2 * d)
        assert abs(approx - gradient[e]) < Q(1, 10**9)
    uniform = (force**2) * length / (youngs * Q(1))
    return {
        "id": "MI-39",
        "E": youngs,
        "F": force,
        "L": length,
        "areas": areas,
        "element_stiffness": tuple(k_e),
        "free_free_stiffness": free_free,
        "rigid_mode": rigid,
        "constrained_stiffness": constrained,
        "load": load,
        "displacements": u,
        "compliance": compliance,
        "compliance_gradient": gradient,
        "uniform_area_one_compliance": uniform,
        "continuous_tip_displacement": lambda area: force * length / (youngs * area),
        "continuous_compliance_derivative": lambda area: (
            -(force**2) * length / (youngs * area**2)
        ),
    }


def rk4_decay_factor(w: Fraction) -> Fraction:
    """Return the RK4 amplification ``1 + w + w^2/2 + w^3/6 + w^4/24`` exactly."""
    return 1 + w + w**2 / 2 + w**3 / 6 + w**4 / 24


def mi_40() -> dict[str, object]:
    """MI-40: ODE parameter identification, ``x' = -a x``, fixed-step RK4.

    One RK4 step of ``x' = lambda x`` multiplies by ``R(w) = 1 + w + w^2/2 +
    w^3/6 + w^4/24`` with ``w = lambda h`` (the Taylor polynomial of ``e^w``;
    exact on a linear problem, classical, checked here by expanding the four
    stages). With ``lambda = -a``: ``x_k = x_0 R(-a h)^k``, ``dx_k/da = -x_0 k
    R^(k-1) h R'(w)`` with ``R'(w) = 1 + w + w^2/2 + w^3/6`` (chain rule
    through ``w = -a h``). The observation objective is ``J = 1/2 sum_k
    (x_k - y_k)^2`` over the observed steps; ``dJ/da = sum (x_k - y_k)
    dx_k/da``. Data: ``x_0 = 2``, ``a = 3/2``, ``h = 1/8``, eight steps,
    observed after steps 2, 4 and 8 with the synthetic values ``y = (3/2, 9/10,
    3/10)``. As ``h -> 0`` the discrete derivative tends to the continuous
    ``dx/da = -t x_0 e^(-a t)``.
    """
    x0, a, h, steps = Q(2), Q(3, 2), Q(1, 8), 8
    observed = (2, 4, 8)
    y = vec([Q(3, 2), Q(9, 10), Q(3, 10)])
    w = -a * h
    r = rk4_decay_factor(w)
    dr = 1 + w + w**2 / 2 + w**3 / 6

    def state(k: int) -> Fraction:
        """Return ``x_k``."""
        return x0 * r**k

    def derivative(k: int) -> Fraction:
        """Return ``dx_k/da``."""
        if k == 0:
            return Q(0)
        return -x0 * k * r ** (k - 1) * h * dr

    # Verify R by multiplying out the four RK4 stages for y' = lambda y.
    lam = -a
    k1 = lam * Q(1)
    k2 = lam * (1 + h * k1 / 2)
    k3 = lam * (1 + h * k2 / 2)
    k4 = lam * (1 + h * k3)
    assert 1 + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6 == r
    objective = (
        sum(((state(k) - yk) ** 2 for k, yk in zip(observed, y, strict=True)), Q(0)) / 2
    )
    gradient = sum(
        ((state(k) - yk) * derivative(k) for k, yk in zip(observed, y, strict=True)),
        Q(0),
    )

    # Independent check by an exact central difference of the objective in a.
    def objective_of(a_val: Fraction) -> Fraction:
        """Return ``J`` for the decay rate ``a_val``."""
        rr = rk4_decay_factor(-a_val * h)
        return (
            sum(
                ((x0 * rr**k - yk) ** 2 for k, yk in zip(observed, y, strict=True)),
                Q(0),
            )
            / 2
        )

    d = Q(1, 10**7)
    approx = (objective_of(a + d) - objective_of(a - d)) / (2 * d)
    assert abs(approx - gradient) < Q(1, 10**9) * max(Q(1), abs(gradient))
    return {
        "id": "MI-40",
        "x0": x0,
        "a": a,
        "h": h,
        "steps": steps,
        "observed_steps": observed,
        "data": y,
        "rk4_factor": r,
        "state": state,
        "state_derivative": derivative,
        "objective": objective,
        "gradient": gradient,
        "continuous_state_derivative_float": tuple(
            -(k * float(h)) * float(x0) * math.exp(-float(a) * k * float(h))
            for k in observed
        ),
        "objective_of": objective_of,
        "factor_of": rk4_decay_factor,
    }


def mi_41() -> dict[str, object]:
    """MI-41: linear Gaussian posterior with a goal.

    ``G = I``, prior ``N(0, diag(4, 9))``, noise ``N(0, I)``: posterior
    precision ``H = diag(1/4 + 1, 1/9 + 1) = diag(5/4, 10/9)``, covariance
    ``diag(4/5, 9/10)``. Goal ``c = (1, 2)``: variance ``4/5 + 4 * 9/10 =
    22/5 = 4.4``. Prior-whitened information ``Gamma0^(1/2) G' Gamma_e^-1 G
    Gamma0^(1/2) = diag(4, 9)``, so the information gain is ``1/2 (ln 5 + ln
    10) = (ln 50)/2`` (a float).
    """
    prior = diag([4, 9])
    noise = diag([1, 1])
    precision = diag([Q(5, 4), Q(10, 9)])
    cov = inverse(precision)
    assert cov == diag([Q(4, 5), Q(9, 10)])
    goal = vec([1, 2])
    variance = dot(goal, mat_vec(cov, goal))
    assert variance == Q(22, 5)
    return {
        "id": "MI-41",
        "prior_covariance": prior,
        "noise_covariance": noise,
        "posterior_precision": precision,
        "posterior_covariance": cov,
        "goal": goal,
        "goal_variance": variance,
        "information_gain_float": math.log(50.0) / 2.0,
        "whitened_eigenvalues": vec([4, 9]),
    }


# ---------------------------------------------------------------------------
# Document 09: Riemannian optimization (MI-42 .. MI-46)
# ---------------------------------------------------------------------------


def mi_42() -> dict[str, object]:
    """MI-42: Rayleigh quotient ``f = x'Dx`` on the sphere, ``D = diag(1, 2, 5)``.

    Minimizers ``+-e1`` with ``f = 1`` (the smallest eigenvalue). The
    Riemannian gradient of the embedded metric is ``Pi_x(2 D x)`` with
    ``Pi_x(z) = z - x (x'z)``. At ``x = (3, 4, 0)/5``: ``f = 41/25``, Euclidean
    gradient ``(6/5, 16/5, 0)``, ``x'g = 82/25``, Riemannian gradient
    ``(-96/125, 72/125, 0)`` (orthogonal to ``x``). The derivative of ``t ->
    f(R_x(t eta))`` at 0 for the normalizing retraction ``R_x(eta) =
    (x + eta)/||x + eta||`` equals ``<grad, eta>`` (the retraction has
    ``DR_x(0) = id``); for ``eta = -grad`` it is ``-||grad||^2 = -576/625``.
    ``f(R_x(t eta))`` is the rational function ``(x'Dx + 2 t x'D eta + t^2
    eta'D eta)/(1 + t^2 ||eta||^2)`` because ``x'eta = 0`` and ``||x|| = 1``
    (evaluated exactly in ``rayleigh_along``). At ``x = e3`` the Riemannian
    gradient is zero and the Riemannian Hessian ``Pi_x(2 D eta) - (x'2Dx)
    eta`` on the tangent directions ``e1, e2`` has the eigenvalues ``2 - 10 =
    -8`` and ``4 - 10 = -6``: ``e3`` is stationary but a maximizer (``f =
    5``), no minimum claim; ``e2`` is a saddle (``2 - 4 = -2`` and ``10 - 4 =
    6``).
    """
    d = vec([1, 2, 5])

    def f(x: Sequence[Fraction]) -> Fraction:
        """Return the Rayleigh quotient numerator ``x'Dx``."""
        return sum((di * xi * xi for di, xi in zip(d, x, strict=True)), Q(0))

    def euclid(x: Sequence[Fraction]) -> Vec:
        """Return ``2 D x``."""
        return tuple(2 * di * xi for di, xi in zip(d, x, strict=True))

    def project(x: Sequence[Fraction], z: Sequence[Fraction]) -> Vec:
        """Return ``z - x (x'z)`` (valid for ``||x|| = 1``)."""
        return sub(z, scale(dot(x, z), x))

    def hessian_action(x: Sequence[Fraction], eta: Sequence[Fraction]) -> Vec:
        """Return the Riemannian Hessian action ``Pi_x(2 D eta) - (x'2Dx) eta``."""
        return sub(project(x, euclid(eta)), scale(dot(x, euclid(x)), eta))

    x = vec([Q(3, 5), Q(4, 5), 0])
    g = project(x, euclid(x))
    assert f(x) == Q(41, 25) and g == vec([Q(-96, 125), Q(72, 125), 0])
    assert dot(x, g) == 0
    eta = scale(Q(-1), g)
    assert dot(g, eta) == Q(-576, 625)

    def rayleigh_along(t: Fraction) -> Fraction:
        """Return ``f(R_x(t eta))`` exactly."""
        point = axpy(t, eta, x)
        return f(point) / dot(point, point)

    e1, e2, e3 = vec([1, 0, 0]), vec([0, 1, 0]), vec([0, 0, 1])
    assert project(e3, euclid(e3)) == vec([0, 0, 0])
    assert hessian_action(e3, e1) == scale(Q(-8), e1)
    assert hessian_action(e3, e2) == scale(Q(-6), e2)
    assert hessian_action(e2, e1) == scale(Q(-2), e1)
    assert hessian_action(e2, e3) == scale(Q(6), e3)
    return {
        "id": "MI-42",
        "diagonal": d,
        "minimizers": (e1, scale(Q(-1), e1)),
        "minimum": Q(1),
        "x": x,
        "value": f(x),
        "euclidean_gradient": euclid(x),
        "riemannian_gradient": g,
        "descent_direction": eta,
        "directional_derivative": dot(g, eta),
        "rayleigh_along_retraction": rayleigh_along,
        "stationary_non_minimizer": e3,
        "stationary_non_minimizer_value": f(e3),
        "hessian_eigenvalues_at_e3": (Q(-8), Q(-6)),
        "hessian_eigenvalues_at_e2": (Q(-2), Q(6)),
        "function": f,
        "euclidean_gradient_function": euclid,
        "project": project,
        "hessian_action": hessian_action,
    }


def mi_43() -> dict[str, object]:
    """MI-43: Stiefel PCA ``f = -tr(X'CX)``, ``C = diag(5, 3, 1)``, ``p = 2``.

    The maximum of ``tr(X'CX)`` over ``St(3, 2)`` is the sum of the two
    largest eigenvalues, ``8``, attained exactly when ``span X = span(e1,
    e2)`` (classical Ky Fan principle, not read; checked here at the
    optimum, at the points below and by the bound ``tr(X'CX) = sum_i c_i
    ||row_i||^2`` with row norms at most 1 and total 2). The comparable
    quantity is the projector ``X X'``, which is ``diag(1, 1, 0)`` at the
    optimum. Embedded-metric gradient: ``Pi_X(Z) = Z - X sym(X'Z)`` of the
    Euclidean gradient ``Z = -2 C X``. Points: ``X_a = (e1, e3)`` is
    stationary (each column an eigenvector) with value ``-6``, not a
    minimum; ``X_b = [(3, 4, 0)/5, e3]`` is not stationary, with
    Riemannian gradient columns ``(-192, 144, 0)/125`` and ``0``.
    """
    c = diag([5, 3, 1])

    def cols_to_matrix(cols: Sequence[Sequence[Fraction]]) -> Mat:
        """Return the matrix with the given columns."""
        return transpose(tuple(tuple(col) for col in cols))

    def value(x: Mat) -> Fraction:
        """Return ``-tr(X'CX)``."""
        cx = mat_mul(c, x)
        return -sum(
            (
                dot(col_x, col_c)
                for col_x, col_c in zip(transpose(x), transpose(cx), strict=True)
            ),
            Q(0),
        )

    def euclid(x: Mat) -> Mat:
        """Return ``-2 C X``."""
        return tuple(tuple(-2 * v for v in row) for row in mat_mul(c, x))

    def sym(m: Mat) -> Mat:
        """Return ``(M + M')/2``."""
        mt = transpose(m)
        return tuple(
            tuple((m[i][j] + mt[i][j]) / 2 for j in range(len(m[0])))
            for i in range(len(m))
        )

    def project(x: Mat, z: Mat) -> Mat:
        """Return ``Z - X sym(X'Z)``."""
        correction = mat_mul(x, sym(mat_mul(transpose(x), z)))
        return tuple(
            tuple(zv - cv for zv, cv in zip(zrow, crow, strict=True))
            for zrow, crow in zip(z, correction, strict=True)
        )

    e1, e2, e3 = vec([1, 0, 0]), vec([0, 1, 0]), vec([0, 0, 1])
    x_opt = cols_to_matrix([e1, e2])
    x_a = cols_to_matrix([e1, e3])
    x_b = cols_to_matrix([vec([Q(3, 5), Q(4, 5), 0]), e3])
    assert value(x_opt) == -8 and value(x_a) == -6
    zero = tuple((Q(0),) * 2 for _ in range(3))
    assert project(x_opt, euclid(x_opt)) == zero
    assert project(x_a, euclid(x_a)) == zero
    grad_b = project(x_b, euclid(x_b))
    assert transpose(grad_b)[0] == vec([Q(-192, 125), Q(144, 125), 0])
    assert transpose(grad_b)[1] == vec([0, 0, 0])
    for x in (x_opt, x_a, x_b):
        assert mat_mul(transpose(x), x) == identity(2)
    projector = mat_mul(x_opt, transpose(x_opt))
    assert projector == diag([1, 1, 0])
    return {
        "id": "MI-43",
        "C": c,
        "minimum": Q(-8),
        "optimal_point": x_opt,
        "optimal_projector": projector,
        "stationary_non_minimizer": x_a,
        "stationary_non_minimizer_value": value(x_a),
        "nonstationary_point": x_b,
        "nonstationary_riemannian_gradient": grad_b,
        "function": value,
        "euclidean_gradient_function": euclid,
        "project": project,
    }


def rodrigues(
    axis: Sequence[Fraction], cos_angle: Fraction, sin_angle: Fraction
) -> Mat:
    """Return ``I + sin K + (1 - cos) K^2`` with ``K`` the cross-product matrix.

    ``axis`` must be a unit vector; the formula is Rodrigues' rotation
    formula (classical, not read; orthogonality and unit determinant are
    verified by the callers exactly).
    """
    kx, ky, kz = axis
    k = mat([[0, -kz, ky], [kz, 0, -kx], [-ky, kx, 0]])
    k2 = mat_mul(k, k)
    return tuple(
        tuple(
            (1 if i == j else 0) + sin_angle * k[i][j] + (1 - cos_angle) * k2[i][j]
            for j in range(3)
        )
        for i in range(3)
    )


def mi_44() -> dict[str, object]:
    """MI-44: SO(3) orthogonal Procrustes ``f = ||R - R0||_F^2 / 2``.

    Target a proper rotation ``R0``: the minimum is 0 at ``R = R0`` (``det =
    1``, ``R'R = I``). Reflection target ``R0 = diag(1, 1, -1)`` (``det =
    -1``): ``f = 3 - tr(R'R0)`` because ``||R||^2 = ||R0||^2 = 3``, and for a
    unit quaternion ``(w, x, y, z)`` the diagonal of ``R`` is ``R11 = 1 - 2
    (y^2 + z^2)``, ``R22 = 1 - 2 (x^2 + z^2)``, ``R33 = 1 - 2 (x^2 + y^2)``
    so ``tr(R'R0) = R11 + R22 - R33 = 1 - 4 z^2 <= 1`` (derived here), with
    equality when ``z = 0``, that is for rotations about an axis in the
    xy-plane (and the identity; a rotation about the z axis by pi/2 gives ``f =
    4``): the minimum over SO(3) is ``3
    - 1 = 2 > 0``, not 0. Exact rotations for the tests: axis ``n = (2, 3,
    6)/7`` (unit) with ``(cos, sin)`` from the half-angle parametrization ``t
    = tan(theta/2)``, ``cos = (1 - t^2)/(1 + t^2)``, ``sin = 2 t/(1 + t^2)``;
    ``t = 100`` gives an angle ``theta = pi - 2 atan(1/100)``, about 0.02 rad
    below ``pi``.
    """
    axis = vec([Q(2, 7), Q(3, 7), Q(6, 7)])
    assert norm2_squared(axis) == 1

    def rotation(t: Fraction) -> Mat:
        """Return the exact rotation about ``axis`` of half-angle tangent ``t``."""
        return rodrigues(axis, (1 - t * t) / (1 + t * t), 2 * t / (1 + t * t))

    def is_rotation(r: Mat) -> bool:
        """Return whether ``R'R = I`` and ``det R = 1`` exactly."""
        return mat_mul(transpose(r), r) == identity(3) and determinant(r) == 1

    rotations = {t: rotation(t) for t in (Q(0), Q(1, 2), Q(1), Q(2), Q(100))}
    assert all(is_rotation(r) for r in rotations.values())
    assert rotations[Q(0)] == identity(3)
    reflection = diag([1, 1, -1])
    assert determinant(reflection) == -1

    def procrustes(r: Mat, target: Mat) -> Fraction:
        """Return ``||R - R0||_F^2 / 2``."""
        diff = tuple(
            tuple(a - b for a, b in zip(ra, rb, strict=True))
            for ra, rb in zip(r, target, strict=True)
        )
        return sum((dot(row, row) for row in diff), Q(0)) / 2

    # Exhaustive check of the claimed bound on a quaternion grid with small
    # rational components (unit quaternions from Pythagorean quadruples).
    quats = [
        (Q(1), Q(0), Q(0), Q(0)),
        (Q(0), Q(0), Q(0), Q(1)),
        (Q(1, 2), Q(1, 2), Q(1, 2), Q(1, 2)),
        (Q(2, 3), Q(2, 3), Q(1, 3), Q(0)),
        (Q(2, 7), Q(3, 7), Q(6, 7), Q(0)),
        (Q(1, 3), Q(2, 3), Q(0), Q(2, 3)),
    ]
    values = []
    for w, x, y, z in quats:
        assert w * w + x * x + y * y + z * z == 1
        r = mat(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
            ]
        )
        assert is_rotation(r)
        trace_value = sum(
            (dot(rr, rt) for rr, rt in zip(transpose(r), reflection, strict=True)), Q(0)
        )
        assert trace_value == 1 - 4 * z * z
        values.append(procrustes(r, reflection))
        assert values[-1] >= 2
    return {
        "id": "MI-44",
        "axis": axis,
        "rotation_by_half_angle_tangent": rotation,
        "rotations": rotations,
        "near_pi_half_angle_tangent": Q(100),
        "near_pi_angle_float": 2.0 * math.atan(100.0),
        "reflection_target": reflection,
        "reflection_target_determinant": determinant(reflection),
        "reflection_minimum": Q(2),
        "proper_target_minimum": Q(0),
        "procrustes": procrustes,
        "is_rotation": is_rotation,
        "values_on_sample_rotations_against_reflection": tuple(values),
    }


def _sym2_eigen(
    p: tuple[tuple[float, float], tuple[float, float]],
) -> tuple[tuple[float, float], tuple[tuple[float, float], tuple[float, float]]]:
    """Return the eigenvalues and orthonormal eigenvectors of a symmetric 2 x 2."""
    a, b, d = p[0][0], p[0][1], p[1][1]
    mean = (a + d) / 2.0
    radius = math.hypot((a - d) / 2.0, b)
    lo, hi = mean - radius, mean + radius
    if b != 0.0:
        v_hi = (hi - d, b)
    else:
        v_hi = (1.0, 0.0) if a >= d else (0.0, 1.0)
    norm = math.hypot(*v_hi)
    v_hi = (v_hi[0] / norm, v_hi[1] / norm)
    v_lo = (-v_hi[1], v_hi[0])
    return (lo, hi), (v_lo, v_hi)


def spd_exponential_2x2(
    p: tuple[tuple[float, float], tuple[float, float]],
    u: tuple[tuple[float, float], tuple[float, float]],
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return ``P^(1/2) exp(P^(-1/2) U P^(-1/2)) P^(1/2)`` for symmetric 2 x 2 data.

    Independent route: the eigendecomposition of ``P`` and of the inner
    symmetric matrix by the closed form of a 2 x 2 symmetric eigenproblem.
    """
    (l_lo, l_hi), (v_lo, v_hi) = _sym2_eigen(p)
    if l_lo <= 0.0:
        raise ValueError("P is not positive definite")

    def apply_function(
        matrix: tuple[tuple[float, float], tuple[float, float]],
        function: Callable[[float], float],
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Return ``f(matrix)`` of a symmetric 2 x 2 matrix."""
        (m_lo, m_hi), (w_lo, w_hi) = _sym2_eigen(matrix)
        f_lo, f_hi = function(m_lo), function(m_hi)
        return tuple(  # type: ignore[return-value]
            tuple(f_lo * w_lo[i] * w_lo[j] + f_hi * w_hi[i] * w_hi[j] for j in range(2))
            for i in range(2)
        )

    root = apply_function(p, math.sqrt)
    inv_root = apply_function(p, lambda t: 1.0 / math.sqrt(t))

    def mul(
        a: tuple[tuple[float, float], tuple[float, float]],
        b: tuple[tuple[float, float], tuple[float, float]],
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Return the 2 x 2 product."""
        return tuple(  # type: ignore[return-value]
            tuple(sum(a[i][k] * b[k][j] for k in range(2)) for j in range(2))
            for i in range(2)
        )

    inner = mul(mul(inv_root, u), inv_root)
    inner = (
        (inner[0][0], 0.5 * (inner[0][1] + inner[1][0])),
        (0.5 * (inner[0][1] + inner[1][0]), inner[1][1]),
    )
    return mul(mul(root, apply_function(inner, math.exp)), root)


def mi_45() -> dict[str, object]:
    """MI-45: SPD manifold with the affine-invariant metric.

    Metric ``<U, V>_P = tr(P^-1 U P^-1 V)``, exponential map ``Exp_P(U) =
    P^(1/2) exp(P^(-1/2) U P^(-1/2)) P^(1/2)`` and Riemannian gradient ``P
    sym(G) P`` of a Euclidean gradient ``G`` (stated in the specification;
    the exponential and the gradient follow from the metric, classical, not
    read in a source here). Scalar case ``P = p > 0``: ``Exp_p(u) = p
    exp(u/p)``, the geodesic of the metric ``u v/p^2``; with ``p = 2`` and
    ``u = 1``: ``2 e^(1/2)``. Noncommuting 2 x 2 example ``P = [[2, 1], [1,
    2]]`` (eigenvalues 1 and 3), ``U = [[1, 0], [0, 0]]``: ``Exp_P(U)`` is
    computed by the independent 2 x 2 eigen route in ``spd_exponential_2x2``;
    it must be symmetric positive definite. ``[[1, 2], [2, 1]]`` has the
    eigenvalue ``-1``: an indefinite input to be refused.
    """
    p2 = ((2.0, 1.0), (1.0, 2.0))
    u = ((1.0, 0.0), (0.0, 0.0))
    result = spd_exponential_2x2(p2, u)
    (e_lo, e_hi), _ = _sym2_eigen(result)
    assert abs(result[0][1] - result[1][0]) < 1e-12 and e_lo > 0.0
    commuting = spd_exponential_2x2(((2.0, 0.0), (0.0, 3.0)), ((1.0, 0.0), (0.0, 0.0)))
    assert abs(commuting[0][0] - 2.0 * math.exp(0.5)) < 1e-12
    assert abs(commuting[1][1] - 3.0) < 1e-12
    return {
        "id": "MI-45",
        "scalar_point": 2.0,
        "scalar_tangent": 1.0,
        "scalar_exponential_float": 2.0 * math.exp(0.5),
        "noncommuting_point": p2,
        "noncommuting_tangent": u,
        "noncommuting_exponential_float": result,
        "noncommuting_eigenvalues_float": (e_lo, e_hi),
        "commuting_exponential_float": commuting,
        "indefinite_input": ((1.0, 2.0), (2.0, 1.0)),
        "indefinite_minimum_eigenvalue": -1.0,
        "exponential_2x2": spd_exponential_2x2,
    }


def mi_46() -> dict[str, object]:
    """MI-46: product manifold ``S^1 x R^2`` with a cross-coupled objective.

    Objective ``f(x, y) = x'y + ||y||^2/2``. Euclidean gradients: ``grad_x f
    = y``, ``grad_y f = x + y``. At ``x = (3/5, 4/5)`` (unit), ``y = (1,
    -2)``: ``x'y = -1``, ``f = -1 + 5/2 = 3/2``; ``Pi_x(y) = y - x (x'y) =
    (8/5, -6/5)`` (orthogonal to ``x``) and ``grad_y f = (8/5, -6/5)``. The
    product metric is the sum of the factor metrics, the dimension is ``1 +
    2 = 3`` (embedding dimension 4), and a retraction acts blockwise, ``(R^S(
    x, eta), y + zeta)``. A point whose sphere block is not of unit norm, or
    a product tangent of the wrong block sizes, must be refused.
    """
    x = vec([Q(3, 5), Q(4, 5)])
    y = vec([1, -2])

    def f(xv: Sequence[Fraction], yv: Sequence[Fraction]) -> Fraction:
        """Return the cross-coupled objective."""
        return dot(xv, yv) + dot(yv, yv) / 2

    def grad(xv: Sequence[Fraction], yv: Sequence[Fraction]) -> tuple[Vec, Vec]:
        """Return the Riemannian gradient blocks ``(Pi_x(y), x + y)``."""
        gx = sub(yv, scale(dot(xv, yv), xv))
        gy = tuple(a + b for a, b in zip(xv, yv, strict=True))
        return gx, gy

    gx, gy = grad(x, y)
    assert f(x, y) == Q(3, 2) and gx == vec([Q(8, 5), Q(-6, 5)])
    assert gy == vec([Q(8, 5), Q(-6, 5)]) and dot(gx, x) == 0
    eta = vec([Q(-4, 5), Q(3, 5)])
    zeta = vec([1, 2])
    assert dot(eta, x) == 0
    inner_with_self = (gx, gy)
    product_inner = dot(gx, eta) + dot(gy, zeta)
    return {
        "id": "MI-46",
        "x": x,
        "y": y,
        "value": f(x, y),
        "gradient_x": gx,
        "gradient_y": gy,
        "dimension": 3,
        "embedding_dimension": 4,
        "tangent_eta": eta,
        "tangent_zeta": zeta,
        "product_inner_gradient_tangent": product_inner,
        "gradient_blocks": inner_with_self,
        "directional_derivative_along": lambda e, z: dot(gx, e) + dot(gy, z),
        "function": f,
        "gradient_function": grad,
        "bad_point_x_not_unit": vec([1, 1]),
    }


# ---------------------------------------------------------------------------
# Document 10: stochastic optimization and risk (MI-47 .. MI-52)
# ---------------------------------------------------------------------------


def mi_47() -> dict[str, object]:
    """MI-47: ``xi in {-1, 3}`` equiprobable, ``f = (x - xi)^2/2``.

    Derivation: ``F(x) = E f = ((x + 1)^2 + (x - 3)^2)/4 = (x - 1)^2/2 + 2``
    (mean 1, variance 4), ``F'(x) = x - 1``, ``x* = 1``, ``F* = 2``. The
    sample average approximation on a sample is ``(x - mean)^2/2 + var/2``
    with the sample mean as optimum; for the sample ``(3, 3, -1)`` that is
    ``5/3`` and ``F_N* = ((4/3)^2 * 2 + (8/3)^2)/6 = ... `` computed exactly
    below.
    """
    support = vec([-1, 3])

    def population(x: Fraction) -> Fraction:
        """Return ``F(x)``."""
        return sum(((x - s) ** 2 / 2 for s in support), Q(0)) / 2

    assert all(population(Q(k, 4)) == (Q(k, 4) - 1) ** 2 / 2 + 2 for k in range(-8, 9))
    sample = vec([3, 3, -1])
    mean = sum(sample, Q(0)) / len(sample)

    def saa(x: Fraction) -> Fraction:
        """Return ``F_N(x)`` on the sample."""
        return sum(((x - s) ** 2 / 2 for s in sample), Q(0)) / len(sample)

    assert mean == Q(5, 3)
    assert all(saa(mean) <= saa(mean + d) for d in (Q(-1, 7), Q(1, 7)))
    return {
        "id": "MI-47",
        "support": support,
        "optimum": Q(1),
        "optimal_value": Q(2),
        "gradient": lambda x: x - 1,
        "population": population,
        "sample": sample,
        "sample_mean": mean,
        "sample_optimal_value": saa(mean),
        "sample_objective": saa,
    }


def mi_48() -> dict[str, object]:
    """MI-48: ``x in [0, 1]``, ``xi in {2, 4}`` equiprobable, ``f = (x - xi)^2/2``.

    Derivation: ``F(x) = (x - 3)^2/2 + 1/2`` (mean 3, variance 1) decreases
    on ``[0, 1]``, so ``x* = 1`` with ``F* = 2 + 1/2 = 5/2`` and ``F'(1) =
    -2``. The projected gradient mapping ``(x - P(x - t F'(x)))/t = (1 - P(1
    + 2 t))/t = 0``. At the bound a minimum needs ``F' <= 0``: it holds.
    """

    def value(x: Fraction) -> Fraction:
        """Return ``F(x)``."""
        return ((x - 2) ** 2 / 2 + (x - 4) ** 2 / 2) / 2

    assert value(Q(1)) == Q(5, 2)
    x = Q(1)
    gradient = x - 3
    mapping = [
        (x - min(max(x - t * gradient, Q(0)), Q(1))) / t for t in (Q(1, 4), Q(1), Q(5))
    ]
    assert gradient == -2 and mapping == [0, 0, 0]
    return {
        "id": "MI-48",
        "optimum": x,
        "optimal_value": value(x),
        "gradient_at_optimum": gradient,
        "projected_gradient_mapping": 0,
        "population": value,
    }


def mi_49() -> dict[str, object]:
    """MI-49: CVaR of the losses ``(0, 1, 4, 10)`` with equal weights.

    Tail mass ``1 - alpha``; at ``alpha = 5/8`` it is ``3/8``: the tail takes
    the full atom 10 (mass 1/4) and mass 1/8 of the atom 4, so ``CVaR =
    (10/4 + 4/8)/(3/8) = 8``. Rockafellar-Uryasev: ``h(eta) = eta + E[(L -
    eta)_+]/(1 - alpha)`` is piecewise linear and convex, with slope ``1 -
    P(L > eta)/(1 - alpha)`` between atoms; the minimum is at ``eta = 4``
    (the ``alpha``-quantile) with ``h(4) = 4 + (6/4)/(3/8) = 8``. For
    ``alpha = 3/4`` the slope on ``(4, 10)`` is ``1 - (1/4)/(1/4) = 0``: the
    minimizers are the whole interval ``[4, 10]`` (a quantile tie) and ``CVaR
    = 10``; for ``alpha = 1/2`` the slope on ``(1, 4)`` is 0, minimizers
    ``[1, 4]``, ``CVaR = 7``.
    """
    losses = vec([0, 1, 4, 10])
    prob = Q(1, 4)

    def ru(eta: Fraction, alpha: Fraction) -> Fraction:
        """Return the Rockafellar-Uryasev objective ``h(eta)``."""
        return eta + sum((prob * max(loss - eta, Q(0)) for loss in losses), Q(0)) / (
            1 - alpha
        )

    def cvar_by_tail(alpha: Fraction) -> Fraction:
        """Return CVaR by taking the worst ``1 - alpha`` of the mass."""
        remaining = 1 - alpha
        total = Q(0)
        for loss in sorted(losses, reverse=True):
            take = min(prob, remaining)
            total += take * loss
            remaining -= take
        return total / (1 - alpha)

    alphas = (Q(5, 8), Q(3, 4), Q(1, 2), Q(7, 8), Q(0))
    grid = [Q(k, 8) for k in range(0, 90)]
    table = {}
    for alpha in alphas:
        by_tail = cvar_by_tail(alpha)
        minimum = min(ru(eta, alpha) for eta in grid)
        assert minimum == by_tail
        table[alpha] = by_tail
    assert table[Q(5, 8)] == 8 and table[Q(3, 4)] == 10 and table[Q(1, 2)] == 7
    minimizers_tie = [eta for eta in grid if ru(eta, Q(3, 4)) == table[Q(3, 4)]]
    assert minimizers_tie[0] == 4 and minimizers_tie[-1] == 10
    return {
        "id": "MI-49",
        "losses": losses,
        "weights": (prob,) * 4,
        "alpha": Q(5, 8),
        "cvar": Q(8),
        "value_at_risk": Q(4),
        "ru_objective": ru,
        "cvar_by_alpha": table,
        "tie_alpha": Q(3, 4),
        "tie_minimizer_interval": (Q(4), Q(10)),
        "alpha_half_minimizer_interval": (Q(1), Q(4)),
        "subgradient_at_eta": lambda eta, alpha: (
            1 - sum((prob for loss in losses if loss > eta), Q(0)) / (1 - alpha)
        ),
        "softplus_bias_bound": lambda tau, alpha: (
            tau * math.log(2.0) / (1.0 - float(alpha))
        ),
    }


def mi_50() -> dict[str, object]:
    """MI-50: linear regression, exact mean-loss gradient.

    Data ``X = [[1, 0], [1, 1], [1, 2], [1, 3]]``, ``y = (1, 3, 5, 7)`` (the
    line ``1 + 2 t``), loss ``1/2 mean (X beta - y)^2``, ``n = 4``.
    Gradient ``X'(X beta - y)/n`` (differentiate the sum of squares); at ``beta
    = 0``: ``-X'y/4 = -(16, 34)/4 = (-4, -17/2)`` and the loss is ``(1 + 9 +
    25 + 49)/8 = 21/2``; at ``beta = (1, 2)`` the gradient is zero and the
    loss 0. The loss is quadratic, so its central difference is exact: ``((f(b
    + h e) - f(b - h e))/(2h)`` equals the gradient up to rounding.
    """
    x = mat([[1, 0], [1, 1], [1, 2], [1, 3]])
    y = vec([1, 3, 5, 7])
    n = len(y)

    def loss(beta: Sequence[Fraction]) -> Fraction:
        """Return the mean half squared residual."""
        r = sub(mat_vec(x, beta), y)
        return dot(r, r) / (2 * n)

    def gradient(beta: Sequence[Fraction]) -> Vec:
        """Return ``X'(X beta - y)/n``."""
        r = sub(mat_vec(x, beta), y)
        return tuple(v / n for v in mat_vec(transpose(x), r))

    zero = vec([0, 0])
    assert gradient(zero) == vec([-4, Q(-17, 2)]) and loss(zero) == Q(21, 2)
    assert gradient(vec([1, 2])) == vec([0, 0]) and loss(vec([1, 2])) == 0
    h = Q(1, 100)
    for e in (vec([1, 0]), vec([0, 1])):
        approx = (
            loss(axpy(h, e, vec([Q(1, 3), Q(2, 5)])))
            - loss(axpy(-h, e, vec([Q(1, 3), Q(2, 5)])))
        ) / (2 * h)
        assert approx == dot(gradient(vec([Q(1, 3), Q(2, 5)])), e)
    return {
        "id": "MI-50",
        "X": x,
        "y": y,
        "optimum": vec([1, 2]),
        "loss": loss,
        "gradient": gradient,
        "loss_at_zero": loss(zero),
        "gradient_at_zero": gradient(zero),
    }


def mi_51() -> dict[str, object]:
    """MI-51: failed and nonfinite samples are counted, never dropped silently.

    Fixture: ten sample outcomes with losses ``(1, 2, 3, 4, 5, 6, 7, 8, 9,
    10)`` where samples 3 and 7 (zero-based) failed. Declared treatments:
    *refuse* (any failure is an error), *penalty* ``P = 100`` (a failed
    sample enters the mean with the loss ``P``) and *drop-and-report*
    (failures removed from the mean and the failure rate reported). Exact
    values: failure count 2, rate ``1/5``; successful mean ``(55 - 4 - 8)/8 =
    43/8``; penalty mean ``(43 + 200)/10 = 243/10``. A silently dropped
    failure is detectable because the counts do not add up to ten.
    """
    losses = vec(range(1, 11))
    failed = (3, 7)
    n = len(losses)
    ok = [loss for i, loss in enumerate(losses) if i not in failed]
    mean_ok = sum(ok, Q(0)) / len(ok)
    penalty = Q(100)
    mean_penalty = (sum(ok, Q(0)) + penalty * len(failed)) / n
    assert mean_ok == Q(43, 8) and mean_penalty == Q(243, 10)
    return {
        "id": "MI-51",
        "losses": losses,
        "failed_indices": failed,
        "samples": n,
        "failure_count": len(failed),
        "failure_rate": Q(len(failed), n),
        "mean_of_successes": mean_ok,
        "penalty": penalty,
        "mean_with_penalty": mean_penalty,
        "nonfinite_values": (float("nan"), float("inf"), float("-inf")),
    }


def sample_ids(total: int) -> tuple[int, ...]:
    """Return the sample identifiers ``0 .. total - 1`` (independent of workers)."""
    return tuple(range(total))


def block_partition(total: int, block_size: int) -> tuple[tuple[int, int], ...]:
    """Return the half-open index blocks ``[start, stop)`` in index order."""
    return tuple(
        (start, min(start + block_size, total)) for start in range(0, total, block_size)
    )


def mi_52() -> dict[str, object]:
    """MI-52: worker-count invariance of sample identifiers and aggregates.

    Definition: the samples are indexed ``0 .. N - 1`` and the value of sample
    ``i`` is the integer ``i^2 mod 17`` (a pure function of the identifier).
    Whatever the partition into blocks and the number of workers, the
    identifier set is ``{0, .., N - 1}`` and the exact sum of the values is
    the same integer; for ``N = 1000`` it is computed here by direct
    summation and by the block decomposition for block sizes 1, 7, 64 and
    1000 (an independent check that the partition does not change the
    aggregate). Bit-identical floating-point aggregates need a fixed
    reduction order, which is why the reference reduces blocks in index
    order.
    """
    total = 1000

    def value(i: int) -> int:
        """Return the value of sample ``i``."""
        return (i * i) % 17

    exact = sum(value(i) for i in range(total))
    for size in (1, 7, 64, 1000):
        blocks = block_partition(total, size)
        assert sum(sum(value(i) for i in range(a, b)) for a, b in blocks) == exact
        flat = [i for a, b in blocks for i in range(a, b)]
        assert tuple(flat) == sample_ids(total)
    return {
        "id": "MI-52",
        "total": total,
        "sample_ids": sample_ids(total),
        "value": value,
        "exact_sum": exact,
        "worker_counts": (1, 2, 4),
        "block_partition": block_partition,
    }


# ---------------------------------------------------------------------------
# Document 11: robust, chance and distributionally robust (MI-53 .. MI-58)
# ---------------------------------------------------------------------------


def mi_53() -> dict[str, object]:
    """MI-53: exact robust counterparts of an affine constraint.

    ``g = a + b'xi``. Ellipsoid ``xi = mu + L z``, ``||z|| <= rho``: ``max g =
    a + b'mu + rho ||L'b||_2`` (Cauchy-Schwarz: ``b'L z <= ||L'b|| ||z||``,
    equality at ``z = rho L'b/||L'b||``). Data ``a = -3``, ``b = (3, 4)``, ``mu
    = 0``, ``L = I``, ``rho = 1/2``: ``||b|| = 5``, ``max g = -3 + 5/2 =
    -1/2``, worst ``z = (3/10, 2/5)``. Box ``xi = mu + diag(r) z``, ``||z||_inf
    <= 1``: ``max g = a + b'mu + sum r_i |b_i|`` (attained at ``z_i =
    sign(b_i)``); ``r = (1/2, 1/2)`` gives ``-3 + 7/2 = 1/2``, worst ``xi =
    (1/2, 1/2)``. Nonidentity ``L = diag(5/3, 3)``: ``L'b = (5, 12)``, norm
    13, ``max g = -3 + 13/2``. Zero support: ``L = [[1, 0], [0, 0]]`` and ``b
    = (0, 4)`` give ``L'b = 0`` and ``max g = a + b'mu`` for every ``rho``,
    every ``z`` is a maximizer (nonsmooth at ``b = 0`` of the norm).
    """
    a = Q(-3)
    b = vec([3, 4])
    rho = Q(1, 2)
    lb = b  # L = I
    norm_lb = 5
    assert norm_lb * norm_lb == dot(lb, lb)
    worst_z = scale(rho / norm_lb, lb)
    worst = a + dot(b, vec([0, 0])) + rho * norm_lb
    assert worst == Q(-1, 2) and worst_z == vec([Q(3, 10), Q(2, 5)])
    assert a + dot(b, worst_z) == worst
    r = vec([Q(1, 2), Q(1, 2)])
    box_worst = a + sum((ri * abs(bi) for ri, bi in zip(r, b, strict=True)), Q(0))
    box_point = tuple(ri * (1 if bi > 0 else -1) for ri, bi in zip(r, b, strict=True))
    assert box_worst == Q(1, 2) and a + dot(b, box_point) == box_worst
    # Enumeration over the vertices of the box confirms the maximum.
    vertices = [vec([s1 * r[0], s2 * r[1]]) for s1 in (-1, 1) for s2 in (-1, 1)]
    assert max(a + dot(b, v) for v in vertices) == box_worst
    l_diag = vec([Q(5, 3), 3])
    lt_b = tuple(li * bi for li, bi in zip(l_diag, b, strict=True))
    assert lt_b == vec([5, 12]) and norm2_squared(lt_b) == 169
    return {
        "id": "MI-53",
        "a": a,
        "b": b,
        "mu": vec([0, 0]),
        "rho": rho,
        "ellipsoid_worst": worst,
        "ellipsoid_worst_z": worst_z,
        "ellipsoid_worst_xi": worst_z,
        "box_radii": r,
        "box_worst": box_worst,
        "box_worst_xi": box_point,
        "scaled_ellipsoid_L_diagonal": l_diag,
        "scaled_ellipsoid_norm": Q(13),
        "scaled_ellipsoid_worst": a + rho * 13,
        "zero_support_L": mat([[1, 0], [0, 0]]),
        "zero_support_b": vec([0, 4]),
        "zero_support_worst": a,
    }


def mi_54() -> dict[str, object]:
    """MI-54: Gaussian linear chance constraint.

    ``g = a + b'xi``, ``xi ~ N(mu, Sigma)``: ``P(g <= 0) >= 1 - eps`` iff
    ``a + b'mu + Phi^-1(1 - eps) sqrt(b'Sigma b) <= 0`` (for positive
    variance; ``g`` is normal with mean ``a + b'mu`` and variance ``b'Sigma
    b``). Data ``a = -2``, ``b = 1``, ``mu = 0``, ``sigma = 1``, ``eps =
    0.05``: ``P(g <= 0) = Phi(2) = 0.97725...`` and the margin is ``-2 +
    1.6448... = -0.3551...``, feasible. Normal values are 60-digit
    evaluations (series for ``erf``, bisection for the quantile). Zero
    variance: ``b'Sigma b = 0`` makes ``g`` deterministic, the condition is
    ``a + b'mu <= 0``. Singular covariance ``[[1, 1], [1, 1]]``: ``b = (1,
    -1)`` has variance 0, ``b = (1, 1)`` variance 4 (sigma 2). Extremes:
    ``eps = 1/2`` gives ``Phi^-1(1/2) = 0`` (margin ``a + b'mu``); ``eps =
    10^-3`` gives 3.0902...; ``eps > 1/2`` gives a negative quantile (the set
    is not convex there).
    """
    with localcontext() as ctx:
        ctx.prec = _PRECISION
        phi2 = decimal_normal_cdf(Decimal(2))
        z95 = decimal_normal_quantile(Decimal("0.95"))
        z999 = decimal_normal_quantile(Decimal("0.999"))
        z_half = decimal_normal_quantile(Decimal("0.5"))
        z_low = decimal_normal_quantile(Decimal("0.05"))
        margin = Decimal(-2) + z95
    # Self-consistency of the quantile: Phi(z95) = 0.95 to 40 digits.
    assert abs(decimal_normal_cdf(z95) - Decimal("0.95")) < Decimal(10) ** -40
    assert abs(z_half) < Decimal(10) ** -40
    sigma = mat([[1, 1], [1, 1]])
    b_zero = vec([1, -1])
    b_two = vec([1, 1])
    assert dot(b_zero, mat_vec(sigma, b_zero)) == 0
    assert dot(b_two, mat_vec(sigma, b_two)) == 4
    return {
        "id": "MI-54",
        "a": Q(-2),
        "b": Q(1),
        "mu": Q(0),
        "sigma": Q(1),
        "epsilon": Q(1, 20),
        "probability_feasible_float": to_float(phi2),
        "violation_probability_float": to_float(1 - phi2),
        "quantile_95_float": to_float(z95),
        "quantile_999_float": to_float(z999),
        "quantile_half_float": 0.0,
        "quantile_005_float": to_float(z_low),
        "margin_float": to_float(margin),
        "feasible": margin <= 0,
        "singular_covariance": sigma,
        "zero_variance_direction": b_zero,
        "variance_two_direction": b_two,
        "variance_two_sigma": Q(2),
        "normal_cdf_float": lambda x: to_float(decimal_normal_cdf(Decimal(x))),
        "normal_quantile_float": lambda p: to_float(
            decimal_normal_quantile(Decimal(p))
        ),
    }


def mi_55() -> dict[str, object]:
    """MI-55: finite-scenario minimax ``min_x max((x - 1)^2, (x + 1)^2)``.

    ``max((x - 1)^2, (x + 1)^2) = x^2 + 1 + 2|x|``, minimized at ``x = 0``
    with value 1, where both scenario values equal 1 (both active). The
    epigraph form ``min t`` subject to ``t >= (x - 1)^2``, ``t >= (x +
    1)^2`` has the Lagrangian ``t + mu_1 ((x - 1)^2 - t) + mu_2 ((x + 1)^2 -
    t)``: ``1 - mu_1 - mu_2 = 0`` and ``2 mu_1 (x - 1) + 2 mu_2 (x + 1) = 0``
    at ``x = 0`` give ``mu_1 = mu_2 = 1/2``, both positive. A random search
    over ``xi`` for the worst scenario can only bound the maximum from
    below.
    """

    def worst(x: Fraction) -> Fraction:
        """Return ``max((x - 1)^2, (x + 1)^2)``."""
        return max((x - 1) ** 2, (x + 1) ** 2)

    grid = [Q(k, 64) for k in range(-128, 129)]
    assert min(worst(x) for x in grid) == worst(Q(0)) == 1
    assert all(worst(x) == x * x + 1 + 2 * abs(x) for x in grid)
    mu1 = mu2 = Q(1, 2)
    assert mu1 + mu2 == 1 and 2 * mu1 * (0 - 1) + 2 * mu2 * (0 + 1) == 0
    return {
        "id": "MI-55",
        "x": Q(0),
        "t": Q(1),
        "scenario_values": ((Q(0) - 1) ** 2, (Q(0) + 1) ** 2),
        "multipliers": (mu1, mu2),
        "worst_case": worst,
    }


def worst_case_l1_greedy(
    p: Sequence[Fraction], losses: Sequence[Fraction], radius: Fraction
) -> tuple[Vec, Fraction]:
    """Return ``max q'L`` over ``q >= 0``, ``sum q = 1``, ``||q - p||_1 <= radius``.

    Greedy mass transfer (proved in the docstring of ``mi_56``): move
    ``min(radius/2, 1 - p_max)`` of mass from the lowest-loss atoms (in
    ascending order of loss) to a highest-loss atom.
    """
    n = len(p)
    q = list(p)
    top = max(range(n), key=lambda i: losses[i])
    budget = radius / 2
    for i in sorted(range(n), key=lambda i: losses[i]):
        if i == top or budget <= 0:
            continue
        move = min(q[i], budget)
        q[i] -= move
        q[top] += move
        budget -= move
    return tuple(q), dot(q, losses)


def worst_case_l1_enumeration(
    p: Sequence[Fraction], losses: Sequence[Fraction], radius: Fraction
) -> Fraction:
    """Return the same maximum by exact vertex enumeration of the linear program.

    Variables ``(u, v, w, s) >= 0`` with ``q = p + u - v``: ``sum u - sum v =
    0``, ``sum u + sum v + s = radius``, ``v_i + w_i = p_i`` (so ``q >= 0``).
    """
    n = len(p)
    cols = 3 * n + 1
    rows = []
    rhs = []
    rows.append([Q(1)] * n + [Q(-1)] * n + [Q(0)] * n + [Q(0)])
    rhs.append(Q(0))
    rows.append([Q(1)] * n + [Q(1)] * n + [Q(0)] * n + [Q(1)])
    rhs.append(Fraction(radius))
    for i in range(n):
        row = [Q(0)] * cols
        row[n + i] = Q(1)
        row[2 * n + i] = Q(1)
        rows.append(row)
        rhs.append(Fraction(p[i]))
    objective = list(losses) + [-loss for loss in losses] + [Q(0)] * (n + 1)
    value, _ = lp_maximum_by_enumeration(objective, rows, rhs)
    return dot(p, losses) + value


def mi_56() -> dict[str, object]:
    """MI-56: total-variation (L1) ambiguity, ``p = (1/2, 1/2)``, ``L = (0, 10)``.

    Radius convention: ``||q - p||_1 <= rho`` (the total-variation distance
    is ``||q - p||_1 / 2``, so the TV radius ``rho/2``). Proof of the greedy
    rule: write ``q = p + u - v`` with ``u, v >= 0`` of disjoint support;
    ``sum u = sum v = s`` and ``||q - p||_1 = 2 s <= rho``, so at most mass
    ``rho/2`` is moved. ``q'L = p'L + u'L - v'L``; for a fixed ``s`` the
    gain is largest when all added mass goes to an atom of maximal loss and
    all removed mass comes from atoms of smallest loss (an exchange
    argument: moving mass from an atom with loss ``l_a`` to one with ``l_b``
    changes the value by ``l_b - l_a``); the removable mass of an atom is
    bounded by its weight. Values: ``rho = 0``: 5; ``rho = 2/5``: move
    ``1/5``, ``q = (3/10, 7/10)`` and ``7``; ``rho = 1``: move 1/2, ``q =
    (0, 1)``, value 10 (``||q - p||_1 = 1``). The greedy answer is checked
    against an exact vertex enumeration of the linear program on several
    small cases, including ties and zero-weight atoms.
    """
    p = vec([Q(1, 2), Q(1, 2)])
    losses = vec([0, 10])
    results = {}
    for radius in (Q(0), Q(2, 5), Q(1), Q(2)):
        q, value = worst_case_l1_greedy(p, losses, radius)
        assert value == worst_case_l1_enumeration(p, losses, radius)
        results[radius] = (q, value)
    assert results[Q(2, 5)] == (vec([Q(3, 10), Q(7, 10)]), 7)
    assert results[Q(0)][1] == 5 and results[Q(1)][1] == 10 and results[Q(2)][1] == 10
    cases = []
    for pp, ll, rr in (
        (vec([Q(1, 4)] * 4), vec([0, 1, 4, 10]), Q(1, 2)),
        (vec([Q(1, 2), Q(1, 4), Q(1, 4)]), vec([1, 1, 5]), Q(1, 2)),
        (vec([Q(1, 3), Q(1, 3), Q(1, 3)]), vec([2, 2, 2]), Q(1, 2)),
        (vec([Q(3, 5), Q(2, 5), 0]), vec([0, 3, 9]), Q(4, 5)),
        (vec([Q(1, 10), Q(2, 5), Q(1, 2)]), vec([7, 1, 7]), Q(3, 10)),
    ):
        greedy = worst_case_l1_greedy(pp, ll, rr)[1]
        assert greedy == worst_case_l1_enumeration(pp, ll, rr)
        cases.append((pp, ll, rr, greedy))
    return {
        "id": "MI-56",
        "p": p,
        "losses": losses,
        "l1_radius": Q(2, 5),
        "tv_radius_equivalent": Q(1, 5),
        "worst_q": results[Q(2, 5)][0],
        "worst_value": results[Q(2, 5)][1],
        "radius_zero_value": Q(5),
        "radius_one_q": results[Q(1)][0],
        "radius_one_value": Q(10),
        "enumerated_cases": tuple(cases),
        "greedy": worst_case_l1_greedy,
        "enumeration": worst_case_l1_enumeration,
    }


def kl_divergence_decimal(q: Sequence[Decimal], p: Sequence[Decimal]) -> Decimal:
    """Return ``sum q_i ln(q_i/p_i)`` with the convention ``0 ln 0 = 0``."""
    total = Decimal(0)
    for qi, pi in zip(q, p, strict=True):
        if qi > 0:
            total += qi * (qi / pi).ln()
    return total


def kl_tilted_weights(
    p: Sequence[Decimal], losses: Sequence[Decimal], eta: Decimal
) -> tuple[Decimal, ...]:
    """Return ``q_i = p_i exp(L_i/eta) / sum_j p_j exp(L_j/eta)`` (shifted by max)."""
    top = max(losses)
    weights = [pi * ((li - top) / eta).exp() for pi, li in zip(p, losses, strict=True)]
    total = sum(weights, Decimal(0))
    return tuple(w / total for w in weights)


def kl_worst_case(
    p: Sequence[Fraction], losses: Sequence[Fraction], rho: Decimal
) -> dict[str, object]:
    """Return the KL-ball worst case by bisection on the tilt, 60 digits.

    The optimizer of ``max q'L`` subject to ``KL(q||p) <= rho`` is the
    exponential tilt ``q_i(eta) proportional to p_i exp(L_i/eta)`` (Lagrange
    condition) with ``eta`` chosen so that ``KL(q(eta)||p) = rho``; ``KL`` is
    decreasing in ``eta``, so bisection applies. The dual value ``eta rho +
    eta ln sum p_i exp(L_i/eta)`` at that ``eta`` equals ``q'L`` (strong
    duality), which is returned as the gap.
    """
    with localcontext() as ctx:
        ctx.prec = _PRECISION + 20
        pd = tuple(Decimal(x.numerator) / Decimal(x.denominator) for x in p)
        ld = tuple(Decimal(x.numerator) / Decimal(x.denominator) for x in losses)
        mean = sum((pi * li for pi, li in zip(pd, ld, strict=True)), Decimal(0))
        if rho == 0:
            return {
                "q": pd,
                "value": mean,
                "eta": Decimal("Infinity"),
                "dual_gap": Decimal(0),
            }
        lo, hi = Decimal(10) ** -6, Decimal(10) ** 6
        for _ in range(400):
            mid = (lo * hi).sqrt()
            q = kl_tilted_weights(pd, ld, mid)
            if kl_divergence_decimal(q, pd) > rho:
                lo = mid
            else:
                hi = mid
        eta = (lo * hi).sqrt()
        q = kl_tilted_weights(pd, ld, eta)
        value = sum((qi * li for qi, li in zip(q, ld, strict=True)), Decimal(0))
        top = max(ld)
        log_sum = (
            top / eta
            + sum(
                (pi * ((li - top) / eta).exp() for pi, li in zip(pd, ld, strict=True)),
                Decimal(0),
            ).ln()
        )
        dual = eta * rho + eta * log_sum
        return {"q": q, "value": value, "eta": eta, "dual_gap": dual - value}


def kl_worst_case_two_point(
    p1: Fraction, loss_low: Fraction, loss_high: Fraction, rho: Decimal
) -> tuple[Decimal, Decimal]:
    """Return ``(q_high, value)`` of a two-atom problem by direct bisection on ``q``.

    The second route: ``KL((1 - q, q) || (1 - p2, p2))`` is increasing in
    ``q`` for ``q > p2``, so bisect ``q`` on ``[p2, 1]``.
    """
    with localcontext() as ctx:
        ctx.prec = _PRECISION + 20
        p_high = Decimal(1) - Decimal(p1.numerator) / Decimal(p1.denominator)
        p_low = 1 - p_high
        lo, hi = p_high, Decimal(1)
        for _ in range(300):
            mid = (lo + hi) / 2
            kl = kl_divergence_decimal((1 - mid, mid), (p_low, p_high))
            if kl > rho:
                hi = mid
            else:
                lo = mid
        q_high = (lo + hi) / 2
        value = (1 - q_high) * Decimal(loss_low.numerator) / Decimal(
            loss_low.denominator
        ) + q_high * Decimal(loss_high.numerator) / Decimal(loss_high.denominator)
        return q_high, value


def mi_57() -> dict[str, object]:
    """MI-57: KL ambiguity, ``p = (1/2, 1/2)``, ``L = (0, 10)``.

    Primal: ``max q'L`` subject to ``KL(q||p) <= rho``. The Lagrange
    condition gives the tilt ``q_i proportional to p_i exp(L_i/eta)``; the dual
    is ``inf_(eta > 0) eta rho + eta ln sum p_i exp(L_i/eta)`` (convex duality,
    classical, not read in a source here: checked numerically below by
    computing the primal by two independent bisections and the dual at the
    tilt). Limits: ``rho = 0`` gives ``E_p L = 5``; ``rho = ln 2`` (the
    largest ``KL(q||p)`` for the second atom, ``q = (0, 1)``) gives the maximum
    loss 10; a constant loss gives that constant for every ``rho``. A zero
    weight ``p_i = 0`` forces ``q_i = 0`` (``KL`` is infinite otherwise):
    the support is fixed, or the input is refused.
    """
    p = vec([Q(1, 2), Q(1, 2)])
    losses = vec([0, 10])
    out: dict[str, object] = {"id": "MI-57", "p": p, "losses": losses}
    cases = {}
    for label, rho in (
        ("quarter", Decimal("0.25")),
        ("tenth", Decimal("0.1")),
        ("half", Decimal("0.5")),
    ):
        primal = kl_worst_case(p, losses, rho)
        q_high, value2 = kl_worst_case_two_point(Q(1, 2), Q(0), Q(10), rho)
        assert abs(primal["value"] - value2) < Decimal(10) ** -40  # type: ignore[operator]
        assert abs(primal["dual_gap"]) < Decimal(10) ** -40  # type: ignore[arg-type]
        cases[label] = {
            "rho_float": float(rho),
            "value_float": to_float(primal["value"]),  # type: ignore[arg-type]
            "q_high_float": to_float(q_high),
            "eta_float": to_float(primal["eta"]),  # type: ignore[arg-type]
            "kl_of_q_float": to_float(
                kl_divergence_decimal(primal["q"], (Decimal("0.5"), Decimal("0.5")))  # type: ignore[arg-type]
            ),
        }
    out["cases"] = cases
    out["rho_zero_value"] = Q(5)
    with localcontext() as ctx:
        ctx.prec = _PRECISION + 20
        out["rho_max"] = to_float(Decimal(2).ln())
    # The limit rho -> ln 2: the value approaches 10 from below.
    near = kl_worst_case_two_point(
        Q(1, 2), Q(0), Q(10), Decimal(2).ln() - Decimal(10) ** -12
    )
    assert Decimal(10) - near[1] < Decimal("1e-5") and near[1] < 10
    out["near_max_value_float"] = to_float(near[1])
    constant = kl_worst_case(vec([Q(1, 4), Q(3, 4)]), vec([7, 7]), Decimal("0.3"))
    assert abs(constant["value"] - 7) < Decimal(10) ** -40  # type: ignore[operator]
    out["constant_loss_value"] = Q(7)
    out["worst_case_decimal"] = kl_worst_case
    out["two_point_decimal"] = kl_worst_case_two_point
    return out


def mi_58() -> dict[str, object]:
    """MI-58: zero-failure sample size, ``delta = 0.05``, ``eps = 10^-3``.

    With ``n`` trials and no failure the one-sided Clopper-Pearson upper
    bound at confidence ``1 - delta`` is ``p_u = 1 - delta^(1/n)`` (it solves
    ``(1 - p)^n = delta``). ``p_u <= eps`` iff ``n >= ln(delta)/ln(1 -
    eps)``. ``ln 0.05 = -2.99573...`` and ``ln 0.999 = -0.00100050...``, the
    quotient is ``2994.234...``, so the least ``n`` is 2995. At ``n = 2994`` the
    bound is ``1.0000...e-3 > eps`` (requirement fails, by a hair) and at
    ``n = 2995`` it is below ``eps``. The probability of zero failures when
    ``p = eps`` is ``(1 - eps)^n``: 0.0500... above ``delta`` at 2994 and
    below at 2995, consistent with the coverage of the procedure. Values are
    60-digit ``decimal`` evaluations.
    """
    with localcontext() as ctx:
        ctx.prec = _PRECISION
        delta, eps = Decimal("0.05"), Decimal("0.001")
        needed = delta.ln() / (1 - eps).ln()
        out_bounds = {}
        for n in (2994, 2995):
            upper = 1 - (delta.ln() / n).exp()
            out_bounds[n] = {
                "upper_bound_float": to_float(upper),
                "meets_requirement": upper <= eps,
                "zero_failure_probability_at_eps_float": to_float((1 - eps) ** n),
                "zero_failure_probability_above_delta": (1 - eps) ** n > delta,
            }
        smallest = int(needed.to_integral_value(rounding="ROUND_CEILING"))
    assert smallest == 2995
    assert not out_bounds[2994]["meets_requirement"]
    assert out_bounds[2995]["meets_requirement"]
    return {
        "id": "MI-58",
        "confidence": Q(19, 20),
        "delta": Q(1, 20),
        "epsilon": Q(1, 1000),
        "smallest_n": smallest,
        "real_valued_threshold_float": to_float(needed),
        "bounds": out_bounds,
    }


#: Identifier to producer function.
FIXTURES: dict[str, Callable[[], dict[str, object]]] = {
    f"MI-{k:02d}": globals()[f"mi_{k:02d}"] for k in range(1, 59)
}


def fixture(identifier: str) -> dict[str, object]:
    """Return a fresh copy of the data of one fixture.

    Raises:
        KeyError: If the identifier is not one of ``MI-01 .. MI-58``.

    """
    return FIXTURES[identifier]()
