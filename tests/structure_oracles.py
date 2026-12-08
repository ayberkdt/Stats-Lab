"""Independent reference ("oracle") for truncated series and sparse differentiation.

Everything here is derived from the mathematics alone and uses only the
standard library; the module imports nothing from ``uncertis``, NumPy, SciPy,
mpmath or SymPy (a test parses this file to check that). Rational values are
exact ``fractions.Fraction`` numbers. The code is written for clarity: the
plainest loop that states the definition is preferred to a fast one.

Part A  exact truncated polynomial arithmetic. A polynomial is a ``dict`` that
        maps an exponent tuple (one exponent per variable) to its nonzero
        coefficient; an absent key is a zero coefficient. "Truncated at order
        p" means that every term of total degree greater than p is dropped.
Part B  brute-force graph-coloring validators and structural references for
        sparse automatic differentiation.
Part C  verification problems with hand-derived sparsity and exact derivatives.
Part D  small deterministic generators (a linear congruential generator, so
        that the fixtures are identical on every platform).

Conventions of Part C: a problem function ``function(x, lib)`` takes a
sequence ``x`` of numbers that support ``+``, ``-``, ``*``, ``/`` (where the
formula divides), ``**`` with an ``int`` exponent and mixing with ``int`` and
``Fraction`` constants; ``lib`` offers ``exp``, ``sin`` and ``cos`` and is used
only by the transcendental problems. A polynomial problem never touches
``lib``, so it can be evaluated on ``Fraction`` points (exact) or on a
truncated-polynomial number type.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

Poly = dict[tuple[int, ...], Any]
Rows = list[list[int]]
Graph = list[set[int]]

# ---------------------------------------------------------------------------
# Part A: exact truncated polynomial arithmetic
# ---------------------------------------------------------------------------


def _dimension_of(*polys: Poly) -> int | None:
    """Return the number of variables read from the first key found, or None."""
    for p in polys:
        for key in p:
            return len(key)
    return None


def _mul_any(value: Any, fraction: Fraction) -> Any:
    """Return ``value * fraction`` without relying on ``value`` knowing Fraction.

    A ``Fraction`` is split into an integer numerator and denominator, so the
    product needs only ``int`` multiplication and division from ``value``. For
    a ``Fraction`` or a float the result is the ordinary product.
    """
    if fraction.denominator == 1:
        return value * fraction.numerator
    return (value * fraction.numerator) / fraction.denominator


def poly_clean(p: Poly) -> Poly:
    """Return a copy of ``p`` without its zero coefficients."""
    return {key: value for key, value in p.items() if value != 0}


def poly_const(dimension: int, value: Any) -> Poly:
    """Return the constant polynomial ``value`` in ``dimension`` variables."""
    coefficient = Fraction(value)
    if coefficient == 0:
        return {}
    return {(0,) * dimension: coefficient}


def poly_var(dimension: int, index: int, center: Any = 0) -> Poly:
    """Return the polynomial ``center + x_index`` in ``dimension`` variables."""
    unit = tuple(1 if i == index else 0 for i in range(dimension))
    return poly_clean({(0,) * dimension: Fraction(center), unit: Fraction(1)})


def poly_add(p: Poly, q: Poly) -> Poly:
    """Return the sum ``p + q``."""
    out: Poly = dict(p)
    for key, value in q.items():
        out[key] = out.get(key, 0) + value
    return poly_clean(out)


def poly_scale(p: Poly, c: Any) -> Poly:
    """Return the polynomial ``c * p`` for a rational scalar ``c``."""
    factor = Fraction(c)
    return poly_clean({key: value * factor for key, value in p.items()})


def poly_sub(p: Poly, q: Poly) -> Poly:
    """Return the difference ``p - q``."""
    return poly_add(p, poly_scale(q, -1))


def poly_mul(p: Poly, q: Poly, order: int) -> Poly:
    """Return the schoolbook product ``p * q`` truncated at total degree ``order``.

    The product of ``c_a x^a`` and ``d_b x^b`` is ``c_a d_b x^(a+b)``; the
    result is the sum over all pairs of terms, and a pair whose total degree
    ``|a| + |b|`` exceeds ``order`` is dropped.
    """
    out: Poly = {}
    for a, ca in p.items():
        for b, cb in q.items():
            if sum(a) + sum(b) > order:
                continue
            key = tuple(x + y for x, y in zip(a, b, strict=True))
            out[key] = out.get(key, 0) + ca * cb
    return poly_clean(out)


def poly_pow(p: Poly, n: int, order: int, dimension: int | None = None) -> Poly:
    """Return ``p**n`` (integer ``n >= 0``) by repeated multiplication.

    ``dimension`` is needed only when ``p`` is the zero polynomial and ``n`` is
    zero (the exponent tuple of the constant ``1`` has to be known).
    """
    if n < 0:
        raise ValueError("poly_pow needs a nonnegative integer exponent")
    d = dimension if dimension is not None else _dimension_of(p)
    if d is None:
        if n == 0:
            raise ValueError("the dimension of 0**0 cannot be inferred")
        return {}
    result = poly_const(d, 1)
    for _ in range(n):
        result = poly_mul(result, p, order)
    return result


def poly_inverse(p: Poly, order: int) -> Poly:
    """Return ``1/p`` truncated at ``order`` for a nonzero constant term ``c0``.

    Write ``p = c0 + n`` with ``n`` free of a constant term. Then
    ``1/p = (1/c0) * 1/(1 + n/c0) = (1/c0) * sum_k (-n/c0)^k`` (geometric
    series). ``n^k`` has no term of degree below ``k``, so the terms with
    ``k > order`` vanish after truncation and the sum is finite.
    """
    d = _dimension_of(p)
    if d is None:
        raise ValueError("the zero polynomial has no inverse")
    zero = (0,) * d
    c0 = Fraction(p.get(zero, 0))
    if c0 == 0:
        raise ValueError("the constant term must be nonzero")
    nilpotent = {key: value for key, value in p.items() if key != zero}
    ratio = poly_scale(nilpotent, -1 / c0)
    term = poly_const(d, 1)
    total: Poly = {}
    for _ in range(order + 1):
        total = poly_add(total, term)
        term = poly_mul(term, ratio, order)
    return poly_scale(total, 1 / c0)


def poly_div(p: Poly, q: Poly, order: int) -> Poly:
    """Return the quotient ``p / q`` truncated at ``order`` (``q`` has ``c0 != 0``)."""
    return poly_mul(p, poly_inverse(q, order), order)


def poly_compose(
    outer: Poly,
    inners: Sequence[Poly],
    order: int,
    dimension: int | None = None,
) -> Poly:
    """Substitute ``inners[i]`` for variable ``i`` of ``outer``, truncated at ``order``.

    ``outer`` is a polynomial in ``len(inners)`` variables, the ``inners`` are
    polynomials in ``d`` variables. Each monomial ``c * y_0^a_0 ... y_m^a_m``
    of ``outer`` becomes ``c * prod_i inners[i]^a_i`` and the results are
    added. ``dimension`` (the ``d``) is read from the inner polynomials unless
    it is given.
    """
    d = dimension if dimension is not None else _dimension_of(*inners)
    if d is None:
        raise ValueError("the dimension of the result cannot be inferred")
    result: Poly = {}
    for alpha, c in outer.items():
        if len(alpha) != len(inners):
            raise ValueError("outer has a different number of variables")
        term = poly_const(d, 1)
        for i, a in enumerate(alpha):
            term = poly_mul(term, poly_pow(inners[i], a, order, d), order)
        result = poly_add(result, poly_scale(term, c))
    return result


def poly_derivative(p: Poly, index: int) -> Poly:
    """Return ``d p / d x_index``: ``c x^alpha`` becomes ``alpha_i c x^(alpha-e_i)``."""
    out: Poly = {}
    for alpha, c in p.items():
        if alpha[index] > 0:
            key = tuple(a - 1 if i == index else a for i, a in enumerate(alpha))
            out[key] = alpha[index] * c
    return poly_clean(out)


def poly_integral(p: Poly, index: int, order: int) -> Poly:
    """Return the antiderivative in ``x_index`` that vanishes at ``x_index = 0``.

    ``c x^alpha`` becomes ``c / (alpha_i + 1) x^(alpha + e_i)``; terms whose
    total degree exceeds ``order`` are dropped.
    """
    out: Poly = {}
    for alpha, c in p.items():
        key = tuple(a + 1 if i == index else a for i, a in enumerate(alpha))
        if sum(key) <= order:
            out[key] = Fraction(c) / (alpha[index] + 1)
    return poly_clean(out)


def poly_eval(p: Poly, point: Sequence[Any]) -> Fraction:
    """Return ``p(point)`` exactly, with ``0**0 = 1``."""
    values = [Fraction(v) for v in point]
    total = Fraction(0)
    for alpha, c in p.items():
        term = Fraction(c)
        for v, a in zip(values, alpha, strict=True):
            term *= v**a
        total += term
    return total


def raw_partial(p: Poly, alpha: Sequence[int]) -> Fraction:
    """Return the partial derivative ``d^alpha p`` at the origin.

    The coefficient of ``x^alpha`` in a Taylor expansion is ``d^alpha p(0) /
    alpha!`` with ``alpha! = prod(alpha_i!)``, so ``d^alpha p(0) = alpha! *
    p[alpha]``.
    """
    factorial = 1
    for a in alpha:
        factorial *= math.factorial(a)
    return Fraction(p.get(tuple(alpha), 0)) * factorial


def poly_from_univariate_taylor(
    taylor: Sequence[Any], inner: Poly, order: int
) -> dict[tuple[int, ...], Any]:
    """Return the coefficients of ``g(inner)`` truncated at ``order``.

    ``taylor[k] = g^(k)(c0) / k!`` with ``c0`` the constant term of ``inner``,
    so ``g(inner) = sum_k taylor[k] * (inner - c0)^k``. The entries of
    ``taylor`` may be of any numeric type that can be multiplied by an integer
    and divided by an integer (for example an ``mpmath.mpf``). The returned
    dict maps an exponent tuple to the accumulated value, with no cleaning.
    """
    d = _dimension_of(inner)
    if d is None:
        d = 0
    zero = (0,) * d
    nilpotent = {key: value for key, value in inner.items() if key != zero}
    power = poly_const(d, 1)
    out: dict[tuple[int, ...], Any] = {}
    for k in range(min(order, len(taylor) - 1) + 1):
        for key, value in power.items():
            contribution = _mul_any(taylor[k], Fraction(value))
            out[key] = out[key] + contribution if key in out else contribution
        power = poly_mul(power, nilpotent, order)
    return out


def monomial_count(dimension: int, order: int) -> int:
    """Return the number of exponent tuples of total degree <= order, C(d+p, p).

    Stars and bars: the tuples of ``d`` nonnegative integers with sum at most
    ``p`` correspond to the tuples with sum exactly ``p`` in ``d + 1`` slots.
    """
    return math.comb(dimension + order, order)


def graded_exponents(dimension: int, order: int) -> list[tuple[int, ...]]:
    """Return every exponent tuple of total degree <= order in graded order.

    Sorted by total degree, then within one degree by reverse lexicographic
    order (first exponent decreasing, ties by the second, and so on); for two
    variables, degree 2: (2, 0), (1, 1), (0, 2). Brute force: all tuples with
    entries in ``0..order`` are generated and filtered and sorted.
    """
    tuples = [
        e
        for e in itertools.product(range(order + 1), repeat=dimension)
        if sum(e) <= order
    ]
    return sorted(tuples, key=lambda e: (sum(e), tuple(-a for a in e)))


def geometric_2d(a: Any, b: Any, order: int) -> Poly:
    """Return the Taylor coefficients at the origin of ``1/(1 - a x - b y)``.

    With ``t = a x + b y`` the geometric series is ``sum_k t^k`` and the
    binomial theorem gives ``t^k = sum_{i+j=k} C(k, i) a^i b^j x^i y^j``, so
    the coefficient of ``x^i y^j`` is ``C(i+j, i) a^i b^j``.
    """
    fa, fb = Fraction(a), Fraction(b)
    out: Poly = {}
    for i in range(order + 1):
        for j in range(order + 1 - i):
            out[(i, j)] = math.comb(i + j, i) * fa**i * fb**j
    return poly_clean(out)


def binomial_power(n: int, dimension: int, order: int) -> Poly:
    """Return ``(1 + x_1 + ... + x_d)^n`` (integer ``n >= 0``) truncated at ``order``.

    The multinomial theorem with the slot ``1`` of exponent ``k0``: the
    coefficient of ``x^alpha`` is ``n! / (k0! alpha_1! ... alpha_d!)`` with
    ``k0 = n - |alpha|``, and it is zero when ``|alpha| > n``.
    """
    if n < 0:
        raise ValueError("n must be nonnegative")
    out: Poly = {}
    for alpha in graded_exponents(dimension, order):
        s = sum(alpha)
        if s > n:
            continue
        denominator = math.factorial(n - s)
        for a in alpha:
            denominator *= math.factorial(a)
        out[alpha] = Fraction(math.factorial(n), denominator)
    return poly_clean(out)


def exp_linear_rational_part(weights: Sequence[Any], order: int) -> Poly:
    """Return the Taylor coefficients at the origin of ``exp(w . x)``.

    ``exp(w . x) = prod_i exp(w_i x_i) = prod_i sum_a (w_i x_i)^a / a!``, so the
    coefficient of ``x^alpha`` is ``prod_i w_i^alpha_i / alpha_i!``.
    """
    ws = [Fraction(w) for w in weights]
    out: Poly = {}
    for alpha in graded_exponents(len(ws), order):
        coefficient = Fraction(1)
        for w, a in zip(ws, alpha, strict=True):
            coefficient *= w**a / math.factorial(a)
        out[alpha] = coefficient
    return poly_clean(out)


def _perfect_matchings(items: list[int]) -> list[list[tuple[int, int]]]:
    """Return every perfect matching of a list with an even number of items."""
    if not items:
        return [[]]
    first, rest = items[0], items[1:]
    matchings: list[list[tuple[int, int]]] = []
    for k, partner in enumerate(rest):
        remaining = rest[:k] + rest[k + 1 :]
        for m in _perfect_matchings(remaining):
            matchings.append([(first, partner), *m])
    return matchings


def isserlis_moment(
    alpha: Sequence[int], covariance: Sequence[Sequence[Fraction]]
) -> Fraction:
    """Return ``E[prod x_i^alpha_i]`` for a zero-mean Gaussian (Isserlis theorem).

    The moment is the sum, over all perfect matchings of the multiset of
    indices (index ``i`` repeated ``alpha_i`` times), of the product of the
    covariances of the matched pairs; it is zero for an odd total degree.
    """
    indices = [i for i, a in enumerate(alpha) for _ in range(a)]
    if len(indices) % 2 == 1:
        return Fraction(0)
    total = Fraction(0)
    for matching in _perfect_matchings(list(range(len(indices)))):
        product = Fraction(1)
        for p, q in matching:
            product *= Fraction(covariance[indices[p]][indices[q]])
        total += product
    return total


# ---------------------------------------------------------------------------
# Part B: graph coloring validators and structural references
# ---------------------------------------------------------------------------


def column_intersection_graph(rows: Rows, n: int) -> Graph:
    """Return the graph on columns where j ~ k iff some row contains both."""
    adjacency: Graph = [set() for _ in range(n)]
    for row in rows:
        for j, k in itertools.combinations(row, 2):
            if j != k:
                adjacency[j].add(k)
                adjacency[k].add(j)
    return adjacency


def row_intersection_graph(rows: Rows, n: int) -> Graph:
    """Return the graph on rows where r ~ s iff rows r and s share a column."""
    m = len(rows)
    adjacency: Graph = [set() for _ in range(m)]
    for r in range(m):
        for s in range(r + 1, m):
            if any(c in rows[s] for c in rows[r]):
                adjacency[r].add(s)
                adjacency[s].add(r)
    if any(c < 0 or c >= n for row in rows for c in row):
        raise ValueError("a column index is out of range")
    return adjacency


def adjacency_graph(rows: Rows) -> Graph:
    """Return the graph of a symmetric square pattern: i ~ j iff j in rows[i], i != j.

    Raises ``ValueError`` if the pattern is not symmetric.
    """
    size = len(rows)
    for i in range(size):
        for j in rows[i]:
            if j < 0 or j >= size or i not in rows[j]:
                raise ValueError("the pattern is not symmetric")
    return [{j for j in rows[i] if j != i} for i in range(size)]


def is_proper_coloring(adjacency: Graph, colors: Sequence[int]) -> bool:
    """Return True iff adjacent vertices have different colors (distance-1)."""
    if len(colors) != len(adjacency) or any(c < 0 for c in colors):
        return False
    return all(
        colors[u] != colors[v] for u in range(len(adjacency)) for v in adjacency[u]
    )


def is_structurally_orthogonal_partition(
    rows: Rows, n: int, colors: Sequence[int]
) -> bool:
    """Return True iff no row contains two columns of the same color."""
    if len(colors) != n or any(c < 0 for c in colors):
        return False
    for row in rows:
        seen: set[int] = set()
        for j in row:
            if colors[j] in seen:
                return False
            seen.add(colors[j])
    return True


def is_distance2_coloring(adjacency: Graph, colors: Sequence[int]) -> bool:
    """Return True iff distinct vertices at distance <= 2 have different colors."""
    if len(colors) != len(adjacency) or any(c < 0 for c in colors):
        return False
    for u in range(len(adjacency)):
        reach = set(adjacency[u])
        for v in adjacency[u]:
            reach |= adjacency[v]
        reach.discard(u)
        if any(colors[u] == colors[v] for v in reach):
            return False
    return True


def is_star_coloring(adjacency: Graph, colors: Sequence[int]) -> bool:
    """Return True iff the coloring is proper and no 4-vertex path is bicolored.

    Every path v1-v2-v3-v4 (distinct vertices, consecutive ones adjacent) must
    use at least three colors.
    """
    if not is_proper_coloring(adjacency, colors):
        return False
    for v2 in range(len(adjacency)):
        for v3 in adjacency[v2]:
            for v1 in adjacency[v2] - {v3}:
                for v4 in adjacency[v3] - {v2, v1}:
                    if len({colors[v1], colors[v2], colors[v3], colors[v4]}) < 3:
                        return False
    return True


def _is_forest(adjacency: Graph, vertices: set[int]) -> bool:
    """Return True iff the subgraph induced by ``vertices`` has no cycle.

    A graph is a forest iff ``edges == vertices - components``.
    """
    edges = sum(len(adjacency[v] & vertices) for v in vertices) // 2
    unseen = set(vertices)
    components = 0
    while unseen:
        components += 1
        stack = [unseen.pop()]
        while stack:
            v = stack.pop()
            for w in adjacency[v] & unseen:
                unseen.discard(w)
                stack.append(w)
    return edges == len(vertices) - components


def is_acyclic_coloring(adjacency: Graph, colors: Sequence[int]) -> bool:
    """Return True iff the coloring is proper and every cycle has >= 3 colors.

    Equivalent test: for every pair of colors the subgraph induced by the
    vertices of those two colors is a forest.
    """
    if not is_proper_coloring(adjacency, colors):
        return False
    used = sorted(set(colors))
    for a, b in itertools.combinations(used, 2):
        vertices = {v for v, c in enumerate(colors) if c in (a, b)}
        if not _is_forest(adjacency, vertices):
            return False
    return True


def chromatic_number(adjacency: Graph) -> int:
    """Return the chromatic number by exhaustive search (at most 12 vertices)."""
    n = len(adjacency)
    if n > 12:
        raise ValueError("chromatic_number is only for graphs of at most 12 vertices")
    if n == 0:
        return 0

    def extend(assigned: list[int], k: int) -> bool:
        """Return True iff the partial coloring extends to a k-coloring."""
        v = len(assigned)
        if v == n:
            return True
        # a new color is at most one above the largest used: symmetry only
        limit = min(k, max(assigned, default=-1) + 2)
        for c in range(limit):
            if all(assigned[u] != c for u in adjacency[v] if u < v):
                if extend([*assigned, c], k):
                    return True
        return False

    for k in range(1, n + 1):
        if extend([], k):
            return k
    return n  # pragma: no cover - k = n always succeeds


def dense_jacobian_from_compressed_columns(
    rows: Rows, n: int, colors: Sequence[int], compressed: Sequence[Sequence[Any]]
) -> list[list[Any]]:
    """Return the dense Jacobian recovered directly from compressed columns.

    ``compressed[i][c]`` is the sum of ``J[i][j]`` over the columns ``j`` of
    color ``c``. When no row holds two columns of one color, the entry
    ``J[i][j]`` of a structural position is ``compressed[i][colors[j]]``; every
    other entry is the integer zero.
    """
    dense: list[list[Any]] = [[0] * n for _ in rows]
    for i, row in enumerate(rows):
        for j in row:
            dense[i][j] = compressed[i][colors[j]]
    return dense


def seed_matrix(
    colors: Sequence[int], number_of_colors: int | None = None
) -> list[list[int]]:
    """Return the ``n x p`` matrix ``S`` with ``S[j][c] = 1`` iff ``colors[j] == c``."""
    p = (
        number_of_colors
        if number_of_colors is not None
        else max(colors, default=-1) + 1
    )
    return [[1 if colors[j] == c else 0 for c in range(p)] for j in range(len(colors))]


def matmul(a: Sequence[Sequence[Any]], b: Sequence[Sequence[Any]]) -> list[list[Any]]:
    """Return the product of two lists-of-lists matrices (exact for Fractions)."""
    inner = len(b)
    columns = len(b[0]) if b else 0
    out: list[list[Any]] = []
    for row in a:
        if len(row) != inner:
            raise ValueError("the shapes do not match")
        out.append(
            [sum((row[k] * b[k][c] for k in range(inner)), 0) for c in range(columns)]
        )
    return out


# ---------------------------------------------------------------------------
# Part D: deterministic generators (declared before use by the problems)
# ---------------------------------------------------------------------------


class _Lcg:
    """A linear congruential generator, ``s -> (1103515245 s + 12345) mod 2**31``."""

    _A = 1103515245
    _C = 12345
    _M = 2**31

    def __init__(self, seed: int) -> None:
        """Mix the seed into a starting state and discard a few outputs."""
        self.state = (seed * 2654435761 + 40503) % self._M
        for _ in range(4):
            self._step()

    def _step(self) -> int:
        """Advance the state and return it."""
        self.state = (self._A * self.state + self._C) % self._M
        return self.state

    def below(self, bound: int) -> int:
        """Return an integer in ``0 .. bound - 1`` from the high bits."""
        return (self._step() >> 8) % bound


def seeded_rational_point(n: int, seed: int) -> list[Fraction]:
    """Return ``n`` values ``k/8`` with integer ``k`` in ``[-12, 12]``."""
    rng = _Lcg(seed)
    return [Fraction(rng.below(25) - 12, 8) for _ in range(n)]


def seeded_sparse_rows(m: int, n: int, per_row: int, seed: int) -> Rows:
    """Return ``m`` rows of ``min(per_row, n)`` distinct sorted columns."""
    rng = _Lcg(seed)
    count = min(per_row, n)
    rows: Rows = []
    for _ in range(m):
        pool = list(range(n))
        chosen: list[int] = []
        for _ in range(count):
            chosen.append(pool.pop(rng.below(len(pool))))
        rows.append(sorted(chosen))
    return rows


def seeded_graph(n: int, edges: int, seed: int) -> Graph:
    """Return the adjacency sets of a graph with ``edges`` distinct random edges."""
    pairs = list(itertools.combinations(range(n), 2))
    if edges > len(pairs):
        raise ValueError("too many edges for the number of vertices")
    rng = _Lcg(seed)
    adjacency: Graph = [set() for _ in range(n)]
    for _ in range(edges):
        i, j = pairs.pop(rng.below(len(pairs)))
        adjacency[i].add(j)
        adjacency[j].add(i)
    return adjacency


# ---------------------------------------------------------------------------
# Part C: verification problems
# ---------------------------------------------------------------------------


def _total(terms: Sequence[Any], like: Any) -> Any:
    """Return the sum of ``terms`` from the first term (``like * 0`` if empty)."""
    if not terms:
        return like * 0
    result = terms[0]
    for term in terms[1:]:
        result = result + term
    return result


class DiagonalProblem:
    """Diagonal Jacobian ``F_i = x_i^3 - (i+1) x_i`` (``m = n`` equations).

    Derivation: ``F_i`` depends on ``x_i`` only and ``dF_i/dx_i = 3 x_i^2 -
    (i+1)``. The pattern is the diagonal, also where ``3 x_i^2 = i + 1``.
    """

    def __init__(self, n: int) -> None:
        """Store the size."""
        self.n = n
        self.m = n

    def function(self, x: Sequence[Any], lib: Any = None) -> list[Any]:
        """Return ``F(x)``."""
        return [x[i] ** 3 - (i + 1) * x[i] for i in range(self.n)]

    def rows(self) -> Rows:
        """Return the structural pattern: row i holds column i."""
        return [[i] for i in range(self.n)]

    def jacobian(self, x: Sequence[Any]) -> dict[tuple[int, int], Any]:
        """Return ``{(i, i): 3 x_i^2 - (i+1)}``."""
        return {(i, i): 3 * x[i] ** 2 - (i + 1) for i in range(self.n)}


class TridiagonalProblem:
    """Broyden tridiagonal function, polynomial, ``m = n``.

    ``F_i = 3 x_i - 2 x_i^2 - x_{i-1} - 2 x_{i+1} + 1``, a neighbour outside
    ``0..n-1`` being dropped. Derivation: ``dF_i/dx_i = 3 - 4 x_i``,
    ``dF_i/dx_{i-1} = -1`` and ``dF_i/dx_{i+1} = -2``. The diagonal entry is
    structural although it vanishes at ``x_i = 3/4``.
    """

    def __init__(self, n: int) -> None:
        """Store the size."""
        self.n = n
        self.m = n

    def function(self, x: Sequence[Any], lib: Any = None) -> list[Any]:
        """Return ``F(x)``."""
        out = []
        for i in range(self.n):
            v = 3 * x[i] - 2 * x[i] ** 2 + 1
            if i > 0:
                v = v - x[i - 1]
            if i < self.n - 1:
                v = v - 2 * x[i + 1]
            out.append(v)
        return out

    def rows(self) -> Rows:
        """Return the tridiagonal pattern."""
        return [
            [j for j in (i - 1, i, i + 1) if 0 <= j < self.n] for i in range(self.n)
        ]

    def jacobian(self, x: Sequence[Any]) -> dict[tuple[int, int], Any]:
        """Return the three diagonals ``-1``, ``3 - 4 x_i``, ``-2``."""
        out: dict[tuple[int, int], Any] = {}
        for i in range(self.n):
            out[(i, i)] = 3 - 4 * x[i]
            if i > 0:
                out[(i, i - 1)] = 0 * x[i] - 1
            if i < self.n - 1:
                out[(i, i + 1)] = 0 * x[i] - 2
        return out


class BandedProblem:
    """Broyden banded function with bandwidths ``lower`` and ``upper``, ``m = n``.

    ``F_i = x_i (2 + 5 x_i^2) + 1 - sum_{j in J_i, j != i} x_j (1 + x_j)`` with
    ``J_i = [i - lower, i + upper]`` intersected with ``0..n-1``. Derivation:
    ``dF_i/dx_i = 2 + 15 x_i^2`` and, for ``j in J_i, j != i``,
    ``dF_i/dx_j = -(1 + 2 x_j)`` (zero at ``x_j = -1/2``, still structural).
    """

    def __init__(self, n: int, lower: int, upper: int) -> None:
        """Store the size and the bandwidths."""
        self.n = n
        self.m = n
        self.lower = lower
        self.upper = upper

    def _band(self, i: int) -> range:
        """Return the column range ``J_i``."""
        return range(max(0, i - self.lower), min(self.n - 1, i + self.upper) + 1)

    def function(self, x: Sequence[Any], lib: Any = None) -> list[Any]:
        """Return ``F(x)``."""
        out = []
        for i in range(self.n):
            v = x[i] * (2 + 5 * x[i] ** 2) + 1
            for j in self._band(i):
                if j != i:
                    v = v - x[j] * (1 + x[j])
            out.append(v)
        return out

    def rows(self) -> Rows:
        """Return the banded pattern."""
        return [list(self._band(i)) for i in range(self.n)]

    def jacobian(self, x: Sequence[Any]) -> dict[tuple[int, int], Any]:
        """Return ``2 + 15 x_i^2`` on the diagonal and ``-(1 + 2 x_j)`` off it."""
        out: dict[tuple[int, int], Any] = {}
        for i in range(self.n):
            for j in self._band(i):
                out[(i, j)] = 2 + 15 * x[i] ** 2 if i == j else -(1 + 2 * x[j])
        return out


class BlockDiagonalProblem:
    """Independent dense blocks, ``m = n = blocks * size``.

    In block ``b`` (variables ``y_0 .. y_{s-1}`` are ``x[b*s : (b+1)*s]``)
    ``F_r = y_r * S + (r+1) y_r^2`` with ``S = sum_c y_c``. Derivation:
    ``dF_r/dy_c = y_r`` for ``c != r`` and ``dF_r/dy_r = S + y_r + 2 (r+1)
    y_r = S + (2r + 3) y_r``. The off-diagonal entry vanishes at ``y_r = 0``
    but is structural.
    """

    def __init__(self, blocks: int, size: int) -> None:
        """Store the number of blocks and the block size."""
        self.blocks = blocks
        self.size = size
        self.n = blocks * size
        self.m = blocks * size

    def function(self, x: Sequence[Any], lib: Any = None) -> list[Any]:
        """Return ``F(x)``."""
        out = []
        for b in range(self.blocks):
            ys = list(x[b * self.size : (b + 1) * self.size])
            s = _total(ys, x[0])
            for r in range(self.size):
                out.append(ys[r] * s + (r + 1) * ys[r] ** 2)
        return out

    def rows(self) -> Rows:
        """Return the block-diagonal pattern with dense blocks."""
        return [
            list(range(b * self.size, (b + 1) * self.size))
            for b in range(self.blocks)
            for _ in range(self.size)
        ]

    def jacobian(self, x: Sequence[Any]) -> dict[tuple[int, int], Any]:
        """Return ``y_r`` off the diagonal and ``S + (2r+3) y_r`` on it."""
        out: dict[tuple[int, int], Any] = {}
        for b in range(self.blocks):
            base = b * self.size
            ys = list(x[base : base + self.size])
            s = _total(ys, x[0])
            for r in range(self.size):
                for c in range(self.size):
                    out[(base + r, base + c)] = (
                        s + (2 * r + 3) * ys[r] if r == c else ys[r]
                    )
        return out


class Bratu2DProblem:
    """Five-point Bratu residual on an ``nx * ny`` interior grid, ``m = n = nx*ny``.

    Row-major index map ``k = ix + nx * iy`` (``0 <= ix < nx``, ``0 <= iy <
    ny``), unit grid spacing, zero Dirichlet boundary (a neighbour outside the
    grid contributes nothing). ``F_k = 4 u_k - (sum of the in-range west, east,
    south, north neighbours) - lam * exp(u_k)``. Derivation: ``dF_k/du_k = 4 -
    lam exp(u_k)`` and ``dF_k/du_neighbour = -1``.
    """

    def __init__(self, nx: int, ny: int, lam: Any) -> None:
        """Store the grid shape and the parameter."""
        self.nx = nx
        self.ny = ny
        self.lam = lam
        self.n = nx * ny
        self.m = nx * ny

    def _neighbours(self, k: int) -> list[int]:
        """Return the in-range neighbours of grid point ``k``, sorted."""
        iy, ix = divmod(k, self.nx)
        out = []
        if iy > 0:
            out.append(k - self.nx)
        if ix > 0:
            out.append(k - 1)
        if ix < self.nx - 1:
            out.append(k + 1)
        if iy < self.ny - 1:
            out.append(k + self.nx)
        return out

    def function(self, x: Sequence[Any], lib: Any = math) -> list[Any]:
        """Return ``F(x)`` using ``lib.exp``."""
        out = []
        for k in range(self.n):
            v = 4 * x[k] - self.lam * lib.exp(x[k])
            for j in self._neighbours(k):
                v = v - x[j]
            out.append(v)
        return out

    def rows(self) -> Rows:
        """Return the five-point pattern."""
        return [sorted([k, *self._neighbours(k)]) for k in range(self.n)]

    def jacobian(self, x: Sequence[Any], lib: Any = math) -> dict[tuple[int, int], Any]:
        """Return ``4 - lam exp(u_k)`` on the diagonal and ``-1`` for neighbours."""
        out: dict[tuple[int, int], Any] = {}
        for k in range(self.n):
            out[(k, k)] = 4 - self.lam * lib.exp(x[k])
            for j in self._neighbours(k):
                out[(k, j)] = 0 * x[k] - 1
        return out


class ReactionDiffusionProblem:
    """Two interleaved species on a 1-D grid, ``m = n = 2 * cells``.

    ``u_c = x[2c]``, ``v_c = x[2c+1]``. The Laplacian of a species at cell ``c``
    is the sum over the existing neighbours ``c'`` of ``(w_{c'} - w_c)``: at an
    interior cell this is ``w_{c-1} - 2 w_c + w_{c+1}``; at an end cell the
    missing neighbour term is omitted and ``-2`` becomes ``-1``; with a single
    cell the Laplacian is zero. Brusselator-type reaction ``R_u = a - (b+1) u +
    u^2 v`` and ``R_v = b u - u^2 v``. Then ``F_{2c} = d_u Lap(u)_c + R_u`` and
    ``F_{2c+1} = d_v Lap(v)_c + R_v``.

    Derivation with ``nn`` the number of existing neighbours of cell ``c``:
    ``dF_{2c}/du_c = -d_u nn - (b+1) + 2 u v``, ``dF_{2c}/dv_c = u^2``,
    ``dF_{2c}/du_{c'} = d_u``; ``dF_{2c+1}/dv_c = -d_v nn - u^2``,
    ``dF_{2c+1}/du_c = b - 2 u v``, ``dF_{2c+1}/dv_{c'} = d_v``.
    """

    def __init__(self, cells: int, d_u: Any, d_v: Any, a: Any, b: Any) -> None:
        """Store the grid size and the parameters."""
        self.cells = cells
        self.d_u = d_u
        self.d_v = d_v
        self.a = a
        self.b = b
        self.n = 2 * cells
        self.m = 2 * cells

    def _nb(self, c: int) -> list[int]:
        """Return the existing neighbour cells of cell ``c``."""
        return [j for j in (c - 1, c + 1) if 0 <= j < self.cells]

    def function(self, x: Sequence[Any], lib: Any = None) -> list[Any]:
        """Return ``F(x)``."""
        out = []
        for c in range(self.cells):
            u, v = x[2 * c], x[2 * c + 1]
            lap_u = _total([x[2 * j] - u for j in self._nb(c)], u)
            lap_v = _total([x[2 * j + 1] - v for j in self._nb(c)], v)
            out.append(self.d_u * lap_u + (self.a - (self.b + 1) * u + u**2 * v))
            out.append(self.d_v * lap_v + (self.b * u - u**2 * v))
        return out

    def rows(self) -> Rows:
        """Return the pattern: own cell (both species) and the neighbours' species."""
        out: Rows = []
        for c in range(self.cells):
            own = [2 * c, 2 * c + 1]
            out.append(sorted(own + [2 * j for j in self._nb(c)]))
            out.append(sorted(own + [2 * j + 1 for j in self._nb(c)]))
        return out

    def jacobian(self, x: Sequence[Any]) -> dict[tuple[int, int], Any]:
        """Return the entries derived in the class docstring."""
        out: dict[tuple[int, int], Any] = {}
        for c in range(self.cells):
            u, v = x[2 * c], x[2 * c + 1]
            nn = len(self._nb(c))
            out[(2 * c, 2 * c)] = -self.d_u * nn - (self.b + 1) + 2 * u * v
            out[(2 * c, 2 * c + 1)] = u**2
            out[(2 * c + 1, 2 * c)] = self.b - 2 * u * v
            out[(2 * c + 1, 2 * c + 1)] = -self.d_v * nn - u**2
            for j in self._nb(c):
                out[(2 * c, 2 * j)] = self.d_u + 0 * u
                out[(2 * c + 1, 2 * j + 1)] = self.d_v + 0 * u
        return out


class MultipleShootingProblem:
    """Defects of explicit-Euler multiple shooting, ``m = 2N``, ``n = 3N + 2``.

    Unknowns ``[p_0, q_0, c_0, p_1, q_1, c_1, ..., p_{N-1}, q_{N-1}, c_{N-1},
    p_N, q_N]`` with ``N = intervals``: ``p_k = x[3k]``, ``q_k = x[3k+1]``,
    ``c_k = x[3k+2]``. Dynamics ``p' = q``, ``q' = -p^3 + c``; for ``k <
    N``: ``D_{2k} = p_{k+1} - p_k - h q_k`` and ``D_{2k+1} = q_{k+1} - q_k - h
    (-p_k^3 + c_k)``.

    Derivation: row ``2k`` has ``1`` at ``p_{k+1}``, ``-1`` at ``p_k`` and ``-h``
    at ``q_k``; row ``2k+1`` has ``1`` at ``q_{k+1}``, ``-1`` at ``q_k``,
    ``3 h p_k^2`` at ``p_k`` (structural, zero at ``p_k = 0``) and ``-h`` at
    ``c_k``.
    """

    def __init__(self, intervals: int, h: Any) -> None:
        """Store the number of intervals and the step."""
        self.intervals = intervals
        self.h = h
        self.n = 3 * intervals + 2
        self.m = 2 * intervals

    def function(self, x: Sequence[Any], lib: Any = None) -> list[Any]:
        """Return the defect vector."""
        out = []
        for k in range(self.intervals):
            p, q, c = x[3 * k], x[3 * k + 1], x[3 * k + 2]
            p1, q1 = x[3 * k + 3], x[3 * k + 4]
            out.append(p1 - p - self.h * q)
            out.append(q1 - q - self.h * (-(p**3) + c))
        return out

    def rows(self) -> Rows:
        """Return the pattern."""
        out: Rows = []
        for k in range(self.intervals):
            out.append(sorted([3 * k, 3 * k + 1, 3 * k + 3]))
            out.append(sorted([3 * k, 3 * k + 1, 3 * k + 2, 3 * k + 4]))
        return out

    def jacobian(self, x: Sequence[Any]) -> dict[tuple[int, int], Any]:
        """Return the entries derived in the class docstring."""
        out: dict[tuple[int, int], Any] = {}
        h = self.h
        for k in range(self.intervals):
            p = x[3 * k]
            out[(2 * k, 3 * k + 3)] = 1 + 0 * p
            out[(2 * k, 3 * k)] = -1 + 0 * p
            out[(2 * k, 3 * k + 1)] = -h + 0 * p
            out[(2 * k + 1, 3 * k + 4)] = 1 + 0 * p
            out[(2 * k + 1, 3 * k + 1)] = -1 + 0 * p
            out[(2 * k + 1, 3 * k)] = 3 * h * p**2
            out[(2 * k + 1, 3 * k + 2)] = -h + 0 * p
        return out


class SensorNetworkProblem:
    """Range residuals with a shared scale, ``m = len(edges)``, ``n = 2P + 1``.

    Unknowns ``[x_0, y_0, x_1, y_1, ..., x_{P-1}, y_{P-1}, g]`` (node ``i`` has
    columns ``2i`` and ``2i+1``; ``g`` is the last column ``2P``). Edge ``e =
    (i, j)``: ``r_e = g ((x_i - x_j)^2 + (y_i - y_j)^2) - 1``.

    Derivation with ``dx = x_i - x_j``, ``dy = y_i - y_j``: ``dr/dx_i = 2 g dx``,
    ``dr/dx_j = -2 g dx``, ``dr/dy_i = 2 g dy``, ``dr/dy_j = -2 g dy`` and
    ``dr/dg = dx^2 + dy^2``. The column of ``g`` is dense.
    """

    def __init__(self, positions_count: int, edges: Sequence[tuple[int, int]]) -> None:
        """Store the node count and the edges (``i != j`` for every edge)."""
        if any(i == j for i, j in edges):
            raise ValueError("an edge needs two distinct nodes")
        self.positions = positions_count
        self.edges = tuple(tuple(e) for e in edges)
        self.n = 2 * positions_count + 1
        self.m = len(self.edges)

    def function(self, x: Sequence[Any], lib: Any = None) -> list[Any]:
        """Return the residual vector."""
        g = x[2 * self.positions]
        out = []
        for i, j in self.edges:
            dx = x[2 * i] - x[2 * j]
            dy = x[2 * i + 1] - x[2 * j + 1]
            out.append(g * (dx**2 + dy**2) - 1)
        return out

    def rows(self) -> Rows:
        """Return the pattern: four position columns and the shared column."""
        return [
            sorted({2 * i, 2 * i + 1, 2 * j, 2 * j + 1, 2 * self.positions})
            for i, j in self.edges
        ]

    def jacobian(self, x: Sequence[Any]) -> dict[tuple[int, int], Any]:
        """Return the entries derived in the class docstring."""
        g = x[2 * self.positions]
        out: dict[tuple[int, int], Any] = {}
        for e, (i, j) in enumerate(self.edges):
            dx = x[2 * i] - x[2 * j]
            dy = x[2 * i + 1] - x[2 * j + 1]
            out[(e, 2 * i)] = 2 * g * dx
            out[(e, 2 * j)] = -2 * g * dx
            out[(e, 2 * i + 1)] = 2 * g * dy
            out[(e, 2 * j + 1)] = -2 * g * dy
            out[(e, 2 * self.positions)] = dx**2 + dy**2
        return out


class ArrowheadProblem:
    """Arrowhead Jacobian, ``m = n``.

    ``F_0 = sum_j x_j^2`` and ``F_i = x_i x_0 + x_i^2`` for ``i >= 1``.
    Derivation: ``dF_0/dx_j = 2 x_j`` (dense row), ``dF_i/dx_0 = x_i`` (dense
    column) and ``dF_i/dx_i = x_0 + 2 x_i``.
    """

    def __init__(self, n: int) -> None:
        """Store the size."""
        self.n = n
        self.m = n

    def function(self, x: Sequence[Any], lib: Any = None) -> list[Any]:
        """Return ``F(x)``."""
        out = [_total([x[j] ** 2 for j in range(self.n)], x[0])]
        for i in range(1, self.n):
            out.append(x[i] * x[0] + x[i] ** 2)
        return out

    def rows(self) -> Rows:
        """Return the pattern: a full first row, then ``[0, i]``."""
        return [list(range(self.n))] + [[0, i] for i in range(1, self.n)]

    def jacobian(self, x: Sequence[Any]) -> dict[tuple[int, int], Any]:
        """Return the entries derived in the class docstring."""
        out: dict[tuple[int, int], Any] = {}
        for j in range(self.n):
            out[(0, j)] = 2 * x[j]
        for i in range(1, self.n):
            out[(i, 0)] = x[i]
            out[(i, i)] = x[0] + 2 * x[i]
        return out


# Hessian problems (scalar functions) -------------------------------------


class ChainedRosenbrock:
    """Chained Rosenbrock function, ``n >= 2``, tridiagonal Hessian.

    ``f = sum_{i=0}^{n-2} [100 (x_{i+1} - x_i^2)^2 + (1 - x_i)^2]``.
    Derivation with ``t_i = x_{i+1} - x_i^2``: term ``i`` has gradient
    ``200 t_i`` in ``x_{i+1}`` and ``-400 x_i t_i - 2 (1 - x_i)`` in ``x_i``;
    its Hessian block is ``H_ii = 1200 x_i^2 - 400 x_{i+1} + 2``, ``H_{i,i+1} =
    -400 x_i`` and ``H_{i+1,i+1} = 200``. Summing the terms,
    ``g_k = 200 t_{k-1} [k >= 1] + (-400 x_k t_k - 2 (1 - x_k)) [k <= n-2]`` and
    ``H_kk = (1200 x_k^2 - 400 x_{k+1} + 2) [k <= n-2] + 200 [k >= 1]``.
    """

    def __init__(self, n: int) -> None:
        """Store the size (at least 2)."""
        if n < 2:
            raise ValueError("the chained Rosenbrock function needs n >= 2")
        self.n = n

    def function(self, x: Sequence[Any], lib: Any = None) -> Any:
        """Return ``f(x)``."""
        terms = [
            100 * (x[i + 1] - x[i] ** 2) ** 2 + (1 - x[i]) ** 2
            for i in range(self.n - 1)
        ]
        return _total(terms, x[0])

    def rows(self) -> Rows:
        """Return the tridiagonal pattern."""
        return [
            [j for j in (i - 1, i, i + 1) if 0 <= j < self.n] for i in range(self.n)
        ]

    def gradient(self, x: Sequence[Any]) -> dict[int, Any]:
        """Return ``{k: g_k}`` for every ``k``."""
        out: dict[int, Any] = {}
        n = self.n
        for k in range(n):
            g = 0 * x[k]
            if k >= 1:
                g = g + 200 * (x[k] - x[k - 1] ** 2)
            if k <= n - 2:
                t = x[k + 1] - x[k] ** 2
                g = g - 400 * x[k] * t - 2 * (1 - x[k])
            out[k] = g
        return out

    def hessian(self, x: Sequence[Any]) -> dict[tuple[int, int], Any]:
        """Return the symmetric Hessian entries over the pattern."""
        out: dict[tuple[int, int], Any] = {}
        n = self.n
        for k in range(n):
            h = 0 * x[k]
            if k <= n - 2:
                h = h + 1200 * x[k] ** 2 - 400 * x[k + 1] + 2
                out[(k, k + 1)] = -400 * x[k]
                out[(k + 1, k)] = -400 * x[k]
            if k >= 1:
                h = h + 200
            out[(k, k)] = h
        return out


class ArrowFunction:
    """``f = x_0^2 * sum_{i>=1} x_i^2 + sum_i x_i^4``, arrowhead Hessian.

    Derivation with ``S = sum_{i>=1} x_i^2``: ``g_0 = 2 x_0 S + 4 x_0^3``,
    ``g_i = 2 x_0^2 x_i + 4 x_i^3``; ``H_00 = 2 S + 12 x_0^2``, ``H_0i = H_i0 =
    4 x_0 x_i`` and ``H_ii = 2 x_0^2 + 12 x_i^2``.
    """

    def __init__(self, n: int) -> None:
        """Store the size."""
        self.n = n

    def function(self, x: Sequence[Any], lib: Any = None) -> Any:
        """Return ``f(x)``."""
        s = _total([x[i] ** 2 for i in range(1, self.n)], x[0])
        return x[0] ** 2 * s + _total([x[i] ** 4 for i in range(self.n)], x[0])

    def rows(self) -> Rows:
        """Return the arrowhead pattern."""
        return [list(range(self.n))] + [[0, i] for i in range(1, self.n)]

    def gradient(self, x: Sequence[Any]) -> dict[int, Any]:
        """Return ``{k: g_k}``."""
        s = _total([x[i] ** 2 for i in range(1, self.n)], x[0])
        out: dict[int, Any] = {0: 2 * x[0] * s + 4 * x[0] ** 3}
        for i in range(1, self.n):
            out[i] = 2 * x[0] ** 2 * x[i] + 4 * x[i] ** 3
        return out

    def hessian(self, x: Sequence[Any]) -> dict[tuple[int, int], Any]:
        """Return the symmetric Hessian entries."""
        s = _total([x[i] ** 2 for i in range(1, self.n)], x[0])
        out: dict[tuple[int, int], Any] = {(0, 0): 2 * s + 12 * x[0] ** 2}
        for i in range(1, self.n):
            out[(0, i)] = 4 * x[0] * x[i]
            out[(i, 0)] = 4 * x[0] * x[i]
            out[(i, i)] = 2 * x[0] ** 2 + 12 * x[i] ** 2
        return out


class GraphCubic:
    """``f = sum_e w_e x_i^2 x_j + sum_k x_k^3`` over oriented edges ``e = (i, j)``.

    Derivation: an edge adds ``2 w x_i x_j`` to ``g_i`` and ``w x_i^2`` to
    ``g_j``; to the Hessian it adds ``2 w x_j`` to ``H_ii`` and ``2 w x_i`` to
    both ``H_ij`` and ``H_ji``. The cubes add ``3 x_k^2`` to ``g_k`` and
    ``6 x_k`` to ``H_kk``. The edges need ``i != j`` and nonzero weights.
    """

    def __init__(
        self, n: int, edges: Sequence[tuple[int, int]], weights: Sequence[Any]
    ) -> None:
        """Store the size, the oriented edges and their weights."""
        if len(edges) != len(weights):
            raise ValueError("one weight per edge")
        if any(i == j for i, j in edges) or any(w == 0 for w in weights):
            raise ValueError("edges need distinct ends and nonzero weights")
        self.n = n
        self.edges = tuple(tuple(e) for e in edges)
        self.weights = tuple(weights)

    def function(self, x: Sequence[Any], lib: Any = None) -> Any:
        """Return ``f(x)``."""
        terms = [
            w * x[i] ** 2 * x[j]
            for (i, j), w in zip(self.edges, self.weights, strict=True)
        ]
        terms += [x[k] ** 3 for k in range(self.n)]
        return _total(terms, x[0])

    def rows(self) -> Rows:
        """Return the symmetric pattern: diagonal and edges."""
        sets: Graph = [{k} for k in range(self.n)]
        for i, j in self.edges:
            sets[i].add(j)
            sets[j].add(i)
        return [sorted(s) for s in sets]

    def gradient(self, x: Sequence[Any]) -> dict[int, Any]:
        """Return ``{k: g_k}``."""
        out: dict[int, Any] = {k: 3 * x[k] ** 2 for k in range(self.n)}
        for (i, j), w in zip(self.edges, self.weights, strict=True):
            out[i] = out[i] + 2 * w * x[i] * x[j]
            out[j] = out[j] + w * x[i] ** 2
        return out

    def hessian(self, x: Sequence[Any]) -> dict[tuple[int, int], Any]:
        """Return the symmetric Hessian entries."""
        zero = 0 * x[0]
        out: dict[tuple[int, int], Any] = {(k, k): 6 * x[k] for k in range(self.n)}
        for i, j in self.edges:
            out.setdefault((i, j), zero)
            out.setdefault((j, i), zero)
        for (i, j), w in zip(self.edges, self.weights, strict=True):
            out[(i, i)] = out[(i, i)] + 2 * w * x[j]
            out[(i, j)] = out[(i, j)] + 2 * w * x[i]
            out[(j, i)] = out[(j, i)] + 2 * w * x[i]
        return out


class BandedQuartic:
    """``f = sum_i sum_{j=i+1}^{min(n-1, i+b)} (x_i x_j)^2 + sum_i x_i^2``.

    ``b`` is the half bandwidth. Derivation: with ``N_k = {j != k, |j - k| <=
    b}``, ``g_k = 2 x_k (1 + sum_{j in N_k} x_j^2)``, ``H_kk = 2 (1 + sum_{j in
    N_k} x_j^2)`` and ``H_kj = 4 x_k x_j`` for ``j in N_k``.
    """

    def __init__(self, n: int, half_bandwidth: int) -> None:
        """Store the size and the half bandwidth."""
        self.n = n
        self.b = half_bandwidth

    def _nb(self, k: int) -> list[int]:
        """Return the band neighbours of ``k``."""
        lo, hi = max(0, k - self.b), min(self.n - 1, k + self.b)
        return [j for j in range(lo, hi + 1) if j != k]

    def function(self, x: Sequence[Any], lib: Any = None) -> Any:
        """Return ``f(x)``."""
        terms = []
        for i in range(self.n):
            for j in range(i + 1, min(self.n - 1, i + self.b) + 1):
                terms.append((x[i] * x[j]) ** 2)
        terms += [x[i] ** 2 for i in range(self.n)]
        return _total(terms, x[0])

    def rows(self) -> Rows:
        """Return the band pattern including the diagonal."""
        return [sorted([k, *self._nb(k)]) for k in range(self.n)]

    def gradient(self, x: Sequence[Any]) -> dict[int, Any]:
        """Return ``{k: g_k}``."""
        out: dict[int, Any] = {}
        for k in range(self.n):
            s = 1 + _total([x[j] ** 2 for j in self._nb(k)], x[k])
            out[k] = 2 * x[k] * s
        return out

    def hessian(self, x: Sequence[Any]) -> dict[tuple[int, int], Any]:
        """Return the symmetric Hessian entries."""
        out: dict[tuple[int, int], Any] = {}
        for k in range(self.n):
            s = 1 + _total([x[j] ** 2 for j in self._nb(k)], x[k])
            out[(k, k)] = 2 * s
            for j in self._nb(k):
                out[(k, j)] = 4 * x[k] * x[j]
        return out
