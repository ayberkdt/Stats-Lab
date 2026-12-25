"""Mixed-level generalized aberration and a search for nonregular designs.

Two pieces extend :mod:`uncertis.measurement.design.factorial.word_length_pattern`.

First, the generalized word-length pattern of a design whose factors have two,
three or more levels. Each factor with ``s`` levels is given ``s - 1``
orthonormal contrasts (mean zero, mean square one over the levels). For a set
``S`` of factors, the sum over the runs of a product of one contrast per
factor of ``S`` plays the part of the J-characteristic, and
``A_s = n^-2 sum_{|S| = s} sum_contrasts (sum_runs product)^2``
[EQ-MEAS-DOE-100] (classical definition, not read). The pattern does not
depend on the choice of the orthonormal contrasts or on the labelling of the
levels, because it can be written with the coincidence of runs alone: with
``w_j = s_j [x_ij = x_i'j] - 1`` the pattern is
``A_s = n^-2 sum_{i, i'} e_s(w_1, ..., w_k)`` with ``e_s`` the elementary
symmetric polynomial, an exact rational number (derived here,
[EQ-MEAS-DOE-101]). For two levels the pattern is that of
:func:`uncertis.measurement.design.generalized_word_length_pattern`; for a regular
``p``-level fraction it counts the nonzero words of the defining contrast
subgroup by their length.

Second, a construction of nonregular two-level designs of ``N`` runs and ``k``
columns by choosing ``k`` of the ``N - 1`` columns of a Hadamard matrix with
its first column normalized to one. The Hadamard matrices are built by the
Sylvester doubling and by the Paley constructions [EQ-MEAS-DOE-102]
(classical, not read, and verified here by ``H H' = N I``). The columns are
chosen so that the pattern ``(A_1, ..., A_k)`` is lexicographically smallest,
by exhaustive enumeration of the column subsets when there are few of them
[EQ-MEAS-DOE-103] and by a swap search otherwise [EQ-MEAS-DOE-104] (both
derived here). Column permutations and sign changes do not change the
pattern, so a subset is the right unit of search.

Assumptions:
    Design entries of the mixed-level pattern are integer level codes
    ``0 .. s_j - 1``. The Hadamard search needs a matrix with
    ``H H' = N I`` and entries ``-1`` and ``+1``.

Common pitfalls:
    - A level never used in a column is still a level: pass ``levels`` when
      the design does not show all of them, otherwise the number of levels is
      the largest code plus one.
    - For three levels the pattern counts the two degrees of freedom of a
      word separately, so it is twice the ordinary count of words
      ``{w, 2w}``; for two levels the two counts agree.
    - Only the Hadamard matrix given is searched. Hadamard matrices of the
      same order are not all equivalent, and the matrices built here are one
      of each order and kind.
    - A minimum over column subsets of one Hadamard matrix is the minimum
      over the designs obtainable from that matrix with the first column
      removed; other normalizing columns (``base``) can give other designs.

References:
    [EQ-MEAS-DOE-100], [EQ-MEAS-DOE-101], [EQ-MEAS-DOE-102],
    [EQ-MEAS-DOE-103], [EQ-MEAS-DOE-104], [EQ-MEAS-DOE-084],
    [REF-FRIES-HUNTER-1980], [REF-PLACKETT-BURMAN-1946].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core._checks import integer_at_least, integer_seed, seeded_generator

__all__ = [
    "HadamardSearch",
    "MixedWordLength",
    "column_subset_pattern",
    "hadamard_columns",
    "hadamard_matrix",
    "is_hadamard",
    "minimum_aberration_hadamard",
    "mixed_exact_pattern",
    "mixed_word_length_pattern",
    "orthonormal_contrasts",
]


# ---------------------------------------------------------------------------
# Mixed-level generalized word-length pattern
# ---------------------------------------------------------------------------


@_equation("EQ-MEAS-DOE-100")
@_scientific_method(
    "uncertis.orthonormal_contrasts",
    operation="measurement.design.factor_contrast_basis",
)
def orthonormal_contrasts(levels: int) -> tuple[tuple[float, ...], ...]:
    """Return orthonormal polynomial contrasts of a factor.

    The ``s - 1`` rows are the centered powers ``l, l^2, ...`` of the level
    code ``l = 0 .. s - 1`` orthogonalized by Gram-Schmidt and scaled to mean
    square one, so every row has mean zero and the rows are orthogonal under
    the uniform weight on the levels [EQ-MEAS-DOE-100].

    Args:
        levels: Number of levels ``s >= 2``.

    Returns:
        Rows ``c_a(l)`` for ``a = 1 .. s - 1`` and ``l = 0 .. s - 1``.

    Raises:
        ValueError: If ``levels`` is not an integer at least two.

    References:
        [EQ-MEAS-DOE-100]. The classical Gram-Schmidt construction is used.

    """
    if isinstance(levels, bool) or not isinstance(levels, int) or levels < 2:
        raise ValueError("a factor needs at least two levels")
    s = levels
    basis: list[list[float]] = [[1.0] * s]
    for degree in range(1, s):
        vec = [float(level) ** degree for level in range(s)]
        for prev in basis:
            coef = sum(v * p for v, p in zip(vec, prev, strict=True)) / s
            vec = [v - coef * p for v, p in zip(vec, prev, strict=True)]
        scale = math.sqrt(sum(v * v for v in vec) / s)
        basis.append([v / scale for v in vec])
    return tuple(tuple(row) for row in basis[1:])


@_equation("EQ-MEAS-DOE-100")
def _check_contrasts(
    contrasts: Sequence[Sequence[Sequence[float]]], levels: Sequence[int]
) -> list[list[list[float]]]:
    """Validate user contrasts: mean zero and orthonormal on each factor.

    Args:
        contrasts: For each factor a list of ``s_j - 1`` rows of ``s_j``
            values.
        levels: Number of levels of each factor.

    Returns:
        The contrasts as nested lists of floats.

    Raises:
        ValueError: If a shape is wrong or a set is not orthonormal.

    References:
        [EQ-MEAS-DOE-100]. No mathematical equation is evaluated except the
        orthonormality conditions.

    """
    if len(contrasts) != len(levels):
        raise ValueError("one set of contrasts per factor is needed")
    out: list[list[list[float]]] = []
    for rows, s in zip(contrasts, levels, strict=True):
        mat = [[float(v) for v in row] for row in rows]
        if len(mat) != s - 1 or any(len(row) != s for row in mat):
            raise ValueError("a factor with s levels needs s - 1 rows of s values")
        for a, ra in enumerate(mat):
            if abs(sum(ra)) > 1e-9:
                raise ValueError("contrasts must have mean zero")
            for b, rb in enumerate(mat):
                dot = sum(x * y for x, y in zip(ra, rb, strict=True)) / s
                if abs(dot - (1.0 if a == b else 0.0)) > 1e-9:
                    raise ValueError("contrasts must be orthonormal")
        out.append(mat)
    return out


@_equation("EQ-MEAS-DOE-100")
def _codes(
    design: Sequence[Sequence[int]], levels: Sequence[int] | None
) -> tuple[list[list[int]], list[int]]:
    """Validate level codes and return them with the number of levels.

    Args:
        design: Rows of integer level codes.
        levels: Number of levels of each column, or ``None`` for the largest
            code plus one (at least two).

    Returns:
        The integer rows and the levels of each column.

    Raises:
        ValueError: If the design is empty, ragged, has a non-integer or
            out-of-range code, or ``levels`` has the wrong length.

    References:
        [EQ-MEAS-DOE-100]. No mathematical equation is evaluated.

    """
    if len(design) == 0 or len(design[0]) == 0:
        raise ValueError("need at least one run and one column")
    k = len(design[0])
    rows: list[list[int]] = []
    for row in design:
        if len(row) != k:
            raise ValueError("every run needs the same number of columns")
        out_row: list[int] = []
        for x in row:
            if isinstance(x, bool) or int(x) != x or x < 0:
                raise ValueError("level codes must be non-negative integers")
            out_row.append(int(x))
        rows.append(out_row)
    if levels is None:
        lev = [max(2, max(r[j] for r in rows) + 1) for j in range(k)]
    else:
        if len(levels) != k:
            raise ValueError("one number of levels per column is needed")
        lev = []
        for s in levels:
            if isinstance(s, bool) or not isinstance(s, int) or s < 2:
                raise ValueError("every factor needs at least two levels")
            lev.append(s)
    for j in range(k):
        if any(r[j] >= lev[j] for r in rows):
            raise ValueError("a level code exceeds the number of levels")
    return rows, lev


@_equation("EQ-MEAS-DOE-100")
@_equation("EQ-MEAS-DOE-101")
def mixed_exact_pattern(
    design: Sequence[Sequence[int]], levels: Sequence[int] | None = None
) -> tuple[Fraction, ...]:
    """Return the generalized word-length pattern as exact fractions.

    With ``w_j = s_j [x_ij = x_i'j] - 1`` for a pair of runs, the pattern is
    ``A_s = n^-2 sum_{i, i'} e_s(w_1, ..., w_k)``, where ``e_s`` is the
    elementary symmetric polynomial; it uses only which entries of two runs
    coincide, so it cannot depend on the contrasts or the level labels
    (derived here, [EQ-MEAS-DOE-101]). The cost is ``n^2 k^2``.

    Args:
        design: Rows of integer level codes.
        levels: Number of levels of each column, or ``None`` to infer.

    Returns:
        ``(A_1, ..., A_k)`` as fractions with denominator dividing ``n^2``.

    Raises:
        ValueError: If the design or the levels are invalid.

    References:
        [EQ-MEAS-DOE-101], [EQ-MEAS-DOE-100].

    """
    rows, lev = _codes(design, levels)
    n = len(rows)
    k = len(lev)
    totals = [0] * (k + 1)
    for i in range(n):
        for i2 in range(i, n):
            weight = 1 if i == i2 else 2
            e = [1] + [0] * k
            for j in range(k):
                w = lev[j] - 1 if rows[i][j] == rows[i2][j] else -1
                for m in range(j + 1, 0, -1):
                    e[m] += w * e[m - 1]
            for m in range(1, k + 1):
                totals[m] += weight * e[m]
    return tuple(Fraction(totals[m], n * n) for m in range(1, k + 1))


@dataclass(frozen=True)
class MixedWordLength:
    """Generalized word-length pattern of a mixed-level design.

    Args:
        runs: Number of runs ``n``.
        levels: Number of levels of each factor.
        pattern: ``(A_1, ..., A_k)`` computed from the orthonormal contrasts.
        exact_pattern: The same as exact fractions from the coincidence form.
        strength: Largest ``t`` with ``A_1 = ... = A_t = 0`` (the strength
            of the orthogonal array).

    References:
        [EQ-MEAS-DOE-100], [EQ-MEAS-DOE-101].

    """

    runs: int
    levels: tuple[int, ...]
    pattern: tuple[float, ...]
    exact_pattern: tuple[Fraction, ...]
    strength: int


@_equation("EQ-MEAS-DOE-084")
@_equation("EQ-MEAS-DOE-100")
@_equation("EQ-MEAS-DOE-101")
@_scientific_method(
    "uncertis.mixed_word_length_pattern",
    operation="measurement.design.factorial_aberration",
)
def mixed_word_length_pattern(
    design: Sequence[Sequence[int]],
    levels: Sequence[int] | None = None,
    *,
    contrasts: Sequence[Sequence[Sequence[float]]] | None = None,
    max_factors: int = 12,
) -> MixedWordLength:
    """Return the generalized word-length pattern of a mixed-level design.

    For every nonempty set ``S`` of factors and every choice of one contrast
    per factor of ``S``, the sum over the runs of the product of the chosen
    contrast values is squared and added; the total over the sets of size
    ``s``, divided by ``n^2``, is ``A_s`` [EQ-MEAS-DOE-100]. The cost is
    about ``2^k n`` times the number of contrast combinations, so the number
    of factors is limited. The exact pattern from the coincidence form is
    returned beside it [EQ-MEAS-DOE-101].

    Args:
        design: Rows of integer level codes ``0 .. s_j - 1``.
        levels: Number of levels of each column, or ``None`` to infer the
            largest code plus one.
        contrasts: Optional orthonormal contrasts per factor (``s_j - 1``
            rows of ``s_j`` values with mean zero and mean square one);
            orthogonal polynomials by default.
        max_factors: Largest number of columns accepted.

    Returns:
        The pattern record.

    Raises:
        ValueError: If the design, the levels or the contrasts are invalid,
            or there are more than ``max_factors`` columns.

    References:
        [EQ-MEAS-DOE-100], [EQ-MEAS-DOE-101], [EQ-MEAS-DOE-084].

    """
    integer_at_least(max_factors, "max_factors", 0)
    rows, lev = _codes(design, levels)
    n = len(rows)
    k = len(lev)
    if k > max_factors:
        raise ValueError("more columns than max_factors")
    if contrasts is None:
        con = [[list(r) for r in orthonormal_contrasts(s)] for s in lev]
    else:
        con = _check_contrasts(contrasts, lev)
    sums = [0.0] * (k + 1)
    for size in range(1, k + 1):
        for subset in itertools.combinations(range(k), size):
            ranges = [range(lev[j] - 1) for j in subset]
            for choice in itertools.product(*ranges):
                total = 0.0
                for r in rows:
                    prod = 1.0
                    for j, a in zip(subset, choice, strict=True):
                        prod *= con[j][a][r[j]]
                    total += prod
                sums[size] += total * total
    pattern = tuple(sums[s] / (n * n) for s in range(1, k + 1))
    exact = mixed_exact_pattern(rows, lev)
    strength = 0
    while strength < k and exact[strength] == 0:
        strength += 1
    return MixedWordLength(n, tuple(lev), pattern, exact, strength)


# ---------------------------------------------------------------------------
# Hadamard matrices
# ---------------------------------------------------------------------------


@_equation("EQ-MEAS-DOE-102")
def _is_prime(q: int) -> bool:
    """Return whether ``q`` is prime by trial division.

    Args:
        q: Integer.

    Returns:
        ``True`` for a prime.

    References:
        [EQ-MEAS-DOE-102]. No mathematical equation is evaluated.

    """
    if q < 2:
        return False
    return all(q % d for d in range(2, math.isqrt(q) + 1))


@_equation("EQ-MEAS-DOE-102")
def _jacobsthal(q: int) -> list[list[int]]:
    """Return the Jacobsthal matrix ``Q_ab = chi(a - b)`` of a prime field.

    Args:
        q: An odd prime.

    Returns:
        The ``q x q`` matrix with the quadratic character of ``a - b``.

    References:
        [EQ-MEAS-DOE-102]. The quadratic character is evaluated by listing
        the squares modulo ``q``.

    """
    squares = {(x * x) % q for x in range(1, q)}
    chi = [0] + [1 if d in squares else -1 for d in range(1, q)]
    return [[chi[(a - b) % q] for b in range(q)] for a in range(q)]


@_equation("EQ-MEAS-DOE-102")
@_scientific_method(
    "uncertis.is_hadamard", operation="measurement.design.hadamard_matrix_check"
)
def is_hadamard(matrix: Sequence[Sequence[int]]) -> bool:
    """Return whether a matrix of ``-1`` and ``+1`` satisfies ``H H' = N I``.

    Args:
        matrix: Square matrix.

    Returns:
        ``True`` when the rows are pairwise orthogonal.

    References:
        [EQ-MEAS-DOE-102].

    """
    n = len(matrix)
    if n == 0 or any(len(r) != n for r in matrix):
        return False
    if any(x != 1 and x != -1 for r in matrix for x in r):
        return False
    return all(
        sum(a * b for a, b in zip(matrix[i], matrix[j], strict=True))
        == (n if i == j else 0)
        for i in range(n)
        for j in range(i, n)
    )


@_equation("EQ-MEAS-DOE-102")
@_scientific_method(
    "uncertis.hadamard_matrix", operation="measurement.design.hadamard_construction"
)
def hadamard_matrix(order: int, kind: str = "auto") -> tuple[tuple[int, ...], ...]:
    """Build a Hadamard matrix of a given order.

    ``"sylvester"`` doubles ``[[H, H], [H, -H]]`` from ``[[1]]`` (orders
    ``2^m``). ``"paley1"`` is ``I + S`` with ``S = [[0, 1'], [-1, Q]]`` for a
    prime ``q = order - 1`` congruent to 3 modulo 4. ``"paley2"`` uses the
    symmetric conference matrix ``C = [[0, 1'], [1, Q]]`` of a prime
    ``q = order / 2 - 1`` congruent to 1 modulo 4 in
    ``[[C + I, C - I], [C - I, -C - I]]``. ``"double"`` is the Kronecker
    product of ``[[1, 1], [1, -1]]`` with a matrix of half the order built
    by ``"auto"``. ``"auto"`` tries these in that order. All are classical,
    not read, and the result is verified by ``H H' = N I`` before it is
    returned [EQ-MEAS-DOE-102].

    Args:
        order: The order ``N`` (1, 2 or a multiple of 4).
        kind: One of the names above.

    Returns:
        The matrix of ``-1`` and ``+1``.

    Raises:
        ValueError: If the order is not constructible by the chosen kind.

    References:
        [EQ-MEAS-DOE-102].

    """
    if isinstance(order, bool) or not isinstance(order, int) or order < 1:
        raise ValueError("order must be a positive integer")
    kinds = ("auto", "sylvester", "paley1", "paley2", "double")
    if kind not in kinds:
        raise ValueError("unknown kind of Hadamard matrix")
    if kind == "auto":
        for name in kinds[1:]:
            try:
                return hadamard_matrix(order, name)
            except ValueError:
                continue
        raise ValueError("no construction known for this order")
    mat: list[list[int]]
    if kind == "sylvester":
        if order & (order - 1):
            raise ValueError("Sylvester doubling needs a power of two")
        mat = [[1]]
        while len(mat) < order:
            mat = [r + r for r in mat] + [r + [-x for x in r] for r in mat]
    elif kind == "paley1":
        q = order - 1
        if not (_is_prime(q) and q % 4 == 3):
            raise ValueError("Paley I needs order - 1 a prime congruent to 3 mod 4")
        jac = _jacobsthal(q)
        mat = [[1] + [1] * q]
        for a in range(q):
            mat.append([-1] + [jac[a][b] + (1 if a == b else 0) for b in range(q)])
    elif kind == "paley2":
        if order % 2:
            raise ValueError("Paley II needs an even order")
        q = order // 2 - 1
        if not (_is_prime(q) and q % 4 == 1):
            raise ValueError("Paley II needs order/2 - 1 a prime congruent to 1 mod 4")
        jac = _jacobsthal(q)
        conf = [[0] + [1] * q] + [[1] + jac[a] for a in range(q)]
        m = q + 1
        mat = []
        for a in range(m):
            top = [conf[a][b] + (1 if a == b else 0) for b in range(m)]
            right = [conf[a][b] - (1 if a == b else 0) for b in range(m)]
            mat.append(top + right)
        for a in range(m):
            left = [conf[a][b] - (1 if a == b else 0) for b in range(m)]
            bottom = [-conf[a][b] - (1 if a == b else 0) for b in range(m)]
            mat.append(left + bottom)
    else:
        if order % 2 or order < 4:
            raise ValueError("doubling needs an even order of at least 4")
        half = hadamard_matrix(order // 2, "auto")
        mat = [list(r) + list(r) for r in half] + [
            list(r) + [-x for x in r] for r in half
        ]
    if not is_hadamard(mat):
        raise ValueError("construction failed the orthogonality check")
    return tuple(tuple(r) for r in mat)


@_equation("EQ-MEAS-DOE-102")
@_scientific_method(
    "uncertis.hadamard_columns",
    operation="measurement.design.hadamard_candidate_columns",
)
def hadamard_columns(
    matrix: Sequence[Sequence[int]], base: int = 0
) -> tuple[tuple[int, ...], ...]:
    """Return the candidate columns of a Hadamard matrix.

    The rows are multiplied by the signs of column ``base`` so that this
    column becomes all ones, and it is removed. The remaining ``N - 1``
    columns are balanced and pairwise orthogonal [EQ-MEAS-DOE-102].

    Args:
        matrix: A Hadamard matrix.
        base: The column normalized to the constant column.

    Returns:
        ``N - 1`` columns as tuples of ``-1`` and ``+1`` of length ``N``.

    Raises:
        ValueError: If the matrix is not Hadamard or ``base`` is invalid.

    References:
        [EQ-MEAS-DOE-102].

    """
    if not is_hadamard(matrix):
        raise ValueError("the matrix is not a Hadamard matrix")
    n = len(matrix)
    if isinstance(base, bool) or not isinstance(base, int) or not 0 <= base < n:
        raise ValueError("base must be a column index")
    signs = [matrix[i][base] for i in range(n)]
    return tuple(
        tuple(matrix[i][j] * signs[i] for i in range(n)) for j in range(n) if j != base
    )


# ---------------------------------------------------------------------------
# Search over column subsets
# ---------------------------------------------------------------------------


@_equation("EQ-MEAS-DOE-103")
def _masks(columns: Sequence[Sequence[int]]) -> list[int]:
    """Encode each ``-1/+1`` column as a bit mask (bit set where ``-1``).

    Args:
        columns: Columns of ``-1`` and ``+1`` of equal length.

    Returns:
        One integer per column; the product of columns is the XOR of masks.

    References:
        [EQ-MEAS-DOE-103]. No mathematical equation is evaluated.

    """
    return [sum(1 << i for i, x in enumerate(col) if x == -1) for col in columns]


@_equation("EQ-MEAS-DOE-103")
def _j_square_sums(masks: Sequence[int], n: int) -> tuple[int, ...]:
    """Return ``sum_{|S| = s} J_S^2`` for ``s = 1 .. k`` from column masks.

    ``J_S = n - 2 popcount(xor of the masks in S)``, accumulated over the
    subsets by the recursion on the lowest set bit [EQ-MEAS-DOE-103].

    Args:
        masks: Bit masks of the ``k`` columns.
        n: Number of runs.

    Returns:
        The integer sums for ``s = 1 .. k``.

    References:
        [EQ-MEAS-DOE-103]. The sums of squares are evaluated.

    """
    k = len(masks)
    prod = [0] * (1 << k)
    sums = [0] * (k + 1)
    for subset in range(1, 1 << k):
        low = subset & -subset
        prod[subset] = prod[subset ^ low] ^ masks[low.bit_length() - 1]
        j = n - 2 * prod[subset].bit_count()
        sums[subset.bit_count()] += j * j
    return tuple(sums[1:])


@_equation("EQ-MEAS-DOE-084")
@_equation("EQ-MEAS-DOE-103")
@_scientific_method(
    "uncertis.column_subset_pattern", operation="measurement.design.word_length_pattern"
)
def column_subset_pattern(
    columns: Sequence[Sequence[int]], subset: Sequence[int]
) -> tuple[Fraction, ...]:
    """Return the generalized word-length pattern of chosen columns.

    Args:
        columns: Candidate columns of ``-1`` and ``+1`` (for instance from
            :func:`hadamard_columns`).
        subset: Distinct indices of the columns kept.

    Returns:
        ``(A_1, ..., A_k)`` as exact fractions, equal to the pattern of
        :func:`uncertis.measurement.design.generalized_word_length_pattern` of the
        design with these columns [EQ-MEAS-DOE-103].

    Raises:
        ValueError: If the columns are invalid or the subset is not made of
            distinct valid indices.

    References:
        [EQ-MEAS-DOE-103], [EQ-MEAS-DOE-084].

    """
    cols = list(columns)
    if not cols or any(len(c) != len(cols[0]) for c in cols):
        raise ValueError("columns must be nonempty and of equal length")
    if any(x != 1 and x != -1 for c in cols for x in c):
        raise ValueError("entries must be -1 or +1")
    idx = list(subset)
    if (
        not idx
        or len(set(idx)) != len(idx)
        or any(
            isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(cols)
            for i in idx
        )
    ):
        raise ValueError("subset must be distinct valid column indices")
    n = len(cols[0])
    sums = _j_square_sums(_masks([cols[i] for i in idx]), n)
    return tuple(Fraction(s, n * n) for s in sums)


@dataclass(frozen=True)
class HadamardSearch:
    """Result of a search for a minimum-aberration subset of columns.

    Args:
        order: Number of runs ``N``.
        k: Number of columns chosen.
        method: ``"exhaustive"`` or ``"exchange"``.
        subset: Indices (into :func:`hadamard_columns`) of the best columns.
        design: The ``N x k`` design of ``-1`` and ``+1``.
        pattern: Its pattern ``(A_1, ..., A_k)`` as exact fractions.
        optimal_count: Number of subsets with this pattern when the search
            is exhaustive, otherwise ``None``.
        examined: Number of subsets whose pattern was evaluated.
        distinct_patterns: For an exhaustive search, each distinct pattern
            with its number of subsets, smallest first; empty otherwise.

    References:
        [EQ-MEAS-DOE-103], [EQ-MEAS-DOE-104].

    """

    order: int
    k: int
    method: str
    subset: tuple[int, ...]
    design: tuple[tuple[int, ...], ...]
    pattern: tuple[Fraction, ...]
    optimal_count: int | None
    examined: int
    distinct_patterns: tuple[tuple[tuple[Fraction, ...], int], ...]


@_equation("EQ-MEAS-DOE-084")
@_equation("EQ-MEAS-DOE-103")
@_equation("EQ-MEAS-DOE-104")
@_scientific_method(
    "uncertis.minimum_aberration_hadamard",
    operation="measurement.design.hadamard_subset_search",
)
def minimum_aberration_hadamard(
    matrix: Sequence[Sequence[int]],
    k: int,
    *,
    base: int = 0,
    method: str = "auto",
    max_subsets: int = 200_000,
    restarts: int = 20,
    seed: int = 0,
) -> HadamardSearch:
    """Choose ``k`` columns of a Hadamard matrix with minimum aberration.

    The pattern of a subset of the columns of
    ``hadamard_columns(matrix, base)`` is compared lexicographically
    (``A_1`` first, then ``A_2``, and so on) [EQ-MEAS-DOE-084]. With
    ``method="exhaustive"`` every subset is evaluated (permutations and sign
    changes of columns do not change the pattern, so subsets are all there
    is to search) [EQ-MEAS-DOE-103]. With ``method="exchange"``, from each of
    ``restarts`` random subsets the single column swap that lowers the
    pattern most is applied until none lowers it, and the best result over
    the restarts is returned; it is a heuristic and can miss the optimum
    [EQ-MEAS-DOE-104]. ``"auto"`` is exhaustive when there are at most
    ``max_subsets`` subsets.

    Args:
        matrix: A Hadamard matrix.
        k: Number of columns to choose, ``1 <= k <= N - 1``.
        base: Column normalized to the constant column.
        method: ``"auto"``, ``"exhaustive"`` or ``"exchange"``.
        max_subsets: Limit for ``"auto"`` and for ``"exhaustive"``.
        restarts: Random starts of the exchange search.
        seed: Seed of the exchange search.

    Returns:
        The best subset found and its pattern.

    Raises:
        ValueError: If an argument is invalid or an exhaustive search would
            exceed ``max_subsets``.

    References:
        [EQ-MEAS-DOE-103], [EQ-MEAS-DOE-104], [EQ-MEAS-DOE-084].

    """
    integer_seed(seed)
    integer_at_least(max_subsets, "max_subsets", 0)
    cols = hadamard_columns(matrix, base)
    n = len(matrix)
    m = len(cols)
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= m:
        raise ValueError("k must be an integer between 1 and N - 1")
    if method not in ("auto", "exhaustive", "exchange"):
        raise ValueError("unknown method")
    if isinstance(restarts, bool) or not isinstance(restarts, int) or restarts < 1:
        raise ValueError("restarts must be a positive integer")
    total = math.comb(m, k)
    chosen = method
    if chosen == "auto":
        chosen = "exhaustive" if total <= max_subsets else "exchange"
    if chosen == "exhaustive" and total > max_subsets:
        raise ValueError("more subsets than max_subsets")
    masks = _masks(cols)

    def score(subset: Sequence[int]) -> tuple[int, ...]:
        """Return the integer sums of squared J-characteristics of a subset.

        Args:
            subset: Column indices.

        Returns:
            ``sum_{|S| = s} J_S^2`` for ``s = 1 .. k``.

        References:
            [EQ-MEAS-DOE-103].

        """
        return _j_square_sums([masks[i] for i in subset], n)

    best_subset: tuple[int, ...] = ()
    best_score: tuple[int, ...] = ()
    optimal: int | None = None
    examined = 0
    table: dict[tuple[int, ...], int] = {}
    if chosen == "exhaustive":
        for subset in itertools.combinations(range(m), k):
            sc = score(subset)
            examined += 1
            table[sc] = table.get(sc, 0) + 1
            if not best_score or sc < best_score:
                best_subset, best_score = subset, sc
        optimal = table[best_score]
    else:
        rng = seeded_generator(seed)
        for _ in range(restarts):
            current = sorted(rng.sample(range(m), k))
            cur_score = score(current)
            examined += 1
            while True:
                move: tuple[int, int] | None = None
                move_score = cur_score
                outside = [c for c in range(m) if c not in current]
                for pos in range(k):
                    for cand in outside:
                        trial = current[:pos] + [cand] + current[pos + 1 :]
                        sc = score(trial)
                        examined += 1
                        if sc < move_score:
                            move, move_score = (pos, cand), sc
                if move is None:
                    break
                current[move[0]] = move[1]
                cur_score = move_score
            if not best_score or cur_score < best_score:
                best_subset, best_score = tuple(sorted(current)), cur_score
    denominators = n * n
    pattern = tuple(Fraction(s, denominators) for s in best_score)
    design = tuple(tuple(cols[c][i] for c in best_subset) for i in range(n))
    distinct = tuple(
        (tuple(Fraction(s, denominators) for s in key), count)
        for key, count in sorted(table.items())
    )
    return HadamardSearch(
        order=n,
        k=k,
        method=chosen,
        subset=tuple(best_subset),
        design=design,
        pattern=pattern,
        optimal_count=optimal,
        examined=examined,
        distinct_patterns=distinct,
    )
