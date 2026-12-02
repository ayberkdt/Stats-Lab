"""Two-level factorial, fractional factorial, screening and response-surface designs.

Factors are coded ``-1`` (low) and ``+1`` (high); :class:`Factor` maps the
codes to physical settings. Runs are listed in standard (Yates) order, the
first factor changing fastest; :func:`probstat.design.randomized_run_order`
or :func:`randomize_rows` gives the execution order.

A fractional factorial is defined by generators such as ``D = ABC``. Words
multiply in GF(2) (a letter squared is the identity), so the defining
relation is the group the generator words span and the aliases of an effect
are its products with every defining word [EQ-MEAS-DOE-001]. An aliased pair
is reported as one estimable contrast, never as two separate effects.

Screening designs are supported only where the construction is verified by
the tests: the 12-run cyclic Plackett-Burman design and definitive
screening designs from symmetric Paley conference matrices
[EQ-MEAS-DOE-004]. Central composite and Box-Behnken designs give the usual
second-order plans [EQ-MEAS-DOE-003].

For unreplicated two-level factorials, :func:`two_level_effects` reports the
least-squares coefficients and the high-minus-low effects, which differ by a
factor of two, under separate names [EQ-MEAS-DOE-002], and :func:`lenth_test`
gives Lenth's pseudo standard error with its margins [EQ-MEAS-DOE-005], a
screening tool that assumes effect sparsity.

References:
    [REF-MONTGOMERY-2017], [REF-NIST-SEMATECH-DOE], [REF-BOX-HUNTER-1961].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from probstat.distributions import StudentT
from probstat.foundations import RandomStream, require_finite_real, resolve_stream

Row = tuple[float, ...]

LETTERS = "ABCDEFGHJKLMNOPQRSTUVWXYZ"
"""Factor letters in order; ``I`` is reserved for the identity word."""


def _letters(k: int) -> str:
    """Return the first ``k`` factor letters.

    Args:
        k: Number of factors.

    Returns:
        The letters.

    Raises:
        ValueError: If ``k`` is not between 1 and 25.

    References:
        [REF-BOX-HUNTER-1961]. No mathematical equation is evaluated.

    """
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("the number of factors must be an integer")
    if not 1 <= k <= len(LETTERS):
        raise ValueError(f"the number of factors must be between 1 and {len(LETTERS)}")
    return LETTERS[:k]


def _canonical(word: str) -> str:
    """Return a word in canonical letter order with squares removed.

    Args:
        word: Product of factor letters; ``"I"`` or ``""`` is the identity.

    Returns:
        Letters in factor order, ``"I"`` for the identity.

    References:
        [EQ-MEAS-DOE-001], [REF-BOX-HUNTER-1961].

    """
    odd: set[str] = set()
    for letter in word.replace("I", ""):
        if letter not in LETTERS:
            raise ValueError(f"unknown factor letter {letter!r} in {word!r}")
        odd ^= {letter}
    return "".join(c for c in LETTERS if c in odd) or "I"


def multiply_words(first: str, second: str) -> str:
    """Multiply two effect words in GF(2).

    Args:
        first: First word, for example ``"AB"``.
        second: Second word, for example ``"BCD"``.

    Returns:
        The product, for example ``"ACD"``; ``"I"`` for the identity.

    References:
        [EQ-MEAS-DOE-001], [REF-BOX-HUNTER-1961].

    """
    return _canonical(first + second)


def full_factorial(k: int) -> tuple[Row, ...]:
    """Return the ``2^k`` two-level full factorial in standard order.

    Args:
        k: Number of factors.

    Returns:
        Rows of ``-1.0`` and ``+1.0``; the first factor changes fastest.

    References:
        [REF-MONTGOMERY-2017], [REF-NIST-SEMATECH-DOE]. No mathematical
        equation is evaluated.

    """
    _letters(k)
    return tuple(
        tuple(1.0 if (i >> j) & 1 else -1.0 for j in range(k)) for i in range(2**k)
    )


def effect_column(
    rows: Sequence[Sequence[float]], word: str, factors: str
) -> tuple[float, ...]:
    """Return the contrast column of an effect word.

    Args:
        rows: Coded design rows.
        word: Effect word, ``"I"`` for the mean column.
        factors: Letters naming the columns of ``rows``.

    Returns:
        The elementwise product of the named columns.

    References:
        [EQ-MEAS-DOE-002], [REF-MONTGOMERY-2017].

    """
    index = {c: j for j, c in enumerate(factors)}
    letters = _canonical(word).replace("I", "")
    missing = [c for c in letters if c not in index]
    if missing:
        raise ValueError(f"letters {missing} are not design factors")
    return tuple(math.prod(row[index[c]] for c in letters) for row in rows)


@dataclass(frozen=True)
class FractionalFactorial:
    """A two-level fractional factorial design with its alias structure.

    Args:
        factors: Factor letters, base factors first.
        generators: Generated factor to signed generator word, for example
            ``{"D": "ABC"}`` or ``{"D": "-ABC"}``.
        rows: Coded runs in standard order of the base factors.
        defining_words: Signed defining words other than ``I``, for example
            ``("+ABCD",)``.

    References:
        [EQ-MEAS-DOE-001], [REF-BOX-HUNTER-1961].

    """

    factors: str
    generators: Mapping[str, str]
    rows: tuple[Row, ...]
    defining_words: tuple[str, ...]

    @property
    def resolution(self) -> int:
        """Return the length of the shortest defining word.

        References:
            [EQ-MEAS-DOE-001], [REF-BOX-HUNTER-1961].

        """
        return min(len(w.lstrip("+-")) for w in self.defining_words)

    @property
    def word_length_pattern(self) -> tuple[int, ...]:
        """Return ``(A_3, A_4, ...)``, the number of defining words of each length.

        References:
            [EQ-MEAS-DOE-001], [REF-FRIES-HUNTER-1980].

        """
        lengths = [len(w.lstrip("+-")) for w in self.defining_words]
        return tuple(lengths.count(n) for n in range(3, len(self.factors) + 1))

    def defining_relation(self) -> str:
        """Return the defining relation as text, for example ``"I = ABCD"``.

        References:
            [EQ-MEAS-DOE-001], [REF-BOX-HUNTER-1961].

        """
        words = [w[1:] if w.startswith("+") else w for w in self.defining_words]
        return "I = " + " = ".join(words)

    def aliases(self, effect: str) -> tuple[str, ...]:
        """Return the signed words aliased with ``effect``.

        Args:
            effect: Effect word, for example ``"AB"``.

        Returns:
            Signed aliases such as ``("+CD",)``; the mean is aliased with the
            defining words.

        References:
            [EQ-MEAS-DOE-001], [REF-BOX-HUNTER-1961].

        """
        base = _canonical(effect)
        out = []
        for signed in self.defining_words:
            sign, word = signed[0], signed[1:]
            out.append(sign + multiply_words(base, word))
        return tuple(out)

    def alias_sets(self, max_order: int | None = None) -> tuple[tuple[str, ...], ...]:
        """Return every alias set of effects up to ``max_order`` letters.

        Args:
            max_order: Largest number of letters in the effects listed;
                ``None`` lists all.

        Returns:
            One tuple per estimable contrast, effects in canonical order,
            the lowest-order effect first.

        References:
            [EQ-MEAS-DOE-001], [REF-BOX-HUNTER-1961].

        """
        limit = len(self.factors) if max_order is None else max_order
        seen: set[str] = set()
        out: list[tuple[str, ...]] = []
        for order in range(1, len(self.factors) + 1):
            for combo in itertools.combinations(self.factors, order):
                word = "".join(combo)
                if word in seen:
                    continue
                group = {word} | {a.lstrip("+-") for a in self.aliases(word)}
                group.discard("I")
                seen |= group
                kept = sorted(
                    (w for w in group if len(w) <= limit), key=lambda w: (len(w), w)
                )
                if kept:
                    out.append(tuple(kept))
        return tuple(out)


def _signed(word: str) -> tuple[int, str]:
    """Split a signed word into its sign and canonical word.

    Args:
        word: ``"ABC"``, ``"+ABC"`` or ``"-ABC"``.

    Returns:
        ``(+1 or -1, canonical word)``.

    References:
        [EQ-MEAS-DOE-001]. No other equation is evaluated.

    """
    text = word.strip().replace(" ", "")
    sign = -1 if text.startswith("-") else 1
    return sign, _canonical(text.lstrip("+-"))


def fractional_factorial(
    base_factors: int, generators: Mapping[str, str]
) -> FractionalFactorial:
    """Return a ``2^(k-p)`` fractional factorial from its generators.

    Args:
        base_factors: Number of base factors ``k - p`` (letters ``A`` ...).
        generators: Each generated factor (the next letters, in order) and
            its signed word in the base factors, for example ``{"D": "ABC"}``.

    Returns:
        The design with its defining relation and alias structure.

    Raises:
        ValueError: If a generator names a wrong letter or a word of fewer
            than two base factors.

    References:
        [EQ-MEAS-DOE-001], [REF-BOX-HUNTER-1961].

    """
    base = _letters(base_factors)
    extra = "".join(generators)
    factors = _letters(base_factors + len(extra))
    if extra != factors[base_factors:]:
        raise ValueError(
            f"generated factors must be {factors[base_factors:]!r} in order"
        )
    parsed: dict[str, tuple[int, str]] = {}
    for letter, word in generators.items():
        sign, canon = _signed(word)
        if canon == "I" or len(canon) < 2 or any(c not in base for c in canon):
            raise ValueError(
                f"generator {letter} = {word} must use two or more base factors"
            )
        parsed[letter] = (sign, canon)
    core = full_factorial(base_factors)
    rows = tuple(
        tuple(row)
        + tuple(
            float(sign) * math.prod(row[base.index(c)] for c in canon)
            for sign, canon in parsed.values()
        )
        for row in core
    )
    words: dict[str, int] = {}
    gens = [
        (sign, multiply_words(canon, letter))
        for letter, (sign, canon) in parsed.items()
    ]
    for size in range(1, len(gens) + 1):
        for combo in itertools.combinations(gens, size):
            sign = math.prod(s for s, _ in combo)
            word = "I"
            for _, w in combo:
                word = multiply_words(word, w)
            words[word] = sign
    ordered = sorted(words, key=lambda w: (len(w), w))
    signed = tuple(("+" if words[w] > 0 else "-") + w for w in ordered)
    return FractionalFactorial(factors, dict(generators), rows, signed)


def foldover(
    rows: Sequence[Sequence[float]], columns: Sequence[int] | None = None
) -> tuple[Row, ...]:
    """Return the design followed by its foldover.

    Args:
        rows: Coded design rows.
        columns: Columns whose signs are reversed in the second half;
            ``None`` reverses all (full foldover).

    Returns:
        The combined rows.

    References:
        [REF-MONTGOMERY-2017], [REF-BOX-HUNTER-1961]. No mathematical
        equation is evaluated.

    """
    width = len(rows[0])
    flip = set(range(width)) if columns is None else set(columns)
    second = tuple(tuple(-v if j in flip else v for j, v in enumerate(r)) for r in rows)
    return tuple(tuple(float(v) for v in r) for r in rows) + second


@dataclass(frozen=True)
class TwoLevelEffects:
    """Least-squares coefficients and effects of an unreplicated two-level design.

    Args:
        terms: Effect words in model order, ``"I"`` first.
        coefficients: Regression coefficient of each term (half the effect).
        effects: High-minus-low effect of each non-mean term.
        residual_sd_sequence: Residual standard deviation of the model with
            the mean and the ``j`` largest terms, ``j = 0, 1, ...``, while
            residual degrees of freedom remain.
        order_added: Terms in the order they enter that sequence.

    References:
        [EQ-MEAS-DOE-002], [REF-NIST-SEMATECH-DOE].

    """

    terms: tuple[str, ...]
    coefficients: Mapping[str, float]
    effects: Mapping[str, float]
    residual_sd_sequence: tuple[float, ...]
    order_added: tuple[str, ...]


def two_level_effects(
    rows: Sequence[Sequence[float]],
    response: Sequence[float],
    factors: str | None = None,
    terms: Sequence[str] | None = None,
) -> TwoLevelEffects:
    """Estimate coefficients and high-minus-low effects of an orthogonal design.

    For orthogonal ``+-1`` columns the least-squares coefficient of a term is
    ``x^T y / n`` and its high-minus-low effect is twice that
    [EQ-MEAS-DOE-002]. The residual standard deviation sequence refits the
    mean plus the largest terms by absolute coefficient.

    Args:
        rows: Coded rows with orthogonal ``+-1`` term columns.
        response: One response per row.
        factors: Letters naming the columns; defaults to ``A``, ``B``, ...
        terms: Effect words to estimate; defaults to every interaction of
            the factors (the saturated model of a full factorial).

    Returns:
        The coefficients, effects and residual SD sequence.

    Raises:
        ValueError: If the requested term columns are not mutually
            orthogonal (aliased or unbalanced terms).

    References:
        [EQ-MEAS-DOE-002], [REF-NIST-SEMATECH-DOE].

    """
    n = len(rows)
    y = [require_finite_real(v, name="response") for v in response]
    if len(y) != n:
        raise ValueError("one response per row is required")
    names = factors if factors is not None else _letters(len(rows[0]))
    if terms is None:
        words = [
            "".join(c)
            for order in range(1, len(names) + 1)
            for c in itertools.combinations(names, order)
        ]
    else:
        words = [_canonical(t) for t in terms if _canonical(t) != "I"]
    cols = {"I": tuple(1.0 for _ in rows)}
    cols.update({w: effect_column(rows, w, names) for w in words})
    keys = list(cols)
    for a, b in itertools.combinations(keys, 2):
        if (
            abs(math.fsum(u * v for u, v in zip(cols[a], cols[b], strict=True)))
            > 1e-9 * n
        ):
            raise ValueError(f"terms {a} and {b} are not orthogonal: they are aliased")
    coef = {
        k: math.fsum(u * v for u, v in zip(cols[k], y, strict=True)) / n for k in keys
    }
    effects = {k: 2.0 * coef[k] for k in keys if k != "I"}
    order = sorted(words, key=lambda w: -abs(coef[w]))
    sequence = []
    for j in range(len(order) + 1):
        dof = n - 1 - j
        if dof <= 0:
            break
        used = ["I", *order[:j]]
        rss = math.fsum(
            (y[i] - math.fsum(coef[k] * cols[k][i] for k in used)) ** 2
            for i in range(n)
        )
        sequence.append(math.sqrt(rss / dof))
    return TwoLevelEffects(tuple(keys), coef, effects, tuple(sequence), tuple(order))


@dataclass(frozen=True)
class LenthResult:
    """Lenth's pseudo standard error and margins for unreplicated contrasts.

    Args:
        s0: ``1.5 median |c_j|``.
        pse: Pseudo standard error.
        dof: Reference degrees of freedom ``m / 3``.
        margin_of_error: ``t(0.975, m/3) PSE`` for the default level.
        simultaneous_margin_of_error: ``t(gamma, m/3) PSE``.
        gamma: ``(1 + level^(1/m)) / 2``.
        active: Indices of contrasts whose magnitude exceeds the
            simultaneous margin.

    References:
        [EQ-MEAS-DOE-005], [REF-LENTH-1989].

    """

    s0: float
    pse: float
    dof: float
    margin_of_error: float
    simultaneous_margin_of_error: float
    gamma: float
    active: tuple[int, ...]


def lenth_test(contrasts: Sequence[float], level: float = 0.95) -> LenthResult:
    """Return Lenth's pseudo standard error, margin and simultaneous margin.

    ``s0 = 1.5 median|c|``; ``PSE = 1.5 median(|c_j| : |c_j| < 2.5 s0)``;
    margins use the t distribution with ``m/3`` degrees of freedom
    [EQ-MEAS-DOE-005]. The method assumes effect sparsity: with many active
    effects the PSE is inflated and power is lost.

    Args:
        contrasts: At least three contrasts (effects) of an unreplicated
            design.
        level: Confidence level of the margins.

    Returns:
        The result; ``active`` lists contrasts beyond the simultaneous margin.

    Raises:
        ValueError: If fewer than three contrasts are given or every
            contrast is zero.

    References:
        [EQ-MEAS-DOE-005], [REF-LENTH-1989].

    """
    c = [require_finite_real(v, name="contrast") for v in contrasts]
    m = len(c)
    if m < 3:
        raise ValueError("Lenth's method needs at least three contrasts")
    lev = require_finite_real(level, name="level")
    if not 0.0 < lev < 1.0:
        raise ValueError("level must be in (0, 1)")
    absolute = [abs(v) for v in c]
    s0 = 1.5 * _median(absolute)
    trimmed = [v for v in absolute if v < 2.5 * s0]
    if s0 == 0.0 or not trimmed:
        raise ValueError(
            "the pseudo standard error is zero; Lenth's method is undefined"
        )
    pse = 1.5 * _median(trimmed)
    dof = m / 3.0
    law = StudentT(dof)
    me = law.quantile(0.5 + lev / 2.0) * pse
    gamma = (1.0 + lev ** (1.0 / m)) / 2.0
    sme = law.quantile(gamma) * pse
    active = tuple(i for i, v in enumerate(absolute) if v > sme)
    return LenthResult(s0, pse, dof, me, sme, gamma, active)


def _median(values: Sequence[float]) -> float:
    """Return the median of a non-empty sequence.

    Args:
        values: Finite values.

    Returns:
        The middle value, or the mean of the two middle values.

    References:
        [REF-LENTH-1989]. No mathematical equation is evaluated.

    """
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


PB12_GENERATOR: tuple[int, ...] = (1, 1, -1, 1, 1, 1, -1, -1, -1, 1, -1)
"""Cyclic generator row of the 12-run screening design; the tests verify
``X^T X = 12 I``. Agreement with the row printed by Plackett and Burman (1946)
has not been checked against the paper."""


def plackett_burman_12() -> tuple[Row, ...]:
    """Return the 12-run, 11-factor two-level screening design.

    Rows 1 to 11 are cyclic shifts of :data:`PB12_GENERATOR`; row 12 is all
    ``-1``. Main-effect columns are orthogonal; each two-factor interaction
    column correlates ``+-1/3`` with the main effects it does not contain
    (partial aliasing), so an active interaction biases every main effect a
    little instead of one effect completely.

    Returns:
        Twelve coded rows.

    References:
        [REF-PLACKETT-BURMAN-1946]. No mathematical equation is evaluated.

    """
    g = PB12_GENERATOR
    rows = [tuple(float(g[(j - i) % 11]) for j in range(11)) for i in range(11)]
    rows.append(tuple(-1.0 for _ in range(11)))
    return tuple(rows)


def _is_prime(q: int) -> bool:
    """Return whether ``q`` is prime.

    Args:
        q: Integer.

    Returns:
        Primality.

    References:
        [REF-XIAO-LIN-BAI-2012]. No mathematical equation is evaluated.

    """
    return q >= 2 and all(q % d for d in range(2, math.isqrt(q) + 1))


def paley_conference_matrix(order: int) -> tuple[tuple[int, ...], ...]:
    """Return a symmetric conference matrix by the Paley construction.

    ``C = [[0, 1^T], [1, Q]]`` with ``Q[i][j] = chi(j - i)``, the quadratic
    character modulo a prime ``q = order - 1`` with ``q = 1 (mod 4)``; then
    ``C^T C = (order - 1) I`` [EQ-MEAS-DOE-004].

    Args:
        order: Matrix order; ``order - 1`` must be a prime congruent to 1
            modulo 4 (6, 14, 18, 30, 38, ...).

    Returns:
        The matrix with entries in ``{-1, 0, 1}``.

    Raises:
        ValueError: If the order is not supported.

    References:
        [EQ-MEAS-DOE-004], [REF-XIAO-LIN-BAI-2012].

    """
    q = order - 1
    if not _is_prime(q) or q % 4 != 1:
        raise ValueError("order - 1 must be a prime congruent to 1 modulo 4")
    squares = {(x * x) % q for x in range(1, q)}

    def chi(a: int) -> int:
        """Return the quadratic character of ``a`` modulo ``q``.

        References:
            [EQ-MEAS-DOE-004]. Legendre symbol: 0, 1 for a nonzero square, -1 otherwise.

        """
        a %= q
        return 0 if a == 0 else (1 if a in squares else -1)

    rows = [tuple([0] + [1] * q)]
    for i in range(q):
        rows.append(tuple([1] + [chi(j - i) for j in range(q)]))
    return tuple(rows)


def definitive_screening(factors: int) -> tuple[Row, ...]:
    """Return a definitive screening design from a Paley conference matrix.

    Rows of ``C``, of ``-C`` and one centre run: ``2m + 1`` runs for ``m``
    factors. Main effects are orthogonal to each other, to the quadratic
    effects and to the two-factor interactions [EQ-MEAS-DOE-004]. Only
    orders with a symmetric Paley matrix are supported; other even orders
    need conference matrices this library does not construct.

    Args:
        factors: Number of factors ``m`` with ``m - 1`` a prime congruent to
            1 modulo 4.

    Returns:
        The coded rows with levels ``-1``, ``0`` and ``+1``.

    References:
        [EQ-MEAS-DOE-004], [REF-XIAO-LIN-BAI-2012], [REF-JONES-NACHTSHEIM-2011].

    """
    c = paley_conference_matrix(factors)
    rows = [tuple(float(v) for v in r) for r in c]
    rows += [tuple(-float(v) for v in r) for r in c]
    rows.append(tuple(0.0 for _ in range(factors)))
    return tuple(rows)


def central_composite(
    k: int, alpha: str | float = "rotatable", center_points: int = 1
) -> tuple[Row, ...]:
    """Return a central composite design: factorial core, axial and centre runs.

    Args:
        k: Number of factors (2 or more).
        alpha: ``"rotatable"`` (``F^(1/4)`` with ``F = 2^k`` factorial runs),
            ``"face"`` (1) or a positive axial distance [EQ-MEAS-DOE-003].
        center_points: Number of centre runs (non-negative).

    Returns:
        ``2^k`` factorial, ``2k`` axial and the centre rows, in that order.

    References:
        [EQ-MEAS-DOE-003], [REF-BOX-WILSON-1951].

    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 2:
        raise ValueError("a central composite design needs at least two factors")
    if (
        isinstance(center_points, bool)
        or not isinstance(center_points, int)
        or center_points < 0
    ):
        raise ValueError("center_points must be a non-negative integer")
    core = full_factorial(k)
    if alpha == "rotatable":
        a = float(len(core)) ** 0.25
    elif alpha == "face":
        a = 1.0
    elif isinstance(alpha, str):
        raise ValueError("alpha must be 'rotatable', 'face' or a positive number")
    else:
        a = require_finite_real(alpha, name="alpha")
        if a <= 0.0:
            raise ValueError("alpha must be positive")
    axial = []
    for j in range(k):
        for s in (-a, a):
            axial.append(tuple(s if i == j else 0.0 for i in range(k)))
    centre = [tuple(0.0 for _ in range(k))] * center_points
    return core + tuple(axial) + tuple(centre)


def box_behnken(k: int, center_points: int = 1) -> tuple[Row, ...]:
    """Return a Box-Behnken design for three to five factors.

    Every pair of factors runs through the four ``+-1`` combinations with the
    other factors at 0, followed by the centre runs; for 3, 4 and 5 factors
    this gives 12, 24 and 40 edge runs. Larger designs use other incomplete
    block structures and are not provided.

    Args:
        k: Number of factors, 3 to 5.
        center_points: Number of centre runs.

    Returns:
        The coded rows.

    References:
        [REF-BOX-BEHNKEN-1960]. No mathematical equation is evaluated.

    """
    if isinstance(k, bool) or not isinstance(k, int) or not 3 <= k <= 5:
        raise ValueError("Box-Behnken designs are provided for 3 to 5 factors")
    if (
        isinstance(center_points, bool)
        or not isinstance(center_points, int)
        or center_points < 0
    ):
        raise ValueError("center_points must be a non-negative integer")
    rows = []
    for i, j in itertools.combinations(range(k), 2):
        for a, b in itertools.product((-1.0, 1.0), repeat=2):
            row = [0.0] * k
            row[i], row[j] = a, b
            rows.append(tuple(row))
    rows += [tuple(0.0 for _ in range(k))] * center_points
    return tuple(rows)


@dataclass(frozen=True)
class Factor:
    """A controlled factor with its physical range.

    Args:
        name: Factor name.
        low: Physical setting coded ``-1``.
        high: Physical setting coded ``+1``.
        unit: Unit symbol of the setting.
        hard_to_change: Whether resetting the factor between runs is costly
            (a split-plot candidate).

    References:
        [REF-MONTGOMERY-2017]. No mathematical equation is evaluated.

    """

    name: str
    low: float
    high: float
    unit: str = ""
    hard_to_change: bool = False

    def __post_init__(self) -> None:
        """Validate the range.

        References:
            [REF-MONTGOMERY-2017]. No mathematical equation is evaluated.

        """
        lo = require_finite_real(self.low, name="low")
        hi = require_finite_real(self.high, name="high")
        if not lo < hi:
            raise ValueError("low must be below high")

    def decode(self, coded: float) -> float:
        """Return the physical setting of a coded level.

        Args:
            coded: Coded level.

        Returns:
            ``centre + coded * half_range``.

        References:
            [EQ-MEAS-DOE-002], [REF-MONTGOMERY-2017].

        """
        centre = 0.5 * (self.low + self.high)
        half = 0.5 * (self.high - self.low)
        return centre + require_finite_real(coded, name="coded") * half

    def encode(self, value: float) -> float:
        """Return the coded level of a physical setting.

        Args:
            value: Physical setting.

        Returns:
            ``(value - centre) / half_range``.

        References:
            [EQ-MEAS-DOE-002], [REF-MONTGOMERY-2017].

        """
        centre = 0.5 * (self.low + self.high)
        half = 0.5 * (self.high - self.low)
        return (require_finite_real(value, name="value") - centre) / half


def decode_rows(
    rows: Sequence[Sequence[float]], factors: Sequence[Factor]
) -> tuple[Row, ...]:
    """Map coded rows to physical settings.

    Args:
        rows: Coded rows.
        factors: One factor per column.

    Returns:
        Physical rows.

    Raises:
        ValueError: If the widths disagree.

    References:
        [EQ-MEAS-DOE-002], [REF-MONTGOMERY-2017].

    """
    if any(len(r) != len(factors) for r in rows):
        raise ValueError("one factor per column is required")
    return tuple(
        tuple(f.decode(v) for f, v in zip(factors, r, strict=True)) for r in rows
    )


def randomize_rows(
    rows: Sequence[Sequence[float]], seed: int | RandomStream
) -> tuple[tuple[int, ...], tuple[Row, ...]]:
    """Return a seeded random execution order of design rows.

    Args:
        rows: Design rows in standard order.
        seed: Integer seed or stream (``None`` is refused).

    Returns:
        The standard-order indices in execution order and the rows in that
        order.

    References:
        [REF-MONTGOMERY-2017]. No mathematical equation is evaluated.

    """
    if seed is None:
        raise TypeError("a randomized order needs an explicit seed")
    order = list(range(len(rows)))
    resolve_stream(seed).child("design-rows").generator().shuffle(order)
    return tuple(order), tuple(tuple(float(v) for v in rows[i]) for i in order)


@dataclass(frozen=True)
class Estimability:
    """Rank diagnosis of a model matrix.

    Args:
        rank: Numerical rank.
        columns: Column names in order.
        dependent: Columns that are linear combinations of earlier columns
            (not estimable separately).

    References:
        [REF-MONTGOMERY-2017]. No mathematical equation is evaluated.

    """

    rank: int
    columns: tuple[str, ...]
    dependent: tuple[str, ...]

    @property
    def estimable(self) -> bool:
        """Return whether every column is estimable.

        References:
            [REF-MONTGOMERY-2017]. No mathematical equation is evaluated.

        """
        return not self.dependent


def check_estimability(
    columns: Mapping[str, Sequence[float]], *, rtol: float = 1e-10
) -> Estimability:
    """Find model columns that are linear combinations of earlier ones.

    Modified Gram-Schmidt in the given order: a column whose residual norm
    falls below ``rtol`` times its own norm is dependent. A block that
    coincides with a treatment (all of one treatment on one day) shows up as
    a dependent column.

    Args:
        columns: Named columns of equal length, in model order.
        rtol: Relative tolerance of the rank decision.

    Returns:
        The diagnosis.

    References:
        [REF-MONTGOMERY-2017]. No mathematical equation is evaluated.

    """
    names = list(columns)
    vectors = [[require_finite_real(v, name=k) for v in columns[k]] for k in names]
    if len({len(v) for v in vectors}) > 1:
        raise ValueError("columns must have equal length")
    basis: list[list[float]] = []
    dependent = []
    for name, v in zip(names, vectors, strict=True):
        norm0 = math.sqrt(math.fsum(x * x for x in v))
        r = list(v)
        for b in basis:
            p = math.fsum(x * y for x, y in zip(r, b, strict=True))
            r = [x - p * y for x, y in zip(r, b, strict=True)]
        norm = math.sqrt(math.fsum(x * x for x in r))
        if norm0 == 0.0 or norm <= rtol * norm0:
            dependent.append(name)
        else:
            basis.append([x / norm for x in r])
    return Estimability(len(basis), tuple(names), tuple(dependent))
