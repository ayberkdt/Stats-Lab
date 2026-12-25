"""Two-level factorial, fractional factorial, screening and response-surface designs.

Factors are coded ``-1`` (low) and ``+1`` (high); :class:`Factor` maps the
codes to physical settings. Runs are listed in standard (Yates) order, the
first factor changing fastest; :func:`uncertis.measurement.design.randomized_run_order`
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

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import RandomStream, require_finite_real, resolve_stream
from uncertis.core._checks import finite_entries, integer_at_least, known_labels
from uncertis.core.random_streams import check_seed
from uncertis.stats.distributions import StudentT

Row = tuple[float, ...]

LETTERS = "ABCDEFGHJKLMNOPQRSTUVWXYZ"
"""Factor letters in order; ``I`` is reserved for the identity word."""


@_source("REF-BOX-HUNTER-1961", where=None, relation="background")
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


@_equation("EQ-MEAS-DOE-001")
@_source("REF-BOX-HUNTER-1961", where=None, relation="background")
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


@_equation("EQ-MEAS-DOE-001")
@_source("REF-BOX-HUNTER-1961", where=None, relation="background")
@_scientific_method(
    "uncertis.multiply_words", operation="measurement.design.effect_word_product"
)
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


@_source(
    "REF-MONTGOMERY-2017",
    where="9th edition, Section 6.4",
    review="locator_checked",
    relation="background",
)
@_source("REF-NIST-SEMATECH-DOE", where=None, relation="background")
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


@_equation("EQ-MEAS-DOE-002")
@_source(
    "REF-MONTGOMERY-2017",
    where="9th edition, Section 6.4",
    review="locator_checked",
    relation="background",
)
@_scientific_method(
    "uncertis.effect_column", operation="measurement.design.effect_contrast_column"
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

    Raises:
        ValueError: If a number is missing or infinite.

    References:
        [EQ-MEAS-DOE-002], [REF-MONTGOMERY-2017].

    """
    finite_entries(rows, "rows")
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
    @_equation("EQ-MEAS-DOE-001")
    @_source("REF-BOX-HUNTER-1961", where=None, relation="background")
    def resolution(self) -> int | None:
        """Return the length of the shortest defining word.

        Returns:
            The resolution, or ``None`` for a full factorial, which has no
            defining word.

        References:
            [EQ-MEAS-DOE-001], [REF-BOX-HUNTER-1961].

        """
        if not self.defining_words:
            return None
        return min(len(w.lstrip("+-")) for w in self.defining_words)

    @property
    @_equation("EQ-MEAS-DOE-001")
    @_source("REF-FRIES-HUNTER-1980", where=None, relation="background")
    def word_length_pattern(self) -> tuple[int, ...]:
        """Return ``(A_3, A_4, ...)``, the number of defining words of each length.

        References:
            [EQ-MEAS-DOE-001], [REF-FRIES-HUNTER-1980].

        """
        lengths = [len(w.lstrip("+-")) for w in self.defining_words]
        return tuple(lengths.count(n) for n in range(3, len(self.factors) + 1))

    @_equation("EQ-MEAS-DOE-001")
    @_source("REF-BOX-HUNTER-1961", where=None, relation="background")
    def defining_relation(self) -> str:
        """Return the defining relation as text, for example ``"I = ABCD"``.

        A full factorial has no defining word; its relation is the identity
        alone, ``"I"``.

        References:
            [EQ-MEAS-DOE-001], [REF-BOX-HUNTER-1961].

        """
        if not self.defining_words:
            return "I"
        words = [w[1:] if w.startswith("+") else w for w in self.defining_words]
        return "I = " + " = ".join(words)

    @_equation("EQ-MEAS-DOE-001")
    @_source("REF-BOX-HUNTER-1961", where=None, relation="background")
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

    @_equation("EQ-MEAS-DOE-001")
    @_source("REF-BOX-HUNTER-1961", where=None, relation="background")
    def alias_sets(self, max_order: int | None = None) -> tuple[tuple[str, ...], ...]:
        """Return every alias set of effects up to ``max_order`` letters.

        Args:
            max_order: Largest number of letters in the effects listed;
                ``None`` lists all.

        Returns:
            One tuple per estimable contrast, effects in canonical order,
            the lowest-order effect first.

        Raises:
            TypeError: If an integer is expected and something else is given.

        References:
            [EQ-MEAS-DOE-001], [REF-BOX-HUNTER-1961].

        """
        if max_order is not None:
            integer_at_least(max_order, "max_order")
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


@_equation("EQ-MEAS-DOE-001")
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


@_equation("EQ-MEAS-DOE-001")
@_source("REF-BOX-HUNTER-1961", where=None, relation="background")
@_scientific_method(
    "uncertis.fractional_factorial", operation="measurement.design.fractional_design"
)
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


@_source("REF-BOX-HUNTER-1961", where=None, relation="background")
@_source(
    "REF-MONTGOMERY-2017",
    where="9th edition, Sections 8.6 and 8.7",
    review="locator_checked",
    relation="background",
)
@_scientific_method("uncertis.foldover", operation="measurement.design.foldover_design")
def foldover(
    rows: Sequence[Sequence[float]], columns: Sequence[int] | None = None
) -> tuple[Row, ...]:
    """Return the design followed by its foldover.

    Args:
        rows: Coded design rows.
        columns: Zero-based column indices whose signs are reversed in the
            second half; ``None`` reverses all (full foldover).

    Returns:
        The combined rows.

    Raises:
        TypeError: If ``columns`` is a string or an index is not an integer.
        ValueError: If an index is not a column of the rows.

    References:
        [REF-MONTGOMERY-2017], [REF-BOX-HUNTER-1961]. No mathematical
        equation is evaluated.

    """
    width = len(rows[0])
    if columns is None:
        flip = set(range(width))
    else:
        if isinstance(columns, str):
            raise TypeError("columns must be a sequence of integer indices")
        for index in columns:
            if isinstance(index, bool) or not isinstance(index, int):
                raise TypeError(f"column index {index!r} is not an integer")
            if not 0 <= index < width:
                raise ValueError(
                    f"column index {index} is not a column of the {width}-column design"
                )
        flip = set(columns)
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


@_equation("EQ-MEAS-DOE-002")
@_source("REF-NIST-SEMATECH-DOE", where=None, relation="background")
@_scientific_method(
    "uncertis.two_level_effects", operation="measurement.design.effect_estimation"
)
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

    The divisor ``n`` equals the sum of squares ``x^T x`` of a column only
    when every entry is ``-1`` or ``+1``. Rows with other entries (a centre
    run of zeros, the zero rows of a definitive screening design, the axial
    points of a central composite design) are therefore refused rather than
    estimated with the wrong divisor; fit those designs by general least
    squares.

    Args:
        rows: Coded rows with orthogonal ``+-1`` term columns.
        response: One response per row.
        factors: Letters naming the columns; defaults to ``A``, ``B``, ...
        terms: Effect words to estimate, each at most once; defaults to every
            interaction of the factors (the saturated model of a full
            factorial).

    Returns:
        The coefficients, effects and residual SD sequence.

    Raises:
        ValueError: If a row entry is not ``-1`` or ``+1``, a term is listed
            twice (also under another spelling such as ``"AB"`` and
            ``"BA"``), or the requested term columns are not mutually
            orthogonal (aliased or unbalanced terms).

    References:
        [EQ-MEAS-DOE-002], [REF-NIST-SEMATECH-DOE].

    """
    n = len(rows)
    y = [require_finite_real(v, name="response") for v in response]
    if len(y) != n:
        raise ValueError("one response per row is required")
    names = factors if factors is not None else _letters(len(rows[0]))
    for i, row in enumerate(rows):
        for j, entry in enumerate(row):
            if entry not in (-1.0, 1.0):
                raise ValueError(
                    "two_level_effects needs coded rows of -1 and +1 only: "
                    f"row {i}, column {j} is {entry!r}"
                )
    if terms is None:
        words = [
            "".join(c)
            for order in range(1, len(names) + 1)
            for c in itertools.combinations(names, order)
        ]
    else:
        words = [_canonical(t) for t in terms if _canonical(t) != "I"]
        repeated = sorted({w for w in words if words.count(w) > 1})
        if repeated:
            raise ValueError(f"terms listed more than once: {', '.join(repeated)}")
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


@_equation("EQ-MEAS-DOE-005")
@_source("REF-LENTH-1989", where=None, relation="background")
@_scientific_method(
    "uncertis.lenth_test", operation="measurement.design.lenth_effect_screening"
)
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
        ValueError: If fewer than three contrasts are given, or the pseudo
            standard error is zero: that happens when every contrast is zero
            and, more generally, when at least half of the contrasts below
            ``2.5 s0`` are zero, so that their median is zero and every
            margin would be zero.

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
    pse = 1.5 * _median(trimmed) if trimmed else 0.0
    if pse == 0.0:
        raise ValueError(
            "the pseudo standard error is zero because at least half of the "
            "contrasts used for it are zero; Lenth's method is undefined"
        )
    dof = m / 3.0
    law = StudentT(dof)
    me = law.quantile(0.5 + lev / 2.0) * pse
    gamma = (1.0 + lev ** (1.0 / m)) / 2.0
    sme = law.quantile(gamma) * pse
    active = tuple(i for i, v in enumerate(absolute) if v > sme)
    return LenthResult(s0, pse, dof, me, sme, gamma, active)


@_source("REF-LENTH-1989", where=None, relation="background")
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


@_source("REF-PLACKETT-BURMAN-1946", where=None, relation="background")
@_scientific_method(
    "uncertis.plackett_burman_12", operation="measurement.design.screening_design"
)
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


@_source("REF-XIAO-LIN-BAI-2012", where=None, relation="background")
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


@_equation("EQ-MEAS-DOE-004")
@_source("REF-XIAO-LIN-BAI-2012", where=None, relation="background")
@_scientific_method(
    "uncertis.paley_conference_matrix", operation="measurement.design.conference_matrix"
)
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


@_equation("EQ-MEAS-DOE-004")
@_source("REF-JONES-NACHTSHEIM-2011", where=None, relation="background")
@_source("REF-XIAO-LIN-BAI-2012", where=None, relation="background")
@_scientific_method(
    "uncertis.definitive_screening", operation="measurement.design.screening_design"
)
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


@_equation("EQ-MEAS-DOE-003")
@_source("REF-BOX-WILSON-1951", where=None, relation="background")
@_scientific_method(
    "uncertis.central_composite", operation="measurement.design.response_surface_points"
)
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


@_source("REF-BOX-BEHNKEN-1960", where=None, relation="background")
@_scientific_method(
    "uncertis.box_behnken", operation="measurement.design.response_surface_design"
)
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

    @_source("REF-MONTGOMERY-2017", where=None, relation="background")
    def __post_init__(self) -> None:
        """Validate the range.

        References:
            [REF-MONTGOMERY-2017]. No mathematical equation is evaluated.

        """
        lo = require_finite_real(self.low, name="low")
        hi = require_finite_real(self.high, name="high")
        if not lo < hi:
            raise ValueError("low must be below high")

    @_equation("EQ-MEAS-DOE-002")
    @_source(
        "REF-MONTGOMERY-2017",
        where="9th edition, Section 6.9",
        review="locator_checked",
        relation="background",
    )
    @_scientific_method(
        "uncertis.factor.decode", operation="measurement.design.decode_coded_level"
    )
    def decode(self, coded: float) -> float:
        """Return the physical setting of a coded level.

        Args:
            coded: Coded level.

        Returns:
            ``centre + coded * half_range``. The centre and half range are
            formed from halves of the bounds, so a range wider than the
            largest double (``-1e308`` to ``1e308``) does not overflow.

        References:
            [EQ-MEAS-DOE-002], [REF-MONTGOMERY-2017].

        """
        centre = 0.5 * self.low + 0.5 * self.high
        half = 0.5 * self.high - 0.5 * self.low
        return centre + require_finite_real(coded, name="coded") * half

    @_equation("EQ-MEAS-DOE-002")
    @_source(
        "REF-MONTGOMERY-2017",
        where="9th edition, Section 6.9",
        review="locator_checked",
        relation="background",
    )
    def encode(self, value: float) -> float:
        """Return the coded level of a physical setting.

        Args:
            value: Physical setting.

        Returns:
            ``(value - centre) / half_range``.

        References:
            [EQ-MEAS-DOE-002], [REF-MONTGOMERY-2017].

        """
        centre = 0.5 * self.low + 0.5 * self.high
        half = 0.5 * self.high - 0.5 * self.low
        shifted = require_finite_real(value, name="value") - centre
        if math.isinf(shifted):
            return (0.5 * value - 0.5 * centre) / (0.5 * half)
        return shifted / half


@_equation("EQ-MEAS-DOE-002")
@_source(
    "REF-MONTGOMERY-2017",
    where="9th edition, Section 6.9",
    review="locator_checked",
    relation="background",
)
@_scientific_method(
    "uncertis.decode_rows", operation="measurement.design.factor_decoding"
)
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


@_source("REF-MONTGOMERY-2017", where=None, relation="background")
@_scientific_method(
    "uncertis.randomize_rows", operation="measurement.design.run_order_randomization"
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
    @_source("REF-MONTGOMERY-2017", where=None, relation="background")
    def estimable(self) -> bool:
        """Return whether every column is estimable.

        References:
            [REF-MONTGOMERY-2017]. No mathematical equation is evaluated.

        """
        return not self.dependent


@_source(
    "REF-UNCERTIS-API",
    where="docs/references.md#ref-uncertis-api",
    relation="background",
)
def _unit_scaled(values: Sequence[float]) -> list[float]:
    """Return ``values`` times the power of two that puts the largest in ``[1/2, 1)``.

    The scaling is exact for entries of the same order and leaves a zero
    column unchanged.

    References:
        Project API policy [REF-UNCERTIS-API]. No equation is evaluated.

    """
    largest = max((abs(v) for v in values), default=0.0)
    if largest == 0.0:
        return list(values)
    exponent = math.frexp(largest)[1]
    return [math.ldexp(v, -exponent) for v in values]


@_source("REF-MONTGOMERY-2017", where=None, relation="background")
@_scientific_method(
    "uncertis.check_estimability", operation="measurement.design.estimability_check"
)
def check_estimability(
    columns: Mapping[str, Sequence[float]], *, rtol: float = 1e-10
) -> Estimability:
    """Find model columns that are linear combinations of earlier ones.

    Modified Gram-Schmidt in the given order: a column whose residual norm
    falls below ``rtol`` times its own norm is dependent. A block that
    coincides with a treatment (all of one treatment on one day) shows up as
    a dependent column. Each column is first multiplied by the power of two
    that brings its largest entry into ``[1/2, 1)``; the decision is
    unchanged by that scaling, and squares of entries near ``1e-200`` or
    ``1e200`` neither underflow nor overflow.

    Args:
        columns: Named columns of equal length, in model order.
        rtol: Relative tolerance of the rank decision, finite and
            non-negative.

    Returns:
        The diagnosis.

    Raises:
        ValueError: If the columns differ in length or ``rtol`` is negative.

    References:
        [REF-MONTGOMERY-2017]. No mathematical equation is evaluated.

    """
    tolerance = require_finite_real(rtol, name="rtol")
    if tolerance < 0.0:
        raise ValueError("rtol must be non-negative")
    names = list(columns)
    vectors = [[require_finite_real(v, name=k) for v in columns[k]] for k in names]
    if len({len(v) for v in vectors}) > 1:
        raise ValueError("columns must have equal length")
    vectors = [_unit_scaled(v) for v in vectors]
    basis: list[list[float]] = []
    dependent = []
    for name, v in zip(names, vectors, strict=True):
        norm0 = math.sqrt(math.fsum(x * x for x in v))
        r = list(v)
        for b in basis:
            p = math.fsum(x * y for x, y in zip(r, b, strict=True))
            r = [x - p * y for x, y in zip(r, b, strict=True)]
        norm = math.sqrt(math.fsum(x * x for x in r))
        if norm0 == 0.0 or norm <= tolerance * norm0:
            dependent.append(name)
        else:
            basis.append([x / norm for x in r])
    return Estimability(len(basis), tuple(names), tuple(dependent))


# ---------------------------------------------------------------------------
# Minimum aberration and foldover augmentation
# ---------------------------------------------------------------------------


@_equation("EQ-MEAS-DOE-007")
@_source("REF-FRIES-HUNTER-1980", where=None, relation="background")
@_scientific_method(
    "uncertis.aberration_vector", operation="measurement.design.aberration_profile"
)
def aberration_vector(design: FractionalFactorial) -> tuple[int, ...]:
    """Return ``(A_1, A_2, ..., A_k)``, the defining words of each length.

    Unlike :attr:`FractionalFactorial.word_length_pattern`, which starts at
    length three, the vector includes the words of length one and two so that
    designs with a factor aliased to the mean or to another factor are never
    mistaken for resolution-three designs [EQ-MEAS-DOE-007].

    Args:
        design: A fractional factorial.

    Returns:
        Counts of defining words by length, lengths ``1`` to ``k``.

    References:
        [EQ-MEAS-DOE-007], [REF-FRIES-HUNTER-1980].

    """
    lengths = [len(w.lstrip("+-")) for w in design.defining_words]
    return tuple(lengths.count(n) for n in range(1, len(design.factors) + 1))


@dataclass(frozen=True)
class MinimumAberration:
    """The minimum-aberration ``2^(k-p)`` fraction.

    Args:
        design: A design attaining the minimum (the first in the search
            order).
        aberration: Its vector ``(A_1, ..., A_k)``.
        equivalent_generator_sets: How many sets of ``p`` generator words
            attain the same vector (a set is unordered; they are not reduced
            by relabelling the base factors).
        candidates: Number of generator sets examined.

    References:
        [EQ-MEAS-DOE-007], [REF-FRIES-HUNTER-1980].

    """

    design: FractionalFactorial
    aberration: tuple[int, ...]
    equivalent_generator_sets: int
    candidates: int


@_equation("EQ-MEAS-DOE-007")
@_source("REF-BOX-HUNTER-1961", where=None, relation="background")
@_source("REF-FRIES-HUNTER-1980", where=None, relation="background")
@_scientific_method(
    "uncertis.minimum_aberration",
    operation="measurement.design.regular_fraction_search",
)
def minimum_aberration(
    factors: int, fraction: int, *, max_candidates: int = 2_000_000
) -> MinimumAberration:
    """Search the regular ``2^(k-p)`` fractions for minimum aberration.

    Every set of ``p`` generator words (each at least two base letters) is
    scored by its word-length vector ``(A_1, A_2, ...)``; the minimum
    aberration design has the lexicographically smallest vector, so it
    minimizes ``A_3`` first (and fewer short words in general), then ``A_4``
    among the ties, and so on [EQ-MEAS-DOE-007]. The first difference decides.

    Args:
        factors: Total number of factors ``k``.
        fraction: Number of generators ``p`` (``1 <= p <= k - 2``).
        max_candidates: Largest number of generator sets to examine.

    Returns:
        The best design and the size of the search.

    Raises:
        ValueError: If the sizes are invalid or the search exceeds
            ``max_candidates``.

    References:
        [EQ-MEAS-DOE-007], [REF-FRIES-HUNTER-1980], [REF-BOX-HUNTER-1961].

    """
    integer_at_least(max_candidates, "max_candidates", 0)
    _letters(factors)
    if isinstance(fraction, bool) or not isinstance(fraction, int):
        raise TypeError("the number of generators must be an integer")
    base = factors - fraction
    if fraction < 1 or base < 2:
        raise ValueError("need at least one generator and two base factors")
    words = [
        sum(1 << j for j in combo)
        for size in range(2, base + 1)
        for combo in itertools.combinations(range(base), size)
    ]
    if math.comb(len(words), fraction) > max_candidates:
        raise ValueError("the generator search exceeds max_candidates")
    best: tuple[int, ...] | None = None
    best_set: tuple[int, ...] = ()
    ties = 0
    total = 0
    for chosen in itertools.combinations(words, fraction):
        total += 1
        gens = [w | (1 << (base + i)) for i, w in enumerate(chosen)]
        counts = [0] * (factors + 1)
        for mask in range(1, 1 << fraction):
            word = 0
            for i in range(fraction):
                if (mask >> i) & 1:
                    word ^= gens[i]
            counts[word.bit_count()] += 1
        vector = tuple(counts[1:])
        if best is None or vector < best:
            best, best_set, ties = vector, chosen, 1
        elif vector == best:
            ties += 1
    if best is None:
        raise ValueError("no generator set to search")
    letters = _letters(factors)
    generators = {
        letters[base + i]: "".join(letters[j] for j in range(base) if (w >> j) & 1)
        for i, w in enumerate(best_set)
    }
    return MinimumAberration(fractional_factorial(base, generators), best, ties, total)


@dataclass(frozen=True)
class AugmentedDesign:
    """A fractional factorial combined with its (partial) foldover.

    Args:
        factors: Factor letters.
        rows: The original runs followed by the foldover runs.
        folded_columns: Zero-based columns whose signs were reversed.
        defining_words: Signed words that remain defining after folding;
            empty when the combined design is a full factorial.
        block_column: Indicator ``-1`` (original runs) and ``+1`` (foldover
            runs), the block variable of the augmentation.

    References:
        [EQ-MEAS-DOE-007], [REF-BOX-HUNTER-1961].

    """

    factors: str
    rows: tuple[Row, ...]
    folded_columns: tuple[int, ...]
    defining_words: tuple[str, ...]
    block_column: tuple[float, ...]

    @property
    @_equation("EQ-MEAS-DOE-007")
    @_source("REF-BOX-HUNTER-1961", where=None, relation="background")
    def resolution(self) -> int | None:
        """Return the shortest remaining defining word, ``None`` if none remain.

        References:
            [EQ-MEAS-DOE-007], [REF-BOX-HUNTER-1961].

        """
        if not self.defining_words:
            return None
        return min(len(w.lstrip("+-")) for w in self.defining_words)

    @_equation("EQ-MEAS-DOE-007")
    @_source("REF-BOX-HUNTER-1961", where=None, relation="background")
    def aliases(self, effect: str) -> tuple[str, ...]:
        """Return the signed aliases of ``effect`` in the combined design.

        Args:
            effect: Effect word.

        Returns:
            One signed word per remaining defining word (empty for a full
            factorial).

        References:
            [EQ-MEAS-DOE-007], [REF-BOX-HUNTER-1961].

        """
        base = _canonical(effect)
        return tuple(w[0] + multiply_words(base, w[1:]) for w in self.defining_words)


@_equation("EQ-MEAS-DOE-007")
@_source("REF-BOX-HUNTER-1961", where=None, relation="background")
@_source(
    "REF-MONTGOMERY-2017",
    where="9th edition, Sections 8.6 and 8.7",
    review="locator_checked",
    relation="background",
)
@_scientific_method(
    "uncertis.foldover_design", operation="measurement.design.foldover_augmentation"
)
def foldover_design(
    design: FractionalFactorial, columns: Sequence[str] | None = None
) -> AugmentedDesign:
    """Augment a fraction with a foldover and report the new alias structure.

    Reversing the signs of the letters in ``S`` in a second block of runs
    flips the sign of a defining word ``W`` in that block by
    ``(-1)^|W cap S|``; the word stays defining in the combined design only
    if the number of its letters in ``S`` is even [EQ-MEAS-DOE-007]. A full
    foldover (``S`` all factors) therefore removes every odd-length word, and
    a single-factor foldover removes every word containing that factor, which
    separates the factor and its two-factor interactions from their aliases.

    Args:
        design: The original fraction.
        columns: Letters to reverse; ``None`` reverses all factors.

    Returns:
        The combined runs, the remaining defining words and the block
        indicator.

    Raises:
        ValueError: If a letter is not a factor of the design.

    References:
        [EQ-MEAS-DOE-007], [REF-BOX-HUNTER-1961], [REF-MONTGOMERY-2017].

    """
    letters = design.factors
    chosen = letters if columns is None else "".join(columns)
    if any(c not in letters for c in chosen):
        raise ValueError("fold letters must be factors of the design")
    positions = tuple(sorted({letters.index(c) for c in chosen}))
    rows = foldover(design.rows, positions)
    remaining = tuple(
        w
        for w in design.defining_words
        if sum(1 for c in w.lstrip("+-") if c in chosen) % 2 == 0
    )
    half = len(design.rows)
    block = tuple(-1.0 if i < half else 1.0 for i in range(2 * half))
    return AugmentedDesign(letters, rows, positions, remaining, block)


# ---------------------------------------------------------------------------
# Randomization (permutation) test of a factorial effect
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RandomizationTest:
    """Result of a randomization test of a factorial effect.

    Args:
        word: Effect word tested (empty for a bare column).
        statistic: Observed high-minus-low effect.
        p_value: Proportion of re-randomized assignments with a statistic at
            least as extreme (exact), or ``(1 + k) / (B + 1)`` for ``B``
            random draws with ``k`` extreme ones.
        alternative: ``"two-sided"``, ``"greater"`` or ``"less"``.
        exact: Whether every distinct assignment was enumerated.
        n_arrangements: Number of distinct assignments (exact) or draws.
        n_extreme: Number of assignments at least as extreme as observed.

    References:
        [EQ-MEAS-DOE-010], [REF-PHIPSON-SMYTH-2010].

    """

    word: str
    statistic: float
    p_value: float
    alternative: str
    exact: bool
    n_arrangements: int
    n_extreme: int


@_equation("EQ-MEAS-DOE-010")
def _distinct_permutations(values: Sequence[float]) -> list[tuple[float, ...]]:
    """List the distinct permutations of a multiset in lexicographic order.

    Args:
        values: Items of the multiset.

    Returns:
        Each distinct arrangement once.

    References:
        [EQ-MEAS-DOE-010]. No other equation is evaluated.

    """
    current = sorted(values)
    out = [tuple(current)]
    while True:
        i = len(current) - 2
        while i >= 0 and current[i] >= current[i + 1]:
            i -= 1
        if i < 0:
            return out
        j = len(current) - 1
        while current[j] <= current[i]:
            j -= 1
        current[i], current[j] = current[j], current[i]
        current[i + 1 :] = reversed(current[i + 1 :])
        out.append(tuple(current))


@_equation("EQ-MEAS-DOE-010")
def _multiset_count(values: Sequence[float]) -> int:
    """Return the number of distinct permutations of a multiset.

    Args:
        values: Items of the multiset.

    Returns:
        ``n! / prod(multiplicity!)``.

    References:
        [EQ-MEAS-DOE-010]. No other equation is evaluated.

    """
    counts: dict[float, int] = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    total = math.factorial(len(values))
    for c in counts.values():
        total //= math.factorial(c)
    return total


@_equation("EQ-MEAS-DOE-010")
@_source("REF-MONTGOMERY-2017", where=None, relation="background")
@_source("REF-PHIPSON-SMYTH-2010", where=None, relation="background")
@_scientific_method(
    "uncertis.column_randomization_test",
    operation="measurement.design.randomization_test_effect",
)
def column_randomization_test(
    column: Sequence[float],
    values: Sequence[float],
    *,
    strata: Sequence[object] | None = None,
    alternative: str = "two-sided",
    max_exact: int = 200_000,
    draws: int = 20_000,
    seed: int | RandomStream | None = None,
    word: str = "",
) -> RandomizationTest:
    """Randomization test of a balanced ``+-1`` contrast column.

    Under the sharp null hypothesis that the treatment has no effect on any
    unit, the values are fixed and only the assignment of the column to the
    units is random. The statistic is ``2 sum(c y) / n``, the high-minus-low
    effect, and its reference distribution is that of the column permuted
    uniformly over its distinct arrangements, within each stratum when
    strata are given (blocks, or whole plots) [EQ-MEAS-DOE-010]. All
    arrangements are enumerated when there are at most ``max_exact``;
    otherwise ``draws`` random re-assignments are used with the add-one
    p-value, which is never zero. Ties are decided within a tolerance of
    ``1e-9`` times ``2 sum|y| / n``, with no absolute floor, so the p-value
    does not depend on the scale of the values (``1e-310`` times a sample
    gives the p-value of the sample).

    Args:
        column: The contrast column ``c`` (``+-1`` entries).
        values: One value per column entry.
        strata: Stratum label of each entry; the column is permuted within
            strata only. ``None`` permutes over all entries.
        alternative: ``"two-sided"``, ``"greater"`` or ``"less"``.
        max_exact: Largest number of arrangements to enumerate.
        draws: Number of random draws when not exact.
        seed: Integer seed or stream, required when sampling.
        word: Label stored in the result.

    Returns:
        The test result.

    Raises:
        ValueError: If lengths differ, ``alternative`` is unknown or the
            number of draws is not positive.
        TypeError: If sampling is needed and ``seed`` is ``None``.

    References:
        [EQ-MEAS-DOE-010], [REF-PHIPSON-SMYTH-2010],
        [REF-MONTGOMERY-2017].

    """
    check_seed(seed)
    c = [require_finite_real(v, name="column") for v in column]
    y = [require_finite_real(v, name="values") for v in values]
    n = len(c)
    if len(y) != n or n < 2:
        raise ValueError("column and values need equal length of at least two")
    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError("alternative must be 'two-sided', 'greater' or 'less'")
    if isinstance(draws, bool) or not isinstance(draws, int) or draws < 1:
        raise ValueError("draws must be a positive integer")
    labels = list(strata) if strata is not None else [0] * n
    if len(labels) != n:
        raise ValueError("one stratum label per entry is required")
    groups: dict[object, list[int]] = {}
    for index, label in enumerate(labels):
        groups.setdefault(label, []).append(index)
    scale = 2.0 / n
    observed = scale * math.fsum(a * b for a, b in zip(c, y, strict=True))
    tol = 1e-9 * scale * math.fsum(abs(v) for v in y)
    total = 1
    for members in groups.values():
        total *= _multiset_count([c[i] for i in members])

    def extreme(value: float) -> bool:
        """Return whether a statistic is at least as extreme as observed.

        Args:
            value: Statistic of a re-randomized assignment.

        Returns:
            ``True`` for a tie or beyond, within a relative tolerance.

        References:
            [EQ-MEAS-DOE-010]. No other equation is evaluated.

        """
        if alternative == "two-sided":
            return abs(value) >= abs(observed) - tol
        if alternative == "greater":
            return value >= observed - tol
        return value <= observed + tol

    if total <= max_exact:
        sums = [0.0]
        for members in groups.values():
            ys = [y[i] for i in members]
            parts = [
                math.fsum(a * b for a, b in zip(arr, ys, strict=True))
                for arr in _distinct_permutations([c[i] for i in members])
            ]
            sums = [s + p for s in sums for p in parts]
        hits = sum(1 for s in sums if extreme(scale * s))
        return RandomizationTest(
            word, observed, hits / total, alternative, True, total, hits
        )
    if seed is None:
        raise TypeError("a Monte Carlo randomization test needs an explicit seed")
    rng = resolve_stream(seed).child("randomization-test").generator()
    hits = 0
    for _ in range(draws):
        stat = 0.0
        for members in groups.values():
            shuffled = [c[i] for i in members]
            rng.shuffle(shuffled)
            stat += math.fsum(a * y[i] for a, i in zip(shuffled, members, strict=True))
        if extreme(scale * stat):
            hits += 1
    return RandomizationTest(
        word, observed, (1 + hits) / (draws + 1), alternative, False, draws, hits
    )


@_equation("EQ-MEAS-DOE-010")
@_source("REF-PHIPSON-SMYTH-2010", where=None, relation="background")
@_scientific_method(
    "uncertis.randomization_test", operation="stats.inference.permutation_test"
)
def randomization_test(
    rows: Sequence[Sequence[float]],
    response: Sequence[float],
    word: str,
    factors: str | None = None,
    *,
    blocks: Sequence[object] | None = None,
    alternative: str = "two-sided",
    max_exact: int = 200_000,
    draws: int = 20_000,
    seed: int | RandomStream | None = None,
) -> RandomizationTest:
    """Randomization test of one effect of a two-level factorial.

    The reference distribution re-draws the assignment mechanism: the
    effect column is permuted over the runs (or within blocks), never across
    arbitrary rows of different blocks [EQ-MEAS-DOE-010].

    Args:
        rows: Coded design rows.
        response: One response per run.
        word: Effect word, for example ``"A"`` or ``"AB"``.
        factors: Letters naming the columns; defaults to ``A``, ``B``, ...
        blocks: Block label per run; assignments are permuted within blocks.
        alternative: ``"two-sided"``, ``"greater"`` or ``"less"``.
        max_exact: Largest number of arrangements to enumerate.
        draws: Number of random draws when not exact.
        seed: Integer seed or stream, required when sampling.

    Returns:
        The test result.

    Raises:
        ValueError: If a label is missing.

    References:
        [EQ-MEAS-DOE-010], [REF-PHIPSON-SMYTH-2010].

    """
    known_labels(blocks, "blocks")
    names = factors if factors is not None else _letters(len(rows[0]))
    canon = _canonical(word)
    if canon == "I":
        raise ValueError("the identity is not an effect")
    return column_randomization_test(
        effect_column(rows, canon, names),
        response,
        strata=blocks,
        alternative=alternative,
        max_exact=max_exact,
        draws=draws,
        seed=seed,
        word=canon,
    )
