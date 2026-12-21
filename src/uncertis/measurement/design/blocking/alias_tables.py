"""Alias tables of 2^(k-p) fractions, fold-over aliasing and inter-block information.

Three tools sit on top of :mod:`uncertis.measurement.design.factorial.two_level` and
:mod:`uncertis.measurement.design.blocking.incomplete_blocks`, which are imported and
not changed.

*Parity with a printed case study.* The NIST/SEMATECH sonoluminescent light
intensity study (section 5.6.2 of the e-Handbook) analyses a 16-run
``2^(7-3)`` fraction with generators ``5 = 234``, ``6 = 134`` and
``7 = 123``. :func:`nist_label` and :func:`word_from_nist_label` translate
between the library letters ``A`` .. ``G`` and the handbook's numbers
``1`` .. ``7`` (``BG`` is ``27``), and :func:`alias_effect_table` lists every
alias set with its high-minus-low effect, ranked by absolute size, and the
cumulative residual standard deviation of the model that adds the sets one
by one [EQ-MEAS-DOE-040], [EQ-MEAS-DOE-041].

*Fold-over aliasing.* :func:`foldover_aliasing` reports which defining words
survive a fold-over (those with an even number of reversed letters), which
words become confounded with the block indicator of the two halves, and
checks the algebra against a direct comparison of the columns of the
combined runs [EQ-MEAS-DOE-042].

*Inter-block information.* :func:`interblock_analysis` combines the
intra-block estimate of treatment effects of a balanced incomplete block design with the
estimate from the block totals, weighted by the inverse variances, which are estimated
from the data unless the variance components are supplied [EQ-MEAS-DOE-043],
[EQ-MEAS-DOE-044]. The block effects are random for this analysis;
:func:`uncertis.measurement.design.analyze_bibd` treats them as fixed.

References:
    [EQ-MEAS-DOE-040], [EQ-MEAS-DOE-041], [EQ-MEAS-DOE-042],
    [EQ-MEAS-DOE-043], [EQ-MEAS-DOE-044],
    [REF-NIST-SEMATECH-SONOLUMINESCENT], [REF-BOX-HUNTER-1961].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.measurement.design.blocking.incomplete_blocks import (
    BibdParameters,
    check_bibd,
)
from uncertis.measurement.design.factorial.two_level import (
    LETTERS,
    AugmentedDesign,
    FractionalFactorial,
    effect_column,
    foldover_design,
    multiply_words,
    two_level_effects,
)

# ---------------------------------------------------------------------------
# Numbering of the NIST handbook and the alias-effect table
# ---------------------------------------------------------------------------


@_equation("EQ-MEAS-DOE-040")
@_source(
    "REF-NIST-SEMATECH-SONOLUMINESCENT",
    where="Sections 5.6.2.1",
    relation="background",
)
@_scientific_method(
    "uncertis.nist_label", operation="measurement.design.effect_label_convention"
)
def nist_label(word: str) -> str:
    """Return the handbook label of an effect word, for example ``"27"``.

    Factor ``X1`` is the letter ``A``, ``X2`` is ``B`` and so on up to ``X9``
    (``J``), because the library skips the letter ``I``.

    Args:
        word: Effect word in library letters; ``"I"`` is the mean.

    Returns:
        The digits of the letters in factor order, ``"I"`` for the mean.

    Raises:
        ValueError: If the word has a letter beyond the ninth factor.

    References:
        [EQ-MEAS-DOE-040], [REF-NIST-SEMATECH-SONOLUMINESCENT].

    """
    canon = multiply_words(word, "I")
    if canon == "I":
        return "I"
    if any(LETTERS.index(c) >= 9 for c in canon):
        raise ValueError("handbook labels exist only for the first nine factors")
    return "".join(str(LETTERS.index(c) + 1) for c in canon)


@_equation("EQ-MEAS-DOE-040")
@_source(
    "REF-NIST-SEMATECH-SONOLUMINESCENT",
    where="Sections 5.6.2.1",
    relation="background",
)
@_scientific_method(
    "uncertis.word_from_nist_label",
    operation="measurement.design.effect_label_convention",
)
def word_from_nist_label(label: str) -> str:
    """Return the library word of a handbook label, for example ``"BG"``.

    Args:
        label: Digits ``1`` .. ``9`` without repeats, or ``"I"``.

    Returns:
        The word in library letters, in factor order.

    Raises:
        ValueError: If the label has a repeated or non-digit character or
            the digit ``0``.

    References:
        [EQ-MEAS-DOE-040], [REF-NIST-SEMATECH-SONOLUMINESCENT].

    """
    if label == "I":
        return "I"
    if (
        not label
        or not label.isdigit()
        or "0" in label
        or len(set(label)) != len(label)
    ):
        raise ValueError(f"{label!r} is not a handbook effect label")
    return multiply_words("".join(LETTERS[int(c) - 1] for c in label), "I")


@dataclass(frozen=True)
class AliasedEffect:
    """One estimable contrast of a fraction with the words it is confounded with.

    Args:
        words: Effect words of the alias set up to the requested order, lowest
            order first.
        estimates: High-minus-low effect obtained from the column of each
            word; equal up to sign for aliased words.
        effect: Effect of the first word of ``words``.
        coefficient: Half of ``effect``, the least-squares coefficient.

    References:
        [EQ-MEAS-DOE-040], [EQ-MEAS-DOE-041].

    """

    words: tuple[str, ...]
    estimates: tuple[tuple[str, float], ...]
    effect: float
    coefficient: float

    @_equation("EQ-MEAS-DOE-040")
    def labels(self) -> tuple[str, ...]:
        """Return the handbook labels of the words.

        Returns:
            One label per word, for example ``("13", "27", "46")``.

        References:
            [EQ-MEAS-DOE-040].

        """
        return tuple(nist_label(w) for w in self.words)


@dataclass(frozen=True)
class AliasEffectTable:
    """Ranked effects of a fraction and the cumulative residual deviation.

    Args:
        mean: Average response, the coefficient of the mean column.
        effects: Alias sets ranked by decreasing absolute effect.
        residual_sd: Residual standard deviation of the model with the mean
            and the ``j`` largest sets, ``j = 0, 1, ...``, while residual
            degrees of freedom remain.

    References:
        [EQ-MEAS-DOE-041], [REF-NIST-SEMATECH-SONOLUMINESCENT].

    """

    mean: float
    effects: tuple[AliasedEffect, ...]
    residual_sd: tuple[float, ...]

    @_equation("EQ-MEAS-DOE-041")
    def rank_of(self, word: str) -> int:
        """Return the zero-based rank of the alias set that contains ``word``.

        Args:
            word: Effect word in library letters.

        Returns:
            The position in :attr:`effects`.

        Raises:
            ValueError: If no listed set contains the word.

        References:
            [EQ-MEAS-DOE-041].

        """
        target = multiply_words(word, "I")
        for i, row in enumerate(self.effects):
            if target in row.words:
                return i
        raise ValueError(f"no listed alias set contains {word!r}")

    @_equation("EQ-MEAS-DOE-041")
    def effect_of(self, word: str) -> float:
        """Return the effect estimated from the column of ``word``.

        Args:
            word: Effect word in library letters.

        Returns:
            The high-minus-low effect of that column.

        Raises:
            ValueError: If no listed set contains the word.

        References:
            [EQ-MEAS-DOE-041].

        """
        target = multiply_words(word, "I")
        row = self.effects[self.rank_of(target)]
        return dict(row.estimates)[target]


@_equation("EQ-MEAS-DOE-041")
@_source(
    "REF-NIST-SEMATECH-SONOLUMINESCENT",
    where="Sections 5.6.2.6 and 5.6.2.8",
    relation="background",
)
@_scientific_method(
    "uncertis.alias_effect_table",
    operation="measurement.design.alias_structure_analysis",
)
def alias_effect_table(
    design: FractionalFactorial, response: Sequence[float], max_order: int = 3
) -> AliasEffectTable:
    """Estimate every alias set of a fraction and rank them by size.

    For orthogonal ``+-1`` columns the least-squares coefficient of a term is
    ``x^T y / n`` and the high-minus-low effect is twice that
    [EQ-MEAS-DOE-041]. One representative per alias set enters the model;
    the sets that contain a defining word (the aliases of the mean) are not
    listed. The residual standard deviation after ``j`` sets is
    ``sqrt(RSS_j / (n - 1 - j))`` with the sets added by decreasing absolute
    coefficient.

    Args:
        design: The fraction, for example from
            :func:`uncertis.measurement.design.fractional_factorial`.
        response: One response per run, in the row order of the design.
        max_order: Largest number of letters of a listed word.

    Returns:
        The mean, the ranked sets with the effect of each member word and
        the cumulative residual standard deviations.

    Raises:
        ValueError: If the number of responses differs from the number of
            runs or no alias set has a word of at most ``max_order`` letters.

    References:
        [EQ-MEAS-DOE-041], [REF-NIST-SEMATECH-SONOLUMINESCENT].

    """
    n = len(design.rows)
    y = [require_finite_real(v, name="response") for v in response]
    if len(y) != n:
        raise ValueError("one response per run is required")
    defining = {w.lstrip("+-") for w in design.defining_words}
    groups = [g for g in design.alias_sets(max_order) if g[0] not in defining]
    if not groups:
        raise ValueError("no alias set has a word of the requested order")
    fit = two_level_effects(design.rows, y, design.factors, [g[0] for g in groups])
    by_rep = {}
    for g in groups:
        estimates = tuple(
            (
                w,
                2.0
                * math.fsum(
                    c * v
                    for c, v in zip(
                        effect_column(design.rows, w, design.factors), y, strict=True
                    )
                )
                / n,
            )
            for w in g
        )
        by_rep[g[0]] = AliasedEffect(
            g, estimates, fit.effects[g[0]], fit.coefficients[g[0]]
        )
    ranked = tuple(by_rep[w] for w in fit.order_added)
    return AliasEffectTable(fit.coefficients["I"], ranked, fit.residual_sd_sequence)


# ---------------------------------------------------------------------------
# Fold-over aliasing
# ---------------------------------------------------------------------------


@_equation("EQ-MEAS-DOE-042")
def _word_key(word: str) -> tuple[int, int, str]:
    """Return the sort key of a word.

    Args:
        word: Effect word, ``"I"`` or ``"block"``.

    Returns:
        Mean first, block last, otherwise order then letters.

    References:
        [EQ-MEAS-DOE-042]. No mathematical equation is evaluated.

    """
    if word == "I":
        return (0, 0, word)
    if word == "block":
        return (2, 0, word)
    return (1, len(word), word)


@_equation("EQ-MEAS-DOE-042")
@_scientific_method(
    "uncertis.empirical_alias_sets",
    operation="measurement.design.alias_structure_analysis",
)
def empirical_alias_sets(
    rows: Sequence[Sequence[float]],
    factors: str,
    max_order: int,
    block: Sequence[float] | None = None,
) -> tuple[tuple[str, ...], ...]:
    """Group effect words whose columns are equal up to sign on the given runs.

    This compares the columns directly and uses no defining relation, so it
    checks an algebraic alias structure.

    Args:
        rows: Coded runs.
        factors: Letters naming the columns.
        max_order: Largest number of letters of a word compared.
        block: Optional block indicator, compared as the word ``"block"``.

    Returns:
        Groups of words (the mean ``"I"`` first when present, then by order
        and letters, ``"block"`` last), ordered by their first word.

    References:
        [EQ-MEAS-DOE-042]. No mathematical equation is evaluated beyond the
        comparison of columns.

    """
    columns: dict[str, tuple[float, ...]] = {"I": tuple(1.0 for _ in rows)}
    for order in range(1, max_order + 1):
        for combo in itertools.combinations(factors, order):
            word = "".join(combo)
            columns[word] = effect_column(rows, word, factors)
    if block is not None:
        columns["block"] = tuple(float(v) for v in block)
    groups: dict[tuple[float, ...], list[str]] = {}
    for word, col in columns.items():
        sign = -1.0 if col[0] < 0 else 1.0
        groups.setdefault(tuple(sign * v for v in col), []).append(word)

    ordered = [tuple(sorted(g, key=_word_key)) for g in groups.values()]
    return tuple(sorted(ordered, key=lambda g: _word_key(g[0])))


@dataclass(frozen=True)
class FoldoverAliasing:
    """Aliasing of a fraction augmented by a (partial) fold-over.

    Args:
        augmented: The combined runs, the surviving signed words and the
            block indicator.
        surviving_words: Defining words that remain defining (unsigned).
        removed_words: Defining words that are now confounded with the block
            indicator (unsigned).
        algebraic_sets: Alias sets up to ``max_order`` letters derived from
            the surviving and removed words.
        empirical_sets: The same sets found by comparing the columns of the
            combined runs.
        consistent: ``True`` when both partitions are equal.
        repeats_original_runs: ``True`` when the fold-over runs are exactly
            the original runs, so that the fold-over adds no new settings.
        max_order: Largest word length compared.

    References:
        [EQ-MEAS-DOE-042], [REF-BOX-HUNTER-1961].

    """

    augmented: AugmentedDesign
    surviving_words: tuple[str, ...]
    removed_words: tuple[str, ...]
    algebraic_sets: tuple[tuple[str, ...], ...]
    empirical_sets: tuple[tuple[str, ...], ...]
    consistent: bool
    repeats_original_runs: bool
    max_order: int


@_equation("EQ-MEAS-DOE-042")
@_source("REF-BOX-HUNTER-1961", where=None, relation="background")
@_scientific_method(
    "uncertis.foldover_aliasing", operation="measurement.design.fold_over_aliasing"
)
def foldover_aliasing(
    design: FractionalFactorial,
    columns: Sequence[str] | None = None,
    max_order: int = 4,
) -> FoldoverAliasing:
    """Derive and check the aliasing after a fold-over on the given letters.

    Reversing the letters in ``S`` in the second half multiplies the column
    of a word ``W`` by ``(-1)^|W cap S|`` there. A defining word with an even
    count in ``S`` keeps column ``+1`` on all runs and stays defining; one
    with an odd count is ``+1`` on the first half and ``-1`` on the second,
    which is the block indicator up to sign, so the word is confounded with
    blocks [EQ-MEAS-DOE-042]. With ``R`` the surviving words (a group) and
    ``U`` the removed ones, two words are aliased when their product is in
    ``R``, and a word is confounded with blocks when it lies in ``U R``.
    Derived here and compared with the direct column comparison.

    Args:
        design: The original fraction.
        columns: Letters reversed in the second half; ``None`` reverses all.
        max_order: Largest word length compared.

    Returns:
        The surviving and removed words, both alias partitions and whether
        they agree.

    Raises:
        ValueError: If a letter is not a factor of the design.

    References:
        [EQ-MEAS-DOE-042], [REF-BOX-HUNTER-1961].

    """
    augmented = foldover_design(design, columns)
    surviving = tuple(w.lstrip("+-") for w in augmented.defining_words)
    removed = tuple(
        w for w in (d.lstrip("+-") for d in design.defining_words) if w not in surviving
    )
    group = ["I", *surviving]

    def coset(word: str) -> frozenset[str]:
        """Return the words aliased with ``word`` through the surviving group.

        Args:
            word: Effect word.

        Returns:
            The products of the word with the surviving words and ``I``.

        References:
            [EQ-MEAS-DOE-042]. No mathematical equation is evaluated.

        """
        return frozenset(multiply_words(word, d) for d in group)

    block_words = (
        frozenset().union(*(coset(u) for u in removed)) if removed else frozenset()
    )
    algebraic: dict[frozenset[str] | str, list[str]] = {"block": ["block"]}
    for order in range(0, max_order + 1):
        for combo in itertools.combinations(design.factors, order):
            word = "".join(combo) or "I"
            algebraic.setdefault(
                "block" if word in block_words else coset(word), []
            ).append(word)

    alg_sets = tuple(
        sorted(
            (tuple(sorted(g, key=_word_key)) for g in algebraic.values()),
            key=lambda g: _word_key(g[0]),
        )
    )
    emp_sets = empirical_alias_sets(
        augmented.rows, design.factors, max_order, augmented.block_column
    )
    half = len(design.rows)
    original = {tuple(r) for r in augmented.rows[:half]}
    second = {tuple(r) for r in augmented.rows[half:]}
    return FoldoverAliasing(
        augmented=augmented,
        surviving_words=surviving,
        removed_words=removed,
        algebraic_sets=alg_sets,
        empirical_sets=emp_sets,
        consistent=set(alg_sets) == set(emp_sets),
        repeats_original_runs=original == second,
        max_order=max_order,
    )


# ---------------------------------------------------------------------------
# Inter-block information of a balanced incomplete block design
# ---------------------------------------------------------------------------


@_equation("EQ-MEAS-DOE-043")
@_scientific_method(
    "uncertis.interblock_weights",
    operation="measurement.design.blocked_contrast_precision",
)
def interblock_weights(
    parameters: BibdParameters, sigma2: float, sigma_b2: float
) -> tuple[float, float]:
    """Return the precisions of the intra- and inter-block contrast estimates.

    For treatment effects ``tau_i`` (summing to zero) the variance of
    ``tau_i - tau_j`` is ``2 / w_intra`` with
    ``w_intra = lambda v / (k sigma^2)`` within blocks and ``2 / w_inter``
    with ``w_inter = (r - lambda) / (k (sigma^2 + k sigma_b^2))`` from the
    block totals [EQ-MEAS-DOE-043].

    Args:
        parameters: ``(v, b, r, k, lambda)`` of the design.
        sigma2: Within-block error variance, ``>= 0``.
        sigma_b2: Block-effect variance, ``>= 0``.

    Returns:
        ``(w_intra, w_inter)``; ``w_intra`` is infinite when ``sigma2`` is 0.

    Raises:
        ValueError: If a variance is negative or not finite, or the blocks
            are complete.

    References:
        [EQ-MEAS-DOE-043].

    """
    s2 = require_finite_real(sigma2, name="sigma2")
    sb2 = require_finite_real(sigma_b2, name="sigma_b2")
    if s2 < 0.0 or sb2 < 0.0:
        raise ValueError("variances must be non-negative")
    v, k, r, lam = parameters.v, parameters.k, parameters.r, parameters.lam
    if k >= v or r <= lam:
        raise ValueError("complete blocks have no inter-block information")
    w_intra = math.inf if s2 == 0.0 else lam * v / (k * s2)
    w_inter = (r - lam) / (k * (s2 + k * sb2)) if s2 + k * sb2 > 0.0 else math.inf
    return w_intra, w_inter


@_equation("EQ-MEAS-DOE-044")
@_scientific_method(
    "uncertis.combined_contrast_variance",
    operation="measurement.design.blocked_contrast_precision",
)
def combined_contrast_variance(
    parameters: BibdParameters, sigma2: float, sigma_b2: float
) -> float:
    """Return the variance of a treatment difference at the true weights.

    The intra- and inter-block estimates are uncorrelated, so the combined
    variance of ``tau_i - tau_j`` is ``2 / (w_intra + w_inter)``
    [EQ-MEAS-DOE-044]. With ``sigma_b2 = 0`` it is ``2 sigma^2 / r``.

    Args:
        parameters: ``(v, b, r, k, lambda)`` of the design.
        sigma2: Within-block error variance.
        sigma_b2: Block-effect variance.

    Returns:
        The variance of the weighted combination of a treatment difference.

    References:
        [EQ-MEAS-DOE-044].

    """
    w1, w2 = interblock_weights(parameters, sigma2, sigma_b2)
    if math.isinf(w1) or math.isinf(w2):
        return 0.0
    return 2.0 / (w1 + w2)


@dataclass(frozen=True)
class InterblockFit:
    """Intra-block, inter-block and combined estimates of treatment effects.

    Args:
        parameters: ``(v, b, r, k, lambda)``.
        treatments: Treatment labels in order of first appearance.
        intra_effects: Within-block estimates ``k Q_i / (lambda v)``.
        inter_effects: Estimates from the block totals,
            ``(P_i - r G / b) / (r - lambda)``.
        combined_effects: Precision-weighted combination.
        sigma2: Within-block variance used.
        sigma_b2: Block-effect variance used.
        weight_intra: Precision ``w_intra`` of a contrast.
        weight_inter: Precision ``w_inter`` of a contrast.
        intra_variance: Variance of a difference of two intra-block effects.
        inter_variance: Variance of a difference of two inter-block effects.
        combined_variance: Variance of a difference of two combined effects,
            treating the weights as known.
        estimated: ``True`` when the variances came from the data.
        truncated: ``True`` when the estimated block-total variance fell
            below the within-block variance and was raised to it.
        df_inter: ``b - v``, degrees of freedom of the block-total variance.

    References:
        [EQ-MEAS-DOE-043], [EQ-MEAS-DOE-044].

    """

    parameters: BibdParameters
    treatments: tuple[str, ...]
    intra_effects: tuple[float, ...]
    inter_effects: tuple[float, ...]
    combined_effects: tuple[float, ...]
    sigma2: float
    sigma_b2: float
    weight_intra: float
    weight_inter: float
    intra_variance: float
    inter_variance: float
    combined_variance: float
    estimated: bool
    truncated: bool
    df_inter: int


@_equation("EQ-MEAS-DOE-043")
@_equation("EQ-MEAS-DOE-044")
@_scientific_method(
    "uncertis.interblock_analysis", operation="measurement.design.interblock_recovery"
)
def interblock_analysis(
    blocks: Sequence[Sequence[object]],
    response: Sequence[Sequence[float]],
    sigma2: float | None = None,
    sigma_b2: float | None = None,
) -> InterblockFit:
    """Recover inter-block information of a balanced incomplete block design.

    With block totals ``B_j``, grand total ``G``, treatment totals ``T_i``,
    ``P_i`` the sum of the totals of the blocks that contain treatment ``i``
    and ``Q_i = T_i - P_i / k``, the model
    ``y = mu + tau_i + beta_j + e`` with random ``beta_j ~ (0, sigma_b^2)``
    and ``e ~ (0, sigma^2)`` gives two estimates of the effects with
    ``sum tau = 0``: ``tau_i = k Q_i / (lambda v)`` within blocks and
    ``tau_i = (P_i - r G / b) / (r - lambda)`` from the block totals; they
    are uncorrelated and are combined with weights proportional to their
    precisions [EQ-MEAS-DOE-043], [EQ-MEAS-DOE-044]. Without supplied
    variances ``sigma^2`` is the intra-block residual mean square on
    ``b k - b - v + 1`` degrees of freedom and the block-total variance
    ``sigma_B^2 = sigma^2 + k sigma_b^2`` is the residual of the block
    totals after the treatments on ``b - v`` degrees of freedom, raised to
    ``sigma^2`` if it is smaller (then ``sigma_b^2 = 0``). The variance
    returned for the combined contrast treats the estimated weights as
    known, so it is optimistic. Derived here.

    Args:
        blocks: Treatment labels of each block.
        response: Responses aligned with ``blocks``.
        sigma2: Known within-block variance; give it with ``sigma_b2``.
        sigma_b2: Known block-effect variance; give it with ``sigma2``.

    Returns:
        The three sets of effects, the weights and the contrast variances.

    Raises:
        ValueError: If the blocks are not a BIBD, the shapes differ, a
            response is not finite, the blocks are complete, only one of the
            two variances is given, or (when estimating) ``b <= v`` or no
            error degrees of freedom remain.

    References:
        [EQ-MEAS-DOE-043], [EQ-MEAS-DOE-044].

    """
    labels = [[str(t) for t in block] for block in blocks]
    found = check_bibd(labels)
    if not found.is_bibd:
        raise ValueError("not a BIBD: " + "; ".join(found.violations))
    if len(response) != len(labels) or any(
        len(y) != len(b) for y, b in zip(response, labels, strict=True)
    ):
        raise ValueError("response must have the same shape as the blocks")
    if (sigma2 is None) != (sigma_b2 is None):
        raise ValueError("give both variances or neither")
    y = [[require_finite_real(x, name="response") for x in row] for row in response]
    par = BibdParameters(
        found.treatments,
        found.blocks,
        found.replication,
        found.block_size,
        found.concurrence,
    )
    v, b, r, k, lam = par.v, par.b, par.r, par.k, par.lam
    if k >= v:
        raise ValueError("complete blocks have no inter-block information")
    order: list[str] = []
    for block in labels:
        for t in block:
            if t not in order:
                order.append(t)
    totals = dict.fromkeys(order, 0.0)
    for block, row in zip(labels, y, strict=True):
        for t, x in zip(block, row, strict=True):
            totals[t] += x
    block_totals = [math.fsum(row) for row in y]
    grand = math.fsum(block_totals)
    n_runs = b * k
    p = {
        t: math.fsum(block_totals[j] for j, blk in enumerate(labels) if t in blk)
        for t in order
    }
    q = {t: totals[t] - p[t] / k for t in order}
    intra = tuple(k * q[t] / (lam * v) for t in order)
    inter = tuple((p[t] - r * grand / b) / (r - lam) for t in order)
    estimated = sigma2 is None
    truncated = False
    if sigma2 is None or sigma_b2 is None:
        df_e = n_runs - b - v + 1
        if df_e <= 0 or b <= v:
            raise ValueError(
                "estimating the weights needs b > v and error degrees of freedom"
            )
        correction = grand**2 / n_runs
        ss_total = math.fsum(x * x for row in y for x in row) - correction
        ss_blocks = math.fsum(bt * bt for bt in block_totals) / k - correction
        ss_trt = k * math.fsum(qi * qi for qi in q.values()) / (lam * v)
        s2 = max(ss_total - ss_blocks - ss_trt, 0.0) / df_e
        fitted = (r - lam) * math.fsum(e * e for e in inter) / k
        sb_total = max(ss_blocks - fitted, 0.0) / (b - v)
        truncated = sb_total < s2
        sb_total = max(sb_total, s2)
        sb2 = (sb_total - s2) / k
    else:
        s2 = require_finite_real(sigma2, name="sigma2")
        sb2 = require_finite_real(sigma_b2, name="sigma_b2")
    w1, w2 = interblock_weights(par, s2, sb2)
    if math.isinf(w1) or math.isinf(w2):
        combined = intra if math.isinf(w1) else inter
    else:
        combined = tuple(
            (w1 * a + w2 * c) / (w1 + w2) for a, c in zip(intra, inter, strict=True)
        )
    return InterblockFit(
        parameters=par,
        treatments=tuple(order),
        intra_effects=intra,
        inter_effects=inter,
        combined_effects=combined,
        sigma2=s2,
        sigma_b2=sb2,
        weight_intra=w1,
        weight_inter=w2,
        intra_variance=0.0 if math.isinf(w1) else 2.0 / w1,
        inter_variance=0.0 if math.isinf(w2) else 2.0 / w2,
        combined_variance=combined_contrast_variance(par, s2, sb2),
        estimated=estimated,
        truncated=truncated,
        df_inter=b - v,
    )
