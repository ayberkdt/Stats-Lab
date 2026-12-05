# ADR-0152: Classical two-level, screening and response-surface designs

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

`uncertis.measurement.design` offered information-matrix optimal designs, Bayesian and
sequential design and, since ADR-0146, a seeded randomized run order. The
designs a laboratory actually runs first -- full and fractional two-level
factorials, screening designs, central composite and Box-Behnken designs --
and the analysis that matches an unreplicated factorial were missing. The
measurement roadmap (work package 07) asks for them with alias structure
reported honestly and every construction verified.

## Decision

1. **New module `measurement.design.factorial.two_level` (layer 5).** Coded levels are `-1` and
   `+1`; runs are in standard order with the first factor changing fastest;
   `Factor` maps codes to physical settings and `randomize_rows` gives a
   seeded execution order.
2. **Fractional factorials by GF(2) word algebra** [EQ-MEAS-DOE-001].
   `fractional_factorial(k - p, {"D": "ABC", ...})` returns the runs, the
   signed defining words, the resolution, the word-length pattern
   `(A_3, A_4, ...)` and alias sets. Aliased effects are one estimable
   contrast; `two_level_effects` refuses to estimate two aliased terms
   separately.
3. **Coefficients and effects are named apart** [EQ-MEAS-DOE-002]. For
   orthogonal `+-1` columns the regression coefficient is `x^T y / n` and the
   high-minus-low effect is twice that. The NIST eddy-current case shows why:
   its table titled "Effect Estimate" lists coefficients.
4. **Only verified screening constructions.** The 12-run Plackett-Burman
   design from a cyclic generator (checked by `X^T X = 12 I`; agreement with
   the 1946 table is not claimed) and definitive screening designs from
   symmetric Paley conference matrices of order `q + 1` for a prime
   `q = 1 (mod 4)` (6, 14, 18, 30, ... factors) [EQ-MEAS-DOE-004]. Other
   orders are refused rather than approximated.
5. **Response-surface designs.** Central composite designs with rotatable,
   face-centred or explicit axial distance [EQ-MEAS-DOE-003]; Box-Behnken
   designs for three to five factors, the cases built from all factor pairs.
6. **Lenth's method as a labelled screening tool** [EQ-MEAS-DOE-005]. The
   constants are the commonly quoted ones; the paper was not read, and the
   bibliography and the equation record say so.
7. **Estimability check.** `check_estimability` finds model columns that are
   linear combinations of earlier ones, so a treatment confounded with a
   block is reported instead of estimated.

## Consequences

- Split-plot designs with REML and Kenward-Roger degrees of freedom,
  mixture designs, minimum-aberration search, augmentation and the
  permutation analysis of section C of the work package are not part of
  this decision.
- Plots of alias maps, effects and response surfaces are left to the
  visualization layer.

## Verification evidence

`tests/test_doe_factorial.py`, with fixture IDs in the test names:

- FX-07-FRAC-2-4-1: `I = ABCD`, resolution 4, the seven alias pairs, and
  agreement of the GF(2) algebra with enumeration of all effect columns.
- FX-07-NIST-EDDY: the eight coefficients, seven effects and the residual
  standard deviation sequence from 1.74106 to 0.180312.
- FX-07-PB12, FX-07-DSD-6 (with the orthogonality checks repeated for 14 and
  18 factors), FX-07-CCD-BBD and FX-07-LENTH (with the loss of power when
  half of the effects are active).
- A treatment confounded with day fails estimability; a main-effects-only
  reading of the `C = AB` half fraction attributes a planted `AB`
  interaction to `C`.

References: [REF-BOX-HUNTER-1961], [REF-NIST-SEMATECH-DOE],
[REF-XIAO-LIN-BAI-2012], [REF-LENTH-1989].


## Amendment: split-plot, mixtures, minimum aberration and randomization tests

The first decision left the restricted-randomization designs, the choice
among fractions of one size, augmentation and the permutation analysis open.
They are added without changing the factorial API.

**Decision.**

1. **`measurement.design.split_plot.layout` (layer 5).** `randomized_split_plot` builds a
   replicated whole-plot factorial with the full sub-plot factorial inside
   each whole plot; whole plots and, within each, sub-plot runs are shuffled
   from a required seed. `analyze_split_plot` gives the effects with the
   whole-plot error for whole-plot words and the sub-plot error for all
   others, the variance components `sigma^2` and `sigma_w^2` and, for
   comparison, the pooled (naive) standard error [EQ-MEAS-DOE-006].
   `split_plot_reml` fits the same model through
   `stats.inference.fit_linear_mixed_model` with a whole-plot random intercept. One
   replicate is refused, because there is no whole-plot error. The stratum
   degrees of freedom are exact for balanced plans, so Kenward-Roger is not
   applied; unbalanced, missing-run and non-factorial split plots, and the
   split-plot optimal design of the roadmap, are not implemented.
2. **`measurement.design.factorial.mixtures` (layer 5).** `simplex_lattice`, `simplex_centroid`,
   `pseudo_components` for lower bounds, and the Scheffe linear, quadratic,
   special cubic and full cubic models without an intercept; `fit_scheffe`
   refuses a design that does not support the model [EQ-MEAS-DOE-008,
   EQ-MEAS-DOE-009]. Upper bounds, multicomponent constraints and
   extreme-vertices designs are not implemented.
3. **Minimum aberration and foldover in `measurement.design.factorial.two_level`.**
   `minimum_aberration(k, p)` searches all sets of `p` generator words and
   returns the lexicographically smallest aberration vector
   `(A_1, A_2, ...)`; the vector starts at length one so that a design with a
   duplicated column is never preferred to a resolution III design.
   `foldover_design` reports the defining words that survive a full or
   partial foldover and the block indicator [EQ-MEAS-DOE-007]. The search
   does not reduce generator sets by relabelling factors, so the tie count is
   a count of generator sets, not of non-isomorphic designs.
4. **Randomization tests.** `randomization_test` and
   `column_randomization_test` permute an effect column over all runs or
   within blocks, exactly when the number of distinct arrangements is at most
   `max_exact` and otherwise by seeded sampling with the add-one p-value;
   `split_plot_randomization_test` follows the restriction (whole-plot
   settings across whole plots, sub-plot columns within whole plots)
   [EQ-MEAS-DOE-010].

**Consequences.**

- The earlier statement that these items are outside the decision no longer
  holds for the balanced cases listed above; the remaining items are
  unbalanced split plots with Kenward-Roger degrees of freedom, split-plot
  optimal design, constrained mixture regions and non-regular
  (Plackett-Burman) aberration.
- A randomization test is valid for the sharp null only; it does not test an
  average effect when units respond differently.

**Verification evidence.** `tests/test_design_split_plot_mixtures.py`
(32 tests; the work package has no stored fixture for these designs, so the
values are analytic or enumerated):

- Mixtures: lattice counts `C(q+m-1, m)` and centroid counts `2^q - 1` for
  several `q`, vertices and the overall centroid present, all rows summing to
  one; the closed-form saturated Scheffe fits (`b_ij = 4 y_ij - 2 y_i - 2 y_j`
  and the special cubic `b_123`); replicated vertices with `s^2 = 2 delta^2`.
- Minimum aberration: `2^(7-2)` has vector `(0, 0, 0, 1, 2, 0, 0)`
  (`F = ABC`, `G = ABDE`, 325 generator sets examined, 40 attaining it), and
  the search equals an independent bit-mask enumeration for `2^(5-1)`,
  `2^(6-2)`, `2^(7-2)`, `2^(7-3)` and `2^(8-3)`. Foldover: the saturated
  `2^(7-4)` becomes resolution IV with seven four-letter words, matching the
  constant columns found by enumeration; `2^(4-1)` folded on `A` is the full
  `2^4` with every main effect and two-factor interaction estimable.
- Split plot: whole plots are contiguous and complete, with the independent
  count equal to the whole plots; exact stratum mean squares `MS_W = 36`,
  `MS_S = 4` and standard errors `4.24264` and `1.41421` against the pooled
  `3.16228`; the sum-of-squares identity at relative `1e-12`; REML agrees
  with the ANOVA estimators; over 1000 seeded simulations the stratum
  standard error is unbiased within 4 Monte Carlo standard errors and the
  pooled one is not.
- Randomization: the exact `p = 2/70` on the `2^3` indicator response, the
  `36` within-block arrangements, `P(p <= alpha) <= alpha` over all 70
  assignments, and the sampled p-value within 4 Monte Carlo standard errors
  of the exact one; whole-plot and sub-plot tests equal brute-force
  enumeration over 70 and 256 arrangements.

References: [REF-JONES-NACHTSHEIM-2009], [REF-SCHEFFE-1958],
[REF-CORNELL-2002], [REF-FRIES-HUNTER-1980], [REF-PHIPSON-SMYTH-2010],
[REF-PATTERSON-THOMPSON-1971].
