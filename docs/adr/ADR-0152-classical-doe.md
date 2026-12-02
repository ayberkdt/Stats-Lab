# ADR-0152: Classical two-level, screening and response-surface designs

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

`probstat.design` offered information-matrix optimal designs, Bayesian and
sequential design and, since ADR-0146, a seeded randomized run order. The
designs a laboratory actually runs first -- full and fractional two-level
factorials, screening designs, central composite and Box-Behnken designs --
and the analysis that matches an unreplicated factorial were missing. The
measurement roadmap (work package 07) asks for them with alias structure
reported honestly and every construction verified.

## Decision

1. **New module `design.factorial` (layer 5).** Coded levels are `-1` and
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
