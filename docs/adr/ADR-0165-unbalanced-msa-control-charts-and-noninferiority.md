# ADR-0165: Unbalanced gauge studies, Shewhart charts, varying-truth agreement and noninferiority

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

`measurement.quality_control.msa` covers balanced gauge studies by ANOVA, and
`measurement.comparison.proficiency` gives limits of agreement for repeated readings
when the true value of an individual is constant. Work package 06 of the
measurement roadmap also asks for unbalanced crossed studies by REML with
interval estimates (06 B2, B3), control charts for check standards (06 C1)
and the agreement case where the true value varies (06 C2); work package 13
asks for noninferiority with a correct one-sided bound (13 A2) and
meta-analysis with heterogeneity reported (13 B). Control-chart constants are
usually copied from tables; the roadmap's rule is to compute what can be
computed.

## Decision

New module `measurement.quality_control.unbalanced_studies` (layer 5), standard library only:

1. **`unbalanced_gauge_study`** fits the crossed part x operator study with
   unequal replicates or missing cells by REML through
   `stats.inference.fit_linear_mixed_model` [EQ-MEAS-MSA-006].
   - Components that REML would estimate below zero are set to zero and
     listed in `boundary`; they are not clamped silently.
   - Each component gets a **Satterthwaite-type interval**: degrees of
     freedom `2 e^2 / Var(e)` from the inverse REML information matrix,
     computed in the module as `1/2 ||Z_k' P Z_l||_F^2`, then a scaled
     chi-square interval. The roadmap names Satterthwaite (R96) and the
     modified large-sample intervals of Graybill and Wang (R98); only the
     first is implemented, because the second needs mean-square
     combinations that unbalanced designs do not have. The method name is
     stored in every interval.
   - A boundary component has the lower limit zero and no upper limit
     (`nan`); the information is computed without it.
   - Balanced designs are also run through `crossed_gauge_study` and the
     result says whether REML reproduces the ANOVA components.
2. **Control charts** [EQ-MEAS-MSA-007], [EQ-MEAS-MSA-008]:
   - `c4_constant` in closed form with the log-gamma function;
     `d2_constant` and `d3_constant` by composite Gauss-Legendre
     quadrature of the range distribution; `chart_constants` derives
     `A2, A3, D3, D4, B3, B4` for any multiplier. No table is stored.
   - `xbar_r_chart`, `xbar_s_chart` and `individuals_chart` (moving range
     of span `w`, with `d2(w)`, `d3(w)`) return the points, centers,
     limits (cut at zero where a statistic is non-negative) and the
     indices outside the limits. Limits are Phase I estimates; their own
     uncertainty is not propagated.
   - `western_electric_signals` and the `run_rules` option implement four
     run rules [EQ-MEAS-MSA-009]; the length of the one-sided run is a
     parameter because conventions differ.
3. **`repeated_agreement_varying_truth`** [EQ-MEAS-MSA-010]: paired
   readings per individual whose true value changes pair by pair; the
   one-way ANOVA of the differences gives the between- and within-individual
   variances; the bias interval uses the individual (cluster) level and the
   interval that pools all pairs is returned beside it.
4. **Work package 13**: `noninferiority_test`,
   `noninferiority_from_samples` [EQ-MEAS-INT-007] (one-sided bound, p-value
   and decision; normal, Student or Welch reference) and
   `random_effects_meta` [EQ-MEAS-INT-008], a wrapper over
   `consensus_value` that reports `tau^2` (raw and truncated), `I^2`, the
   `Q` p-value, the Wald and Knapp-Hartung intervals and the prediction
   interval `mu +- t_(k-2) sqrt(tau^2 + u(mu)^2)`.

## Consequences

- Not implemented: modified large-sample, bootstrap and Bayesian intervals
  for the variance components, Kenward-Roger degrees of freedom, nested and
  destructive layouts, the Bayesian homogeneity analysis of GUM-5 Example
  12, EWMA and CUSUM charts on check standards, Phase II charts with a
  known baseline and the effect of estimating the limits, an interval for
  `tau^2` (Q-profile or other), noninferiority for ratios and for
  proportions, and the sample-size planning of 08.
- The REML information is a dense `n x n` computation; studies are meant to
  have at most a few hundred readings.
- The Satterthwaite-type interval relies on the asymptotic normal
  approximation of the estimate; with few levels (5 parts, 3 operators) the
  degrees of freedom are small (3.99 and 1.85 in the fixture) and the
  intervals are wide. A one-off simulation, not part of the tests, of an
  unbalanced 8 x 4 design (part 2.0, operator 0.3, interaction 0.2,
  repeatability 0.1; 2 to 3 replicates; 200 datasets, seed 2026) gave
  coverage 0.96 (part), 0.97 (operator, with 12 of 200 fits at the
  boundary counted as covering because their upper limit is open), 0.96
  (interaction), 0.95 (repeatability) and 0.885 for the interval of the
  gauge variance `GRR`, which is below its nominal level and with 200
  datasets is two standard errors short. Users should treat the `GRR`
  interval as optimistic.
- The run rules are stated as commonly found; the Western Electric
  handbook, Shewhart's book and the Higgins-Thompson-Spiegelhalter paper
  were not read (REF entries say so), and the false-alarm rate of the rules
  combined is not computed.
- The prediction interval treats the `t` law on `k - 2` degrees of freedom
  as an approximation and needs at least three studies.

## Verification evidence

`tests/test_measurement_msa_ext.py` (52 tests):

- FX-06-GRR-BALANCED: REML puts the interaction (ANOVA value -0.000791667)
  at zero; repeatability 0.0134493, operator 0.0331884 and part 2.13970
  equal the pooled-model closed forms recomputed from the stored sums of
  squares to relative 1e-6; intervals 0.00812 to 0.02646 (repeatability, 23
  degrees of freedom, the exact chi-square), 0.00869 to 1.704 (operator)
  and 0.767 to 17.73 (part); the interaction has the lower limit zero and no
  upper limit.
- Balanced study with positive moment estimates (seeded): REML equals
  `crossed_gauge_study` to relative 1e-6, the standard errors squared equal
  `2 EMS^2 / df` combined linearly to relative 1e-8, and the repeatability
  interval equals the exact chi-square interval on `p o (r - 1)` degrees of
  freedom.
- Unbalanced study with a missing cell and dropped readings: the REML
  score equations `tr(P V_k) = y' P V_k P y`, recomputed with dense
  matrices, vanish; relabelling and row order change nothing.
- `c4`, `d2`, `d3`: closed forms `c4(2) = sqrt(2/pi)`, `c4(3) = sqrt(pi)/2`,
  `c4(5)`, `d2(2) = 2/sqrt(pi)`, `d2(3) = 3/sqrt(pi)`,
  `d3(2) = sqrt(2 - 4/pi)` to relative 1e-12 or better; `c4` against the
  integral of the chi density (relative 1e-9) for `n` = 2, 4, 7, 10, 25;
  `d2` against twice the expected maximum by the trapezoid rule (relative
  1e-11) for `n` up to 25; `d3` against the second moment of the range
  density by a different quadrature (relative 1e-7) for `n` = 3, 5, 8;
  a simulation of 20000 normal samples of size 5 for `E[R]`, `sd(R)` and
  `E[s]` within four standard errors. Values: `c4(5) = 0.9399856`,
  `d2(5) = 2.325929`, `d3(5) = 0.8640819`.
- Charts: X-bar/R, X-bar/S (`n = 3`, `c4 = sqrt(pi)/2`) and
  individuals/moving range (`d2(2) = 2/sqrt(pi)`) limits recomputed from
  independent constants; a planted shift is flagged and a clean chart is
  not; run rules on hand-built sequences, including the point exactly on a
  boundary and the one-sided run of ten subgroups.
- Agreement with a varying truth: ANOVA components and limits recomputed by
  hand; 1200 simulated studies give the mean `sigma_u^2 + sigma_e^2` within
  four standard errors, cluster interval coverage near 0.95 and coverage of
  the pooled-pairs interval below 0.90; for a constant true value the new
  estimator and `repeated_bland_altman` both hit the common difference
  variance within four standard errors.
- FX-13-NOT-EQUIVALENT: difference 0.1, standard error 0.3, margin 0.5:
  the lower bound -0.3934560881 (stored value), the one-sided p-value
  0.0227501 and noninferiority true, while `equivalence_from_summary`
  reports equivalence false with the upper end 0.5934560881 and the
  two-sided p-value 0.738883; mirror symmetry of the lower-is-better case;
  Cauchy closed forms for the t reference; Welch and paired versions
  recomputed; a simulation of 2500 trials at `Delta = -M` rejects within
  four standard errors of 0.05.
- FX-06-PT-CONSENSUS: `tau^2` DL 0.04568831717, PM 0.06190607542, REML
  0.0612155, mean 10.24341556 (DL), `Q` 57.58350369, weighted mean
  10.15581079, Birge ratio 3.393626488 to the stored digits; `I^2` 0.913170
  and the prediction interval 9.5971 to 10.8898 (four degrees of freedom,
  the quantile checked against the closed-form distribution function of the
  t law on 4 degrees of freedom); a homogeneous case gives `tau^2 = 0` and
  the weighted mean for DL, PM and REML.
- FX-06-TN1900-E23: DL consensus 4497.301, `tau` 9.687, `I^2` 0.3531, `Q`
  18.55 and the Knapp-Hartung standard uncertainty 4.851.

References: [REF-SATTERTHWAITE-1946], [REF-PATTERSON-THOMPSON-1971],
[REF-SEARLE-CASELLA-MCCULLOCH-1992], [REF-SHEWHART-1931],
[REF-WESTERN-ELECTRIC-1956], [REF-BLAND-ALTMAN-2007], [REF-SCHUIRMANN-1987],
[REF-DERSIMONIAN-LAIRD-1986], [REF-HIGGINS-THOMPSON-2002],
[REF-HIGGINS-THOMPSON-SPIEGELHALTER-2009], [REF-POSSOLO-2015].
