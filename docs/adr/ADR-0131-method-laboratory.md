# ADR-0131 — A method laboratory: deriving estimators and certifying claims

- Status: Accepted
- Date: 2026-11-21
- Extends: ADR-0049 (benchmark suite), ADR-0087 (property and metamorphic
  testing), ADR-0077 (performance profiles)

## Context

Every package so far *contains* methods: a user calls MLMC, a control
variate, or the jackknife as finished procedures. Nothing helped a user who
wants to build a method the library does not have, and nothing turned "is my
new estimator actually unbiased, and is it better?" into a reproducible
procedure with a stated error probability. The literature offers two things
that can be mechanized, and one that cannot:

- **Construction principles** that map estimators to estimators under
  explicit conditions: randomized truncation (Rhee and Glynn 2015; McLeish
  2011), extrapolation, best linear unbiased combination (Schaden and
  Ullmann 2020), control variates, jackknife and bootstrap bias correction
  (Quenouille 1956), and influence-function corrections (Hampel 1974;
  Kennedy 2022; Carone, Luedtke and van der Laan 2019).
- **Certification practice**: simulation studies in the ADEMP structure
  with Monte Carlo standard errors (Morris, White and Crowther 2019),
  pre-specification against flexible designs (Pawel, Kook and Reeve 2024),
  equivalence logic for "supported" versus "not refuted" (Schuirmann 1987),
  metamorphic relations (Chen et al. 2018), and fixed-budget selection
  (Karnin, Koren and Somekh 2013).
- **Not mechanizable**: proving the regularity conditions of a
  construction, and inventing an estimand or a structural idea. Published
  program-search systems optimize against a trusted automatic scorer; we
  found no demonstrated automated discovery of a statistical estimator that
  comes with guarantees.

## Decision

1. **New package `uncertis.methodlab`** (layer 7, stability `experimental`)
   with five modules: `estimators`, `combinators`, `certify`,
   `simulation_study`, `racing`. It imports `core`, `numerics.linalg`,
   `stats.distributions`, and `stats.inference` only.
2. **One contract.** An `Estimator` is a name, a sampler
   `RandomStream -> Draw(value, cost)`, and a lineage (derivation steps,
   oldest first). Unbiasedness is a claim, never a type property.
   Replicate `i` uses the child stream `("replicate", i)`, so estimators
   replicated with one seed share random numbers.
3. **Combinators return estimators** and append one sentence to the
   lineage: `single_term_estimator`, `coupled_sum_estimator` (the
   independent-sum variant of Rhee and Glynn: levels are drawn on separate
   streams; their coupled-sum estimator is not implemented) (with
   `geometric_levels`, `finite_levels`, `optimal_level_probabilities`,
   `truncation_design`), `thinned_estimator`, `sum_of_estimators`,
   `extrapolated_estimator`, `combine_unbiased`,
   `control_variate_estimator`, `antithetic_estimator`. Weights and
   coefficients are estimated from a pilot with its own seed and frozen, so
   linear combinations stay exactly unbiased. Data-based recipes act on
   statistics: `jackknife_bias_corrected`, `bootstrap_bias_corrected`,
   `empirical_influence` (central-difference Gateaux derivative in the
   observation weights), `one_step_estimator`.
4. **Four verdicts** ([EQ-MLAB-VERDICT-001]): `refuted`, `supported` (only
   with a tolerance declared before the run and the whole interval inside
   the band), `not refuted`, `inconclusive`. Checks default to 99%
   intervals. `check_coverage` uses a Clopper-Pearson interval;
   `check_variance` and `check_efficiency_gain` use the distribution-free
   standard error of a sample variance ([EQ-MLAB-MCSE-002]).
   `check_variance_stability` is labelled a heuristic. A `MethodCard`
   reports lineage, scope, checks, and a scoped verdict; it never says
   "validated".
5. **Efficiency is variance times mean cost** ([EQ-MLAB-WNV-001]), not
   variance.
6. **Simulation studies are pre-specified.** `StudyProtocol` holds the
   ADEMP items, repetitions, seed, and primary comparison, and has a
   SHA-256 fingerprint; `run_simulation_study` refuses to run when an
   expected fingerprint differs. All methods analyse the same data sets;
   failures are counted per method; every measure of Morris, White and
   Crowther's Table 6 that we implement carries its Monte Carlo standard
   error.
7. **Selection is separated from certification.** `rank_by_efficiency` and
   `sequential_halving` pick a candidate; the documentation requires fresh
   seeds for certifying it.

## Consequences

- On the guide's example (`E[integral_0^1 exp(Z x) dx]`, level-2 trapezoid
  rule, exact bias 0.0086) 40 000 replicates leave the biased rule "not
  refuted" (bias estimate 0.0065, standard error 0.0038); with a control
  variate the same rule is refuted (0.0086, standard error 0.0008). The
  derived estimator (control variate, randomized correction evaluated with
  probability 0.25) is "supported" as unbiased within 0.005 and is 14.4
  times (99% interval 10.3 to 20.2) more efficient than the same
  construction without the control variate.
- Over 400 seeds a true unbiasedness claim was refuted at the 95% level
  between 6 and 36 times (the test asserts this band around the nominal
  20).
- An independent audit measured the error rates of the verdicts over 2000
  seeds at the default 99% level (nominal rate of a wrong "refuted": 1%).
  `check_unbiasedness` used a normal quantile and refuted a true claim in
  7.1%, 2.9%, 1.5% of runs with 5, 10, 30 normal replicates; it now uses
  the Student-t quantile (1.3%, 1.2%, 1.1%), which leaves 5.4%, 4.1%, 1.9%
  for exponential replicates at `R = 5, 30, 100`. `check_variance` refutes
  a true variance in 5.9% / 2.5% / 1.0% of runs for normal replicates at
  `R = 30 / 100 / 1000`, 19% / 9% / 2.4% for exponential ones, 39% / 26% /
  12% for lognormal ones, and 14% at `R = 5000` for a t law with three
  degrees of freedom. `check_convergence_rate` refutes the true rate of a
  sample mean in 4.4% / 2.0% / 1.6% of runs (10 / 30 / 100 replicates,
  normal data) and 11% / 9% / 7% (lognormal data). `check_coverage` kept
  its level in every case tried (at most 0.9% wrong "refuted", at most
  0.4% wrong "supported" with `conservative_ok` at a true coverage just
  below the bound).
- `check_efficiency_gain` neglected the uncertainty of the mean cost. For
  two copies of one estimator (true gain 1) whose cost `2^N` has infinite
  variance (geometric level law with ratio 0.45) it declared the gain
  "supported" in 23% and "refuted" in 21% of 500 runs with 200 replicates
  (35% each with 2000). The standard error of `log WNV` now includes the
  mean cost and its covariance with the squared deviations; the rates fell
  to 2% and 2% at 200 replicates. With constant costs the result is
  unchanged, and the rates there were 1.2% / 0.3% "supported" at 30 / 200
  normal replicates and 2.4% / 0.6% at 200 / 2000 lognormal replicates
  (nominal 0.5%).
- `check_variance_stability` flags an infinite variance in only 20% to 42%
  of runs (single-term estimators with too light a level law, Pareto
  variates with tail index 1.5 and 1.9; 1000 or 20 000 replicates), and
  `check_unbiasedness` on those single-term estimators refuted the true
  mean in 5% to 15% of 300 runs. The flag has no false alarms on normal
  replicates; an unraised flag is not evidence of a finite variance.
- `coupled_sum_estimator` draws every level on its own stream and is
  therefore the independent-sum estimator of Rhee and Glynn; its variance
  in a test case is 22.7 where their coupled-sum estimator would have 11.6.
  The name is kept; docstring, equation record and guide state the fact.
- The jackknife correction of the plug-in variance equals the unbiased
  variance to rounding; numerical influence values of the mean, variance,
  and a ratio of means equal the analytical ones to 6-8 decimals.
- The package cannot check the conditions of a construction. A
  randomized-truncation estimator with a level law that is too light has
  infinite variance and still passes `check_unbiasedness` by eye; the guide
  and the package docstring say so.
- The guide figure was rendered through `tools/build_guide_figures.py` and
  `theme.fit_text_to_canvas`, but the datawiz audit step could not be run
  (the toolkit is not available in the build environment used here). The
  audit was run afterwards where datawiz is installed
  (`tools/build_guide_figures.py --group methodlab`, no errors), which closed
  this item.
- Citations were confirmed bibliographically by web search except
  [REF-NIST-FIPS-180-4], which was entered from memory of the standard.

## Rejected alternatives

- **A symbolic or program-search "method discoverer".** No demonstrated
  basis for estimators with guarantees, and results would be claims the
  library could not back.
- **A boolean `unbiased` attribute on estimators.** It would be asserted by
  the author and trusted by readers; a claim tested by a check is honest.
- **A single "pass/fail" certification.** It hides the difference between
  "supported within a tolerance" and "not refuted because the run was too
  small", which the guide's first example shows matters.
- **Estimating combination weights from the combined draws.** Simpler to
  call, but biased at order `1/n`.
- **Layer 8.** A new layer for one package; layer 7 next to `workflow`
  suffices because nothing imports `methodlab`.
- **Hyperband, irace, F-race.** Useful, but their primary sources were not
  all confirmed in this work; only sequential halving is implemented.

## Verification

`tests/test_methodlab.py` (42 tests, about 50 s): exact enumeration of the
expectation of both randomized estimators over finite level laws; the
closed-form variance of the single-term and thinned estimators; the
Cauchy-Schwarz bound attained by the optimal level law and not beaten by 50
random laws; the classical Richardson pair and exact cancellation of two
orders; best linear unbiased weights against a brute-force grid; the
control-variate variance `(1 - rho^2) Var` for `exp(U)` with control `U`;
antithetic exactness for linear integrands; jackknife and bootstrap
corrections; analytical influence functions and the delta-method standard
error of a ratio; every verdict in both directions; the false-refutation
rate; hand-computed performance measures; the normal mean-versus-median
study; fingerprint mismatch; failure counting; sequential halving with and
without noise. `tests/test_documentation_examples.py` runs the guide.

## References

[REF-RHEE-GLYNN-2015], [REF-MCLEISH-2011], [REF-SCHADEN-ULLMANN-2020],
[REF-QUENOUILLE-1956], [REF-HAMPEL-1974], [REF-KENNEDY-2022],
[REF-HINES-ETAL-2022], [REF-CARONE-LUEDTKE-VANDERLAAN-2019],
[REF-MORRIS-WHITE-CROWTHER-2019], [REF-PAWEL-KOOK-REEVE-2024],
[REF-SCHUIRMANN-1987], [REF-CHEN-ETAL-2018],
[REF-KARNIN-KOREN-SOMEKH-2013], [REF-GLASSERMAN-2003].
