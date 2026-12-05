# ADR-0448: Acceptance audit of seven existing routes (MR-08-06, MR-08-09, MR-10-01, MR-10-07, MR-11-05, MR-12-06, MR-13-02)

- Status: Accepted (tests only; no source file changes)
- Date: 2026-12-05

## Context

Seven rows of the requirement ledger point at code that exists and that an
earlier read-only audit marked "verified; not re-run here" (MR-08-06 says
"covered by `tests/test_benchmark_inference.py`. Not run here"). A row that
says "not re-run" is a statement about the audit, not about the code. This
record re-runs the existing tests of each route and adds acceptance tests
against the contract of the specification, with an expected value from an
independent route: exact `Fraction` arithmetic, a closed form, a hand table,
or a digest recomputed with `hashlib`. Every value assertion has an
independent reference; no expected value is read from the module under test, with three exceptions that are named where they occur: two
pins of the module's own documented formula or bookkeeping and one
self-check of a helper of the test file. New code:
`tests/test_math_infra_existing_routes.py` (one file, 70 tests, about 7 s). No source file under `src/` was edited, because no
defect was found (see "Defects").

## Decision

One test class (or two) per row. For every row the module and names found by
`grep` are listed, the existing tests that were run, the new tests and the
status proposed for the row.

1. **MR-08-06, Laplace approximation.** Four routes are audited. Other Laplace-type functions exist and were not
   audited: the probabilistic-programming `laplace` (`stats/inference/ppl/_api.py`),
   `inverse.nonlinear.calibration.laplace_posterior`, the Laplace step of
   `workflow.inverse_study`, and domain fits such as `thermal_laplace` and
   `modal_laplace`.
   - `uncertis.inverse.benchmarks.inference_comparison.laplace_fit` (record `LaplaceFit`):
     the function the ledger text calls `stats.inference.laplace_fit`; there is no
     `laplace_fit` in `uncertis.stats.inference`. It is the benchmark fit of the
     expansion-history problem: it accepts only an `ExpansionInferenceProblem`
     (anything else raises `TypeError`), forms a dense Gauss-Newton Hessian
     `H = J'J + I` and inverts it. The tests reach it by building that record
     with a stub in its private `_integrator` field and by using the benchmark's
     model-name dimension map (`"cpl"` has two parameters, `"wcdm"` one), so
     they depend on that map.
   - `measurement.design.laplace_information_gain` (`measurement/design/bayesian/expected_gain.py`).
   - `uncertis.inverse.laplace_approximation` (`inverse/laplace_nonlinear.py`):
     the matrix-free Gauss-Newton Laplace at the MAP, which matches the
     description of document 08. Audited on a linear Gaussian problem.
   - `uncertis.stats.inference.laplace_approximation` (`stats/inference/mcmc/core.py`): the
     general route (BFGS mode, exact Hessian). Audited on a Gaussian-shaped
     target.

   Contract tested: for a linear forward map and a Gaussian prior the MAP, the
   covariance, the whitened Hessian `H = S A' Sigma^-1 A S + I`, `log det H` and
   the Laplace evidence are exact. New tests (`LaplaceLinearGaussianTests`,
   `LaplaceInformationGainTests`, `InverseLaplaceApproximationTests`,
   `InferenceLaplaceApproximationTests`): posterior mean
   `m = C (P^-1 m0 + A' Sigma^-1 y)`, covariance
   `C = (P^-1 + A' Sigma^-1 A)^-1` and evidence `N(y; A m0, A P A' + Sigma)` in
   `Fraction` (the logarithms of exact rationals converted once) for
   `laplace_fit` and, with a diagonal noise and a prior factor `diag(2, 3)`, for
   `inverse.laplace_approximation` (posterior mean, covariance actions, a goal
   variance, evidence, and the hand case `G = I`, prior `diag(4, 9)`, unit
   noise, `y = (1, -2)`); the mode, the covariance and the normalizer of a
   Gaussian-shaped target for `stats.inference.laplace_approximation`; the mapping
   `theta = m0 + sd z`; a nonlinear scalar case `G = theta + 0.3 theta^2`
   where the gradient at the returned MAP vanishes in `Fraction` and the
   reported `log det H` is that of the Gauss-Newton Hessian `J^2 + 1`, not of
   the exact Hessian (which differs by the residual-curvature term); the expected
   information gain `1/2 ln det(I + P A' Sigma^-1 A)` of the line model, equal
   to half the `log det H` of `laplace_fit` on the same linear problem. The
   `model_evaluations` count of the gain estimate is not asserted (it would
   restate the module's own bookkeeping). Proposed status: **verified** for the four
   routes in the linear Gaussian case and for the Gauss-Newton definition of
   `laplace_fit`; the accuracy for strongly nonlinear problems is not a claim
   of the module and is not tested (existing tests check one mildly nonlinear
   cosmology case within 0.3 of the log evidence by quadrature). The
   nonlinear cases of `inverse.laplace_approximation` and
   `stats.inference.laplace_approximation` are covered by their existing test files
   only (run, green). The new tests of the last two routes were not part of the
   mutation run.

2. **MR-08-09, structured Gaussian source model and 4D-Var with Gauss-Newton
   covariances.** Code: `uq.LinearSourceModel` (`posterior`,
   `expected_information_gain`) with `uq.SourceGraph`;
   `inverse.assimilation.four_dimensional_variational`,
   `incremental_four_dimensional_variational` and
   `weak_constraint_four_dimensional_variational`
   (`_gauss_newton_covariances`, Householder QR of the whitened Jacobian).
   New tests (`StructuredSourceModelTests`, `FourDimensionalVariationalLinearTests`):
   the source model against a dense `Fraction` model with `R = D + u_b^2 f f'`
   (posterior mean, covariance, log evidence, goal covariance `C S C'` and gain);
   a negative control showing that a diagonal `R` gives another posterior. For a
   linear model `x_(k+1) = A x_k`, `y_k = H x_k` with a missing observation the
   strong-constraint (BFGS) and incremental analyses, the analysis covariance
   `(B^-1 + sum G_k' R^-1 G_k)^-1` and the trajectory covariances `A^k L^-1 A^k'`
   against `Fraction`; the weak-constraint trajectory and its diagonal
   covariance blocks against the inverse of the joint `8 x 8` precision. Proposed
   status: **verified** for the linear case (the case in which the Gauss-Newton
   covariance is the exact posterior covariance); the nonlinear covariance is a
   Gauss-Newton approximation by construction and is not checked against a
   posterior here.

3. **MR-10-01, Adam.** Code: `numerics.optimize.adam_minimize` and `AdamResult`
   (`numerics/optimize/stochastic/adam.py`). New tests (`AdamReplayTests`): the update of
   Kingma and Ba, Algorithm 1 (classical, not read; the module docstring states
   it) replayed in `Fraction` with the square root taken to 60 digits by an integer
   root, on the gradients the objective returned, for 1 to 8 steps (iterate
   equal to 1e-12); the first step `x - lr g/(|g| + eps)` for three beta pairs
   (bias correction); a constant gradient travelling `T lr g/(|g| + eps)`; the
   tail average over iterates 4 to 6 of a 6-step run; the loss trace taken
   before each update; the stream of step `t` equal to `RandomStream(seed)
   .child("adam", t)`; refusals. The replay without bias correction ends more
   than `1e-3` away, so the comparison is sensitive to the correction.
   Proposed status: **verified** (the update rule and its bookkeeping; no
   convergence claim is made by the module or by the test).

4. **MR-10-07, bounded confidence sequences.** Code: `measurement.design.sequential.betting`
   (`hoeffding_confidence_sequence`, `empirical_bernstein_confidence_sequence`,
   `hedged_capital_confidence_sequence`; exported from `uncertis.measurement.design`). The
   other `measurement.design.betting_*` modules (`betting_wor`, `betting_appendix_b`,
   `betting_rebalanced`, `betting_protocol`) were run but not given new tests.
   Evidence for the formulas is the existing
   `tests/test_design_betting_sequences.py`: `BetsTests` and `ClosedFormTests`
   recompute the bets and the intervals (Theorem 2, Proposition 1),
   `SupermartingaleTests` enumerates every Bernoulli path (empirical-Bernstein
   expectation at most 1, hedged mixture exactly 1), `HedgedCapitalTests`
   checks the grid inversion, and `AnytimeCoverageTests` is a coverage
   simulation of the same kind as the new one. New tests
   (`BoundedConfidenceSequenceTests`) are a coverage sanity check with limited
   power: a stated simulation, Bernoulli(0.3) and Uniform(0, 1), level
   `alpha = 0.1`, 500 paths of 60 observations (200 of 30 for the hedged
   sequence, grid 40; 200 is document 10's minimum, raised from 150 after the
   review, and the band was placed with the observed counts in view, not fixed
   in advance by the power calculation),
   `random.Random(20261205)`; a path is a miss if the true mean leaves the
   interval at any time; the count must not exceed the exact `1e-6` upper
   quantile of `Binomial(N, alpha)` (computed in `Fraction`: 85 for
   `N = 500`, 43 for `N = 200`); the observed counts are 0 to 9 of 500 (0 to 3
   of 200 for the hedged sequence) and the final widths are 0.26 to 0.41.
   Power of the band, computed in a test from the binomial distribution: a
   sequence of true miss probability `q` passes with probability
   `P(Binomial(N, q) <= band)`, which for `N = 500` is 0.53 at `q = 0.17`, 0.05
   at 0.20 and 0.003 at 0.22, and for `N = 200` is 0.96 at 0.17, 0.74 at 0.20,
   0.47 at 0.22 and 0.14 at 0.25. So the check detects a miss probability above
   about 0.2 (about twice the level), not a smaller one. Measured controls on
   the same paths (counts out of N, band 85 or 43): the radius multiplied by
   0.75 gives 52, 1, 29, 8 for Hoeffding and Bernstein (Bernoulli, uniform) and
   19, 9 for the hedged sequence, so it is NOT detected; a factor 0.5 gives
   182, 47, 129, 63, 66, 51, detected on the Bernoulli law for all three
   sequences (asserted) and on the uniform law only for the hedged one; a
   factor 0.25 gives 500, 280, 500, 324, 200, 169, detected everywhere
   (asserted). A procedure run at level `2 alpha` is not detected (25, 0, 17,
   4 of 500; 9, 1 of 200). The two laws use the same uniform stream, so the six
   rows are not independent evidence. The Proposition 1 interval is recomputed
   from the reported bets (data independent), and the penalty `lambda^2/8` is
   checked against the exact Bernoulli cumulant
   `ln((1-p) e^(-lambda p) + p e^(lambda(1-p)))` on a grid (Hoeffding's lemma,
   classical, not read; here it is only evaluated). Proposed status:
   **verified**, on the strength of the existing exact closed-form,
   supermartingale and grid tests together with this coverage sanity check;
   **partial** if read on the new tests alone. The check is one-sided and does
   not show the sequences are tight: conservatism is visible (at most 2 per
   cent of the paths miss at `alpha = 10` per cent).

5. **MR-11-05, scenario approach.** Code: `engineering.reliability.scenario_confidence`,
   `scenario_sample_size`, `scenario_violation_bound`,
   `scenario_posterior_violation_bound` (`engineering/reliability/chance_constraints.py`).
   New tests (`ScenarioApproachTests`): `1 - sum_{i<d} C(N,i) eps^i (1-eps)^(N-i)`
   in `Fraction` on the exact value of the float `eps` (six `(N, d, eps)`
   cases, difference below 1e-12); the smallest `N` with tail at most `beta`
   (size meets it and `size - 1` does not, five cases) and the explicit size
   (meets it; a separate test pins `explicit_size` to the documented formula
   `ceil(2/eps (d - 1 + ln(1/beta)))`, which restates the module and is not an
   oracle); the classical 59
   samples for `d = 1`, `eps = beta = 0.05` (`0.95^59 < 0.05 < 0.95^58` in
   `Fraction`); the inversion `scenario_violation_bound`; **derived here**: the
   bound is attained for `d = 1` (`max` of uniforms, tail `(1-eps)^N`) and `d = 2`
   (shortest interval containing uniforms, range law `N r^(N-1) - (N-1) r^N`).
   The test of these two identities (evaluated at 4 values of `N` and 3 of
   `eps`) is a self-check of the helper that computes the exact tail in the test
   file plus a derivation; it calls no library function and is not evidence
   about the module. The module evidence is two seeded simulations (4000 paths
   each) of the `d = 1` program (`max` of 59 uniforms) and of the `d = 2`
   program (the range of 20 uniforms), inside the central band with at most
   `1e-6` per tail of `Binomial(4000, q)` with `q` the exact tail; the wait-and-judge root of Campi and Garatti
   (2018, Theorem 2) satisfies its defining equation in `Fraction` (relative
   residual below 1e-9) and increases with `k`. Proposed status: **verified**
   (the a-priori bounds exactly; the wait-and-judge root by its equation; the
   theorem's hypotheses of convexity and uniqueness are not checked by the code
   and the module says so).

6. **MR-12-06, benchmark harness and performance profile.** Code:
   `benchmarks/harness.py` (`run_one`, `run_benchmarks`, `aggregate`),
   `benchmarks/methods.py` and `benchmarks/problems.py` (`Problem`, `Method`,
   `Instance`, `CostCounter`, `Estimate`), and `numerics.performance_profile`
   (`PerformanceProfile`, `performance_ratios`; `numerics/profiles.py`). New
   tests (`PerformanceProfileTests`, `BenchmarkHarnessRecordTests`): the
   Dolan-More definition (classical, not read; the module docstring states it) on
   a hand table of three solvers and five problems with one failure (ratio
   vectors and profile values derived by hand, `rho(tau)` at breakpoints,
   `wins`, `solved_fraction`, `tau_at`), 25 seeded random tables with ties and
   failures against the definition in `Fraction` at every breakpoint and a
   point just below it, `area` (with `tau_max = 4`) against the step-function
   integrals derived by hand (0.6, 0.6415037499278844, 0.5, 14 places), the
   equality of the failure forms `None`, `inf`, `NaN`, and the refusal of a zero
   cost and of ragged tables; the harness on toy problems with a known reference:
   evaluation cost read from the model counter (also for a run that then
   raises), `abs_error`, `rel_error`, `z` and coverage at the hand values, the
   deterministic method running one seed, a `failed` record with its error text,
   a `skipped` record with its reason, `aggregate` counts, and the chain
   records -> mean cost per method -> `performance_profile` with hand ratios
   (`exact` 1, `cheap` 2, `dear` 8, `broken` infinity). Proposed status:
   **verified**. The row also says "result records": the records are flat
   dictionaries with the fields tested and carry no schema version (read in
   `run_one`); a versioned report belongs to the campaign report package.

7. **MR-13-02, campaign ledger, dataset manifests, checkpoint executor.** Code:
   `workflow.ExperimentCampaign` (hash-chained events, `to_json`, `from_json`,
   `ingest_manifest`), `measurement.DatasetManifest` (`RawFile`, `verify`,
   `read_verified`, `derived_cache_key`, `ManifestVerificationError`), and
   `core.run_blocks` (`BlockRun`, `CancelToken`, `CheckpointError`,
   `BlockRunCancelled`). New tests (`CampaignLedgerTests`, `DatasetManifestTests`,
   `CheckpointExecutorTests`): the chain, the configuration hash, the evidence
   hash and the raw-content hash recomputed with `json` and `hashlib`; byte-identical
   round trip; earlier events keep their hash as the record grows; an edit of
   the raw data with every hash repaired is still refused (content hash); a
   dropped, swapped or edited event, a wrong head and a wrong configuration are
   refused; **a fully re-chained edit of an unchecked field is accepted and only
   the head differs from the original** (the scope of a hash chain, see
   Consequences); a manifest-checked ingest stores the independently computed
   manifest digest and file hash and a wrong pinned digest is refused. Manifest:
   digest equal to `"sha256:" + sha256(canonical JSON)` recomputed here, round trip,
   any edited field fails the stored digest, size and hash of the file against
   `hashlib`, flipped, truncated, grown, deleted and escaping paths refused,
   the cache key follows the bytes and ignores descriptive text. Executor: the
   block seed rule `derive_seed(root, "block", i)`, the checkpoint file digests
   (per block and whole manifest) recomputed here, cancel after three blocks
   then resume computes only the other four and equals an uninterrupted run
   (results and digests), a complete checkpoint computes nothing, thread
   executor equals serial, another seed, configuration or block count is
   refused, an edited stored result is refused with or without the file digest
   repaired. Proposed status: **verified** for round trip and digest checks; the
   process executor, timeouts and retries are covered by the existing test files
   only (run, green).

## Defects

None found in `src/`. Two findings that are not defects of the code:
the ledger text of MR-08-06 names `stats.inference.laplace_fit`, which does not exist
(the function audited is `inverse.benchmarks.inference_comparison.laplace_fit`; the general
routes `stats.inference.laplace_approximation` and `inverse.laplace_approximation`
exist and are audited too);
the campaign record is a hash chain, so a record whose author recomputes every
hash (and does not touch the raw-data hashes or the derived states that
replay recomputes) loads without error; only a head hash kept elsewhere detects
it (tested and documented in `CampaignLedgerTests`).

## Sources

All classical results are labelled "classical, not read": Kingma and Ba 2015
(Adam), Dolan and More 2002 (performance profiles), Waudby-Smith and Ramdas 2024
(the betting sequences), Campi and Garatti 2008 and 2018 (scenario bounds),
Hoeffding's lemma. The formulas of the modules were taken from their docstrings
and checked by independent computation; no new bibliography key is added. The
closed forms of the scenario bound at `d = 1, 2` and the weak-constraint
joint-precision formula are **derived here** in the docstrings of the tests.

## Consequences

- The proposed statuses are in each item above and in the notes (all verified;
  MR-10-07 verified only together with the existing exact tests, partial on the
  new tests alone). The exact scope of each is in the notes. No public API, no stability entry and
  no generated reference changes.
- The test file imports helpers from `test_campaign_manifest_ingest`,
  `test_workflow_campaign` and `test_experimental_design` and the `benchmarks`
  package, so it runs from a checkout (or an installed tree with the tests), not
  from the wheel.
- The simulation tests use fixed seeds. The coverage assertions are one-sided
  bands (a valid procedure at the nominal level fails with probability at most
  `1e-6` for a random seed); the scenario simulations use two-sided bands with
  at most `1e-6` in each tail, so up to `2e-6` in total. The counts do depend
  on the C library (`log`, `sqrt`, `log1p` in the module, `lgamma`, `exp`,
  `log1p` in the bands); only the outcomes are robust, because the margins are
  wide (largest valid-case count 9 observed against 85 allowed; smallest margin of
  an asserted control 66 observed against 43 required to be exceeded, hedged
  sequence at half radius), so a change of a few counts cannot flip an
  assertion.

## Verification evidence

Commands run at the repository root (base 9d3ca1af) with
`PYTHONPATH="src;tests"`.

- `python -m unittest tests.test_math_infra_existing_routes`: 70 tests OK, under
  Python 3.12 and under the uv Python 3.11.
- Existing tests of the routes, run green before and after (counts in the notes).
- Negative controls (kept out of the commit): see the notes; every mutant of the
  list is killed by at least one new test.
