# ADR-0360: Confidence-sequence stopping for Monte Carlo means, with a coverage benchmark under optional stopping

- Status: Accepted (experimental API; no change to existing code)
- Date: 2026-12-04

## Context

`statistics.run_until` stops a Monte Carlo run when a relative standard error
is small enough and says in its docstring that the confidence of a normal
interval is then "slightly below nominal". How far below, and whether a rule
with a valid guarantee costs much more, had not been measured. The library
already has the guaranteed alternative: predictable plug-in confidence
sequences for the mean of observations in `[0, 1]`
(`design.betting_sequences`, EQ-MEAS-PLAN-030 and EQ-MEAS-PLAN-031), which
cover the mean at every sample size at once. What was missing was a helper
that uses one as a stopping rule for a Monte Carlo run, and a measurement of
the coverage of the naive alternative.

The stochastic calibration suite (ADR-0351) excludes sequential stopping by
design and its protocol and digest are not touched here.

No new source was read for this change. The confidence sequences are the
existing implementation; the stopping argument below is derived here
(EQ-MLAB-MCSE-006).

## Decision

1. **`design.sequential_bounded_mean`** and `design.SequentialStoppingResult`
   (new module `design/sequential_stopping.py`, in the experimental `design`
   package). The caller passes a zero-argument sampler, the declared bounds
   `(a, b)`, a goal half-width (absolute, or a fraction of the absolute
   sample mean with `relative=True`), `max_samples`, `batch_size` (default
   100), `alpha` (default 0.05) and the family (`"prpl-eb"` or `"prpl-h"`).
   After every batch it maps all draws to `[0, 1]`, calls the existing
   `empirical_bernstein_confidence_sequence` or
   `hoeffding_confidence_sequence`, maps the last interval back, and stops at
   the first look with half-width at most the goal, or at `max_samples`. The
   result holds the sample mean, the interval at stopping, `n`, `target_met`,
   the method name, the level, the bounds, the goal and the number of looks.
   There is no confidence-sequence arithmetic in the new module; a test
   wraps the existing function and checks it is called once per look with
   the stored draws.
2. **Refusals.** A draw that is non-finite or outside `[a, b]` raises
   `ValueError` as soon as it is drawn (no more draws are taken), a
   non-numeric draw raises `TypeError`; `target_half_width <= 0` or
   non-finite, `max_samples < batch_size`, `batch_size < 1`, `alpha` outside
   `(0, 1)`, `a >= b` or non-finite bounds, an unknown family and a
   non-callable sampler are refused. Unbounded draws are therefore refused by
   construction: the caller must know the bounds.
3. **Why the coverage holds** (derived here, EQ-MLAB-MCSE-006). Let
   `Y = (X - a)/(b - a)`, so `E X = a + (b - a) E Y`, and let
   `[l_t, u_t]` be a `(1 - alpha)` confidence sequence for `E Y`:
   `P(there is t with E Y outside [l_t, u_t]) <= alpha`. The interval for
   `E X` at time `t` is the affine image. The stopping time
   `tau = min(N, first look at which half the width is at most the goal)`
   uses at time `t` only `X_1, ..., X_t`: the interval at `t` depends on the
   first `t` draws only (the bets are predictable; tested: the path value at
   `t` equals the last value of the call on the first `t` draws), and the
   goal is a constant or the constant times `|mean_t|`. So `tau` is a
   stopping time. On the event that the mean is inside every interval, it is
   inside the interval at `tau`; hence `P(E X outside I_tau) <= alpha`.
   A fixed-`n` interval has a guarantee only for one `n` chosen before the
   data. The first look at which it is narrow enough is chosen by the data,
   and it tends to be a look at which the sample spread happens to be small,
   so its coverage is below nominal. That is what the benchmark measures.
4. **`benchmarks/sequential_stopping.py`**, standalone, with its protocol in
   the module docstring written before the validation run. Rules: `cs` (the
   helper, `prpl-eb`, `alpha = 0.05`), `naive-z` and `naive-t` (stop when
   the nominal 95 percent normal or Student interval is within the goal;
   the interval at stopping is reported). Batches of 20, a look after each,
   maximum 20000 draws. Cases with analytic means: Bernoulli(0.3) with an
   absolute goal 0.05 (S1), Beta(2, 5) with 0.03 (S2), `U^8` with 0.02 (S3),
   and Bernoulli(0.3) with a relative goal 0.2 (S4). Seeds
   `base + 10000 c + i` with disjoint development (2000000) and validation
   (6000000) bases, refused if blocks overlap. `cs` runs 1000 replicates (its
   cost), the naive rules 10000 (their coverage shortfall is small); the
   standard errors of a coverage near 0.95 are 0.0069 and 0.0022. The digest
   hashes only literals (case table with literal means, seeds, counts,
   levels, rule names, verdict rule); no `erfc`, `exp`, `log` or `pow` value
   enters it. Verdicts: a rule is flagged when the upper Wilson limit of its
   coverage is below 0.95. Per-replicate outputs (`cs`: n, estimate, limits,
   flags; naive: n and flags) and a summary are stored under
   `benchmarks/results/`.
5. **Fast regression test**, `tests/test_sequential_stopping.py`: the
   interval at stopping against the existing sequence called directly in a
   stopping loop written in the test (both families, bounds `(0, 1)` exactly
   and `(2, 5)` to 1e-12, absolute and relative goals, a maximum off a batch
   edge), determinism for a seed, the refusals, a seeded coverage check
   (150 replicates, at most 18 misses, the limit being the guaranteed
   expectation plus four standard deviations) and the cost comparison with a
   nominal rule written in the test, and the stored record: the digest
   against a literal payload written in the test, hits, means, Wilson limits
   and verdicts recomputed from the stored columns, disjoint seed blocks and
   a rerun of stored replicates.

## Consequences

- Recorded validation run (below), coverage of the interval at stopping:

  | case | cs (M=1000) | naive-z (M=10000) | naive-t (M=10000) |
  | --- | --- | --- | --- |
  | S1 Bernoulli(0.3), absolute 0.05 | 0.9910 [0.983, 0.995] | 0.9445 [0.940, 0.949] | 0.9445 [0.940, 0.949] |
  | S2 Beta(2, 5), absolute 0.03 | 1.0000 [0.996, 1.000] | 0.9406 [0.936, 0.945] | 0.9447 [0.940, 0.949] |
  | S3 U^8, absolute 0.02 | 0.9900 [0.982, 0.995] | 0.9242 [0.919, 0.929] | 0.9275 [0.922, 0.932] |
  | S4 Bernoulli(0.3), relative 0.2 | 0.9860 [0.977, 0.992] | 0.9493 [0.945, 0.953] | 0.9475 [0.943, 0.952] |

  Brackets are Wilson 95 percent intervals. Every replicate of every rule
  reached its goal before 20000 draws. The confidence-sequence rule is
  consistent with at least 0.95 in all four cases (and conservative, 0.986 to
  1.000). The naive rules fall below nominal in S1 to S3 (shortfall detected
  for both, from 0.005 to 0.026 below 0.95 for the point estimates) with the
  largest shortfall for the skewed `U^8`; in S4 the shortfall is not
  detected (0.9493 and 0.9475, intervals containing 0.95), which does not
  show that the naive rule is valid there. The shortfall of the naive rules
  is small at this batch size; it is not a claim about other batch sizes or
  goals.
- Price: mean draws at stopping 1275, 372, 1420, 820 for the sequence against
  332, 118, 447, 237 for the normal rule (3.2 to 3.8 times as many). The
  sequence is wider than a normal interval of the same sample size; the
  extra draws buy the guarantee.
- A naive rule can also stop on a degenerate sample: in S1 about 0.1 percent
  of the replicates (10 of 10000 for each naive rule) stopped at the first
  look (`n = 20`) with a zero-width interval, which misses the mean 0.3
  (all 10 stored cases at `n = 20` are uncovered).
- The helper's work is quadratic in the number of looks (every look
  re-evaluates the sequence on all draws); the validation run's `cs` cost was
  189 s, 27 s, 259 s and 73 s for 1000 replicates of S1 to S4. A large
  `batch_size` reduces it. Not offered: the hedged-capital sequence (a grid
  inversion, more expensive per look), unbounded draws, dependent draws
  (MCMC or a chain; the sequence assumes independent draws), randomized
  QMC, weighted draws (bounds on the weighted integrand are needed), and any
  optimal choice of the batch size.
- Behaviour of existing code is unchanged; the stochastic calibration
  protocol, its digest and its results were not touched
  (`git diff` shows no change to `benchmarks/stochastic_calibration.py` or
  `benchmarks/results/stochastic-calibration-*`).

## Verification evidence

Commands run in the worktree on Python 3.12.1 (Windows) unless stated.

- Development run for cost (not a result):
  `python benchmarks/sequential_stopping.py --partition development
  --replicates-cs 60 --replicates-naive 2000 --out-dir <scratch>`: 54 s; the
  protocol was not changed afterwards.
- `python benchmarks/sequential_stopping.py --partition validation`: one run,
  10 min 14 s wall time (while the unit tests of this package also ran);
  numbers as in the table; protocol digest
  `eec47635679659344a4adebb74362058cba8a11b445c30757c14efa2a986abce`; exit
  status 0; files
  `benchmarks/results/sequential-stopping-validation-summary.json` (6 KB) and
  `...-replicates.json` (1.17 MB).
- `python -m pytest tests/test_sequential_stopping.py -q -p no:cacheprovider`:
  17 passed (7.4 s); Python 3.11.15 `unittest test_sequential_stopping`:
  17 tests OK (1.7 s).
- `python tools/generate_api_reference.py`, then
  `python -m pytest tests/test_documentation_contract.py
  tests/test_architecture.py tests/test_stability.py
  tests/test_api_reference.py -q -p no:cacheprovider`: 16 passed (99 s).
- `python -m ruff check` and `python -m ruff format --check` on the new
  module, the script and the test: clean;
  `MYPYPATH=src python -m mypy --strict src/probstat/design/sequential_stopping.py
  benchmarks/sequential_stopping.py`: no issues.
