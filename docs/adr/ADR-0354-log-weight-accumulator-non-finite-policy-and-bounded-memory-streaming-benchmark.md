# ADR-0354: Log-weight accumulator, non-finite policy and a bounded-memory streaming benchmark

- Status: Accepted (experimental API: `stats.descriptive.LogWeightAccumulator`, `stats.descriptive.NonFiniteCounts` and the `nonfinite` argument)
- Date: 2026-12-04

## Context

`stats.descriptive.streaming` already holds the mergeable moment accumulators
(`RunningMoments`, `WeightedRunningMoments`, `RunningCovariance`) and a
mergeable failure counter (`ExceedanceCounter`), and `core.run_blocks`
with `merge_tree` (ADR-0350) reduces block results in a fixed order. Two gaps
remained for long importance-sampling studies:

- Importance weights are carried as `log w`. Weights of `exp(+-800)` overflow
  or underflow a double, so the weight-only effective sample size of
  `uq.monte_carlo.estimate_importance_sampling` (which works on linear weights
  and sees the whole sample at once) cannot be used on a stream of log-weights.
- Every streaming accumulator refuses a NaN or an infinity. For a long run
  that is a policy, but it is the only one: a study that wants to finish and
  report how many values were unusable has no way to do it without a wrapper
  that silently drops them.

No source for a log-space importance-weight merge was read for this change.
The log-sum-exp shift is classical and not read in a source; the merge rule
and the exclusion bookkeeping are derived here (EQ-STAT-STREAM-008 and
EQ-STAT-STREAM-009). The effective sample size is the existing
EQ-MC-ESS-001.

## Decision

1. **Audit of the accumulator list** (`exists` means present before this
   change; `added` means added here; `not done` is left open):

   | Item | Status | Where |
   | --- | --- | --- |
   | count | exists | `RunningMoments.count`, `ExceedanceCounter.trials` |
   | mean | exists | `RunningMoments.mean` |
   | centred second moment (and third, fourth) | exists | `RunningMoments.sum_of_squared_deviations`, `skewness`, `excess_kurtosis` |
   | vector covariance and correlation | exists | `RunningCovariance` |
   | weighted sums, frequency vs reliability weights | exists | `WeightedRunningMoments.variance(kind=...)` |
   | failure count | exists | `ExceedanceCounter.events`, Wilson interval |
   | min / max | not done | no accumulator |
   | non-finite counts | added | `NonFiniteCounts`, `nonfinite="count"` on `RunningMoments`, `WeightedRunningMoments`, `LogWeightAccumulator`; not done for `RunningCovariance`, `ExceedanceCounter`, `P2Quantile`, `ReservoirSampler` |
   | error (failed model call) counts | not done | no accumulator; a failed sample is not a value |
   | log-weight sums, ESS, largest normalized weight | added | `stats.descriptive.LogWeightAccumulator` |
   | model-call counters | not done | no accumulator |
   | self-normalized vs plain importance-sampling mean on a log-weight stream | not done | the existing estimator works on a whole sample |
   | persisted accumulator state | not done | block results are persisted by ADR-0350; accumulators have no serializer |
   | streaming quantile | exists (approximate) | `P2Quantile`, not mergeable, no error bound |

2. **New module `stats.descriptive.log_weights`** (standard library only, layer of
   `stats.descriptive`): class `LogWeightAccumulator`, exported from
   `uncertis.stats.descriptive` with `NonFiniteCounts`. State: the number of
   log-weights, the number of zero weights (`-inf`), the shift `m` (largest
   finite log-weight seen) and the shifted sums `S1 = sum exp(l - m)`,
   `S2 = sum exp(2 (l - m))` over positive weights. Outputs:
   `log_total_weight`, `log_sum_squared_weights`, `log_max_weight`,
   `effective_sample_size = S1^2 / S2`, `max_normalized_weight = 1 / S1`,
   `normalized_weight(l) = exp(l - m) / S1`, counts, and `merge`. The shift
   cancels in the ESS and in the normalized weights, so no weight is formed and
   their relative error does not grow with `|m|`; `normalized_weight` of
   `log_max_weight` equals `max_normalized_weight`. `S1` and `S2` lie in
   `[1, n]`; `m` and the log sums are doubles of the size of the log-weights and
   carry their rounding (about `|m|` times the machine epsilon). The ESS is
   clamped to `[1, positive_count]` (the clamp only removes rounding excess).
   `log_sum_squared_weights` is `+-inf` when `|2m|` exceeds the double range,
   where the true value is not representable.
   `merge` rescales both operands to the larger shift. All terms are
   positive, so there is no cancellation; the error of a merge is a few units
   of the machine epsilon per operation.
3. **Non-finite policy** as an optional keyword `nonfinite` (`"raise"`,
   default, today's behaviour; `"count"`) on `RunningMoments`,
   `WeightedRunningMoments` and `LogWeightAccumulator`. Under `"count"` a NaN
   or infinity is not added to any sum, it is recorded in
   `nonfinite_counts` (`NaN`, `+inf`, `-inf` separately; for
   `LogWeightAccumulator` only NaN and `+inf`, because `-inf` is a zero
   weight), and the counts add in `merge`. `repr` shows
   `nonfinite_excluded=k` when `k > 0` (all three classes), `require_no_exclusions()`
   raises, and `observed_count` (`RunningMoments`, `WeightedRunningMoments`)
   gives the number of values or pairs offered.
   Merging accumulators with different policies raises `ValueError`. For the
   weighted accumulator a pair with a non-finite value or weight is excluded
   as a whole and counted once, by the kind of the value if the value is
   non-finite and by the weight's kind otherwise; a finite negative weight
   still raises. Non-real input (strings, booleans, `None`) raises
   `TypeError` under both policies. `count` of `RunningMoments` still counts
   finite observations only.
4. **Existing outputs are bit-identical.** `RunningMoments` and
   `WeightedRunningMoments` define `__setstate__`, so a pickle written before
   the policy existed loads with policy `"raise"` and no exclusions.
   The new slots are written in the
   constructor and the `"raise"` branch of `push` runs the old validators and
   the old arithmetic. A stored digest of a battery of old-call outputs
   (moments, merged moments, skewness to 12 significant digits, kurtosis,
   standard error, weighted moments, ESS, variances of all three kinds, on
   `1e9 + 6 (U - 1/2)` data in chunks of 37) was computed with the unchanged
   code (`bd4b0c8e`) and is asserted in the test: `22dbd654...5d06`. The data
   use `random()` only and the skewness is rounded, because `gauss` and
   `M_2 ** 1.5` call the C library, whose last bit is not guaranteed to be
   the same on every platform (a first version of the digest used `gauss` data and full skewness bits).
5. **Benchmark** `benchmarks/streaming_memory.py`, result in
   `benchmarks/results/streaming_memory.json`: `N` cheap scalar samples
   (`random.random()`) generated and consumed chunk by chunk (default chunk
   65536, never above it), each chunk summarized by a fresh `RunningMoments`
   and a fresh `LogWeightAccumulator` (`log w = 40 (u - 0.5)`) and merged into
   the totals. Per size: a timed pass without tracing, then a pass under
   `tracemalloc` with the same seed (the digest of the results must match),
   and the Windows peak working set of the process after the size. The
   benchmark is not run by the test suite.

## Consequences

- No existing call changes: default policy, signatures and outputs are as
  before. `RunningMoments` and `WeightedRunningMoments` gain a keyword-only
  argument and read-only properties; their `__slots__` grow by two names.
- An estimate computed with `nonfinite="count"` describes the finite
  sub-stream, not the whole stream. The accumulators make that visible
  (counts, `repr`, `require_no_exclusions`) but cannot decide whether the
  exclusion is mathematically harmless; a caller that cannot defend it must
  keep `"raise"` or call `require_no_exclusions()`.
- The log-weight sums are only as good as the log-weights: a log-weight that
  was itself obtained from an overflowed density is not repaired.
- `LogWeightAccumulator` is not a self-normalized estimator. It does not
  accumulate `w f`; a self-normalized mean needs a second accumulator and is
  not done here.
- Not covered: min/max, model-call and error counters, persistence of
  accumulator state, non-finite policy for covariance, exceedance, quantile
  and reservoir accumulators, thread safety (accumulators are not locked),
  and the process-level resource limits of the specification (the benchmark
  is a single process).
- The register of stability: `uncertis.stats.descriptive` is labelled stable, so
  the new names are experimental by this ADR and their docstrings only; the
  module should be registered as experimental at integration.

## Verification evidence

Commands run in the worktree, Windows, Python 3.12.1 unless stated.

- `python -m pytest tests/test_log_weight_accumulator.py tests/test_streaming_statistics.py -q -p no:cacheprovider`:
  42 passed (24 new, 18 existing), 14 subtests, 15.5 s.
- Python 3.11.15: `python -m unittest test_log_weight_accumulator test_streaming_statistics`:
  Ran 42 tests, OK (numpy and scipy are not used by these tests).
- `python -m pytest tests/test_documentation_contract.py tests/test_architecture.py tests/test_stability.py tests/test_api_reference.py -q -p no:cacheprovider`
  (after `python tools/generate_api_reference.py`): 16 passed.
- What the tests assert: exact `Fraction` ESS, largest normalized weight and
  total weight of dyadic weights `2^k` (one zero weight included) to relative
  error `1e-13`; weights near `exp(+-800)` (`k` between 1100 and 1160 times
  `ln 2`, where `math.exp(800.0)` raises `OverflowError` and `math.exp(-800.0)`
  is `0.0`) to `5e-11` (the bound is the rounding of `k ln 2` in the log-weight,
  about `1e-13` relative per weight, with margin); all `2^11` contiguous
  splits of 12 values with empty blocks interleaved (log-weights with one
  `-inf`; values near `1e12`; weights with one zero), merged left to right,
  against the one-pass accumulator to `1e-13` (log space) and against exact
  moments to `1e-15` (mean) and `1e-12` (variance); all `1 + 2047 + 86526`
  set partitions of the 12 values into at most 3 blocks, each merged in one
  of the 6 orders (the order cycles with the partition index), same bounds;
  data `1e12 + k/16` against exact moments (the naive `sum x^2` formula errs
  by more than `1e-3` relative on them); `merge_tree` over `run_blocks`
  results of 8 blocks for the serial executor, 1, 2 and 4 threads and 2
  processes, bit-identical; counted exclusions leave the moments of the
  finite sub-stream bit-identical.
- Benchmark: `python benchmarks/streaming_memory.py` (chunk 65536, seed
  20261204), Intel64 Family 6 Model 158, Windows 11, Python 3.12.1, one
  process, nothing else running (an earlier run was stopped and discarded
  because another command of mine had been using a core):

  | N | wall, untraced | samples per second | first chunk | `tracemalloc` peak | traced wall |
  | --- | --- | --- | --- | --- | --- |
  | 1e5 | 0.14 s | 699,179 | 0.096 s | 4,272,184 B (4.07 MiB) | 2.1 s |
  | 1e6 | 2.22 s | 451,069 | 0.203 s | 4,274,488 B (4.08 MiB) | 25.0 s |
  | 1e7 | 29.92 s | 334,188 | 0.214 s | 4,274,488 B (4.08 MiB) | 329.0 s |

  The 1e5 and 1e6 rows are a rerun after the `uncertis.stats.descriptive` import was
  moved before the timers; the first run charged that import (about 0.9 s) to
  the 1e5 pass, which is why it had shown 1.16 s and 85,896 samples per
  second. The 1e7 row is kept from the first run (its traced pass takes
  329 s, so it was not repeated); its wall time includes the same import,
  about 3 percent. Result digests and `tracemalloc` peaks of the rerun are
  identical to the first run. The throughput of the small sizes is noisy
  (timings of 0.14 s and 2.2 s are single runs).
  The peak does not grow with `N`; it is of the size of the two chunk
  lists (65,536 floats each, about 2 MB per list with the float objects) that
  are alive at once. The Windows peak working set of the
  process was 21.4 MB at the start of the script, 53.4 MB after 1e5, 58.2 MB
  after 1e6 and 59.9 MB after 1e7 (a process high-water mark that includes
  the imports and the earlier traced passes), so the additional resident
  memory for 1e7 was about 38 MB, against the 256 MiB target of the proposal.
  Throughput of the 1e7 pass
  is for the whole loop (random numbers, list building, two accumulators,
  merges); it is not the speed of one accumulator.
- Lint and types: `python -m ruff check` and `ruff format` on the changed
  `src` files, the test and the benchmark; `python -m mypy --strict
  src/uncertis/stats/descriptive/streaming.py src/uncertis/stats/descriptive/log_weights.py
  src/uncertis/stats/descriptive/__init__.py benchmarks/streaming_memory.py`: no
  issues.
