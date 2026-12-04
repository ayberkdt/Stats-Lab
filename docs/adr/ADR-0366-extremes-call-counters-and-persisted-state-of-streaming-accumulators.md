# ADR-0366: Extremes, call counters and persisted state of the streaming accumulators

- Status: Accepted (experimental API: `statistics.ModelCallCounter`, `statistics.AccumulatorStateError`, the `to_state` / `from_state` pairs and the `minimum`, `maximum` and `extremes_known` properties)
- Date: 2026-12-04

## Context

`statistics.streaming` holds the mergeable accumulators (`RunningMoments`,
`WeightedRunningMoments`, `RunningCovariance`, `ExceedanceCounter`) and
`statistics.log_weights` the log-weight accumulator (ADR-0354).
`foundations.run_blocks` runs fixed logical blocks, stores each finished block
as JSON in an atomic checkpoint, resumes a run, and reduces the blocks in a
fixed tree (ADR-0350, ADR-0359). ADR-0354 left three items open: the minimum
and maximum, model-call counters, and a persisted accumulator state.

Reading the code first showed:

- No accumulator kept an extreme. `RunningMoments` had eight slots and none
  of them was a minimum or a maximum; `P2Quantile` keeps its smallest and
  largest observation as markers, but that summary is not mergeable and its
  markers are not exact order statistics of a merged stream.
- No call counter existed. `run_until` returns `sample_size`, the number of
  finite draws, and refuses a non-finite draw; it does not count failures.
  `OperatorCounts` (in `linalg`) counts forward and transpose applications of
  a linear operator, and `BlockAttempt` records failed attempts of a block;
  neither counts the model calls inside a block.
- The only persistence of an accumulator was `pickle` (the default state of a
  class with `__slots__`, with a `__setstate__` for the policy fields added
  in ADR-0354). Pickle is not a format to read from an untrusted file.
- `run_blocks` already stores any plain finite JSON block result in the
  checkpoint and returns it decoded, so a block can return the state of an
  accumulator without any change to the executor. Numbers pass through
  `canonical_json`, which refuses NaN and infinity, so a state must not hold a
  float that is non-finite or whose text form is lossy.

The derivations here are bookkeeping rules; no source for them was read. They
are registered as EQ-STAT-STREAM-010 to EQ-STAT-STREAM-012 and labelled
"derived here". Popoviciu's inequality and the Cauchy-Schwarz inequality are
used as consistency checks and are classical, not read.

## Decision

1. **Audit of the accumulator list of ADR-0354** (`exists` before this
   change, `added` here, `not done`):

   | Item | Status | Where |
   | --- | --- | --- |
   | min / max | added | `RunningMoments.minimum`, `maximum`, `extremes_known`; `RunningCovariance.minimum`, `maximum` (per coordinate) |
   | model-call counters (calls, successes, failures by class, non-finite results) | added | `statistics.ModelCallCounter` |
   | persisted state with a schema version | added | `to_state()` / `from_state()` on `RunningMoments`, `WeightedRunningMoments`, `RunningCovariance`, `ExceedanceCounter`, `LogWeightAccumulator`, `ModelCallCounter` |
   | extremes of `WeightedRunningMoments`, `LogWeightAccumulator` | not done | not asked for; a weighted extreme needs a rule for zero weights |
   | state of `P2Quantile` and `ReservoirSampler` | not done | P2 is not mergeable; a reservoir needs the state of its random generator |
   | HDF5 or Parquet adapters, external merge sort for exact quantiles | not done | out of scope |
   | resume of a run through the executor | exists | `run_blocks` checkpoints carry JSON; shown in the tests with accumulator states, no executor change |

2. **Minimum and maximum** are read-only properties of `RunningMoments` and,
   as tuples per coordinate, of `RunningCovariance` (EQ-STAT-STREAM-010).
   They are two more slots (`_min`, `_max`). `push` compares with `<=` and
   `>=` and keeps one of the observations; a merge takes `min` and `max` of
   the operands' extremes, so there is no rounding and every split, order and
   tree gives the same bits. The order puts `-0.0` below `+0.0` (private
   helpers `_smaller` and `_larger`), otherwise a merge of `[0.0]` and `[-0.0]`
   would depend on the argument order. Behaviour:
   - empty accumulator: `minimum` and `maximum` raise `ValueError`, as `mean`
     does; `extremes_known` is true;
   - policy `"count"`: an excluded NaN or infinity never touches the extremes;
     a stream of excluded values only is an empty accumulator;
   - an accumulator restored from a pickle written by the base commit holds
     observations whose extremes were not recorded. The pickle restores
     (`_restore_slots` takes a table of defaults, `RunningCovariance` gains a
     `__setstate__`), all moments are bit-identical, `extremes_known` is false,
     `minimum` and `maximum` raise `ValueError` saying the extremes are
     unknown, they stay unknown after later pushes, and a merge with such an
     accumulator is unknown too (unless the other operand is empty). The
     values are never guessed.
3. **`ModelCallCounter`** (new module `statistics/model_calls.py`). Every call
   is recorded in exactly one class: success (finite real result), failure of
   a declared class, failure of the reserved class `"undeclared"`, or
   non-finite result (counted by kind in the existing `NonFiniteCounts`), so
   `calls = successes + failures + non-finite` always holds
   (EQ-STAT-STREAM-011). The failure classes are names declared at
   construction; `record_failure` of an undeclared name raises and records
   nothing. `evaluate(model, *args, catch=..., **kwargs)` runs a model:
   an exception of a class in `catch` (whose names must be declared) is counted
   under that name and `None` is returned; any other `Exception`, and a result
   that is not a real number, is counted as `"undeclared"` and raised again, so
   a call is counted even if the caller swallows the error; `BaseException`
   (`KeyboardInterrupt`) is neither counted nor caught. `merge` adds every
   count (Python integers, exact) and refuses counters with different
   declared classes. `require_all_succeeded` raises if anything failed. The
   counter does not decide whether dropping the failed samples is harmless
   for an estimate.
4. **Persisted state.** `to_state()` returns plain JSON data (dict, list, str,
   int, `None`) with `schema_version` (1) and `type`; `from_state(state)`
   is a classmethod. Floats are written as the string of `float.hex()`
   (`"0x1.8000000000000p+1"`; zero is `"0x0.0p+0"`), not `repr`: both are
   exact in Python, the hexadecimal form is language independent, and it
   carries NaN and infinity as text instead of an invalid JSON number. The
   reader accepts only the canonical text (a regular expression, then
   `float.fromhex(text).hex() == text`), because `float.fromhex("1.5")` would
   silently read a decimal string as a hexadecimal one. Counts are JSON
   integers (a float, a boolean or a string is refused). The new module
   `statistics/accumulator_state.py` holds the schema version, the error
   class `AccumulatorStateError(ValueError)` and `StateReader`, which checks
   the type tag, the version, the exact key set and one field type at a
   time, and names the field in the message (`state['count'] must be at least
   0, got -1`). The accumulators then check the internal consistency
   (EQ-STAT-STREAM-012): counts non-negative; every float finite (a state in
   which a sum overflowed is written but refused on restore); an empty
   accumulator has zero moments and no extremes; `M_2 >= 0`; one observation
   has zero moments and equal extremes; with extremes known, `min <= x_1 <=
   max`, the mean between the extremes and `M_2 <= n (max - min)^2 / 4` (the
   last two with a relative slack `1e-6`); covariance: exact symmetry,
   non-negative diagonal, `|C_jk| <= sqrt(C_jj C_kk)` (slack `1e-6`);
   weighted sums: non-negative sums, zero moments with zero weight total, a
   positive weight total needs a positive count, `sum w^2 <= (sum w)^2`
   (slack `1e-6`); log-weight sums: `1 <= S_2 <= S_1 <= n_+`, `S_1^2 <= n_+
   S_2`, no `-inf` exclusion; exceedance: `events <= trials`; call counter:
   `calls` equals the sum, the failure table matches the declared classes,
   names sorted. Exclusions under policy `"raise"` are refused. The state is
   not a signature: it has no checksum and a hand-edited state that passes
   every relation is accepted. An accumulator restored from a state and then
   updated has the bits of one that was never saved; the tests compare the
   states (the hexadecimal strings) after the continuation.
5. **Resume through the executor.** No change to `run_blocks` was needed. A
   block task returns `{"moments": acc.to_state(), "calls": counter.to_state()}`;
   a `combine` function restores two results, merges and saves them. The test
   cancels a run after three blocks (serial and thread executors, then a
   two-worker spawn process pool), resumes it from the checkpoint file, and
   compares the results and the reduced total with an uninterrupted run
   bit for bit, and the total with a `merge_tree` over the restored block
   states.
6. **Bit-identity of existing outputs.** `RunningMoments.push` and `merge`
   keep their arithmetic; the extremes are updated beside it. A battery over
   four datasets (a `1e9` offset, `1e-12` scale, mixed binary magnitudes,
   small integers), whole, chunked, pairwise-merged and empty-merged
   `RunningMoments`, the `"count"` policy, `WeightedRunningMoments`,
   `RunningCovariance` (dimension 3), `ExceedanceCounter`, hashing counts,
   means, `M_2`, `M_3`, `M_4`, variances, kurtosis, standard errors,
   covariance and correlation matrices and `repr` strings, has the same
   SHA-256 under the base module (loaded from `git show fc630761`) and
   under the changed module. The battery uses only addition, subtraction,
   multiplication, division and square roots, `random()` data and `ldexp`, so
   it does not depend on the C library, and `math.fsum` instead of `sum`
   (Python 3.12 changed `sum` of floats; a first version of the test used `sum`
   and gave a different digest under 3.11).

## Consequences

- Existing calls, signatures, defaults and outputs are unchanged. The
  constructors are unchanged. `RunningMoments` and `RunningCovariance` have
  two more slots; `push` does two more comparisons per observation (measured
  below), and `RunningCovariance` gains a `__setstate__`.
- A pickle of the new classes carries the extremes; a pickle written by the
  base loads with unknown extremes. A pickle written by the new code cannot be
  read by the base code: the base `__setstate__` sets the slots by name and the
  base class has no `_min` slot, so loading raises `AttributeError` (checked by
  calling the base `__setstate__` with the new state). This is the usual
  one-way compatibility of added slots.
- `statistics` is labelled stable; the new names are experimental by this ADR
  and their docstrings. Register `statistics.accumulator_state` and
  `statistics.model_calls` as experimental at integration, as
  `statistics.log_weights` is.
- The state format is versioned (`schema_version` 1); a change of a field
  needs a new version and a reader for the old one. Version 2 is refused
  today with a message that names the field.
- Not covered: the state of `P2Quantile` and `ReservoirSampler`; extremes of
  `WeightedRunningMoments` and `LogWeightAccumulator`; HDF5 and Parquet
  adapters; external merge sort for exact quantiles; thread safety (the
  accumulators and the counter are not locked); a checksum or signature of a
  state; vector-valued model results in `ModelCallCounter` (scalar results
  only); merging counters with different declared failure classes (refused,
  not mapped).
- The `1e-6` slack of the relational checks is chosen above the rounding of
  `n` additions for `n` up to about `1e9` (relative `n * 1.1e-16`); an
  accumulator that consumed far more values than that could in principle be
  refused on restore. No such state was observed in the random search of the
  tests.

## Verification evidence

Commands run in the worktree (`eng-e26`), Windows, Python 3.12.1 unless
stated, `PYTHONPATH="src;tests"`.

- `python -m pytest tests/test_streaming_state.py -q -p no:cacheprovider`:
  28 passed, 214 subtests, 11.5 s (the process-pool resume test takes about
  3 s of it). Python 3.11.15 `-m unittest test_streaming_state
  test_streaming_statistics test_log_weight_accumulator`: Ran 76 tests, OK
  (numpy and scipy are not used by these tests).
- `python -m pytest tests/test_parallel_executor.py
  tests/test_engineering_acceptance_fixtures.py tests/test_streaming_statistics.py
  tests/test_log_weight_accumulator.py -q -p no:cacheprovider`: 156 passed,
  118 subtests (the existing tests of the touched accumulators and of the
  executor).
- `python -m pytest tests/test_documentation_contract.py tests/test_architecture.py
  tests/test_stability.py tests/test_api_reference.py tests/test_release_evidence.py
  -q -p no:cacheprovider` (after `python tools/generate_api_reference.py` and
  `python tools/generate_api_signatures.py`; the public names grew from 6488
  to 6490): 81 passed, 89 subtests. `tests/test_oracle_registry.py` with
  `tests/test_release_evidence.py`: 94 passed, 102 subtests (no benchmark or
  data file was added, so the registry is unchanged).
- `python -m ruff check` and `ruff format --check` on the touched source files
  and the two test files: clean. `python -m mypy --strict` on
  `accumulator_state.py`, `model_calls.py`, `streaming.py`, `log_weights.py`:
  no issues in 4 source files.
- Bit-identity against the base: the battery of the test hashes to
  `a2a282b3...8c33d` under the module of `fc630761` (loaded from `git show`)
  and under the changed module, in Python 3.12.1; under 3.11.15 the base module
  gives the same digest.
- What the tests assert. Merge identities: 5 datasets (a `1e9` offset, `1e-12`
  scale, mixed binary magnitudes, a single value, a pair) times 40 random
  partitions into up to 9 contiguous blocks (empty and single-element blocks
  occur), merged by `merge_tree` and by a random binary tree: count equal,
  minimum and maximum equal to `min` and `max` of the data to the bit, mean
  within `1e-13 * max|x|` and `M_2` within a relative `1e-9` of the exact
  `fractions.Fraction` two-pass value; 60 further random partitions give the
  one pair of extreme bit patterns; covariance (dimension 3, `1e9` offset in
  one column) against the exact `Fraction` co-moments (relative `1e-8`), 30
  partitions. Signed zeros, an empty accumulator, integers, the `"count"`
  policy and an all-excluded stream. Base pickles (four protocol-4 pickles
  written by `fc630761`, stored as hexadecimal in the test): restored, moments
  equal to a fresh accumulator's, extremes unknown, still unknown after pushes,
  unknown after a merge in both orders, empty one ordinary, covariance too.
  Round trips: every class through `json.dumps` and `json.loads`, with the
  continuation compared by the hexadecimal state; hard floats (`-0.0`, `5e-324`,
  the largest double); 120 and 100 random reachable states all restore.
  Refusals: 151 malformed-state checks (tables and single cases) (wrong state type, type tag,
  version as `2`, `0`, `"1"`, `True` and `1.0`, missing and extra fields,
  negative, float, boolean and text counts, decimal and non-canonical float
  text, NaN and infinity, negative `M_2`, extremes that contradict the first
  observation, the mean or `M_2`, asymmetric and Cauchy-Schwarz-violating
  co-moments, weight sums, log-weight sums, `events > trials`, an inconsistent
  call total, undeclared classes, unsorted classes) each checked for the field
  name in the message; the state of every class is refused by every other
  class. Call counter: counts against an independent `collections.Counter` of a
  500-outcome stream cut into 7 blocks, merged three ways. Executor: serial and
  thread runs cancelled after at least three blocks and resumed, and a
  two-worker spawn pool cancelled and resumed, each equal to an uninterrupted
  run (results and reduced states) bit for bit.
- Mutations installed in memory and caught by the new tests (control clean): a
  `min` that ignores the sign of zero (2 failures), the extreme-consistency
  checks turned off (3 failures), a merge that drops the other operand's
  minimum (143 failures and subtests), a `repr` instead of hexadecimal encoding
  of floats (26 failures). The process-pool test also failed in these runs,
  because they were started from standard input, which a spawn worker cannot
  re-import; that failure is an artifact of the harness, not of the mutation.
- Cost of the extremes, `RunningMoments.push` and `RunningCovariance(3).push`,
  median of 7 repeats over 300000 and 100000 observations
  (`.claude/tmp/eng/e26w/push_cost.py`, two runs, a busy Windows machine): base
  2360 and 2595 ns per observation for moments, current 2792 and 2446 ns;
  covariance base 9929 and 8889 ns, current 10569 and 10308 ns. The
  difference is of the size of the run-to-run noise (about 15 percent); no
  speed claim is made beyond "a few hundred nanoseconds at most".
- Defects found in existing code: none.
