# ADR-0359: Bounded retry, cancellation and checkpoint integrity for the block executor

- Status: Accepted (experimental APIs)
- Date: 2026-12-04

## Context

`foundations.run_blocks` (ADR-0350) runs the logical blocks of a study on a
serial loop, a thread pool or a spawn-context process pool and can checkpoint
every finished block. It had no way to rerun a block that failed for a
transient reason (an I/O error on a shared disk), no way to stop a long run
cleanly, and its resume path had three gaps: a manifest that lists the same
block id twice was read silently (the last entry won), a gap in the finished
set was only implied, and a manifest lost between a complete temporary file and
the final replace could not be recovered.

No new mathematics is introduced. A retried block uses the stream
`derive_seed(root, "block", i)` of [EQ-RNG-BLOCK-001] again, from its start, so
the invariance of the samples under the executor, the worker count and the
completion order extends to the number of attempts. No equation record is
added.

## Decision

1. **Bounded retry.** `run_blocks(..., retries=0, retry_on=(OSError,))`. With
   `retries=n > 0` a block that raised an exception of a declared type is rerun
   at most `n` times (at most `n + 1` attempts), in every executor, by the
   calling process resubmitting the block index; the stream is rebuilt from the
   root seed and the index, so a block that succeeds on a retry returns the
   bytes of a first-time success (tested with a task that draws from its stream
   before failing). The declared types must derive from `Exception`; declaring
   `KeyboardInterrupt`, `SystemExit` or `BaseException` raises `ValueError`,
   and a task that raises `KeyboardInterrupt` propagates unwrapped as before.
   The default `(OSError,)` leaves programming errors such as `TypeError` and
   `ValueError` unretried. With `retries=0` nothing changes whatever
   `retry_on` says. There is no delay between attempts and a running block is
   never interrupted.
2. **Attempt records.** `BlockAttempt(block, attempt, outcome, error_type,
   message)` for every failed attempt of a run with `retries > 0`, plus an
   `"ok"` record for a block that failed before it succeeded; first-time
   successes are not recorded. Attempt numbers count within one call. They are
   returned in `BlockRun.attempts`, carried by `BlockExecutionError.attempts`,
   and written to the manifest under a new top-level field `attempts`. The
   exception text is stored verbatim up to 500 characters, so it must not hold
   secrets. When the run ends in an error the attempts not yet in the manifest
   are written before the error is raised (best effort: a failing write does
   not hide the original error). A later call reads the stored attempts back
   and keeps them.
3. **Cancellation.** `cancel=` takes a `CancelToken` (a `threading.Event`
   wrapper added here), any object with `is_set()`, or a zero-argument
   callable. It is read in the calling process before each block is started.
   Once true, no new block is started, running blocks finish and are recorded,
   and `BlockRunCancelled` (a `RuntimeError`) is raised with `finished`,
   `unfinished`, `completed`, `attempts` and `complete = False`. The error has
   no reduced value and `combine` is not called. A request that arrives when
   every block has already been started does not cancel the run. The manifest
   written so far is a valid checkpoint: the next call with the same settings
   resumes it. A raised error was chosen over a returned partial `BlockRun` so
   that a caller who ignores the status cannot take a partial total for a
   complete one.
4. **Integrity.**
   - The manifest is parsed with a hook that refuses a repeated key. A block
     id listed twice raises `CheckpointError` naming the ids ("lists block ids
     [2, 5] more than once"); other repeated fields are named too. This is a
     behaviour change of existing code for a damaged file: ADR-0350 code
     accepted such a manifest (shown below).
   - `checkpoint_status(path)` reads a manifest without running anything and
     returns `CheckpointStatus`: block count, finished ids, gaps (the ids of
     `range(n_blocks)` with no result), attempts, stored thread caps and the
     names of `<manifest>.*.tmp` files. It checks the manifest digest, every
     block digest, the range of every key and duplicates.
   - `run_blocks` verifies after the run that every id in `range(n_blocks)`
     has a result, and raises `RuntimeError` naming the missing ids otherwise
     (an internal consistency check).
   - If the manifest is missing and temporary files of an interrupted write
     exist, the temporary file that passes every resume check (digest,
     settings, blocks) and holds the most blocks is written to the manifest
     path and removed (`BlockRun.recovered_from` gives its name); other
     temporary files are left alone. When a manifest exists, temporary files
     are never adopted or removed, as before.
5. **Thread caps.** The library does not set any global setting. It reads the
   variables in `THREAD_CAP_VARIABLES` (`OMP_NUM_THREADS`,
   `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS`,
   `VECLIB_MAXIMUM_THREADS`, `BLIS_NUM_THREADS`) and returns those that are set
   in `BlockRun.thread_caps`. A run with `retries > 0` or `cancel` also writes
   them to the manifest (`thread_caps`). To cap BLAS threads in process
   workers a caller sets the variables in its own environment before the pool
   is created (for example `OMP_NUM_THREADS=1` in the shell, or in
   `os.environ` before the first call and before any BLAS library is loaded in
   the parent); spawned workers inherit them. A test starts two workers and
   reads the value back in each.
6. **Manifest compatibility.** Attempts and thread caps are extra top-level
   fields, covered by the manifest digest and not compared on resume. A run
   without retries and without cancel writes exactly the old bytes (pinned by a
   SHA-256 of a manifest produced by the unchanged code), and manifests written
   by ADR-0350 code resume unchanged.
7. **New public names** (all experimental): `BlockAttempt`,
   `BlockRunCancelled`, `CancelToken`, `CheckpointStatus`, `checkpoint_status`,
   `THREAD_CAP_VARIABLES`; new defaulted `BlockRun` fields `attempts`,
   `thread_caps`, `recovered_from`; new keyword arguments `retries`,
   `retry_on`, `cancel`; new defaulted `BlockExecutionError.attempts`.

## Consequences

- A retry of a task with side effects repeats them: the executor guarantees the
  stream, not idempotence of the task body.
- Retry and cancellation act between blocks. A block that hangs is not
  stopped; timeouts that kill workers, cluster submission, MPI and a Slurm
  template are not provided.
- A cancel request is noticed when the next block is about to be started. With
  a pool, up to `max_in_flight` blocks that were already running at that moment
  finish and are recorded, so a cancelled parallel run holds at least the
  blocks that were finished when the request was noticed, not exactly `k`.
- Attempt numbers restart in every call; a block that failed in one call and
  succeeded in a resumed call has records from both calls in order.
- The manifest is still rewritten in full for every block (ADR-0350); the
  attempt list adds to its size only after failures.
- The digests are unkeyed SHA-256: they detect damage, not tampering.

## Verification evidence

`tests/test_parallel_retry_cancel.py` (25 tests; helper tasks added to
`tests/parallel_executor_tasks.py`). Expected values come from the executor as
it was before this change (block digests and a manifest hash recorded from the
unchanged code), from unfailed runs of the same task, from a hand-written list
of attempt records, and from hand-edited manifests (a repeated entry inserted
into the raw text, dropped blocks, copied temporary files).

- Transient failure of blocks 3 and 6 that succeeds on attempt 2 gives the same
  results, block digests and floating-point merge as the unfailed run for
  serial 1, thread 1/2/4 and process 1/2/4 workers, and the same 8 pinned
  digests as the pre-change executor.
- Retries exhausted: `retries=2` runs a block three times (counted by marker
  files) and then raises `BlockExecutionError` with three `failed` records;
  `TypeError` and `ValueError` run once with `retries=5`; a declared
  `TypeError` is retried; `retries=0` runs once.
- Cancellation after 3 finished blocks (serial: exactly blocks 0 to 2) then
  resume gives results, digests and the merge of a full run; thread and
  process runs (2 workers) stop with at least 3 finished and resume bitwise.
- Repeated block entry: before the change `run_blocks` resumed such a manifest
  silently (reproduced with the unchanged module: `resumed = (0, ..., 7)`);
  now `CheckpointError` names the ids [2, 5] / [7].
- Gaps (blocks 2 and 5 removed) are reported by `checkpoint_status` and are
  exactly the blocks recomputed; recovery from a complete temporary file, the
  fullest of several, with a foreign-config temporary file and a truncated one
  ignored; no adoption when a manifest exists.

Run together with the 34 tests of `tests/test_parallel_executor.py`
(unchanged), the two files give 59 passing tests under Python 3.12 on Windows
(about 20 s), Python 3.11 on Windows (22.6 s) and Python 3.12 in a Linux
container (55 s, one existing test skipped there). `ruff check`, `ruff format`
and `mypy --strict` are clean on the executor, the package `__init__`, the new
test file and the helper module.
