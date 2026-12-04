# ADR-0374: Block timeouts that stop a stuck process worker

- Status: Accepted (experimental APIs)
- Date: 2026-12-04

## Context

`foundations.run_blocks` (ADR-0350, ADR-0359) retries and cancels between
blocks and never interrupts a running one; its docstring said so ("there is no
timeout and no worker is killed"). A block that hangs (a lock that is never
released, a read from a dead mount) therefore holds the run for ever, in every
executor.

`concurrent.futures.ProcessPoolExecutor` cannot stop one worker: a future that
is running cannot be cancelled, and the pool offers no handle to the process
that runs it. Replacing the whole pool would also discard the blocks that
other workers are running in good faith. A thread cannot be killed in Python
at all.

No mathematics is introduced: the stream rule `derive_seed(root, "block", i)`
([EQ-RNG-BLOCK-001]) is used unchanged, so a block rerun after a timeout draws
from the same stream as a first-time success. No equation record and no
reference key is added.

## Decision

1. **`run_blocks(..., timeout=None)`.** A positive finite number of seconds
   per block (`ValueError` for zero, a negative number, `nan`, infinity, a
   `bool` or a non-number). `None` is the default and every existing call
   behaves as before.
2. **Process mode only; thread and serial refuse.** `timeout` with
   `executor="thread"` or `"serial"` raises `ValueError` before any block
   runs. A running thread cannot be stopped, so a thread timeout could only
   abandon the block while it goes on consuming CPU and holding its
   resources; a serial block runs in the calling thread. Refusing was chosen
   over "abandoned, not stopped" so that a timeout never reads as a stop.
3. **How the worker is stopped.** With a timeout the process executor does
   not use a `ProcessPoolExecutor`. It keeps up to `workers` spawned
   processes ("slots"), each with its own duplex pipe and its own copy of the
   task (pickled once with the process arguments, so the same pickling
   constraints as before apply and the pre-run pickle test is unchanged).
   The parent hands a block index to an idle slot; the worker replies
   `("started", i)` and then the reply record of the existing
   `_call_block_tracked` (`ok` or `failed` with class name, text, retry
   verdict). The clock of a block starts when the parent reads the `started`
   message, so interpreter start-up and the imports of a spawned worker are
   neither charged to the block nor limited. When the deadline has passed
   and no reply is waiting, the parent looks once more for a reply and, finding
   none, terminates the slot's process (`terminate`, then `kill` after 5 s),
   joins and discards it, and the next block starts in a fresh process: the
   pool is replaced one worker at a time, and the blocks that other workers are
   running are not disturbed. A reply that is waiting at that last look wins
   and the block counts as finished; a reply written after the last look is
   lost and the attempt is recorded as a timeout (a window of microseconds,
   not testable deterministically; the last look itself is tested). The
   `spawn` start method is used on every platform.
   **The timeout is a minimum, not a precise limit.** The deadline is the time
   at which the parent read `started`, plus `timeout`. A block is never
   stopped before it has run for `timeout` seconds, but it can run longer
   while the parent is busy (writing the manifest, which is rewritten in full
   for every block; spawning a worker; joining a worker that ignores `SIGTERM`
   on POSIX, up to 5 s for `terminate` and 5 s for `kill`). A block whose run
   time is within a few milliseconds of the limit can end either way.
   **Handle limit.** The parent waits on two handles per busy worker (the pipe
   and the process sentinel). `multiprocessing.connection.wait` accepts at
   most 63 handles on Windows, so 32 or more workers raised `ValueError` in the
   first version of this change. Now at most 60 handles go to one call; for
   more, `_wait_any` tests the handles in chunks without blocking every 5 ms
   until one is ready or the next deadline passes (a short poll, used only
   with 31 or more busy workers).
4. **One attempt, one record.** A timed-out attempt counts as one attempt
   under the existing retry policy and is recorded as
   `BlockAttempt(block, attempt, "timeout", "BlockTimeout", text)`, a third
   value of `outcome` besides `"failed"` and `"ok"` (the manifest reader
   accepts it; an older reader would call such a manifest malformed). The text
   is fixed ("block 3 exceeded the timeout of 0.5 s and its worker was
   terminated", the limit printed with `%g`), without a measured time, so
   identical runs write identical manifests (tested byte for byte). The
   record is made also when `retries` is 0, because a run with a timeout is a
   tracked run.
5. **Retry or fail.** `BlockTimeout` is a new exception class derived from
   `TimeoutError`, hence from `OSError`. If `retries` allows and
   `BlockTimeout` is an instance of `retry_on` (the default `(OSError,)`
   matches), the block is rerun from its original stream in a fresh worker;
   `retry_on=(ValueError,)` makes a timeout final. A final timeout raises
   `BlockExecutionError` with the block index, `__cause__` a `BlockTimeout`,
   the attempts and the blocks completed so far, like any other failed block.
6. **Finished blocks and the checkpoint stay valid.** The timed-out block is
   never recorded. After the first final failure no new block starts; the
   blocks that are running finish (each bounded by the timeout) and are
   recorded. The manifest is the ordinary one, the timeout is not part of the
   compared header, and a later call with the same settings, with or without a
   timeout and on any executor, recomputes only the unfinished blocks. The
   reduced total of a run whose timed-out blocks succeed on retry equals the
   total of a run without timeouts: results are stored by block index and
   reduced by the fixed merge tree (tested with an order-sensitive combine).
7. **What differs from the pool in timed mode (stated, not hidden).**
   - A worker that dies (`os._exit`, a crash) is attributed to the block it
     held: `BlockExecutionError.block_index` is that block, the attempt is
     recorded with error type `WorkerDied` and the exit code, and it is never
     retried. A pool can only report `block_index=None` with the blocks in
     flight.
   - At most `workers` blocks are in flight, so `max_in_flight` has no further
     effect; `cancel` is read before each start as before.
   - An exception that is not an `Exception` (`SystemExit`,
     `KeyboardInterrupt`) in a block is sent to the parent and re-raised
     unwrapped, as in every executor; the worker ends.
   - A block result that cannot be pickled fails that block (error type of the
     pickling error), as it does in the pool, where the error is also sent back
     as the exception of that block.
   - A run with a timeout also stores the thread caps (when set) in the
     manifest, like a run with retries, and records attempts for every failed
     block, also with `retries=0` (a tracked run). So "a timeout that never
     fires changes nothing" holds only for a run that succeeds with no
     thread-cap variable set; a failing run gains attempt records.
   - The terminated worker is killed, not asked to stop: its `finally`
     blocks and buffered output do not run, and side effects of the block
     (a partly written file) remain. A block with side effects must be safe to
     rerun, as already stated for retries.
   - Start-up of a worker is not limited: a worker that hangs before it reports
     `started` is not noticed by the clock. A worker that dies before it
     reports `started` (for example one that cannot import the task) is
     reported against the block it was handed with the message "worker died
     before starting block i (a start-up failure ...)" and the exit code; the
     pool reports a broken pool in the same case.
8. **New public name** (experimental): `BlockTimeout`; new keyword argument
   `timeout`; a third `BlockAttempt.outcome` value `"timeout"`. The signature
   snapshot and the API reference were regenerated.

## Consequences

- Without `timeout` the code paths, results, attempts and manifest bytes are
  those of ADR-0359 (pinned block digests and manifest SHA-256 are asserted
  again, and the two existing parallel test files pass unchanged). The only
  edit to an existing path is that the end of the pool branch, the raise of
  the final error, moved into a local function that both branches call.
- Process start-up is the same cost as before (one spawn per slot, plus one
  per timed-out block); per block the pipe round trip replaces a future (see
  the measurement below).
- A timeout is a wall-clock limit of the block, not of CPU time, and is
  measured by the parent from the start report; a block that is slow only
  because the machine is overloaded can time out. The retry policy is the
  existing one, with no delay between attempts.
- Not covered: cluster templates and remote schedulers, a timeout for thread
  and serial runs (refused), a limit on worker start-up, a timeout for the
  whole run (as opposed to one block), memory limits, and killing the
  descendants of a worker (only the worker process is terminated).

## Verification evidence

Commands run in the worktree (`PYTHONPATH="src;tests"`):

- `python -m pytest tests/test_parallel_timeout.py -q -p no:cacheprovider`:
  21 passed, 13 subtests passed, 18.28 s (wall 20.4 s).
- `python -m unittest test_parallel_timeout` with the Python 3.11.15
  interpreter (no pytest, no numpy): Ran 21 tests, OK, 17.5 s.
- `python -m pytest tests/test_parallel_executor.py
  tests/test_parallel_retry_cancel.py -q -p no:cacheprovider`: 69 passed, 84
  subtests passed, 28.97 s (unchanged files).
- Linux: a `python:3.12-slim` container with the sources mounted read-only,
  `python -m unittest test_parallel_timeout test_parallel_retry_cancel`: Ran
  56 tests, OK, 48.7 s.
- `python -m ruff check` and `ruff format` on the changed files, and
  `python -m mypy --strict src/probstat/foundations/parallel_executor.py`:
  no findings.
- Per-block overhead: 64 cheap blocks on 2 spawned workers, three runs each:
  pool 0.55, 0.59, 0.58 s; timed 0.64, 0.53, 0.53 s (a scratch script, one
  machine, dominated by the 0.5 s import of the worker).
  A stuck block (sleep 120 s) with `timeout=0.5` ended the run in 0.94 s.
- The tests assert: argument refusals; thread and serial refusal before any
  block starts; pinned digests and the pinned manifest hash with a timeout
  that never fires; a stuck block fails with a `timeout` record, the block
  index, `BlockTimeout` as cause, completed blocks equal to the clean ones,
  wall time at least the timeout, and no child process left afterwards (read
  from the children of the test process, not from process ids, which the
  operating system may reuse); retry then success with the total of a clean
  run, a pinned manifest hash and two simultaneous timeouts, the two attempts
  in different worker processes (told apart by a random token); retries
  exhausted; a `retry_on`
  that excludes the timeout; resume after a timeout recomputes exactly the
  gaps (serial and timed); a cancel callable in timed mode; an ordinary
  exception, a transient `OSError` retried, a dead worker, `SystemExit` and an
  unpicklable result; a worker that cannot import the task; 130 handles waited
  on in chunks; 32 workers (64 handles, none above 63 in one call, at most 32
  live children with `max_in_flight=40`); the thread caps stored in the
  manifest with `OMP_NUM_THREADS` set; the last look before termination
  (a reply waiting there wins; made deterministic by delaying the parent and
  blinding its first read).
- Limits in the tests: blocks that must succeed run under 1.0 to 2.0 s
  (`OK`, `RETRY`), stuck blocks under 0.5 s.

### Re-verification after the review fixes

- `tests/test_parallel_timeout.py`: 27 tests. Windows, Python 3.12, pytest:
  27 passed, 13 subtests passed in 51.4 s and 45.5 s (two runs; the machine
  was busy, and the 32-worker test alone takes 8 to 10 s of that, the rest is
  one to three seconds of process start-up per run). Python 3.11.15
  `unittest`: 27 tests OK, 43.8 s. Linux `python:3.12-slim`, sources
  bind-mounted from Windows: `unittest test_parallel_timeout` 27 OK, 54.6 s;
  `unittest test_parallel_timeout test_parallel_retry_cancel
  test_parallel_executor`: 96 tests OK (1 skipped), 168.7 s. The time is
  dominated by spawn start-up (about 0.5 s of imports per worker process); the
  file is above the 30 s target and was not made shorter by dropping cases.
  The test of an unimportable task shows the worker's own traceback on stderr.
- Contract, architecture, stability, API reference and release-evidence tests:
  81 passed, 104 subtests passed. The two older parallel test files: 69
  passed, 84 subtests passed. ruff, ruff format check and `mypy --strict`
  clean; the signature snapshot and API reference did not change.
