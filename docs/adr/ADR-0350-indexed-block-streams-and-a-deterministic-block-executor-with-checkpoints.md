# ADR-0350: Indexed block streams and a deterministic block executor with checkpoints

- Status: Accepted (experimental APIs)
- Date: 2026-12-04

## Context

`foundations.SeedLineage` and `run_named_tasks` give one seed per named task
and run the tasks on threads. A long study of `N` samples needs a finer unit:
a seed per fixed block of samples, independent of the number of workers, an
executor that can use processes for pure-Python work, and a way to stop and
resume without redrawing or duplicating a block.

No published parallel-generator method was read for this change, and none is
implemented under its name. The block seed is a use of the existing SplitMix64
path rule (`derive_seed`, [EQ-RNG-SPLITMIX-001]); the block layout, the merge
tree and the manifest are derived here as conventions of this library
[EQ-RNG-BLOCK-001]. Independence of the block streams is by construction of
the hashing, not proved.

## Decision

1. **New module `foundations.parallel_executor`**, standard library only,
   layer 0, exported from `probstat.foundations`: `run_blocks`, `BlockRun`,
   `block_ranges`, `block_seed`, `block_stream`, `merge_tree`,
   `BlockExecutionError`, `CheckpointError`, `BLOCK_RNG_RULE`,
   `CHECKPOINT_SCHEMA_VERSION`. The package label of `foundations` is stable;
   these names are experimental by their docstring and ADR. The module is not
   listed separately in the stability table (to be registered at integration).
2. **Indexed stream rule.** Block `i` uses
   `RandomStream(derive_seed(root, "block", i))`, named
   `splitmix64-derive_seed(root,'block',index)-v1`. Existing `derive_seed`,
   `RandomStream`, `SeedLineage` and `run_named_tasks` are not changed; their
   seeds are pinned by a test taken from the unchanged code.
3. **Executors.** `serial`, `thread` and `process`. The process pool uses the
   `spawn` context. The callable is test-pickled up front, and one that cannot
   be pickled raises `TypeError`; it is pickled again for every submitted
   block, so large bound state is serialised once per block. A function
   defined in `__main__` under `-c`, a REPL or a notebook pickles but cannot
   be imported by a spawned worker; that is not detected and breaks the pool
   (reported as in decision 6). There is no switch to another executor.
   `workers` must be 1 for `serial`. At most `max_in_flight` (default
   `2 * workers`) blocks are submitted and unfinished. No retry and no
   cancellation are provided.
4. **Order.** Results are returned in block order whatever the completion
   order. An optional `combine` is applied by `merge_tree`, a fixed pairwise
   tree (odd last item carried up), so a floating-point reduction depends on
   the block count only.
5. **Checkpoint.** With `checkpoint=path` every completed block rewrites a JSON
   manifest through a temporary file in the same directory (flush, `fsync`,
   `os.replace`; the temporary file is removed on failure). `os.replace` is
   atomic on POSIX; it is not documented as atomic on Windows; the directory
   is not `fsync`-ed, so after a power loss the previous (valid) manifest may
   come back. On Windows `os.replace` fails with `PermissionError` while
   another handle holds the file; it is tried up to 6 times (5 retries, sleeps
   of 20, 40, 80, 160 and 320 ms, 0.62 s in all), then `CheckpointError` naming the path is raised with the
   results that are in the file in its `completed` (the block whose write
   failed is not included). One checkpoint file must not be used
   by two concurrent runs: the last writer wins, the blocks the other run
   finished are lost from the file and recomputed, and nothing is duplicated
   or corrupted. No lock file is taken. The manifest holds the schema
   version, the stream rule name, root seed, block count, block size, sample
   count, a caller-supplied non-empty `config_digest`, per block the SHA-256
   of the canonical JSON result and the result, and a digest of the whole
   manifest. Resuming compares all settings (value and type), checks the
   manifest digest, the block range and each block digest, refuses any
   mismatch or damage with `CheckpointError`, and runs only the missing
   blocks. Results must be plain finite JSON data (`canonical_json` of the
   library refuses `NaN` and infinity); a result that is not raises
   `BlockExecutionError` for that block (cause `TypeError` or `ValueError`)
   with the earlier blocks in `completed` and in the file. With a checkpoint
   every block result, computed or resumed, is returned in its JSON-decoded
   form (tuples become lists).
6. **Failure.** An `Exception` in a block raises `BlockExecutionError`
   carrying the block index (the lowest if several blocks raised), the
   finished results and the original exception as `__cause__`. After the first
   failure no new block is submitted; blocks already running are finished and
   recorded, also after a block result that cannot be encoded. After a failed
   manifest write the later results are not recorded. If a worker process dies, every running block fails with the same
   `BrokenProcessPool`, and the crashing block cannot be told from the others:
   `BlockExecutionError.block_index` is `None`, `in_flight` lists the blocks
   that were running (lost, not recorded), and `completed` holds the finished
   results. The same holds if the pool is found broken when the next block is
   submitted. An exception that is not an `Exception` (`SystemExit`,
   `KeyboardInterrupt`) raised by a task propagates unwrapped in every
   executor.
7. **Block index type.** `block_seed` and `block_stream` raise `TypeError` for
   a non-integer or boolean block index (a text index would address no
   logical block).

## Consequences

- The whole manifest is rewritten (and `fsync`-ed) for every block, so the
  total cost of a checkpointed run is quadratic in the number of blocks. With
  trivial integer results, serial, one run on one machine (other runs there
  gave 0.67 / 1.52 / 4.09 / 12.35 s, and a reviewer's machine 0.86 / 1.84 /
  5.68 / 15.34 s), 250 / 500 / 1000 / 2000 blocks took
  0.54 / 1.25 / 4.35 / 14.28 s (manifests of 26 / 52 / 104 / 210 kB; script
  `.claude/tmp/eng/e10_ckpt_cost.py`). Keep the block count of a checkpointed
  run to a few hundred, or make each block take seconds; an append-only
  journal with compaction is the follow-up that would remove the quadratic
  term and is not provided.
- The digests are unkeyed SHA-256: they detect damage and mismatch, not
  tampering; a forged manifest with recomputed digests is accepted.
- `config_digest` is only compared as text; building it from the model, input
  and code version is the caller's job.
- Pure-Python process speed-up includes spawn start-up (0.96 to 1.10 s for a
  2-worker pool with trivial blocks in one run here, about 0.55 s on a
  reviewer's machine, `e10_startup_out.txt`) and is not promised for cheap
  tasks. All timings in this ADR are single-machine numbers.
- Header integers are stored as plain `int`, so `int` subclasses such as
  `IntEnum` resume their own checkpoints.

## Verification evidence

`tests/test_parallel_executor.py` (34 tests, 46 subtests; the helper tasks are
in `tests/parallel_executor_tasks.py`). Expected values come from an
independent recomputation of the seed rule in the test, the generator
re-seeded in the test, exact `Fraction` mean and sum of squared deviations,
and hand-computed merge-tree shapes.

- `python -m pytest tests/test_parallel_executor.py -q -p no:cacheprovider`:
  34 passed, 46 subtests passed (10 runs on Windows 3.12: 10 of 10 passed,
  12.5 to 18.9 s each).
- Python 3.11.15 (`python -m unittest test_parallel_executor`): 34 tests OK in 5
  of 5 runs (13.2 to 14.8 s); 10 of 10 runs in each of python:3.11-slim and
  python:3.12-slim containers (one Windows-only test skipped, 30.5 to 34.8 s
  each, 2 CPUs not capped).
- Serial, thread (1, 2, 4 workers) and process (1, 2, 4 workers) block results
  are equal and have equal block digests.
- Merged moments from 16 blocks of 64 samples agree with the exact value:
  mean within 1e-15, sum of squared deviations within relative 1e-12, and
  are bitwise equal across serial, 2 and 4 threads.
- Interrupted run (failure at block 5 of 8) then resume: blocks 5, 6, 7 are
  the only ones run, the result and block digests equal the uninterrupted run.
- Timing of a pure-Python task of 300 000 draws per block, 48 blocks, best of 3
  per setting, including pool start-up (12 logical CPUs, other work on the
  machine): serial 6.79 s; process 1, 2, 4 workers 7.09, 4.74, 2.59 s, that
  is 0.96, 1.43, 2.62 times the serial speed (the script
  `.claude/tmp/eng/e10_timing.py`; an earlier run with 24 blocks gave 0.93,
  1.90, 1.66 and a first one, taken while another job ran, 0.78, 1.24, 1.75, so
  the values are noisy).
- `ruff check`, `ruff format --check` and `mypy --strict` on the new source
  files: no findings.
- `tests/test_documentation_contract.py`, `tests/test_architecture.py`,
  `tests/test_stability.py`, `tests/test_api_reference.py`: 16 passed
  (110.76 s).
- Regression tests for a pool that breaks after a finished block, a crash
  attributed to the pool, a failed or retried manifest replace, unencodable
  results, `SystemExit` in every executor, the in-flight cap (peak 4 and 2
  observed), text block indices, and tampered manifests with a recomputed file
  digest (each check reached and asserted by message) were run against the
  previous source: 13 failures there, none after the fix.
