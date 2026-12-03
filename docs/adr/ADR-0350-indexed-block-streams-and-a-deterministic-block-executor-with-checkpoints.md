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
   `spawn` context, the callable is pickled once up front, and a callable that
   cannot be pickled raises `TypeError`; there is no switch to another
   executor. `workers` must be 1 for `serial`. At most `max_in_flight`
   (default `2 * workers`) blocks are submitted and unfinished. No retry and
   no cancellation are provided.
4. **Order.** Results are returned in block order whatever the completion
   order. An optional `combine` is applied by `merge_tree`, a fixed pairwise
   tree (odd last item carried up), so a floating-point reduction depends on
   the block count only.
5. **Checkpoint.** With `checkpoint=path` every completed block rewrites a JSON
   manifest atomically (temporary file in the same directory, `fsync`,
   `os.replace`; the temporary file is removed on failure). The manifest holds
   the schema version, the stream rule name, root seed, block count, block
   size, sample count, a caller-supplied non-empty `config_digest`, per block
   the SHA-256 of the canonical JSON result and the result, and a digest of
   the whole manifest. Resuming compares all settings, checks the manifest
   digest, the block range and each block digest, refuses any mismatch or
   damage with `CheckpointError`, and runs only the missing blocks. Results
   must be plain finite JSON data (`canonical_json` of the library refuses
   `NaN` and infinity); with a checkpoint every block result, computed or
   resumed, is returned in its JSON-decoded form (tuples become lists).
6. **Failure.** An exception in a block raises `BlockExecutionError` carrying
   the block index (the lowest if several in-flight blocks failed), the
   finished results and the original exception as `__cause__`. After the first
   failure no new block is submitted; in-flight blocks are finished and
   recorded. A crashed worker process is reported the same way.

## Consequences

- Rewriting the whole manifest per block costs time proportional to the number
  of finished blocks, so blocks should be coarse enough that a block takes
  much longer than a manifest write.
- The manifest digest detects damage and mismatch, not malice (the digests are
  not keyed).
- `config_digest` is only compared as text; building it from the model, input
  and code version is the caller's job.
- Pure-Python process speed-up includes spawn start-up (about a second per
  pool on this machine) and is not promised for cheap tasks.

## Verification evidence

`tests/test_parallel_executor.py` (26 tests, 30 subtests; the helper tasks are
in `tests/parallel_executor_tasks.py`). Expected values come from an
independent recomputation of the seed rule in the test, the generator
re-seeded in the test, exact `Fraction` mean and sum of squared deviations,
and hand-computed merge-tree shapes.

- `python -m pytest tests/test_parallel_executor.py -q -p no:cacheprovider`:
  26 passed, 30 subtests passed, 12.87 s.
- Python 3.11.15 (`python -m unittest test_parallel_executor`): 26 tests OK,
  8.17 s.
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
  `tests/test_stability.py`, `tests/test_api_reference.py`: passed together with
  the new tests (42 passed, 30 subtests passed).
