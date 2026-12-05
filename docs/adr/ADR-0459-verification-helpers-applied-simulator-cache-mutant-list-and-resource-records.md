# ADR-0459: Verification helpers applied: simulator cache, mutant list and resource records

- Status: Accepted (two defects fixed in `inverse.adjoint.ode.SimulatorAdapter`;
  thirty mutants and one catalogue added to `tools/mutation_check.py`; one
  option added to `tools/benchmark_hot_paths.py`)
- Date: 2026-12-05

## Context

ADR-0447 added three helpers and applied them to a few cases: a textual
mutation runner with eight mutants, a stale-cache check applied to four
caches, and `core.ResourceRecord` that no harness used. Three rows stayed
`partial` (MR-12-04, MR-12-05, MR-12-07). Their open parts:

- the caches of `inverse.adjoint.ode` were found by search and not checked;
- the default mutant list had one mutant for four modules of the first three
  waves, and no link to the registry of `tests/oracle_mutations.py`;
- no benchmark harness emitted a `ResourceRecord`.

## Decision

1. **Caches (MR-12-05).** The helper `tests/linalg_helpers.stale_cache_check`
   was applied to every cache that a search of `inverse`, `numerics.ode` and
   `numerics.autodiff` finds and that the ledger did not list:
   - `inverse.adjoint.ode.SimulatorAdapter` (opt-in LRU cache). Two defects,
     fixed (see Consequences). The remaining stale case, a change of the
     simulator behind the callable, is the documented contract ("a stochastic
     or stateful simulator must not be cached"); the test shows that the
     helper reports it and that `clear_cache` and `cache_size=0` repair it.
   - `inverse.ReducedFunctional` (`model_version`, `invalidate`): the same
     contract, shown by the helper (silent change: stale; version bump or
     `invalidate`: fresh). Its key already used the bit pattern of floats.
   - the data misfit of `inverse.linear.proximal` (`_Misfit`): a defect, fixed
     (see Consequences). The one-entry cache is keyed on the point and on the
     identity of `data` and `operator`; two tests state the correct behaviour
     after each rebinding and a third checks the residuals by hand.
   - not reached by a mutation that the helper can apply: the one-entry caches
     keyed on the whole input with private state (`EllipticDiffusion1D`/`2D`,
     `TwoBodyRangeModel`, `AristoffBangerthForward`, the targets of
     `inverse.sampling`), whose model is held by reference (a change of the
     model's own state is outside the key, as for `EvaluationContext`), and
     `functools.cache` functions of pure arguments. `numerics.ode` has no
     cache.
2. **Mutants (MR-12-04).** Thirty mutants were added to
   `DEFAULT_MUTANTS`, one or more for each of nineteen modules of the first
   three waves that the stability row of the ledger names and that have an
   exact-fixture test: sign flips (adjoint right-hand side, Givens rotation,
   Lanczos recurrence, elimination updates, merit function), a wrong transpose
   (sparse `rmatvec` dispatch, the implicit KKT solve), an off-by-one in a
   loop bound (the scatter product), a wrong factor (inner product of the
   affine-invariant metric, the interior-point step fraction) and a missing
   normalisation (sphere retraction). Each mutant has a named test that kills
   it (`KILLERS` in `tests/test_verification_m5.py`; one real run per mutant
   against that single test in the slow tier).
3. **Link to the in-memory registry.** The two lists keep their own formats.
   A defect of `tests/oracle_mutations.py` is a context manager that replaces
   functions in every module that holds them by value; a text mutant is data
   that the runner applies to a copy of `src/`. Making one the other would lose
   what each does. The smallest link that makes a mutant in one visible from
   the other is by name: `Mutant.registry_key` names the in-memory defect it
   models, `catalogue()` returns both lists as one table (each row with its
   counterpart; an unknown key is an error), and `--catalogue` prints it. Four
   in-memory defects now have a text counterpart (`omit-logdet`,
   `flip-implicit-adjoint`, `flip-vjp`, `double-welch-satterthwaite-dof`);
   the other four have none yet and the table says so.
4. **Resource records (MR-12-07).** `tools/benchmark_hot_paths.py` gets
   `resource_workloads(repeats, only, trace_memory)`, which measures every
   workload with `core.measure_resources` (one untimed warm-up when
   `repeats > 1`, as in the timing mode) and returns `ResourceRecord` values,
   and the options `--records FILE` (plain data of the records as JSON) and
   `--trace-memory`. The table mode is unchanged. The test replaces the
   workloads by two small known ones and checks the fields, the methods and
   the number of calls (warm-up plus repeats, plus one with tracing); it never
   asserts a time. `core.resource_records` itself is unchanged.

No equation is evaluated, no equation record or bibliography key is added.

## Consequences

- Defect fixed, `inverse.adjoint.ode.SimulatorAdapter` (found by reading the
  cache against the documentation and by the helper; both reproduced before the
  fix):
  1. The cache key held the floats of the input, and `0.0 == -0.0`: a request
     at `-0.0` was answered with the result stored for `0.0`, although a
     simulator may tell them apart (`copysign`, `atan2`, a branch cut). The key
     is now the exact bit pattern of each entry (`float.hex`), as
     `ReducedFunctional` already did. Results for any other input are
     unchanged.
  2. `jvp` and `vjp` counted a cache hit as an execution
     (`counts.jvp`, `counts.vjp`, `diagnostics.jvp_calls` and `vjp_calls`),
     although the documentation defines the diagnostics as executions of the
     user callable and `value` already counted that way: after three identical
     requests the user `jvp` ran once and the counts read three. The count is
     now made where the callable (or the finite difference) runs, so a hit
     counts as a hit only. Without a cache (the default) every request is an
     execution and the counts are unchanged.
  Regression tests: `test_zero_and_negative_zero_are_different_inputs`,
  `test_counts_are_executions_and_a_hit_is_not_one` and
  `test_finite_difference_counts_follow_the_work_done` fail on the module of
  the base commit (3 failures) and pass on the fixed one.
- Defect fixed: `inverse.linear.proximal._Misfit` kept a one-entry cache keyed
  on the point only while `operator` and `data` are public attributes; after
  `misfit.data = ...` the residual at a warmed point was the old one. The class
  is private, built inside the functions of that module, and nothing in `src/`
  or `tests/` assigns either attribute (checked by search), so the defect was
  latent. The entry now also holds `data` and `operator` and is used only while
  both are the same objects (an identity test: rebinding either drops it; an
  in-place change of a mutable `data` object is outside the key, and the
  declared type is a tuple).
- No mutant survived (thirty of thirty killed, plus the eight of ADR-0447). A
  killed mutant shows that the named test pins the changed behaviour, not that
  the module is correct.
- Cost: the full list is now thirty-eight subprocess runs (several minutes);
  it stays in the slow tier. The default run of the new test module runs one
  real mutant.
- Open: four in-memory defects have no text counterpart; the modules of the
  first three waves that have no exact-fixture test were not mutated; macOS
  keeps only the process peak.

## Verification evidence

Commands run at the repository root (base 25052f56) with
`PYTHONPATH="src;tests"`.

- `python -m pytest tests/test_documentation_contract.py tests/test_architecture.py
  tests/test_stability.py tests/test_api_reference.py tests/test_math_reference.py
  tests/test_oracle_registry.py tests/test_math_infra_contracts.py` (Python 3.12,
  Windows): 143 passed, 1 skipped (the slow case), 2 failed: the two
  documentation-contract tests that require a `References:` section in every
  callable docstring, for four nested helpers of the fix; after adding the
  sections, `test_documentation_contract`, `test_api_reference`, `test_stability`,
  `test_ode_models`, `test_verification_m5` and `test_verification_helpers`
  together: 123 passed, 5 skipped (slow tier), 1 expected failure.
- `tests/test_verification_m5.py` after the `_Misfit` fix: Python 3.12 default
  tier 23 passed, 2 skipped (slow tier), no expected failure; Python 3.11
  (`uv run --python 3.11`, `unittest test_verification_m5`): 25 tests OK (2
  skipped). With `tests/test_documentation_contract.py` and the three test
  modules that name `proximal` (`test_proximal_sparse`, `test_sbi_workflow`,
  `test_sparse_extended`): 172 passed, 6 skipped. Before the fix, with
  `UNCERTIS_SLOW=1`, `python -m unittest test_verification_m5` ran 23 tests OK
  with one expected failure in 510 s (each of the thirty mutants run against its
  one named test and killed; the real workload of the harness); the slow tier was
  not repeated after the fix, which touches no mutant or workload.
- Regression tests on the module of the base commit (`git archive` of the base
  `src`): `SimulatorAdapterStaleCacheTests` 3 failures
  (`test_zero_and_negative_zero_are_different_inputs`,
  `test_counts_are_executions_and_a_hit_is_not_one`,
  `test_finite_difference_counts_follow_the_work_done`); on the fixed module,
  all pass.
- A script calling `tools/mutation_check.check_mutants` on the thirty new mutants,
  default test sets (two runs, 21 and 10 mutants; the first run reported one
  mutant `invalid` because its anchor occurred twice, replaced by a longer one
  in the second): thirty `killed`, none survived, none `error`. Failing tests per
  mutant (of the run): for example `sparse_rmatvec_dispatch_swapped` 12 of 58,
  `gmres_rotation_sign` 24 of 52, `kkt_two_by_two_block_inertia` 2 of 47,
  `sgd_momentum_sign` 1 of 57, `welch_satterthwaite_dof_doubled` 1 of 16.
- `python tools/mutation_check.py --catalogue`: 38 text rows and 8 in-memory rows,
  four of them linked.
- `ruff check` and `ruff format --check` on the four changed Python files with
  ruff 0.17.2 (local) and 0.16.10 (the pinned `ruff>=0.6,<0.17`): clean.
  `python -m mypy src/uncertis`: no issues in 1053 source files.
