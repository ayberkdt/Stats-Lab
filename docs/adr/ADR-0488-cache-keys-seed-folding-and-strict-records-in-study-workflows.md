# ADR-0488: Cache keys, seed folding, comparison caveats and strict records in study workflows

- Status: Accepted
- Date: 2026-12-07

## Context

The study workflow stores and reuses things: forward-model values in an
evaluation cache, random streams derived from integer seeds, simulation
comparisons, and records read back from JSON. A pass over these paths
looked for a case in which a stored value is reused for a different
question, two different questions share one random stream, or a stored
record is read as something it is not. The six defects below were
reproduced on the previous code before any change, and each has a test that
fails on it. Severity follows the scale of ADR-0481:
P0 is a wrong result reported as valid with a safety or decision impact, P1
a wrong result reported as valid, P2 a loss of accuracy or a failure that
is reported, P3 a minor matter. None of the six is P0 or P1.

1. **The evaluation cache key used Python equality (P2).**
   `EvaluationCache.key` returned `tuple(sorted(parameters.items()))`, so
   `0.0` and `-0.0` gave one key, and so did `True`, `1` and `1.0`. A model
   returning `copysign(1, x)` got the cached `1.0` for `-0.0` (the true
   value is `-1.0`), and a model that branches on a fixed parameter `mode`
   returned `[10.0, 10.0, 10.0]` for the three values `True`, `1`, `1.0`
   where the true outputs are `[10.0, 20.0, 30.0]`. The documentation
   promised "bit-identical inputs".
2. **The cache key had no identity of the forward map (P2).** Two models
   that shared one cache served each other's values: `f(x) = x` and
   `f(x) = -x` both returned `0.7` at `x = 0.7` (the second should be
   `-0.7`), and `UQStudy(cache=shared)` reported status complete.
3. **Seeds and integer keys of 64 bits or more aliased smaller ones (P2).**
   `derive_seed` reduced the root and every integer key modulo `2^64`:
   `derive_seed(5)` and `derive_seed(5 + 2**64)` were both
   `7134611160154358618`; `derive_seed(1, 3)` equalled
   `derive_seed(1, 3 + 2**64)`; `RandomStream(2**64 + 7).child("a")` had the
   seed of `RandomStream(7).child("a")` although the two streams' own
   generators differ; and `plan_unit_split` with `root_seed = 2**64` gave
   the split of seed 0. Seeds of 128 bits, taken from operating-system
   entropy, are common.
4. **A paired precision comparison hid the repetitions it lost (P2).** With
   a method that failed in 160 of 200 repetitions,
   `SimulationStudyResult.compare_precision` returned
   `PrecisionComparison(relative_gain=0.0, standard_error=0.0,
   correlation=1.0, pairs=40)` and nothing else. The numbers are those of
   the 40 shared successes; the fact that 160 repetitions were dropped, and
   that the result is conditional on both methods succeeding, was not
   stated.
5. **Record loaders ignored unknown fields (P3).**
   `ObservationBatch.from_json`, `ResultEvidence.from_json`,
   `DesignCandidate.from_json` and `ExperimentCampaign.from_json` accepted a
   field that is not part of the schema, at the top level and inside a
   campaign event, although such a field is not covered by the digest. A
   missing field raised a bare `KeyError` (`'values'`, `'censored'`).
6. **An integer that a double cannot hold was rounded silently (P3).**
   `ObservationBatch` coerced the integer `2**53 + 1` to
   `9007199254740992.0`.

## Decision

1. **The key carries the exact type and the bits.** `EvaluationCache.key`
   sorts the parameters by name and keys each value by `_exact_key`: a
   float as its type and `float.hex` (so the sign of zero is part of the
   key), a complex number by the keys of its two parts, a tuple or
   frozenset element by element, and any other hashable value as its exact
   type and itself. A value equal to another of a different type simply
   misses. A NaN anywhere in a value, or an unhashable value, gives no key,
   so the call is not cached and a NaN never hits.
2. **The key carries the forward callable.** `EvaluationCache.key` takes an
   optional `owner`, and `ProbabilisticModel` passes its forward callable in
   `evaluate` and in `evaluate_many`, so the key is `(callable, items)`.
   The cache holds a reference to the callable, so the identity cannot be
   recycled. Two model objects wrapping the same callable share entries
   (the documented use); two different callables never do; a callable that
   cannot be hashed is not cached. What no key can detect is a callable
   whose captured state changes between calls (a closure over a mutable
   object): the cache then serves values computed under the old state. The
   docstrings of `EvaluationCache`, of the `cache` option of
   `ProbabilisticModel.evaluation_context` and of the `cache` argument of
   `UQStudy` say so, and `EvaluationCache.clear()` empties it. `hits`,
   `misses`, `max_entries` and the read-only stored outputs are unchanged.
3. **Wide seeds are folded limb by limb.** `derive_seed`, `RandomStream`
   and `plan_unit_split` map a non-negative integer root or key `v` through
   `_integer_state`: for `v < 2^64` it is `splitmix64(v)`, exactly as
   before. A larger `v` is consumed in 64-bit limbs, least significant
   first: with `L` the number of limbs, `s = splitmix64(D xor L)` for the
   fixed constant `D = 0x3C6EF372FE94F82B`, then `s = splitmix64(s xor
   limb)` for each limb, and the result is `splitmix64(s)`. The result
   depends on every limb and on `L`, and its chain differs from the chain of
   a path, which starts from the root and absorbs one mixed key at a time.
   Negative, `bool` and float seeds stay refused. A search of the library
   found no other caller that masks a seed to 64 bits.
4. **The comparison states its losses.** `PrecisionComparison` gains the
   required fields `repetitions`, `method_failures` and
   `reference_failures`, after `pairs`. When `pairs < repetitions`,
   `compare_precision` issues `PairedComparisonWarning` (a `UserWarning`,
   exported from `uncertis.methodlab`) that gives the counts and says the
   comparison is conditional on both methods succeeding. `render()` adds one
   line under the performance table when any method has failures. No
   computed measure changes.
5. **Loaders refuse what they do not understand.** After the schema-version
   check, a field outside the schema of the record, or a missing field, is
   a `ValueError` that names the fields and the record type. For the
   campaign, the same check is applied to the top level and to every event,
   and raises `CampaignIntegrityError` (the error that the other integrity
   failures of the campaign already raise).
6. **An integer must be exact.** An integer observation value whose
   conversion to a double is not exact is a `ValueError` that names the
   observation and the position. Exact integers, `bool` handling and
   non-integers are unchanged.

## Consequences

- Hit rate: values equal in value but not in type (`1` and `1.0`), and `0.0`
  and `-0.0`, are now different entries, so a workload that mixed them
  evaluates the model more often. A cache shared by models with different
  callables no longer shares entries between them. The cache holds a
  reference to every callable that was used with it.
- Reproducibility: roots and integer keys below `2^64` give the values of
  earlier releases. A seed of `2^64` or more now gives a different stream
  than before (it used to give the stream of its low 64 bits), so a stored
  result computed from such a seed does not reproduce.
- API: `EvaluationCache.key(parameters, owner=None)` has an optional second
  argument. `PrecisionComparison` has three new required fields, so direct
  construction from the old nine fields fails. `compare_precision` can now
  warn, and a caller that turns warnings into errors will see it when
  repetitions failed. `PairedComparisonWarning` is new.
- Records: a record with an unknown or missing field is refused where it
  was loaded before. The 83 dependent test files pass with the strict
  loaders (one unrelated failure), so none of the records they load was
  refused.
- Not changed, and recorded as open: a callable whose captured state changes
  is not detected by the cache. `json_safe` writes a NaN as the text
  `"nan"`, and the dictionary form of a stage record has no schema version.
  The model contract has no channel for non-convergence of a forward model.
  `ResultEvidence.status` defaults to `"converged"`. Not examined: the
  parallel executor, resource records, laboratory runs, chain hold-out,
  racing and certification, the campaign report vocabulary, the use of
  `lru_cache` in the engineering modules, cache eviction, and the time of
  check to time of use of manifest files.

## Verification

The reproducers are the scripts of the pass above; each is run on the tree
before the changes and on the tree after them. Seeded references are the
values the previous code produced.

| Check | Before | After |
|---|---|---|
| `key(-0.0) == key(0.0)` | True | False |
| `key(1) == key(1.0) == key(True)` | True | False |
| `copysign` model, `f(-0.0)` through the cache | `1.0` (one hit) | `-1.0` (no hit) |
| Model branching on fixed `mode` = `True`, `1`, `1.0` | `[10.0, 10.0, 10.0]` | `[10.0, 20.0, 30.0]` |
| Models `x` and `-x` sharing one cache, value of the second at 0.7 | `0.7` | `-0.7` |
| Closure whose state changes between two studies | stale value, hits 64 | unchanged (not detected; documented) |
| `derive_seed(5) == derive_seed(5 + 2**64)` | True (`7134611160154358618`) | False (`5208886066884777603` for `5 + 2**64`) |
| `derive_seed(1, 3) == derive_seed(1, 3 + 2**64)` | True | False |
| `RandomStream(2**64 + 7).child("a")` same seed as `RandomStream(7).child("a")` | True | False |
| `plan_unit_split` with `root_seed = 2**64` has the parts of seed 0 | True | False |
| 2778 stored entries (2777 root and path pairs below `2^64`, one stream entry) | reference | all 2778 identical |
| 160 of 200 repetitions failed, `compare_precision` | no warning, no counts | `PairedComparisonWarning`; `repetitions = 200`, `method_failures = 160`, `reference_failures = 0` |
| `render()` with a failing method | no note | one note that the measures are conditional on success |
| `ObservationBatch` and `ResultEvidence` JSON with an extra field | loaded | `ValueError` naming the field |
| The same JSON with `values`, or `warnings`, removed | `KeyError` | `ValueError` naming the field |
| Campaign JSON with an extra top-level or event field | loaded | `CampaignIntegrityError` |
| Campaign JSON without `evidence_sha256` and `head_sha256` | "head hash mismatch" | "missing field(s)" naming both |
| `ObservationBatch` value `2**53 + 1` | `9007199254740992.0` | `ValueError` |
| `ObservationBatch` value `2**53` | `9007199254740992.0` | `9007199254740992.0` |
| `tests/test_assurance_workflow_integrity.py` | 23 failed, 12 passed | 35 passed |
| 83 dependent test files | not run | 2367 passed, 9 skipped, 1 failed (a quadratic-programming test of the elastic bar case, outside these paths) |

## References

- [REF-STEELE-LEA-FLOOD-2014] and [EQ-RNG-SPLITMIX-001] for SplitMix64 and
  the derivation of child seeds.
- [REF-MORRIS-WHITE-CROWTHER-2019] and [EQ-MLAB-ADEMP-007] for the paired
  relative gain in precision and for reporting failed repetitions of a
  simulation study.
- [EQ-MEAS-OBS-005] for the canonical record serialization and its digest.
- [REF-SMITH-UQ-2024, Chapter 3] for the evaluation cache of a forward
  model.
- ADR-0481 for the severity scale.
