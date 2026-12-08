# Fourier and Spectral Computing, Stage A: Technical Report

Date: 2026-12-08. Scope: the repository inventory, the literature review, a
discrete Fourier transform of any length with a real-input variant, plans
and backends, independent verification, and the preservation of the existing
interfaces. Decision record:
[ADR-0510](../adr/ADR-0510-discrete-fourier-transforms-of-any-length.md).

Every statement below names the file or the command it comes from. Where a
number is rounding-sensitive it is given to two digits and belongs to the
run named, on one machine; it is not a property of the library.

## 1. Summary by kind of claim

**Implemented.** The package `uncertis.numerics.transforms`
(`src/uncertis/numerics/transforms/`, six modules): `fft`, `ifft`, `rfft`,
`irfft`, `plan_fft`, `plan_rfft`, the plan classes and a bounded plan cache;
four kernels (radix 2, mixed radix, chirp convolution, direct sum); three
scale conventions; an optional NumPy backend; power-of-two scaling at the
ends of the binary64 range. The transforms of `measurement.signal` (`dft`,
`idft`, `rfft`) call it.

**Verified.** Every coefficient against an exact reference that shares no
code with the package for lengths up to 1025, chosen bins against the same
reference up to 100000, closed forms, every bin against NumPy up to 100000,
refusals, the planner's choices, and 35 mutants (section 9).

**Accelerated.** Nothing that a user of the existing functions can observe:
the three wrappers keep the meaning of their selectors, so a length that is
not a power of two still runs the defining sum through them. The new
functions give `O(N log N)` for every length. No timing is claimed
(section 7).

**Mathematically derived.** The nine registry records `EQ-NUM-FFT-001` to
`EQ-NUM-FFT-009` in `docs/equation-registry.md` (section 2). They are
derivations of known results written out for this code, not new results.

**Discovered.** Three defects of the previous transform (section 12), two of
them wrong answers reported as success at the edge of the range; that the
built-in `sum` of floats is compensated from Python 3.12, which made two
mutants equivalent on that version (section 9); and, from the inventory,
that the library has no periodogram or Whittle likelihood under
`stats/timeseries`, no characteristic-function inversion by a transform, and
no transform-based differentiation outside
`measurement/dynamics/timing_uncertainty.py`.

**Possibly original research.** None claimed. No literature search was made
that could support such a claim for anything in this stage, and nothing here
needs one: the algorithms are textbook.

**Unresolved.** Section 11.

## 2. Mathematical derivations

All in `docs/equation-registry.md`; the generated page is
`docs/math-reference/numerics.transforms.md`.

| Record | Content |
|---|---|
| `EQ-NUM-FFT-001` | The transform, its inverse and the three scale conventions |
| `EQ-NUM-FFT-002` | Roots of unity by integer reduction of the index to an octant; which symmetries then hold exactly |
| `EQ-NUM-FFT-003` | Mixed-radix decimation in time: the reordering, the stage identity, the operation count |
| `EQ-NUM-FFT-004` | Butterflies of radix 2, radix 4 and an odd prime in symmetric-pair form |
| `EQ-NUM-FFT-005` | Any length as a convolution with a chirp; exact reduction of `n^2` modulo `2 N`; the convolution length |
| `EQ-NUM-FFT-006` | A real signal of even length through a complex transform of half the length, and its inverse |
| `EQ-NUM-FFT-007` | Scaling by a power of two and when a result is refused |
| `EQ-NUM-FFT-008` | The defining sum with `math.fsum` |
| `EQ-NUM-FFT-009` | The work model, the choice of kernel and the bounds of the cache |

## 3. Architectural decisions

From ADR-0510, Decision:

- The package sits in layer 0 (`tests/test_architecture.py`), below every
  package that could use it, and imports only `core`.
- A selector is honoured or refused. `"auto"` is the only value that lets
  the planner choose, and a plan reports what it chose.
- Padding is internal to the chirp convolution. No function returns the
  transform of a padded signal.
- The reference kernel (`"direct"`) is part of the package and is the only
  one whose error does not grow with `log N`; `accuracy="reference"` selects
  it.
- The NumPy backend is explicit. The standard-library kernels are the
  default and the only ones the tests judge by the exact reference.
- Scaling happens only when the magnitude of the input requires it, so
  ordinary input does not pass through an extra multiplication.
- The existing selectors of `measurement.signal` keep their meaning; moving
  the consumers to the fast kernels is left to the next stage because it
  changes their rounding.

## 4. Changed public interfaces

- New: `uncertis.numerics.transforms` with fifteen names
  (`docs/api-reference.md`: 7003 public names in 37 package areas, from 6988
  in 36). Stability label `experimental`
  (`src/uncertis/core/stability.py`).
- `measurement.dft`, `measurement.idft`: same signature, same selectors,
  same messages of refusal. They raise `OverflowError` where they returned
  `inf` or `nan`; `idft` returns a representable inverse it used to lose.
- `measurement.rfft`: same signature; the Nyquist bin of an even length is
  real.
- `python tools/generate_api_signatures.py --check` exits 0: no recorded
  signature changed.

## 5. Independent verification results

Reference: `tests/fourier_reference.py`. It imports nothing from the
package; inputs are read as dyadic rationals, roots come from a 256-bit
fixed-point computation (Machin formula, Taylor series, repeated
multiplication), and sums are integer sums. It has its own tests
(`ReferenceSelfTests` in `tests/test_numerics_transforms.py`).

| Run | Result | Source |
|---|---|---|
| New tests and `tests/test_measurement_signal.py`, Python 3.12.1 | 116 passed, 1 skipped (slow tier), 1702 subtests | `python -m pytest tests/test_numerics_transforms.py tests/test_numerics_transforms_lengths.py tests/test_assurance_fourier_scale.py tests/test_measurement_signal.py` |
| Slow tier of the long lengths, Python 3.12.1 | 11 passed, 26 subtests (run before the last trimming of the default tier; not repeated) | the same file with `UNCERTIS_SLOW=1` |
| Signal, spectral, multitaper, deconvolution, timing and dynamics tests, Python 3.12.1 | 415 passed, 2 skipped (slow tier), 183 subtests | the test files matching those names |
| The same four files with `test_prerequisite_guides`, `test_architecture` and `test_assurance_ledger`, Python 3.11.15 | 142 passed, 1 skipped, 1726 subtests | `uv run --no-project --python 3.11 --with pytest --with mpmath --with matplotlib --with numpy python -m pytest ...` |
| The same, Python 3.13 | 142 passed, 1 skipped, 1726 subtests | the same command with `--python 3.13` |
| Contract and guard tests, Python 3.12.1 | 410 passed, 2 skipped, 11582 subtests, 4 failed (below) | `test_documentation_contract`, `test_documentation_examples`, `test_api_reference`, `test_math_reference`, `test_architecture`, `test_assurance_ledger`, `test_assurance_fourier_scale`, `test_learning_paths`, `test_prerequisite_guides`, `test_release_evidence`, `test_oracle_registry`, `test_sbom`, `test_verification_helpers`, `test_measurement_protocols`, `test_guide_figures`, `test_presentation` |
| `ReadmeTests` and `DocumentationContractTests` after the correction below | 19 passed, 939 subtests | `python -m pytest tests/test_documentation_examples.py -k "ReadmeTests or DocumentationContractTests"` |
| `ruff check .` | no finding | `uvx --from "ruff>=0.6,<0.17" ruff check .` |
| `mypy src/uncertis` | no issue in 1064 source files | `uvx mypy src/uncertis` |
| Whole test suite | **not run** | — |
| Linux containers (`python:3.11-slim`, `3.12-slim`, `3.13-slim`), standard library only | 119 tests, all passed, 5 skipped (those that need NumPy or mpmath, and the slow tier), on each of the three | `python -m unittest test_numerics_transforms test_numerics_transforms_lengths test_assurance_fourier_scale test_measurement_signal test_prerequisite_guides` |

The four failures of the contract and guard run:

- `README.md` gave the number of registry records before the nine new ones. Corrected; the row after it is the rerun.
- Two tests of `tests/test_presentation.py`: the stored deck data gives a floor of 17,600 tests and the tree has more than 19,500. The stored value was already behind on the tree this work started from, and the deck data is not changed here. The 86 tests added by this stage move the count across 19,600, so the floor has to be rebuilt once more when this work is merged (`python tools/build_presentation_data.py`).
- One subtest of `DefaultMutantListTests`: the anchor of the mutant `adr0494_running_moments_mean_of_extremes_overflows` does not match its file. Neither the mutant nor the file is touched by this stage; the 35 anchors registered here apply and compile.

The required lengths 1, 2, 3, 4, 5, 7, 16, 31, 32, 63, 64, 127, 128, 255,
256, 997, 1000, 1024, 1025, 4093, 4096, 16384, 16385, 65536 and 100000 are
all covered; what is checked at each is listed in ADR-0510, Verification.

## 6. Numerical accuracy results

Largest error of a coefficient over all bins, divided by
`sqrt(N) ||x||_2`, in units of `u = 2^-53`, for one random complex input per
length (Python 3.12.1, NumPy 2.2.6). Up to 1025 the comparison is with the
exact reference; above it the column is the difference from `numpy.fft`,
which is itself rounded.

| N | Method | Radices | Convolution length | Error / u | Against |
|---:|---|---|---:|---:|---|
| 3 | mixed radix | 3 | | 0.72 | exact |
| 31 | mixed radix | 31 | | 0.78 | exact |
| 64 | mixed radix | 4, 4, 4 | | 0.56 | exact |
| 127 | chirp | | 256 | 0.71 | exact |
| 255 | mixed radix | 3, 5, 17 | | 0.30 | exact |
| 256 | mixed radix | 4, 4, 4, 4 | | 0.36 | exact |
| 997 | chirp | | 2048 | 0.33 | exact |
| 1000 | mixed radix | 4, 2, 5, 5, 5 | | 0.18 | exact |
| 1024 | mixed radix | 4, 4, 4, 4, 4 | | 0.17 | exact |
| 1025 | mixed radix | 5, 5, 41 | | 0.22 | exact |
| 4093 | chirp | | 8192 | 0.33 | NumPy |
| 4096 | mixed radix | 4 (six times) | | 0.18 | NumPy |
| 16384 | mixed radix | 4 (seven times) | | 0.11 | NumPy |
| 16385 | mixed radix | 5, 29, 113 | | 0.13 | NumPy |
| 65536 | mixed radix | 4 (eight times) | | 0.052 | NumPy |
| 100000 | mixed radix | 4, 4, 2, 5, 5, 5, 5, 5 | | 0.051 | NumPy |

The largest value over all twenty-five required lengths was `0.78 u`. The
tests do not assert these numbers; they assert the budgets of
`tests/fourier_reference.py`, which are thresholds chosen for the tests and
not proved bounds.

## 7. Performance measurements

**NOT_RUN.** The machine carried other load for the whole of this stage, so
no timing is recorded and none is claimed.

What exists instead is a model: the planner compares kernels by a count of
operations in fitted units (`EQ-NUM-FFT-009`). The units were fitted to
timings taken under that load. On 30 lengths the kernel the model chose was
the faster one in those timings for 28; the two misses (889 and 2032) were
within a factor 1.17. This says that the model orders the kernels sensibly.
It is not a benchmark, and the crossover sizes against the defining sum and
against NumPy were not estimated.

The twelve application benchmarks of the programme (long-record spectral
analysis, autocorrelation, effective sample size, Toeplitz products,
structured Gaussian likelihood, random fields, inverse heat conduction,
Wiener deconvolution, Fourier amplitude sensitivity test, irregular
sampling, characteristic-function inversion, structured Gaussian processes)
belong to later stages and are all NOT_RUN.

## 8. Memory scaling

`plan.table_entries` counts the numbers a plan holds; it is deterministic.

| N | Method | Table entries | Entries / N |
|---:|---|---:|---:|
| 1024 | mixed radix | 2047 | 2.0 |
| 1000 | mixed radix | 2038 | 2.0 |
| 1025 | mixed radix (factor 41) | 2916 | 2.8 |
| 997 | chirp | 7140 | 7.2 |
| 16385 | mixed radix (factors 29, 113) | 39588 | 2.4 |
| 65536 | mixed radix | 131071 | 2.0 |
| 100000 | mixed radix | 200064 | 2.0 |
| 4093 | chirp | 28668 | 7.0 |

Storage is `O(N)` for every kernel: about `2 N` numbers for a length of
small factors, more when an odd prime factor up to 128 tabulates its rows,
about `7 N` for the chirp. Working storage is lists of length `N` (of the
convolution length for the chirp); the peak was not measured. No `N x N`
array is built anywhere, including by the direct
sum. The cache of the function-style calls holds at most 16 plans and
`2^20` table entries; a larger plan is built, used and dropped.

## 9. Mutation testing results

`python tools/mutation_check.py --only adr0510`: 35 mutants, 35 killed, none survived, none invalid; the tool reports the source and test trees unchanged by the run.

The first run, of 34 mutants, killed 32. The two survivors replaced `math.fsum` by the
built-in `sum` in the direct kernel; on Python 3.12 the built-in sum of
floats is compensated and returned the same values
(`sum([1e16, 1.0, -1e16, 1.0])` is `2.0` on 3.12.1 and `1.0` on 3.11.15), so
the mutants did not introduce the defect they were named for. They were
rewritten as a true running sum and an assertion on a bin other than zero
was added to `ScaleTests`; both are killed. No threshold was changed. The
thirty-fifth mutant renames the argument in a refusal of `idft`; it was
added with the test of the exact wording (section 12).

The mutants cover the classes the programme lists: sign of the exponent,
index reduction, the quarter-turn symmetry, the direct-sum index and its
summation, the radix-4 rotation, the mirror output and row index of the odd
butterfly, the stage twiddle, the chirp (conjugation, negative lags,
convolution length, inverse, scale), the real transform (Nyquist bin, odd
part, both directions), the norm, refusals, overflow returned as `inf`,
scaling, the plan (`repeats`, eviction, oversized plans) and the three
selectors of `measurement.signal`.

## 10. Formal verification results

None in this stage. No Lean statement was written or checked.

## 11. Known limitations and unresolved findings

Limitations (also in ADR-0510, Consequences):

- No Rader kernel. A length with a large prime factor runs as a chirp
  convolution when the work model prefers it (127, 997 and 4093 among
  the required lengths), with about seven numbers of tables per sample
  where a smooth length needs two.
- No radix 8, no unrolled butterflies of radix 3 and 5.
- A real signal of odd length costs a full complex transform.
- One dimension only; no cosine or sine transform; no nonuniform transform.
- The fast kernels have a tested budget, not a proved bound. The roots are
  as accurate as `math.sin` and `math.cos` are on `[0, pi / 4]`; no
  correctly rounded sine or cosine is assumed.
- `math.fsum` is documented as accurate, with a last-bit caveat on builds
  that add in extended precision.
- The consumers of `measurement.signal` still pay `N^2` for a length that
  is not a power of two.

Unresolved:

- Whether `"auto"` in `measurement.signal` should take the fast kernels.
  It changes the last digits of twenty call sites and of the tests that pin
  them; it needs its own record and a rerun of those tests.
- Benchmarks and crossover sizes (section 7).
- The whole test suite was not run for this stage; only the files named in
  section 5 were. No whole-suite run of this branch has been read.
- The inventory read 40 of its 152 entries only in part
  (`docs/research/fourier-infrastructure-ledger.md` names what was not
  read).
- The literature review classes many of its sources as verified
  bibliographically only; among them are Cooley and Tukey, Bluestein, the
  FFTW paper, Schatzman and Higham's chapter on the transform. They are
  cited for attribution of the ideas; no statement of the code or of its
  documentation is taken from their text.

## 12. Comparison with the previous implementation

Both trees were run by one script (`dft`, `idft`, `rfft` of
`measurement.signal`).

| Call | Before | After |
|---|---|---|
| `dft([1e308] * 4)` | `((inf+nanj), 0j, (nan+nanj), 0j)` | `OverflowError` |
| `dft([max, max])` | `((inf+0j), 0j)` | `OverflowError` |
| `idft([max, max])` | `((inf+nanj), 0j)` | `(max, 0)` |
| `rfft` of six samples, last bin | `3.25 - 1.5e-16j` | `3.25 + 0j` |
| `dft` of four samples | `(4.25, -2.5+1.25j, 2.75, -2.5-1.25j)` | the same |
| `dft` of three samples, bin 1, real part (exact `-0.875`) | `-0.8750000000000013` | `-0.8749999999999998` |
| Refusals (`"fft"` on length 3, unknown method, empty, non-finite) | four messages | the same four messages |
| `idft([])`, `idft([nan])` | "x must be non-empty", "x must be finite" | the same (a first version of the wrapper named `spectrum`; a test of the exact wording failed on it and the wording was restored) |
| Length 1000 through `dft` | defining sum | defining sum |
| Length 1000 through `numerics.transforms.fft` | not available | mixed radix `4, 2, 5, 5, 5` |

The previous roots came from `cmath.exp` of the angle; their largest
component error in an earlier probe of this stage was about `1.2e-15`,
against about `1.6e-16` for the octant reduction. That probe was not kept
as a test and the two numbers are indicative.

## 13. Comparison with external libraries

| Library | Used | What was compared |
|---|---|---|
| NumPy 2.2.6 (`numpy.fft`, pocketfft) | optional backend; comparison in tests when installed | every bin of `fft` and `rfft` at all required lengths up to 100000, `ifft` and `irfft` up to 16385 in the default tier |
| mpmath 1.3.0 | tests only, when installed | the roots of the reference |
| SciPy `scipy.fft` | **not used** | — |
| FFTW (pyFFTW) | **not installed, not used** | — |
| FINUFFT | **not installed, not used** | — |

No speed comparison with any of them was made. Conventions agree with
`numpy.fft` (sign, the three values of `norm`, the half spectrum of a real
signal); `irfft` differs on purpose in that the signal length is required.

## 14. Scientific research opportunities

None of these is claimed as new; each would need its own literature search
before any such statement.

- A proved, computable error bound for the mixed-radix and chirp kernels as
  implemented (roots by octant reduction, radix-4 stages without inexact
  products), to replace the tested budget. Schatzman (1996) and Higham's
  chapter are the starting points and have not been read.
- A certified transform: interval or exact-rational enclosures of the
  coefficients at moderate lengths, reusing the fixed-point reference of the
  tests as the oracle.
- Rounding of the chirp convolution for large primes, where the chirp phase
  varies fastest; one random input at 997 gave `0.33 u sqrt(N) ||x||`
  against the exact reference, and no worst case was searched for.
- Whether compensated butterflies are worth their cost in pure Python for
  inputs with large cancellation.

## 15. Scope boundary with structure-exploiting linear algebra

A separate line of work covers semiseparable and hierarchical matrices,
tensor formats, state-space Gaussian processes, differential algebra,
sparse automatic differentiation and factor graphs. This programme covers
the transform, convolution and correlation, Toeplitz and circulant
solvers, covariance on regular grids, random fields by circulant
embedding, nonuniform transforms and spectral differentiation. Two items
of the later stages fall between the two and should be settled before
either is built: Gaussian-process inference with structured covariance
(a regular grid belongs here, a state-space form there), and Toeplitz
solves by a hierarchical or semiseparable representation of the
generators.

## 16. What the next stage depends on

Stage B (convolution, correlation, circulant and Toeplitz operators,
structured covariance, integration of the existing consumers, benchmarks)
depends on this package. No critical correctness defect is open in it: the
assurance ledger lists the three findings of ADR-0510 as `fixed`
(`python tools/assurance_ledger.py`: 290 findings, consistent, on the
main branch with this stage merged).
