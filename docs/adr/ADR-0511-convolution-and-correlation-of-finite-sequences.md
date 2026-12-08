# ADR-0511: Convolution and correlation of finite sequences

- Status: Accepted
- Date: 2026-12-08

## Context

ADR-0510 put a transform of any length in `numerics.transforms`. The
operations that a transform makes cheap are products of sequences: the
convolution of two finite sequences, the lagged product sums of one or two
records, and the matrix products that are such sums in disguise. The
library computed each of them where it was needed, by a double loop
(`docs/research/fourier-infrastructure-ledger.md` lists the functions), and
had no kernel for them below the packages that would use one.

Three things make such a kernel more than a call of three transforms.

1. A transform route and the defining sum do not make the same accuracy
   statement. The sum bounds the error of an output by the rounding of that
   output's own products; a transform spreads an error of the order of the
   unit roundoff times the product of the two Euclidean norms over every
   output, so an output far below that level is not resolved and integer
   input does not give integer output. A function that silently changes
   route at some length changes what its small outputs mean.
2. A circular length that is too short adds the tail of a product to its
   head. For an autocorrelation the trap is specific: a transform of the
   record's own length returns the circular sequence, which is wrong at
   every lag other than zero.
3. The lag of a cross-correlation has two conventions that differ by a
   reversal, and a result is a bare sequence that does not say which one
   was used.

## Decision

1. **`convolve(a, b, *, mode, method, block, backend)` and
   `circular_convolve(a, b, *, method, backend)`** in
   `uncertis.numerics.transforms`, experimental as the package is. The
   convention is [EQ-NUM-CONV-001]: `c_k = sum_j a_j b_(k-j)`. `mode` is
   `"full"`, `"same"` (the `len(a)` outputs from index `(len(b) - 1) // 2`)
   or `"valid"`. Real input gives a tuple of `float`, one complex item a
   tuple of `complex`.
2. **Four routes, named, and a plan that reports the one that runs.**
   `"direct"` is the defining sum, each output a `math.fsum` of its
   products; `"fft"` is one circular convolution of a padded length
   [EQ-NUM-CONV-002]; `"overlap_add"` and `"overlap_save"` cut the longer
   sequence into blocks [EQ-NUM-CONV-003]; `"auto"` takes the cheapest of
   the first three by a work model [EQ-NUM-CONV-005]. A forced route is
   honoured or refused, never replaced. `plan_convolution` returns a
   `ConvolutionPlan` with the method, the range of outputs, the transform
   length, the block and the modelled work, before anything is computed;
   `circular_method` and `correlation_method` do the same for the other
   two families.
3. **The padded length is derived, not guessed.** For the outputs
   `start <= k < stop` of a product of lengths `M` and `N` the circular
   length is at least `max(M, N, stop, M + N - 1 - start)`, and is the even
   5-smooth length of least modelled work from that bound up to the next
   power of two. A product of 600 by 600 samples needs at least 1199 and
   uses 1280, not 2048; one of 1000 by 1000 uses 2048, which the model
   puts below 2000.
4. **Two accuracy statements, kept apart** [EQ-NUM-CONV-004]. The direct
   sum: `|fl(c_k) - c_k| <= 2 u sum_j |a_j| |b_(k-j)|`. The transform
   routes: an error of the order of `u log2(L) ||a||_2 ||b||_2` in every
   output, with no proved constant. The documentation of the package states
   both and what follows from the second.
5. **Finite input gives a finite result or `OverflowError`.** A product or
   a partial sum of the direct route that leaves the binary64 range is
   recomputed on mantissas and binary exponents; before a transform route a
   sequence whose largest component has a binary exponent outside
   `[-256, 256]` is brought into `[1/2, 1)` by an exact power of two and the
   exponents are restored on the result.
6. **`cross_correlation`, `autocorrelation`, `cross_covariance`,
   `autocovariance` and `correlation_lags`.** The convention is
   [EQ-NUM-CORR-001]: `r_xy[k] = sum_n x[n + k] conj(y[n])`. The lag is on
   the first record, so a first record that is the second one delayed by
   `d` samples peaks at lag `+d`. `correlation_lags` returns the lag of
   every item of a result. The covariances remove the sample means first.
   `normalization` is `"none"`, `"biased"` (`1 / n`), `"unbiased"`
   (`1 / (n - |k|)`) or `"coefficient"` [EQ-NUM-CORR-002]; the two middle
   ones and every covariance need records of one length.
7. **An autocorrelation by one transform pads to at least `n + max_lag`**
   [EQ-NUM-CORR-003], and uses one forward transform and one inverse, the
   squared moduli between them.
8. **`backend="numpy"`** hands the transforms to `numpy.fft` as in
   ADR-0510: explicit, optional, never the reference of a test.

## Consequences

- A convolution and a correlation kernel exist below every package. The
  consumers that move to them are named in ADR-0513; every other function
  of the ledger keeps its own loop until a record moves it.
- `"auto"` changes route with the lengths. The route is reported by the
  plan and can be forced; code that needs the per-output bound of the
  direct sum has to ask for `method="direct"`.
- Limitations, by decision or for lack of evidence:
  - One dimension only. A two-dimensional convolution needs a
    multidimensional transform, which the package does not have.
  - No streaming interface: the block routes take the whole of both
    sequences and return the whole result. They bound the transform length,
    not the memory of the output.
  - No batch of right-hand sides or of kernels in one call.
  - The transform routes have a test threshold and no proved bound; the
    constant in front of `u log2(L) ||a||_2 ||b||_2` is that threshold.
  - `"unbiased"` at lags near `n - 1` divides a sum of few products by a
    small count. By a transform route those lags are also the least
    accurate relative to their own size.
  - The units of the work model were fitted on one machine. What the model
    decides is compared with measurement in
    `docs/research/fourier-stage-b-report.md`; a crossover on another
    interpreter or machine may lie elsewhere, which costs time and not
    correctness.
  - `stats.timeseries.descriptive.autocovariance` and the autocovariance
    of the effective-sample-size estimators are not moved to this kernel
    here.
- Nothing here is claimed to be new. Convolution and correlation by
  transforms and in sections are attributed to [REF-STOCKHAM-1966], whose
  text was not read; the identities are derived in the equation registry
  and checked against exact sums.

## Verification

The reference is `tests/convolution_reference.py`. It imports nothing from
the library: a binary64 number is a dyadic rational, so the sequences are
converted to integers over a common power of two and every lagged product
sum is an integer sum; means, normalizations and matrix products use
`fractions.Fraction`. Agreement between two routes of the library and a
round trip are not used as evidence.

- `tests/test_numerics_convolution.py`, 35 tests. Every output of every
  route and mode against the exact sum for 45 pairs of the lengths
  1, 2, 3, 4, 5, 7, 16, 31, 32, 63, 64, 127, 128, 255, 256 (equal, long by
  short, short by long) with real input, and for chosen pairs with complex
  input; the direct route against its bound, the transform routes against
  their threshold. Block routes of a record of 203 samples with blocks of
  1, 2, 16, 17, 18, 64, 203 and 500 samples, in both orders of the
  arguments. Dynamic range: with inputs spanning sixty decades the direct
  sum keeps every output to four units of roundoff relative to itself, and
  the transform route is shown to lose the smallest one. Cancellation:
  `(1e16, 1, -1e16, 1) * (1, 1, 1, 1)` is exact by the direct sum. Scale:
  inputs near the largest and the smallest binary64 numbers, a partial sum
  that overflows where the output does not, an output that does and raises
  `OverflowError`. Plans: the range of each mode, the padded length, the
  route of chosen sizes, a forced route honoured or refused. Lengths 997,
  1000, 1024, 1025, 4093, 4096, 16384 and 16385 (65536 and 100000 in the
  slow tier) against the exact sum at chosen outputs; NumPy as a
  cross-check where it is installed.
- `tests/test_numerics_correlation.py`, 28 tests. Every lag against the
  exact sum for two records of unequal lengths, real and complex; a delayed
  copy peaks at the positive lag and the exchanged call at the negative
  one; the padded length (a constant record, whose circular sequence is
  flat where the linear one falls); the four normalizations against
  rational arithmetic, among them `(2, 4, 4, 4, 5, 5, 7, 9)`, whose biased
  autocovariances at lags 0 and 1 are `4` and `13/8`; records scaled by
  `2^-700`, `2^-40`, `2^3` and `2^500` give the same coefficients bit for
  bit; a mean square that is returned where the sum of squares overflows;
  autocorrelations of the lengths above at chosen lags; refusals.
- Mutants: 18 registered in `tools/mutation_check.py` (`adr0511_*`), for
  the wrap-free length, the start of `"same"` and of `"valid"`, the tails
  of overlap-add, the history of overlap-save, the summation of the direct
  route, the two rescalings, the rotation of the direct circular sum, the
  sign of the imaginary parts of a complex product, the lag axis, the
  conjugation, the padded length of a correlation, the two divisors, the
  mean, a missing second record and the largest lag.
  All 18 are killed. Two could not be killed as first written, for
  reasons that were the mutants' own: the rotation of the circular sum was
  an index change that returned the same list, and the summation mutant
  used the built-in `sum`, which is compensated since Python 3.12 (the
  trap recorded in ADR-0510). Both were rewritten as the defect they name
  and are killed by tests that already existed; no test was changed for
  them.
- A defect of the first version, found by a test before anything was
  published: `cross_correlation(x, None)` did not refuse, and returned the
  autocorrelation of `x` on the lag axis of a cross-correlation. It now
  raises `TypeError`, and a mutant restores the defect.
- Formal verification: none for this record.

## References

- [EQ-NUM-CONV-001] to [EQ-NUM-CONV-005] and [EQ-NUM-CORR-001] to
  [EQ-NUM-CORR-003]; [EQ-NUM-FFT-001] for the convention of the transform
  and [EQ-NUM-FFT-009] for its work model.
- [REF-STOCKHAM-1966] (metadata only, text not read); [REF-HIGHAM-2002] for
  the error of a sum of rounded products; [REF-PYTHON-MATH] for
  `math.fsum`; [REF-PERCIVAL-WALDEN-1993] and [REF-BROCKWELL-DAVIS-2016]
  for the lag convention and the sample autocovariance (texts not reopened
  for this record).
- ADR-0510 for the transform; ADR-0513 for the consumers.
- `docs/research/fourier-stage-b-report.md` for the measurements.
