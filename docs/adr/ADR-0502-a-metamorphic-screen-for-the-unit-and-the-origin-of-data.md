# ADR-0502: A metamorphic screen for the unit and the origin of data, and the range of sums of squares

- Status: Accepted
- Date: 2026-12-08

## Context

The defects of ADR-0479, ADR-0494, ADR-0499 and ADR-0500 were found by
reading: a routine that squares its data as given, or forms sums before it
centres them, was noticed by someone who looked at that routine. Reading
does not say which routines were not looked at. A statistic has a definite
behaviour when the unit of its data changes and when a constant is added
to them, and that behaviour can be tested without knowing what the
statistic is.

`tools/metamorphic_screen.py` does this. It calls every public function
whose required parameters are samples, or dimensionless parameters it can
supply by name, on a sample of twelve multiples of `1/1024`. It learns the
behaviour of each number in the result from a mild change: the data
multiplied by `2^66` and `2^-66` show the degree of homogeneity of the
number (one of `0`, `1`, `2`, `-1`, `-2`, `3`, `4`, `1/2`, `-1/2`), and
the data moved by `+8` and `-8` show whether it is invariant or moves with
the offset. The call is then repeated at `2^k` for `k` in `332`, `500`,
`531`, `664`, `830` and `997` and their negatives, and at the offsets
`2^20`, `2^30`, `2^40` and `-2^40`. The changed data are exact doubles,
so the exact result obeys the relation exactly, and a number that differs
from the predicted one by more than a relative `1e-7`, wherever the
predicted one is a normal double, is reported.

On the code before ADR-0501 the screen called 357 functions and
reported 80 of them. The defects among them are the subject of
ADR-0501. The others showed what a report can mean besides a defect:

- **A refusal that names its reason.** A variance of data at `2^531` is
  not a double, and an error that says so is the right answer.
- **A count.** The number of iterations of a fit is expected to change
  with the data.
- **A value that a search leaves.** Fitted hyperparameters of a
  Gaussian process agreed to a relative `1e-8` across units, which is the
  tolerance of the search and not a loss of digits.
- **An internal quantity in a result.** `fit_universal_kriging` exposes
  entries of a Cholesky factor that are zero to rounding; their ratio
  across units means nothing.
- **A result that cannot follow.** A discrete Fourier transform of data
  at `2^997` overflows in the sum, as it must.
- **An argument that is not a sample.** A function of generic algebraic
  objects, or one whose argument is an exponent, is not a statistic of a
  sample, and moving its argument by `2^20` asks a different question.

Nearly every report of the unit screen first appeared at `2^531` or
`2^-531`, and the cause was one expression: `sqrt(fsum(v * v ...))`, or a
variance formed in the same way, written where it is used. The square of
`2^531` is `2^1062`, beyond the largest double, and the square of `2^-531`
is a subnormal number that keeps a few bits. A search of the source for a
root of a sum on one line finds 196 such expressions in 122 modules.

## Decision

1. The screen is a tool of the repository, with tests of its own
   (`tests/test_assurance_metamorphic_screen.py`): they pin that it finds
   the degree of each number, flags a raw-moment variance and an
   unscaled sum of squares, passes the centred and scaled forms, and does
   not check a value where the predicted one is not a normal double.
2. A report is a lead. A function is recorded as a defect only after the
   expected value has been derived independently, and it is repaired with
   a failing test first, as every other defect of the programme.
3. `docs/research/metamorphic-screen-expected.txt` lists the functions
   that the screen reports on the present code, each with the reason: a
   named refusal, a count, a value left by a search, an argument that
   is not a sample, or one of the limits below. With `--expect` the
   tool exits with status one when the set of reported functions differs
   from the file, in either direction, or when a call does not return
   within its limit of 25 s. A change that makes a new function depend on
   the unit or the origin, or that repairs a listed one, shows up as a
   difference. A function named after `?` is not called: a fit that takes
   about as long as the limit would be abandoned on one machine and not
   on another, and an abandoned call keeps computing beside the calls
   that follow.
4. **A verdict depends on the function and its sample only.** The sample
   of a parameter is drawn from a generator seeded with the name of the
   parameter. A first form of the tool drew every sample from one
   generator, so that the sample of a function depended on what had been
   screened before it: a run over all packages and a run of each package
   disagreed about two functions.
5. **The range of inline sums of squares is declared, not repaired
   expression by expression.** A routine that forms a sum of squares of
   its data as given is exact in magnitude while the squares are normal
   doubles, that is for data between about `1.5e-154` and `1.3e154`.
   Outside that range it may raise, return `inf`, `nan` or zero, or lose
   digits. A routine that multiplies two such sums has a narrower range;
   the expected file names those that remain.
   `docs/architecture.md` says so. The routines of ADR-0479, ADR-0494,
   ADR-0499 and ADR-0501 scale their data first and work wherever the
   result is a double; they were chosen because their result is a ratio
   that has no unit, because they are building blocks of many others, or
   because the failure was silent. `core._dense.euclidean_norm` is the
   scaled norm for new code.
6. **An offset is not declared away.** Offsets occur at ordinary
   magnitudes; the unit limit of item 5 does not. Two sizes of loss are
   told apart. A routine that forms sums before it centres its data loses
   digits in proportion to the square of the offset over the spread, and
   has no digit left at an offset of `2^26` to `2^30`; that is a defect.
   A routine that centres on a mean that was rounded to a double loses
   them in proportion to the offset itself, about `1e-16` times the
   offset over the spread, which is `1e-5` at `2^40` and below the
   tolerance of the screen at `2^30`. Data that are stored at such an
   offset have lost as many digits themselves. This loss is accepted and
   listed; centring on a datum would remove it.

## Consequences

- On the repaired code the screen calls 357 functions and reports
  53; the expected file lists them:
  17 refusals that name the quantity,
  25 under the declared range of sums of squares, 1 with a narrower range,
  2 counts or values left by a search, 2 whose argument is not a sample,
  6 with a loss in proportion to the offset.
  Three fits are not called:
  `select_distribution`, `fit_deep_ensemble`, `fit_bayesian_gp`.
- The screen covers a function only if it can supply its required
  parameters: 357 of the 4068 public functions it found. A
  function that takes a model, a callable, a matrix with structure or a
  configuration object is not called. A function that passes was called
  on one sample of twelve values at twelve units and four offsets; it
  is not proved. With the samples of the first form of the tool three
  Gaussian-process fits were reported for fitted values that differed by
  a relative `2e-5` at an offset of `2^40`; with the present samples
  they are not, and `robust_location` was (ADR-0501, item 41). A
  verdict of the screen holds for its sample.
- The screen supplies a seed to every function that takes one, also when
  the seed has a default. Before it did, `fit_student_t_process`, whose
  default seed draws from the operating system, was reported in one run
  of the same code and passed in the next: of twelve unseeded fits of
  the same data one ended at another optimum of the likelihood. With
  the seed `permutation_test` is reported, at an offset of `2^40` only,
  and is listed: its p-value moves from `0.8971` to `0.9009` because
  relabelings within `16 eps max|x|` of the observed statistic count as
  ties, as the function states, and that band is `0.004` there.
- The relative tolerance of `1e-7` does not see a loss of fewer than nine
  digits.
- The screen of all packages takes about two minutes and is not part of
  the test suite. Its own tests are. The expected file was checked on Windows
  under Python 3.12 only; a value that is near the tolerance on one
  platform's mathematical library may fall on the other side on another.

### Not repaired

The functions listed in the expected file under the declared range raise
a bare `OverflowError` or "-inf + inf in fsum" outside it, where a named
refusal would serve the caller better, or lose digits below it. Two of
them return `nan` without an error: `complex_quotient` for values
multiplied by `2^531`, and `weibull_strength_summary`, in a standard
uncertainty, for strengths multiplied by `2^-531`. The functions are
`dot`, `dot_unchecked`, `sample_variance`, `extrapolation_report`,
`robust_algorithm_a`, `weibull_strength_summary`, `weighted_moments`,
`arma_mean_fit`, `fit_multivariate_normal_mle`, `fit_normal_mle`,
`isotonic_regression`, `normality_tests`, `fsum_product`,
`summarize_draws`, `bayesian_standard_uncertainty`, `bayesian_type_a`,
`average_standard_deviation`, `complex_quotient`, `type_a_evaluation`,
`type_a_vector_evaluation`, `estimate_mean`,
`median_heuristic_length_scale`, `silverman_bandwidth`, `mmd_squared`,
`mmd_test`.

Narrower than the declared range, with a failure at magnitudes of
`1e100` or `1e150`, because two sums of squares are multiplied:

- `straight_line_posterior`: from 2^500 'covariance must be finite'; a covariance of 0.0 at 2^-500.

These differ in proportion to the offset; the relative differences
are those at an offset of `2^40` unless the line says otherwise:

- `mean_residual_life`: the default thresholds are a grid from the smallest observation, which is rounded at the offset; the mean excess at each returned threshold is exact.
- `concordance_interval`: the coefficient by 1e-6.
- `dft`: a bin away from zero frequency by 1e-6 at 2^30 and by 1e-3 at 2^40: the offset times the rounding of the roots of unity.
- `rfft`: as dft.
- `shapiro_wilk_test`: the statistic by 4e-6.
- `permutation_test`: the p-value by 4e-3 (0.8971 and 0.9009): relabelings within 16 eps max|x| of the observed statistic count as ties, as the function states, and that band is 0.004 at 2^40.

Open defects, reproduced and not repaired by this record:

None.

## Verification

- `tests/test_assurance_metamorphic_screen.py`: 27 passed.
  The tests of `--expect` pin each kind of difference, that a name
  after `?` excuses that function only and is not called, that a
  sample does not depend on the order of first use, and that a function
  with a default seed is called with one.
- The screen of every package on the code before ADR-0501 and on the
  repaired code, with the same tool: 80 of 357 functions
  reported before, 53 of 357 after.
- `python tools/metamorphic_screen.py <every package> --expect
  docs/research/metamorphic-screen-expected.txt` exits with status zero
  on the repaired code.

Not verified here: that a function the screen cannot call is free of the
two faults.

## References

- ADR-0479, ADR-0494, ADR-0499, ADR-0500, ADR-0501.
- `docs/research/numerical-assurance-progress.md`.
