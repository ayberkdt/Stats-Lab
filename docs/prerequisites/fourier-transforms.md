# Fourier Transform Prerequisite

A spectrum, a convolution, the autocovariance of a long chain and a sample of
a stationary field all reduce to one operation: the discrete Fourier
transform of a finite sequence. This guide covers
`uncertis.numerics.transforms`: the transform of a sequence of any length, its
inverse, the transform of a real signal, the three scale conventions, and the
plan that says which algorithm ran; then what is built on the transform:
convolution, correlation, circulant and Toeplitz operators and a covariance on
a ring (sections 8 to 11). The package is experimental.

Every snippet below was executed; the block after it is its exact output, and
`tests/test_prerequisite_guides.py` re-runs all of them. Snippets share one
Python namespace and run top to bottom. The printed values are integers,
names, or numbers rounded far above rounding error, so that the output does
not depend on the platform's sine and cosine.

Background: the convention is [EQ-NUM-FFT-001]; the algorithms are
[EQ-NUM-FFT-003] (mixed radices) and [EQ-NUM-FFT-005] (any length by a
convolution); sections 8 to 11 rest on [EQ-NUM-CONV-001], [EQ-NUM-CORR-001],
[EQ-NUM-CIRC-001] and [EQ-NUM-TOEP-001]; the sources and what was read of each are in
`docs/research/fourier-literature-review.md`.

## 1. The convention: which bin, which sign, which scale

`fft` returns `X_k = sum_n x_n exp(-2 pi i k n / N)`. Bin `k` is the
frequency of `k` cycles in the record, the exponent has a minus sign, and the
forward transform has no scale factor. A cosine of 5 cycles and amplitude 3 on
a mean of 1 therefore shows `N` at bin 0 and `3 N / 2` at bins 5 and `N - 5`.

```python
import math
from uncertis.numerics.transforms import fft, ifft

n = 60
x = [1.0 + 3.0 * math.cos(2 * math.pi * 5 * j / n) for j in range(n)]
spectrum = fft(x)
large = [k for k, value in enumerate(spectrum) if abs(value) > 1e-9]
print(large, [round(abs(spectrum[k]), 9) for k in large])

# The sign: exp(+2 pi i 5 n / N) lands in bin 5, not in bin N - 5.
angles = [2 * math.pi * 5 * j / n for j in range(n)]
turn = [complex(math.cos(a), math.sin(a)) for a in angles]
print([k for k, value in enumerate(fft(turn)) if abs(value) > 1e-9])
back = ifft(spectrum)
print(max(abs(a - b) for a, b in zip(back, x)) < 1e-12)
```

```text
[0, 5, 55] [60.0, 90.0, 90.0]
[5]
True
```

The length here is 60, not a power of two. Nothing was padded: the transform
is of the 60 samples given.

## 2. Any length, and the plan that says what ran

A fast transform splits a length into its factors [EQ-NUM-FFT-003]. A length
with a large prime factor has nothing to split, and is computed as a
convolution with a chirp instead [EQ-NUM-FFT-005]; both cost `O(N log N)`.
`plan_fft` makes the choice once and reports it.

```python
from uncertis.numerics.transforms import plan_fft

for length in (1000, 1024, 1025, 997):
    plan = plan_fft(length)
    print(length, plan.method, plan.radices, plan.convolution_length)
```

```text
1000 mixed_radix (4, 2, 5, 5, 5) None
1024 mixed_radix (4, 4, 4, 4, 4) None
1025 mixed_radix (5, 5, 41) None
997 bluestein () 2048
```

1000 and 1024 are products of small factors; `1025 = 5 * 5 * 41` still is.
997 is prime, so the plan pads a *convolution* to a convenient length of at
least `2 * 997 - 1` — the transform is still the one of length 997. A plan can
be kept and run on many signals of its length; the function-style calls keep a
small bounded cache of plans for you.

A method can be forced, and is then honoured or refused, never replaced:

```python
print(plan_fft(997, method="mixed_radix").radices)
try:
    plan_fft(1000, method="radix2")
except ValueError as error:
    print(error)
```

```text
(997,)
the radix-2 transform needs a power-of-two length
```

## 3. Do not trust a round trip: compare with the direct sum

`ifft(fft(x))` returns `x` for a transform with the wrong sign, and Parseval's
identity holds for a transform whose bins are permuted. Neither shows that a
coefficient is right. `method="direct"` evaluates the defining sum term by
term [EQ-NUM-FFT-008]; it costs `N^2` operations and is the reference to
compare with.

```python
import random

rng = random.Random(7)
signal = [complex(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(211)]
fast = fft(signal)
direct = fft(signal, method="direct")
print(plan_fft(211).method, max(abs(a - b) for a, b in zip(fast, direct)) < 1e-12)

# A deliberately wrong "transform" that a round trip cannot tell apart:
conjugated = [value.conjugate() for value in fft([v.conjugate() for v in signal])]
print(max(abs(a - b) for a, b in zip(conjugated, direct)) < 1e-12)
```

```text
bluestein True
False
```

The second line is `False`: conjugating twice gives the transform with the
opposite sign, which has the same magnitudes at mirrored bins and survives
every energy check.

## 4. Real signals: half a spectrum, and a length that must be given

A real signal has `X_(N-k) = conj X_k`, so `rfft` returns only bins
`0 .. N // 2`. For an even length it does so with one complex transform of
half the length [EQ-NUM-FFT-006]. The inverse cannot know the length from the
bins: five bins belong to a signal of 8 or of 9 samples.

```python
from uncertis.numerics.transforms import irfft, plan_rfft, rfft

real = [float(j % 5) for j in range(8)]
half = rfft(real)
print(len(half), half[0], half[-1].imag)
print(tuple(round(v, 9) + 0.0 for v in irfft(half, 8)))
print(len(irfft(half, 9)), plan_rfft(8).complex_length, plan_rfft(9).complex_length)
try:
    irfft([complex(1.0, 0.5), 0j, 0j, 0j, 0j], 8)
except ValueError as error:
    print(error)
```

```text
5 (13+0j) 0.0
(0.0, 1.0, 2.0, 3.0, 4.0, 0.0, 1.0, 2.0)
9 4 9
bin 0 of the spectrum of a real signal must be real
```

A real signal cannot have an imaginary mean, so the last call is refused
rather than answered by dropping the imaginary part.

## 5. Three scale conventions

`norm` moves the factor `1 / N`: `"backward"` (default) puts it on the inverse,
`"forward"` on the forward transform, `"ortho"` puts `1 / sqrt(N)` on both. A
forward call and the inverse that undoes it must name the same one.

```python
samples = [0.5, -0.25, 3.0, 1.0]
print(fft(samples)[0], fft(samples, norm="forward")[0], fft(samples, norm="ortho")[0])
mismatched = ifft(fft(samples, norm="ortho"))
print([value.real for value in mismatched])
```

```text
(4.25+0j) (1.0625+0j) (2.125+0j)
[0.25, -0.125, 1.5, 0.5]
```

The mismatched pair returns `x / sqrt(N)`: here every sample halved.

## 6. Numbers at the end of the range

A coefficient that does not fit in a binary64 number raises `OverflowError`;
`inf` and `nan` are never returned for finite input. A result that does fit is
returned even when a partial sum on the way would not [EQ-NUM-FFT-007].

```python
import sys

largest = sys.float_info.max
print(ifft([largest, largest])[0] == largest)
try:
    fft([1e308, 1e308, 1e308, 1e308])
except OverflowError as error:
    print(error)
print(fft([5e-324] * 4)[0] == 4 * 5e-324)
```

```text
True
a value of the transform exceeds the largest binary64 number
True
```

## 7. Plans, repeats and the cache

`repeats` tells a plan how many transforms it will run, so that the one-off
cost of a kernel is spread. The cache behind `fft`, `ifft`, `rfft` and `irfft`
is bounded in the number of plans and in the size of their tables.

```python
from uncertis.numerics.transforms import clear_plan_cache, plan_cache_info

clear_plan_cache()
for length in range(2, 40):
    fft([1.0] * length)
info = plan_cache_info()
print(info.plans, info.max_plans, info.table_entries <= info.max_table_entries)
plan = plan_fft(360, repeats=1000)
print(plan.method, plan.radices, plan.backend)
```

```text
16 16 True
mixed_radix (4, 2, 3, 3, 5) python
```

With NumPy installed, `backend="numpy"` hands the transform to `numpy.fft`
and returns tuples as usual; without it the same call raises `ImportError`
naming the optional extra. The default backend needs only the standard
library.

## 8. Convolution: one sum, three routes, and a plan that names the route

`convolve(a, b)` returns `c_k = sum_j a_j b_(k-j)` [EQ-NUM-CONV-001], the
coefficients of the product of two polynomials. `mode` keeps all of it
(`"full"`), the part aligned with `a` (`"same"`), or the part in which the
shorter sequence lies wholly inside the longer one (`"valid"`).

```python
from uncertis.numerics.transforms import convolve, plan_convolution

a = [1.0, 2.0, 3.0, 4.0]
difference = [1.0, 0.0, -1.0]
print(convolve(a, difference))
print(convolve(a, difference, mode="same"), convolve(a, difference, mode="valid"))
```

```text
(1.0, 2.0, 2.0, 2.0, -3.0, -4.0)
(2.0, 2.0, 2.0, -3.0) (2.0, 2.0)
```

The same numbers can be computed as the sum itself, by one transform of a
padded length [EQ-NUM-CONV-002], or in blocks when one sequence is much
shorter than the other [EQ-NUM-CONV-003]. The result does not say which ran,
so the plan does, before anything is computed:

```python
for first, second in ((16, 16), (4096, 4096), (100000, 64)):
    plan = plan_convolution(first, second)
    print(first, second, plan.method, plan.transform_length, plan.block)
print(plan_convolution(600, 600, method="fft").transform_length)
```

```text
16 16 direct None None
4096 4096 fft 8192 None
100000 64 overlap_add 512 449
1280
```

A product of 600 by 600 samples needs a circular length of at least 1199;
the plan takes 1280, not the next power of two. The routes do not promise
the same thing
[EQ-NUM-CONV-004]. The sum bounds the error of an output by the rounding of
that output's own terms. A transform spreads an error of the order of the
unit roundoff times the two norms over every output, so it does not resolve
an output far below that level and does not return integers for integer
input. `method="direct"` asks for the first promise:

```python
cancelling = [1e16, 1.0, -1e16, 1.0]
ones = [1.0, 1.0, 1.0, 1.0]
print(convolve(cancelling, ones, method="direct")[2:4])
```

```text
(1.0, 2.0)
```

Outputs 2 and 3 are `1e16 + 1 - 1e16` and that plus one. A running sum
returns `0.0` and `1.0` for them.

## 9. Correlation: where the lag goes

`cross_correlation(x, y)` returns `r_xy[k] = sum_n x[n + k] conj(y[n])`
[EQ-NUM-CORR-001]: the lag is on the first record. When `x` is `y` delayed
by three samples, the peak is at lag `+3`. A result is a bare sequence, so
read the lag of an item from `correlation_lags` instead of counting.

```python
from uncertis.numerics.transforms import (
    autocorrelation,
    autocovariance,
    correlation_lags,
    cross_correlation,
)

pulse = [0.0, 1.0, 3.0, -2.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0]
delayed = [0.0, 0.0, 0.0] + pulse[:-3]
values = cross_correlation(delayed, pulse)
lags = correlation_lags(len(delayed), len(pulse))
peak = max(range(len(values)), key=lambda item: values[item])
print(lags[0], lags[-1], lags[peak], values[peak])
exchanged = cross_correlation(pulse, delayed)
print(lags[max(range(len(exchanged)), key=lambda item: exchanged[item])])
```

```text
-9 9 3 14.25
-3
```

The covariances remove the sample means first, and `normalization` chooses
the divisor [EQ-NUM-CORR-002]; the default of `autocovariance` is the usual
sample autocovariance, divided by `n`.

```python
record = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
print(autocovariance(record, max_lag=1))
print(autocovariance(record, max_lag=1, normalization="coefficient"))
```

```text
(4.0, 1.625)
(1.0, 0.40625)
```

An autocorrelation by a transform is the inverse transform of the squared
moduli, and the transform must be longer than the record
[EQ-NUM-CORR-003]. With the record's own length it returns the circular
sequence, in which the end of the record meets its beginning:

```python
ramp = [1.0, 2.0, 3.0, 4.0]
by_hand = ifft([abs(value) ** 2 for value in fft(ramp)])
print(round(by_hand[1].real, 9), autocorrelation(ramp, max_lag=1)[1])
```

```text
24.0 20.0
```

`24` is `1*2 + 2*3 + 3*4 + 4*1`; the lagged sum of the record is `20`.

## 10. Circulant and Toeplitz matrices: what a transform diagonalises

A circulant matrix `C_ij = c_((i-j) mod n)` is diagonal in the Fourier
basis, whatever its first column: its eigenvalues are the transform of that
column [EQ-NUM-CIRC-001]. A product, a solve and a determinant therefore
cost transforms.

```python
from uncertis.numerics.transforms import CirculantOperator

ring = CirculantOperator([4.0, 1.0, 0.0, 1.0])
print([round(value.real, 9) for value in ring.eigenvalues()])
product = ring.matvec([1.0, 2.0, 3.0, 4.0])
print(product, [round(value, 9) for value in ring.solve(product)])
```

```text
[6.0, 4.0, 2.0, 4.0]
(10.0, 12.0, 18.0, 20.0) [1.0, 2.0, 3.0, 4.0]
```

A Toeplitz matrix `T_ij = t_(i-j)` is constant along its diagonals but does
not wrap around, and no transform diagonalises it. What a transform gives
is the product, by embedding the matrix in a longer circular convolution
[EQ-NUM-TOEP-001]. A solve is then an iteration, and what it costs is the
number of products it needs. That number is not a property of the fast
product: read it from the solver.

```python
from uncertis.numerics.linalg import conjugate_gradient
from uncertis.numerics.transforms import ToeplitzOperator, chan_circulant

order = 256
column = [2.0] + [(1.0 + lag) ** -1.5 for lag in range(1, order)]
toeplitz = ToeplitzOperator(column)
rhs = [1.0] * order
plain = conjugate_gradient(toeplitz, rhs, tolerance=1e-10)
helped = conjugate_gradient(
    toeplitz,
    rhs,
    tolerance=1e-10,
    preconditioner=chan_circulant(toeplitz).inverse(),
)
print(plain.converged, helped.converged, helped.iterations < plain.iterations)
gap = max(abs(p - q) for p, q in zip(plain.solution, helped.solution))
print(gap < 1e-8, hasattr(toeplitz, "eigenvalues"))
```

```text
True True True
True False
```

`chan_circulant` returns the circulant matrix nearest to the Toeplitz one in
the Frobenius norm, and `strang_circulant` the one that copies its central
diagonals [EQ-NUM-TOEP-002]. Each is an approximation, and its inverse is a
preconditioner, not a solve. Neither is guaranteed to help, and one of them
can fail outright on a matrix that is positive definite:

```python
from uncertis.numerics.transforms import strang_circulant

second_difference = ToeplitzOperator([2.0, -1.0] + [0.0] * 6)
strang = strang_circulant(second_difference)
chan = chan_circulant(second_difference)
print(strang.eigenvalues()[0], round(min(v.real for v in chan.eigenvalues()), 9))
try:
    strang.inverse()
except ValueError:
    print("refused: the circulant matrix is singular")
```

```text
0j 0.25
refused: the circulant matrix is singular
```

## 11. A covariance on a ring

A stationary process on `n` equally spaced points of a ring has a symmetric
circulant covariance. `CirculantCovariance` is its factor: whitening,
sampling, the quadratic form and the log-determinant, each by two
transforms, with no iteration and no estimator [EQ-NUM-CIRC-002].

```python
from uncertis.numerics.transforms import CirculantCovariance

covariance = CirculantCovariance([4.0, 1.0, 0.0, 1.0])
print(round(math.exp(covariance.log_det()), 6))
print(round(covariance.quadratic_form([1.0, 0.0, 0.0, 0.0]) * 24, 9))
noise = [1.0, -1.0, 0.5, 2.0]
draw = covariance.unwhiten(noise)
print([round(value, 9) for value in covariance.whiten(draw)])
try:
    CirculantCovariance([1.0, 1.0, 1.0, 1.0])
except ValueError:
    print("refused: not positive definite")
```

```text
192.0
7.0
[1.0, -1.0, 0.5, 2.0]
refused: not positive definite
```

The determinant is the product of the eigenvalues `6 * 4 * 2 * 4`, and the
quadratic form of the first unit vector is the first entry of the inverse,
`7 / 24`. A matrix that is not positive definite to working precision is
refused; nothing is added to its diagonal. The covariance of a process on an
interval is Toeplitz, not circulant: treating it as circulant is an
approximation that this class does not make for you.

## Choosing a call

| Situation | Call |
|---|---|
| One transform of some sequence | `fft(x)`, `ifft(X)` |
| A real signal | `rfft(x)`, `irfft(X, n)` |
| Many transforms of one length | `plan_fft(n, repeats=...)`, then `plan.fft(x)` |
| A reference value to compare with | `fft(x, method="direct")` |
| A convolution, a moving sum, a polynomial product | `convolve(a, b, mode=...)`; `plan_convolution` for the route |
| Small outputs that must be accurate relative to themselves | `convolve(a, b, method="direct")` |
| Lagged products of one or two records | `autocovariance`, `cross_correlation`, with `correlation_lags` |
| A stationary covariance on a ring | `CirculantCovariance(first_column)` |
| Products with a Toeplitz matrix, and a solve | `ToeplitzOperator`, then `conjugate_gradient`, with `chan_circulant(...).inverse()` as a preconditioner to try |
| Spectral densities, windows, coherence | `uncertis.measurement.signal` |
| Irregularly sampled data | not this transform; `measurement.lomb_scargle` |

## Common pitfalls

- A round trip and Parseval's identity do not verify a transform (section 3).
- `norm` must match between a forward call and its inverse (section 5).
- `irfft` needs the signal length; `2 (m - 1)` is a guess, not a fact
  (section 4).
- Zero padding a signal changes its length and so interpolates its spectrum;
  it does not add information, and it is never done implicitly here.
- `rfft` saves about half of the work only for even lengths.
- `method="direct"` is the reference, not the method for long signals.
- The transform assumes uniform sampling. Bin `k` is `k` cycles per record;
  the frequency in hertz needs the sampling rate, which this package does not
  know.
- The work model that chooses between kernels is a model of cost, not a
  measurement: `plan.work` is not a time.
- A convolution by transforms does not resolve an output far below the
  unit roundoff times the two norms, and does not return integers for
  integer input (section 8).
- The lag of `cross_correlation(x, y)` is on `x`; exchanging the records
  reverses the lag axis (section 9).
- `ifft(abs(fft(x))**2)` of the record's own length is the circular
  autocorrelation, not the lagged sums of the record (section 9).
- The transform of the first column is the spectrum of a circulant matrix
  only. A Toeplitz matrix has products by transforms, not eigenvalues
  (section 10).
- A fast product does not make a solve fast: count the iterations. A
  circulant preconditioner can fail to exist (section 10).
- `CirculantCovariance` adds nothing to the diagonal of a matrix that is not
  positive definite; it refuses it (section 11).
