# Fourier Transform Prerequisite

A spectrum, a convolution, the autocovariance of a long chain and a sample of
a stationary field all reduce to one operation: the discrete Fourier
transform of a finite sequence. This guide covers
`uncertis.numerics.transforms`: the transform of a sequence of any length, its
inverse, the transform of a real signal, the three scale conventions, and the
plan that says which algorithm ran. The package is experimental.

Every snippet below was executed; the block after it is its exact output, and
`tests/test_prerequisite_guides.py` re-runs all of them. Snippets share one
Python namespace and run top to bottom. The printed values are integers,
names, or numbers rounded far above rounding error, so that the output does
not depend on the platform's sine and cosine.

Background: the convention is [EQ-NUM-FFT-001]; the algorithms are
[EQ-NUM-FFT-003] (mixed radices) and [EQ-NUM-FFT-005] (any length by a
convolution); the sources and what was read of each are in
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

## Choosing a call

| Situation | Call |
|---|---|
| One transform of some sequence | `fft(x)`, `ifft(X)` |
| A real signal | `rfft(x)`, `irfft(X, n)` |
| Many transforms of one length | `plan_fft(n, repeats=...)`, then `plan.fft(x)` |
| A reference value to compare with | `fft(x, method="direct")` |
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
