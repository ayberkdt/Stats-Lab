# ADR-0349: Distribution tail parity against stored high-precision references

- Status: Accepted (verification only; no public API and no library code
  changed)
- Date: 2026-12-04

## Context

The distribution families state tail-accurate formulas in their docstrings
(`sf` in the upper tail, `isf` that does not round `1 - q`, log-domain
densities), and R parity fixtures check classic datasets, but no test compared
the density, distribution, survival, logarithmic and inverse functions with an
independent high-precision value at points far in the tails, nor at a level
that underflows a double. Two questions were open: do the public functions keep
their digits at tail probabilities of 1e-300 and in the bulk, and is the
distinction between "mathematically zero" and "underflowed" kept.

No published method is implemented. The reference formulas are the classical
closed forms of each family (error function, regularized incomplete gamma and
beta functions, elementary functions, exact binomial and direct Poisson sums,
and the identity `I_x(a, b) = 1 - I_(1-x)(b, a)`), written out in the
generator from the parameter definitions in the `uncertis` docstrings. They
are classical and were not read from a source in this change (the DLMF keys
name the topic only; no equation number is cited), and the evaluation
functions are those of mpmath 1.3.0 (installed; its documentation was not
read). The log relative error is a classical error measure and was not
registered as an equation record (nothing in the library computes it).

## Decision

1. **A generator**, `tools/oracles/generate_distribution_tail_oracles.py`,
   run offline (`--output PATH` writes elsewhere than the fixture). It imports
   nothing from `uncertis` (asserted by a test that parses its imports). For
   nine families (normal, lognormal, gamma, beta, Student t, Weibull,
   exponential, binomial, Poisson), three regimes per continuous family (four
   for the exponential) and four per discrete family, it takes points at tail
   masses 1e-12, 1e-300, 1e-320 (subnormal band), 1e-400 and 1e-1000 on each
   side and at the median (found by a bisection and Newton iteration written
   there, each root verified to be bracketed by a relative perturbation of
   1e-30), and the levels 1e-300, 1e-12, 1e-6, 0.5, 1-1e-6, 1-1e-12 for the
   inverses. A point whose root is not a double is skipped; the search range
   covers `exp(-746)` to `exp(746)` for the positive and unit supports.
   Every value is evaluated at 60 and at 90 digits; a record is kept only if
   the two agree to 45 significant digits (the 90-digit value is compared with
   the stored 50-digit text). That is precision stability, not accuracy, so
   every continuous inverse record also stores the residual `|T(x) - p| / p` of
   its rounded root at 90 digits (at least 39 digits down), and the generator
   stops if it exceeds 1e-42 plus the effect of rounding the root. The `cdf`
   and `sf` records of the continuous families are also cross-checked by
   integrating the density over the smaller tail (agreement at least 5 digits;
   the other record kinds are not covered by this check). The binomial values
   are exact rational sums with `p` as its exact double. SciPy 1.14.1 values
   are stored beside the mpmath value as a second library opinion. Output is
   deterministic: a second run to a scratch path gave identical bytes.
2. **A data file**, `tests/data/distribution_tail_oracles.json`: a header with
   the library versions, precisions and conventions and 1943 records (family,
   parameters, SciPy keyword mapping, function, argument, 50-digit mpmath
   decimal string, SciPy value, digits used, agreement, residual for
   continuous inverses, id).
3. **A test**, `tests/test_distribution_tail_parity.py`, that evaluates every
   record with the `uncertis` function and requires a minimum log relative
   error (LRE, capped at 15.95; absolute error where the reference is zero or
   below the smallest normal double) per function group and region. The
   minimums (12, 10, 8 for plain values and inverses; 12, 10, 10 for
   logarithms, by bulk, tail, far) were written into the first version of the
   test before any comparison was run; the history cannot show it (one
   commit), so this is a statement, not evidence. Discrete inverses must match
   exactly. The shortfalls found are not tuned away: they are listed in
   `KNOWN_SHORTFALLS`, keyed by family, function, parameters and argument,
   with the LRE measured when they were found. The test fails if one of them
   meets its minimum (so the entry is removed), if its LRE falls by more than
   half a digit, or if it rises by more than half a digit while still below
   the minimum (a partial repair that returns a finite but wrong value).
   Further tests: ids unique, agreement at least 45 digits and the residual of
   every continuous inverse; every family covers the bulk and the far tail;
   the survival function is positive and `1 - cdf` is wrong where `sf` is right
   (and the converse for the lower tail); underflow versus exact zero;
   refusals of levels outside `[0, 1]`, NaN and infinite levels, NaN points and
   non-integer discrete arguments.
4. **A research note**, `docs/research/distribution-tail-parity.md`, with the
   conventions, the minimum and median LRE per family and function, every
   shortfall with its cause category, reproducers of the same defect in seven
   families not covered, the SciPy figures as context, and the limits of the
   check.
5. **No library change.** The shortfalls are reported as defects, not fixed
   here.

## Consequences

- The 103 shortfalls are one defect: the generic `log_cdf` and `log_sf` of the
  continuous mixin and of the discrete mixin (`stats/distributions/_base.py`) take
  the logarithm of a probability that has underflowed to zero (67 records:
  minus infinity where the exact value is an ordinary double, about -2302.6 at
  a tail mass of 1e-1000) or is subnormal (36 records at 1e-320: a finite
  value with LRE 4.8 to 9.0). The normal and Laplace laws (and, for `log_sf`,
  the Pareto, Rayleigh and generalized Pareto laws) override the methods; the
  other families of this check do not. A repair is a separate change that
  builds on this data; the test then lists which entries to delete.
- A refresh of the data file needs mpmath and SciPy, is explicit, and is
  reviewed through its diff; a normal test run needs neither.
- The grid is a probe (three or four regimes, one point per level), and
  only nine of the inventory's families are covered; the research note lists
  what is not.
- Stability: no new public name and no new module under `src/`, so nothing is
  registered in the stability tables.

## Verification evidence

Commands run in the worktree for this change (Python 3.12.1 unless stated).

- `python tools/oracles/generate_distribution_tail_oracles.py --output <scratch>`
  run twice: 1943 records (0 dropped by the 45-digit rule), quadrature
  cross-check at least 5 digits, a few minutes each; the two outputs are
  byte-identical and identical to the committed file (SHA-256 657713bf...).
- Review fix, recorded here: an earlier version of the iteration exited on an
  absolute test and left five inverse references with 36 to 37 correct digits
  (Weibull `ppf(1e-300)`, gamma `ppf(1e-300)`, `ppf(1e-12)`, `isf(1 - 1e-12)`,
  beta `ppf(1e-300)`); after the fix they changed at the 36th to 37th digit and
  the Weibull value equals `scale (-log1p(-p))^(1/shape)` to all 50 digits.
  The same review found a log-normal point at `x = 3.248478304353991e-91`
  skipped because the search range was too narrow; it is now kept.
- `python -m pytest tests/test_distribution_tail_parity.py -q -p no:cacheprovider`:
  9 passed in about 4 s. Under Python 3.11.15,
  `python -m unittest test_distribution_tail_parity`: 9 tests OK.
- Measured LRE (minimum / median): plain values 12.2 / 15.93 (bulk), 12.0 /
  15.95 (tail), 12.0 / 15.95 (far); logarithms 12.9 / 15.95, 13.4 / 15.95 and,
  because of the shortfalls, 0.0 / 15.95; inverses 13.8, 14.6 and 13.5 minimum,
  median 15.95. All 96 discrete inverses match exactly; all 240 records whose
  exact value underflows return 0 or a subnormal for the plain function.
- 103 records of 1943 fall short of their declared minimum, all `log_cdf` or
  `log_sf`: exponential 14, Weibull 14, gamma 14, lognormal 18, beta 8,
  Student t 16, binomial 4, Poisson 15. Minimal reproducers:
  `Exponential(1.0).log_sf(1000.0)` is `-inf` (exact -1000),
  `Poisson(1000.0).log_cdf(0)` is `-inf` while `log_pmf(0)` is `-1000.0`,
  `Binomial(1000, 0.999).log_cdf(0)` is `-inf` while `log_pmf(0)` is
  `-6907.755278982136`, `LogNormal(-5.0, 3.0).log_cdf(3.248478304353991e-91)`
  is `-inf` (exact -2302.585).
- Mutation checks, run once by patching and not kept: replacing `Gamma.sf` by
  `1 - cdf` and adding one to `Poisson.quantile` are flagged (29 gamma records
  and 24 Poisson records in the earlier, smaller data set; not repeated), and replacing
  `Exponential.log_sf` by `-rate * x * 1.001` is flagged (32 entries).
- SciPy 1.14.1 is below the same declared minimums on 155 of the 1943 records
  (against 103 for `uncertis`); the mapping of parameters is in the research
  note and none of this is a claim about SciPy.
- Not checked: the other families of the inventory, further regimes and
  points, and the density at points outside the support beyond the cases in
  the test (zero density, `-inf` logarithm, zero or one distribution function).
