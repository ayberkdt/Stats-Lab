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
beta functions, elementary functions, exact binomial and direct Poisson sums),
written out in the generator from the parameter definitions in the `probstat`
docstrings; they were not read from a source in this change, and the
evaluation functions are those of mpmath 1.3.0 (installed; its documentation
was not read). The log relative error is a classical error measure and was not
registered as an equation record (nothing in the library computes it).

## Decision

1. **A generator**, `tools/oracles/generate_distribution_tail_oracles.py`,
   run offline. It imports nothing from `probstat` (asserted by a test that
   parses its imports). For nine families (normal, lognormal, gamma, beta,
   Student t, Weibull, exponential, binomial, Poisson), three regimes per
   continuous family and four per discrete family, it takes points at tail
   masses 1e-300, 1e-12 and 1e-1000 on each side and at the median (found by
   a bisection and Newton iteration written there, each root verified to be
   bracketed by a relative perturbation of 1e-30), and the levels 1e-300,
   1e-12, 1e-6, 0.5, 1-1e-6, 1-1e-12 for the inverses. Every value is
   evaluated at 60 and at 90 digits; a record is kept only if the two agree
   to 45 significant digits (the 90-digit value is compared with the stored
   50-digit text, so the rounding is tested too). The cumulative functions of
   the continuous families are also cross-checked by integrating the density
   over the smaller tail (agreement at least 5 digits for every point). The
   binomial values are exact rational sums with `p` as its exact double.
   SciPy 1.14.1 values are stored beside the mpmath value as a second library
   opinion. Output is deterministic (regenerating gives the same bytes).
2. **A data file**, `tests/data/distribution_tail_oracles.json`: a header with
   the library versions, precisions and conventions and 1385 records (family,
   parameters, SciPy keyword mapping, function, argument, 50-digit mpmath
   decimal string, SciPy value, digits used, agreement, id).
3. **A test**, `tests/test_distribution_tail_parity.py`, that evaluates every
   record with the `probstat` function and requires a minimum log relative
   error (LRE, capped at 15.95; absolute error where the reference is zero or
   below the smallest normal double) per function group and region. The
   minimums (12, 10, 8 for plain values and inverses; 12, 10, 10 for
   logarithms, by bulk, tail, far) were written into the test before the
   first comparison. Discrete inverses must match exactly. The shortfalls found
   are not tuned away: they are listed in `KNOWN_SHORTFALLS` with the family,
   function and measured LRE, and the test fails if one of them starts to
   meet its minimum (so the entry is removed) or gets worse by more than half
   a digit. Further tests: ids unique and agreement at least 45 digits;
   every family covers the bulk and the far tail; the survival function is
   positive and `1 - cdf` is wrong where `sf` is right (and the converse for
   the lower tail); underflow versus exact zero; refusals of levels outside
   `[0, 1]`, NaN and infinite levels, NaN points and non-integer discrete
   arguments.
4. **A research note**, `docs/research/distribution-tail-parity.md`, with the
   conventions, the minimum and median LRE per family and function, every
   shortfall with its cause category, the SciPy figures as context, and the
   limits of the check.
5. **No library change.** The shortfalls are reported as defects, not fixed
   here.

## Consequences

- The 29 shortfalls are one defect: the generic `log_cdf` and `log_sf` of the
  continuous mixin and of the discrete mixin (`distributions/_base.py`) take
  the logarithm of a probability that has underflowed to zero and return
  minus infinity where the exact value is an ordinary double (about -2302.6
  at a tail mass of 1e-1000). The normal and Laplace laws (and, for `log_sf`,
  the Pareto, Rayleigh and generalized Pareto laws) override the methods; the
  other families of this check do not. A repair is a separate change; the
  test then lists which entries to delete.
- A refresh of the data file needs mpmath and SciPy, is explicit, and is
  reviewed through its diff; a normal test run needs neither.
- The grid is a probe (three or four regimes, one point per level), and
  only nine of the inventory's families are covered; the research note lists
  what is not.
- Stability: no new public name and no new module under `src/`, so nothing is
  registered in the stability tables.

## Verification evidence

Commands run in the worktree for this change (Python 3.12.1 unless stated).

- `python tools/oracles/generate_distribution_tail_oracles.py`: wrote 1385
  records (0 dropped by the 45-digit rule), quadrature cross-check at least 5
  digits; about 2 minutes; run twice, SHA-256 of the data file identical
  (84581d1b...).
- `python -m pytest tests/test_distribution_tail_parity.py -q -p no:cacheprovider`:
  9 passed in about 3 s. Under Python 3.11.15,
  `python -m unittest test_distribution_tail_parity`: 9 tests OK.
- Measured LRE (minimum / median): plain values 12.2 / 15.93 (bulk), 12.0 /
  15.95 (tail), 12.0 / 15.95 (far); logarithms 12.9 / 15.95, 13.4 / 15.95 and,
  because of the shortfalls, 0.0 / 15.95; inverses 13.8, 14.6 and 13.5 minimum,
  median 15.95. All 96 discrete inverses match exactly; all 78 records whose
  exact value underflows return 0 or a subnormal for the plain function.
- 29 records of 1385 fall short of their declared minimum, all `log_cdf` or
  `log_sf` returning `-inf`: exponential `log_sf` 3, Weibull 4, gamma 4,
  lognormal 5, beta 2, Student t 4, binomial `log_cdf` 2, Poisson 5. Minimal
  reproducers: `Exponential(1.0).log_sf(1000.0)` is `-inf` (exact -1000),
  `Poisson(1000.0).log_cdf(0)` is `-inf` while `log_pmf(0)` is `-1000.0`,
  `Binomial(1000, 0.999).log_cdf(0)` is `-inf` while `log_pmf(0)` is
  `-6907.755278982136`.
- Mutation checks, run once by patching and not kept: replacing `Gamma.sf` by
  `1 - cdf` makes 29 gamma records fall short, and adding one to
  `Poisson.quantile` makes 24 records fail.
- SciPy 1.14.1 is below the same declared minimums on 103 of the 1385 records
  (against 29 for `probstat`); the mapping of parameters is in the research
  note and none of this is a claim about SciPy.
- Not checked: the other families of the inventory, further regimes and
  points, and the density at points outside the support beyond the cases in
  the test (zero density, `-inf` logarithm, zero or one distribution function).
