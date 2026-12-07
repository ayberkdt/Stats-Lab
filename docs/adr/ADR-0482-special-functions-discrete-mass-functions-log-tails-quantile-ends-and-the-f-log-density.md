# ADR-0482: Special functions, discrete mass functions, logarithmic tails, quantile ends and the F log-density

- Status: Accepted
- Date: 2026-12-07

## Context

Probes of the distribution kernels at the ends of their ranges (very small
or very large shapes and counts, probabilities near zero or one, arguments
next to the end of the support) found the defects below. Each was reproduced
on the code before this record against a reference computed in 50 to 120
digit arithmetic (`mpmath`) or against an exact closed form, and each has a
test that fails on the previous code. Severity: P1 is a wrong value returned
without a flag, P2 a loss of accuracy or a failure that is reported, P3 a
minor matter.

1. **`regularized_gamma_q` at a small shape (P1).** For `a <= 0.05` and
   `x < a + 1` the upper function was formed as `1 - P(a, x)`. There `P` is
   within `O(a)` of one, so the difference keeps fewer digits the smaller
   `a` is. On 77 points (eleven shapes from `1e-300` to `0.3`, seven
   arguments from `1e-200` to `1.04`) the worst relative error against
   `mpmath` was `1.99e5`. `Q(1e-300, 0.5)` returned `0.0` (the value is
   `5.6e-301`), `Q(1e-20, 0.5)` returned `2.2e-16` (the value is `5.6e-21`),
   and `Q(1e-12, 0.5)` was `2.0e-4` off in relative terms. On 400 seeded
   random pairs the worst relative error of `Q` was `4.0e-4`.
   `Gamma(1e-300, 1).log_sf(1e-5)` returned `-inf`; the value is
   `-688.38349`.
2. **`regularized_beta_pair`, the small member of the pair (P1).** The pair
   `(I_x(a, b), 1 - I_x(a, b))` is meant to return each member from its own
   side. When the symmetry branch gave a member as `1 - reflected` with
   `reflected` close to one, the member lost `log10(1/value)` digits, and
   all of them for a shape near zero. On 2,838 values from seeded random
   pairs (shapes `1e-10` to `3e3`, points from `1e-14` to `1 - 1e-14`) the
   worst relative error was `5.1e-7` and 208 values were off by more than
   `1e-12`. Named cases: `I_x(5, 1e-10)` at `x = 1 - 2e-11` was
   `2.2551954748e-9` for `2.2551955484e-9` (`3.3e-8`), and
   `I_x(6.03, 9.5e-10)` at `x = 0.9073` was off by `1.1e-6`. The
   distribution functions of `Beta` and `FisherF` inherit this.
3. **`regularized_beta_pair` with both shapes large (P2).** Near the centre
   the continued fraction reaches its iteration cap and raised
   `ArithmeticError`: `Beta(1e10, 1e10).cdf(0.5)`,
   `Beta(1e12, 1e12).cdf(0.5)`, `Beta(1e11, 5e10).cdf(2/3)`,
   `FisherF(1e11, 1e11).cdf(1.0)`, `Binomial(10**11, 0.5).cdf(5 * 10**10)`
   and `NegativeBinomial(10**12, 0.5).cdf(10**12)`. Shapes whose sum
   overflows raised `ValueError` with the messages `-inf + inf in fsum`
   (shapes of `1e308`) or `x must be finite` (shapes of `1.5e308`), which
   name nothing of the cause (P3).
4. **Discrete log mass at large counts (P1).** `Poisson.log_pmf`,
   `Binomial.log_pmf`, `NegativeBinomial.log_pmf` and
   `Hypergeometric.log_pmf` subtract `lgamma` values of the size of the
   count, so the absolute error grows with it. At `k = lambda` the Poisson
   error is `6.8e-10` at `1e6`, `4.7e-7` at `1e9`, `3.8e-3` at `1e12` and
   `1.8` at `1e15`; the binomial with `n = 1e15`, `p = 0.5` at `k = n/2` is
   `4.2` off; `NegativeBinomial(1e12, 0.001)` at `k = 9.99e14` is `1.9` off;
   the hypergeometric with population `1e12`, `1e6` successes and `1e6`
   draws at `k = 0` is `7.8e-3` off.
5. **Survival and distribution functions built on them (P1).**
   `NegativeBinomial.sf` passed `1 - p` to the incomplete beta function: at
   `p = 1e-12` the relative error is `2.2e-5` for one success, `4.4e-6` for
   three and `3.4e-7` for five. `Hypergeometric.cdf` sums the masses of item
   4: relative error `5.1e-6` for population `1e9` and `2.2e-3` for `1e12`.
6. **Log tails of `GeneralizedExtremeValue`, `TruncatedNormal` and `Mixture`
   (P1).** Where the probability underflows, `log_sf` and `log_cdf` returned
   `-inf` although the logarithm is an ordinary double:
   `GeneralizedExtremeValue(0, 1, 0.2).log_sf(1e100)` (the value is
   `-1143.2454`), `GeneralizedExtremeValue(0, 1, 0).log_cdf(-11.5)`
   (`-98715.771`), `TruncatedNormal(0, 1, 30, None).log_sf(60)`
   (`-1350.6923`) and a two-component normal mixture with a weight of
   `1e-300` at `log_sf(40)` (`-804.60844`).
7. **`Truncated` on a narrow window far in the tail (P1).** The retained
   mass and the conditional probabilities were differences of nearly equal
   base tails. For the standard normal truncated to `[37, 38]`,
   `sf(37.999999)` had relative error `7.1e-5` and `sf(37.9)` `1.9e-10`; for
   `[10, 12]`, `cdf(10.000002)` `2.05e-11`.
8. **`Pareto` just above the scale (P2).** `log(x / x_m)` rounds the
   quotient to a number near one and loses the logarithm. With `alpha = 2`
   the relative error of `cdf` is `6.0e-4` at `3.7 (1 + 1e-13)`, `5.4e-10`
   at `3.7 (1 + 1e-7)` and `4.3e-7` at `1000 (1 + 1e-10)`.
9. **Quantiles at the ends of the double grid (P1).** The inverse of a
   distribution function on doubles is the smallest `x` with `F(x) >= p`.
   Near an end one step of `x` changes `F` by a finite amount and a solver
   on a smooth coordinate stopped on the wrong double.
   `Beta(5, 0.001).quantile(p)` for `p` of `0.1`, `0.9` and `0.99` returned
   `0.9999999999999998`, where `F` is `0.0334`, below `p`.
   `Beta(0.001, 5).quantile(0.3)` returned `0.0`, where `F` is zero.
   `Beta(0.5, 0.5).isf(1e-300)` returned `0.9999999999999998`, where the
   survival function is far above `1e-300`. `FisherF(1e6, 0.5).isf(1e-300)`
   returned `1.7976931348619675e302`, where the survival function is above
   `1e-300`, although no finite double reaches the target.
   `FisherF(0.5, 1e6).quantile(1e-100)` returned `4.940666e-318`, although
   the smallest subnormal `5e-324` already satisfies `F >= p`.
10. **`FisherF.log_pdf` at very small and very large arguments (P1).** On a
    grid of 351 points (13 pairs of degrees of freedom between `0.01` and
    `1e12`, 27 arguments from `5e-324` to `1.7e308`) 32 values were wrong:
    11 raised `ValueError`, 12 were `-inf` for finite values (`(2, 3)` at
    `1.7e308` should be `-1773.3`), and 9 were finite but wrong, by up to
    `0.405` relative to `max(1, |value|)` (`(2, 3)` at `5e-324` returned
    `0.405` for a value of `-3.9e-62`). Once item 9 is applied the quantile
    at the lower end is `5e-324`, so the density has to be repaired with it.

## Decision

1. **Upper incomplete gamma for a small shape.** For `a <= 0.05` and
   `x < a + 1`, `Q` is formed without a subtraction from one. With
   `L = expm1(a log x)`, `H = expm1(-lgamma(1 + a))` and `B = L + H + L H`
   one has `x^a / Gamma(a + 1) = 1 + B`, and with
   `J = -a sum_(n>=1) (-x)^n / ((a + n) n!)` the series gives
   `P = (1 + B)(1 - J)`, so `Q = (1 + B) J - B`. `L`, `H` and `J` are all of
   order `a`, so the result keeps its relative accuracy down to
   `a = 1e-300`; at most a few digits cancel for `x < 2`. `lgamma(1 + a)` is
   the series `-gamma_E a + sum_(k>=2) zeta(k) (-a)^k / k` through `k = 21`,
   because `math.lgamma(1 + a)` rounds `1 + a`. Above the shape of `0.05`
   the subtraction is adequate (on the 77-point table the previous code had
   a relative error of at most `1.2e-14` at the shapes `0.049` and `0.051`),
   and the old branches are kept.
2. **Small member of the beta pair.** The symmetry branch returns
   `1 - reflected` only for `reflected <= 0.99`. Above that the value is
   below `0.01`, and it is formed from the direct continued fraction past
   its branch point. For `b <= 0.1` and `(1 - x)(a + 1) <= 0.1` that
   fraction needs `O(1/sqrt(1 - x))` iterations, so the power series in
   `y = 1 - x` is used: `I_(1-y)(a, b) = -B - (1 + B) b T` with
   `B = expm1(b log y + log(Gamma(a + b) / Gamma(a)) - lgamma(1 + b))` and
   `T = sum_(n>=1) (1 - a)_n y^n / (n! (b + n))`. The log-gamma difference
   is formed by lifting `a` to 15 by the recurrence and summing the Stirling
   terms one by one, because a difference of two rounded values keeps only
   `1e-18/b` of its digits. The switch value `0.99` means that the
   subtraction is kept where it gives up at most two digits. One term of the
   large-shape series (`n = 1` when the small shape is below one) is formed
   from the shape itself, not from `shape - 2`.
3. **Large shapes.** If the selected expansion raises `ArithmeticError` and
   both shapes are at least eight, the smaller tail of the density is
   integrated outward from `x`: in units of
   `sigma = sqrt(m (1 - m) / (a + b))`, `m = a / (a + b)`, up to the point
   where the integrand has fallen by `1e-40` (at most `40 sigma`, clipped at
   the support), by 20-point Gauss-Legendre panels. The panel count doubles,
   at most six times, until two values agree to
   `max(1e-14, 64 sqrt(a + b) eps max(1, |z|))`, which is the conditioning
   of `I_x` with respect to a relative change of `x` (`z` the standardized
   distance from the mean). The distance of `x` from the mean is formed in
   exact rational arithmetic. The exponent `a log(t/m) + b log((1-t)/(1-m))`
   is written as `a [log(1+u) - u] + b [log(1+v) - v]` so that nothing
   cancels near the mean. Values the expansions return are not changed by
   the fallback. If the quadrature does not settle, `ArithmeticError` is
   raised as before. A shape below eight keeps the old refusal. A sum
   `a + b` that overflows raises `ValueError` with a message that says so.
4. **Count kernels in saddle-point form.** Every factorial is written
   through `log n! = (n + 1/2) log n - n + log sqrt(2 pi) + delta(n)` and
   the large logarithms combine into the deviance
   `D0(x, m) = x log(x/m) + m - x`, so no large logarithms are subtracted
   [REF-LOADER-2000]. `delta` is the series `1/(12 n) - 1/(360 n^3) + ...`
   for `n >= 8`, a table of seven values for the integers below, and a
   shifted recurrence between. `D0` is the sum
   `(x - m) v + 2 x (v^3/3 + v^5/5 + ...)` with `v = (x - m)/(x + m)` for
   `|v| < 1/4` and the direct formula beyond, which loses at most a factor
   of 16. The Poisson log mass is
   `-delta(k) - D0(k, lambda) - log(2 pi k)/2` (`-lambda` at `k = 0`). The
   binomial log mass for `0 < k < n` is
   `delta(n) - delta(k) - delta(n - k)`, minus `D0(k, n p)` and
   `D0(n - k, n q)`, plus `log(n / (2 pi k (n - k)))/2`, with `k - n p`
   formed exactly from the float `p` as an integer ratio, and `n log q` or
   `n log p` at the ends. The negative binomial mass is `r/(r + k)` times
   the binomial mass of `r` successes in `r + k` trials. The hypergeometric
   mass uses the identity `C(K, k) C(N - K, n - k) / C(N, n)` equal to
   `b(k; K, p) b(n - k; N - K, p) / b(n; N, p)` with `p = n/N`, each factor
   in the binomial form with the differences formed in integer arithmetic.
   The population limit of exact rational arithmetic (5,000) is unchanged.
   Arguments below one use the defining difference of `delta`. A variable
   parameter keeps the derivatives of the `lgamma` expression: the value is
   replaced, the derivatives are not.
5. **Sums of masses.** `NegativeBinomial.sf` passes `p` and `1 - p` to
   `regularized_beta_pair`. Above the exact-arithmetic population limit
   `Hypergeometric` takes every 64th mass in a sum from `pmf` and the ones
   between from the ratio
   `p(k+1)/p(k) = (K - k)(n - k) / ((k + 1)(N - K - n + k + 1))` (or its
   inverse), so the rounding of a sum is that of at most 64 products.
6. **Log tails.** For the generalized extreme value law with
   `t = (1 + xi z)^(-1/xi) = exp(-y)`, `log F = -t` exactly, and where `S`
   underflows `log S = log(-expm1(-t)) = log t - t/2 + ... = -y` to double
   precision, with `y = log1p(xi z)/xi` formed without `t`.
   `TruncatedNormal` uses its existing log-space difference of the normal
   tails. `Mixture` forms `log sum w_i T_i(x)` by log-sum-exp of the
   component log tails, skips a component whose log tail is `-inf` (no
   product `0 * inf`) and factors out the largest term. These hooks run
   where the probability is below the log-tail switch of ADR-0352.
7. **`Truncated`.** The retained mass is formed from the probabilities only
   while the larger tail is a normal double and the difference keeps at
   least `1e-3` of it. Otherwise the log mass is the difference of the base
   log tails taken on the side where the tail is small (`log_diff_exp`),
   and, when the two tails are within a factor of two of each other, the
   density is integrated in log scale by adaptive Gauss-Kronrod (7, 15)
   panels (relative tolerance `1e-13`, depth 8); the integral is used only
   if it agrees with the tail difference to
   `64 eps max(1, |big|) / fraction + 1e-12`, with `big` the log of the
   larger tail and `fraction` the retained fraction of it. `log_pdf`
   subtracts this log mass, and `cdf`, `sf`, `log_cdf` and `log_sf` use the
   log window mass where the linear difference is not safe. Two private
   fields hold the log mass and the choice.
8. **`Pareto`.** `log(x / x_m)` is `log1p((x - x_m)/x_m)` for
   `x_m <= x <= 2 x_m`, where the difference is exact (Sterbenz),
   `log(x / x_m)` beyond, and `log x - log x_m` if the quotient overflows.
   `log_sf`, and with it `sf` and `cdf`, use it.
9. **Grid inverse at the ends.** `Beta.quantile`, `Beta.isf`,
   `FisherF.quantile` and `FisherF.isf` run the solver as before and, only
   if its point lies in an end window, replace it by the smallest double `x`
   with `F(x) >= p` (`S(x) <= q`), found by bisection on the integer index
   of the doubles (at most 64 evaluations of the log tail). The comparison
   uses the smaller tail in log space, so `isf(q)` never goes through
   `1 - q`. The windows are `[0, 2.2e-308)` for both laws, `[1 - 2^-40, 1]`
   for `Beta` and `[2^1020, inf]` for `FisherF`. A target the largest finite
   double does not reach gives `inf` for `FisherF` and `1.0` for `Beta`; a
   target reached by the smallest subnormal gives that subnormal, not `0.0`.
   For `FisherF` the solver evaluates `log F` as `log(1 - S)` where `nu1 x`
   overflows and by the log-space tail where `F` underflows.
10. **`FisherF.log_pdf`.** With `a = nu1/2`, `b = nu2/2` and
    `w = log(nu1 x/nu2)`,
    `f(x) B(a, b) = (nu1/nu2)^a x^(a-1) (1 + e^w)^(-(a+b))` for `w <= 0` and
    `(nu2/nu1)^b x^(-(b+1)) (1 + e^(-w))^(-(a+b))` for `w > 0`. When either
    ratio `nu1 x/(nu1 x + nu2)` or `nu2/(nu1 x + nu2)` is below `2^-52` the
    density is evaluated in this form, which contains `log x` once. No
    product overflows, no ratio underflows and nothing cancels. Other
    arguments keep the former expression.

## Consequences

- **Values that change.** `regularized_gamma_q` for `a <= 0.05` and
  `x < a + 1` (for example `Q(0.05, 0.5)` from `0.028682628755836048` to
  `0.028682628755836014`; `Q(1e-300, 0.5)` from `0.0` to
  `5.597735947761608e-301`). The small member of `regularized_beta_pair`
  where `reflected > 0.99`. The four count laws in the last digits at every
  count: on 1,302 ordinary values (counts up to a few hundred, populations
  up to `1e5`) 1,131 `log_pmf` values changed, by at most `1.6e-12`
  (Poisson), `2.3e-13` (binomial), `7.1e-14` (negative binomial) and
  `1.8e-10` (hypergeometric at population `1e5`, where the previous value
  carried an error of `1.8e-10` against `mpmath` and the new one `7.4e-14`).
  The three results of item 9 and the log tails of items 6 to 8 where they
  were `-inf` or inexact.
- **Quantile results at the ends.** `Beta.quantile` and `Beta.isf` can
  return `1.0` for a probability strictly inside `(0, 1)` (when no double
  below one reaches it), and `5e-324` where they returned `0.0`.
  `FisherF.isf` can return `inf` for a positive `q`, where it returned a
  finite number for which the target was not reached; `FisherF.quantile`
  returns `5e-324` at the lower end. A caller that took the logarithm of
  `1 - quantile`, divided by it or assumed it finite must allow for these
  values.
- **New refusals and messages.** Shapes with `a + b` beyond the float range
  raise `ValueError` with a message that says the shape sum overflows the
  float range (they raised with the two messages of item 3).
  `Beta(1e10, 1e10).cdf(0.5)` and the other calls of item 3 return values
  (`0.5`, `0.5000000000000001`, `0.4999997571993301`, and
  `0.500001261566261` and `0.5000002820947919` for the binomial and negative
  binomial calls) where they raised.
- **`FisherF.log_pdf`** no longer raises `ValueError` and no longer returns
  `-inf` for a finite value at any of the 351 grid points.
- **Cost.** Measured one call at a time on a loaded machine:
  `Poisson.log_pmf` `9.5e-6 s` to `1.7e-5 s`; `Hypergeometric.cdf` for
  population `1e9` and `1e12` `0.086 s` and `0.088 s` to `0.025 s` and
  `0.033 s`; `Beta(1e10, 1e10).cdf(0.5)` takes `3.3e-2 s` (it raised);
  `regularized_gamma_q(0.01, 0.5)` `5.3e-5 s` to `3.1e-5 s`;
  `regularized_beta_pair(0.4, 0.6, 2, 3)` `1.1e-4 s` to `1.0e-4 s`. The
  panels of item 3 and the log-density integral of item 7 run only where the
  plain forms fail.
- **Tail parity records.** The two negative binomial `pmf` records with
  1,000 successes (`976` and `1023` at `p = 0.5`; `11.66` and `11.84`
  correct digits) now meet their declared minimum and are removed from the
  list of known shortfalls in `tests/test_distribution_tail_parity.py`. The
  test `test_gamma_with_a_tiny_shape` of `tests/test_log_tail_repair.py`
  pinned `-inf` for `Gamma(1e-300, 1).log_sf`; it now compares with
  `log a + log E_1(x)`, the leading term of `Q(a, x)` as `a -> 0`.
- **Test dependency.** The new test files import `mpmath` and skip when it
  is absent; `mpmath>=1.3` is in the `dev` extra.
- Not changed:
  - The derivatives of `log_pmf` with respect to a parameter come from the
    `lgamma` expression and keep its loss of digits at large counts.
  - For both shapes at least eight and the argument 18 to 34 standard
    deviations from the mean, `I_x` agrees with an independent quadrature of
    the density to `1.4e-9` at worst; the two references agree with each
    other only to the same order there, so the error is not resolved below
    it.
  - `TruncatedNormal.log_pdf` at lower end `300`, `x = 300.01` has an
    absolute error of `3.3e-12`.
    `GeneralizedExtremeValue(0, 1, -0.01).log_sf(99.9999)` has relative
    error `1.2e-12`; the test leaves that point out.
  - `Truncated` still refuses a window whose base mass underflows to zero
    (`Truncated(Normal(0, 1), 40, 41)` raises `ValueError`), and
    `Truncated.quantile` and `Truncated.isf` are not changed.
  - `GeneralizedExtremeValue.log_cdf` below `-1.8e308` is `-inf`, since
    `log F = -t` is not a double there.

## Verification

Each row was measured on the tree before this record and after it; the
references are `mpmath` at 50 digits or more unless the row says otherwise.

| Check | Before | After |
|---|---|---|
| `Q(a, x)`, 77 points, worst relative error | `1.99e5` | `6.2e-14` (at `x = 1.04`, outside the changed branch) |
| `Q(a, x)`, 400 seeded random pairs, worst relative error | `3.98e-4` | `2.18e-15` |
| `Gamma(1e-300, 1).log_sf(1e-5)` | `-inf` | `-688.3834934209159` (`mpmath` `-688.383493420916`) |
| Beta pair, 2,838 values of seeded random pairs, worst relative error | `5.09e-7` | `2.27e-13` |
| Same, values off by more than `1e-12` | 208 | 0 |
| `I_x(5, 1e-10)` at `x = 1 - 2e-11`, `I_x(6.03, 9.5e-10)` at `x = 0.9073`, relative error | `3.3e-8`, `1.1e-6` | `3.0e-17`, `6.3e-17` |
| `Beta(1e10, 1e10).cdf(0.5)`, `Beta(1e12, 1e12).cdf(0.5)`, `Beta(1e11, 5e10).cdf(2/3)` | `ArithmeticError` (all three) | relative error `1.1e-40`, `2.2e-16`, `9.4e-17` against a quadrature of the density |
| Poisson `log_pmf` at `k = lambda`, absolute error, `lambda` of `1e6`, `1e9`, `1e12`, `1e15` | `6.8e-10`, `4.7e-7`, `3.8e-3`, `1.8` | `9.6e-16`, `1.8e-15`, `8.3e-16`, `5.8e-16` |
| Binomial `log_pmf` at `k = n/2`, `p = 0.5`, `n` of `1e6`, `1e9`, `1e12`, `1e15` | `6.8e-10`, `2.2e-6`, `2.2e-3`, `4.2` | `5.8e-16`, `1.8e-15`, `6.1e-16`, `2.1e-15` |
| Hypergeometric `log_pmf`, population `1e9` (`5e8`, `1e5` draws, `k = 5e4`) and `1e12` (`1e6`, `1e6`, `k = 0`) | `6.0e-6`, `7.8e-3` | `2.9e-15`, `6.2e-16` |
| Negative binomial `log_pmf`, `(1e9, 0.5)`, `(1e12, 0.001)`, `(1e6, 0.3)` | `1.2e-6`, `1.9`, `5.4e-9` | `5.1e-16`, `3.1e-16`, `1.8e-15` |
| `NegativeBinomial.sf`, `r` of 1, 3, 5 and `p` of `1e-3` to `1e-12`, worst relative error | `2.2e-5` | `7.7e-16` |
| `Hypergeometric.cdf`, population `1e9` and `1e12`, relative error | `5.1e-6`, `2.2e-3` | `4.8e-16`, `1.6e-16` |
| `GeneralizedExtremeValue.log_sf` at `(xi, x)` of `(1e-3, 1e4)`, `(1e-3, 1e10)`, `(0.2, 1e100)`, `(0.5, 1e200)` | `-inf` (all four) | `-2397.8953`, `-16118.096`, `-1143.2454`, `-919.64774`; error at most `4.5e-17` |
| `GeneralizedExtremeValue.log_cdf` at six lower-tail points (`xi` of 0, `0.5`, `1e-3`, `-0.3`) | `-inf` (all six) | finite; error at most `2.8e-15` |
| `TruncatedNormal.log_sf` / `log_cdf` at three tail points, `Mixture` weight `1e-300` `log_sf(40)` | `-inf` (all four) | `-1350.6923`, `-768.64039`, `-1350.6923`, `-804.60844`; error at most `7.3e-17` |
| `Truncated(Normal(0, 1), 37, 38)` `sf(37.999999)`, `sf(37.9)`, and `[10, 12]` `cdf(10.000002)`, relative error | `7.1e-5`, `1.9e-10`, `2.05e-11` | `1.6e-14`, `6.1e-14`, `9.6e-15` |
| `Pareto(3.7, 2).cdf` at `3.7 (1 + 1e-13)` and `3.7 (1 + 1e-7)`, `Pareto(1000, 2).cdf` at `1000 (1 + 1e-10)` | `6.0e-4`, `5.4e-10`, `4.3e-7` | `1.8e-17`, `9.9e-17`, `4.1e-17` |
| Quantile and `isf` cases of item 9 (13 calls), property `F(x) >= p` and the previous double fails | target not reached or previous double reaches it (13 of 13) | satisfied (13 of 13) |
| `FisherF.log_pdf`, 351 grid points, points above `2e-14` | 32 (11 raise, 12 `-inf`) | 0 |
| Same grid, worst error of the finite values | `4.05e-1` | `5.0e-15` |
| `tests/test_assurance_incomplete_gamma_beta.py` | 23 failed, 6 passed | 13 passed, 58 subtests passed |
| `tests/test_assurance_discrete_pmf.py` | does not import (the module of the kernels does not exist) | 23 passed |
| `tests/test_assurance_log_tails.py` | 323 failed, 20 passed | 24 passed, 635 subtests passed |
| `tests/test_assurance_quantile_endpoints.py` | 40 failed, 8 passed | 14 passed, 69 subtests passed |
| `tests/test_assurance_f_density_ends.py` | 44 failed, 4 passed | 5 passed, 264 subtests passed |
| `tests/test_log_tail_repair.py` | 2 failed, 31 passed | 31 passed, 4 subtests passed |
| `tests/test_distribution_tail_parity.py` | 1 failed, 8 passed | 9 passed |
| `tests/test_distribution_properties.py`, `test_extreme_parameters_stay_consistent` | 1 passed | 1 passed |

## References

- [REF-NIST-DLMF-GAMMA, Chapters 5 and 8] for the series of `lgamma(1 + a)`
  (Section 5.7), the Stirling remainder (Section 5.11) and the incomplete
  gamma functions (Section 8.2); [REF-NIST-DLMF-BETA, Section 8.17] for the
  incomplete beta function and its series.
- [REF-DIDONATO-MORRIS-1992] for the Stirling-difference prefactors of the
  incomplete beta function.
- [REF-LOADER-2000, Equations 4 and 6] for the Stirling error and the
  deviance of the count kernels; [REF-JKB-2005, Chapters 3 to 6] for the
  Poisson, binomial, negative binomial and hypergeometric laws.
- [REF-JKB-1994, Chapters 13 and 20] for the truncated normal and Pareto
  laws; [REF-JKB-1995, Chapter 27] for the F law; [REF-COLES-2001, Section
  3.1] for the generalized extreme value law; [REF-MCLACHLAN-PEEL-2000,
  Chapter 1] for the mixture.
- [REF-BRENT-1973, Chapter 4] for the bracketing used by the grid inverse;
  [REF-DAVIS-RABINOWITZ-1984, Section 2.7] for Gauss-Legendre panels;
  [REF-PIESSENS-QUADPACK-1983] for the Gauss-Kronrod (7, 15) pair.
- [EQ-NUM-STIRLING-001], [EQ-NUM-GAMMA-001], [EQ-NUM-BETA-001],
  [EQ-NUM-BETA-003], [EQ-DIST-BASE-006], [EQ-DIST-TRUNC-001],
  [EQ-DIST-F-001], [EQ-DIST-INV-001] and [EQ-DIST-ISF-001].
- ADR-0352 for the log-space tails whose hooks items 6 and 7 fill, and
  ADR-0349 for the tail parity records.
