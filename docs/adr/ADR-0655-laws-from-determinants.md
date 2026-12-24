# ADR-0655: Laws from determinants of integral operators

- Status: Accepted
- Date: 2026-12-25
- Builds on: ADR-0653

## Context

Two questions from practice need laws without a simple formula. Is the first principal component of a data set more
than noise? The largest eigenvalue of pure noise follows the law of Tracy and Widom. How large may the integral
of the square of a random signal become? This is a weighted sum of infinitely many squares. Tables and fits with
three digits are common for both.

## Decision

1. `stats.multivariate.TracyWidom` computes the three laws from determinants with a Gauss rule, not from a table
   or a fit.
2. The elimination works on the kernel and not on one minus the kernel. For real and complex matrices tiny
   probabilities keep their relative accuracy.
3. `largest_eigenvalue_test` needs the variance of the noise. A version that estimates it from the same data has
   another law, and it is not offered.
4. `stats.processes.SquaredPathLaw` takes a covariance function or a list of weights. The rest of an infinite sum is
   described by a power law with the right sum and the right sum of squares.
5. Probabilities come from a contour through the point where the integrand is smallest. The classical formula of
   Imhof integrates along the imaginary axis; there a probability of `1e-30` is the difference of two numbers near
   one half.
6. `SquaredPathLaw.error` compares with a law from fewer weights and is an estimate.

## Measurements

- Laws of Tracy and Widom against the equation of Painleve, integrated with 60 digits: absolute error below `2e-15`
  for `x` from -9 to 7 (index four: `1.2e-14`), relative error of the upper tail below `1e-14` up to `x = 16`.
- Moments agree with the published ones within `1e-11`.
- Level of the test with the threshold for 5 percent, 20,000 data sets of noise each: 4.6 percent for 50
  observations of 10 variables, 4.6 for 20 of 40, 4.4 for 10 of 3; 5.1 for 200 of 100 (4,000 data sets).
- Energy with one weight against the square of a normal variable: relative error below `1e-13` in both tails, down
  to `1e-305`.
- Law of Cramer and von Mises from its covariance with 60 functions: absolute error below `1e-9`, relative error
  of the upper tail `1e-11`. In the lower tail the high eigenvalues decide: at a probability of `6e-6` the relative
  error is `3e-5`.

## Consequences

- The test is slightly conservative for small samples.
- For the index four the upper tail has an absolute error only.
- The moments were compared with a published table that cites [REF-BORNEMANN-2010]. The paper itself was not
  opened.
