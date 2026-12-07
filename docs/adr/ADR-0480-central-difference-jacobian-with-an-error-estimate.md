# ADR-0480: A central-difference Jacobian with an error estimate

- Status: Accepted
- Date: 2026-12-06

## Context

`numerics.optimize.central_jacobian` takes one step per coordinate,
`eps^(1/3) max(|x_j|, typ_j)` with `typ_j = 1` by default, and returns the
quotient with nothing that says how good it is. Two earlier records found
the consequences. ADR-0478 found that a coefficient of `2.4e-7` in a
rational model received a step of `6e-6` and a Jacobian wrong in every
digit, and made `least_squares` confirm a claimed convergence with a
Richardson Jacobian. The assurance programme asks for the remaining part
(item NA-B2): a step policy that is bounded and reports an error estimate,
so that any consumer of a difference Jacobian can tell a resolved entry
from an unresolved one.

Measured on the present code: `central_jacobian` of `x^3` at `x = 1e-12`
with the default scale has a relative error of `1.2e13`; of `1/(1 + 1e7 x)`
at `x = 1e-7` an error of 100 %; of `sin(1e6 x)` at `x = 0.3` an error of
104 %. None of them is flagged.

## Decision

1. **A new routine, `numerics.optimize.checked_central_jacobian`.** It
   returns a `CheckedJacobian`: the Jacobian, an error estimate and a status
   for every entry, the step each entry was taken from, and the evaluation
   count. `central_jacobian` and every default are unchanged; the new
   routine is opt-in because it costs more.
2. **Method ([EQ-OPT-FD-005]).** For each coordinate the step starts at the
   usual `eps^(1/3) max(|x_j|, typ_j)` and is halved. Level `k` gives the
   quotient `D_k`; the value is `D_k + (D_k - D_(k-1)) / 3` and its estimate
   `|D_k - D_(k-1)| / 3 + r_k`, with
   `r_k = 2 eps (max |f| + |x_j| |D_k|) / (2 h_k)` for the rounding noise of
   a backward-stable function. The level with the smallest estimate is
   returned. Halving stops when two successive changes are below the noise,
   when the changes have turned from contracting to growing, or at
   `max_levels` (24 by default, at most 30).
3. **Three checks, each added after a measured failure of the simpler
   rule.**
   - *Break.* A change more than eight times the previous one (noise can
     only double per halving) discards the coarser levels. Without it a
     sequence that agreed across a kink, or by coincidence of phases while
     the step was thousands of wavelengths wide, was chosen as the plateau:
     for `0.62 sin(2.92 x / 1e-9)` at `x = -4.16e-10` four successive
     quotients contracted by four around `-5.17e5` while the derivative is
     `6.36e8`.
   - *Agreement with finer levels.* The estimate of a level is raised to
     its disagreement with every finer quotient beyond three times that
     quotient's noise. Without it a coarse level whose last change happened
     to be small won the comparison.
   - *Off-lattice probe.* One further quotient at `0.37` times the last
     step must agree with the chosen value. A halving sequence can be
     aliased as a whole: if the phase at one step is close to a multiple of
     `pi`, it is at every coarser step. A step that is not a power of two
     times the others does not share that. When the probe disagrees,
     halving continues; after three failed probes or at the level limit the
     entry is reported as `no_plateau`.
4. **Statuses say what was observed.** `plateau`: the changes contracted by
   a factor between two and eight, or sat on the noise floor, the scaled
   second difference shrank with the step, and the probe agreed.
   `nonsmooth`: the scaled second difference did not shrink (a kink, a
   jump, a pole inside the step). `no_plateau`: neither. `verified` is true
   when every entry is a plateau.
5. **What is not claimed.** The estimate is an indicator from the observed
   sequence, not a bound. A feature narrower than every step that was tried
   cannot be seen by any difference formula; the starting step assumes that
   the function varies on the scale `max(|x_j|, typ_j)`, and the docstring
   says so. The tests fix one acceptance factor in advance: the true error
   of a plateau entry is at most four times its estimate.

## Consequences

- New public names in `numerics.optimize`: `checked_central_jacobian`,
  `CheckedJacobian`, `JACOBIAN_CHECK_STATUSES`. No existing signature,
  default or result changes.
- Cost: eight evaluations per coordinate at least, `2 max_levels + 6` at
  most plus restarts next to a domain boundary; the measured mean on the
  seeded cases below is 13.7 for one coordinate.
- Consumers are not switched to the new routine by this record. Which of
  them should use it (covariance of a fit, sensitivity coefficients of a
  propagation, reliability gradients) is a separate decision per consumer,
  because each has its own evaluation budget.
- A false `nonsmooth` or `no_plateau` on a smooth function is possible and
  was observed on 77 of 15,000 seeded cases; it is the conservative
  direction.

## Verification

All references are closed-form derivatives evaluated with mpmath at 40
digits.

| Check | Result |
|---|---|
| `tests/test_assurance_checked_jacobian.py` | 25 passed, 636 subtests |
| Smooth cases (`x^3` at `1e-12`, 1, `1e12`; `exp` at `1e-12` to `-700`; `log` at `1e-300` to `1e12`; `sqrt` near 0; `1/(1 + 1e7 x)` to within 1 % of its pole; `tan` at 1.57079632; `sin(1e6 x)`; a mixed-scale residual; a four-parameter rational model) | every entry `plateau`, relative error at most `1e-6`, true error at most four times the estimate |
| Kinks (`abs` at 0, a step at the point) | `nonsmooth`; never `plateau` |
| Three traced aliasing cases | no `plateau` entry with an error above four times its estimate |
| 15,000 seeded cases (six families, scales `1e-9` to `1e9`, offsets up to `1e12`, with and without a typical scale; five seeds) | 14,923 `plateau`, 60 `nonsmooth`, 17 `no_plateau`; no plateau estimate below a quarter of the true error; smallest ratio of estimate to true error 0.39 |
| The same accuracy rule applied to `central_jacobian` | fails on `x^3` at `1e-12` and on the first aliasing case (negative control) |

The seeded figures were produced by a script outside the repository that
imports the routine; the 600-case sweep in the test module uses the same
generator with the seed 20261206.

## References

- [REF-RIDDERS-1982] for extrapolating a sequence of central differences and
  reading the error from successive values (metadata checked against
  Crossref; the article was not consulted).
- [REF-NOCEDAL-WRIGHT-2006, Section 8.1] and [REF-DENNIS-SCHNABEL-1996,
  Section 5.4] for the step and the rounding model of a difference
  quotient.
- ADR-0478 for the finite-difference failures that led here.
