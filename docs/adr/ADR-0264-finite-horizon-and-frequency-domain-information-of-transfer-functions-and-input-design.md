# ADR-0264: Finite-horizon and frequency-domain information of a transfer function with coloured noise, and input-spectrum design

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.design.metrology.joint_calibration` gives the infinite-horizon modal information of
a lagged sensor in the time and the frequency domain, and
`inverse.filtering.state_space_information` gives the exact information of
state-space parameters for a record of any length. Neither covers the
coefficients of a discrete transfer function (an ARX or an output-error model
with known orders) identified from one record of finite length when the noise
is coloured and the input is a stationary random signal. The finite-horizon
information of such a model, its frequency-domain limit, and the choice of an
input spectrum by a design criterion were not available.

No source was read for this change. Every formula is derived here and checked
by independent routes in the tests. The Toeplitz product limit of Grenander and
Szego and the Whittle approximation, on which the frequency-domain limit
rests, are classical results that were not read; the limit is checked
numerically against the exact information and against closed forms, not
proved. The time-series and optimal-design references in the references file
are named as general references only.

## Decision

1. **A new module `measurement.design.information.frequency` (layer 5)**, standard
   library only, using `uncertis.numerics.linalg` and `measurement.design.information.covariance`. It
   changes no existing module. The new public names are exported from
   `uncertis.measurement.design`:
   - `ArmaNoise`: a stationary Gaussian ARMA noise law with autocovariance
     and spectrum [EQ-MEAS-DES-070];
   - `InputSpectrum`, `arma_input` and `multisine_input`: the second-order
     law of a zero-mean stationary input, either filtered noise scaled to a
     power or a random-phase multisine, with the integral against the
     spectral measure and a sampler [EQ-MEAS-DES-070];
   - `TransferFunctionModel` (`"arx"` or `"oe"`, orders `na`, `nb`, `nk`):
     - `stats.information`: the exact finite-horizon information
       [EQ-MEAS-DES-071];
     - `asymptotic_information`: the frequency-domain information per sample
       [EQ-MEAS-DES-072];
     - `score`, `log_likelihood` and `simulate` of one record
       [EQ-MEAS-DES-074];
   - `convergence_gaps` and `InformationGap`: the distance of the scaled exact
     information to the limit [EQ-MEAS-DES-073];
   - `multisine_frequency_sets` and `rank_input_spectra`: every frequency
     set of a multisine from a grid, and the D and A ranking of candidate
     inputs of equal power by the exact or the asymptotic information
     [EQ-MEAS-DES-075].
2. **The input is described only by its second moments.** The information of
   `y` given `u`, averaged over the input law, depends on the input only
   through its autocovariance, so a random-phase multisine (not Gaussian) and
   a Gaussian input with the same covariance have the same information. The
   input must have zero mean, be independent of the noise and carry no
   parameter.
3. **The noise law is known.** The unknowns are the denominator and numerator
   coefficients. A parameter in the noise model is not covered.
4. **The record starts at rest** (`y` and `u` are zero before the first
   sample) and the noise is stationary from the first sample.
5. **Candidates must have equal power**; the ranking refuses unequal powers.

## Consequences

- The exact information costs `O(p T^3)` dense work in pure Python (one
  inverse and two products per parameter); `T = 64` with four parameters takes
  under one second, and no larger case was timed.
- The frequency-domain information is an `O(p^2 K)` evaluation with `K` grid
  points and needs a stable denominator and an invertible noise model.
- The gap `||I_T / T - I_inf|| / ||I_inf||` was `c / T` to the printed digits
  in three of the four test cases and within 3 percent of that in the fourth
  (an output-error model with a multisine); this is a measurement and is not
  proved here.
- The best input depends on the horizon: in the example below the best input at
  six samples is a three-line multisine and the best at 48 samples and in the
  limit is low-pass filtered noise, so a design from the frequency-domain limit
  need not be best for a short record.
- The design is local in `theta`, like every Fisher design, and enumerates
  the candidates it is given; no search over continuous spectra is provided.
- The multisine information is that of random phases; a record with fixed
  phases has a different information.
- A noise model with parameters, a nonzero-mean or deterministic input
  treated record by record, a closed-loop experiment, and Box-Jenkins or
  ARMAX structures are not covered.

## Verification evidence

`tests/test_frequency_information.py` (22 tests, about 17 s). No roadmap
fixture covers this package, so no `FX-` identifier is used; the oracles are
named in the test module.

- Dense joint Gaussian information of the stacked `(u, y)` (explicit shift
  matrices, column-wise LU inverse, product rule, passed to
  `measurement.design.gaussian_fisher_information`): largest relative difference 4.8e-15
  (ARX, ARMA(1,1) noise, AR(1) input, `T = 7`), 5.2e-15 (ARX, AR(1) noise,
  three-line multisine, `T = 6`), 2.5e-15 (output error, ARMA(1,1) noise,
  white input, `T = 7`) and 1.1e-15 (output error, AR(1) noise, four-line
  multisine, `T = 8`); the limit in the tests is 1e-10.
- One-parameter FIR model with AR(1) noise and white input: exact
  information `P (T (1 + phi^2) - 2 phi^2) / sigma^2` (and one `P / sigma^2`
  less for a one-sample delay) at `T = 3, 9, 20`, relative difference at most
  4.4e-16; the limit per sample `P (1 + phi^2) / sigma^2 = 2.428571428571`,
  matched to 1e-12.
- AR(1) and ARMA(1,1) autocovariances against their closed forms at 1e-12;
  the transform of the spectrum on 4096 points reproduces the ARMA(2,1)
  autocovariance to 1e-12; seeded multisine records have the second moment
  `r_u(3)` within four standard errors (3000 records).
- Frequency-domain information: doubling the grid from 1024 to 2048 changes
  it by at most 1.4e-16 relative in four cases.
- Convergence: `g(T) T` is 1.792, 1.610 and 4.153 at `T = 16, 32, 64` in three
  cases and 1.728, 1.769, 1.748 in the fourth; `g(64)` is 0.0280, 0.0252,
  0.0649 and 0.0273.
- Central differences of the log-likelihood against the score (step 1e-5):
  largest absolute gap 1.2e-10, 1.5e-11, 2.1e-9 and 4.4e-9 in the four cases
  (limit 1e-6).
- Score by seeded simulation, 2000 records in each of two cases: largest
  standardized mean 1.91 and largest standardized deviation of a covariance
  entry from the information 1.41 (limit four).
- Input design, output-error model `(-0.8, 1.0)`, ARMA(1,1) noise, `T = 6`,
  ten three-line multisines from `{0.2, 0.7, 1.2, 1.9, 2.8}`, white noise and
  two AR(1) inputs, all of power one: order and values equal the dense route
  in both criteria (largest value difference 3.2e-13). D-optimal is the
  multisine `(0.2, 0.7, 2.8)` with `ln det I = 4.8993`, A-optimal the same one
  with `tr(I^-1) = 0.2084`, the worst by D the high-pass AR(1) input with
  3.291. At `T = 48` (11.617) and in the limit per sample (4.1255) the best by
  D is the low-pass AR(1) input. For the three-parameter ARX model with ARMA
  noise at `T = 6` the best of four three-line multisines and white noise is
  the multisine `(1.0, 1.8, 2.6)` with 8.7278, equal to the dense route.
  One sample leaves a numerator coefficient unidentified (`D = -inf`).
