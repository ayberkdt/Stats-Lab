# ADR-0299: A third mass, Rayleigh damping and a discrepancy term for the modal chain

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.data.laboratories.TwoDofChain` is the closed-form fixed-free chain of
two masses behind laboratory 4. The laboratory fits stiffness scalings to
identified frequencies, with and without shapes, but its chain has two modes,
its damping is a fixed modal ratio per mode, and the identified frequencies
are treated as exact up to their reading error. A third mode, a damping model
that ties the modal ratios to the structure, and a term for the part of the
data that the model cannot reproduce were listed as not started.

No source was read for this change. Every formula is derived here and checked
by an independent route in the tests. The closed form of the uniform chain,
`lambda_j = (4 k / m) sin^2((2 j - 1) pi / 14)`, is classical and was not
read; it is used only as a check.

## Decision

1. **New module `measurement.data.structural_chain` (layer 5)**, standard library
   only, using `inverse.identification.modal.generalized_eigen` for the eigenproblem
   and `measurement.data.laboratories.TwoDofChain` for the limit. It changes no
   existing module except the exports of `uncertis.measurement`; the
   laboratory 4 script and its outputs are unchanged.
   - `ThreeDofChain` and `ThreeDofModes`: the chain
     `wall -k1- m1 -k2- m2 -k3- m3`, its eigenvalues, frequencies and
     mass-normalized shapes [EQ-MEAS-LAB-120]; the gradient of every
     eigenvalue with respect to the three stiffnesses and the three masses,
     the Jacobian of the frequencies and their first-order covariance for any
     parameter covariance [EQ-MEAS-LAB-121]; `two_mass_limit` [EQ-MEAS-LAB-122].
   - `rayleigh_damping_ratios` and `rayleigh_coefficients`: the modal ratios of
     `C = alpha M + beta K` and the coefficients that give two prescribed
     ratios [EQ-MEAS-LAB-123].
   - `calibrate_chain_modal` and `ChainModalCalibration`: the calibration of
     the three stiffness scalings (and optionally `alpha` and `beta`) from
     three measured frequencies and three damping ratios, with a zero-mean
     Gaussian discrepancy of stated scale on every datum and an optional
     Gaussian prior on the scalings [EQ-MEAS-LAB-124], and the posterior mean
     and standard deviation of the discrepancies [EQ-MEAS-LAB-125].
2. **Two rigid limits, both stated.** With `k3 -> infinity` at a fixed `m3` the
   third mass moves with the second and the two lowest modes tend to those of
   `TwoDofChain(m1, m2 + m3, k1, k2)` with an error of order `1 / k3`. With
   `m3 -> 0` at a fixed `k3` the third mass carries no force and they tend to
   those of `TwoDofChain(m1, m2, k1, k2)` with an error of order `m3`. The
   third frequency grows without bound in both. `two_mass_limit` returns the
   first of the two.
3. **The discrepancy is marginalized, not sampled.** Reading errors `R` and
   discrepancies `D` are diagonal and independent, so the data have variance
   `S = R + D`. The posterior mode minimizes the `S`-weighted residual plus the
   prior term and the covariance is `(P0^-1 + J^T S^-1 J)^-1` at the mode, with
   the analytic Jacobian of the frequencies and ratios. The discrepancies have
   mean `D S^-1 r` and covariance `D - D S^-1 D + D S^-1 J P J^T S^-1 D`. A
   scale of zero is the fit without a discrepancy and the result is continuous
   in the scales at zero.
4. **One discrepancy per datum.** "A term per mode" is read as one scale for
   the frequency and one for the damping ratio of each mode; either can be
   zero. The scales are inputs and are not estimated.
5. **Levenberg damping.** The iteration is Gauss-Newton with a damping that
   grows after a refused step and shrinks after an accepted one, because an
   undamped first step from the nominal scalings left the region where the
   linearization holds for one of 300 seeded replicates and then failed on a
   singular information matrix. The result reports the iterations and whether
   the step tolerance was reached.

## Consequences

- A fit costs about 3 ms (a few iterations on 3 to 5 parameters with a 3 x 3
  eigenproblem each).
- The posterior is a linearization at the mode, with the usual limits: large
  relative errors in the frequencies make the covariance understate the
  nonlinear spread, and the modes are matched by their order, so a data set
  whose modes are in another order fits badly and is not diagnosed.
- Damping is modal (the undamped modes with ratios `zeta_j`); the complex
  eigenproblem of a strongly damped chain, non-proportional damping and
  damping that depends on frequency are not covered.
- The discrepancy scales are assumptions the three modes cannot check; with
  data from a model that is wrong, the posterior is as wide as the stated
  scales say and no wider.
- Not covered: shapes as data in this module (laboratory 4's updating has
  them), more than three masses, the third mode and the damping fit inside the
  laboratory 4 example script and its workflow run, a discrepancy with
  correlation between modes, and estimation of the scales.

## Verification evidence

`tests/test_measurement_structural_chain.py` (FX-16-LAB-BASELINES for the
two-mass limits, no roadmap fixture for the rest):

- FX-16-LAB-BASELINES: the chain with `m3 = 1e-7` gives the stored eigenvalues
  0.3819660113 and 2.618033989 as 0.3819659836 and 2.618033916 (relative
  7.2e-8 and 2.8e-8), the stored frequencies 0.6180339887 and 1.618033989 as
  0.6180339664 and 1.618033966, and the stored first-order uncertainties
  0.002394 and 0.006267 as 0.0023936 and 0.0062666 within half a unit of the
  last stored digit; the chain with `m3 = 1e-6` and `k3 = 1000` gives the
  stored frequencies to relative 3.6e-7 and 1.4e-7.
- The error against `TwoDofChain(1, 1.3, 2, 0.9)` falls with `m3` = 1e-3,
  1e-4, 1e-5 as 3.49e-4, 3.49e-5, 3.49e-6 (ratios 9.9993 and 9.99993); the
  error against the chain with the second mass `m2 + m3` falls with `k3` =
  1e2, 1e3, 1e4 as 1.51e-4, 1.50e-5, 1.50e-6 (ratios 10.008 and 10.0008).
- The uniform chain equals `4 sin^2((2 j - 1) pi / 14)` to 2.9e-16; for masses
  1.0, 0.8, 0.6 and stiffnesses 0.93, 0.963 and 0.714 the eigenvalue equation
  residual, the mass orthonormality of the shapes and the vanishing of the
  characteristic determinant hold to 1e-12, and the frequencies are 0.504092,
  1.24745 and 1.83549 rad/s.
- The Jacobian of the frequencies in the three stiffnesses and the three
  masses equals central differences with a largest relative difference of
  1.7e-9; the homogeneity identities hold to 1e-12; `J C J^T` for a correlated
  covariance equals the finite-difference product to 1e-6; the standard
  deviations of 6000 seeded draws with 1 % errors on all six parameters are
  0.0023247, 0.0058861 and 0.0086879 against the first-order 0.0023090,
  0.0058289 and 0.0086009 (differences +0.68 %, +0.98 % and +1.01 % against a
  Monte Carlo standard error of 0.91 %).
- The projection of `0.013 M + 0.021 K` on the shapes is diagonal with
  entries `2 zeta_j omega_j` to 1e-12; the coefficients from the ratios 0.02
  and 0.03 at the first and third mode reproduce both to 1e-14 and give 0.02315
  at the second mode.
- Exact data give the true scalings to 1e-9 (and the true `alpha` and `beta`
  to 1e-8 when they are fitted, with discrepancies of zero to 1e-9). A fit with
  six different reading and discrepancy scales and a prior of 0.2 equals the
  dense joint Gaussian posterior of the three scalings and six discrepancies
  (the 9 x 9 precision matrix inverted by Cholesky, with the Jacobian by
  central differences of an independently written model): the covariance of
  the scalings to a relative 2.7e-9, the discrepancy means to 7.6e-11 and their
  standard deviations to 1.1e-10 of the scales, and the mode is the posterior
  mean to 1e-10 of a standard deviation.
- Scaling three of the discrepancy scales by 1e-2 and by 1e-3 changes the
  scalings by amounts whose ratio is 100 within 2 and the standard deviations
  likewise; with scales of 1e-9 the scalings equal the fit without a
  discrepancy to 1e-12; larger scales widen all three standard deviations.
- The standard deviations of the three scalings from exact data are 0.0304,
  0.0186 and 0.0270 without a discrepancy and 0.0679, 0.0415 and 0.0605 with
  scales 0.01 and 0.003. In 300 seeded replicates (reading error 0.005 and
  0.002, discrepancy 0.01 and 0.003) the 95 % intervals with the stated scales
  cover the true scalings at 0.960, 0.950 and 0.967 (within three Monte Carlo
  standard errors of 0.0126 of 0.95) and the fit that ignores the discrepancy
  covers at 0.687, 0.683 and 0.653.
