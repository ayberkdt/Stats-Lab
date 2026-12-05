# Integrated case B1: inverse estimation of a diffusion coefficient

Study code: `benchmarks/case_b1_inverse_diffusion.py`. Stored result:
`benchmarks/results/case_b1_inverse_diffusion.json` (schema version 1). Command:

```
python benchmarks/case_b1_inverse_diffusion.py --profile full --output benchmarks/results/case_b1_inverse_diffusion.json
```

All data are synthetic. No statement below is a statement about a physical system. Timings
(one machine, one run) are in the JSON and are not reproduced here.

## Problem

Steady diffusion `-(k u')' = q` on `(0, 1)`, `u(0) = u(1) = 0`, `q(s) = 10 + 4 s`, discretized by
the conservative finite-volume scheme with harmonic face means (EQ-INV-PDE-001, EQ-INV-PDE-002).
Unknown: `x_i = log k_i` on `n = 32` cells. Truth: `x(s) = 0.5 sin(2 pi s) + 0.3 cos(5 pi s)`
sampled on a mesh of 512 cells (16 times finer; no inverse crime). Data: the profile interpolated
at 24 equispaced sensors plus independent `N(0, 0.01^2)` noise (about 1 % of the profile).
Sensors with `j % 6 == 2` validate, `j % 6 == 5` test, the other 16 train; each role has its own
noise stream. Prior: `N(0, P^-1)` with `P = alpha (0.1 h I + D'D / h)`, an `H^1` energy that has
the same meaning on every mesh. Objective: `1/2 |(G(x) - y)/sigma|^2 + 1/2 x'P x`.
Goals: the four quarter-domain averages of `x`.

## What was checked (evidence in the JSON, `studies`)

- **Own model against the library model.** The hand-written discrete model and its adjoint
  gradient agree with `EllipticDiffusion1D` (forward map to 3e-14, gradient to 4e-12 relative).
  A three-cell `Fraction` case gives exact rational states, values, adjoints and gradients; the
  tests check the states, the value and the gradient against exact elimination and forward-mode
  dual numbers, and the adjoint by `K p = -Q_u` in rationals. The `log k` chain factor is checked in
  floating point only.
- **Gradient Taylor test** of the reduced functional on 32 and 128 cells, three random directions
  each: outcome `slope_two`, mean slopes 1.97 to 2.04. One state solve and one adjoint solve per
  gradient (counts in the JSON).
- **Mesh refinement of the forward map** (smooth field, 24 sensors, reference 2048 cells): maximum
  sensor error 6.3e-2 (8 cells), 3.5e-3 (32), 2.3e-4 (128), 1.4e-5 (512). Observed order between 1.77 and 2.60
  (the successive-difference estimate is noisy; 1.94 on the last pair). At 32 cells the forward error is
  0.35 noise standard deviations at the sensors.
- **Three routes to one MAP point** (training data, alpha = 1): dense Gauss-Newton with a dense
  Jacobian and Cholesky factor (11 iterations, gradient norm 1.8e-8); matrix-free
  Gauss-Newton-Krylov (`gauss_newton_krylov`, 12 iterations, 243 inner iterations, stops on the step
  test at gradient norm 1.6e-7); L-BFGS on the reduced adjoint functional (56 iterations, 235 objective
  evaluations (168 state solves, 125 cache hits), stops on the line search at gradient norm 6.4e-6, so it did not meet its
  tolerance 1e-8). The three objectives spread by 8e-14 (8e-15 relative to 8.92), the points to 2.2e-8
  in the maximum norm. State and adjoint residuals of the reduced functional at each point are at
  rounding level.
- **Prior strength.** Validation root-mean-square misfit (in noise units) over
  `alpha in {1e-4, ..., 10}`: 1.81, 1.80, 1.73, 1.41, 1.26, 1.76; the minimum is `alpha = 1`. The test data
  were scored once at that value: root-mean-square misfit 0.86 noise units. Test data entered no
  choice (the selection function has no argument for them; a test checks this). The
  parameter error against the truth is stored for each `alpha` only as a diagnostic.
- **Posterior goal covariance** (Gauss-Newton Laplace approximation at the MAP point,
  `goal_posterior_covariance`, CG): posterior standard deviations 0.019, 0.057, 0.100, 0.026 for the
  four averages against prior standard deviations of about 3.2. The CG variance equals a dense
  Cholesky solve to 1e-15 relative. For this one noise draw the z scores are -1.12, -1.07, 0.91, 0.48.

## Research questions of the case, answered as far as the data support

**When does the operator-native route reduce memory without degrading the goal?** variance by the matrix-free route equals the dense one to below 2e-14 relative at every mesh tried. Each route
was measured in its own fresh Python process with its own model (gc before `tracemalloc`). The peak
allocation of the dense route (Jacobian, Hessian, Cholesky factor) over that of the matrix-free route
was 1.94 (32 cells), 4.14 (64), 8.73 (128) and 18.05 (256). The dense peak grows by a factor 3.4 to 3.9
per doubling of `n` (about `n^2`), the matrix-free peak by 1.6 to 1.9 (about `n`), so the ratio grows
roughly in proportion to `n`. An earlier measurement that ran both routes on one shared library
model gave ratios three times larger, because the library's evaluation cache was charged to the
dense route only; it was replaced. The exact byte counts depend on the Python version and platform. This is `tracemalloc` of pure Python on 16 sensors; it says nothing about
native BLAS or a different sensor count.

**How does sensor placement change posterior uncertainty?** With 16 sensors, uniform placement gave
goal standard deviations (0.019, 0.055, 0.088, 0.025) at the true field. Sixteen sensors in the left
half only gave (0.099, 0.208, 0.232, 0.271): the right-hand goal is ten times less certain.
Sixteen sensors in the middle half gave (0.017, 0.045, 0.073, 0.040): better than uniform for the
left-end and inner goals, worse only for the right end (left-end goal 0.017 against 0.019). These are linearized values at one point of one problem.
The prior-preconditioned Gauss-Newton spectrum has 10 eigenvalues above one (uniform), 6 (left half,
middle half): the data inform at most the number of sensors of directions, and in practice fewer.

**Numerical approximation, noise and model discrepancy.** The discrepancy between the fine-mesh
and the 32-cell model at the 16 training sensors is 0.21 noise standard deviations at most (rms
0.14). Fitting four data sets with the same alpha: the exact-discrete and the fine-mesh data give
maximum goal errors of 0.199 and 0.197 without noise, and 0.060 and 0.051 with one noise draw.
So the prior bias (a noise-free fit, with the selected alpha, of 0.2 in the third average) dominates,
and the model discrepancy changes the goal errors by at most 0.01 at this mesh (0.008 in the
noise-free pair, 0.009 in the noisy pair). The noisy cases are single draws, and one draw happened to offset the
bias in the third goal, so their smaller error is not a reduction.
Mesh refinement of the MAP (16, 32, 64, 128 cells, same data and alpha): the largest change of
a goal between successive meshes is 0.029, 0.0064 and 0.0016.

**Replicates** (30 independent noise draws, 32 cells, both data kinds, no fit failed): the mean z score
is far from zero for every average (exact-discrete data: -0.49, -0.93, 1.76, 0.46; fine mesh: -0.61, -0.79,
1.75, 0.59), the spread of z is below one, and for the third average only 60 % of the runs have
`|z| <= 2`; for the other averages the shares are 90 % to 100 %. The posterior standard deviation does not contain the bias of
the smoothness prior (the truth is not a draw from the prior) and is not a coverage statement here.
With 30 runs a share has a standard error up to 0.09.

## What this does not show

No physical validation, no two-dimensional case, no unknown sensor noise, no unknown model
discrepancy treated as such (it is measured because the truth is known), one truth field, one
prior family, one mesh ratio. The prior strength was tuned on one noise draw. The L-BFGS route
did not reach its stated gradient tolerance (finding in the JSON). The posterior is the Gauss-Newton
Laplace approximation, not the exact posterior of the nonlinear problem.
