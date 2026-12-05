# ADR-0328: Optimal low-rank approximations of the posterior mean of a linear-Gaussian problem

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

ADR-0255 gave the likelihood-informed subspace of a linear-Gaussian problem
with the low-rank posterior covariance and a posterior mean computed with that
covariance, and stated that this mean was not claimed to be optimal. Spantini,
Solonen, Cui, Martin, Tenorio and Marzouk (arXiv:1407.3463, Section 4) measure
an approximation of the posterior mean by its Bayes risk in the norm of the
posterior precision and give the optimal approximation in two classes: the
matrices of rank at most `r` (Theorem 4.1) and the low-rank negative updates of
the prior covariance applied to the data term, `(Gamma - B) G' Sigma^-1` with
`rank B <= r` (Theorem 4.2). The text of those sections, the generalized
eigenproblem of Theorem 2.3, the risks (4.5) and (4.8) and Remark 4 were read;
the appendix proofs were not.

## Decision

1. **A new module `measurement.inference.posterior_mean_lowrank` (layer 5)**, standard
   library only, that imports `numerics.linalg` and `core` and leaves
   `measurement.inference.likelihood_subspace` and `inverse.gaussian.linear` unchanged:
   - `posterior_mean_low_rank` and `LowRankMeanBasis`: the triplets
     `(delta_i, w_i, v_i)` of Remark 4, the map of Theorem 4.1
     [EQ-MEAS-FUS-140], the covariance `Gamma_r` and the map `Gamma_r G'
     Sigma^-1` of Theorem 4.2 [EQ-MEAS-FUS-141], the closed risks (4.5) and
     (4.8), the table of risks against the order (`LowRankMeanRisk`), and the
     posterior mean of data for each kind;
   - `LowRankMeanBasis.risk_of_matrix` and `exact_matrix`: the Bayes risk of any
     matrix, evaluated as a sum of squares in whitened coordinates, and the
     exact posterior-mean map [EQ-MEAS-FUS-142], derived here;
   - the triplets are the singular value decomposition of `B = S^-1 G L`
     itself, as in Remark 4 [EQ-MEAS-FUS-143]; the module uses the one-sided
     Jacobi routine of `numerics.linalg`, which works on the smaller side.
2. **The two optimality statements are the paper's.** The module implements the
   formulas as printed and the tests check them numerically (below); they are
   not proved here, and the appendix proofs were not read.
3. **No rank is decided by a threshold.** All `min(m, n)` computed triplets are
   kept, the remaining `delta_i` are structural zeros, and the closed risks sum
   the computed `delta_i` of the unused triplets, so a reported risk is the
   risk of the map built. The first version diagonalized `B B'` and dropped
   `delta_i^2 <= 1e-12 delta_1^2`; with `G = diag(1e6, 0.7, 0.3)` it kept one
   direction, returned the mean `(1e-6, 0, 0)` for the exact `(1e-6, 0.4698,
   0.2752)` and reported the risk 3 for a map whose risk is 3.58. An order
   above `min(m, n)` adds nothing, and the map of that order is the exact
   posterior-mean map up to the accuracy of the decomposition.
4. **The order is not chosen for the user.** The difference of the two risks
   shows that the update is never worse than the map from the order `resolved`
   (the number of `delta_i^2` above one) on; below it the paper only says that
   the low-rank map tends to be more accurate, which is not a rule (see the
   consequences). The table reports `under_resolved` and the caller chooses.
   The update map is evaluated from the same triplets as
   `sum_(i <= r) delta_i / (1 + delta_i^2) w_i v_i' + sum_(i > r) delta_i w_i
   v_i'`, not as `Gamma_r G' Sigma^-1`, which loses a relative `eps delta_1^2`.
5. **Not provided:** a nonlinear forward map, a matrix-free operator and a
   non-Gaussian prior or noise law. The routines are dense: at most 200
   parameters and 200 readings, one-sided Jacobi singular value decomposition,
   cost cubic in the sizes (the factorizations of `Sigma` and `Gamma` are
   cubic in `m` and `n`, the decomposition `O(max(m, n) min(m, n)^2)`). A non-zero prior mean is handled by centring the data.

## Consequences

- `LikelihoodInformedSubspace.posterior_mean(data, rank)` of ADR-0255 is the
  update of Theorem 4.2, so that mean is the optimal element of its class
  (agreement within 1e-11 in the tests); the sentence of ADR-0255 stays a
  record of its time.
- The update has a risk with high powers of the `delta_i` and can be far worse
  than the low-rank map for an under-resolved order: on the 8 x 8 problem of the
  tests the risks at order 1 are 31.07 (map) and 3401.05 (update) against the
  exact value 8. It is not always worse: with `delta^2 = (5, 1.05, 0.9, 0.89,
  0.88, 0.87)` the order 1 is under-resolved (`resolved = 2`) and the update
  risk 9.931569 is below the map risk 10.59.
- The risk of a given map is evaluated with an absolute error of about `eps (1 +
  delta_1^2)` (the weight of the leading direction), and the decomposition has
  a backward error of `max(m, n)` machine epsilons of `delta_1`; singular values
  smaller than that are rounding. A reported risk is below its minimum `n` by at
  most that amount (2.5e-10 relative at `delta_1 = 1e4` in the tests).
- The pure-Python construction costs, in single runs whose machine load was not
  controlled (so they are indicative, not benchmarks; `Sigma = Gamma = I`,
  seeded Gaussian `G`): 0.11 s for 150 readings and 2 parameters, 0.09 s for 2
  and 150, 0.28 s for 200 and 10, 1.2 s for 60 x 60, 8.2 s for 120 x 120 and 51 s
  for 200 x 200, the stated limit. A repeat of 150 x 2 under full machine load
  took 0.5 to 0.6 s, mostly in the validation and the Cholesky factorization of
  `Sigma` (the decomposition itself 0.003 s). The first version took 14.5 s for
  150 x 2. The decomposition costs `O(max(m, n) min(m, n)^2)`; the factorizations
  of `Sigma` and `Gamma` and the `n` triangular solves of size `m` add `O(m^3)`,
  `O(n^3)` and `O(n m^2)`.
- When two computed `delta_i` are equal the map of a rank that splits the tie
  depends on the eigensolver; the risk does not.
- A Bayes risk is an average over the prior and the noise of the model, not a
  guarantee for one data set, and it is in the norm of the posterior precision,
  which weights the directions the data determine well.
- The tests take about 21 s on this machine including the package import.

## Verification evidence

`tests/test_measurement_posterior_mean_lowrank.py` (no roadmap fixture; oracles
recomputed in the tests; 23 tests). Problems: a 4 x 5 problem (`m < n`), a
6 x 4 problem with correlated noise and an 8 x 8 problem, with seeded forward
matrices and exponential prior and noise covariances (the definitions are in
the test module).

- Closed risks against independent routes: for every order and both kinds the
  closed risk (4.5) or (4.8) equals the risk of the built map from the
  decomposition `n + tr[P (A - A_ex) C (A - A_ex)']`, which uses the normal
  equations and no eigenpair, and equals `risk_of_matrix`, within a relative
  1.3e-15 on the three problems. It also equals an Eckart-Young optimum of
  dense linear algebra (rank class: the dropped squared singular values of
  `R A_ex Q`, `P = R' R`, `C = Q Q'`; update class: those of `R (Gamma -
  Gamma_post) T`, `T^2 = H Gamma H + H`; test tolerance 1e-9 relative). The
  exact map has risk 5.0, 4.000000000000001 and 8.0 (`n` = 5, 4, 8). The
  printed difference `sum delta^2 (1 + delta^2)(1 - delta^2)` equals the
  difference of the two closed risks (test tolerance 1e-9).
- Table of the 4 x 5 problem (`delta^2` = 17.1943, 4.7233, 0.4610, 0.0423, 0),
  orders 0 to 5: low-rank map 27.4209, 10.2267, 5.5033, 5.0423, 5.0000, 5.0000;
  update 5193.8584, 110.4759, 5.0981, 5.0001, 5.0000, 5.0000; on this problem
  the update is better from the order 2, the number of `delta^2` above one.
- Table of the 8 x 8 problem (`delta^2` = 249.1250, 14.6588, 6.2048, 1.6189,
  0.3369, 0.2105, 0.0351, 0.0014), orders 0 to 8, map and update: 280.1914 and
  15464908.6583; 31.0665 and 3401.0521; 16.4077 and 251.1779; 10.2028 and
  12.2904; 8.5839 and 8.0476; 8.2470 and 8.0094; 8.0365 and 8.0000; 8.0014 and
  8.0000; 8.0000 and 8.0000. Orders 0, 2, 3, 4 and 6 are asserted to the
  printed digits as a regression record.
- Under-resolved counterexample: `G` diagonal with `delta^2` = 5, 1.05, 0.9,
  0.89, 0.88, 0.87 and `Sigma = Gamma = I`: `resolved = 2`, order 1 flagged
  under-resolved, update risk 9.931569 (= 6 + the sum of cubes of the five
  smaller values) below the map risk 10.59, both equal to the Eckart-Young
  optima and to `risk_of_matrix` of the built maps (1e-12).
- Monte Carlo: 20000 seeded draws on the 6 x 4 problem: mean loss 5.4257
  (Monte Carlo standard error 0.0289) against the closed 5.3861 (order 2, map),
  5.3442 (0.0292) against 5.3635 (order 2, update), 4.3000 (0.0219) against
  4.2834 (order 3, map) and 4.0366 (0.0203) against 4.0228 (order 3, update);
  all within 1.4 standard errors, and the closed risk one order lower is more
  than 49 standard errors away, so the window can fail.
- Optimality, map class: the smallest risk of 200 seeded random rank-`r` maps
  is 1.384, 2.731 and 2.231 times the optimum at `r` = 1, 2, 3 (4 x 5 problem;
  the draws are far from the optimum, so this excludes only a gross error); 200
  random rescalings of the directions of the optimum are not below it; the
  perturbation `(P + eps E)(Q + eps F)'` of the optimal factors has an excess
  whose ratio between `eps` = 1e-2 and 1e-3 is 98.8 to 101.9 over 15
  perturbations (the test window is 90 to 110, which a non-stationary point
  would miss).
- Optimality, update class: random `B = X Y'` (200 per order) have risk at
  least 5.83 and 277.3 times the optimum at orders 1 and 2, the optimal `B` has
  risk equal to (4.8) within 2.2e-16 relative, and the perturbation `(K + eps
  E)(K + eps F)'` has the quadratic ratio 98.5 to 101.5. The random and local
  checks are not a proof of global optimality; the Eckart-Young optima above
  are the deterministic check of the value.
- Ties: `G = diag(3, 2, 2, 0.5, 0.1)`, `Sigma = Gamma = I`, order 2: the risk
  of the module's map and of the maps with the tie vector at angles 0, 0.7 and
  pi/2 equals 9.26 within 1e-12 (the maps differ), and a wrong pairing (the
  data vector with the opposite sign) is more than 1 above.
- High contrast: `G = diag(1e6, 0.7, 0.3)`: the maps of order 3 give the exact
  mean `(9.99999999999e-7, 0.469799, 0.275229)` of `y = (1, 1, 1)` within
  1e-13, the closed risk at order 1 is 3.58 and equals `risk_of_matrix` of the
  built map within 1e-10, the update 3.118378. With the same singular values
  rotated by exactly orthogonal rational matrices the maps of order 3 equal the
  rational exact map within 7.8e-12 (test tolerance 1e-9), the closed risk
  is 3.58 within 3.7e-12 and `risk_of_matrix` returns 3.580078 for the order-1 map, whose exact risk
  (rational arithmetic on the float `G`) is 3.58 + 1.1e-11 (test tolerance
  relative 1e-4; the difference is evaluation error, about `eps (1 + delta_1^2)`). A
  six-parameter problem with `delta` = 1e4, 1e2, 1, 1e-2, 1e-7, 1e-9 and
  diagonal `Sigma` and `Gamma` of condition 10: the exact map has risk
  6.00000000044 and the maps of orders 1 and 4 of both kinds lie within 2.5e-10
  relative of their closed risks (tolerance 1e-9, minimum 6 within 1e-8); the
  first form of the risk, which cancels, is 8.9e-7 off the closed risk here.
- Routes: the `delta^2` of one tall (40 x 3) and one wide (3 x 40) problem equal
  the eigenvalues of both Gram matrices `B B'` and `B' B` within 1e-9 of the
  largest and those of `likelihood_informed_subspace_linear`; 150 readings and
  2 parameters take about 0.1 s (the test bound is 5 s) and the full-order map
  equals the dense exact map within 1e-12.
- Full order: the maps of both kinds at order `n` equal the mean of
  `linear_gaussian_posterior` (data space, prior mean seeded, data seeded) to
  at most 6.2e-15 over the three problems (test tolerance 1e-12 relative) and
  the normal-equation map within 1e-12.
- Agreement with the existing subspace: the eigenvalues `delta^2` equal those of
  `likelihood_informed_subspace_linear` to at most 5.1e-13; the directions
  agree up to sign (test tolerance 1e-8); `w' Gamma^-1 w = 1` and `v' Sigma v =
  1` (1e-10); `update_covariance(r)` equals its `posterior_covariance(r)` and
  the update mean its `posterior_mean(data, r)` at every order (test tolerances
  1e-12 and 1e-11). `A_r = sum (1 + delta^2)^-1 w w' G' Sigma^-1` and `v = Sigma^-1
  G w / delta` hold within 1e-12 and 1e-10 (a consistency check inside the
  module, not an independent one).
- Degenerate and invalid input: `G = 0` has two zero triplets and every risk is
  `n`; wrong shapes, a non-positive-definite noise matrix, 201 parameters, 201
  readings, an order out of range, an unknown kind, a non-finite reading and a
  matrix of the wrong shape raise `ValueError`.
- Python 3.12 (pytest): 23 passed. Python 3.11 and 3.13 (unittest): 23 tests OK.
