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

1. **A new module `measurement.posterior_mean_lowrank` (layer 5)**, standard
   library only, that imports `linalg` and `foundations` and leaves
   `measurement.likelihood_subspace` and `inverse.linear_gaussian` unchanged:
   - `posterior_mean_low_rank` and `LowRankMeanBasis`: the triplets
     `(delta_i, w_i, v_i)` of Remark 4, the map of Theorem 4.1
     [EQ-MEAS-FUS-140], the covariance `Gamma_r` and the map `Gamma_r G'
     Sigma^-1` of Theorem 4.2 [EQ-MEAS-FUS-141], the closed risks (4.5) and
     (4.8), the table of risks against the order (`LowRankMeanRisk`), and the
     posterior mean of data for each kind;
   - `LowRankMeanBasis.risk_of_matrix` and `exact_matrix`: the Bayes risk of any
     matrix and the exact posterior-mean map [EQ-MEAS-FUS-142], derived here;
   - the triplets are computed from the `m x m` eigenproblem of
     `S^-1 G Gamma G' S^-T` [EQ-MEAS-FUS-143], derived here from Remark 4.
2. **The two optimality statements are the paper's.** The module implements the
   formulas as printed and the tests check them numerically (below); they are
   not proved here, and the appendix proofs were not read.
3. **One threshold decides every rank question.** A generalized eigenvalue not
   above `1e-12` times the largest is set to zero and its direction dropped;
   risks, maps and counts use the same value. An order above the number of kept
   directions adds nothing.
4. **The order is not chosen for the user.** The paper advises the low-rank
   map when the order is below the number of `delta_i^2` above one and the
   update from that order on; the table reports `under_resolved` and the
   caller chooses.
5. **Not provided:** a nonlinear forward map, a matrix-free operator and a
   non-Gaussian prior or noise law. The routines are dense: at most 200
   parameters and 200 readings, cyclic Jacobi eigensolver, cost cubic in the
   sizes. A non-zero prior mean is handled by centring the data.

## Consequences

- `LikelihoodInformedSubspace.posterior_mean(data, rank)` of ADR-0255 is the
  update of Theorem 4.2, so that mean is the optimal element of its class
  (agreement within 1e-11 in the tests); the sentence of ADR-0255 stays a
  record of its time.
- The update has a risk with high powers of the `delta_i` and is far worse
  than the low-rank map for an under-resolved order: on the 8 x 8 problem of the
  tests the risks at order 1 are 31.07 (map) and 3401.05 (update) against the
  exact value 8.
- When two kept eigenvalues are equal the map of a rank that splits the tie
  depends on the eigensolver; the risk does not.
- A Bayes risk is an average over the prior and the noise of the model, not a
  guarantee for one data set, and it is in the norm of the posterior precision,
  which weights the directions the data determine well.
- The tests take about 16 s on this machine after the package import.

## Verification evidence

`tests/test_measurement_posterior_mean_lowrank.py` (no roadmap fixture; oracles
recomputed in the tests; 15 tests). Problems: a 4 x 5 problem (`m < n`), a
6 x 4 problem with correlated noise and an 8 x 8 problem, with seeded forward
matrices and exponential prior and noise covariances (the definitions are in
the test module).

- Closed risks against an independent route: for every order and both kinds the
  closed risk (4.5) or (4.8) equals the risk of the built map from the
  decomposition `n + tr[P (A - A_ex) C (A - A_ex)']`, which uses the normal
  equations and no eigenpair, and equals `risk_of_matrix`, within a relative
  8e-15 on the three problems (largest 7.99e-15). The exact map has risk 4.999999999999999,
  4.000000000000006 and 7.999999999999969 (`n` = 5, 4, 8). The printed
  difference `sum delta^2 (1 + delta^2)(1 - delta^2)` equals the difference of
  the two closed risks (test tolerance 1e-9).
- Table of the 4 x 5 problem (`delta^2` = 17.1943, 4.7233, 0.4610, 0.0423, 0),
  orders 0 to 5: low-rank map 27.4209, 10.2267, 5.5033, 5.0423, 5.0000, 5.0000;
  update 5193.8584, 110.4759, 5.0981, 5.0001, 5.0000, 5.0000; the update is
  better from the order 2, the number of `delta^2` above one.
- Table of the 8 x 8 problem (`delta^2` = 249.1250, 14.6588, 6.2048, 1.6189,
  0.3369, 0.2105, 0.0351, 0.0014), orders 0 to 8, map and update: 280.1914 and
  15464908.6583; 31.0665 and 3401.0521; 16.4077 and 251.1779; 10.2028 and
  12.2904; 8.5839 and 8.0476; 8.2470 and 8.0094; 8.0365 and 8.0000; 8.0014 and
  8.0000; 8.0000 and 8.0000. Orders 0, 2, 3, 4 and 6 are asserted to the
  printed digits as a regression record.
- Monte Carlo: 20000 seeded draws on the 6 x 4 problem: mean loss 5.4257
  (Monte Carlo standard error 0.0289) against the closed 5.3861 (order 2, map),
  5.3442 (0.0292) against 5.3635 (order 2, update), 4.3000 (0.0219) against
  4.2834 (order 3, map) and 4.0366 (0.0203) against 4.0228 (order 3, update);
  all within 1.4 standard errors, and the closed risk one order lower is more
  than 49 standard errors away, so the window can fail.
- Optimality, map class: the smallest risk of 200 seeded random rank-`r` maps
  is 1.384, 2.731 and 2.231 times the optimum at `r` = 1, 2, 3 (4 x 5 problem);
  200 random rescalings of the directions of the optimum are not below it; the
  perturbation `(P + eps E)(Q + eps F)'` of the optimal factors has an excess
  whose ratio between `eps` = 1e-2 and 1e-3 is 98.8 to 101.9 over 15
  perturbations (the test window is 90 to 110, which a non-stationary point
  would miss).
- Optimality, update class: random `B = X Y'` (200 per order) have risk at
  least 5.83 and 277.3 times the optimum at orders 1 and 2, the optimal `B` has
  risk equal to (4.8) within 4.3e-15, and the perturbation `(K + eps E)(K +
  eps F)'` has the quadratic ratio 98.5 to 101.5. These are checks at random
  points and at the neighbourhood of the optimum, not a proof of global
  optimality.
- Full order: the maps of both kinds at order `n` and at the number of kept
  directions equal the mean of `linear_gaussian_posterior` (data space, prior
  mean seeded, data seeded) to at most 3.1e-13 over the three problems (test
  tolerance 1e-12 relative) and the normal-equation map within 1e-12.
- Agreement with the existing subspace: the eigenvalues `delta^2` equal those of
  `likelihood_informed_subspace_linear` to at most 1.7e-13; the directions
  agree up to sign (test tolerance 1e-8); `w' Gamma^-1 w = 1` and `v' Sigma v =
  1` (1e-10); `update_covariance(r)` equals its `posterior_covariance(r)` and
  the update mean its `posterior_mean(data, r)` at every order (test tolerances
  1e-12 and 1e-11). `A_r = sum (1 + delta^2)^-1 w w' G' Sigma^-1` and `v = Sigma^-1
  G w / delta` hold within 1e-12 and 1e-10.
- Degenerate and invalid input: `G = 0` keeps no direction and every risk is
  `n`; wrong shapes, a non-positive-definite noise matrix, 201 parameters, an
  order out of range, an unknown kind, a non-finite reading and a matrix of the
  wrong shape raise `ValueError`.
- Python 3.12 (pytest): 15 passed. Python 3.11 (unittest): 15 tests OK.
