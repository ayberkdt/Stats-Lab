# ADR-0230: Bounded mixtures, a Graeco-Latin square of order 12 and crossover designs with random subject effects

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

Work package 07 of the measurement roadmap covers classical designs of
experiments. Three items were still open. `measurement.design.factorial.mixtures` fits Scheffe
polynomials on the simplex and `measurement.design.blocking.incomplete_blocks` lists the extreme vertices
of a region with lower and upper bounds, but a design on such a region could
not be fitted in pseudo-components, and the vertex construction had no
independent check. `measurement.design.blocking.incomplete_blocks` and `measurement.design.blocking.crossover` build
Graeco-Latin squares for primes and the prime powers 4, 8 and 9 only, so no
square of a composite order such as 12 existed. `measurement.design.blocking.crossover` and
`measurement.design.blocking.kenward_roger` estimate crossover effects with fixed subject effects
only, although the subjects of a trial are usually a random sample.

## Decision

1. **New module `measurement.design.blocking.mixture_crossover`**, standard library only,
   importing `stats.inference.regression.mixed_models` through `uncertis.stats.inference` and the
   existing design modules without editing them:
   - `to_pseudo_components`, `from_pseudo_components`: the lower
     pseudo-components `x'_i = (x_i - L_i) / (1 - L)` and their inverse
     [EQ-MEAS-DOE-060];
   - `pseudo_coefficient_map`, `fit_scheffe_bounded`: the exact rational
     matrix `M` with `beta_actual = M beta_pseudo` for the linear, quadratic,
     special cubic and full cubic models, and the fit in both coordinate
     systems with the discrepancy of the mapped and the direct coefficients
     [EQ-MEAS-DOE-061];
   - `enumerate_vertices_bruteforce`, `bounded_mixture_candidates`: every
     vertex from every choice of `q - 1` active bound constraints in exact
     arithmetic, compared with `extreme_vertices`, mapped to
     pseudo-components, and the candidate set (vertices, facet centroids,
     overall centroid) checked to support the model [EQ-MEAS-DOE-062];
   - `graeco_latin_square`, `graeco_latin_direct_product`,
     `prime_power_factors`, `count_graeco_latin_pairs`: a Graeco-Latin square
     of any order whose prime-power factors are all built by `measurement.design.mols`
     and at least 3 (12 = 3 x 4, 15, 20, 21, 24, 28, 35), by the direct
     product of orthogonal pairs, with every symbol pair counted
     [EQ-MEAS-DOE-063];
   - `analyze_crossover_random_subjects`, `compare_with_fixed_subject_ls`,
     `subject_mean_spread`: the crossover model with a random subject
     intercept fitted by the REML (or ML) mixed model, its comparison with
     the exact fixed-subject least squares of `measurement.design.blocking.kenward_roger`, and the
     exact check of the condition under which the two agree
     [EQ-MEAS-DOE-064].
2. **Refusals instead of guesses.** Orders that are 2 modulo 4 (6, 10, 14,
   ...) are refused with the reason that the factor 2 has no orthogonal pair,
   so the product does not apply, and that no other construction is
   implemented here; for order 10 this is the stated reason and nothing is
   claimed about its existence, and for order 6 the message quotes the
   classical nonexistence result without re-deriving it. Orders whose
   prime-power factor is not built (16, 25) are refused as not constructed. A
   bounded region whose lower bounds sum to one, a row below a lower bound or
   above an upper bound, more than six components for the exact map and more
   than eight for the brute-force enumeration are refused.
3. **Derived here.** The pseudo-component coefficient map, the product
   construction and the equality of the random-subject and fixed-subject
   estimates are derived here (the arguments are in the registry records) and
   checked by independent routes in the tests; the Scheffe models and the
   mixed model are those already in the library.
4. **The identity is stated with its condition.** The random-subject
   estimates equal the fixed-subject least-squares ones when every subject has
   the same mean of every coded effect column (a Williams design without
   carryover). With first-order carryover in the model the subject means
   depend on the last treatment, the spread is `2 / t` for a replicated
   Williams design of `t` treatments, and the estimates differ; the fit
   records the exact spread and a `subject_balanced` flag so the condition is
   read, not assumed.

## Consequences

- A mixture experiment with component bounds can be fitted in
  pseudo-components, the better-conditioned coordinates, and the
  original-scale coefficients follow by an exact map; the candidate set is
  checked against an enumeration that does not share the construction.
- A blocked experiment with 12 rows, columns and two treatment classes has a
  Graeco-Latin square; orders 10 and 14 remain unavailable, and nothing is
  claimed about whether squares of those orders exist.
- A crossover trial with random subjects has an analysis with Satterthwaite
  degrees of freedom. In a balanced design without carryover it reproduces
  the fixed-subject estimates and covariance factors, so the choice between
  fixed and random subjects changes the inference only through the
  degrees of freedom and the treatment of subjects as a sample; with carryover
  the estimates use between-subject information and differ.
- The coefficient map does not carry standard errors, and the carryover model
  has no first-period carryover, no interaction and no second-order terms in
  the mixed-model fit (the exact fixed-subject analysis of
  `measurement.design.blocking.kenward_roger` has second order).
- Split-plot optimal design, non-regular aberration, partially balanced block
  designs, inter-block information beyond balanced incomplete blocks,
  Graeco-Latin squares of orders 10 and 14, DOE plots and NIST parity examples
  beyond FX-07-NIST-EDDY and the sonoluminescent study remain open in work
  package 07.

## Verification evidence

`tests/test_design_bounded_mixture_crossover.py` (28 tests, about 18 s; the
roadmap names no fixture for these tools, so no test carries an `FX-`
identifier and the oracles are named in the module docstring of the test):

- Pseudo-components (EQ-MEAS-DOE-060): the transformation equals a rational
  recomputation to 1e-12, the round trip returns the rows to 1e-14, the image
  of the extreme vertices equals the vertices of the pseudo-component region
  found by an enumeration written again in the test on six regions.
- Coefficient map (EQ-MEAS-DOE-061): the linear map equals the closed form
  `(delta_ik - L_k) / (1 - L)` exactly for two, three and four components; the
  mapped model equals the pseudo-component model exactly at off-lattice
  rational points for the linear, quadratic (3, 4), special cubic (3, 4) and
  cubic (3, 4) models, and the inverse map is exact. On the region
  `[0.1, 0.6] x [0.2, 0.7] x [0.1, 0.5]` (6 vertices, 13 candidate points) the
  noise-free quadratic fit recovers the coefficients to 3.6e-15, the mapped
  coefficients equal the fit in the original components to 1.2e-14 (fitted
  values 8.9e-16); a noisy fit equals an exact rational least-squares solve to
  2.9e-14 (mapped) and 4.9e-14 (direct). In the noise-free case the pseudo
  coefficient 6 of the term `x_1 x_2` becomes 16.6667 in the original
  components.
- Vertices (EQ-MEAS-DOE-062): the brute-force enumeration equals the
  enumeration written again in the test and `extreme_vertices` on eight
  regions (6, 3, 6, 3, 9, 18, 2 and 60 vertices for three to six
  components), the hand-counted regions (edge midpoints, six permutations of
  (0, 2/5, 3/5), three corners (0.8, 0.1, 0.1), a point, an empty region), and
  the candidate set supports the quadratic model on the first region while a
  segment is reported as not supporting it.
- Graeco-Latin squares (EQ-MEAS-DOE-063): order 12 has 144 distinct symbol
  pairs, each once, with Latin rows and columns (counted with
  `collections.Counter`); the cells equal `4 a + b` with the order-3 and
  order-4 pairs of `measurement.design.mols`; orders 15, 20, 21, 24, 28 and 35 give 225,
  400, 441, 576, 784 and 1225 distinct pairs; exchanging two Greek symbols of
  the order-12 square leaves 142 distinct pairs; orders 2, 6, 10, 14, 18 are
  refused with the reason (the message for 6 adds the nonexistence result,
  quoted) and 16 is refused as not constructed.
- Crossover (EQ-MEAS-DOE-064): five Williams designs without carryover (t = 3,
  4, 5, one or two replicates) give differences from the exact rational
  fixed-subject fit of at most 2.2e-16 (direct effects), 1.1e-16 (period
  effects), 3.6e-14 (mean) and 5.6e-17 (covariance factors), residual variance
  to 7.9e-11, and equal a dense generalized least-squares solve to a relative
  3.7e-15; subject standard deviations 0, 0.05 and 10 with REML and ML agree to
  5.6e-17 (the first two on the variance boundary); with carryover the spread
  is 2/3, 1/2 and 2/5 for t = 3, 4, 5, the direct effects differ by 0.0164 and
  the carryover effects by 0.0655 for t = 4 while the mixed fit still equals
  the dense generalized least-squares solution (relative 7.5e-16); the seeded
  type I error of the test of `tau_0 - tau_1` is 7 of 160 = 0.0438 (MCSE
  0.0172), the same 7 replications as the exact fixed-subject t test, with
  Satterthwaite degrees of freedom within 5.9e-6 of the residual 20.
