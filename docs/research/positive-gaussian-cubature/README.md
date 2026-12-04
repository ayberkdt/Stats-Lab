# Optimal and scalable positive Gaussian cubature: programme note

Status on 2026-12-04. WP1 and WP2 are closed, and WP4 has a first result that is integrated
into the library (`probstat.measurement.positive_gaussian_rule`, ADR-0394). WP3 and
WP5–WP7 are not started. Every statement carries one of these labels:

- **Known result**
- **Independent rediscovery**
- **Alternative proof**
- **Generalisation**
- **Conjecture**
- **Numerically verified**
- **Analytically proved**
- **Formally verified**
- **Potentially novel — literature verification incomplete**

Absence from the sources read is never taken as novelty.

## 1. Results register

| # | Statement | Label | Where |
|---|---|---|---|
| R1 | A rule with non-negative weights that reproduces the fourth moments of `N(0, I_d)` has a node with at least `(d+2)/3` non-zero coordinates | Formally verified. Generalisation of the necessity half of Bajnok (2007, Thm 3; sphere measure, orbit unions), which must be cited | `PositiveRuleSparsity.dense_node_needed` |
| R2 | Order-`2m` form of R1: `s^(m−1) ≥ (d+2)(d+4)…(d+2m−2)/(2m−1)!!` | Analytically proved (power-mean inequality; paper) and checked on the library's rules (tests). Generalisation of R1. Potentially novel — literature verification incomplete | `positive_cubature` module docstring, `positive_rule_min_support` |
| R3 | A sign- and permutation-closed node set carrying a non-negative rule exact for the fourth moments has `≥ 2^d + 2d` points (`d ≥ 3`) | Formally verified. Not found in the sources read (§4); potentially novel — literature verification incomplete | `PositiveRuleSymmetric.card_ge` |
| R4 | Stroud 5-3, rescaled to `N(0, I_d)`, is positive and exact to degree 5 for every `d ≥ 3`, so `2^d + 2d` is the exact minimum | Formally verified (the rule is a known result) | `PositiveRuleSymmetricOptimal.min_card_eq` |
| R5 | Symmetrisation of weights (Lemma S); `d = 2`: minimum 9 for `P_≤4`, 8 for the fourth moments alone; classification of the minimal rules (`d ≥ 3`: only Stroud's nodes, radii and orbit weights); the `D_4` root system satisfies the fourth moments only | Analytically proved (paper), symbolically checked, independently reviewed | formal-verification note §C3c, `check_minimal_classification.py` |
| R6 | The exact weights on Stroud's nodes are Stroud's plus `span{χ_T : |T| ≥ 5}` (`≥ 6` at degree 5), cut down by positivity | Conjecture (rank computation for `d ≤ 6`) | §C3c |
| R7 | Positive degree-5 rules with `2^(r+1) + 2d` points from Sidon-set codes (44, 146, 280, 1064 at `d = 6, 9, 12, 20`) | Known construction (Victoir 2004; Kuperberg 2006, Thm III.1). The counts for `6 ≤ d ≤ 11` are below Kuperberg's BCH counts as read through a summary. Numerically verified, and exact by the orthogonal-array argument | §3.1 |
| R8 | Positive degree-7 rules from orbits of equal magnitude on 3-designs, with strength-6 sign arrays and a radius cap of 6 (137, 915, 2 697, 12 752 points at `d = 6, 9, 12, 20`; projections of a larger stored rule where they have fewer points) | Method known (Victoir's orbit-subsampling idea; Nozaki–Sawa extensions read as abstracts). The specific rules and counts are new to this library; whether they are new to the literature is unchecked. Numerically verified | §3.2 |
| R9 | No positive degree-9 rule exists among unions of equal-magnitude orbits (`k = 1..4, d`) and mixed pairs and triples | Numerically verified (LP over a grid; not a proof) | §5, `check_degree9_orbit_families.py` |

## 2. How the proofs feed the algorithms

1. **R1/R2 decide which node shapes can be positive at all.** A Smolyak grid of level `L`
   built from Gauss–Hermite rules has nodes with at most `L` non-zero coordinates. The
   library's fully symmetric degree-5 rule has nodes with at most two, and its degree-7
   rule at most three. By R1/R2 these cannot be positive once the bound exceeds their
   support:
   - degree 5 from `d = 5` (the stored rule's axis weight `(4 − d)/(2(d+2)²)` changes sign
     at exactly that dimension; the test `test_predicts_the_sign_of_the_fifth_degree_rule`
     checks this for `d = 2..11`);
   - degree 7 from `d = 9`.

   Hence every positive rule needs **dense nodes**. The cheapest dense nodes are cube
   points `ρ s`, `s ∈ {±1}^d`, and blocks of designs.
2. **R3/R4 show that full symmetry is too expensive.** With full symmetry the dense cube
   orbit has `2^d` points, and no positive symmetric rule beats `2^d + 2d`. So symmetry must
   be broken: keep the symmetric *moment structure* and replace the sign orbit by a subset.
3. **R6 (the Walsh freedom) says which subsets keep the moments.** On cube points a
   monomial is `ρ^|α| χ_T(s)`, so the subset must make `χ_T` average to zero for
   `1 ≤ |T| ≤ degree`. That is an orthogonal array of strength `degree`. With negation
   symmetry, strength `degree − 1` suffices; that strength comes from a binary code whose
   generator columns `(1, v_i)` have no even zero sum of size `≤ degree − 1`.
4. **R5 (classification) says where the degree-5 optimum sits.** Theorem C forces Stroud's
   radii and orbit weights, so the degree-5 rule keeps them and only thins the cube. At
   `d = 20` the proved symmetric minimum `2^d + 2d = 1 048 616` drops to 1064 points.
5. **R2 at order 6 selects the degree-7 orbits.** With orbits of supports `k ∈ {1, 2, d}`
   only, the six class equations force a negative axis contribution for `d ≥ 9` (the same
   threshold as R2 with `s = 3`). The search therefore needs orbits of support near `d/3`
   or more: all triples, Hadamard 3-designs (block size `d/2`), or Steiner quadruple
   systems.

## 3. WP4 results (positive rules, integrated)

API: `positive_gaussian_rule(dimension, degree)` (degree 3, 5 or 7) returns a
`PositiveRule`. `positive_cubature_expectation` and `positive_cubature_transform` place
it on `N(m, P)`. `positive_rule_min_support` evaluates R2.

**Benchmark.** `python benchmarks/positive_cubature.py` writes
`benchmarks/results/positive_cubature.json`, measured on 2026-12-04 on one Windows
machine with Python 3.12 and NumPy 2.2.6.
- **Integrands.** Seven integrands with closed-form expectations (listed in the script).
  The five smooth ones are `exp`, `cos`, `bump`, `prodcos` and `quadexp`. `abs` is not
  smooth, and `poly+1` is one degree above exactness.
- **Stability.** For 200 random smooth maps `R^d → R^3`, the benchmark checks whether
  the propagated covariance has a negative eigenvalue.
- **Equal budget.** Two kinds of comparison:
  - Monte Carlo and scrambled Sobol with the same number of points as the positive
    rule (RMS over 40 replicates);
  - the other deterministic rules at the same polynomial degree. Their point counts
    differ (see the figure).
- **Timing and memory.** Times and memory are for a cold build, in separate runs.
  The positive and fully symmetric rules are pure Python. The Smolyak grid is a NumPy
  re-implementation of `uq.sparse_grid_rule`, whose node counts agree with the library
  for `d ≤ 10`. Build times therefore compare implementations as well as methods.

`tools/build_figures.py` builds the figures and `tables/benchmark.md`. That file holds
the full tables: one row per rule, and the per-integrand errors against Monte Carlo and
Sobol.

![Points against dimension](figures/points_by_dimension.png)

*Points of every rule exact for degree 5 (a) and degree 7 (b) against the dimension.
Dashed: Möller's lower bound for any rule of that degree (as quoted by Hinrichs and
Novak, 2007, eq. (1)). Stroud 5-3 is the smallest positive rule closed under signs and
permutations (R4); it is drawn while `2^d ≤ 2^13`. Log scale.*

![Noise gain against dimension](figures/noise_gain_by_dimension.png)

*Noise gain `sqrt(Σ w_i²)`: the standard deviation of the estimate when each evaluation
carries independent unit noise. For non-negative weights summing to one it is at most
one. Stroud 5-3 is not drawn; it lies on the positive curve (0.10 to 0.22). Log scale.*

### 3.1 Degree five

| d | Positive | Smolyak (level 2) | Fully symmetric | Stroud 5-3 | Lower bound |
|---:|---:|---:|---:|---:|---:|
| 6 | 44 | 85 | 73 | 76 | 43 |
| 9 | 146 | 181 | 163 | 530 | 91 |
| 12 | 280 | 313 | 289 | 4 120 | 157 |
| 20 | 1 064 | 841 | 801 | — | 421 |

- **Points.** Fewer than Smolyak and the library's fully symmetric rule at `d = 6, 9,
  12`, with all weights positive. At `d = 6` the count is one above Möller's bound. At
  `d = 20` the positive rule needs 1 064 points against 841 (Smolyak) and 801
  (symmetric). The Sidon-set code needs `2^(r+1) = 1 024` sign rows there; this is a
  loss in point count.
- **Stability (measured gain).**
  - The positive rule has weight L1 norm 1 and noise gain 0.22, 0.14, 0.10 and 0.056 at
    `d = 6, 9, 12, 20`, and no covariance failure in 200 maps.
  - Smolyak has its smallest weight between −2.5 and −9.5, L1 norm between 61 and 761,
    and noise gain between 17 and 194. Its propagated covariance is indefinite for 93,
    84, 86 and 100 of the 200 maps.
  - The fully symmetric rule (L1 norm 1.4 to 2.3) had no covariance failure.
- **Accuracy (worst of the five smooth integrands).**
  - Positive: 0.038, 0.15, 0.16, 0.73.
  - Smolyak: 4.3, 25, 154, 5 400.
  - Fully symmetric: 0.41, 0.88, 2.6, 21.
  - The large errors are all on `quadexp` (and `bump` for Smolyak), where negative
    weights meet a peaked integrand. On `exp` and `cos` all three rules agree within a
    factor of two.
- **Against Sobol at the same N.**
  - The positive rule is more accurate on 5, 3, 2 and 1 of the six integrands at
    `d = 6, 9, 12, 20`, and on 4 or 5 of six against plain Monte Carlo.
  - At `d = 12` and `d = 20`, Sobol is more accurate on `bump`, `prodcos`, `quadexp` and
    `abs` (and at `d = 20` also on `cos`).
    Degree-5 exactness is worth most for smooth, low-frequency integrands in moderate
    dimension.
- **Cost.**
  - Build at most 0.011 s and 1.05 MB peak (d = 20); nodes and weights 0.18 MB.
  - Evaluation of one integrand takes 0.06–0.21 ms, proportional to `N` as for every
    rule.

### 3.2 Degree seven

| d | Positive | Smolyak (level 3) | Fully symmetric | Lower bound |
|---:|---:|---:|---:|---:|
| 6 | 137 | 389 | 244 | 124 |
| 9 | 915 | 1 177 | 852 | 348 |
| 12 | 2 697 | 2 649 | 2 072 | 752 |
| 20 | 12 752 | 11 561 | 9 960 | 3 120 |

- **Points.**
  - Fewer than Smolyak at `d = 6` (137 against 389) and `d = 9` (915 against 1 177).
  - About equal at `d = 12` (2 697 against 2 649).
  - More at `d = 20` (12 752 against 11 561).
  - The fully symmetric rule, which has negative weights, has fewer points from
    `d = 9`.
- **Projections.** The rules at `d = 9, 11, 13, 14, 15, 17, 18, 19` are projections of
  the stored rule of a larger dimension. A projection had fewer distinct points than the
  search's own rule: 915 against 947 at `d = 9`, 2 323 against 2 565 at `d = 11`, and
  5 605 against 6 410 at `d = 13`. The search is therefore not optimal, even within its
  families.
- **Stability.**
  - Positive: noise gain 0.15, 0.059, 0.042 and 0.0099.
  - Smolyak: noise gain 39, 128, 299 and 1 360, smallest weight −30 to −1 222.
  - No method had a covariance failure at degree 7 in these 200 maps.
- **Accuracy (worst smooth integrand).**
  - Positive: 0.059, 0.089, 0.41, 0.28.
  - Fully symmetric: 0.021, 0.077, 0.12, 0.27.
  - Smolyak: 3.7, 31, 258, 14 000.
  - The fully symmetric rule's worst case is better than the positive rule's from
    `d = 6` to `d = 12`; both worst cases are `quadexp`.
  - Over all six integrands, the positive rule is more accurate than the fully symmetric
    rule on five (all but `quadexp`) at `d = 6, 9, 12`, and on three at `d = 20`.
- **Against Sobol at the same N.** More accurate on 5, 5, 3 and 2 of six integrands.
- **Cost.**
  - Build: 0.0015 s at `d = 6`; 1.4 s and 11 MB peak at `d = 20` (pure Python: 12 752
    points of 20 coordinates), against 0.39 s and 8.3 MB for the NumPy Smolyak grid.
  - Storage: nodes and weights take 2.1 MB at `d = 20`.

### 3.3 Degree nine

- **No positive rule.** No positive degree-9 rule was found (R9, §5), so none is
  integrated.
- **Smolyak level 4.** 1 433, 5 965 and 17 217 points at `d = 6, 9, 12`. Noise gain is
  77, 349 and 1 040. The propagated covariance fails for 28, 16 and 18 of the 200 maps.
- **Library rule.** The library's `ninth_degree_rule` (`d ≤ 6`) has 429 points, a
  smallest weight of −0.031 and no failures.
- **Positive options.**
  - The tensor Gauss–Hermite rule (`5^d`) is positive but has 15 625 points at `d = 6`.
  - A Carathéodory basic solution can have up to 1 897 pairs at `d = 6`.
  - Neither beats Smolyak's count.
- **Result.** At degree 9 there is no measurable improvement to report.

### 3.4 Summary of gains and losses

- **Measured gains.**
  - Positive weights and a bounded noise gain at every dimension and degree. Compared
    with Smolyak's noise gain, the reduction is a factor of 75 to 3 400 at degree 5 and
    250 to 140 000 at degree 7.
  - Positive weights remove the indefinite propagated covariances: Smolyak's degree-5
    covariance was indefinite in 84–100 of 200 maps.
  - Fewer points than Smolyak for `d ≤ 12` at degree 5 and `d ≤ 9` at degree 7.
- **Losses.**
  - More points than Smolyak and the fully symmetric rules at `d = 20`, both degrees.
  - At degree 7 and `d = 20`, build time 3.6 times and peak memory 1.4 times those of
    the NumPy Smolyak grid.
  - Accuracy on `quadexp` worse than the fully symmetric rule at degree 7.
  - No degree-9 rule.
  - Scrambled Sobol at the same `N` is more accurate on most integrands at `d = 20`.

## 4. Literature register (WP2)

Access levels:
- **FULL**: body read;
- **SUMMARY**: an HTML rendering read through a summariser, not verbatim;
- **ABSTRACT**;
- **SNIPPET**: search snippet;
- **NONE**: not accessible.

Raw extraction notes were kept outside the repository; this table records what they
say.

| Source | Access | What it gives | Relation |
|---|---|---|---|
| Hinrichs, Novak, *Cubature formulas for symmetric measures in higher dimensions with few points*, Math. Comp. 76 (2007); arXiv math/0509101 | FULL | p. 1, eq. (1): Möller's bounds `N(5,d) ≥ d²+d+1`, `N(7,d) ≥ (d³+3d²+8d)/3`; p. 3, eq. (8): Lu–Darmofal `d²+3d+3` for the Gaussian | lower bounds used in §3; no `B_d`-invariant bound |
| Meng, Luo, *Constructing cubature formulas of degree 5 with few points*, JCAM 237 (2013); arXiv 1111.5094 | FULL | degree 5, `n²+5n+3` (cube), `n²+3n+3` (spherically symmetric); Möller's bound `n²+n+1` | not `B_d`-invariant |
| Mysovskikh 1968, Dokl. 178 | FULL (scan) | minimal-node construction | classical |
| Bajnok, *Orbits of the hyperoctahedral group as Euclidean designs*, J. Algebraic Combin. 25 (2007); arXiv 2406.04023 | SUMMARY | Thm 3: two orbits of `e_1+…+e_k` on spheres give a 5-design iff `k₁ < (n+2)/3 < k₂`; Cor. 9: tight designs of size 14, 26, 48 | same threshold as R1 (sphere measure) |
| Bajnok, *On Euclidean t-designs*, arXiv 1512.02981 | SUMMARY | Delsarte–Seidel bound; lifting construction | context |
| Kuperberg, *Numerical cubature using error-correcting codes*, SIAM J. Numer. Anal. 44 (2006); arXiv math/0402047 | SUMMARY | Thm III.1: degree-5 rules with `2^k + 2n` points on the sphere, `R^n` (Gaussian) and the ball, `k` from extended BCH codes | the degree-5 method of R7 |
| Victoir, *Asymmetric cubature formulae with few points in high dimension for symmetric measures*, SIAM J. Numer. Anal. 42 (2004) | NONE (SIAM 403; no open copy) | known only from secondary descriptions: orthogonal arrays in place of orbits | the method of R7, R8; its counts were not compared |
| Nozaki, Sawa, arXiv 1204.1779 and 2505.12829 | ABSTRACT | Victoir's method with regular t-wise balanced designs and with multi-level orthogonal arrays; equal-weight Gaussian 5-designs with `O(d⁴)` points; existence `O(d^(t−1))` | the closest line of work to R8; full text unread |
| Lu, Darmofal, SIAM J. Sci. Comput. 26 (2004) | NONE | `d²+3d+3` degree-5 Gaussian rule (second-hand); weight signs for all `d` unknown | a reconstruction (simplex + midpoints) was positive only at `d = 6` (57 points), not at `d = 9, 12, 20` |
| Genz, Keister, JCAM 71 (1996) | NONE | fully symmetric nested rules (second-hand: negative weights in the 1-D family) | not compared |
| Jia, Xin, Cheng, Automatica 49 (2013) | SNIPPET | the `2d²+1` fifth-degree rule | the library's `fifth_degree_rule` has the same count |
| Hayakawa, *Monte Carlo cubature construction*, arXiv 2001.00843 | SUMMARY | random candidates + LP basic solution give a positive rule with at most `dim + 1` points | the Carathéodory route (§5) |
| Litterer, Lyons, Ann. Appl. Probab. 22 (2012) | SUMMARY | recombination to `n + 1` points | Carathéodory route |
| Glaubitz, IMA J. Numer. Anal. (2023), arXiv 2108.02848 | SUMMARY | positive least-squares cubature for large `N` on bounded domains | bounded domains only |
| Cohen, Migliorati, SMAI JCM (2017), arXiv 1608.00512 | SUMMARY | Christoffel sampling density for weighted least squares | Christoffel route (§5) |
| Möller 1976, 1979; Stroud 1971; Lyness 1965 (all four papers); Cools–Haegemans; Noskov–Schmid 2004; Cools 1997; Cools ECF | NONE | — | inaccessible; Lyness 1965 *Limits…* is the most relevant unread source for R3 |

## 5. Failed experiments and negative results

- **Degree 9.** No positive combination of the degree-7 orbit families plus mixed pairs
  and triples exists on a fine grid. The minimal L1 residual is 0.025 (`d = 6`), 0.268
  (`d = 9`) and 0.460 (`d = 12`). The degree-8 patterns `3+1` and `2+2` have different
  Gaussian moments (15 and 9), so a positive rule needs dense orbits with two magnitudes.
  Subsampling such orbits needs designs on magnitude patterns, which were not built.
  Positive degree-9 rules do exist (tensor Gauss–Hermite `5^d`; the Carathéodory bound).
  They were not competitive at these dimensions (§3.3).
- **Simplex rule at degree 5.** The structure origin + `±r a_i` (simplex vertices) +
  `±s b_ij` (normalised midpoints), `d²+3d+3` points, has a positive solution at `d = 6` in
  a radius scan. It has none at `d = 9, 12, 20`. This does not test Lu–Darmofal's actual rule,
  which was not read.
- **Carathéodory / Christoffel compression.** A basic solution of the moment LP has up to
  as many points as there are moments. Even after central symmetry that is
  `Σ_{k even ≤ p−1} C(k+d−1, d−1)`: 1 897 pairs at `d = 6` for degree 9, against 1 433
  Smolyak points; 9 066 constraints at `d = 20` for degree 5, against the 1 064-point
  orthogonal-array rule. With these counts compression cannot beat the structured rules,
  so it was not integrated.
- **A pruning rule in the degree-7 search was wrong.** The first version of
  `build_positive_gaussian_rules.py` skipped orbit combinations with fewer unknowns than
  the seven equations. At `d = 20` it reported 52 129 points. The combination origin +
  cube + Steiner quadruple system + cube has a solution with zero origin weight, and the
  six-unknown rule cube + SQS + cube has 12 752 points. Overdetermined combinations are
  now solved too. Every dimension was searched again: only `d = 8` (353 → 352), `d = 14`
  (7 009 → 7 008) and `d = 20` changed.
- **A first degree-7 search without a radius cap** returned an axis orbit at radius 11.1
  with weight `5e−7` (`d = 12`). The stored rules cap every node at radius 6.

## 6. Open problems

- Lean: `d = 2` (R5) and the classification (Theorem C); R2 for `m ≥ 3`.
- Prove or refute R6.
- Read Victoir (2004), Lyness (1965), Möller (1979) and Nozaki–Sawa (2025) in full, and
  compare counts.
- Degree 9: designs on two-magnitude patterns, or a proof that the orbit families of §5
  cannot work.
- Smaller strength-6 sign arrays. The `d = 20` rule is cube + SQS + cube, with
  `2 · 4 096 + 4 560` points. A nonlinear array with fewer than 3 500 rows would bring it
  below Smolyak's 11 561. The linear minimum is `2^12`, since `A(20, 8) = 256`; this is
  classical and was not checked here.
