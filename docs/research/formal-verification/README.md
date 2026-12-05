# Formal verification of five ADR claims (Lean 4 + Mathlib)

Date: 2026-12-04. Lean `v4.33.1`, Mathlib `v4.33.1`. Sources: `formal/StatsLabFormal/*.lean`;
numerical cross-checks against the library: `formal/scripts/check_*.py`.

This note records what was proved, under which hypotheses, and what is still open. In the
status column:

- **Lean**: a machine-checked proof with no `sorry`, using only the standard axioms
  (`formal/AxiomAudit.lean` prints them).
- **Paper**: a proof written in this note but not formalised.
- **Numerical**: checked numerically only.

| ADR | Claim | Status | Where |
|---|---|---|---|
| 0319 | The 2-D rule exact to degree 9 follows from the nine reduced equations, for any weights | Lean | `CubaturePlane.plane21_exact` |
| 0319 | The stored 20-point rule `ninth_degree_rule(2)`: closed form, exact to degree 9, positive weights, not exact in degree 10 | Lean (closed form); Numerical (the floats agree with it) | `S20.*`, `check_cubature_family.py` |
| 0319 | A 21-point rule with positive weights in `Q(√33, √3)`, exact to degree 9 | Lean | `T6.*` |
| 0319 | `gm i` are the moments of `N(0,1)`; the rules integrate `∫ x^i y^j dN(0,I₂)` exactly | Lean | `GaussianMoments.*` |
| 0319 | Decision 3, "a mixed orbit is needed" and "an orbit with ≥ 4 non-zero entries is needed" | Lean | `CubatureStructure.*` |
| 0319 | A one-parameter family of 21-point solutions containing both rules | Paper (derivation) + Numerical (positivity range) | §C2 |
| 0319 | A positive-weight rule exact for the 4th moments needs a node with ≥ (d+2)/3 non-zero coordinates; fully symmetric ones need ≥ 2^((d+2)/3) nodes | Lean (sparsity) + Paper (orbit count) | `PositiveRuleSparsity.*`, §C3 |
| 0319 | A sign- and permutation-closed positive rule exact for the 4th moments has ≥ `2^d + 2d` nodes (`d ≥ 3`); Stroud 5-3 / CUT4-G attains it, so it is optimal among fully symmetric positive rules of degree 4 and 5 | Lean (bound and attaining rule) | `PositiveRuleSymmetric.card_ge`, `PositiveRuleSymmetricOptimal.min_card_eq`, §C3b, §C3c |
| 0319 | Positive rational degree-9 rules (37 nodes in 2-D, 115 in 3-D), exact, with nodes in a ball | Lean (kernel evaluation) | `PositiveRuleD2/D3.*`, §C4 |
| 0319 | LP construction of certified positive rules, d ≤ 10 at degree 9 and degrees 3–15 at d ≤ 4; accuracy on non-polynomial integrands | Numerical (exact rational certificate per rule) | §C4, §C5 |
| 0291 | `theta − known_noise = covariance(ν) − covariance(ν+p)`, as computed by the code | Lean | `WishartExcess.thetaExcess_eq` |
| 0291 | The excess is positive for every design, every `ν > d−1` and `n, p ≥ 1`, and symmetric in `n ↔ p` | Paper (Theorem W1) + Numerical | §W |
| 0291 | Two-term expansion `npd(d+1)/(4ν²) + B/ν³` (the ADR's "tested, not proved" coefficient) | Paper sketch (W2) + Numerical (50 digits) | §W |
| 0140 | Uniqueness of the maximiser of `maximum_disc_probability` for any SPD `Σ` ("not proven" in the ADR) | Lean (order-theoretic core) + Paper (Prékopa–Leindler, analyticity) | `DiscMaximum.*`, §D |
| 0119 | Plug-in/fixed betting CS: the set is an interval and the grid interval contains it | Lean | `BettingConfidenceSequence.*` |
| 0119 | e-BH: FDR ≤ α·\|H₀\|/K under arbitrary dependence | Lean | `EValuesAndPPI.fdr_le_of_selfConsistent` |
| 0119 | PPI: the tuned weight minimises the estimated variance; the clip at 0 never acts | Lean | `EValuesAndPPI.tuned_weight_minimizes` |
| 0334 | `dq/dε = −a/b` from `F_ε(q_ε) = p` | Lean (with the differentiability hypotheses stated) | `QuantileSensitivity.*` |

**Novelty: literature check of 2026-12-04.** The commit that added this note
(`0d368c35`) called the §C3 barrier "New". That label was given before any literature
search, so it does not stand. What the search found, claim by claim, follows. A search
that found nothing is weak evidence, and the unread sources are named.

- **§W, the excess as a mutual information, and its `n ↔ p` symmetry.** In the scalar
  case (`d = 1`, ADR-0270) the excess is the known correction term of the Student-t
  mutual information: `I_t − I_Gauss` of Arellano-Valle, Contreras-Reyes and Genton
  (Scand. J. Statist. 40 (2013) 42–62). Its signs were corrected in the corrigendum
  [doi:10.1111/sjos.12718](https://doi.org/10.1111/sjos.12718) (Scand. J. Statist. 51
  (2024) 1816). With `ν = 2a`, the corrected formula equals `−Δ(n, p, a)` of
  `unknown_scale.py:400–405` to `5.9e−39` (mpmath, 50 digits; `n ∈ {1,2,5,13}`,
  `p ∈ {1,3,7}`, `a ∈ {0.05, 0.7, 3, 50}`). The entropy-difference form in
  [cbg-ethz/bmi](https://github.com/cbg-ethz/bmi) (`src/bmi/samplers/_split_student_t.py`)
  agrees to `4.6e−39`. The symmetry is the symmetry of that formula, and the positivity
  is `I ≥ 0`. Neither is new. For `d > 1` the excess is the mutual information of two row
  blocks of a matrix-t law. It should follow from the known matrix-t entropy, but the
  search found no source that states it.
- **§C3, the barrier.** No source found states the `(d+2)/3` lemma or the bound
  `2^{(d+2)/3}` for fully symmetric positive rules. Sources read and consistent with it:
  - Kuperberg ([math/0402047](https://arxiv.org/abs/math/0402047), §I) remarks that most
    explicit formulas are "either negative, exterior, or have exponentially many points".
    His positive degree-5 rules with `O(n²)` points are thinned subsets of cube
    vertices, not full sign-change orbits.
  - Hinrichs and Novak ([math/0509101](https://arxiv.org/abs/math/0509101); Math. Comp.
    76 (2007)) give fully symmetric degree-5 rules with `d² + 7d + 1` points and write
    that "we usually have positive and negative weights".
  - Sawa and Xu ([1108.3385](https://arxiv.org/abs/1108.3385)) report an obstruction of
    the same kind on the simplex: points of the form `(r, …, r, 0, …, 0)` and their
    orbits give no positive rule of degree ≥ 4.
  - Not read: Victoir, SIAM J. Numer. Anal. 42 (2004) 209–227 (HTTP 403). Its title
    ("asymmetric … for symmetric measures") suggests that it addresses this question. It
    must be read before anything is claimed.
  - The barrier is therefore unconfirmed, not new.
- **§C3b, the exact minimum `2^d + 2d`.** Not found in the sources read; the attaining
  rule (Stroud 5-3, CUT4-G) is classical. The sources read and not read are listed in
  §C3b.
- **§C2, the 21-point family.** Piessens and Haegemans (Math. Comp. 29 (1975)) give
  19-point degree-9 formulas for weights symmetric in each variable, so the 20- and
  21-point counts are *not* minimal. The point data of Cools' encyclopaedia are behind a
  password and were not seen.
- **§C4, LP construction with an exact rational re-solve.** Positive rules by LP or
  least squares on given nodes are standard (e.g. Glaubitz,
  [2108.02848](https://arxiv.org/abs/2108.02848)). Only the combination with a Lean
  kernel certificate was not found, and that search was narrow.
- **§D, the dilution maximum.** The search found the dilution-region literature (Alfano
  2005 and the NASA CA handbook) but no proof of a unique maximum. Alfano's papers were
  not read. Log-concavity via Borell and Prékopa is classical.
- **§B and §Q.** These are formalisations of known results, not new results:
  - the betting confidence sequence (Waudby-Smith and Ramdas);
  - the e-BH FDR bound (Wang and Ramdas);
  - the PPI power-tuned weight (Angelopoulos et al., PPI++);
  - the implicit-function derivative of a quantile.

  The papers were not read in this session. A search for a Lean formalisation of
  Ville's inequality found none, and Mathlib's `Probability` folder has no "Ville".

## How to check

```
MATHLIB_PACKAGES=/path/to/.lake/packages formal/check.sh           # all files, ~15 min cold
MATHLIB_PACKAGES=/path/to/.lake/packages formal/check.sh AxiomAudit.lean
PYTHONPATH=src python formal/scripts/check_cubature_family.py
PYTHONPATH=src python formal/scripts/check_wishart_identity.py
PYTHONPATH=src python formal/scripts/check_mixture_quasiconvexity.py   # observational
python formal/scripts/positive_cubature_lp.py --dim 4 --degree 9 --brute
PYTHONPATH=src python formal/scripts/compare_cubature_growth.py --rules DIR
PYTHONPATH=src python formal/scripts/nonpolynomial_accuracy.py --rules DIR --dims 2 3 4 5 6
python formal/scripts/min_radius_scan.py 2 3 4 5 6
PYTHONPATH=src python formal/scripts/time_nonlinear_solver.py 3 1 80
```

`DIR` holds the JSON rules written by `positive_cubature_lp.py --out DIR/d{d}_m{m}.json`
(and `..._full.json` for the runs with `--max-nonzero d --max-distinct 2`).

`check.sh` compiles each file with `lean` against an already built Mathlib v4.33.1 (no
lake, no download) and writes `.olean` files to `formal/.build/`, so
`GaussianMoments` can import `CubaturePlane`.

---

## C. ADR-0319: degree-nine Gaussian cubature in the plane

### C1. What Lean proves

Notation: `gm i = (i−1)!!` for even `i` and `0` for odd `i`. A planar rule is a list of
weighted points, and `psum L i j = Σ w x^i y^j`. The rule `plane21` consists of:

- the origin, with weight `w0`;
- two axis orbits, `(±a, 0), (0, ±a)` and the same with `b`;
- a pair orbit `(±c, ±c)`;
- a mixed orbit `(±r, ±s), (±s, ±r)`.

That is 1 + 4 + 4 + 4 + 8 = 21 points.

- `plane21_exact`: if the nine reduced equations `E(k, l) = gm(2k)·gm(2l)` hold for
  `l ≤ k`, `k + l ≤ 4`, then `psum = gm i · gm j` for all `i + j ≤ 9`. Odd moments vanish
  for every choice of parameters. **No sign condition on the weights is needed.**
- `T6` (21 points). Weight and squared radius for each orbit:

  | Orbit | Weight | Squared radius |
  |---|---|---|
  | origin | `w0 = 1/4` | — |
  | axis A | `53/768 − 29√33/2816` | `(9+√33)/2` |
  | axis B | `53/768 + 29√33/2816` | `(9−√33)/2` |
  | pair | `3/64` | `c² = 2` |
  | mixed | `1/768` | `r², s² = 6 ± 2√3` |

  `T6.exact`, `T6.weights_pos` (every weight > 0) and `T6.not_exact_deg10`
  (`Σ w x^10 = 834 ≠ 945`), so the degree is exactly nine.
- `S20` (20 points): the closed form of the floats that `ninth_degree_rule(2)` stores. The
  origin weight is `0`, and `S20.rule_eq_twenty` drops that point.

  | Orbit | Weight | Squared radius |
  |---|---|---|
  | axis A | `1/48` | `6` |
  | axis B | `59/624 + 17√3/312` | `4√3 − 6` |
  | pair | `5/39 − 2√3/39` | `c² = (3+√3)/2` |
  | mixed | `1/312 − √3/624` | `r², s² = (12 + 2√3 ± √(60+24√3))/2` |

  The theorems are `S20.exact`, `S20.weights_pos` and `S20.not_exact_deg10`.
  `check_cubature_family.py` matches the stored points and weights to the printed
  12-digit rounding.
- `GH5`: the five-point Gauss–Hermite rule (`n = 1`), exact to degree 9 and not degree 10
  (`825 ≠ 945`).
- `GaussianMoments`: `∫ x^n d(gaussianReal 0 1) = gm n`. The odd case uses reflection. The
  even case uses `∫ f(|x|) = 2∫₀^∞ f`, `∫₀^∞ x^q e^{−x²/2} dx` through Mathlib's Gamma
  integral, and `Γ(k+½) = (2k−1)!! √π / 2^k`. The product form is
  `∫ x^i y^j d(γ⊗γ) = gm i · gm j`. Hence `T6.integrates_exactly` and
  `S20.integrates_exactly` state exactness as an equality with the Gaussian integral
  itself. Exactness for every polynomial of degree ≤ 9 follows by linearity; that last
  step is not written in Lean.
- `CubatureStructure`, for rules in `ℝⁿ` with arbitrary real weights and any number of
  points:
  - if every point has all its non-zero coordinates of one modulus, then
    `Σ w x_i^6 x_j^2 = Σ w x_i^4 x_j^4`. Since `15 ≠ 9`, no such rule has degree 8.
  - if every point has a zero among four fixed coordinates, then
    `Σ w x_i²x_j²x_k²x_l² = 0 ≠ 1`.

  These turn the two "reasons" of ADR-0319 Decision 3 from arguments into theorems.

Certificates: each identity of the reduced equations is checked by `linear_combination`
with coefficients that sympy computed by Gröbner reduction modulo the surd relations
(`formal/scripts/gen_cubature_plane.py`). Lean re-checks them, so sympy is not trusted.

### C2. The family (paper derivation, numerical positivity)

In terms of the squared radii, eliminating the reduced equations leaves a rational
one-parameter family:

```
q = 6/(12 + t²),  σ = r² + s² = 6 + t,  c² = (3 − qσ)/(1 − 2q),
P = r²s² = (9 − (1 − 2q)c⁴)/(2q),  4w_c = (1 − 2q)/c⁴,  4w_m = q/P
```

The axis part is a two-point Gauss rule for the remaining moments, and `w0` follows from
`Σ w = 1`. `t = 6` gives `T6`; `t* = 6 + 2√3` gives `S20` (`w0 = 0`). The scan
(`check_cubature_family.py`, step `1e−4`) shows every radius real and positive and every
weight, the origin weight included, positive on a single interval `t ∈ (≈2.6375, t*)`.
Towards the lower end one axis radius tends to infinity and its weight to zero. Below `t*`
the origin weight is positive; at `t*` it vanishes, which is why the solver found a
20-point rule. The interval endpoints are numerical, not proved.

**Observation.** The library's 20-point rule is the boundary member of a positive family,
and the family has an exact member in `Q(√33, √3)`. Whether this family is in Stroud or
Cools was not checked. Lower point counts exist (Piessens–Haegemans), so the interest is in
the closed form and the family, not in the count.

### C3. A barrier: full symmetry, positive weights, polynomial growth (Lean + paper)

**Theorem (Lean, `PositiveRuleSparsity.lean`).** The setting is any rule in `ℝ^d`, with
no symmetry or structure assumed, whose nodes `x_p` carry weights `w_p ≥ 0`. The rule
reproduces the 4th moments of `N(0, I_d)`: `Σ w x_i²x_j²` equals `3` for `i = j` and `1`
otherwise, which every rule of degree `≥ 4` does. If every node has at most `k` non-zero
coordinates, then `d(d+2) ≤ 3kd` (`sparse_node_bound`), so `d + 2 ≤ 3k`
(`dense_node_needed`).

*Proof.* On the support of each node, Cauchy–Schwarz gives `(Σ x_i²)² ≤ k Σ x_i⁴`. Summed
with the weights, the left side is `Σ_{i,j} E x_i²x_j² = d(d+2)` and the right side is
`k Σ_i E x_i⁴ = 3kd`.

**Corollary (paper).** In a fully symmetric rule the weight is constant on orbits. The
orbit of a node with `k` non-zero coordinates has at least `2^k C(d,k)` points. Since
`f(k) = 2^k C(d,k)` satisfies `f(k+1)/f(k) = 2(d−k)/(k+1)`, it is unimodal, so its
minimum over `k₀ = ⌈(d+2)/3⌉ ≤ k ≤ d` is at an endpoint:
`N ≥ min(2^{k₀} C(d,k₀), 2^d) ≥ 2^{k₀} ≥ 2^{(d+2)/3}` (proved). The minimum equals `2^d`
for every `d = 2..30`. The direct computation
`all(min(2**k*comb(d,k) for k in range(-(-(d+2)//3), d+1)) == 2**d for d in range(2, 31))`
returns `True`, and the same holds for large `d` since `C(d, d/3) ≈ 2^{0.918 d}`. So:

> **Every fully symmetric Gaussian rule with non-negative weights that is exact for the
> 4th moments (every degree ≥ 5) has at least `2^{(d+2)/3}` nodes, and at least `2^d`
> nodes for `2 ≤ d ≤ 30`.**

| d | `C(d+4,4)` (any rule, degree 9) | `2^d` (positive, fully symmetric) | `C(d+9,9)` (Tchakaloff: a positive rule with at most this many nodes exists) |
|---|---|---|---|
| 5 | 126 | 32 | 2 002 |
| 10 | 1 001 | 1 024 | 92 378 |
| 20 | 10 626 | 1 048 576 | 10 015 005 |
| 30 | 46 376 | 1 073 741 824 | 211 915 132 |

Consequences:

- Positivity and polynomial growth in `d` can be had together (Tchakaloff), and so can
  symmetry and polynomial growth (Smolyak, the stored rules). **All three cannot.**
- The negative weights of the stored rules for `n ≥ 3` and of the library's Smolyak grid
  are therefore not a defect of the solver. A fully symmetric rule that grows
  polynomially must have negative weights once `2^d` exceeds its size.
- The ADR's search "found no positive rule for `n ≥ 3`". This is consistent: the stored
  structures have at most 57–429 points and nodes with few non-zero coordinates.

Novelty: unconfirmed; see the literature check at the top. The inequality is elementary
and may well be classical. Victoir (2004), Stroud, Mysovskikh and Novak–Ritter were not
read. **Related known result:** Bajnok (J. Algebraic Combin. 25 (2007) 375–397; arXiv
2406.04023, Theorem 3, read through an HTML summary) shows for unions of two orbits of
`e_1 + … + e_k` on spheres (surface measure) that a 5-design needs `k₁ < (n+2)/3 < k₂`.
The threshold `(n+2)/3` is the same; `dense_node_needed` is a Gaussian, structure-free
form of the necessity half and must be cited as such.

### C3b. The exact minimum for fully symmetric positive rules: `2^d + 2d` (Lean)

**Theorem (Lean, `PositiveRuleSymmetric.card_ge`).** Let `d ≥ 3`. Take a finite node set
`S ⊆ ℝ^d` with weights `w ≥ 0` that reproduces the 4th moments of `N(0, I_d)`. Suppose
`S` is closed under every change of sign of coordinates and every permutation of
coordinates. Then `#S ≥ 2^d + 2d`.

The weights need not be invariant, so every fully symmetric rule (hyperoctahedral
group, weights constant on orbits) satisfies the hypotheses. The moment hypothesis holds
for every rule exact to degree 4 or more, so the bound covers degree-5 rules.

**Attained (paper + `check_symmetric_minimal.py`).** For every `d ≥ 3` the following
rule has exactly `2^d + 2d` nodes and positive weights:

- the `2d` points `±r₁eᵢ` with weight `4/(d+2)²`, `r₁² = (d+2)/2`;
- the `2^d` points `(±r₂, …, ±r₂)` with weight `(d−2)²/(2^d (d+2)²)`, `r₂² = (d+2)/(d−2)`.

The rule is exact to degree 5:

- sympy confirms the four moment equations for symbolic `d`;
- the expanded points reproduce every monomial of degree ≤ 5 for `d = 3..10`, with the
  largest error `1.3e−15`.

This is Stroud's `E_n^{r²}: 5-3` (2^n + 2n points, cited by Kuperberg, math/0402047). It
is also the fourth-order conjugate unscented transform CUT4-G (Adurthi, Singla and Singh,
ASME J. Dyn. Sys. Meas. Control 140 (2018) 030907, eqs. 24–29). The rule is not new.

**Hence** the smallest fully symmetric positive Gaussian rule of degree 4 or 5 has
exactly `2^d + 2d` nodes for every `d ≥ 3`.

- `d = 3` needs its own step in the case below where no node has full support; it is
  proved in Lean as well (`card_ge_three_sparse`).
- `d = 2`: the bound fails. The rule degenerates (`w₂ = 0`).

*Proof.*

1. Some node has `m ≥ (d+2)/3` non-zero coordinates (`dense_node_needed`, §C3).
2. *If `m < d`.* Every support of size `m` is reached by a permutation and carries all
   `2^m` sign patterns, so there are at least `2^m C(d,m)` nodes (`count_by_support`). For
   `(d+2)/3 ≤ m < d` this is at least `2^d + 2d` (`binom_bound`). That lemma is proved
   from `3·2^j ≤ 2·C(n,j)` for `3j + 2 ≤ 2n` by induction in steps of two, using
   `C(n+3, j+2) ≥ 4 C(n, j)`.
3. *If `m = d` and two coordinates of the node differ in magnitude.* The node's sign class
   and that of the node with the two coordinates swapped are disjoint, which gives `2^{d+1}`
   nodes (`two_classes`).
4. *If `m = d` and all magnitudes are equal.* The node's sign class has `2^d` nodes.
   - Not every node can have coordinates of one magnitude. If they all did, `x₁⁴ = x₁²x₂²`
     would hold at every node, and the moments 3 and 1 would coincide (`all_sq_eq_false`).
   - A node with unequal magnitudes and full support falls under 3.
   - Otherwise such a node has `1 ≤ k < d` non-zero coordinates. Its support-size class adds
     `2^k C(d,k) ≥ 2d` further nodes (`two_mul_le_pow_mul_choose`).

For `d = 3`, step 2 gives only `4·3 = 12` when `m = 2` (`card_ge_three_sparse`):

- Put `F(x) = Σᵢ xᵢ⁴ − 2 Σ_{i<j} xᵢ²xⱼ²`. Its weighted sum is `9 − 6 = 3`, so `F(y) ≠ 0`
  at some node `y`.
- `y` has at most two non-zero coordinates, so some `y_c = 0`, and on the other two
  `F(y) = (y_a² − y_b²)²`. Hence `y_a² ≠ y_b²`.
- If one of `y_a, y_b` is zero, `y` has one non-zero coordinate, and the 6 such nodes join
  the 12 with two: 18.
- Otherwise every support of size 2 carries two disjoint sign classes
  (`count_two_classes`): `2³ · 3 = 24`. Either way `#S ≥ 14`.

**Engineering meaning.**

- The fully symmetric degree-5 rule with `2n² + 1` points (centre, `±√(n+2) eᵢ`,
  `(±s, ±s, 0, …)`, `s² = (n+2)/2`) has axis weight `(4−n)/(2(n+2)²)`, negative for
  `n > 4` (check 4 of `check_symmetric_minimal.py`, sympy for symbolic `n`). CUT
  (§4, after Eq. 22) notes the same negative weight for `n > 4`.
- Orive, Santos-León and Spalević (ETNA 53 (2020) 426–438, §3) show that the
  `(0, axes, (r,r,0,…))` family keeps a negative weight for every parameter when
  `n ≥ 5`. They settle for "quasi-positive" weights instead.
- CUT4-G reaches `2^n + 2n` points by trying its own table of conjugate axis sets in
  order of size. It does not prove that no other symmetric set is smaller.
- The theorem closes these questions. **No fully symmetric sigma-point set of degree 4 or
  5 with positive weights has fewer than `2^n + 2n` points, and CUT4-G / Stroud 5-3 is
  optimal.** To stay polynomial, a method must give up full symmetry (Victoir 2004;
  Kuperberg) or accept a negative weight.

**Literature check (2026-12-04).**

*Sources read; none states the lower bound:*

- Victoir 2004 (abstract only, from Crossref). It gives positive, *asymmetric* formulas
  with polynomial size for symmetric measures.
- Kuperberg (math/0402047).
- Hinrichs and Novak (math/0509101).
- Sawa and Xu (1108.3385).
- Orive, Santos-León and Spalević 2020 (full text).
- Adurthi, Singla and Singh 2018 (full text).
- Khalid, Rehman and Abrar (1608.00337).
- Searches in English and Russian on invariant formulas for the hyperoctahedron.

*Not read:*

- Stroud (1971) and Mysovskikh (1981), the books;
- Cools and Haegemans, BIT 28 (1988) (paywalled);
- Cools' thesis;
- Stoyanova, Mat. Zametki 61 (1997) (scanned, no text layer; the region is the
  hyperoctahedron, not the Gaussian);
- Särkkä and Svensson (2023) (the PDF is larger than the fetch limit).

The lower bound may be in one of these. Status: **not found in the sources read**. It is
not claimed as new.

At d = 3 the count 14 equals the size of the antipodal tight Euclidean 5-design on two
spheres, (n, p, t) = (3, 2, 5), reported by Bajnok (arXiv 2406.04023, Corollary 9; sphere
measure, read through a summary) against the Delsarte–Seidel bound. The measures differ, so
this is a coincidence of counts noted for the record, not a derivation of `card_ge`.

### C3c. Symmetrisation, d = 2, and the classification of minimal rules (paper + sympy)

The attaining rule is formalised in `PositiveRuleSymmetricOptimal.lean` (`exact_mono`,
`card_nodes`, `weight_pos`, `sum_weight`, `signPermClosed`, `min_card_eq`; axiom audit:
`propext`, `Classical.choice`, `Quot.sound` only). The statements below are paper proofs,
checked symbolically; an independent review found no error (it corrected the d = 2
wording and the attribution of the rule).

Setting. G = B_d (sign changes and coordinate permutations) acts on R^d. A rule is a finite
node set S with weights w ≥ 0. "Exact on V" means sum_{x in S} w(x) p(x) = ∫ p dN(0, I_d)
for every p in a space V of polynomials. P_≤m is the space of polynomials of degree ≤ m;
V_4 = span{x_i^2 x_j^2} is the space used by `card_ge`.

**Lemma S (symmetrisation).** Let S be G-closed, w ≥ 0, and let V be G-invariant
(p ∘ g ∈ V for p ∈ V, g ∈ G). If (S, w) is exact on V, so is (S, w̄) with
w̄(x) = |G|^{-1} Σ_{g ∈ G} w(g x). w̄ is constant on G-orbits, w̄ ≥ 0, and w̄ > 0 on S
when w > 0 on S.

Proof. Σ_x w̄(x) p(x) = |G|^{-1} Σ_g Σ_x w(gx) p(x) = |G|^{-1} Σ_g Σ_y w(y) p(g^{-1} y)
(y = gx is a bijection of S) = |G|^{-1} Σ_g ∫ p ∘ g^{-1} dN = ∫ p dN, because
p ∘ g^{-1} ∈ V and N(0, I_d) is G-invariant. ∎

Consequence: asymmetric weights on a G-closed node set never lower the number of nodes.
`card_ge` does not need Lemma S (it allows any w ≥ 0); the case d = 2 below does.

**Proposition D2 (d = 2).**
(a) Every B_2-closed positive rule exact on P_≤4 has at least 9 nodes, and 9 is attained.
(b) If exactness is required only on V_4, the minimum is 8 = 2^d + 2d. `card_ge` assumes
d ≥ 3, so this is shown here directly: the bullets "only axis" and "only diagonal" below use
only the V_4 moments, so no union of at most 7 points works, and 8 points do. For P_≤4 the
minimum is 9, so the count 2^d + 2d is not the P_≤4 minimum at d = 2.

Proof of (a). By Lemma S take orbit-constant weights; W denotes the total weight of an
orbit. B_2 orbits: origin (1 point), axis {±a e_i} (4), diagonal {(±a, ±a)} (4), generic
{(±a, ±b), (±b, ±a)}, 0 < a ≠ b (8). Per unit total weight they contribute
(E x², E x⁴, E x²y²) = (a²/2, a⁴/2, 0), (a², a⁴, a⁴), ((a²+b²)/2, (a⁴+b⁴)/2, a²b²).
A union of ≤ 8 points is one of: the origin alone (fails E x² = 1), a single 4-orbit,
origin + a 4-orbit, two 4-orbits, one 8-orbit.
- Only axis orbits (± origin): E x²y² = 0 ≠ 1.
- Only diagonal orbits (± origin): E x⁴ = E x²y² pointwise, but 3 ≠ 1.
- Axis (W1, a² = A) + diagonal (W2, c² = C): E x⁴ − E x²y² gives W1 A²/2 = 2, E x²y² gives
  W2 C² = 1; E x² = 1 gives 2/A + 1/C = 1; mass gives 4/A² + 1/C² = 1. With p = 1/A,
  q = 1/C: q = 1 − 2p and 4p² + (1 − 2p)² = 1, so 8p² = 4p, p = 1/2, q = 0: impossible.
  (The other root p = 0 is the limit A → ∞: the moment residual tends to 0 as the axis
  radius grows, about like 4/A, but is never 0. A numerical optimiser can report a
  "solution" at a radius of several thousand; that is solver tolerance, not a rule.)
- One generic orbit, W = 1 (no origin): with s = a² + b², P = a²b²: s/2 = 1, P = 1,
  (s² − 2P)/2 = 3, i.e. s = 2 and 4 − 2 = 6: impossible.
Nine points: origin (1/2) + generic orbit (1/2) with a², b² = 2 ± √2; or origin (4/9) +
axis (4/9, a² = 3) + diagonal (1/9, a² = 3).
Proof of (b): axis (W1 = 4, a = 1) + diagonal (W2 = 1, a = 1) gives E x⁴ = 2 + 1 = 3 and
E x²y² = 1 (mass and E x² are not matched). ∎
Check: `formal/scripts/check_minimal_classification.py`, part 1 (sympy solves each case).

**Theorem C (classification of minimal rules), d ≥ 3.** Let S be sign- and
permutation-closed with |S| = 2^d + 2d, w ≥ 0, exact on P_≤4. Then
S = {±r1 e_i} ∪ {(±r2, …, ±r2)} with r1² = (d+2)/2, r2² = (d+2)/(d−2), and the
orbit-averaged weights w̄ are Stroud's w1, w2.

(The Lean theorem `min_card_eq` assumes exactness on P_≤4; since Stroud's rule is also
exact on V_4, the minimum 2^d + 2d also holds over the larger class of rules exact only on
V_4, by `card_ge`.)

Proof. Follow the proof of `card_ge`; let m be the largest support size.
1. m < d.
   - d ≥ 5: `three_pow_le_two_choose` gives 2^m C(d,m) ≥ (3/2) 2^d = 2^d + 2^{d−1}, and
     2^{d−1} > 2d for d ≥ 5, so |S| > 2^d + 2d.
   - d = 4, m = 3: 2^3 · 4 = 32 > 24.
   - d = 4, m = 2: 2^2 C(4,2) = 24, so equality forces S to be exactly the nodes with two
     non-zero coordinates, four per support. Then on each support the two magnitudes are
     equal (two different magnitudes give two disjoint sign classes, 8 nodes on that
     support), and permutation-closure with exactly one sign class per support means all
     nodes are (±a, ±a, 0, 0) up to permutation, for one a: the D_4 root system. With
     orbit weight W (Lemma S): E x1⁴ = W a⁴/2 = 3 and E x1² = W a²/2 = 1 and mass W = 1
     give a² = 2 and a⁴ = 6: impossible. (It does satisfy V_4 alone: W a⁴/2 = 3 and
     E x1²x2² = W a⁴/6 = 1.)
   - d = 3, m = 2: |S| ≥ 18 > 14. The Lean lemma `card_ge_three_sparse` states only 14; the
     18 is read off its case split in `three_aux` (6 + 12 nodes, or 24).
2. m = d, x0 of full support.
   - If x0 has two coordinates of different magnitude, |S| ≥ 2^{d+1} > 2^d + 2d (d ≥ 3).
   - Otherwise x0's sign class is a cube {(±ρ, …, ±ρ)} (2^d nodes). Some node y has
     y_a² ≠ y_b² (`all_sq_eq_false`). If y has full support, |S| ≥ 2^{d+1}: too many.
     So y has support size k, 1 ≤ k < d, and its support class has ≥ 2^k C(d,k) nodes.
     For 2 ≤ k ≤ d−1, 2^k C(d,k) > 2d (k = d−1: 2^{d−1} d > 2d for d ≥ 3; 2 ≤ k ≤ d−2:
     ≥ 4 C(d,2) = 2d(d−1) > 2d). So k = 1, and the support-1 class has exactly 2d nodes:
     one radius, {±σ e_i}. No room remains: S = {±σ e_i} ∪ {(±ρ, …, ±ρ)}, no origin.
3. Radii. With orbit-averaged weights (Lemma S), B = 2 w̄1, A = 2^d w̄2, u = σ², v = ρ²:
   d B + A = 1, B u + A v = 1, B u² + A v² = 3, A v² = 1. Then B u² = 2, so B = 2/u²,
   A = 1/v²: 2/u + 1/v = 1 and 2d/u² + 1/v² = 1. Substituting 1/v = 1 − 2/u:
   (2d + 4)/u² = 4/u, u = (d+2)/2, 1/v = (d−2)/(d+2). Unique, = Stroud. ∎
Check: part 2 of the script solves the four equations for d = 3..10 (one positive solution,
the Stroud radii); part 3 checks the D_4 statement.

**Remark (non-uniqueness of non-invariant weights).** On the cube points the monomial x^α
equals ρ^{|α|} χ_T(s), T = {i : α_i odd}. Perturbing the cube weights by ε χ_T with |T| = 5
changes no moment of degree ≤ 4 (orthogonality of Walsh functions), and with |T| = 6 no
moment of degree ≤ 5. So for d ≥ 5 (P_≤4) or d ≥ 6 (P_≤5) the weights on the minimal
node set are not unique; only their orbit averages are. Numerically (rank of the moment
matrix on Stroud's nodes, independent review) the space of exact weights has dimension
0, 0, 1, 7 for d = 3..6 on P_≤4 and 0, 0, 0, 1 on P_≤5, equal to Σ_{k≥5} C(d,k) and
Σ_{k≥6} C(d,k). Conjecture (numerical for d ≤ 6, not proved): the exact weights on the
minimal node set are Stroud's plus span{χ_T on the cube : |T| ≥ 5} (≥ 6 for P_≤5), cut
down by positivity; in particular they are unique for d = 3, 4. This Walsh freedom is what
the orthogonal-array rules of `docs/research/positive-gaussian-cubature/README.md` use: any
sign set whose Walsh spectrum vanishes on 1 ≤ |T| ≤ 5 can replace the cube.

**Remark (positivity is essential).** The fully symmetric degree-5 rule with 2d² + 1 nodes
(check 4 of `check_symmetric_minimal.py`) exists for every d, with a negative weight for
d > 4. So no lower bound that allows weights of any sign can exceed 2d² + 1, which is below
2^d + 2d for d ≥ 6. In particular a bound for fully symmetric rules with real weights (such
as Lyness 1965, unread) cannot imply `card_ge` for d ≥ 6.

### C4. Positive certified rules by linear programming (`formal/scripts/positive_cubature_lp.py`)

**Method.** For fixed radii the moment equations are linear in the per-orbit weights.
Generators are taken on the grid `{i/4}` with norm at most `R`, at most `K` non-zero
entries and at most two distinct values. The method then runs as follows:

1. Solve the LP `A w = M, w ≥ 0`, one row per moment class: the partitions of `k ≤ s`
   into at most `d` parts, `m = 2s+1`. The class value of an orbit is
   `2^j Stab(h)/Stab(g) · m_h(g²)` (script docstring).
2. Take the vertex (HiGHS dual simplex). It has at most `#classes` active orbits.
3. Re-solve the active system **in exact rational arithmetic** and accept the rule only if
   every weight is exactly positive and every class equation holds exactly. For
   `d ≤ 4` (`--brute`), every monomial of degree `≤ m` is also re-checked on the expanded
   points in exact arithmetic: 10 / 55 / 220 / 715 monomials for `d = 1..4`.

**What this guarantees.**

- *Termination and cost:* an LP of `#classes` rows (12 for `m = 9`, `d ≥ 4`) and a few
  thousand columns. The cost is polynomial; there are no starting points, no local
  minima and no convergence question.
- *Positivity and the node radius:* both are constraints of the LP.
- *Exactness:* a certificate in integer arithmetic.
- *Not guaranteed:* feasibility. When the LP is infeasible no rule exists **in that
  candidate pool**, which is not a proof that none exists. The point count is not
  minimal: the vertex uses up to `#classes` orbits, while a nonlinear solve with free
  radii needs fewer.

A MILP to minimise the point count was tried. Its "solutions" (29 points at `d = 2`, 77
at `d = 3`) satisfied the equations only to solver tolerance, and the exact re-solve
rejected them. This is the failure mode the exact certificate exists to catch.

**Results, degree 9.** `positive_cubature_lp.py`, `compare_cubature_growth.py`; times on
the development machine with other jobs running; `tracemalloc` peaks.

| d | LP positive rule: N (max ‖x‖) | time | stored rule: N, negative weights | library Smolyak L=4: N, negative weights, Σ\|w\| | `2^d` | `C(d+4,4)` |
|---|---|---|---|---|---|---|
| 2 | 37 (3.25) | 0.2 s | 20, 0 | 53, 20, 9 | 4 | 15 |
| 3 | 115 (3.90); 101 at R = 3.5 | 1.5–4.6 s | 57, 6 | 165, 50, 41 | 8 | 35 |
| 4 | 329 (5.00); 369 at R = 3.5 | 11–39 s | 137, 8 | 385, 104, 129 | 16 | 70 |
| 5 | 863 (4.10) | 4.4 s | 253, 11 | 781, 190, 321 | 32 | 126 |
| 6 | 2 208 (4.50); 1 560 at R = 4.0 | 6.3 s | 429, 73 | 1 433, 316, 681 | 64 | 210 |
| 7 | 5 282 (5.03) | 9.2 s | — | 2 437, 490, 1 289 | 128 | 330 |
| 8 | 10 592 (5.03) | 11.9 s | — | 3 905, 720, 2 241 | 256 | 495 |
| 9 | 18 370 (5.03) | 16.0 s | — | 5 965, 1 014, 3 649 | 512 | 715 |
| 10 | 46 072 (5.13) | 17.0 s | — | 8 761, 1 380, 5 641 | 1 024 | 1 001 |

Notes on the table:

- For `d = 5..10` the pool allows up to `d` non-zero entries. With at most 4 non-zero
  entries and `R = 5` the LP was infeasible for `d = 7..10` (and numerically troubled at
  `d = 6`), as §C3 requires asymptotically.
- Peak memory was at most 6.5 MB.
- Every rule's largest relative error over the degree-9 monomials (double precision) was
  at most `3e−14`.
- The library's nonlinear multistart (`time_nonlinear_solver.py`, same settings as
  ADR-0319) took 103 s for `n = 2` (40 starts) and 427 s for `n = 3` (80 starts, seed 1),
  reproducing the stored rules.

**Smallest radius** (`min_radius_scan.py`; step 1/4 in the limit): a positive certified
degree-9 rule exists with every node within

| d | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|
| radius | 3.25 | 3.48 | 3.50 | 3.72 | 4.00 |

For comparison:

- the stored rules reach 3.93–5.73;
- the Gauss–Hermite 5-point product reaches `2.857√d` (7.0 at `d = 6`);
- the library Smolyak reaches 2.86, but with negative weights.

**Other degrees** (`d = 2, 3, 4`, `m = 3, 5, 7, 11, 13, 15`, `R = 6`): every case gave a
certified positive rule; for example `d = 4, m = 15` gives 1 945 points in 125 s. By §C3
this cannot continue polynomially in `d`.

**Lean certificates.** `PositiveRuleD2.lean` (37 nodes) and `PositiveRuleD3.lean` (115
nodes) are generated by `gen_lp_certificate.py`. They list every rational node and weight
and prove, by kernel evaluation (`decide +kernel`):

- exactness for every monomial of degree `≤ 9`;
- positivity of every weight;
- `‖x‖² ≤ R²`;
- the node count.

`AxiomAudit.lean` shows no axiom beyond the standard three.

### C5. Non-polynomial integrands (`formal/scripts/nonpolynomial_accuracy.py`)

The relative error of `E f(X)`, `X ~ N(0, I_d)`, against closed forms or 50-digit
quadratures is shown for `d = 3` and `d = 6`. The integrands are:

- `exp(a·x)` and `cos(1.5 a·x)` with `|a| = 1`;
- the peaked `exp(−|x|²)`;
- `∏ 1/(1+x_i²)`;
- the kink `max(0, a·x)`;
- `√(1+|x|²)` and `log(1+|x|²)`.

| rule (d=3) | N | exp | cos | bump | cauchy | kink | sqrt | log |
|---|---|---|---|---|---|---|---|---|
| stored 9 | 57 | 2.4e−5 | 3.2e−3 | 0.28 | 0.19 | 0.16 | 4.7e−3 | 2.8e−2 |
| library 7 | 32 | 3.9e−4 | 2.3e−2 | 0.27 | 0.045 | 0.078 | 4.9e−3 | 2.4e−2 |
| Smolyak L=4 | 165 | 6.7e−5 | 1.2e−2 | 3.4 | 1.8 | 3.2 | 6.0e−2 | 0.39 |
| LP positive | 115 | 4.7e−6 | 3.9e−4 | 0.25 | 0.19 | 0.031 | 4.2e−3 | 2.5e−2 |
| GH5 product | 125 | 3.7e−7 | 2.9e−5 | 0.15 | 0.18 | 0.053 | 2.5e−3 | 1.5e−2 |

| rule (d=6) | N | exp | cos | bump | cauchy | kink | sqrt | log |
|---|---|---|---|---|---|---|---|---|
| stored 9 | 429 | 1.1e−5 | 1.8e−3 | 1.1 | 0.37 | 0.050 | 3.4e−3 | 1.4e−2 |
| Smolyak L=4 | 1 433 | 1.0e−4 | 2.0e−2 | 220 | 56 | 45 | 0.55 | 3.2 |
| LP positive | 2 208 | 1.2e−6 | 7.8e−5 | 0.22 | 0.35 | 0.037 | 8.4e−4 | 3.1e−3 |
| GH5 product | 15 625 | 2.4e−8 | 1.6e−6 | 0.31 | 0.39 | 0.025 | 8.3e−4 | 3.9e−3 |

Reading:

- For smooth integrands with fast-decaying Hermite coefficients, all degree-9 rules are
  close.
- For peaked or non-smooth integrands, the error of a rule with negative weights grows
  with `Σ|w|`. The library Smolyak grid reaches `Σ|w| = 681` at `d = 6` and errs by a
  factor up to 220.
- Positive rules have `Σ|w| = 1` and stay within the error range of the positive product
  rule while using 7× fewer points at `d = 6`.
- A fixed-degree rule does not converge as anything is refined. Convergence needs a
  sequence of degrees: the LP gives rules of degree 3…15 at `d ≤ 4`, but a convergence
  study along that sequence was **not** run here.

## W. ADR-0291: the excess of the gain under an inverse-Wishart prior

### W0. What Lean proves (`WishartExcess.lean`)

Lean transcribes the code (`src/uncertis/measurement/design/metrology/unknown_covariance.py:212–255`
and `:388–458`, read on 2026-12-04). For **any** functions `ψ` and `ln Γ`, it proves
`theta − known_noise = covariance(ν) − covariance(ν + p)`; it is an identity of the code,
not of special functions. `covGain_eq_sum` writes `covariance(ν)` as a sum of `d`
one-dimensional terms.

`check_wishart_identity.py`, using the library's own helpers, confirms:

- the identity to `1.1e−14` on a grid `d ∈ {1,2,3,5}, n ∈ {1,2,3,7}, p ∈ {1,2,4,6}`,
  `ν − (d−1) ∈ {0.05, …, 100}`;
- the symmetry below to `1.1e−14` in double precision, and to `1e−48` with 50-digit
  mpmath;
- positivity on the grid.

### W1. Theorem (paper): the excess is a mutual information

*Hypotheses.*

- `Σ ~ IW(Ψ, ν)` with `ν > d − 1` and `Ψ` SPD.
- Given `Σ`, the rows of the `n × d` matrix `A` and of the `p × d` matrix `C` are
  independent `N(0, Σ)`.
- Write `J_n(ν) = I(Σ; A)`.

*Two facts used* (from the conjugate structure; they are what the code's `covariance`
field asserts and what ADR-0291's simulation tests):

1. `I(Σ; A)` does not depend on `Ψ`. A linear change of variables carries `IW(Ψ, ν)` to
   `IW(I, ν)` and preserves mutual information.
2. Given `C`, the posterior of `Σ` is `IW(Ψ + CᵀC, ν + p)`. Hence
   `I(Σ; A | C) = J_n(ν + p)`.

*Claim.* `J_n(ν) − J_n(ν + p) = I(A; C)`.

*Proof.* The chain rule gives `I(Σ;A) − I(Σ;A|C) = I(A;C) − I(A;C|Σ)`, and
`I(A;C|Σ) = 0` because `A ⟂ C | Σ`. ∎

*Consequences.*

- In the regression model the excess `theta − known_noise` equals `I(A; C)`. There `C`
  plays the role of the whitened coefficient matrix, which carries `p` rows of
  information about `Σ` under the conjugate matrix-normal prior. ADR-0291 Decision 3
  states this decomposition, and the Lean identity shows that the code's formula has
  exactly this form.
- `I(A;C) > 0`: `A` and `C` share the non-degenerate random `Σ`, so they are not
  independent. This holds for every design, every `ν > d − 1` and every `n, p ≥ 1`. The
  ADR observed it "in every example tried".
- `I(A;C) = I(C;A)`, so `excess(n, p) = excess(p, n)`.
- Literature: for `d = 1` this is the Student-t mutual-information correction of
  Arellano-Valle, Contreras-Reyes and Genton (2013, with the signs as corrected in 2024).
  In the known closed form `f(ν) + f(ν+n+p) − f(ν+n) − f(ν+p)` both the symmetry and the
  sign are plain to see. See the literature check at the top.

### W2. Expansion (paper sketch + numerical)

```
excess = n p d (d+1) / (4ν²) − d n p (−4d² + 3d(n+p) − 6d + 3(n+p) + 2) / (12 ν³) + O(ν⁻⁴)
```

The sketch: expand each term `j((ν−i)/2)` of `covGain_eq_sum` with the asymptotic series
of `ln Γ` and `ψ`. The series (DLMF 5.11.8, 5.15.8) were not re-read for this note.

Mathlib has no real digamma or its asymptotics, so this is not formalised. The script
checks both coefficients at `ν = 10⁷` with 50 digits for `(d,n,p) = (2,3,2), (3,2,5),
(1,1,1), (4,6,3)`. For ADR-0291's case `(d,n,p) = (2,3,2)` the relative correction is
`−19/(9ν) ≈ −2.11/ν`, which explains the "2.1/ν" rate the ADR measured. The leading
coefficient, "found by a high-precision evaluation … tested, not proved" in the ADR, is
here derived up to the unread DLMF expansions.

## D. ADR-0140: uniqueness of the maximum disc probability

*Hypotheses.*

- `D ⊂ ℝ^d` is convex, bounded, with non-empty interior.
- `m` has positive distance from `D` (`m ∉ closure D`).
- `Σ` is SPD.
- `P(c) = Pr_{N(m, cΣ)}(D)` for `c > 0`.

*Claim.* `P` has exactly one maximiser on `(0, ∞)`.

*Proof.*

1. **Change of variables.** Put `K = Σ^{−1/2}(D − m)` and `λ = c^{−1/2}`. Then
   `P(c) = γ(λK)` with `γ = N(0, I)`.
2. **Dilations combine** (`dilate_combination`, Lean): for convex `K`, `λᵢ ≥ 0` and
   `θ ∈ [0,1]`, `(1−θ)λ₁K + θλ₂K = ((1−θ)λ₁ + θλ₂)K`. The set `K` need not contain `0`.
3. **Log-concavity.** By Prékopa–Leindler (`γ` is log-concave; classical, not formalised),
   `F(λ) = γ(λK)` is log-concave on `(0, ∞)`.
4. **Analytic and positive.** `F(λ) = λ^d ∫_K φ(λy) dy` with `K` bounded, so `F` is real
   analytic and positive.
5. **Limits.**
   - As `λ → 0`: `F ≤ λ^d vol(K)(2π)^{−d/2} → 0`.
   - As `λ → ∞`: `λK` avoids the ball of radius `λ·dist(0, K)`, and `dist(0, K) > 0`, so
     `F → 0`.

   Hence the maximum is attained, and `F` is constant on no interval (identity theorem).
6. **Order-theoretic step** (`unique_maximizer_of_logConcave`, Lean): a positive
   log-concave function constant on no interval has at most one maximiser.
   `unique_maximizer_scaled` (Lean) carries this through `λ = c^{−1/2}`. ∎

*Consequence for the code* (`src/uncertis/stats/multivariate/ball_probability.py:664`). `P` is
unimodal in `log c`, so a bracketing scan followed by golden-section search converges to
*the* maximiser. ADR-0140's "uniqueness … for a strongly anisotropic covariance is not
proven" is closed, for every SPD `Σ` and every convex bounded `D` with `m ∉ closure D`.

*Hypothesis that matters.* If `m` lies on `∂D`, the limit at `λ → ∞` is
`γ(tangent cone) > 0` and the argument breaks. The code requires the mean outside the disc.

*Literature.* Log-concavity of `λ ↦ μ(λK)` for log-concave `μ` follows from Borell's and
Prékopa's theorems and is very likely known. Its use to settle the dilution-maximum
question was not found in the shallow search.

## B. ADR-0119: anytime-valid inference

### Betting confidence sequence

The Lean model follows `src/uncertis/stats/inference/testing/anytime_valid.py`: `_bet_sizes` (:492),
`_caps` (:524) and `betting_confidence_sequence` (:955).

*Hypotheses.*

- observations in `[0,1]`;
- sizes `≥ 0` and independent of `m` (true for `plug-in` and `fixed`; `_check_bet_rule`
  refuses negative fixed sizes);
- caps `c/m` and `c/(1−m)` with `0 ≤ c < 1`;
- the max-combination `max(θK⁺, (1−θ)K⁻)` with `θ ∈ [0,1]`.

*Lean results.*

- `K⁺` is non-increasing on `[0,1]` and `K⁻` non-decreasing; every factor is
  `≥ 1 − c > 0`.
- The non-rejected set is order-connected (an interval).
- If the endpoints are `0`/`1` or grid points rejected by `K⁺`/`K⁻` respectively, the set
  lies between them, as the docstring states. This holds for every grid resolution.

The theorems use exact reals, not the floating-point `log1p` sums.

*Not covered.*

- `agrapa`: the ADR says so itself.
- `hedged_capital_confidence_sequence(combine="mixture")` in
  `src/uncertis/measurement/design/sequential/betting.py`, a different function from a different ADR.
  A scan of 400 random data sets (`formal/scripts/check_mixture_quasiconvexity.py`) found
  its mixture log-capital **not quasi-convex in `m`**: the largest defect is `4.1e−3` in
  `log K`. For the max-combination the defect is `0`, as the Lean theorem predicts. No
  data set and α gave a non-interval rejection set, and a targeted α-scan on the worst
  case found none. That function's docstring calls the set an interval, citing Theorem 3
  of Waudby-Smith and Ramdas; the paper was not read for this note.

### e-BH

The code (`anytime_valid.py:316`) rejects the `k*` largest e-values, with
`k* = max{k : k e_(k) ≥ K/α}`. Every rejected e-value is then `≥ K/(α|R|)`.

- `fdp_le_of_selfConsistent` (pointwise, any dependence):
  `FDP ≤ (α/K) Σ_{H₀} e_i`.
- `fdr_le_of_selfConsistent` (expectation, null e-values with mean `≤ 1`):
  `FDR ≤ α|H₀|/K`.

No independence and no measurability of `R` is assumed.

### PPI weight

The code (`prediction_powered.py:291–297`) computes
`V(w) = max(0, vy − 2w·cv + w²vf)/n + w²vb/N` and tunes `w* = (cv/n)/(vf/n + vb/N)`.

- With `vy, vf, vb ≥ 0` and `cv² ≤ vy·vf` (true for sample moments), `V(w*) ≤ V(w)` for
  every `w`.
- The clip at 0 is never active.
- `population_variance_ratio` gives the ADR's `1 − ρ²/(1 + n/N)`.

## Q. ADR-0334: derivative of a posterior quantile

`quantile_deriv`. *Hypotheses:*

- `(ε, x) ↦ F_ε(x)` is Fréchet differentiable at `(0, q₀)` with partials `a = ∂_εF` and
  `b = ∂_xF = f(q₀) ≠ 0`;
- `ε ↦ q_ε` is differentiable at `0`;
- `F_ε(q_ε) = p` near `0`.

*Conclusion:* `q'(0) = −a/b`.

The differentiability of `q` would follow from the implicit function theorem under the
same conditions; it is assumed rather than derived. Joint differentiability holds for
exponential tilts when `u` has an exponential moment and the density is continuous and
positive at `q₀`; that last sentence is a paper remark, not formalised.

`normal_tilt_quantile_deriv`: the closed form used in the tests, derivative `v`.
