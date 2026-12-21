import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Probability.Independence.Integration
import Mathlib.Tactic

/-!
# The least fuel when the estimate changes at the fixes only

Between two fixes the growing coordinate, read in the periodic Floquet frame, is constant without a
correction. Fix `k + 1` adds an innovation that is independent of everything before. So the bounds
of the fuel need no stochastic calculus, and this file contains their whole proof
[EQ-AERO-SKFIX-001].

* `floor`: functions `F k` whose slope is at most the price of a correction, and which rise by at
  least `ρ k` on average with the next innovation, bound the fuel of every rule from below.
* `floor_with_cost`: the same with different functions before and after the corrections of a time.
* `ceiling`: one rule for which the opposite signs hold uses no more than the sum of `ρ k`.
* `accuracy_floor`: the same with a price `α` for the squared error gives a floor for each accuracy.
* `beyond`: a trigger that no correction improves on the grid is right beyond it, too.
* `rise_right`, `rise_left`: the conditions at the two edges of a band need opposite signs.
* `dual_floor`: a bound for a linear system of any size from an adapted process, the price of the
  state; `dual_step` is its inequality for one interval.
* `centre_step`, `mean_size`: corrections across the growing mode keep the coordinates that neither
  grow nor fade bounded in the mean, if they point inwards and never stop.
-/

open MeasureTheory ProbabilityTheory Finset

namespace StatsLab.StationKeepingFixes

variable {Ω E : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
  [NormedAddCommGroup E] [MeasurableSpace E] [BorelSpace E] [SecondCountableTopology E]

/-- The mean over the innovation and the mean over the past may be taken one after the other. -/
theorem mean_after_fix {y ξ : Ω → E} {F : E → ℝ} (hy : AEMeasurable y μ) (hξ : AEMeasurable ξ μ)
    (hi : IndepFun y ξ μ) (hF : Continuous F) (hint : Integrable (fun ω => F (y ω + ξ ω)) μ) :
    Integrable (fun x => ∫ e, F (x + e) ∂(μ.map ξ)) (μ.map y) ∧
      ∫ ω, F (y ω + ξ ω) ∂μ = ∫ ω, ∫ e, F (y ω + e) ∂(μ.map ξ) ∂μ := by
  have : IsProbabilityMeasure (μ.map ξ) := Measure.isProbabilityMeasure_map hξ
  have : IsProbabilityMeasure (μ.map y) := Measure.isProbabilityMeasure_map hy
  have hm := (indepFun_iff_map_prod_eq_prod_map_map hy hξ).1 hi
  have hc : Continuous (fun z : E × E => F (z.1 + z.2)) := hF.comp (by fun_prop)
  have hp : Integrable (fun z : E × E => F (z.1 + z.2)) ((μ.map y).prod (μ.map ξ)) := by
    rw [← hm]
    exact (integrable_map_measure hc.aestronglyMeasurable (hy.prodMk hξ)).2 hint
  refine ⟨hp.integral_prod_left, ?_⟩
  have h1 : ∫ ω, F (y ω + ξ ω) ∂μ = ∫ z, F (z.1 + z.2) ∂(μ.map fun ω => (y ω, ξ ω)) :=
    (integral_map (hy.prodMk hξ) hc.aestronglyMeasurable).symm
  rw [h1, hm, integral_prod _ hp, integral_map hy hp.integral_prod_left.aestronglyMeasurable]

/-- A rule: `x k` is the estimate after fix `k`, `y k` the one after the corrections made before
fix `k + 1`, and `ξ k` the innovation of fix `k + 1`. `y k` may depend on the past in any way. -/
structure Rule (μ : Measure Ω) (x y ξ : ℕ → Ω → E) : Prop where
  next : ∀ k ω, x (k + 1) ω = y k ω + ξ k ω
  meas_y : ∀ k, AEMeasurable (y k) μ
  meas_ξ : ∀ k, AEMeasurable (ξ k) μ
  indep : ∀ k, IndepFun (y k) (ξ k) μ

/-- **Floor over all rules, with a price for the error.** `cost k` is any charge that depends on the
estimate after the corrections; it is zero for the fuel alone. `F k` is the value before and `G k`
the one after the corrections of a time. They may differ, since a rule with a smallest impulse or a
fixed cost can correct once at each time. -/
theorem floor_with_cost {x y ξ : ℕ → Ω → E} (h : Rule μ x y ξ) {F G cost : ℕ → E → ℝ} {ρ : ℕ → ℝ}
    {fuel : ℕ → Ω → ℝ} (hF : ∀ k, Continuous (F k))
    (gain : ∀ k v, G k v + ρ k ≤ ∫ e, F (k + 1) (v + e) ∂(μ.map (ξ k)) + cost k v)
    (price : ∀ k ω, F k (x k ω) - G k (y k ω) ≤ fuel k ω)
    (ix : ∀ k, Integrable (fun ω => F k (x k ω)) μ)
    (iy : ∀ k, Integrable (fun ω => G k (y k ω)) μ)
    (ic : ∀ k, Integrable (fun ω => cost k (y k ω)) μ)
    (iu : ∀ k, Integrable (fuel k) μ) (n : ℕ) :
    ∑ k ∈ range n, ρ k + ∫ ω, F 0 (x 0 ω) ∂μ - ∫ ω, F n (x n ω) ∂μ ≤
      ∑ k ∈ range n, (∫ ω, fuel k ω ∂μ + ∫ ω, cost k (y k ω) ∂μ) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, sum_range_succ]
    have hint : Integrable (fun ω => F (n + 1) (y n ω + ξ n ω)) μ := by
      simpa only [h.next] using ix (n + 1)
    obtain ⟨i1, e1⟩ := mean_after_fix (h.meas_y n) (h.meas_ξ n) (h.indep n) (hF (n + 1)) hint
    have i2 : Integrable (fun ω => ∫ e, F (n + 1) (y n ω + e) ∂(μ.map (ξ n))) μ :=
      (integrable_map_measure i1.aestronglyMeasurable (h.meas_y n)).1 i1
    have a : ∫ ω, G n (y n ω) ∂μ + ρ n ≤
        ∫ ω, F (n + 1) (x (n + 1) ω) ∂μ + ∫ ω, cost n (y n ω) ∂μ := by
      simp only [h.next]
      rw [e1, ← integral_add i2 (ic n)]
      have : ∫ ω, (G n (y n ω) + ρ n) ∂μ = ∫ ω, G n (y n ω) ∂μ + ρ n := by
        rw [integral_add (iy n) (integrable_const _)]; simp
      rw [← this]
      exact integral_mono ((iy n).add (integrable_const _)) (i2.add (ic n))
        fun ω => gain n (y n ω)
    have b : ∫ ω, F n (x n ω) ∂μ - ∫ ω, G n (y n ω) ∂μ ≤ ∫ ω, fuel n ω ∂μ := by
      rw [← integral_sub (ix n) (iy n)]
      exact integral_mono ((ix n).sub (iy n)) (iu n) (price n)
    linarith

/-- **Floor over all rules.** -/
theorem floor {x y ξ : ℕ → Ω → E} (h : Rule μ x y ξ) {F : ℕ → E → ℝ} {ρ : ℕ → ℝ}
    {fuel : ℕ → Ω → ℝ} (hF : ∀ k, Continuous (F k))
    (gain : ∀ k v, F k v + ρ k ≤ ∫ e, F (k + 1) (v + e) ∂(μ.map (ξ k)))
    (price : ∀ k ω, F k (x k ω) - F k (y k ω) ≤ fuel k ω)
    (ix : ∀ k, Integrable (fun ω => F k (x k ω)) μ)
    (iy : ∀ k, Integrable (fun ω => F k (y k ω)) μ)
    (iu : ∀ k, Integrable (fuel k) μ) (n : ℕ) :
    ∑ k ∈ range n, ρ k + ∫ ω, F 0 (x 0 ω) ∂μ - ∫ ω, F n (x n ω) ∂μ ≤
      ∑ k ∈ range n, ∫ ω, fuel k ω ∂μ := by
  simpa using floor_with_cost h (G := F) (cost := fun _ _ => 0) hF (by simpa using gain) price ix iy
    (by simp) iu n

/-- **Floor for a given accuracy.** If the sum of the mean squared errors is at most `n ε²`, the fuel
is at least the sum of `ρ k` less `α n ε²` and the value left at the end. -/
theorem accuracy_floor {x y ξ : ℕ → Ω → E} (h : Rule μ x y ξ) {F err : ℕ → E → ℝ} {ρ : ℕ → ℝ}
    {fuel : ℕ → Ω → ℝ} {α ε : ℝ} (hα : 0 ≤ α) (hF : ∀ k, Continuous (F k))
    (gain : ∀ k v, F k v + ρ k ≤ ∫ e, F (k + 1) (v + e) ∂(μ.map (ξ k)) + α * err k v)
    (price : ∀ k ω, F k (x k ω) - F k (y k ω) ≤ fuel k ω)
    (ix : ∀ k, Integrable (fun ω => F k (x k ω)) μ)
    (iy : ∀ k, Integrable (fun ω => F k (y k ω)) μ)
    (ie : ∀ k, Integrable (fun ω => err k (y k ω)) μ)
    (iu : ∀ k, Integrable (fuel k) μ) (n : ℕ)
    (acc : ∑ k ∈ range n, ∫ ω, err k (y k ω) ∂μ ≤ n * ε ^ 2) :
    ∑ k ∈ range n, ρ k - α * (n * ε ^ 2) + ∫ ω, F 0 (x 0 ω) ∂μ - ∫ ω, F n (x n ω) ∂μ ≤
      ∑ k ∈ range n, ∫ ω, fuel k ω ∂μ := by
  have a := floor_with_cost h (G := F) (cost := fun k v => α * err k v) hF gain price ix iy
    (fun k => (ie k).const_mul α) iu n
  simp only [integral_const_mul, sum_add_distrib, ← mul_sum] at a
  have b := mul_le_mul_of_nonneg_left acc hα
  linarith

/-- **Ceiling.** The rule keeps `y k` in the set `B k`, in which `F` rises by at most `ρ k`, and its
corrections pay for themselves. -/
theorem ceiling {x y ξ : ℕ → Ω → E} (h : Rule μ x y ξ) {F : ℕ → E → ℝ} {ρ : ℕ → ℝ}
    {fuel : ℕ → Ω → ℝ} {B : ℕ → Set E} (hF : ∀ k, Continuous (F k))
    (stay : ∀ k ω, y k ω ∈ B k)
    (gain : ∀ k, ∀ v ∈ B k, ∫ e, F (k + 1) (v + e) ∂(μ.map (ξ k)) ≤ F k v + ρ k)
    (price : ∀ k ω, fuel k ω ≤ F k (x k ω) - F k (y k ω))
    (ix : ∀ k, Integrable (fun ω => F k (x k ω)) μ)
    (iy : ∀ k, Integrable (fun ω => F k (y k ω)) μ)
    (iu : ∀ k, Integrable (fuel k) μ) (n : ℕ) :
    ∑ k ∈ range n, ∫ ω, fuel k ω ∂μ ≤
      ∑ k ∈ range n, ρ k + ∫ ω, F 0 (x 0 ω) ∂μ - ∫ ω, F n (x n ω) ∂μ := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, sum_range_succ]
    have hint : Integrable (fun ω => F (n + 1) (y n ω + ξ n ω)) μ := by
      simpa only [h.next] using ix (n + 1)
    obtain ⟨i1, e1⟩ := mean_after_fix (h.meas_y n) (h.meas_ξ n) (h.indep n) (hF (n + 1)) hint
    have i2 : Integrable (fun ω => ∫ e, F (n + 1) (y n ω + e) ∂(μ.map (ξ n))) μ :=
      (integrable_map_measure i1.aestronglyMeasurable (h.meas_y n)).1 i1
    have a : ∫ ω, F (n + 1) (x (n + 1) ω) ∂μ ≤ ∫ ω, F n (y n ω) ∂μ + ρ n := by
      simp only [h.next]
      rw [e1]
      have : ∫ ω, (F n (y n ω) + ρ n) ∂μ = ∫ ω, F n (y n ω) ∂μ + ρ n := by
        rw [integral_add (iy n) (integrable_const _)]; simp
      rw [← this]
      exact integral_mono i2 ((iy n).add (integrable_const _)) fun ω => gain n _ (stay n ω)
    have b : ∫ ω, fuel n ω ∂μ ≤ ∫ ω, F n (x n ω) ∂μ - ∫ ω, F n (y n ω) ∂μ := by
      rw [← integral_sub (ix n) (iy n)]
      exact integral_mono (iu n) ((ix n).sub (iy n)) (price n)
    linarith

/-- **Beyond the trigger.** If no correction from a place up to `B` lowers `F` by more than its size
and a fixed cost, and `F` is a line of slope one beyond `B`, the same holds everywhere. -/
theorem beyond {F : ℝ → ℝ} {B κ : ℝ} (hκ : 0 ≤ κ)
    (h : ∀ x z, x ≤ B → z ≤ x → F x - F z ≤ x - z + κ) (line : ∀ x, B ≤ x → F x = F B + (x - B))
    (x z : ℝ) (hz : z ≤ x) : F x - F z ≤ x - z + κ := by
  rcases le_total x B with hx | hx
  · exact h x z hx hz
  · rcases le_total z B with hb | hb
    · have := h B z le_rfl hb
      rw [line x hx]
      linarith
    · rw [line x hx, line z hb]
      linarith

/-- **Positive edge.** A slope of at least `P` over the whole way from `y` up to `x` makes a
correction from `x` down to `y` pay for itself. A bound of the size of the slope is not enough. -/
theorem rise_right {F q : ℝ → ℝ} {P x y : ℝ} (hxy : y ≤ x) (hF : ∀ t, HasDerivAt F (q t) t)
    (hq : ∀ t ∈ Set.Icc y x, P ≤ q t) : P * |x - y| ≤ F x - F y := by
  rw [abs_of_nonneg (sub_nonneg.2 hxy)]
  refine Convex.mul_sub_le_image_sub_of_le_deriv (convex_Icc y x)
    (fun t _ => (hF t).continuousAt.continuousWithinAt)
    (fun t _ => (hF t).differentiableAt.differentiableWithinAt) (fun t ht => ?_)
    y (Set.left_mem_Icc.2 hxy) x (Set.right_mem_Icc.2 hxy) hxy
  rw [(hF t).deriv]
  exact hq t (interior_subset ht)

/-- **Negative edge.** Here the slope has to be at most `-P`. -/
theorem rise_left {F q : ℝ → ℝ} {P x y : ℝ} (hxy : x ≤ y) (hF : ∀ t, HasDerivAt F (q t) t)
    (hq : ∀ t ∈ Set.Icc x y, q t ≤ -P) : P * |x - y| ≤ F x - F y := by
  have a := rise_right (F := fun t => F (-t)) (q := fun t => -q (-t)) (P := P) (x := -x) (y := -y)
    (by linarith) (fun t => by simpa [Function.comp_def] using (hF (-t)).comp t (hasDerivAt_neg t))
    (fun t ht => by have := hq (-t) ⟨by linarith [ht.2], by linarith [ht.1]⟩; linarith)
  simpa [abs_sub_comm, neg_add_eq_sub] using a

/-- The size of the slope alone does not make a correction pay: with `F t = -t` it is one
everywhere, and a correction from one to zero lowers nothing. -/
theorem size_is_not_enough : ∃ F q : ℝ → ℝ, (∀ t, HasDerivAt F (q t) t) ∧ (∀ t, 1 ≤ |q t|) ∧
    ¬ 1 * |(1 : ℝ) - 0| ≤ F 1 - F 0 :=
  ⟨fun t => -t, fun _ => -1, fun t => hasDerivAt_neg t, by simp, by norm_num⟩

/-- **One step of the dual bound.** `a` is the price of the state after the fix, `p` that of the
velocity, at most one in size, and `q` the part of the price that the squared error pays for. -/
theorem dual_step {V W : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    [NormedAddCommGroup W] [InnerProductSpace ℝ W] {u p : V} {r q : W} {α : ℝ} (hα : 0 < α)
    (hp : ‖p‖ ≤ 1) :
    inner ℝ q r - inner ℝ p u - ‖q‖ ^ 2 / (4 * α) ≤ ‖u‖ + α * ‖r‖ ^ 2 := by
  have h1 : -inner ℝ p u ≤ ‖u‖ := by
    have a := (abs_le.1 (abs_real_inner_le_norm p u)).1
    have b := mul_le_mul_of_nonneg_right hp (norm_nonneg u)
    linarith
  have h2 : inner ℝ q r ≤ ‖q‖ ^ 2 / (4 * α) + α * ‖r‖ ^ 2 := by
    have a := real_inner_le_norm q r
    have b : ‖q‖ * ‖r‖ ≤ ‖q‖ ^ 2 / (4 * α) + α * ‖r‖ ^ 2 := by
      rw [← sub_nonneg]
      have : ‖q‖ ^ 2 / (4 * α) + α * ‖r‖ ^ 2 - ‖q‖ * ‖r‖
          = (‖q‖ - 2 * α * ‖r‖) ^ 2 / (4 * α) := by field_simp; ring
      rw [this]; positivity
    linarith
  linarith

omit [IsProbabilityMeasure μ] in
/-- **Dual floor for all coordinates.** `x k` is the estimate after fix `k`, `y k = x k + B (u k)` the
one after a correction, `x (k + 1) = A k (y k) + ξ k`, and `r k = C (y k)` the error in position. `a k`
is any adapted price of the state with a velocity part of size at most one. Its conditional mean
after the next fix is `b k`; `split` says that `a k` and `b k`, carried back, differ by a price of
the position only. The mean of `⟪a (k + 1), ξ k⟫` less the price of the errors is a floor. -/
theorem dual_floor {X V W : Type*} [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [NormedAddCommGroup V] [InnerProductSpace ℝ V] [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    {x y ξ a b : ℕ → Ω → X} {u p : ℕ → Ω → V} {r q : ℕ → Ω → W} {A : ℕ → X → X} {B : V → X} {α : ℝ}
    (hα : 0 < α) (hy : ∀ k ω, y k ω = x k ω + B (u k ω))
    (hx : ∀ k ω, x (k + 1) ω = A k (y k ω) + ξ k ω)
    (hp : ∀ k ω, inner ℝ (a k ω) (B (u k ω)) = inner ℝ (p k ω) (u k ω)) (h1 : ∀ k ω, ‖p k ω‖ ≤ 1)
    (split : ∀ k ω, inner ℝ (a k ω) (y k ω) - inner ℝ (b k ω) (A k (y k ω))
      = inner ℝ (q k ω) (r k ω))
    (mean : ∀ k, ∫ ω, inner ℝ (a (k + 1) ω) (A k (y k ω)) ∂μ
      = ∫ ω, inner ℝ (b k ω) (A k (y k ω)) ∂μ)
    (i1 : ∀ k, Integrable (fun ω => inner ℝ (a k ω) (x k ω)) μ)
    (i2 : ∀ k, Integrable (fun ω => inner ℝ (a (k + 1) ω) (A k (y k ω))) μ)
    (i3 : ∀ k, Integrable (fun ω => inner ℝ (b k ω) (A k (y k ω))) μ)
    (i4 : ∀ k, Integrable (fun ω => inner ℝ (a (k + 1) ω) (ξ k ω)) μ)
    (i5 : ∀ k, Integrable (fun ω => ‖u k ω‖) μ) (i6 : ∀ k, Integrable (fun ω => ‖r k ω‖ ^ 2) μ)
    (i7 : ∀ k, Integrable (fun ω => ‖q k ω‖ ^ 2) μ) (n : ℕ) :
    ∑ k ∈ range n, (∫ ω, inner ℝ (a (k + 1) ω) (ξ k ω) ∂μ - (∫ ω, ‖q k ω‖ ^ 2 ∂μ) / (4 * α))
        + ∫ ω, inner ℝ (a 0 ω) (x 0 ω) ∂μ - ∫ ω, inner ℝ (a n ω) (x n ω) ∂μ ≤
      ∑ k ∈ range n, (∫ ω, ‖u k ω‖ ∂μ + α * ∫ ω, ‖r k ω‖ ^ 2 ∂μ) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, sum_range_succ]
    have e : ∫ ω, inner ℝ (a (n + 1) ω) (x (n + 1) ω) ∂μ
        = ∫ ω, inner ℝ (b n ω) (A n (y n ω)) ∂μ + ∫ ω, inner ℝ (a (n + 1) ω) (ξ n ω) ∂μ := by
      simp only [hx, inner_add_right]
      rw [integral_add (i2 n) (i4 n), mean]
    have s : ∫ ω, inner ℝ (a n ω) (x n ω) ∂μ - ∫ ω, inner ℝ (b n ω) (A n (y n ω)) ∂μ
          - (∫ ω, ‖q n ω‖ ^ 2 ∂μ) / (4 * α)
        ≤ ∫ ω, ‖u n ω‖ ∂μ + α * ∫ ω, ‖r n ω‖ ^ 2 ∂μ := by
      have j1 := (i1 n).sub (i3 n)
      have j2 := (i7 n).div_const (4 * α)
      have j3 := (i6 n).const_mul α
      have m : ∫ ω, (inner ℝ (a n ω) (x n ω) - inner ℝ (b n ω) (A n (y n ω))
          - ‖q n ω‖ ^ 2 / (4 * α)) ∂μ ≤ ∫ ω, (‖u n ω‖ + α * ‖r n ω‖ ^ 2) ∂μ := by
        refine integral_mono (j1.sub j2) ((i5 n).add j3) fun ω => ?_
        have d := dual_step (u := u n ω) (r := r n ω) (q := q n ω) hα (h1 n ω)
        have g := split n ω
        have c : inner ℝ (a n ω) (y n ω) = inner ℝ (a n ω) (x n ω) + inner ℝ (p n ω) (u n ω) := by
          rw [hy, inner_add_right, hp]
        simp only
        linarith
      have m1 : ∫ ω, (inner ℝ (a n ω) (x n ω) - inner ℝ (b n ω) (A n (y n ω))
          - ‖q n ω‖ ^ 2 / (4 * α)) ∂μ = _ := integral_sub j1 j2
      have m2 : ∫ ω, (inner ℝ (a n ω) (x n ω) - inner ℝ (b n ω) (A n (y n ω))) ∂μ = _ :=
        integral_sub (i1 n) (i3 n)
      have m3 : ∫ ω, (‖u n ω‖ + α * ‖r n ω‖ ^ 2) ∂μ = _ := integral_add (i5 n) j3
      have m4 : ∫ ω, ‖q n ω‖ ^ 2 / (4 * α) ∂μ = (∫ ω, ‖q n ω‖ ^ 2 ∂μ) / (4 * α) :=
        integral_div _ _
      have m5 : ∫ ω, α * ‖r n ω‖ ^ 2 ∂μ = α * ∫ ω, ‖r n ω‖ ^ 2 ∂μ := integral_const_mul _ _
      linarith
    linarith

omit [IsProbabilityMeasure μ] in
/-- **One revolution of the part across.** `z` is the part of the deviation that neither grows nor
fades, in a norm that the free motion keeps, `w` the noise and `s` the corrections across. If they
point inwards with the effect `η` per unit of the fuel `f`, and the fuel that is to come has the mean
`m` whatever `z` is, the mean square falls by `2 η m` times the mean size, up to a constant. -/
theorem centre_step {Z : Type*} [NormedAddCommGroup Z] [InnerProductSpace ℝ Z]
    {z w s : Ω → Z} {f : Ω → ℝ} {η m C : ℝ} (hη : 0 ≤ η)
    (inward : ∀ ω, inner ℝ (z ω) (s ω) ≤ -(η * (f ω * ‖z ω‖)))
    (noise : ∫ ω, inner ℝ (z ω) (w ω) ∂μ = 0) (spent : m * ∫ ω, ‖z ω‖ ∂μ ≤ ∫ ω, f ω * ‖z ω‖ ∂μ)
    (small : ∫ ω, ‖w ω + s ω‖ ^ 2 ∂μ ≤ C) (j1 : Integrable (fun ω => ‖z ω‖ ^ 2) μ)
    (j2 : Integrable (fun ω => inner ℝ (z ω) (w ω)) μ) (j3 : Integrable (fun ω => f ω * ‖z ω‖) μ)
    (j4 : Integrable (fun ω => ‖w ω + s ω‖ ^ 2) μ)
    (j5 : Integrable (fun ω => ‖z ω + (w ω + s ω)‖ ^ 2) μ) :
    ∫ ω, ‖z ω + (w ω + s ω)‖ ^ 2 ∂μ ≤ ∫ ω, ‖z ω‖ ^ 2 ∂μ - 2 * η * m * ∫ ω, ‖z ω‖ ∂μ + C := by
  have h : ∫ ω, ‖z ω + (w ω + s ω)‖ ^ 2 ∂μ ≤ ∫ ω, ((‖z ω‖ ^ 2 + 2 * inner ℝ (z ω) (w ω))
      - (2 * η) * (f ω * ‖z ω‖) + ‖w ω + s ω‖ ^ 2) ∂μ := by
    refine integral_mono j5 (((j1.add (j2.const_mul 2)).sub (j3.const_mul (2 * η))).add j4)
      fun ω => ?_
    have := inward ω
    simp only [norm_add_sq_real (z ω), inner_add_right]
    linarith
  have e : ∫ ω, ((‖z ω‖ ^ 2 + 2 * inner ℝ (z ω) (w ω))
      - (2 * η) * (f ω * ‖z ω‖) + ‖w ω + s ω‖ ^ 2) ∂μ = _ :=
    integral_add ((j1.add (j2.const_mul 2)).sub (j3.const_mul (2 * η))) j4
  have e1 : ∫ ω, ((‖z ω‖ ^ 2 + 2 * inner ℝ (z ω) (w ω)) - (2 * η) * (f ω * ‖z ω‖)) ∂μ = _ :=
    integral_sub (j1.add (j2.const_mul 2)) (j3.const_mul (2 * η))
  have e2 : ∫ ω, (‖z ω‖ ^ 2 + 2 * inner ℝ (z ω) (w ω)) ∂μ = _ := integral_add j1 (j2.const_mul 2)
  rw [e, e1, e2, integral_const_mul, integral_const_mul, noise] at h
  nlinarith [mul_le_mul_of_nonneg_left spent hη]

/-- **Bounded mean size.** A mean square that falls by `c` times the mean size `a`, up to a constant,
keeps the mean of the mean sizes below `C / c`, but for a part that fades with the number of steps. -/
theorem mean_size {v a : ℕ → ℝ} {c C : ℝ} (hv : ∀ k, 0 ≤ v k)
    (step : ∀ k, v (k + 1) ≤ v k - c * a k + C) (n : ℕ) :
    c * ∑ k ∈ range n, a k ≤ v 0 + n * C := by
  have h : v n + c * ∑ k ∈ range n, a k ≤ v 0 + n * C := by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [sum_range_succ]
      push_cast
      linarith [step n]
  linarith [hv n]

end StatsLab.StationKeepingFixes
