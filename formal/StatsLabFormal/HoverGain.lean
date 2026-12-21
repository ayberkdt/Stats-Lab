import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Prod
import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Tactic

/-!
# Position gain needed to hover near a rotating body

Relative motion under feedback obeys `x'' + C x' + S x = 0` with `S = K - H`, `K` the position
gain, `C` the velocity gain plus the Coriolis matrix, and `tr H = 2 |w|² - 4 π G ρ` by the
frequency sum rule. All modes are required to decay at least as fast as `e^(-σ t)`.

* `energy_antitone`, `stiffness_nonneg`: with a dissipative velocity gain, a motion that dies out
  forces `x ⬝ S x ≥ 0` (the Kelvin-Tait-Chetaev argument).
* `trace_ge`: a positive `S` whose six modes decay at rate `σ` has `tr S ≥ 3 σ²`.
* `gain_budget`: so `tr K ≥ tr H + 3 σ²`, whatever the shape of the body.
* `no_passive_capture`: with `K = 0` and `tr H > 0` some direction has `x ⬝ S x < 0`.
-/

open Matrix Filter Topology

namespace StatsLab.HoverGain

variable {n : Type*} [Fintype n]

/-- Energy of the relative motion. -/
noncomputable def energy (S : Matrix n n ℝ) (x v : n → ℝ) : ℝ := (v ⬝ᵥ v + x ⬝ᵥ S *ᵥ x) / 2

/-- The energy never grows when the velocity gain is dissipative. -/
theorem energy_antitone {S C : Matrix n n ℝ} (hS : S.IsSymm) (hC : ∀ v, 0 ≤ v ⬝ᵥ C *ᵥ v)
    {x v : ℝ → n → ℝ} (hx : ∀ t, HasDerivAt x (v t) t)
    (hv : ∀ t, HasDerivAt v (-(S *ᵥ x t) - C *ᵥ v t) t) :
    Antitone fun t => energy S (x t) (v t) := by
  have hd : ∀ t, HasDerivAt (fun t => energy S (x t) (v t)) (-(v t ⬝ᵥ C *ᵥ v t)) t := by
    intro t
    have hxi := fun i => hasDerivAt_pi.1 (hx t) i
    have hvi := fun i => hasDerivAt_pi.1 (hv t) i
    have h1 : HasDerivAt (fun t => v t ⬝ᵥ v t)
        (2 * (v t ⬝ᵥ (-(S *ᵥ x t) - C *ᵥ v t))) t := by
      have h := HasDerivAt.fun_sum (u := Finset.univ) fun i _ => (hvi i).mul (hvi i)
      refine (show HasDerivAt (fun t => v t ⬝ᵥ v t) _ t from h).congr_deriv ?_
      simp only [dotProduct, Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => by ring
    have h2 : HasDerivAt (fun t => x t ⬝ᵥ S *ᵥ x t) (2 * (v t ⬝ᵥ S *ᵥ x t)) t := by
      have hm : ∀ i, HasDerivAt (fun t => (S *ᵥ x t) i) ((S *ᵥ v t) i) t := fun i =>
        HasDerivAt.fun_sum (u := Finset.univ) fun j _ => (hxi j).const_mul (S i j)
      have h := HasDerivAt.fun_sum (u := Finset.univ) fun i _ => (hxi i).mul (hm i)
      refine (show HasDerivAt (fun t => x t ⬝ᵥ S *ᵥ x t) _ t from h).congr_deriv ?_
      have hs : x t ⬝ᵥ S *ᵥ v t = v t ⬝ᵥ S *ᵥ x t := by
        rw [dotProduct_mulVec, ← mulVec_transpose, hS.eq, dotProduct_comm]
      rw [Finset.sum_add_distrib]
      change v t ⬝ᵥ S *ᵥ x t + x t ⬝ᵥ S *ᵥ v t = _
      rw [hs]; ring
    have h := (h1.add h2).div_const 2
    refine (show HasDerivAt (fun t => energy S (x t) (v t)) _ t from h).congr_deriv ?_
    simp only [dotProduct_sub, dotProduct_neg]
    ring
  exact antitone_of_hasDerivAt_nonpos hd fun t => neg_nonpos.2 (hC _)

/-- If the motion released from rest at `x 0` dies out, then `x 0 ⬝ S x 0 ≥ 0`. -/
theorem stiffness_nonneg {S C : Matrix n n ℝ} (hS : S.IsSymm) (hC : ∀ v, 0 ≤ v ⬝ᵥ C *ᵥ v)
    {x v : ℝ → n → ℝ} (hx : ∀ t, HasDerivAt x (v t) t)
    (hv : ∀ t, HasDerivAt v (-(S *ᵥ x t) - C *ᵥ v t) t) (h0 : v 0 = 0)
    (lx : Tendsto x atTop (𝓝 0)) (lv : Tendsto v atTop (𝓝 0)) :
    0 ≤ x 0 ⬝ᵥ S *ᵥ x 0 := by
  have hc : Continuous fun p : (n → ℝ) × (n → ℝ) => energy S p.1 p.2 := by
    unfold energy
    fun_prop
  have hl : Tendsto (fun t => energy S (x t) (v t)) atTop (𝓝 0) := by
    have := (hc.tendsto (0, 0)).comp (lx.prodMk_nhds lv)
    simpa [energy, Function.comp_def] using this
  have := (energy_antitone hS hC hx hv).le_of_tendsto hl 0
  simp only [energy, h0, zero_dotProduct, zero_add] at this
  linarith

/-- The first-order system has the determinant of the stiffness matrix. -/
theorem det_companion [DecidableEq n] (S C : Matrix n n ℝ) :
    (fromBlocks (0 : Matrix n n ℝ) (1 : Matrix n n ℝ) (-S) (-C)).det = S.det := by
  have h : fromBlocks (0 : Matrix n n ℝ) (1 : Matrix n n ℝ) (-S) (-C)
      = fromBlocks (1 : Matrix n n ℝ) 0 (-C) (1 : Matrix n n ℝ)
        * fromBlocks (0 : Matrix n n ℝ) (1 : Matrix n n ℝ) (-S) 0 := by
    simp [fromBlocks_multiply]
  have h2 : fromBlocks (0 : Matrix n n ℝ) (1 : Matrix n n ℝ) (-S) 0
      = fromBlocks (0 : Matrix n n ℝ) (1 : Matrix n n ℝ) (-1 : Matrix n n ℝ) 0 * fromBlocks S 0 0 (1 : Matrix n n ℝ) := by
    simp [fromBlocks_multiply]
  have h3 : (fromBlocks (0 : Matrix n n ℝ) 1 (-1 : Matrix n n ℝ) 0).det = 1 := by
    have e : fromBlocks (0 : Matrix n n ℝ) 1 (-1 : Matrix n n ℝ) 0
        = fromBlocks (1 : Matrix n n ℝ) (1 : Matrix n n ℝ) 0 (1 : Matrix n n ℝ)
          * fromBlocks (1 : Matrix n n ℝ) 0 (-1 : Matrix n n ℝ) (1 : Matrix n n ℝ)
          * fromBlocks (1 : Matrix n n ℝ) (1 : Matrix n n ℝ) 0 (1 : Matrix n n ℝ) := by
      simp [fromBlocks_multiply]
    rw [e, det_mul, det_mul]
    simp
  rw [h, h2, det_mul, det_mul, h3]
  simp

/-- Arithmetic and geometric mean of three numbers. -/
theorem three_mean {a b c r : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ c)
    (h : r ^ 3 ≤ a * b * c) : 3 * r ≤ a + b + c := by
  have h1 : 27 * (a * b * c) ≤ (a + b + c) ^ 3 := by
    nlinarith [mul_nonneg ha (sq_nonneg (b - c)), mul_nonneg hb (sq_nonneg (a - c)),
      mul_nonneg hc (sq_nonneg (a - b)), mul_nonneg ha (sq_nonneg (a - b)),
      mul_nonneg ha (sq_nonneg (a - c)), mul_nonneg hb (sq_nonneg (b - a)),
      mul_nonneg hb (sq_nonneg (b - c)), mul_nonneg hc (sq_nonneg (c - a)),
      mul_nonneg hc (sq_nonneg (c - b))]
  refine le_of_pow_le_pow_left₀ (n := 3) (by norm_num) (by positivity) ?_
  calc (3 * r) ^ 3 = 27 * r ^ 3 := by ring
    _ ≤ 27 * (a * b * c) := by linarith
    _ ≤ _ := h1

/-- **Stiffness needed for a decay rate.** If `S` is positive semidefinite and the six modes `l`
of the motion, whose product is `det S`, have real parts at most `-σ`, then `tr S ≥ 3 σ²`. -/
theorem trace_ge {S : Matrix (Fin 3) (Fin 3) ℝ} (hS : S.PosSemidef) {σ : ℝ} (hσ : 0 ≤ σ)
    {l : Fin 6 → ℂ} (hl : ∀ i, (l i).re ≤ -σ) (hdet : ((S.det : ℝ) : ℂ) = ∏ i, l i) :
    3 * σ ^ 2 ≤ S.trace := by
  have hn : ∀ i, σ ≤ ‖l i‖ := fun i =>
    calc σ ≤ -(l i).re := by linarith [hl i]
      _ ≤ |(l i).re| := neg_le_abs _
      _ ≤ ‖l i‖ := Complex.abs_re_le_norm _
  have h1 : (σ ^ 2) ^ 3 ≤ S.det := by
    have h2 : ∏ _i : Fin 6, σ ≤ ∏ i, ‖l i‖ :=
      Finset.prod_le_prod (fun _ _ => hσ) fun i _ => hn i
    rw [← norm_prod, ← hdet, Complex.norm_real, Real.norm_eq_abs,
      abs_of_nonneg hS.det_nonneg] at h2
    calc (σ ^ 2) ^ 3 = ∏ _i : Fin 6, σ := by simp; ring
      _ ≤ _ := h2
  have ht := hS.isHermitian.trace_eq_sum_eigenvalues
  have hd := hS.isHermitian.det_eq_prod_eigenvalues
  simp only [Fin.sum_univ_three, Fin.prod_univ_three, RCLike.ofReal_real_eq_id, id_eq] at ht hd
  rw [hd] at h1
  rw [ht]
  exact three_mean (hS.eigenvalues_nonneg 0) (hS.eigenvalues_nonneg 1) (hS.eigenvalues_nonneg 2) h1

/-- **Gain budget.** The trace of the position gain is at least `tr H + 3 σ²`. For a point outside
a rotating body `tr H = 2 |w|²`, whatever its shape and wherever the point is. -/
theorem gain_budget {H K : Matrix (Fin 3) (Fin 3) ℝ} (hS : (K - H).PosSemidef) {σ : ℝ}
    (hσ : 0 ≤ σ) {l : Fin 6 → ℂ} (hl : ∀ i, (l i).re ≤ -σ)
    (hdet : (((K - H).det : ℝ) : ℂ) = ∏ i, l i) :
    H.trace + 3 * σ ^ 2 ≤ K.trace := by
  have := trace_ge hS hσ hl hdet
  rw [trace_sub] at this
  linarith

/-- The budget is enough: `K = H + σ² I` with the velocity gain `2 σ I - 2 W` turns the motion into
`x'' + 2 σ x' + σ² x = 0`, and has the trace of the bound. -/
theorem budget_attained (H : Matrix (Fin 3) (Fin 3) ℝ) (σ : ℝ) :
    (H + σ ^ 2 • (1 : Matrix (Fin 3) (Fin 3) ℝ)).trace = H.trace + 3 * σ ^ 2 := by
  simp [trace_add, trace_smul]
  ring

/-- Without a position gain some direction is pushed away: if `tr H > 0`, then `S = -H` has a
direction with `x ⬝ S x < 0`, so by `stiffness_nonneg` no dissipative velocity gain makes every
motion die out. -/
theorem no_passive_capture [DecidableEq n] {H : Matrix n n ℝ} (hH : 0 < H.trace) :
    ∃ x : n → ℝ, x ⬝ᵥ (-H) *ᵥ x < 0 := by
  by_contra h
  have h' : ∀ x : n → ℝ, 0 ≤ x ⬝ᵥ (-H) *ᵥ x := fun x => not_lt.1 fun hx => h ⟨x, hx⟩
  have : 0 ≤ (-H).trace := Finset.sum_nonneg fun i _ => by
    have := h' (Pi.single i 1)
    simpa using this
  rw [trace_neg] at this
  linarith

end StatsLab.HoverGain
