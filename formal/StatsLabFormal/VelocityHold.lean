import Mathlib.Analysis.Matrix.Spectrum
import Mathlib.LinearAlgebra.Matrix.SchurComplement
import Mathlib.Topology.Instances.Matrix
import Mathlib.Tactic

/-!
# Holding a point with velocity feedback

Relative motion near a point obeys `x'' + C x' + S x = 0`, with `S = K - H` for a position gain `K`
and `C` any real matrix: velocity gain plus Coriolis term. The modes are the zeros of
`det (z² I + z C + S)`.

* `growing_mode`: `det S < 0` leaves a real growing mode, whatever `C` is.
* `rate_le`: modes that all decay at rate `σ` need `σ ^ m ≤ det S`, with `m` the number of modes.
* `assign_diagonal`, `assign`: in three dimensions, if `S` is symmetric and not a multiple of the
  identity, velocity feedback gives every monic real sextic whose constant term is `det S`.
* `fastest`: so the rate `(det S)^(1/6)` is attained.
* `gain_gt`, `gain_attained`: if `det (-H) < 0`, a position gain that helps must stretch some
  direction more than `H` does, and a gain along one eigenvector is enough.
* `trace_sq`: twice `tr (H - K)` plus `tr D²` is the sum of the squared modes.
* `sphere_det`: the determinant for a point carried round by a rotating sphere.
-/

open Matrix

namespace StatsLab.VelocityHold

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- The matrix whose determinant vanishes at the modes. -/
def pencil {R : Type*} [CommRing R] (S C : Matrix n n R) (z : R) : Matrix n n R :=
  z ^ 2 • (1 : Matrix n n R) + z • C + S

omit [Fintype n] in
theorem pencil_zero {R : Type*} [CommRing R] (S C : Matrix n n R) : pencil S C 0 = S := by
  simp [pencil]

/-- With `det S < 0` no velocity gain removes the growing mode. -/
theorem growing_mode {S : Matrix n n ℝ} (hS : S.det < 0) (C : Matrix n n ℝ) :
    ∃ x : ℝ, 0 < x ∧ (pencil S C x).det = 0 := by
  have hq : Continuous fun e : ℝ => ((1 : Matrix n n ℝ) + e • C + e ^ 2 • S).det := by fun_prop
  have h0 : (0 : ℝ) < ((1 : Matrix n n ℝ) + (0 : ℝ) • C + (0 : ℝ) ^ 2 • S).det := by simp
  obtain ⟨d, hd, hball⟩ := Metric.eventually_nhds_iff.1 (hq.continuousAt.eventually (lt_mem_nhds h0))
  have he : (0 : ℝ) < d / 2 := by positivity
  have hpos := hball (show dist (d / 2) 0 < d by
    rw [Real.dist_eq, sub_zero, abs_of_pos he]; linarith)
  have hx : 0 < (d / 2)⁻¹ := by positivity
  have hP : 0 < (pencil S C (d / 2)⁻¹).det := by
    have : pencil S C (d / 2)⁻¹
        = ((d / 2)⁻¹) ^ 2 • ((1 : Matrix n n ℝ) + (d / 2) • C + (d / 2) ^ 2 • S) := by
      have hne := he.ne'
      simp only [pencil, smul_add, smul_smul]
      congr 2
      · congr 1; field_simp
      · rw [← mul_pow, inv_mul_cancel₀ hne, one_pow, one_smul]
    rw [this, det_smul]
    exact mul_pos (pow_pos (pow_pos hx 2) _) hpos
  have hc : ContinuousOn (fun x => (pencil S C x).det) (Set.Icc 0 (d / 2)⁻¹) := by
    unfold pencil; fun_prop
  obtain ⟨x, hx', hz⟩ := intermediate_value_Icc hx.le hc
    (show (0 : ℝ) ∈ Set.Icc _ _ from ⟨by simpa [pencil_zero] using hS.le, hP.le⟩)
  refine ⟨x, lt_of_le_of_ne hx'.1 fun h => ?_, hz⟩
  subst h
  simp only [pencil_zero] at hz
  exact hS.ne hz

/-- Modes that all decay at rate `σ` bound the determinant of the stiffness from below. -/
theorem rate_le {m : ℕ} (S C : Matrix n n ℝ) {σ : ℝ} (hσ : 0 ≤ σ) (l : Fin m → ℂ)
    (hl : ∀ i, (l i).re ≤ -σ)
    (hp : ∀ z : ℂ, (pencil (S.map (↑)) (C.map (↑)) z : Matrix n n ℂ).det = ∏ i, (z - l i)) :
    σ ^ m ≤ S.det := by
  have hreal : ∀ x : ℝ, (((pencil S C x).det : ℝ) : ℂ) = ∏ i, ((x : ℂ) - l i) := by
    intro x
    rw [← hp, ← Complex.ofRealHom_eq_coe, RingHom.map_det]
    congr 1
    ext i j
    by_cases h : i = j <;> simp [pencil, h]
  have hz := hreal 0
  rw [pencil_zero] at hz
  have habs : σ ^ m ≤ |S.det| := by
    have h1 : |S.det| = ∏ i, ‖l i‖ := by
      rw [← Real.norm_eq_abs, ← Complex.norm_real, hz, norm_prod]
      simp
    rw [h1]
    calc σ ^ m = ∏ _i : Fin m, σ := by simp
      _ ≤ _ := Finset.prod_le_prod (fun _ _ => hσ) fun i _ => by
        have := Complex.abs_re_le_norm (l i)
        have h2 := neg_abs_le (l i).re
        linarith [hl i]
  rcases lt_or_ge S.det 0 with hneg | hge
  · obtain ⟨x, hx, h0⟩ := growing_mode hneg C
    have h := hreal x
    rw [h0, Complex.ofReal_zero] at h
    obtain ⟨i, -, hi⟩ := Finset.prod_eq_zero_iff.1 h.symm
    have : (l i).re = x := by rw [← sub_eq_zero.1 hi]; simp
    linarith [hl i]
  · rwa [abs_of_nonneg hge] at habs

/-- Every real sextic with constant term `a b c` is reached from the stiffness `diag (a, b, c)`. -/
theorem assign_diagonal {a b c : ℝ} (hb : b ≠ 0) (hac : a ≠ c) (p1 p2 p3 p4 p5 : ℝ) :
    ∃ C : Matrix (Fin 3) (Fin 3) ℝ, ∀ z : ℂ,
      (pencil ((diagonal ![a, b, c]).map (↑)) (C.map (↑)) z : Matrix (Fin 3) (Fin 3) ℂ).det
        = z ^ 6 + p1 * z ^ 5 + p2 * z ^ 4 + p3 * z ^ 3 + p4 * z ^ 2 + p5 * z + a * b * c := by
  have hd : c - a ≠ 0 := sub_ne_zero.2 hac.symm
  obtain ⟨x, w, h1, h5⟩ : ∃ x w : ℝ, x + w = p1 ∧ x * b * c + w * a * b = p5 :=
    ⟨(p5 / b - p1 * a) / (c - a), (p1 * c - p5 / b) / (c - a), by field_simp; ring,
      by field_simp; ring⟩
  obtain ⟨P, R, h2, h4⟩ : ∃ P R : ℝ, a + b + c + x * w - (P + R) = p2 ∧
      a * b + a * c + b * c + x * w * b - (P * c + R * a) = p4 := by
    set A := a + b + c + x * w - p2
    set B := a * b + a * c + b * c + x * w * b - p4
    refine ⟨(B - A * a) / (c - a), (A * c - B) / (c - a), ?_, ?_⟩
    · have : (B - A * a) / (c - a) + (A * c - B) / (c - a) = A := by field_simp; ring
      rw [this]; ring
    · have : (B - A * a) / (c - a) * c + (A * c - B) / (c - a) * a = B := by field_simp; ring
      rw [this]; ring
  set X := p3 - (x * (b + c) + w * (a + b)) + P * w + R * x with hX
  refine ⟨!![x, 1, 0; P, 0, 1; X, R, w], fun z => ?_⟩
  have c1 : (p1 : ℂ) = x + w := by rw [← h1]; push_cast; ring
  have c5 : (p5 : ℂ) = x * b * c + w * a * b := by rw [← h5]; push_cast; ring
  have c2 : (p2 : ℂ) = a + b + c + x * w - (P + R) := by rw [← h2]; push_cast; ring
  have c4 : (p4 : ℂ) = a * b + a * c + b * c + x * w * b
      - (P * c + R * a) := by rw [← h4]; push_cast; ring
  have c3 : (X : ℂ) = p3 - (x * (b + c) + w * (a + b)) + P * w + R * x := by
    rw [hX]; push_cast; ring
  rw [det_fin_three]
  simp [pencil, c3]
  rw [c1, c2, c4, c5]
  ring

/-- The same spectrum follows after an orthogonal change of axes. -/
theorem assign {S : Matrix (Fin 3) (Fin 3) ℝ} (hS : S.IsHermitian) (hdet : S.det ≠ 0)
    (hne : ∀ c : ℝ, S ≠ c • (1 : Matrix (Fin 3) (Fin 3) ℝ)) (p1 p2 p3 p4 p5 : ℝ) :
    ∃ C : Matrix (Fin 3) (Fin 3) ℝ, ∀ z : ℂ,
      (pencil (S.map (↑)) (C.map (↑)) z : Matrix (Fin 3) (Fin 3) ℂ).det
        = z ^ 6 + p1 * z ^ 5 + p2 * z ^ 4 + p3 * z ^ 3 + p4 * z ^ 2 + p5 * z + S.det := by
  obtain ⟨U, V, d, hUV, hSd⟩ : ∃ (U V : Matrix (Fin 3) (Fin 3) ℝ) (d : Fin 3 → ℝ),
      U * V = 1 ∧ S = U * diagonal d * V := by
    refine ⟨hS.eigenvectorUnitary, star hS.eigenvectorUnitary, hS.eigenvalues, ?_, ?_⟩
    · exact Unitary.mul_star_self_of_mem hS.eigenvectorUnitary.2
    · have := hS.spectral_theorem
      simpa [Unitary.conjStarAlgAut_apply, Function.comp_def] using this
  have hVU : V * U = 1 := mul_eq_one_comm.1 hUV
  have hprod : S.det = ∏ i, d i := by
    rw [hSd, det_mul, det_mul, mul_right_comm, ← det_mul, hUV, det_one, one_mul, det_diagonal]
  obtain ⟨i, j, hij⟩ : ∃ i j, d i ≠ d j := by
    by_contra h
    push Not at h
    apply hne (d 0)
    have : diagonal d = d 0 • (1 : Matrix (Fin 3) (Fin 3) ℝ) := by
      rw [smul_one_eq_diagonal]; congr 1; ext i; exact h i 0
    rw [hSd, this, Matrix.mul_smul, mul_one, Matrix.smul_mul, hUV]
  obtain ⟨e, he⟩ : ∃ e : Equiv.Perm (Fin 3), d (e 0) ≠ d (e 2) := by
    by_cases h02 : d 0 = d 2
    · have h12 : d 0 ≠ d 1 := by
        intro h01
        have : ∀ k, d k = d 0 := by
          intro k; fin_cases k
          · rfl
          · exact h01.symm
          · exact h02.symm
        exact hij ((this i).trans (this j).symm)
      exact ⟨Equiv.swap 1 2, by simpa [Equiv.swap_apply_def] using h12⟩
    · exact ⟨1, by simpa using h02⟩
  have hd1 : d (e 1) ≠ 0 := by
    intro h
    exact hdet (hprod.trans (Finset.prod_eq_zero (Finset.mem_univ (e 1)) h))
  obtain ⟨C, hC⟩ := assign_diagonal hd1 he p1 p2 p3 p4 p5
  refine ⟨U * C.submatrix e.symm e.symm * V, fun z => ?_⟩
  have hdiag : diagonal d = (diagonal ![d (e 0), d (e 1), d (e 2)]).submatrix e.symm e.symm := by
    rw [submatrix_diagonal_equiv]
    congr 1
    ext k
    obtain ⟨m, rfl⟩ := e.surjective k
    fin_cases m <;> simp
  let f : Matrix (Fin 3) (Fin 3) ℝ → Matrix (Fin 3) (Fin 3) ℂ := fun M => M.map (↑)
  have fm : ∀ M N, f (M * N) = f M * f N := fun M N => Matrix.map_mul (f := Complex.ofRealHom)
  have hUV' : f U * f V = 1 := by
    rw [← fm, hUV]; exact Matrix.map_one _ Complex.ofReal_zero Complex.ofReal_one
  have key : pencil (f S) (f (U * C.submatrix e.symm e.symm * V)) z
      = f U * (pencil (f (diagonal ![d (e 0), d (e 1), d (e 2)])) (f C) z).submatrix e.symm e.symm
        * f V := by
    have h1 : (pencil (f (diagonal ![d (e 0), d (e 1), d (e 2)])) (f C) z).submatrix e.symm e.symm
        = z ^ 2 • (1 : Matrix (Fin 3) (Fin 3) ℂ) + z • f (C.submatrix e.symm e.symm)
          + f (diagonal d) := by
      rw [hdiag]
      ext a b
      simp [pencil, f, Matrix.one_apply, diagonal_apply]
    rw [h1, hSd]
    simp only [fm, pencil, mul_add, add_mul, Matrix.mul_smul, Matrix.smul_mul, mul_one, hUV']
  change (pencil (f S) (f (U * C.submatrix e.symm e.symm * V)) z).det = _
  rw [key, det_mul, det_mul, mul_right_comm, ← det_mul, hUV', det_one, one_mul,
    det_submatrix_equiv_self]
  have : (S.det : ℂ) = d (e 0) * d (e 1) * d (e 2) := by
    rw [hprod, ← Equiv.prod_comp e d, Fin.prod_univ_three]; push_cast; ring
  rw [this]
  exact hC z

/-- The largest rate compatible with `det S` is attained by all six modes at once. -/
theorem fastest {S : Matrix (Fin 3) (Fin 3) ℝ} (hS : S.IsHermitian) {σ : ℝ} (hσ : 0 < σ)
    (hdet : S.det = σ ^ 6) :
    ∃ C : Matrix (Fin 3) (Fin 3) ℝ, ∀ z : ℂ,
      (pencil (S.map (↑)) (C.map (↑)) z : Matrix (Fin 3) (Fin 3) ℂ).det = (z + σ) ^ 6 := by
  by_cases h : ∃ c : ℝ, S = c • (1 : Matrix (Fin 3) (Fin 3) ℝ)
  · obtain ⟨c, rfl⟩ := h
    have hc : c ^ 3 = (σ ^ 2) ^ 3 := by
      have : c ^ 3 = σ ^ 6 := by simpa [det_smul] using hdet
      rw [this]; ring
    have hc' : c = σ ^ 2 := (Odd.strictMono_pow (by decide : Odd 3)).injective hc
    subst hc'
    refine ⟨(2 * σ) • 1, fun z => ?_⟩
    have : (pencil (((σ ^ 2) • (1 : Matrix (Fin 3) (Fin 3) ℝ)).map (↑))
        (((2 * σ) • (1 : Matrix (Fin 3) (Fin 3) ℝ)).map (↑)) z : Matrix (Fin 3) (Fin 3) ℂ)
        = (z + σ) ^ 2 • 1 := by
      ext i j
      by_cases hij : i = j
      · simp [pencil, hij]; ring
      · simp [pencil, hij]
    rw [this, det_smul, det_one, Fintype.card_fin]
    ring
  · push Not at h
    have h0 : S.det ≠ 0 := by rw [hdet]; positivity
    obtain ⟨C, hC⟩ := assign hS h0 h (6 * σ) (15 * σ ^ 2) (20 * σ ^ 3) (15 * σ ^ 4) (6 * σ ^ 5)
    refine ⟨C, fun z => ?_⟩
    rw [hC z, hdet]; push_cast; ring

/-- A position gain that turns the sign of the determinant stretches some direction more than the
force Jacobian does. -/
theorem gain_gt {H K : Matrix n n ℝ} (h0 : (-H).det < 0) (h1 : 0 < (K - H).det) :
    ∃ v : n → ℝ, v ≠ 0 ∧ ∃ t : ℝ, 0 < t ∧ t < 1 ∧ H *ᵥ v = t • (K *ᵥ v) ∧ K *ᵥ v ≠ 0 := by
  have hc : ContinuousOn (fun t : ℝ => (t • K - H).det) (Set.Icc 0 1) := by fun_prop
  obtain ⟨t, ht, hz⟩ := intermediate_value_Icc zero_le_one hc
    (show (0 : ℝ) ∈ Set.Icc _ _ from ⟨by simpa using h0.le, by simpa using h1.le⟩)
  have ht0 : t ≠ 0 := by rintro rfl; simp at hz; simp [hz] at h0
  have ht1 : t ≠ 1 := by rintro rfl; simp at hz; simp [hz] at h1
  obtain ⟨v, hv, hv0⟩ := exists_mulVec_eq_zero_iff.2 hz
  have he : H *ᵥ v = t • (K *ᵥ v) := by
    rw [sub_mulVec, smul_mulVec, sub_eq_zero] at hv0
    exact hv0.symm
  refine ⟨v, hv, t, lt_of_le_of_ne ht.1 ht0.symm, lt_of_le_of_ne ht.2 ht1, he, fun hK => ?_⟩
  have : (-H).det = 0 := exists_mulVec_eq_zero_iff.1 ⟨v, hv, by rw [neg_mulVec, he, hK]; simp⟩
  exact h0.ne this

/-- A gain along one unit eigenvector scales the determinant by `1 - κ / l`. -/
theorem gain_attained {H : Matrix n n ℝ} {e : n → ℝ} {l : ℝ} (hl : l ≠ 0) (he : H *ᵥ e = l • e)
    (h1 : e ⬝ᵥ e = 1) (κ : ℝ) :
    (κ • vecMulVec e e - H).det = (1 - κ / l) * (-H).det := by
  have hm : κ • vecMulVec e e - H = -H * (1 + vecMulVec ((-(κ / l)) • e) e) := by
    rw [mul_add, mul_one, mul_vecMulVec, neg_mulVec, mulVec_smul, he, smul_smul, ← neg_smul]
    have : -(-(κ / l) * l) = κ := by field_simp
    rw [this, smul_vecMulVec]
    abel
  rw [hm, det_mul, vecMulVec_eq Unit, det_one_add_replicateCol_mul_replicateRow, dotProduct_smul,
    h1, smul_eq_mul]
  ring

/-- The trace of the squared state matrix, which is the sum of the squared modes. -/
theorem trace_sq (M D : Matrix n n ℝ) :
    ((fromBlocks 0 1 M (-D)) * (fromBlocks 0 1 M (-D))).trace = 2 * M.trace + (D * D).trace := by
  rw [fromBlocks_multiply]
  simp only [Matrix.trace, Fintype.sum_sum_type, diag_apply, fromBlocks_apply₁₁, fromBlocks_apply₂₂]
  simp [Finset.sum_add_distrib]
  ring

/-- Determinant of the effective Jacobian for a point carried round by a rotating sphere: `k` is
`μ / r³`, `W` the rate and `(s, 0, c)` the direction of the point, with the axis along `z`. -/
theorem sphere_det (k W s c : ℝ) (h : s ^ 2 + c ^ 2 = 1) :
    (!![k * (3 * s ^ 2 - 1) + W ^ 2, 0, 3 * k * s * c;
        0, W ^ 2 - k, 0;
        3 * k * s * c, 0, k * (3 * c ^ 2 - 1)] : Matrix (Fin 3) (Fin 3) ℝ).det
      = (W ^ 2 - k) * k * (2 * W ^ 2 - 2 * k - 3 * W ^ 2 * s ^ 2) := by
  have hc : c ^ 2 = 1 - s ^ 2 := by linarith
  rw [det_fin_three]
  simp
  linear_combination (W ^ 2 - k) * k * (3 * W ^ 2 - 3 * k) * hc

end StatsLab.VelocityHold
