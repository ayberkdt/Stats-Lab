/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

Identities and inequalities behind the error statements of the tensor methods. This file
imports nothing: `lean TensorErrors.lean` checks it without Mathlib.
-/

/-!
# Errors of tensor trains and of what is computed from them

The numbers belong to an ordered field `R`; sums are finite. The theorems are about exact
arithmetic. That the program computes these expressions, with bounds of the rounding errors, is
not part of the proofs.

* `product_of_trains`: one step of the row vectors of two trains, multiplied, is one step of
  the train whose matrices are Kronecker products (EQ-TEN-TT-001).
* `truncation_errors_add`: squares of errors that are orthogonal to each other add up. The parts
  that the truncations of a train drop at its bonds are of this kind (EQ-TEN-TT-002).
* `recurrence_error`: a disturbed recurrence of Chebyshev polynomials differs from the exact one
  by `∑ U (k - i) * d i` (EQ-TEN-ENC-007).
* `recurrence_error_size`: so its size is at most `∑ (k - i + 1) * size (d i)`, for any size
  that a factor between `-c` and `c` changes by `c` at most: the largest value, or the mean square.
* `goal_error`: with the residual of the solution weighted with an approximate adjoint, the
  error of a linear output is a product of two errors (EQ-TEN-PAR-003).
* `error_from_residual`: the length of an error from the length of a residual and a lower bound
  of the quadratic form (EQ-TEN-PAR-002). `goal_error_size` does the same for `goal_error`.
* `event_with_square_error`: a bound of a probability from another function and the mean square
  of the difference (EQ-CERT-TEN-003).
* `event_from_polynomial`: a bound of a probability from a function above an indicator
  (EQ-OPT-MOM-004).
-/

namespace StatsLab.TensorErrors

universe u v

/-! ### Finite sums -/

section Sums
variable {R : Type u} [Lean.Grind.CommRing R]

/-- Sum of the terms `f 0, ..., f (n - 1)`. -/
def total (f : Nat → R) : Nat → R
  | 0 => 0
  | n + 1 => total f n + f n

theorem total_congr {f g : Nat → R} (n : Nat) (h : ∀ i, i < n → f i = g i) :
    total f n = total g n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have h1 := ih (fun i hi => h i (by omega))
    have h2 := h n (by omega)
    simp only [total, h1, h2]

theorem total_combined (a b : R) (f g : Nat → R) (n : Nat) :
    total (fun i => a * f i + b * g i) n = a * total f n + b * total g n := by
  induction n with
  | zero => simp only [total]; grind
  | succ n ih => simp only [total, ih]; grind

theorem total_scaled (a : R) (f : Nat → R) (n : Nat) :
    total (fun i => a * f i) n = a * total f n := by
  induction n with
  | zero => simp only [total]; grind
  | succ n ih => simp only [total, ih]; grind

/-- **Product of trains.** `v` and `w` are the row vectors that two trains have reached,
`G` and `H` their next matrices for some value of the index. The row vector with the entries
`v a * w b` and the matrix with the entries `G a c * H b d` give the product of both results. -/
theorem product_of_trains (v w : Nat → R) (G H : Nat → Nat → R) (r s c d : Nat) :
    total (fun a => total (fun b => (v a * w b) * (G a c * H b d)) s) r
      = total (fun a => v a * G a c) r * total (fun b => w b * H b d) s := by
  have inner : ∀ a, total (fun b => (v a * w b) * (G a c * H b d)) s
      = total (fun b => w b * H b d) s * (v a * G a c) := by
    intro a
    have h : ∀ b, (v a * w b) * (G a c * H b d) = (v a * G a c) * (w b * H b d) := by
      intro b; grind
    simp only [h, total_scaled]
    grind
  simp only [inner, total_scaled]
  grind

/-- **Orthogonal errors.** `B` is a form that is additive in both arguments, `δ i` are errors with
`B (δ i) (δ j) = 0` for different `i` and `j`, and `e n` is the sum of the first `n` of them. -/
theorem truncation_errors_add {V : Type v} [Add V] (B : V → V → R) (zero : V)
    (left : ∀ x y z, B (x + y) z = B x z + B y z)
    (right : ∀ x y z, B x (y + z) = B x y + B x z)
    (zero_left : ∀ x, B zero x = 0) (zero_right : ∀ x, B x zero = 0)
    (δ e : Nat → V) (e0 : e 0 = zero) (step : ∀ n, e (n + 1) = e n + δ n)
    (apart : ∀ i j, i ≠ j → B (δ i) (δ j) = 0) :
    ∀ n, B (e n) (e n) = total (fun i => B (δ i) (δ i)) n := by
  have before : ∀ n j, n ≤ j → B (e n) (δ j) = 0 ∧ B (δ j) (e n) = 0 := by
    intro n
    induction n with
    | zero => intro j _; rw [e0]; exact ⟨zero_left _, zero_right _⟩
    | succ n ih =>
      intro j hj
      have h := ih j (by omega)
      have h1 := apart n j (by omega)
      have h2 := apart j n (by omega)
      rw [step, left, right]
      grind
  intro n
  induction n with
  | zero => rw [e0]; exact zero_left _
  | succ n ih =>
    have h := before n n (Nat.le_refl n)
    simp only [step, left, right, total, ih, h.1, h.2]
    grind

/-- **The recurrence of the polynomials of a value.** `T` are the Chebyshev polynomials at `y`,
`U` those of the second kind, and `t` is computed with a disturbance `d k` in every step. -/
theorem recurrence_error (y : R) (T t U d : Nat → R)
    (T0 : T 0 = 1) (T1 : T 1 = y) (hT : ∀ k, T (k + 2) = 2 * y * T (k + 1) - T k)
    (t0 : t 0 = 1) (t1 : t 1 = y)
    (ht : ∀ k, t (k + 2) = 2 * y * t (k + 1) - t k + d (k + 2))
    (U0 : U 0 = 1) (U1 : U 1 = 2 * y) (hU : ∀ k, U (k + 2) = 2 * y * U (k + 1) - U k)
    (d0 : d 0 = 0) (d1 : d 1 = 0) :
    ∀ k, t k - T k = total (fun i => U (k - i) * d i) (k + 1) := by
  have step : ∀ k, total (fun i => U (k + 2 - i) * d i) (k + 3)
      = 2 * y * total (fun i => U (k + 1 - i) * d i) (k + 2)
        - total (fun i => U (k - i) * d i) (k + 1) + d (k + 2) := by
    intro k
    have h : total (fun i => U (k + 2 - i) * d i) (k + 1)
        = 2 * y * total (fun i => U (k + 1 - i) * d i) (k + 1)
          + (-1) * total (fun i => U (k - i) * d i) (k + 1) := by
      rw [← total_combined]
      apply total_congr
      intro i hi
      have e1 : k + 2 - i = (k - i) + 2 := by omega
      have e2 : k + 1 - i = (k - i) + 1 := by omega
      simp only [e1, e2, hU]
      grind
    have a1 : k + 2 - (k + 1) = 1 := by omega
    have a2 : k + 2 - (k + 2) = 0 := by omega
    have a3 : k + 1 - (k + 1) = 0 := by omega
    show total _ (k + 1) + U (k + 2 - (k + 1)) * d (k + 1) + U (k + 2 - (k + 2)) * d (k + 2)
      = 2 * y * (total _ (k + 1) + U (k + 1 - (k + 1)) * d (k + 1)) - _ + _
    rw [h, a1, a2, a3, U0, U1]
    grind
  have both : ∀ k, (t k - T k = total (fun i => U (k - i) * d i) (k + 1)) ∧
      (t (k + 1) - T (k + 1) = total (fun i => U (k + 1 - i) * d i) (k + 2)) := by
    intro k
    induction k with
    | zero => constructor <;> simp [total, t0, T0, t1, T1, d0, d1] <;> grind
    | succ k ih =>
      refine ⟨ih.2, ?_⟩
      rw [step k, ← ih.1, ← ih.2, hT, ht]
      grind
  exact fun k => (both k).1

/-- **Errors of linear outputs.** `a` is a bilinear form, `u` solves `a u w = f w` for all `w`,
and `z` solves the adjoint equation `a v z = j v` for all `v`. For any `u'` and `z'` the output
`j u'` plus the residual of `u'` at `z'` misses `j u` by `a (u - u') (z - z')`. -/
theorem goal_error {V W : Type v} [Sub V] [Sub W] (a : V → W → R) (f : W → R) (j : V → R)
    (left : ∀ x y w, a (x - y) w = a x w - a y w)
    (right : ∀ x w z, a x (w - z) = a x w - a x z)
    (u u' : V) (z z' : W) (solves : ∀ w, a u w = f w) (adjoint : ∀ v, a v z = j v) :
    j u - (j u' + (f z' - a u' z')) = a (u - u') (z - z') := by
  rw [left, right, right, solves z', adjoint u, adjoint u']
  grind

end Sums

/-! ### Inequalities -/

section Order
open Lean.Grind
variable {R : Type u} [Field R] [LE R] [LT R] [Std.LawfulOrderLT R] [Std.IsLinearOrder R]
  [OrderedRing R]

theorem total_mono {f g : Nat → R} (n : Nat) (h : ∀ i, i < n → f i ≤ g i) :
    total f n ≤ total g n := by
  induction n with
  | zero => exact Std.le_refl _
  | succ n ih =>
    have h1 := ih (fun i hi => h i (by omega))
    have h2 := h n (by omega)
    simp only [total]
    grind

theorem square_nonneg (a : R) : 0 ≤ a * a := by
  rcases Std.le_total (a := (0 : R)) (b := a) with h | h
  · exact OrderedRing.mul_nonneg h h
  · have := OrderedRing.mul_nonneg (a := -a) (b := -a) (by grind) (by grind)
    grind

theorem between_of_square {a : R} (h : a * a ≤ 1) : -1 ≤ a ∧ a ≤ 1 := by
  constructor
  · rcases Std.le_total (a := (-1 : R)) (b := a) with h1 | h1
    · exact h1
    · have := OrderedRing.mul_nonneg (a := -1 - a) (b := -1 - a) (by grind) (by grind)
      grind
  · rcases Std.le_total (a := a) (b := (1 : R)) with h1 | h1
    · exact h1
    · have := OrderedRing.mul_nonneg (a := a - 1) (b := a - 1) (by grind) (by grind)
      grind

theorem product_between {y b c : R} (h1 : -1 ≤ y) (h2 : y ≤ 1) (h3 : -c ≤ b) (h4 : b ≤ c) :
    -c ≤ y * b ∧ y * b ≤ c := by
  have p1 := OrderedRing.mul_nonneg (a := 1 - y) (b := c + b) (by grind) (by grind)
  have p2 := OrderedRing.mul_nonneg (a := 1 + y) (b := c - b) (by grind) (by grind)
  have p3 := OrderedRing.mul_nonneg (a := 1 + y) (b := c + b) (by grind) (by grind)
  have p4 := OrderedRing.mul_nonneg (a := 1 - y) (b := c - b) (by grind) (by grind)
  constructor <;> grind

/-- The number `n` in the field, as a sum of ones. -/
def number (R : Type u) [Field R] : Nat → R
  | 0 => 0
  | n + 1 => number R n + 1

/-- Chebyshev polynomials of the second kind are at most `m + 1` between `-1` and `1`. -/
theorem second_kind_between (y : R) (h1 : -1 ≤ y) (h2 : y ≤ 1) (U : Nat → R)
    (U0 : U 0 = 1) (U1 : U 1 = 2 * y) (hU : ∀ k, U (k + 2) = 2 * y * U (k + 1) - U k) :
    ∀ m, -number R (m + 1) ≤ U m ∧ U m ≤ number R (m + 1) := by
  -- `U (k + 1) - y * U k` is the polynomial of the first kind, and the equation of Pell holds.
  have pell : ∀ k, (U (k + 1) - y * U k) * (U (k + 1) - y * U k)
      + (1 - y * y) * (U k * U k) = 1 := by
    intro k
    induction k with
    | zero => rw [U0, U1]; grind
    | succ k ih => rw [hU]; grind
  have first : ∀ k, -1 ≤ U (k + 1) - y * U k ∧ U (k + 1) - y * U k ≤ 1 := by
    intro k
    apply between_of_square
    have p1 := OrderedRing.mul_nonneg (a := 1 - y) (b := 1 + y) (by grind) (by grind)
    have p2 := OrderedRing.mul_nonneg (a := 1 - y * y) (b := U k * U k) (by grind)
      (square_nonneg _)
    have p3 := pell k
    grind
  intro m
  induction m with
  | zero => rw [U0]; simp only [number]; constructor <;> grind
  | succ m ih =>
    have p := product_between h1 h2 ih.1 ih.2
    have q := first m
    have e : number R (m + 1 + 1) = number R (m + 1) + 1 := rfl
    rw [e]
    constructor <;> grind

/-- **Size of the error of the recurrence.** The disturbances `d k` are functions of `x`, and
`size` is any measure of functions with the triangle inequality in which a factor between `-c` and
`c` counts `c` at most. The root of the mean square and the largest value are such measures. -/
theorem recurrence_error_size {X : Type v} (y : X → R) (h1 : ∀ x, -1 ≤ y x)
    (h2 : ∀ x, y x ≤ 1) (T t U d : Nat → X → R)
    (T0 : ∀ x, T 0 x = 1) (T1 : ∀ x, T 1 x = y x)
    (hT : ∀ k x, T (k + 2) x = 2 * y x * T (k + 1) x - T k x)
    (t0 : ∀ x, t 0 x = 1) (t1 : ∀ x, t 1 x = y x)
    (ht : ∀ k x, t (k + 2) x = 2 * y x * t (k + 1) x - t k x + d (k + 2) x)
    (U0 : ∀ x, U 0 x = 1) (U1 : ∀ x, U 1 x = 2 * y x)
    (hU : ∀ k x, U (k + 2) x = 2 * y x * U (k + 1) x - U k x)
    (d0 : ∀ x, d 0 x = 0) (d1 : ∀ x, d 1 x = 0)
    (size : (X → R) → R) (size_zero : size (fun _ => 0) ≤ 0)
    (triangle : ∀ f g, size (fun x => f x + g x) ≤ size f + size g)
    (factor : ∀ (c : R) (g f : X → R), (∀ x, -c ≤ g x ∧ g x ≤ c) →
      size (fun x => g x * f x) ≤ c * size f) (k : Nat) :
    size (fun x => t k x - T k x)
      ≤ total (fun i => number R (k - i + 1) * size (d i)) (k + 1) := by
  have known : (fun x => t k x - T k x)
      = fun x => total (fun i => U (k - i) x * d i x) (k + 1) := by
    funext x
    exact recurrence_error (y x) (fun k => T k x) (fun k => t k x) (fun k => U k x)
      (fun k => d k x) (T0 x) (T1 x) (fun k => hT k x) (t0 x) (t1 x) (fun k => ht k x)
      (U0 x) (U1 x) (fun k => hU k x) (d0 x) (d1 x) k
  rw [known]
  generalize k + 1 = n
  induction n with
  | zero => exact size_zero
  | succ n ih =>
    have a := triangle (fun x => total (fun i => U (k - i) x * d i x) n)
      (fun x => U (k - n) x * d n x)
    have b := factor (number R (k - n + 1)) (U (k - n)) (d n) (fun x =>
      second_kind_between (y x) (h1 x) (h2 x) (fun k => U k x) (U0 x) (U1 x)
        (fun k => hU k x) (k - n))
    simp only [total]
    grind

/-- **From a residual to an error.** `e` is the length of the error, `r` that of the residual.
The form is at least `a e²` and at most `e r` by the inequality of Cauchy and Schwarz. -/
theorem error_from_residual {a e r form : R} (he : 0 ≤ e) (hr : 0 ≤ r)
    (below : a * (e * e) ≤ form) (above : form ≤ e * r) : a * e ≤ r := by
  rcases Std.le_total (a := a * e) (b := r) with h | h
  · exact h
  · by_cases h0 : e = 0
    · rw [h0, Semiring.mul_zero]; exact hr
    · have pos : 0 < e := by grind
      by_cases h1 : r < a * e
      · have p := OrderedRing.mul_pos pos (b := a * e - r) (by grind)
        grind
      · grind

/-- If the error `g` of an output is at most the length `e` of the error times the length `s` of
the residual of the adjoint equation, its bound is a product of two residuals. -/
theorem goal_error_size {a e r s g : R} (ha : 0 ≤ a) (hs : 0 ≤ s) (size : g ≤ e * s)
    (first : a * e ≤ r) : a * g ≤ r * s := by
  have p1 := OrderedRing.mul_nonneg ha (b := e * s - g) (by grind)
  have p2 := OrderedRing.mul_nonneg hs (b := r - a * e) (by grind)
  grind

open Classical in
/-- **An event and an error in the mean square.** `w` are the weights of a law on `n` points. The
probability of `Q > t` is at most that of `H ≥ t - s` plus `E (Q - H)² / s²`. -/
theorem event_with_square_error (n : Nat) (w Q H : Nat → R) (hw : ∀ i, 0 ≤ w i) (t s : R)
    (hs : 0 < s) :
    s * s * total (fun i => if t < Q i then w i else 0) n
      ≤ s * s * total (fun i => if t - s ≤ H i then w i else 0) n
        + total (fun i => w i * ((Q i - H i) * (Q i - H i))) n := by
  rw [← total_scaled, ← total_scaled]
  have h : ∀ i, s * s * (if t < Q i then w i else 0)
      ≤ s * s * (if t - s ≤ H i then w i else 0) + w i * ((Q i - H i) * (Q i - H i)) := by
    intro i
    have p1 := OrderedRing.mul_nonneg (hw i) (square_nonneg (Q i - H i))
    have p2 := OrderedRing.mul_nonneg (square_nonneg s) (hw i)
    split
    · split
      · grind
      · -- The two functions differ by more than `s`.
        have far : 0 ≤ (Q i - H i) - s := by grind
        have p3 := OrderedRing.mul_nonneg far (b := (Q i - H i) + s) (by grind)
        have p4 := OrderedRing.mul_nonneg (hw i) p3
        grind
    · split <;> grind
  have sum := total_mono n (fun i _ => h i)
  have join : total (fun i => s * s * (if t - s ≤ H i then w i else 0)
      + w i * ((Q i - H i) * (Q i - H i))) n
      = total (fun i => s * s * (if t - s ≤ H i then w i else 0)) n
        + total (fun i => w i * ((Q i - H i) * (Q i - H i))) n := by
    have := total_combined (1 : R) 1 (fun i => s * s * (if t - s ≤ H i then w i else 0))
      (fun i => w i * ((Q i - H i) * (Q i - H i))) n
    simp only [Semiring.one_mul] at this
    exact this
  rw [← join]
  exact sum

open Classical in
/-- **A function above an indicator.** `q ≥ -m` on `[-1, 1]` and `q ≥ 1 - m` from the level `l`
on. For every law on `[-1, 1]` the probability of `y ≥ l` is at most `E q(y) + m E 1`. -/
theorem event_from_polynomial (n : Nat) (w y : Nat → R) (hw : ∀ i, 0 ≤ w i)
    (inside : ∀ i, -1 ≤ y i ∧ y i ≤ 1) (q : R → R) (l m : R)
    (above : ∀ v, -1 ≤ v → v ≤ 1 → -m ≤ q v)
    (event : ∀ v, l ≤ v → v ≤ 1 → 1 - m ≤ q v) :
    total (fun i => if l ≤ y i then w i else 0) n
      ≤ total (fun i => w i * q (y i)) n + m * total w n := by
  have h : ∀ i, (if l ≤ y i then w i else 0) ≤ 1 * (w i * q (y i)) + m * w i := by
    intro i
    have a := OrderedRing.mul_nonneg (hw i) (b := q (y i) + m)
      (by have := above (y i) (inside i).1 (inside i).2; grind)
    split
    · next hl =>
      have b := OrderedRing.mul_nonneg (hw i) (b := q (y i) + m - 1)
        (by have := event (y i) hl (inside i).2; grind)
      grind
    · grind
  have sum := total_mono n (fun i _ => h i)
  rw [total_combined] at sum
  simp only [Semiring.one_mul] at sum
  exact sum

end Order

end StatsLab.TensorErrors
