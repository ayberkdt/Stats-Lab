/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

Statements behind the proofs about sets, safety and rotations. This file imports nothing:
`lean SetsAndGroups.lean` checks it without Mathlib.
-/

/-!
# Sets, safety and rotations

The numbers belong to an ordered field `R`, or to a commutative ring where no order is needed;
sums are finite. The theorems are about exact arithmetic and discrete time. That the program
computes these expressions, with bounds of the rounding errors, is not part of the proofs, and
neither is the step from discrete to continuous time.

* `multipliers_bound`: any multipliers bound a linear program over a box (EQ-SETS-LP-001).
* `no_solution`: multipliers with a negative bound prove that the program has no solution.
* `stays_in_ball`: a ball with `m + q r ≤ r` is never left (EQ-REACH-INV-001).
* `sum_in_ball`: the same radius bounds all sums of later effects.
* `worst_force`, `worst_force_reached`: the largest effect of forces of bounded size, and forces
  that reach it (EQ-REACH-WORST-001).
* `barrier_not_crossed`: a function that falls in the sense of `B' + k B ≤ 0`, step by step, never
  becomes positive (EQ-DYN-BARRIER-001).
* `chance_of_unsafe`: a function that is at least one at unsafe states bounds their probability by
  its mean, and `mean_after_steps` bounds the mean (EQ-DYN-BARRIER-002).
* `energy_of_parts`: the energy of a sum of parts against that of another sum with smaller shares,
  also if every part is only nearly positive (EQ-REDUCE-PARAM-003).
* `length_of_product`, `turn_keeps_products`, `turn_of_product`: quaternions of length one stay so,
  give orthogonal matrices, and multiply like them (EQ-LIE-GROUP-001).
* `jacobi_turns`, `jacobi_motions`: the brackets of so(3) and se(3) satisfy the identity of Jacobi
  (EQ-LIE-ALG-001).
-/

namespace StatsLab.SetsAndGroups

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

theorem total_add (f g : Nat → R) (n : Nat) :
    total (fun i => f i + g i) n = total f n + total g n := by
  induction n with
  | zero => simp only [total]; grind
  | succ n ih => simp only [total, ih]; grind

theorem total_scaled (a : R) (f : Nat → R) (n : Nat) :
    total (fun i => a * f i) n = a * total f n := by
  induction n with
  | zero => simp only [total]; grind
  | succ n ih => simp only [total, ih]; grind

theorem total_zero (n : Nat) : total (fun _ => (0 : R)) n = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [total, ih]; grind

theorem total_swap (f : Nat → Nat → R) (n m : Nat) :
    total (fun j => total (fun i => f i j) m) n = total (fun i => total (fun j => f i j) n) m := by
  induction n with
  | zero => simp only [total, total_zero]
  | succ n ih => simp only [total, ih, total_add]

end Sums

/-! ### Rotations and motions -/

section Rotations
variable {R : Type u} [Lean.Grind.CommRing R]

/-- **Length of a product of quaternions.** -/
theorem length_of_product (a b c d p q r s : R) :
    (a * p - b * q - c * r - d * s) * (a * p - b * q - c * r - d * s)
      + (a * q + b * p + c * s - d * r) * (a * q + b * p + c * s - d * r)
      + (a * r - b * s + c * p + d * q) * (a * r - b * s + c * p + d * q)
      + (a * s + b * r - c * q + d * p) * (a * s + b * r - c * q + d * p)
      = (a * a + b * b + c * c + d * d) * (p * p + q * q + r * r + s * s) := by
  grind

/-- A quaternion. -/
structure Quaternion (R : Type u) where
  /-- The real part. -/
  a : R
  /-- The first part of the vector. -/
  b : R
  /-- The second part of the vector. -/
  c : R
  /-- The third part of the vector. -/
  d : R

/-- The product of two quaternions. -/
def Quaternion.times (x y : Quaternion R) : Quaternion R where
  a := x.a * y.a - x.b * y.b - x.c * y.c - x.d * y.d
  b := x.a * y.b + x.b * y.a + x.c * y.d - x.d * y.c
  c := x.a * y.c - x.b * y.d + x.c * y.a + x.d * y.b
  d := x.a * y.d + x.b * y.c - x.c * y.b + x.d * y.a

/-- The square of the length. -/
def Quaternion.square (x : Quaternion R) : R := x.a * x.a + x.b * x.b + x.c * x.c + x.d * x.d

/-- A vector with three entries. -/
structure Vector3 (R : Type u) where
  /-- The first entry. -/
  x : R
  /-- The second entry. -/
  y : R
  /-- The third entry. -/
  z : R

/-- The scalar product. -/
def Vector3.dot (v w : Vector3 R) : R := v.x * w.x + v.y * w.y + v.z * w.z

/-- The vector that the matrix of a quaternion gives. For the length one this is a rotation. -/
def Quaternion.turn (q : Quaternion R) (v : Vector3 R) : Vector3 R where
  x := (q.a * q.a + q.b * q.b - q.c * q.c - q.d * q.d) * v.x
    + 2 * (q.b * q.c - q.a * q.d) * v.y + 2 * (q.b * q.d + q.a * q.c) * v.z
  y := 2 * (q.b * q.c + q.a * q.d) * v.x
    + (q.a * q.a - q.b * q.b + q.c * q.c - q.d * q.d) * v.y + 2 * (q.c * q.d - q.a * q.b) * v.z
  z := 2 * (q.b * q.d - q.a * q.c) * v.x + 2 * (q.c * q.d + q.a * q.b) * v.y
    + (q.a * q.a - q.b * q.b - q.c * q.c + q.d * q.d) * v.z

theorem square_of_product (x y : Quaternion R) :
    (x.times y).square = x.square * y.square := by
  simp only [Quaternion.times, Quaternion.square]
  grind

/-- **Products of vectors are kept** by a quaternion of the length one. -/
theorem turn_keeps_products (q : Quaternion R) (v w : Vector3 R) :
    (q.turn v).dot (q.turn w) = q.square * q.square * v.dot w := by
  simp only [Quaternion.turn, Vector3.dot, Quaternion.square]
  grind

/-- **The rotation of a product** is the product of the rotations. -/
theorem turn_of_product (p q : Quaternion R) (v : Vector3 R) :
    (p.times q).turn v = p.turn (q.turn v) := by
  simp only [Quaternion.turn, Quaternion.times, Vector3.mk.injEq]
  refine ⟨?_, ?_, ?_⟩ <;> grind

/-- The bracket of two angular velocities. -/
def Vector3.cross (v w : Vector3 R) : Vector3 R where
  x := v.y * w.z - v.z * w.y
  y := v.z * w.x - v.x * w.z
  z := v.x * w.y - v.y * w.x

/-- The sum of two vectors. -/
def Vector3.plus (v w : Vector3 R) : Vector3 R := ⟨v.x + w.x, v.y + w.y, v.z + w.z⟩

/-- **Identity of Jacobi** for angular velocities. -/
theorem jacobi_turns (u v w : Vector3 R) :
    ((u.cross (v.cross w)).plus (v.cross (w.cross u))).plus (w.cross (u.cross v)) = ⟨0, 0, 0⟩ := by
  simp only [Vector3.cross, Vector3.plus, Vector3.mk.injEq]
  refine ⟨?_, ?_, ?_⟩ <;> grind

/-- The second part of the bracket of `(u, a)` and `(v, b)`, each an angular velocity and a
velocity: `u × b - v × a`. The first part is `u × v`. -/
def moved (u a v b : Vector3 R) : Vector3 R where
  x := (u.cross b).x - (v.cross a).x
  y := (u.cross b).y - (v.cross a).y
  z := (u.cross b).z - (v.cross a).z

/-- **Identity of Jacobi** for the velocities of motions in space. -/
theorem jacobi_motions (u a v b w c : Vector3 R) :
    ((moved u a (v.cross w) (moved v b w c)).plus (moved v b (w.cross u) (moved w c u a))).plus
      (moved w c (u.cross v) (moved u a v b)) = ⟨0, 0, 0⟩ := by
  simp only [moved, Vector3.cross, Vector3.plus, Vector3.mk.injEq]
  refine ⟨?_, ?_, ?_⟩ <;> grind

end Rotations

/-! ### Sets and safety -/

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

theorem product_below {c z s w : R} (h1 : -s ≤ c) (h2 : c ≤ s) (h3 : -w ≤ z) (h4 : z ≤ w) :
    c * z ≤ w * s := by
  have p1 := OrderedRing.mul_nonneg (a := s - c) (b := w + z) (by grind) (by grind)
  have p2 := OrderedRing.mul_nonneg (a := s + c) (b := w - z) (by grind) (by grind)
  grind

/-- **Multipliers bound a linear program.** `z` solves `A z = b` in the box `|z j| ≤ w j`, `y` is
arbitrary, and `s j` is at least the size of `r j - (A' y) j`. -/
theorem multipliers_bound (n m : Nat) (A : Nat → Nat → R) (b y r z w s : Nat → R)
    (solves : ∀ i, i < m → total (fun j => A i j * z j) n = b i)
    (box : ∀ j, j < n → -w j ≤ z j ∧ z j ≤ w j)
    (size : ∀ j, j < n → -s j ≤ r j - total (fun i => y i * A i j) m ∧
      r j - total (fun i => y i * A i j) m ≤ s j) :
    total (fun j => r j * z j) n
      ≤ total (fun i => y i * b i) m + total (fun j => w j * s j) n := by
  have split : ∀ j, r j * z j = (r j - total (fun i => y i * A i j) m) * z j
      + total (fun i => y i * (A i j * z j)) m := by
    intro j
    have h : total (fun i => y i * (A i j * z j)) m = z j * total (fun i => y i * A i j) m := by
      rw [← total_scaled]
      apply total_congr
      intro i _
      grind
    rw [h]
    grind
  have whole : total (fun j => r j * z j) n
      = total (fun j => (r j - total (fun i => y i * A i j) m) * z j) n
        + total (fun i => y i * b i) m := by
    rw [total_congr n (fun j _ => split j), total_add, total_swap]
    congr 1
    apply total_congr
    intro i hi
    rw [total_scaled, solves i hi]
  have rest := total_mono n (fun j hj =>
    product_below (size j hj).1 (size j hj).2 (box j hj).1 (box j hj).2)
  rw [whole]
  grind

/-- **No solution.** If multipliers give a negative bound for the goal zero, nothing solves the
equations in the box. -/
theorem no_solution (n m : Nat) (A : Nat → Nat → R) (b y w s : Nat → R)
    (size : ∀ j, j < n → -s j ≤ 0 - total (fun i => y i * A i j) m ∧
      0 - total (fun i => y i * A i j) m ≤ s j)
    (negative : total (fun i => y i * b i) m + total (fun j => w j * s j) n < 0) :
    ¬ ∃ z : Nat → R, (∀ i, i < m → total (fun j => A i j * z j) n = b i) ∧
      ∀ j, j < n → -w j ≤ z j ∧ z j ≤ w j := by
  rintro ⟨z, solves, box⟩
  have h := multipliers_bound n m A b y (fun _ => 0) z w s solves box size
  have zero : total (fun j => 0 * z j) n = 0 := by
    rw [total_scaled]
    grind
  rw [zero] at h
  grind

/-- **A ball that is never left.** `size` measures states, `next` makes a step whatever the
disturbance is, and a step shrinks sizes by `q` and adds at most `m`. -/
theorem stays_in_ball {X : Type v} (size : X → R) (x : Nat → X) {q m r : R} (hq : 0 ≤ q)
    (step : ∀ k, size (x (k + 1)) ≤ q * size (x k) + m) (room : m + q * r ≤ r)
    (start : size (x 0) ≤ r) : ∀ k, size (x k) ≤ r := by
  intro k
  induction k with
  | zero => exact start
  | succ k ih =>
    have h := step k
    have p := OrderedRing.mul_nonneg hq (b := r - size (x k)) (by grind)
    grind

/-- **The sum of later effects.** Effects that shrink by `q` in every step, the first of them of
the size `m`, never add up to more than such an `r`. -/
theorem sum_in_ball {q m r : R} (hq : 0 ≤ q) (hr : 0 ≤ r)
    (room : m + q * r ≤ r) (e : Nat → R) (first : e 0 ≤ m) (falls : ∀ k, e (k + 1) ≤ q * e k) :
    ∀ n, total e n ≤ r := by
  -- From any time on the sum is at most `r` times what is left of the first effect.
  have power : ∀ n (f : Nat → R) (c : R), 0 ≤ c → f 0 ≤ c * m → (∀ k, f (k + 1) ≤ q * f k) →
      total f n ≤ c * r := by
    intro n
    induction n with
    | zero =>
      intro f c hc _ _
      exact OrderedRing.mul_nonneg hc hr
    | succ n ih =>
      intro f c hc h0 hf
      have tail : total f (n + 1) = f 0 + total (fun k => f (k + 1)) n := by
        clear ih h0 hf
        induction n with
        | zero => simp only [total]; grind
        | succ n ih => rw [total, ih]; simp only [total]; grind
      have p1 := OrderedRing.mul_nonneg hq (b := c * m - f 0) (by grind)
      have p2 := OrderedRing.mul_nonneg hc hq
      have h := ih (fun k => f (k + 1)) (c * q) p2 (by have := hf 0; grind) (fun k => hf (k + 1))
      have p3 := OrderedRing.mul_nonneg hc (b := r - (m + q * r)) (by grind)
      rw [tail]
      grind
  intro n
  have h := power n e 1 (by grind) (by grind) falls
  grind

/-- **The worst force.** `p i` is the effect of the force `i`, `t i` at least its size, and the
forces are at most `s i`. -/
theorem worst_force (n : Nat) (p t s f : Nat → R)
    (size : ∀ i, i < n → -t i ≤ p i ∧ p i ≤ t i)
    (small : ∀ i, i < n → -s i ≤ f i ∧ f i ≤ s i) :
    total (fun i => p i * f i) n ≤ total (fun i => s i * t i) n :=
  total_mono n (fun i hi => product_below (size i hi).1 (size i hi).2 (small i hi).1 (small i hi).2)

omit [LT R] [Std.LawfulOrderLT R] [Std.IsLinearOrder R] [OrderedRing R] in
open Classical in
/-- **A force that is worst**: full size in the direction of its effect. -/
theorem worst_force_reached (n : Nat) (p s : Nat → R) :
    total (fun i => p i * (if 0 ≤ p i then s i else -s i)) n
      = total (fun i => s i * (if 0 ≤ p i then p i else -p i)) n := by
  apply total_congr
  intro i _
  split <;> grind

/-- **A barrier is not crossed.** `B k` is the value along a solution. The factor `a k` stands for
`1 - h k` with the step `h`; it must not be negative. -/
theorem barrier_not_crossed (B a : Nat → R) (start : B 0 ≤ 0) (ha : ∀ k, 0 ≤ a k)
    (falls : ∀ k, B (k + 1) ≤ a k * B k) : ∀ k, B k ≤ 0 := by
  intro k
  induction k with
  | zero => exact start
  | succ k ih =>
    have p := OrderedRing.mul_nonneg (ha k) (b := -B k) (by grind)
    have h := falls k
    grind

/-- A solution whose barrier function is not positive is not where the function is positive. -/
theorem never_unsafe {X : Type v} (x : Nat → X) (B : X → R) (unsafeState : X → Prop)
    (above : ∀ y, unsafeState y → 0 < B y) (a : Nat → R) (start : B (x 0) ≤ 0)
    (ha : ∀ k, 0 ≤ a k) (falls : ∀ k, B (x (k + 1)) ≤ a k * B (x k)) :
    ∀ k, ¬ unsafeState (x k) := by
  intro k bad
  have h := barrier_not_crossed (fun k => B (x k)) a start ha falls k
  have h' := above _ bad
  grind

open Classical in
/-- **Probability of unsafe states.** `w` are the weights of a law on `n` outcomes. A function that
is not negative and at least one at the unsafe outcomes has at least their probability as mean. -/
theorem chance_of_unsafe (n : Nat) (w B : Nat → R) (bad : Nat → Prop) (hw : ∀ i, 0 ≤ w i)
    (hB : ∀ i, 0 ≤ B i) (one : ∀ i, bad i → 1 ≤ B i) :
    total (fun i => if bad i then w i else 0) n ≤ total (fun i => w i * B i) n := by
  apply total_mono
  intro i _
  have p := OrderedRing.mul_nonneg (hw i) (hB i)
  split
  · rename_i h
    have q := OrderedRing.mul_nonneg (hw i) (b := B i - 1) (by have := one i h; grind)
    grind
  · grind

/-- The number `n` in the field, as a sum of ones. -/
def number (R : Type u) [Field R] : Nat → R
  | 0 => 0
  | n + 1 => number R n + 1

/-- **Growth of a mean** that rises by at most `c` in every step. -/
theorem mean_after_steps (E : Nat → R) (g c : R) (start : E 0 ≤ g)
    (step : ∀ k, E (k + 1) ≤ E k + c) : ∀ k, E k ≤ g + number R k * c := by
  intro k
  induction k with
  | zero => simp only [number]; grind
  | succ k ih =>
    have h := step k
    simp only [number]
    grind

/-- **Energy of a sum of parts**: with shares `p q ≥ t * s q` and energies `e q ≥ -d q` of the
parts, the energy of the first sum is at least `t` times that of the second one, less what the
numbers `d q` can hide. -/
theorem energy_of_parts (n : Nat) (p s e d : Nat → R) (t : R)
    (shares : ∀ q, q < n → t * s q ≤ p q) (small : ∀ q, q < n → -d q ≤ e q) :
    t * total (fun q => s q * e q) n
      ≤ total (fun q => p q * e q) n + total (fun q => (p q - t * s q) * d q) n := by
  rw [← total_scaled, ← total_add]
  apply total_mono
  intro q hq
  have h1 := shares q hq
  have h2 := small q hq
  have h := OrderedRing.mul_nonneg (a := p q - t * s q) (b := e q + d q) (by grind) (by grind)
  grind

/-- The same for parts whose energy is never negative. -/
theorem energy_of_positive_parts (n : Nat) (p s e : Nat → R) (t : R)
    (shares : ∀ q, q < n → t * s q ≤ p q) (positive : ∀ q, q < n → 0 ≤ e q) :
    t * total (fun q => s q * e q) n ≤ total (fun q => p q * e q) n := by
  rw [← total_scaled]
  apply total_mono
  intro q hq
  have h1 := shares q hq
  have h2 := positive q hq
  have h := OrderedRing.mul_nonneg (a := p q - t * s q) (b := e q) (by grind) h2
  grind

end Order

end StatsLab.SetsAndGroups
