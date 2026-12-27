/-
Copyright (c) 2026 Stats-Lab contributors. Released under the license of the repository.

The test by which a compiled kernel decides that the last digit of a sum is certain. This file
imports nothing: `lean RoundedSums.lean` checks it without Mathlib.
-/

/-!
# Sums that are rounded once

The numbers belong to an ordered field `R`. Some of them are floats. Rounding is a function `rd`
of which only four properties are used (`Rounding`): it is monotone, it returns the float itself
for a float, no float is nearer to a number than the rounded one, and the relative error of
the rounded sum of two floats is at most `u`. IEEE 754 arithmetic has them, with `u = 2^-53`, as
long as no sum leaves the range. That the arithmetic of a machine has them, and that the C code
performs the operations of the theorems, is not part of the proofs.

A kernel wants the sum `S` of `n` floats, rounded once. It adds them in any order and collects the
exact errors `e` of its additions, so that `S = s + ∑ e` for the last sum `s`. The errors are
added in rounded arithmetic, in any order, to `c`, and their sizes to `a` (`Sum`).

* `same_rounding`: if both ends of an interval round to `r`, all numbers in it do.
* `error_of_sum`: `c` differs from `∑ e` by at most `growth u d * ∑ |e|` for `d` additions in a row.
* `growth_le`: `growth u d` is at most `2 d u` while that is at most one.
* `accepted_is_right`: if the kernel accepts `r`, then `r = rd S` (EQ-LINALG-EXACT-001).
* `accepted_without_error`: the same if the errors were added exactly, for any bound `b`. This is
  the case when all numbers are so small that the bound underflows.
* `called_small_is_small`: a sum that is only of interest if it is larger than a limit needs fewer
  digits. If twice the rounded `|r| + b` is at most `limit`, the size of `rd S` is at most `limit`.
* `called_small_without_error`: the same if the errors were added exactly.
-/

namespace StatsLab.RoundedSums

open Lean.Grind

universe v

variable {R : Type v} [Field R] [LE R] [LT R] [Std.LawfulOrderLT R] [Std.IsLinearOrder R]
  [OrderedRing R]

/-- What the proofs use of a rounding. `isFloat x` says that `x` is a float. Sizes are written as
two inequalities with a number `c`. -/
structure Rounding (R : Type v) [Field R] [LE R] [LT R] where
  isFloat : R → Prop
  rd : R → R
  u : R
  u_nonneg : 0 ≤ u
  mono : ∀ {x y : R}, x ≤ y → rd x ≤ rd y
  fixed : ∀ {x : R}, isFloat x → rd x = x
  rounded : ∀ x : R, isFloat (rd x)
  neg : ∀ {x : R}, isFloat x → isFloat (-x)
  nearest : ∀ {x y c : R}, isFloat y → -c ≤ y - x → y - x ≤ c → -c ≤ rd x - x ∧ rd x - x ≤ c
  sum : ∀ {x y c : R}, isFloat x → isFloat y → -c ≤ x + y → x + y ≤ c →
    -(u * c) ≤ rd (x + y) - (x + y) ∧ rd (x + y) - (x + y) ≤ u * c

/-- **Both ends round to the same float.** Then so does everything between them. -/
theorem same_rounding (E : Rounding R) {r e low high : R} (h1 : E.rd (r + low) = r)
    (h2 : E.rd (r + high) = r) (below : low ≤ e) (above : e ≤ high) : E.rd (r + e) = r := by
  have p1 := E.mono (x := r + low) (y := r + e) (by grind)
  have p2 := E.mono (x := r + e) (y := r + high) (by grind)
  grind

/-! ### Sums in any order -/

/-- A way to add numbers. A term is a number `e` with its size `w`. -/
inductive Sum (R : Type v) where
  | term (e w : R)
  | add (first second : Sum R)

/-- The exact sum of the terms. -/
def exact : Sum R → R
  | .term e _ => e
  | .add a b => exact a + exact b

/-- The exact sum of the sizes. -/
def sizes : Sum R → R
  | .term _ w => w
  | .add a b => sizes a + sizes b

/-- What a machine gets. -/
def computed (E : Rounding R) : Sum R → R
  | .term e _ => e
  | .add a b => E.rd (computed E a + computed E b)

/-- What a machine gets for the sum of the sizes. -/
def computedSizes (E : Rounding R) : Sum R → R
  | .term _ w => w
  | .add a b => E.rd (computedSizes E a + computedSizes E b)

/-- The largest number of additions that one term goes through. -/
def depth : Sum R → Nat
  | .term _ _ => 0
  | .add a b => max (depth a) (depth b) + 1

/-- The terms are floats, and `w` is not smaller than the size of `e`. -/
def Fits (E : Rounding R) : Sum R → Prop
  | .term e w => E.isFloat e ∧ E.isFloat w ∧ -w ≤ e ∧ e ≤ w
  | .add a b => Fits E a ∧ Fits E b

/-- The same way to add, with the sizes in place of the terms. -/
def ofSizes : Sum R → Sum R
  | .term _ w => .term w w
  | .add a b => .add (ofSizes a) (ofSizes b)

/-- `growth u k` is `(1 + u)^k - 1`. -/
def growth (u : R) : Nat → R
  | 0 => 0
  | k + 1 => growth u k + u * (1 + growth u k)

/-- `steps u k` is `k u`. -/
def steps (u : R) : Nat → R
  | 0 => 0
  | k + 1 => steps u k + u

theorem growth_nonneg {u : R} (hu : 0 ≤ u) (k : Nat) : 0 ≤ growth u k := by
  induction k with
  | zero => simp only [growth]; grind
  | succ k ih =>
    have p := OrderedRing.mul_nonneg hu (b := 1 + growth u k) (by grind)
    simp only [growth]; grind

theorem growth_mono {u : R} (hu : 0 ≤ u) {j k : Nat} (h : j ≤ k) :
    growth u j ≤ growth u k := by
  induction k with
  | zero =>
    have : j = 0 := by omega
    subst this; exact Std.le_refl _
  | succ k ih =>
    by_cases hj : j = k + 1
    · subst hj; exact Std.le_refl _
    · have p := ih (by omega)
      have q := OrderedRing.mul_nonneg hu (b := 1 + growth u k)
        (by have := growth_nonneg hu k; grind)
      simp only [growth]; grind

theorem steps_nonneg {u : R} (hu : 0 ≤ u) (k : Nat) : 0 ≤ steps u k := by
  induction k with
  | zero => simp only [steps]; grind
  | succ k ih => simp only [steps]; grind

/-- **The errors of a long sum.** They grow in proportion to its length at first. -/
theorem growth_le {u : R} (hu : 0 ≤ u) (k : Nat) (small : 2 * steps u k ≤ 1) :
    growth u k ≤ 2 * steps u k := by
  induction k with
  | zero => simp only [growth, steps]; grind
  | succ k ih =>
    simp only [steps] at small
    have p := ih (by grind)
    have q := OrderedRing.mul_nonneg hu (b := 1 - growth u k) (by grind)
    simp only [growth, steps]; grind

omit [Std.LawfulOrderLT R] [Std.IsLinearOrder R] [OrderedRing R] in
theorem computed_isFloat (E : Rounding R) (t : Sum R) (h : Fits E t) :
    E.isFloat (computed E t) := by
  cases t with
  | term e w => exact h.1
  | add a b => exact E.rounded _

theorem sizes_nonneg (E : Rounding R) (t : Sum R) (h : Fits E t) : 0 ≤ sizes t := by
  induction t with
  | term e w => simp only [Fits] at h; simp only [sizes]; grind
  | add a b iha ihb =>
    have := iha h.1; have := ihb h.2
    simp only [sizes]; grind

theorem exact_between (E : Rounding R) (t : Sum R) (h : Fits E t) :
    -(sizes t) ≤ exact t ∧ exact t ≤ sizes t := by
  induction t with
  | term e w => exact ⟨h.2.2.1, h.2.2.2⟩
  | add a b iha ihb =>
    have := iha h.1; have := ihb h.2
    simp only [sizes, exact]; grind

/-- **The error of a rounded sum in any order.** -/
theorem error_of_sum (E : Rounding R) (t : Sum R) (h : Fits E t) (d : Nat) (hd : depth t ≤ d) :
    -(growth E.u d * sizes t) ≤ computed E t - exact t
      ∧ computed E t - exact t ≤ growth E.u d * sizes t := by
  induction t generalizing d with
  | term e w =>
    have p := OrderedRing.mul_nonneg (growth_nonneg E.u_nonneg d) (sizes_nonneg E _ h)
    simp only [computed, exact, sizes] at p ⊢
    grind
  | add a b iha ihb =>
    cases d with
    | zero => simp only [depth] at hd; omega
    | succ d =>
      simp only [depth] at hd
      have pa := iha h.1 d (by omega)
      have pb := ihb h.2 d (by omega)
      have ea := exact_between E a h.1
      have eb := exact_between E b h.2
      have bound := E.sum (c := (1 + growth E.u d) * (sizes a + sizes b))
        (computed_isFloat E a h.1) (computed_isFloat E b h.2) (by grind) (by grind)
      simp only [computed, exact, sizes, growth]
      constructor <;> grind

theorem fits_ofSizes (E : Rounding R) (t : Sum R) (h : Fits E t) : Fits E (ofSizes t) := by
  induction t with
  | term e w =>
    simp only [Fits] at h
    exact ⟨h.2.1, h.2.1, by grind, Std.le_refl _⟩
  | add a b iha ihb => exact ⟨iha h.1, ihb h.2⟩

omit [Field R] [LE R] [LT R] [Std.LawfulOrderLT R] [Std.IsLinearOrder R] [OrderedRing R] in
theorem depth_ofSizes (t : Sum R) : depth (ofSizes t) = depth t := by
  induction t with
  | term e w => rfl
  | add a b iha ihb => simp only [ofSizes, depth, iha, ihb]

omit [LE R] [LT R] [Std.LawfulOrderLT R] [Std.IsLinearOrder R] [OrderedRing R] in
theorem exact_ofSizes (t : Sum R) : exact (ofSizes t) = sizes t := by
  induction t with
  | term e w => rfl
  | add a b iha ihb => simp only [ofSizes, exact, sizes, iha, ihb]

omit [LE R] [LT R] [Std.LawfulOrderLT R] [Std.IsLinearOrder R] [OrderedRing R] in
theorem sizes_ofSizes (t : Sum R) : sizes (ofSizes t) = sizes t := by
  induction t with
  | term e w => rfl
  | add a b iha ihb => simp only [ofSizes, sizes, iha, ihb]

omit [Std.LawfulOrderLT R] [Std.IsLinearOrder R] [OrderedRing R] in
theorem computed_ofSizes (E : Rounding R) (t : Sum R) :
    computed E (ofSizes t) = computedSizes E t := by
  induction t with
  | term e w => rfl
  | add a b iha ihb => simp only [ofSizes, computed, computedSizes, iha, ihb]

/-- The computed sum of the sizes is not much too small. -/
theorem computedSizes_ge (E : Rounding R) (t : Sum R) (h : Fits E t) (d : Nat)
    (hd : depth t ≤ d) : (1 - growth E.u d) * sizes t ≤ computedSizes E t := by
  have p := (error_of_sum E (ofSizes t) (fits_ofSizes E t h) d
    (by rw [depth_ofSizes]; exact hd)).1
  rw [exact_ofSizes, sizes_ofSizes, computed_ofSizes] at p
  grind

/-! ### The test -/

/-- **An accepted result is right.** `s` is the last sum, `t` the way in which the errors of all
additions were added, `r + δ` the exact split of `s + computed E t`, and `b` at least four times
`(d + 1) u` times the computed sum of the sizes. If `r + rd (δ + b)` and `r + rd (δ - b)` both
round to `r`, then `r` is the exact sum `s + exact t`, rounded once. -/
theorem accepted_is_right (E : Rounding R) (t : Sum R) (h : Fits E t) (d : Nat)
    (hd : depth t ≤ d) (small : 8 * steps E.u (d + 1) ≤ 1) {s r δ b : R} (hs : E.isFloat s)
    (hδ : E.isFloat δ) (hb : E.isFloat b) (hr : r = E.rd (s + computed E t))
    (split : r + δ = s + computed E t)
    (bound : 4 * steps E.u (d + 1) * computedSizes E t ≤ b)
    (up : E.rd (r + E.rd (δ + b)) = r) (down : E.rd (r + E.rd (δ - b)) = r) :
    E.rd (s + exact t) = r := by
  have hu := E.u_nonneg
  have W := sizes_nonneg E t h
  have g0 := growth_nonneg hu d
  have g1 := growth_nonneg hu (d + 1)
  have st := steps_nonneg hu (d + 1)
  have gs := growth_le hu (d + 1) (by grind)
  have gm := growth_mono hu (Nat.le_succ d)
  have err := error_of_sum E t h d hd
  have eb := exact_between E t h
  have big := computedSizes_ge E t h d hd
  -- The rest `δ` is not larger than the computed sum of the errors, because `s` is a float.
  have near := E.nearest (x := s + computed E t) (y := s)
    (c := (1 + growth E.u d) * sizes t) hs (by grind) (by grind)
  rw [← hr] at near
  have δsize : -((1 + growth E.u d) * sizes t) ≤ δ ∧ δ ≤ (1 + growth E.u d) * sizes t := by
    grind
  -- `b` covers the error of the sum and that of the roundings in the test.
  have quarter : 0 ≤ (1 - 4 * growth E.u d) * sizes t :=
    OrderedRing.mul_nonneg (by grind) W
  have cover : 3 * (steps E.u (d + 1) * sizes t) ≤ b := by
    have p := OrderedRing.mul_nonneg st (b := 4 * computedSizes E t - 3 * sizes t) (by grind)
    grind
  have sw := OrderedRing.mul_nonneg st W
  have b0 : 0 ≤ b := by grind
  have usmall : E.u ≤ steps E.u (d + 1) := by
    have := steps_nonneg hu d
    simp only [steps]; grind
  have more : growth E.u (d + 1) * sizes t ≤ b * (1 - E.u) := by
    have q1 := OrderedRing.mul_nonneg (a := 2 * steps E.u (d + 1) - growth E.u (d + 1))
      (by grind) W
    have q2 := OrderedRing.mul_nonneg (a := b - 3 * (steps E.u (d + 1) * sizes t)) (by grind)
      (b := 1 - E.u) (by grind)
    have q3 := OrderedRing.mul_nonneg sw (b := 1 - 3 * E.u) (by grind)
    grind
  have hi := E.sum (x := δ) (y := b) (c := (1 + growth E.u d) * sizes t + b) hδ hb
    (by grind) (by grind)
  have lo := E.sum (x := δ) (y := -b) (c := (1 + growth E.u d) * sizes t + b) hδ (E.neg hb)
    (by grind) (by grind)
  have down' : E.rd (r + E.rd (δ + -b)) = r := by
    have : δ - b = δ + -b := by grind
    rw [← this]; exact down
  have e1 : s + exact t = r + (δ + (exact t - computed E t)) := by grind
  rw [e1]
  simp only [growth] at more
  exact same_rounding E down' up (by grind) (by grind)

/-- **The same without errors.** If the errors were added exactly, any bound will do. -/
theorem accepted_without_error (E : Rounding R) (t : Sum R) (exactly : computed E t = exact t)
    {s r δ b : R} (hδ : E.isFloat δ) (b0 : 0 ≤ b) (split : r + δ = s + computed E t)
    (up : E.rd (r + E.rd (δ + b)) = r) (down : E.rd (r + E.rd (δ - b)) = r) :
    E.rd (s + exact t) = r := by
  have p1 := E.mono (x := δ) (y := δ + b) (by grind)
  have p2 := E.mono (x := δ - b) (y := δ) (by grind)
  rw [E.fixed hδ] at p1 p2
  rw [← exactly, ← split]
  exact same_rounding E down up p2 p1

/-! ### Sums that only have to be compared with a limit -/

/-- A number `S` at a distance of at most `b` from a sum of two floats. If twice the rounded sum of
`b` and the size of the rounded sum is at most a float `limit`, then so is the size of `rd S`. -/
theorem small_if_near (E : Rounding R) (small : 8 * E.u ≤ 1) {s c S r b size limit : R}
    (hs : E.isFloat s) (hc : E.isFloat c) (hr : r = E.rd (s + c)) (b0 : 0 ≤ b)
    (near : -b ≤ S - (s + c) ∧ S - (s + c) ≤ b) (hb : E.isFloat b) (hsize : E.isFloat size)
    (above : r ≤ size) (below : -r ≤ size) (hl : E.isFloat limit)
    (test : 2 * E.rd (size + b) ≤ limit) : -limit ≤ E.rd S ∧ E.rd S ≤ limit := by
  have hu := E.u_nonneg
  have m := (E.sum (x := size) (y := b) (c := size + b) hsize hb (by grind) (by grind)).1
  have q1 := OrderedRing.mul_nonneg (a := 1 - 2 * E.u) (by grind) b0
  have square := OrderedRing.mul_nonneg hu hu
  have bounds : -limit ≤ S ∧ S ≤ limit := by
    by_cases sign : 0 ≤ s + c
    · have p := (E.sum (x := s) (y := c) (c := s + c) hs hc (by grind) (by grind)).1
      rw [← hr] at p
      have q2 := OrderedRing.mul_nonneg (a := 1 - 4 * E.u + 2 * (E.u * E.u)) (by grind) sign
      have q3 := OrderedRing.mul_nonneg (a := 1 - E.u) (by grind)
        (b := size - (s + c) + E.u * (s + c)) (by grind)
      constructor <;> grind
    · have p := (E.sum (x := s) (y := c) (c := -(s + c)) hs hc (by grind) (by grind)).2
      rw [← hr] at p
      have q2 := OrderedRing.mul_nonneg (a := 1 - 4 * E.u + 2 * (E.u * E.u)) (by grind)
        (b := -(s + c)) (by grind)
      have q3 := OrderedRing.mul_nonneg (a := 1 - E.u) (by grind)
        (b := size + (s + c) - E.u * (s + c)) (by grind)
      constructor <;> grind
  have low := E.mono bounds.1
  have high := E.mono bounds.2
  rw [E.fixed (E.neg hl)] at low
  rw [E.fixed hl] at high
  exact ⟨low, high⟩

/-- **A sum that is called small is small.** `s`, `t` and `b` are those of `accepted_is_right`, `size`
is the size of `r`. If twice the rounded `size + b` is at most `limit`, then the exact sum, rounded
once, lies between `-limit` and `limit`. -/
theorem called_small_is_small (E : Rounding R) (t : Sum R) (h : Fits E t) (d : Nat)
    (hd : depth t ≤ d) (small : 8 * steps E.u (d + 1) ≤ 1) {s r b size limit : R}
    (hs : E.isFloat s) (hr : r = E.rd (s + computed E t)) (hb : E.isFloat b)
    (bound : 4 * steps E.u (d + 1) * computedSizes E t ≤ b) (hsize : E.isFloat size)
    (above : r ≤ size) (below : -r ≤ size) (hl : E.isFloat limit)
    (test : 2 * E.rd (size + b) ≤ limit) :
    -limit ≤ E.rd (s + exact t) ∧ E.rd (s + exact t) ≤ limit := by
  have hu := E.u_nonneg
  have W := sizes_nonneg E t h
  have g0 := growth_nonneg hu d
  have g1 := growth_nonneg hu (d + 1)
  have st := steps_nonneg hu (d + 1)
  have gs := growth_le hu (d + 1) (by grind)
  have gm := growth_mono hu (Nat.le_succ d)
  have err := error_of_sum E t h d hd
  have big := computedSizes_ge E t h d hd
  have quarter : 0 ≤ (1 - 4 * growth E.u d) * sizes t :=
    OrderedRing.mul_nonneg (by grind) W
  have cover : 3 * (steps E.u (d + 1) * sizes t) ≤ b := by
    have p := OrderedRing.mul_nonneg st (b := 4 * computedSizes E t - 3 * sizes t) (by grind)
    grind
  have sw := OrderedRing.mul_nonneg st W
  have usmall : E.u ≤ steps E.u (d + 1) := by
    have := steps_nonneg hu d
    simp only [steps]; grind
  have more := OrderedRing.mul_nonneg (a := 2 * steps E.u (d + 1) - growth E.u d) (by grind) W
  exact small_if_near E (by grind) hs (computed_isFloat E t h) hr (by grind)
    ⟨by grind, by grind⟩ hb hsize above below hl test

/-- **The same without errors.** -/
theorem called_small_without_error (E : Rounding R) (t : Sum R) (h : Fits E t)
    (exactly : computed E t = exact t) (small : 8 * E.u ≤ 1) {s r b size limit : R}
    (hs : E.isFloat s) (hr : r = E.rd (s + computed E t)) (hb : E.isFloat b) (b0 : 0 ≤ b)
    (hsize : E.isFloat size) (above : r ≤ size) (below : -r ≤ size) (hl : E.isFloat limit)
    (test : 2 * E.rd (size + b) ≤ limit) :
    -limit ≤ E.rd (s + exact t) ∧ E.rd (s + exact t) ≤ limit :=
  small_if_near E small hs (computed_isFloat E t h) hr b0 ⟨by grind, by grind⟩ hb hsize above
    below hl test

end StatsLab.RoundedSums
