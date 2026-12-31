import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Complex.Log
import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Analysis.SpecialFunctions.Log.Base
import Mathlib.Data.EReal.Basic
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Push
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum

-- https://raw.githubusercontent.com/VA00/SymbolicRegressionPackage/c3d890ee844146b48bf951261ac5a3fc8a51bfae/EML_toolkit/EML_lean_proofs/EML/Basic.lean
namespace EML

open Complex

/-- Definition 2. EML terms in the variables `x_0, …, x_{n-1}`. -/
inductive Term (n : ℕ) : Type
  /-- the constant leaf `1` -/
  | one : Term n
  /-- the variable leaf `x_j` -/
  | var : Fin n → Term n
  /-- the node `eml(S, T)` -/
  | eml : Term n → Term n → Term n

open Term

variable {n : ℕ} {a : Fin n → ℂ} {s t : Term n} {u v z : ℂ}

/-- Definition 2. Value of a term at the point `a`.
`eml(S,T)` is defined iff `S` and `T` are defined and the value of `T` is not `0`;
its value is then `exp (value of S) - Log (value of T)` (Definition 1). -/
noncomputable def eval : Term n → (Fin n → ℂ) → Option ℂ
  | one, _ => some 1
  | var j, a => some (a j)
  | eml s t, a =>
    match eval s a, eval t a with
    | some u, some v => if v = 0 then none else some (exp u - log v)
    | _, _ => none

/-- The domain of a term: the points where it is defined. -/
def dom (t : Term n) : Set (Fin n → ℂ) := {a | (eval t a).isSome}

@[simp] theorem eval_one : eval (one : Term n) a = some 1 := rfl

@[simp] theorem eval_var (j : Fin n) : eval (var j) a = some (a j) := rfl

/-- The rule for a node whose second argument is not `0`. -/
theorem eval_eml (hs : eval s a = some u) (ht : eval t a = some v) (hv : v ≠ 0) :
    eval (eml s t) a = some (exp u - log v) := by
  simp [eval, hs, ht, hv]

/-- A node whose second argument has the value `0` is undefined. -/
theorem eval_eml_log_zero (ht : eval t a = some 0) : eval (eml s t) a = none := by
  cases h : eval s a <;> simp [eval, h, ht]

/-- A node with an undefined first argument is undefined. -/
theorem eval_eml_undef_left (hs : eval s a = none) : eval (eml s t) a = none := by
  simp [eval, hs]

/-- A node with an undefined second argument is undefined. -/
theorem eval_eml_undef_right (ht : eval t a = none) : eval (eml s t) a = none := by
  cases h : eval s a <;> simp [eval, h, ht]

/-- If a term has the value `z` and `z = z'`, it has the value `z'`. -/
theorem eval_congr (h : eval t a = some z) {z' : ℂ} (hz : z = z') : eval t a = some z' :=
  hz ▸ h

/-! ## The facts (F1) and (F2) -/

/-- (F1): `exp (Log z) = z` for every `z ≠ 0`. -/
theorem F1 (hz : z ≠ 0) : exp (log z) = z := exp_log hz

/-- If `w - 2πik` lies in the strip `-π < Im ≤ π`, then `Log (exp w) = w - 2πik`. -/
theorem log_exp_shift (w : ℂ) (k : ℤ) (h₁ : -Real.pi < w.im - 2 * Real.pi * k) (h₂ : w.im - 2 * Real.pi * k ≤ Real.pi) :
    log (exp w) = w - k * (2 * Real.pi * I) := by
  have hexp : exp w = exp (w - k * (2 * Real.pi * I)) := by
    rw [exp_sub, exp_int_mul_two_pi_mul_I, div_one]
  have him : (w - k * (2 * Real.pi * I)).im = w.im - 2 * Real.pi * k := by
    simp; ring
  rw [hexp]
  exact log_exp (by rw [him]; exact h₁) (by rw [him]; exact h₂)

/-- (F2): `Log (exp w) = w - 2πi·K(w)`, where `K(w) = ⌈(Im w - π)/(2π)⌉` is the unwinding number. -/
theorem F2 (w : ℂ) : log (exp w) = w - (⌈(w.im - Real.pi) / (2 * Real.pi)⌉ : ℤ) * (2 * Real.pi * I) := by
  have hpos : (0 : ℝ) < 2 * Real.pi := by positivity
  apply log_exp_shift
  · have h := Int.ceil_lt_add_one ((w.im - Real.pi) / (2 * Real.pi))
    have h' : (⌈(w.im - Real.pi) / (2 * Real.pi)⌉ : ℝ) - 1 < (w.im - Real.pi) / (2 * Real.pi) := by linarith
    rw [lt_div_iff₀ hpos] at h'
    linarith
  · have h := Int.le_ceil ((w.im - Real.pi) / (2 * Real.pi))
    rw [div_le_iff₀ hpos] at h
    linarith

/-- (F2), exact case: `Log (exp w) = w` inside the strip `-π < Im w ≤ π`. -/
theorem F2_strip {w : ℂ} (h₁ : -Real.pi < w.im) (h₂ : w.im ≤ Real.pi) : log (exp w) = w := log_exp h₁ h₂

/-- (F2), converse: `Log (exp w) = w` only inside the strip. -/
theorem F2_strip_iff (w : ℂ) : log (exp w) = w ↔ -Real.pi < w.im ∧ w.im ≤ Real.pi := by
  constructor
  · intro h
    rw [← h, log_im]
    exact ⟨neg_pi_lt_arg _, arg_le_pi _⟩
  · exact fun h => log_exp h.1 h.2

/-! ## Small helpers about real and imaginary parts -/

theorem ne_zero_of_im_ne_zero (h : z.im ≠ 0) : z ≠ 0 := by
  rintro rfl; simp at h

theorem ne_one_of_im_ne_zero (h : z.im ≠ 0) : z ≠ 1 := by
  rintro rfl; simp at h

theorem ne_zero_of_re_ne_zero (h : z.re ≠ 0) : z ≠ 0 := by
  rintro rfl; simp at h

theorem mem_slitPlane_of_im_ne_zero (h : z.im ≠ 0) : z ∈ slitPlane :=
  mem_slitPlane_iff.mpr (Or.inr h)

theorem I_mem_slitPlane : I ∈ slitPlane := mem_slitPlane_of_im_ne_zero (by simp)

/-- Real numbers lie in the strip of (F2). -/
theorem neg_pi_lt_ofReal_im (x : ℝ) : -Real.pi < (x : ℂ).im := by simp [Real.pi_pos]

theorem ofReal_im_le_pi (x : ℝ) : (x : ℂ).im ≤ Real.pi := by simp [Real.pi_pos.le]

theorem ofReal_im_lt_pi (x : ℝ) : (x : ℂ).im < Real.pi := by simp [Real.pi_pos]

/-- The number `i` lies in the strip of (F2): `Im i = 1`. -/
theorem neg_pi_lt_I_im : -Real.pi < I.im := by rw [I_im]; linarith [Real.pi_pos]

theorem I_im_le_pi : I.im ≤ Real.pi := by rw [I_im]; linarith [Real.pi_gt_three]

/-- Two complex numbers with different real parts are different. -/
theorem ne_of_re_lt {w : ℂ} (h : w.re < z.re) : z ≠ w := by
  rintro rfl; exact lt_irrefl _ h

/-- `x + i ≠ 0` and `x + i ≠ 1` for real `x`. -/
theorem ofReal_add_I_ne_zero (x : ℝ) : (x : ℂ) + I ≠ 0 := ne_zero_of_im_ne_zero (by simp)

theorem ofReal_add_I_ne_one (x : ℝ) : (x : ℂ) + I ≠ 1 := ne_one_of_im_ne_zero (by simp)

end EML

-- https://raw.githubusercontent.com/VA00/SymbolicRegressionPackage/c3d890ee844146b48bf951261ac5a3fc8a51bfae/EML_toolkit/EML_lean_proofs/EML/Core.lean
namespace EML

open Complex Term

variable {n : ℕ} {a : Fin n → ℂ} {s t : Term n} {u v z : ℂ} {x y : ℝ}

/-! ## Exponential, logarithm, subtraction -/

/-- `E(z) := eml(z, 1)`. -/
def E (t : Term n) : Term n := eml t one

/-- **Lemma 1.** For every `z ∈ ℂ`, `E(z)` is defined and `E(z) = exp z`. -/
theorem eval_E (ht : eval t a = some z) : eval (E t) a = some (exp z) := by
  have h := eval_eml ht (eval_one (a := a)) one_ne_zero
  simpa [E] using h

/-- Lemma 1 for a real argument. -/
theorem eval_E_real (ht : eval t a = some (x : ℂ)) :
    eval (E t) a = some ((Real.exp x : ℝ) : ℂ) :=
  eval_congr (eval_E ht) (ofReal_exp x).symm

/-- The closed term `e := eml(1, 1)`. -/
def const_e : Term n := eml one one

/-- **Corollary 2.** `eml(1,1)` is defined and has the value `e`. -/
theorem eval_const_e : eval (const_e : Term n) a = some ((Real.exp 1 : ℝ) : ℂ) := by
  have h : eval (E (one : Term n)) a = some (exp 1) := eval_E eval_one
  exact eval_congr h (by simp)

/-- `L(z) := eml(1, E(eml(1, z)))`, the auxiliary logarithm. -/
def L (t : Term n) : Term n := eml one (E (eml one t))

/-- The value of `L` in Lemma 3: `Log z - 2πi` on the negative real axis, `Log z` elsewhere. -/
noncomputable def Lval (z : ℂ) : ℂ :=
  if z.re < 0 ∧ z.im = 0 then log z - 2 * Real.pi * I else log z

/-- The computation in the proof of Lemma 3. -/
theorem Lval_eq (z : ℂ) : exp 1 - log (exp (exp 1 - log z)) = Lval z := by
  have him : (exp 1 - log z).im = -arg z := by simp [log_im, exp_im]
  unfold Lval
  split_ifs with h
  · -- `z` is a negative real: `Arg z = π`, so `Im w = -π`, outside the strip
    have harg : arg z = Real.pi := arg_eq_pi_iff.mpr h
    rw [log_exp_shift _ (-1) (by rw [him, harg]; push_cast; linarith [Real.pi_pos])
      (by rw [him, harg]; push_cast; linarith [Real.pi_pos])]
    push_cast; ring
  · -- otherwise `Arg z < π`, so `-π < Im w < π`, inside the strip
    have harg : arg z < Real.pi := arg_lt_pi_iff.mpr (by
      by_contra hc; push Not at hc; exact h ⟨hc.1, hc.2⟩)
    rw [log_exp (by rw [him]; linarith) (by rw [him]; linarith [neg_pi_lt_arg z])]
    ring

/-- Lemma 3: `exp (L(z)) = z` for `z ≠ 0`, in both cases. -/
theorem exp_Lval (hz : z ≠ 0) : exp (Lval z) = z := by
  unfold Lval
  split_ifs
  · rw [exp_sub, exp_two_pi_mul_I, div_one, exp_log hz]
  · exact exp_log hz

/-- Lemma 3: `L(z) = Log z` if `z` is not a negative real (and not `0`). -/
theorem Lval_of_mem_slitPlane (hz : z ∈ slitPlane) : Lval z = log z := by
  unfold Lval
  split_ifs with hc
  · rcases mem_slitPlane_iff.mp hz with h | h
    · linarith [hc.1]
    · exact absurd hc.2 h
  · rfl

/-- Lemma 3: `L(x) = ln x` for real `x > 0`. -/
theorem Lval_ofReal_pos (hx : 0 < x) : Lval (x : ℂ) = ((Real.log x : ℝ) : ℂ) := by
  rw [Lval_of_mem_slitPlane (ofReal_mem_slitPlane.mpr hx), ofReal_log hx.le]

/-- Lemma 3: `L(z) = Log z - 2πi` if `z` is a negative real. -/
theorem Lval_of_negReal (h₁ : z.re < 0) (h₂ : z.im = 0) : Lval z = log z - 2 * Real.pi * I := by
  simp [Lval, h₁, h₂]

/-- The imaginary part of `L(z)` lies in `(-π, π)` if `z` is not a negative real. -/
theorem Lval_im_of_mem_slitPlane (hz : z ∈ slitPlane) :
    -Real.pi < (Lval z).im ∧ (Lval z).im < Real.pi := by
  rw [Lval_of_mem_slitPlane hz, log_im]
  exact ⟨neg_pi_lt_arg z, lt_of_le_of_ne (arg_le_pi z) (mem_slitPlane_iff_arg.mp hz).1⟩

/-- The real part of `L(z)` is `ln |z|`. -/
theorem Lval_re (z : ℂ) : (Lval z).re = Real.log ‖z‖ := by
  unfold Lval
  split_ifs <;> simp [log_re]

/-- `L(u) ≠ 0` if `u ∉ {0, 1}`. -/
theorem Lval_ne_zero (hu0 : u ≠ 0) (hu1 : u ≠ 1) : Lval u ≠ 0 := by
  intro h
  have h' := exp_Lval hu0
  rw [h, exp_zero] at h'
  exact hu1 h'.symm

/-- **Lemma 3.** For every `z ≠ 0`, `L(z)` is defined and has the value `Lval z`. -/
theorem eval_L (ht : eval t a = some z) (hz : z ≠ 0) : eval (L t) a = some (Lval z) := by
  have h1 := eval_E (eval_eml (eval_one (a := a)) ht hz)
  have h2 := eval_eml (eval_one (a := a)) h1 (exp_ne_zero _)
  exact eval_congr h2 (Lval_eq z)

/-- Lemma 3, real case: `L(x) = ln x` for real `x > 0`. -/
theorem eval_L_pos (ht : eval t a = some (x : ℂ)) (hx : 0 < x) :
    eval (L t) a = some ((Real.log x : ℝ) : ℂ) :=
  eval_congr (eval_L ht (ofReal_ne_zero.mpr hx.ne')) (Lval_ofReal_pos hx)

/-- `S(u, v) := eml(L(u), E(v))`, the auxiliary subtraction. -/
def S (s t : Term n) : Term n := eml (L s) (E t)

/-- **Lemma 4**, first part: `S(u,v)` is defined for every `u ≠ 0` and every `v`. -/
theorem eval_S_defined (hs : eval s a = some u) (ht : eval t a = some v) (hu : u ≠ 0) :
    eval (S s t) a = some (u - log (exp v)) := by
  have h := eval_eml (eval_L hs hu) (eval_E ht) (exp_ne_zero _)
  exact eval_congr h (by rw [exp_Lval hu])

/-- Lemma 4 for every `v`: for `u ≠ 0`, `S(u,v)` is defined and equals `u - v` up to an integer
multiple of `2πi` (the unwinding number of `v`, by (F2)). -/
theorem eval_S_mod (hs : eval s a = some u) (ht : eval t a = some v) (hu : u ≠ 0) :
    ∃ k : ℤ, eval (S s t) a = some (u - v + k * (2 * Real.pi * I)) :=
  ⟨⌈(v.im - Real.pi) / (2 * Real.pi)⌉, eval_congr (eval_S_defined hs ht hu) (by rw [F2]; ring)⟩

/-- **Lemma 4.** If `u ≠ 0` and `-π < Im v ≤ π`, then `S(u,v) = u - v`. -/
theorem eval_S (hs : eval s a = some u) (ht : eval t a = some v) (hu : u ≠ 0)
    (h₁ : -Real.pi < v.im) (h₂ : v.im ≤ Real.pi) : eval (S s t) a = some (u - v) :=
  eval_congr (eval_S_defined hs ht hu) (by rw [log_exp h₁ h₂])

/-- Lemma 4 for a real second argument. -/
theorem eval_S_real (hs : eval s a = some u) (ht : eval t a = some (y : ℂ)) (hu : u ≠ 0) :
    eval (S s t) a = some (u - y) :=
  eval_S hs ht hu (neg_pi_lt_ofReal_im y) (ofReal_im_le_pi y)

/-- The remark after Lemma 4: `S(u,v)` is undefined at `u = 0`. -/
theorem eval_S_zero (hs : eval s a = some 0) : eval (S s t) a = none :=
  eval_eml_undef_left (eval_eml_undef_right (eval_eml_undef_left (eval_eml_log_zero hs)))

/-! ## Negation -/

/-- `N(z) := S(1, S(e, S(S(e,1), z)))`. -/
def N (t : Term n) : Term n := S one (S const_e (S (S const_e one) t))

/-- **Lemma 5.** For `-π < Im z < π`, `N(z)` is defined and `N(z) = -z`. -/
theorem eval_N (ht : eval t a = some z) (h₁ : -Real.pi < z.im) (h₂ : z.im < Real.pi) :
    eval (N t) a = some (-z) := by
  have he : ((Real.exp 1 : ℝ) : ℂ) ≠ 0 := ofReal_ne_zero.mpr (Real.exp_pos 1).ne'
  have he1 : ((Real.exp 1 : ℝ) : ℂ) - 1 ≠ 0 :=
    sub_ne_zero.mpr (ofReal_ne_one.mpr (by
      have := Real.add_one_lt_exp (x := 1) one_ne_zero; linarith))
  -- `S(e,1) = e - 1`
  have h0 : eval (S const_e one) a = some (((Real.exp 1 : ℝ) : ℂ) - 1) :=
    eval_S eval_const_e eval_one he (by simp [Real.pi_pos]) (by simp [Real.pi_pos.le])
  -- `S(e-1, z) = e - 1 - z`
  have h1 := eval_S h0 ht he1 h₁ h₂.le
  -- `S(e, e-1-z) = 1 + z`
  have h2 := eval_S eval_const_e h1 he (by simp [exp_im]; linarith) (by simp [exp_im]; linarith)
  -- `S(1, 1+z) = -z`
  have h3 := eval_S eval_one h2 one_ne_zero (by simp; linarith) (by simp; linarith)
  exact eval_congr h3 (by ring)

/-- Lemma 5 for a real argument, including `x = 0`. -/
theorem eval_N_real (ht : eval t a = some (x : ℂ)) : eval (N t) a = some ((-x : ℝ) : ℂ) :=
  eval_congr (eval_N ht (neg_pi_lt_ofReal_im x) (ofReal_im_lt_pi x)) (ofReal_neg x).symm

/-- Lemma 5 for every `z`: `N(z)` is defined and equals `-z` up to an integer multiple of `2πi`.
The three subtractions have the non-zero first arguments `e - 1`, `e`, `1`. -/
theorem eval_N_mod (ht : eval t a = some z) :
    ∃ m : ℤ, eval (N t) a = some (-z + m * (2 * Real.pi * I)) := by
  have he : ((Real.exp 1 : ℝ) : ℂ) ≠ 0 := ofReal_ne_zero.mpr (Real.exp_pos 1).ne'
  have he1 : ((Real.exp 1 : ℝ) : ℂ) - 1 ≠ 0 :=
    sub_ne_zero.mpr (ofReal_ne_one.mpr (by
      have := Real.add_one_lt_exp (x := 1) one_ne_zero; linarith))
  have h0 : eval (S const_e one) a = some (((Real.exp 1 : ℝ) : ℂ) - 1) :=
    eval_S eval_const_e eval_one he (by simp [Real.pi_pos]) (by simp [Real.pi_pos.le])
  obtain ⟨k₁, h1⟩ := eval_S_mod h0 ht he1
  obtain ⟨k₂, h2⟩ := eval_S_mod eval_const_e h1 he
  obtain ⟨k₃, h3⟩ := eval_S_mod eval_one h2 one_ne_zero
  exact ⟨k₁ - k₂ + k₃, eval_congr h3 (by push_cast; ring)⟩

/-! ## Constants, products and quotients of non-zero numbers -/

/-- `0 := L(1)`. -/
def const_0 : Term n := L one
/-- `-1 := N(1)`. -/
def const_neg : Term n := N one
/-- `2 := S(1, -1)`. -/
def const_2 : Term n := S one const_neg
/-- `3 := S(2, -1)`. -/
def const_3 : Term n := S const_2 const_neg
/-- `1/2 := E(N(L(2)))`. -/
def const_half : Term n := E (N (L const_2))

/-- **Lemma 6**: the value of `L(1)` is `0`. -/
theorem eval_const_0 : eval (const_0 : Term n) a = some 0 := by
  have h := eval_L (eval_one (a := a)) one_ne_zero
  exact eval_congr h (by rw [Lval_of_mem_slitPlane one_mem_slitPlane, log_one])

/-- **Lemma 6**: the value of `N(1)` is `-1`. -/
theorem eval_const_neg : eval (const_neg : Term n) a = some (-1) :=
  eval_N eval_one (by simp [Real.pi_pos]) (by simp [Real.pi_pos])

/-- **Lemma 6**: the value of `S(1,-1)` is `2`. -/
theorem eval_const_2 : eval (const_2 : Term n) a = some 2 :=
  eval_congr (eval_S eval_one eval_const_neg one_ne_zero (by simp [Real.pi_pos])
    (by simp [Real.pi_pos.le])) (by norm_num)

/-- **Lemma 6**: the value of `S(2,-1)` is `3`. -/
theorem eval_const_3 : eval (const_3 : Term n) a = some 3 :=
  eval_congr (eval_S eval_const_2 eval_const_neg two_ne_zero (by simp [Real.pi_pos])
    (by simp [Real.pi_pos.le])) (by norm_num)

/-- **Lemma 6**: the value of `E(N(L(2)))` is `1/2`. -/
theorem eval_const_half : eval (const_half : Term n) a = some (1 / 2) := by
  have h2 : eval (const_2 : Term n) a = some ((2 : ℝ) : ℂ) := eval_congr eval_const_2 (by norm_num)
  have hE := eval_E_real (eval_N_real (eval_L_pos h2 (by norm_num)))
  exact eval_congr hE (by rw [Real.exp_neg, Real.exp_log (by norm_num)]; norm_num)

/-- `M(u, v) := E(S(L(u), N(L(v))))`. -/
def M (s t : Term n) : Term n := E (S (L s) (N (L t)))
/-- `D(u, v) := E(S(L(u), L(v)))`. -/
def D (s t : Term n) : Term n := E (S (L s) (L t))

/-- **Lemma 7** (products), with the weaker hypothesis `v ≠ 0` in place of `v ∉ (-∞, 0]`.
For `u ∉ {0, 1}` and `v ≠ 0`, `M(u,v)` is defined and `M(u,v) = u v`:
`S` and `N` are exact up to multiples of `2πi`, which `exp` removes. -/
theorem eval_M (hs : eval s a = some u) (ht : eval t a = some v) (hu0 : u ≠ 0) (hu1 : u ≠ 1)
    (hv0 : v ≠ 0) : eval (M s t) a = some (u * v) := by
  obtain ⟨m, hN⟩ := eval_N_mod (eval_L ht hv0)
  obtain ⟨k, hS⟩ := eval_S_mod (eval_L hs hu0) hN (Lval_ne_zero hu0 hu1)
  refine eval_congr (eval_E hS) ?_
  have h : Lval u - (-Lval v + m * (2 * Real.pi * I)) + k * (2 * Real.pi * I)
      = Lval u + Lval v + ((k - m : ℤ) : ℂ) * (2 * Real.pi * I) := by push_cast; ring
  rw [h, exp_add, exp_add, exp_Lval hu0, exp_Lval hv0, exp_int_mul_two_pi_mul_I, mul_one]

/-- **Lemma 7** (quotients), with the weaker hypothesis `v ≠ 0`.
For `u ∉ {0, 1}` and `v ≠ 0`, `D(u,v)` is defined and `D(u,v) = u / v`. -/
theorem eval_D (hs : eval s a = some u) (ht : eval t a = some v) (hu0 : u ≠ 0) (hu1 : u ≠ 1)
    (hv0 : v ≠ 0) : eval (D s t) a = some (u / v) := by
  obtain ⟨k, hS⟩ := eval_S_mod (eval_L hs hu0) (eval_L ht hv0) (Lval_ne_zero hu0 hu1)
  refine eval_congr (eval_E hS) ?_
  rw [exp_add, exp_sub, exp_Lval hu0, exp_Lval hv0, exp_int_mul_two_pi_mul_I, mul_one]

/-- `-iπ := eml(1, N(E(e)))`. -/
def const_minus_ipi : Term n := eml one (N (E const_e))
/-- `i := E(N(D(-iπ, 2)))`. -/
def const_i : Term n := E (N (D const_minus_ipi const_2))
/-- `π := M(i, -iπ)`. -/
def const_pi : Term n := M const_i const_minus_ipi
/-- `π/2 := D(π, 2)`. -/
def const_pi_half : Term n := D const_pi const_2
/-- `2i := M(2, i)`. -/
def const_2i : Term n := M const_2 const_i
/-- `iπ := M(i, π)`. -/
def const_ipi : Term n := M const_i const_pi
/-- `2πi := M(2, iπ)`. -/
def const_2ipi : Term n := M const_2 const_ipi

/-- **Lemma 8**: the closed term `eml(1, N(E(e)))` has the value `-iπ`. -/
theorem eval_const_minus_ipi : eval (const_minus_ipi : Term n) a = some (-(Real.pi * I)) := by
  -- `E(e) = e^e` and `N(e^e) = -e^e`, a negative real number
  have hN := eval_N_real (eval_E_real (eval_const_e (a := a)))
  have hneg : -Real.exp (Real.exp 1) < 0 := neg_lt_zero.mpr (Real.exp_pos _)
  -- `Log(-e^e) = ln(e^e) + iπ = e + iπ`
  have hlog : log ((-Real.exp (Real.exp 1) : ℝ) : ℂ) = (Real.exp 1 : ℂ) + Real.pi * I := by
    apply Complex.ext
    · simp only [log_re, norm_real, Real.norm_eq_abs, abs_of_neg hneg, neg_neg, Real.log_exp,
        add_re, ofReal_re, mul_I_re, ofReal_im, neg_zero, add_zero]
    · simp only [log_im, arg_ofReal_of_neg hneg, add_im, ofReal_im, mul_I_im, ofReal_re,
        zero_add]
  -- `eml(1, -e^e) = e - (e + iπ) = -iπ`
  refine eval_congr (eval_eml eval_one hN (ofReal_ne_zero.mpr hneg.ne)) ?_
  rw [hlog]
  push_cast
  ring

/-- **Lemma 8**: the closed term `E(N(D(-iπ, 2)))` has the value `i`. -/
theorem eval_const_i : eval (const_i : Term n) a = some I := by
  have h0 : -((Real.pi : ℂ) * I) ≠ 0 := ne_zero_of_im_ne_zero (by simp [Real.pi_ne_zero])
  have h1 : -((Real.pi : ℂ) * I) ≠ 1 := ne_one_of_im_ne_zero (by simp [Real.pi_ne_zero])
  -- `D(-iπ, 2) = -iπ/2`
  have hD := eval_D (eval_const_minus_ipi (a := a)) eval_const_2 h0 h1 two_ne_zero
  have him : (-((Real.pi : ℂ) * I) / 2).im = -(Real.pi / 2) := by simp; ring
  -- `N(-iπ/2) = iπ/2`, because `Im = -π/2` lies in `(-π, π)`
  have hN := eval_N hD (by rw [him]; linarith [Real.pi_pos]) (by rw [him]; linarith [Real.pi_pos])
  -- `E(iπ/2) = i`
  refine eval_congr (eval_E hN) ?_
  have h2 : -(-((Real.pi : ℂ) * I) / 2) = (Real.pi : ℂ) / 2 * I := by ring
  rw [h2, exp_mul_I, cos_pi_div_two, sin_pi_div_two]
  simp

/-- **Lemma 8**: `M(i, -iπ)` has the value `π`. -/
theorem eval_const_pi : eval (const_pi : Term n) a = some (Real.pi : ℂ) := by
  have h := eval_M (eval_const_i (a := a)) eval_const_minus_ipi I_ne_zero
    (ne_one_of_im_ne_zero (by simp)) (ne_zero_of_im_ne_zero (by simp [Real.pi_ne_zero]))
  exact eval_congr h (by linear_combination (-(Real.pi : ℂ)) * I_sq)

/-- **Lemma 8**: `D(π, 2)` has the value `π/2`. -/
theorem eval_const_pi_half : eval (const_pi_half : Term n) a = some ((Real.pi / 2 : ℝ) : ℂ) := by
  have h := eval_D (eval_const_pi (a := a)) eval_const_2 (ofReal_ne_zero.mpr Real.pi_ne_zero)
    (ofReal_ne_one.mpr (by linarith [Real.pi_gt_three] : (1 : ℝ) < Real.pi).ne')
    two_ne_zero
  exact eval_congr h (by push_cast; rfl)

/-- **Lemma 8**: `M(2, i)` has the value `2i`. -/
theorem eval_const_2i : eval (const_2i : Term n) a = some (2 * I) :=
  eval_M eval_const_2 eval_const_i two_ne_zero (by norm_num) I_ne_zero

/-- **Lemma 8**: `M(i, π)` has the value `iπ`. -/
theorem eval_const_ipi : eval (const_ipi : Term n) a = some (I * Real.pi) :=
  eval_M eval_const_i eval_const_pi I_ne_zero (ne_one_of_im_ne_zero (by simp))
    (ofReal_ne_zero.mpr Real.pi_ne_zero)

/-- **Lemma 8**: `M(2, iπ)` has the value `2πi`. -/
theorem eval_const_2ipi : eval (const_2ipi : Term n) a = some (2 * (I * Real.pi)) :=
  eval_M eval_const_2 eval_const_ipi two_ne_zero (by norm_num)
    (ne_zero_of_im_ne_zero (by simp [Real.pi_ne_zero]))

/-- The closed term `L(-1)` has the value `-iπ` (proof of Lemma 19; Section 4.1).
It is not used in the witnesses. -/
theorem eval_L_const_neg : eval (L (const_neg : Term n)) a = some (-(Real.pi * I)) := by
  have h := eval_L (eval_const_neg (a := a)) (by norm_num)
  exact eval_congr h (by rw [Lval_of_negReal (by simp) (by simp), log_neg_one]; ring)

end EML

-- https://raw.githubusercontent.com/VA00/SymbolicRegressionPackage/c3d890ee844146b48bf951261ac5a3fc8a51bfae/EML_toolkit/EML_lean_proofs/EML/Real/Strict.lean
namespace EML

open Term

variable {n : ℕ} {a : Fin n → ℝ} {s t : Term n} {u v x y : ℝ}

/-- **Definition B.1.** Value of a term at the real point `a` in strict real arithmetic.
`eml(S,T)` is defined iff `S` and `T` are defined and the value of `T` is strictly positive;
its value is then `exp (value of S) - ln (value of T)`. -/
noncomputable def evalR : Term n → (Fin n → ℝ) → Option ℝ
  | one, _ => some 1
  | var j, a => some (a j)
  | eml s t, a =>
    match evalR s a, evalR t a with
    | some u, some v => if 0 < v then some (Real.exp u - Real.log v) else none
    | _, _ => none

/-- The domain of a term in strict real arithmetic: the points where it is defined. -/
def domR (t : Term n) : Set (Fin n → ℝ) := {a | (evalR t a).isSome}

@[simp] theorem evalR_one : evalR (one : Term n) a = some 1 := rfl

@[simp] theorem evalR_var (j : Fin n) : evalR (var j) a = some (a j) := rfl

/-- The rule for a node whose right child is positive. -/
theorem evalR_eml (hs : evalR s a = some u) (ht : evalR t a = some v) (hv : 0 < v) :
    evalR (eml s t) a = some (Real.exp u - Real.log v) := by
  simp [evalR, hs, ht, hv]

/-- A node whose right child is not positive is undefined. -/
theorem evalR_eml_nonpos (ht : evalR t a = some v) (hv : v ≤ 0) : evalR (eml s t) a = none := by
  cases h : evalR s a <;> simp [evalR, h, ht, not_lt.mpr hv]

/-- A node with an undefined left child is undefined. -/
theorem evalR_eml_undef_left (hs : evalR s a = none) : evalR (eml s t) a = none := by
  simp [evalR, hs]

/-- A node with an undefined right child is undefined. -/
theorem evalR_eml_undef_right (ht : evalR t a = none) : evalR (eml s t) a = none := by
  cases h : evalR s a <;> simp [evalR, h, ht]

/-- A node is defined exactly when both children are defined and the right one is positive. -/
theorem evalR_eml_eq_some_iff {r : ℝ} :
    evalR (eml s t) a = some r ↔
      ∃ u v, evalR s a = some u ∧ evalR t a = some v ∧ 0 < v ∧ Real.exp u - Real.log v = r := by
  constructor
  · intro h
    cases hs : evalR s a with
    | none => rw [evalR_eml_undef_left hs] at h; cases h
    | some u =>
      cases ht : evalR t a with
      | none => rw [evalR_eml_undef_right ht] at h; cases h
      | some v =>
        by_cases hv : 0 < v
        · rw [evalR_eml hs ht hv] at h
          exact ⟨u, v, rfl, rfl, hv, Option.some.inj h⟩
        · rw [evalR_eml_nonpos ht (not_lt.mp hv)] at h; cases h
  · rintro ⟨u, v, hs, ht, hv, rfl⟩
    exact evalR_eml hs ht hv

/-! ## Evaluations that respect strict real nodes -/

/-- `V t u` is read "the term `t` has the real value `u`". Such a relation *respects strict real
nodes* if the leaf `1` has the value `1`, and a node `eml(S, T)` whose children have the real
values `u` and `v > 0` has the value `exp u - ln v`. Nothing is assumed about nodes whose right
child is not positive. -/
structure StrictVal (V : Term n → ℝ → Prop) : Prop where
  /-- the leaf `1` has the value `1` -/
  one : V one 1
  /-- a node with real children `u` and `v > 0` has the value `exp u - ln v` -/
  eml : ∀ {s t : Term n} {u v : ℝ}, V s u → V t v → 0 < v →
    V (eml s t) (Real.exp u - Real.log v)

/-- `ValR a t u`: in strict real arithmetic the term `t` is defined at the point `a` and has
the value `u`. -/
abbrev ValR (a : Fin n → ℝ) (t : Term n) (u : ℝ) : Prop := evalR t a = some u

/-- The strict real evaluation at a point respects strict real nodes. -/
theorem strictVal_evalR (a : Fin n → ℝ) : StrictVal (ValR a) where
  one := evalR_one
  eml := fun hs ht hv => evalR_eml hs ht hv

/-- `ValC a t u`: in the complex arithmetic of Theorem 1 the term `t` is defined at the point
`a` and has the real value `u`. -/
abbrev ValC (a : Fin n → ℂ) (t : Term n) (u : ℝ) : Prop := eval t a = some (u : ℂ)

/-- The complex evaluation of Theorem 1 at a point respects strict real nodes: for real `u` and
real `v > 0` the principal logarithm is the real one. Hence every witness of Table B.1 is also
a term of Theorem 1 with the same value, as long as its operands have real values. -/
theorem strictVal_eval (a : Fin n → ℂ) : StrictVal (ValC a) where
  one := by simp [ValC]
  eml := fun {s t u v} hs ht hv => by
    have hv0 : (v : ℂ) ≠ 0 := by exact_mod_cast hv.ne'
    change eval (Term.eml s t) a = some _
    rw [eval_eml hs ht hv0]
    congr 1
    rw [Complex.ofReal_sub, Complex.ofReal_exp, Complex.ofReal_log hv.le]

variable {V : Term n → ℝ → Prop}

/-- If a term has the value `u` and `u = u'`, it has the value `u'`. -/
theorem val_congr (h : V t u) {u' : ℝ} (hu : u = u') : V t u' :=
  hu ▸ h

/-! ## Lemma B.1: exponential, logarithm, addition and subtraction on all of ℝ² -/

/-- **Lemma B.1.** `E(t) = eml(t, 1) = e^t` for every real `t`. -/
theorem val_E (hV : StrictVal V) (ht : V t u) : V (E t) (Real.exp u) :=
  val_congr (hV.eml ht hV.one one_pos) (by simp)

/-- **Lemma B.1.** `L(u) = eml(1, E(eml(1, u))) = ln u` for `u > 0`. -/
theorem val_L (hV : StrictVal V) (ht : V t u) (hu : 0 < u) : V (L t) (Real.log u) :=
  val_congr (hV.eml hV.one (val_E hV (hV.eml hV.one ht hu)) (Real.exp_pos _))
    (by rw [Real.log_exp]; ring)

/-- `F(t, v) := eml(t, E(v))`. -/
def F1b (s t : Term n) : Term n := eml s (E t)

/-- **Lemma B.1.** `F(t, v) = e^t - v` for all real `t`, `v`. -/
theorem val_F1b (hV : StrictVal V) (hs : V s u) (ht : V t v) :
    V (F1b s t) (Real.exp u - v) :=
  val_congr (hV.eml hs (val_E hV ht) (Real.exp_pos _)) (by rw [Real.log_exp])

/-- `B(t) := L(F(t, t))`. -/
def B1b (t : Term n) : Term n := L (F1b t t)

/-- The tangent inequality `e^t ≥ 1 + t` in the form used below: `e^t - t ≥ 1 > 0`. -/
theorem exp_sub_self_pos (u : ℝ) : 0 < Real.exp u - u := by
  linarith [Real.add_one_le_exp u]

/-- **Lemma B.1.** `B(t) = ln(e^t - t)` for every real `t`; in particular `e^{B(t)} = e^t - t`. -/
theorem val_B1b (hV : StrictVal V) (ht : V t u) :
    V (B1b t) (Real.log (Real.exp u - u)) :=
  val_L hV (val_F1b hV ht ht) (exp_sub_self_pos u)

/-- `w₊(x, y) := F(x, F(B(x), y))`. -/
def Wadd1b (s t : Term n) : Term n := F1b s (F1b (B1b s) t)

/-- **Lemma B.1.** `w₊(x, y) = x + y` for all real `x`, `y`. -/
theorem val_Wadd1b (hV : StrictVal V) (hs : V s u) (ht : V t v) :
    V (Wadd1b s t) (u + v) :=
  val_congr (val_F1b hV hs (val_F1b hV (val_B1b hV hs) ht))
    (by rw [Real.exp_log (exp_sub_self_pos u)]; ring)

/-- `w₋(x, y) := F(B(y), F(y, x))`. -/
def Wsub1b (s t : Term n) : Term n := F1b (B1b t) (F1b t s)

/-- **Lemma B.1.** `w₋(x, y) = x - y` for all real `x`, `y`. -/
theorem val_Wsub1b (hV : StrictVal V) (hs : V s u) (ht : V t v) :
    V (Wsub1b s t) (u - v) :=
  val_congr (val_F1b hV (val_B1b hV ht) (val_F1b hV ht hs))
    (by rw [Real.exp_log (exp_sub_self_pos v)]; ring)

/-! ## The constants `e`, `0`, `-1`, `2` and the unary minus -/

/-- `e = E(1)`. (`const_e` of Theorem 1 is the same term `eml(1, 1)`.) -/
theorem val_const_e (hV : StrictVal V) : V const_e (Real.exp 1) :=
  val_E hV hV.one

/-- `0 := L(1)`. (`const_0` of Theorem 1 is the same term.) -/
theorem val_const_0 (hV : StrictVal V) : V const_0 0 :=
  val_congr (val_L hV hV.one one_pos) Real.log_one

/-- `-x := w₋(0, x)`. -/
def Wminus1b (t : Term n) : Term n := Wsub1b const_0 t

/-- `w₋(0, x) = -x` for every real `x`. -/
theorem val_Wminus1b (hV : StrictVal V) (ht : V t u) : V (Wminus1b t) (-u) :=
  val_congr (val_Wsub1b hV (val_const_0 hV) ht) (by ring)

/-- `-1 := w₋(0, 1)`. -/
def const_neg1b : Term n := Wminus1b one

theorem val_const_neg1b (hV : StrictVal V) : V const_neg1b (-1) :=
  val_Wminus1b hV hV.one

/-- `2 := w₊(1, 1)`. -/
def const_2_1b : Term n := Wadd1b one one

theorem val_const_2_1b (hV : StrictVal V) : V const_2_1b 2 :=
  val_congr (val_Wadd1b hV hV.one hV.one) (by norm_num)

end EML

-- https://raw.githubusercontent.com/VA00/SymbolicRegressionPackage/c3d890ee844146b48bf951261ac5a3fc8a51bfae/EML_toolkit/EML_lean_proofs/EML/Real/Extended.lean
namespace EML

open Term

variable {n : ℕ} {a : Fin n → ℝ} {s t : Term n} {u v : ℝ} {p q : EReal}

/-- **Definition C.1** and **Table C.1.** `eml(u, v) = exp u - ln v` on the extended reals.
The tests follow the columns of Table C.1 from left to right:
`v < 0` (including `v = -∞`): undefined; `v = 0`: `+∞`; `v = +∞`: `-∞`, but undefined if
also `u = +∞`; and for `0 < v < +∞`: `+∞` if `u = +∞`, `-ln v` if `u = -∞`, and
`exp u - ln v` if `u` is finite. -/
noncomputable def emlE (p q : EReal) : Option EReal :=
  if q < 0 then none
  else if q = 0 then some ⊤
  else if q = ⊤ then (if p = ⊤ then none else some ⊥)
  else if p = ⊤ then some ⊤
  else if p = ⊥ then some ((-Real.log q.toReal : ℝ) : EReal)
  else some ((Real.exp p.toReal - Real.log q.toReal : ℝ) : EReal)

/-! ### The entries of Table C.1 -/

/-- Columns `v = -∞` and `-∞ < v < 0`: undefined in every row. -/
theorem emlE_neg (hq : q < 0) : emlE p q = none := by
  simp [emlE, hq]

/-- Column `v = -∞`. -/
theorem emlE_right_bot : emlE p ⊥ = none :=
  emlE_neg EReal.bot_lt_zero

/-- Column `-∞ < v < 0`. -/
theorem emlE_right_coe_neg (hv : v < 0) : emlE p (v : EReal) = none :=
  emlE_neg (by exact_mod_cast hv)

/-- Column `v = 0`: `+∞` in every row. -/
theorem emlE_right_zero : emlE p ((0 : ℝ) : EReal) = some ⊤ := by
  simp [emlE]

/-- Column `0 < v < +∞`, row `u = -∞`: `-ln v`. -/
theorem emlE_bot_coe (hv : 0 < v) :
    emlE ⊥ (v : EReal) = some ((-Real.log v : ℝ) : EReal) := by
  have h1 : ¬ ((v : EReal) < 0) := not_lt.mpr (EReal.coe_nonneg.mpr hv.le)
  have h2 : (v : EReal) ≠ 0 := by exact_mod_cast hv.ne'
  simp [emlE, h1, h2]

/-- Column `0 < v < +∞`, row `u ∈ ℝ`: `exp u - ln v`. -/
theorem emlE_coe_coe (hv : 0 < v) :
    emlE (u : EReal) (v : EReal) = some ((Real.exp u - Real.log v : ℝ) : EReal) := by
  have h1 : ¬ ((v : EReal) < 0) := not_lt.mpr (EReal.coe_nonneg.mpr hv.le)
  have h2 : (v : EReal) ≠ 0 := by exact_mod_cast hv.ne'
  simp [emlE, h1, h2]

/-- Column `0 < v < +∞`, row `u = +∞`: `+∞`. -/
theorem emlE_top_coe (hv : 0 < v) : emlE ⊤ (v : EReal) = some ⊤ := by
  have h1 : ¬ ((v : EReal) < 0) := not_lt.mpr (EReal.coe_nonneg.mpr hv.le)
  have h2 : (v : EReal) ≠ 0 := by exact_mod_cast hv.ne'
  simp [emlE, h1, h2]

/-- Column `v = +∞`, row `u = -∞`: `-∞`. -/
theorem emlE_bot_top : emlE ⊥ ⊤ = some ⊥ := by
  simp [emlE]

/-- Column `v = +∞`, row `u ∈ ℝ`: `-∞`. -/
theorem emlE_coe_top : emlE (u : EReal) ⊤ = some ⊥ := by
  simp [emlE]

/-- Column `v = +∞`, row `u = +∞`: the difference `+∞ - (+∞)` is undefined. -/
theorem emlE_top_top : emlE ⊤ ⊤ = none := by
  simp [emlE]

/-! ### Terms -/

/-- **Definition C.1.** Value of a term at the finite real point `a` in extended real
arithmetic. A node is defined iff both children are defined and Table C.1 gives a value. -/
noncomputable def evalE : Term n → (Fin n → ℝ) → Option EReal
  | one, _ => some ((1 : ℝ) : EReal)
  | var j, a => some ((a j : ℝ) : EReal)
  | eml s t, a =>
    match evalE s a, evalE t a with
    | some p, some q => emlE p q
    | _, _ => none

/-- The domain of a term in extended real arithmetic: the finite real points where the term has
a value in `ℝ ∪ {-∞, +∞}`. -/
def domE (t : Term n) : Set (Fin n → ℝ) := {a | (evalE t a).isSome}

theorem evalE_one : evalE (one : Term n) a = some ((1 : ℝ) : EReal) := rfl

theorem evalE_var (j : Fin n) : evalE (var j) a = some ((a j : ℝ) : EReal) := rfl

/-- The rule for a node: the value is read off Table C.1. -/
theorem evalE_eml (hs : evalE s a = some p) (ht : evalE t a = some q) :
    evalE (eml s t) a = emlE p q := by
  simp [evalE, hs, ht]

/-- A node with an undefined left child is undefined. -/
theorem evalE_eml_undef_left (hs : evalE s a = none) : evalE (eml s t) a = none := by
  simp [evalE, hs]

/-- A node with an undefined right child is undefined. -/
theorem evalE_eml_undef_right (ht : evalE t a = none) : evalE (eml s t) a = none := by
  cases h : evalE s a <;> simp [evalE, h, ht]

/-- `ValE a t u`: in extended real arithmetic the term `t` is defined at the point `a` and has
the finite value `u`. -/
abbrev ValE (a : Fin n → ℝ) (t : Term n) (u : ℝ) : Prop := evalE t a = some (u : EReal)

/-- Step 1 of the proof of Theorem 1c. The extended real evaluation respects strict real
nodes: for finite children with a positive right child, Table C.1 gives `exp u - ln v`. Hence
every lemma `val_…` of `EML.Real.Strict` holds for `evalE`, for operands with finite values. -/
theorem strictVal_evalE (a : Fin n → ℝ) : StrictVal (ValE a) where
  one := evalE_one
  eml := fun hs ht hv => by
    change evalE (Term.eml _ _) a = some _
    rw [evalE_eml hs ht, emlE_coe_coe hv]

/-- A term that is defined at a point in strict real arithmetic has the same value in extended
real arithmetic. -/
theorem evalE_of_evalR {t : Term n} {w : ℝ} (h : evalR t a = some w) :
    evalE t a = some (w : EReal) := by
  induction t generalizing w with
  | one =>
    rw [evalR_one, Option.some.injEq] at h
    rw [evalE_one, h]
  | var j =>
    rw [evalR_var, Option.some.injEq] at h
    rw [evalE_var, h]
  | eml s t ihs iht =>
    obtain ⟨u, v, hs, ht, hv, rfl⟩ := evalR_eml_eq_some_iff.mp h
    rw [evalE_eml (ihs hs) (iht ht), emlE_coe_coe hv]

/-! ## Lemma C.1: exponential and logarithm at the two ends -/

/-- **Lemma C.1.** `E(-∞) = 0`. -/
theorem evalE_E_bot (ht : evalE t a = some ⊥) : evalE (E t) a = some ((0 : ℝ) : EReal) := by
  rw [E, evalE_eml ht evalE_one, emlE_bot_coe one_pos]
  simp

/-- **Lemma C.1.** `E(+∞) = +∞`. -/
theorem evalE_E_top (ht : evalE t a = some ⊤) : evalE (E t) a = some ⊤ := by
  rw [E, evalE_eml ht evalE_one, emlE_top_coe one_pos]

/-- **Lemma C.1.** `L(0) = -∞`: the successive values are `+∞, +∞, -∞`. -/
theorem evalE_L_zero (ht : evalE t a = some ((0 : ℝ) : EReal)) : evalE (L t) a = some ⊥ := by
  have h1 : evalE (eml one t) a = some ⊤ := by
    rw [evalE_eml evalE_one ht, emlE_right_zero]
  rw [L, evalE_eml evalE_one (evalE_E_top h1), emlE_coe_top]

/-- **Lemma C.1.** `L(+∞) = +∞`: the successive values are `-∞, 0, +∞`. -/
theorem evalE_L_top (ht : evalE t a = some ⊤) : evalE (L t) a = some ⊤ := by
  have h1 : evalE (eml one t) a = some ⊥ := by
    rw [evalE_eml evalE_one ht, emlE_coe_top]
  rw [L, evalE_eml evalE_one (evalE_E_bot h1), emlE_right_zero]

/-- **Lemma C.1.** `F(t, +∞) = e^t - ∞ = -∞` for finite `t`. -/
theorem evalE_F1b_top (hs : evalE s a = some (u : EReal)) (ht : evalE t a = some ⊤) :
    evalE (F1b s t) a = some ⊥ := by
  rw [F1b, evalE_eml hs (evalE_E_top ht), emlE_coe_top]

/-- **Lemma C.1.** `F(t, -∞) = e^t + ∞ = +∞` for finite `t`. -/
theorem evalE_F1b_bot (hs : evalE s a = some (u : EReal)) (ht : evalE t a = some ⊥) :
    evalE (F1b s t) a = some ⊤ := by
  rw [F1b, evalE_eml hs (evalE_E_bot ht), emlE_right_zero]

/-- `+∞ := eml(1, 0)`, a closed term. (The same term as `const_pinf` of Theorem 1a.) -/
def const_pinf1c : Term n := eml one const_0

/-- `-∞ := eml(1, +∞)`, a closed term. (The same term as `const_ninf` of Theorem 1a.) -/
def const_ninf1c : Term n := eml one const_pinf1c

/-- **Lemma C.1.** The closed term `eml(1, 0)` has the value `+∞`. -/
theorem evalE_const_pinf1c : evalE (const_pinf1c : Term n) a = some ⊤ := by
  rw [const_pinf1c, evalE_eml evalE_one (val_const_0 (strictVal_evalE a)), emlE_right_zero]

/-- **Lemma C.1.** The closed term `eml(1, +∞)` has the value `-∞`. -/
theorem evalE_const_ninf1c : evalE (const_ninf1c : Term n) a = some ⊥ := by
  rw [const_ninf1c, evalE_eml evalE_one evalE_const_pinf1c, emlE_coe_top]

end EML

-- https://raw.githubusercontent.com/VA00/SymbolicRegressionPackage/c3d890ee844146b48bf951261ac5a3fc8a51bfae/EML_toolkit/EML_lean_proofs/EML/Complex/Semantics.lean
namespace EML

open Complex Term

/-- The values of Appendix A: the complex numbers and the two directed infinities. -/
inductive XC
  /-- a complex number -/
  | num : ℂ → XC
  /-- `∞₋`, `DirectedInfinity[-1]` of the Wolfram Language -/
  | ninf : XC
  /-- `∞₊`, `DirectedInfinity[1]` of the Wolfram Language -/
  | pinf : XC

open XC

/-- **Definition A.1** and **Table A.1**: `EML(z, w) = exp z - Log w`, where
`exp ∞₋ = 0`, `exp ∞₊ = ∞₊`, `Log 0 = ∞₋` and `Log ∞₋ = Log ∞₊ = ∞₊`.
Rows: `z` a number, `∞₋`, `∞₊`. In each row: `w` a number (`0` or not), `∞₋`, `∞₊`.
`none` means undefined (`∞₊ - ∞₊`). -/
noncomputable def EMLop : XC → XC → Option XC
  | num z, num w => if w = 0 then some pinf else some (num (exp z - log w))
  | num _, ninf => some ninf
  | num _, pinf => some ninf
  | ninf, num w => if w = 0 then some pinf else some (num (-log w))
  | ninf, ninf => some ninf
  | ninf, pinf => some ninf
  | pinf, num _ => some pinf
  | pinf, ninf => none
  | pinf, pinf => none

variable {n : ℕ} {a : Fin n → ℂ} {s t : Term n} {u v : XC} {z w : ℂ}

/-- Definition 2 with `EML` in place of `eml`: the node `EML(S, T)` is defined if and only if
`S` and `T` are defined and Table A.1 gives a value at their values. -/
noncomputable def evalX : Term n → (Fin n → ℂ) → Option XC
  | one, _ => some (num 1)
  | var j, a => some (num (a j))
  | eml s t, a =>
    match evalX s a, evalX t a with
    | some u, some v => EMLop u v
    | _, _ => none

/-- The domain of a term in Appendix A: the points where it is defined. -/
def domX (t : Term n) : Set (Fin n → ℂ) := {a | (evalX t a).isSome}

@[simp] theorem evalX_one : evalX (one : Term n) a = some (num 1) := rfl

@[simp] theorem evalX_var (j : Fin n) : evalX (var j) a = some (num (a j)) := rfl

/-- The rule for a node: the value is read off Table A.1. -/
theorem evalX_eml (hs : evalX s a = some u) (ht : evalX t a = some v) :
    evalX (eml s t) a = EMLop u v := by
  simp [evalX, hs, ht]

/-- If a term has the value `u` and `u = u'`, it has the value `u'`. -/
theorem evalX_congr (h : evalX t a = some u) {u' : XC} (hu : u = u') : evalX t a = some u' :=
  hu ▸ h

/-- Section A.1: the operators `eml` and `EML` agree on `ℂ × ℂ*`. -/
theorem EMLop_num (hw : w ≠ 0) : EMLop (num z) (num w) = some (num (exp z - log w)) := by
  simp [EMLop, hw]

/-- Section A.1: a term that is defined at a point in the sense of Definition 2 has the same
value here. Hence the lemmas of Section 2 remain valid. -/
theorem evalX_of_eval {t : Term n} {z : ℂ} (h : eval t a = some z) :
    evalX t a = some (num z) := by
  induction t generalizing z with
  | one =>
    simp only [eval_one, Option.some.injEq] at h
    simp [h]
  | var j =>
    simp only [eval_var, Option.some.injEq] at h
    simp [h]
  | eml s t ihs iht =>
    cases hs : eval s a with
    | none => simp [eval, hs] at h
    | some u =>
      cases ht : eval t a with
      | none => simp [eval, hs, ht] at h
      | some v =>
        by_cases hv : v = 0
        · simp [eval, hs, ht, hv] at h
        · have hz : exp u - log v = z := by simpa [eval, hs, ht, hv] using h
          rw [evalX_eml (ihs hs) (iht ht), EMLop_num hv, hz]

end EML

-- https://raw.githubusercontent.com/VA00/SymbolicRegressionPackage/c3d890ee844146b48bf951261ac5a3fc8a51bfae/EML_toolkit/EML_lean_proofs/EML/Complex/Arith.lean
namespace EML

open Complex Term XC

variable {n : ℕ} {a : Fin n → ℂ} {s t : Term n} {u v z w : ℂ}

/-! ## Start of the proof: the closed terms of Corollary 2 and Lemmas 6, 8 keep their values -/

theorem evalX_const_e : evalX (const_e : Term n) a = some (num (Real.exp 1)) :=
  evalX_of_eval eval_const_e

theorem evalX_const_0 : evalX (const_0 : Term n) a = some (num 0) := evalX_of_eval eval_const_0

theorem evalX_const_neg : evalX (const_neg : Term n) a = some (num (-1)) :=
  evalX_of_eval eval_const_neg

theorem evalX_const_2 : evalX (const_2 : Term n) a = some (num 2) := evalX_of_eval eval_const_2

theorem evalX_const_half : evalX (const_half : Term n) a = some (num (1 / 2)) :=
  evalX_of_eval eval_const_half

theorem evalX_const_i : evalX (const_i : Term n) a = some (num I) := evalX_of_eval eval_const_i

theorem evalX_const_pi : evalX (const_pi : Term n) a = some (num Real.pi) :=
  evalX_of_eval eval_const_pi

/-- Lemma 1 in Appendix A: `E(z) = exp z` for every `z ∈ ℂ`. -/
theorem evalX_E (ht : evalX t a = some (num z)) : evalX (E t) a = some (num (exp z)) := by
  rw [E, evalX_eml ht evalX_one, EMLop_num one_ne_zero, log_one, sub_zero]

/-- Lemma 3 in Appendix A: `L(z)` for `z ≠ 0`, the same value as in Section 2. -/
theorem evalX_L (ht : evalX t a = some (num z)) (hz : z ≠ 0) :
    evalX (L t) a = some (num (Lval z)) := by
  have h1 : evalX (eml one t) a = some (num (exp 1 - log z)) := by
    rw [evalX_eml evalX_one ht, EMLop_num hz]
  rw [L, evalX_eml evalX_one (evalX_E h1), EMLop_num (exp_ne_zero _), Lval_eq]

/-! ## Step 1: the two infinities, reciprocal and multiplication -/

/-- `∞₊ := EML(1, 0)`, where `0` is the closed term `L(1)` of Lemma 6. -/
def const_pinf : Term n := eml one const_0
/-- `∞₋ := EML(1, ∞₊)`. -/
def const_ninf : Term n := eml one const_pinf

/-- **Lemma A.1**: the closed term `EML(1, 0)` has the value `∞₊`. -/
theorem evalX_const_pinf : evalX (const_pinf : Term n) a = some pinf := by
  rw [const_pinf, evalX_eml evalX_one evalX_const_0]
  simp [EMLop]

/-- **Lemma A.1**: the closed term `EML(1, ∞₊)` has the value `∞₋`. -/
theorem evalX_const_ninf : evalX (const_ninf : Term n) a = some ninf := by
  rw [const_ninf, evalX_eml evalX_one evalX_const_pinf]
  rfl

/-- **Lemma A.2 (a)**: `E(∞₋) = 0`. -/
theorem evalX_E_ninf (ht : evalX t a = some ninf) : evalX (E t) a = some (num 0) := by
  rw [E, evalX_eml ht evalX_one]
  simp [EMLop]

/-- **Lemma A.2 (a)**: `E(∞₊) = ∞₊`. -/
theorem evalX_E_pinf (ht : evalX t a = some pinf) : evalX (E t) a = some pinf := by
  rw [E, evalX_eml ht evalX_one]
  rfl

/-- **Lemma A.2 (b)**: `L(0) = ∞₋`. -/
theorem evalX_L_zero (ht : evalX t a = some (num 0)) : evalX (L t) a = some ninf := by
  have h1 : evalX (eml one t) a = some pinf := by
    rw [evalX_eml evalX_one ht]
    simp [EMLop]
  rw [L, evalX_eml evalX_one (evalX_E_pinf h1)]
  rfl

/-- **Lemma A.2 (b)**: `L(∞₋) = ∞₊`. -/
theorem evalX_L_ninf (ht : evalX t a = some ninf) : evalX (L t) a = some pinf := by
  have h1 : evalX (eml one t) a = some ninf := by
    rw [evalX_eml evalX_one ht]
    rfl
  rw [L, evalX_eml evalX_one (evalX_E_ninf h1)]
  simp [EMLop]

/-- **Lemma A.2 (b)**: `L(∞₊) = ∞₊`. -/
theorem evalX_L_pinf (ht : evalX t a = some pinf) : evalX (L t) a = some pinf := by
  have h1 : evalX (eml one t) a = some ninf := by
    rw [evalX_eml evalX_one ht]
    rfl
  rw [L, evalX_eml evalX_one (evalX_E_ninf h1)]
  simp [EMLop]

/-- **Lemma A.2 (b)**, consequence: `exp(L(u)) = u` for every `u ∈ ℂ`, including `u = 0`,
where `L(0) = ∞₋` and `exp ∞₋ = 0`. Written for a node: `EML(L(u), w) = u - Log w`
for every `u ∈ ℂ` and every `w ≠ 0`. -/
theorem evalX_eml_L (hs : evalX s a = some (num u)) (ht : evalX t a = some (num w)) (hw : w ≠ 0) :
    evalX (eml (L s) t) a = some (num (u - log w)) := by
  by_cases hu : u = 0
  · subst hu
    rw [evalX_eml (evalX_L_zero hs) ht]
    simp [EMLop, hw]
  · rw [evalX_eml (evalX_L hs hu) ht, EMLop_num hw, exp_Lval hu]

/-- The unwinding number `K(w) = ⌈(Im w - π) / (2π)⌉` of (F2). -/
noncomputable def unw (w : ℂ) : ℤ := ⌈(w.im - Real.pi) / (2 * Real.pi)⌉

/-- (F2) written with `unw`: `Log(exp w) = w - 2πi K(w)`. -/
theorem log_exp_unw (w : ℂ) : log (exp w) = w - 2 * Real.pi * I * unw w := by
  rw [F2 w, unw]
  ring

/-- The unwinding number of a real number is `0`. -/
theorem unw_of_im_eq_zero (h : w.im = 0) : unw w = 0 := by
  rw [unw, h, Int.ceil_eq_iff]
  have hpi : (0 : ℝ) < Real.pi := Real.pi_pos
  constructor
  · rw [lt_div_iff₀ (by positivity)]
    push_cast
    linarith
  · rw [div_le_iff₀ (by positivity)]
    push_cast
    linarith

/-- **Lemma A.2 (c)**: for all `u, v ∈ ℂ` the term `S(u, v)` is defined and
`S(u, v) = u - v + 2πi K(v)`. -/
theorem evalX_S (hs : evalX s a = some (num u)) (ht : evalX t a = some (num v)) :
    evalX (S s t) a = some (num (u - v + 2 * Real.pi * I * unw v)) := by
  rw [S, evalX_eml_L hs (evalX_E ht) (exp_ne_zero v), log_exp_unw]
  ring_nf

/-- **Lemma A.2 (c)**, last claim: `S(v, v) = 2πi K(v)`. -/
theorem evalX_S_self (ht : evalX t a = some (num v)) :
    evalX (S t t) a = some (num (2 * Real.pi * I * unw v)) :=
  evalX_congr (evalX_S ht ht) (by ring_nf)

/-- `W_inv(z) := E(EML(∞₋, z))`. -/
def Winv1a (t : Term n) : Term n := E (eml const_ninf t)

/-- **Lemma A.3**: `W_inv(z) = 1/z` for every `z ≠ 0`. -/
theorem evalX_Winv1a (ht : evalX t a = some (num z)) (hz : z ≠ 0) :
    evalX (Winv1a t) a = some (num z⁻¹) := by
  -- `EML(∞₋, z) = -Log z`
  have h1 : evalX (eml const_ninf t) a = some (num (-log z)) := by
    rw [evalX_eml evalX_const_ninf ht]
    simp [EMLop, hz]
  rw [Winv1a, evalX_E h1, exp_neg, exp_log hz]

/-- **Lemma A.3**: `W_inv(0) = ∞₊`. -/
theorem evalX_Winv1a_zero (ht : evalX t a = some (num 0)) : evalX (Winv1a t) a = some pinf := by
  have h1 : evalX (eml const_ninf t) a = some pinf := by
    rw [evalX_eml evalX_const_ninf ht]
    simp [EMLop]
  rw [Winv1a, evalX_E_pinf h1]

/-- **Lemma A.3**: `W_inv(∞₋) = 0`. -/
theorem evalX_Winv1a_ninf (ht : evalX t a = some ninf) : evalX (Winv1a t) a = some (num 0) := by
  have h1 : evalX (eml const_ninf t) a = some ninf := by
    rw [evalX_eml evalX_const_ninf ht]
    rfl
  rw [Winv1a, evalX_E_ninf h1]

/-- **Lemma A.3**: `W_inv(∞₊) = 0`. -/
theorem evalX_Winv1a_pinf (ht : evalX t a = some pinf) : evalX (Winv1a t) a = some (num 0) := by
  have h1 : evalX (eml const_ninf t) a = some ninf := by
    rw [evalX_eml evalX_const_ninf ht]
    rfl
  rw [Winv1a, evalX_E_ninf h1]

/-- `W×(z, w) := W_inv(E(EML(L(EML(∞₋, z)), w)))`. -/
def Wmul1a (s t : Term n) : Term n := Winv1a (E (eml (L (eml const_ninf s)) t))

/-- **Lemma A.4**: for all `z, w ∈ ℂ` the term `W×(z, w)` is defined and `W×(z, w) = z w`. -/
theorem evalX_Wmul1a (hs : evalX s a = some (num z)) (ht : evalX t a = some (num w)) :
    evalX (Wmul1a s t) a = some (num (z * w)) := by
  by_cases hz : z = 0
  · -- `z = 0`: `EML(∞₋, 0) = ∞₊`, `L(∞₊) = ∞₊`, `EML(∞₊, w) = ∞₊`, and `W_inv(E(∞₊)) = 0`
    subst hz
    have h1 : evalX (eml const_ninf s) a = some pinf := by
      rw [evalX_eml evalX_const_ninf hs]
      simp [EMLop]
    have h2 : evalX (eml (L (eml const_ninf s)) t) a = some pinf := by
      rw [evalX_eml (evalX_L_pinf h1) ht]
      rfl
    exact evalX_congr (evalX_Winv1a_pinf (evalX_E_pinf h2)) (by simp)
  · -- `z ≠ 0`: `EML(∞₋, z) = -Log z`
    have h1 : evalX (eml const_ninf s) a = some (num (-log z)) := by
      rw [evalX_eml evalX_const_ninf hs]
      simp [EMLop, hz]
    by_cases hw : w = 0
    · -- `w = 0`: `EML(L(-Log z), 0) = ∞₊`, whether `L(-Log z)` is a number or `∞₋`
      subst hw
      have h2 : evalX (eml (L (eml const_ninf s)) t) a = some pinf := by
        by_cases hl : -log z = 0
        · rw [hl] at h1
          rw [evalX_eml (evalX_L_zero h1) ht]
          simp [EMLop]
        · rw [evalX_eml (evalX_L h1 hl) ht]
          simp [EMLop]
      exact evalX_congr (evalX_Winv1a_pinf (evalX_E_pinf h2)) (by simp)
    · -- `z, w ≠ 0`: `EML(L(-Log z), w) = -Log z - Log w`, and `W_inv(exp(-Log z - Log w)) = z w`
      have h2 := evalX_E (evalX_eml_L h1 ht hw)
      refine evalX_congr (evalX_Winv1a h2 (exp_ne_zero _)) ?_
      congr 1
      rw [← exp_neg, show -(-log z - log w) = log z + log w by ring, exp_add, exp_log hz,
        exp_log hw]

/-! ## Step 2: arithmetic for all complex arguments -/

/-- `-i := W×(-1, i)`. -/
def const_minus_i : Term n := Wmul1a const_neg const_i

/-- The closed term `W×(-1, i)` has the value `-i`. -/
theorem evalX_const_minus_i : evalX (const_minus_i : Term n) a = some (num (-I)) :=
  evalX_congr (evalX_Wmul1a evalX_const_neg evalX_const_i) (by ring_nf)

/-- `W₋(z, w) := W×(-i, S(W×(i, S(z, w)), W×(i, S(w, w))))`. -/
def Wsub1a (s t : Term n) : Term n :=
  Wmul1a const_minus_i (S (Wmul1a const_i (S s t)) (Wmul1a const_i (S t t)))

/-- **Lemma A.5**: for all `z, w ∈ ℂ` the term `W₋(z, w)` is defined and `W₋(z, w) = z - w`. -/
theorem evalX_Wsub1a (hs : evalX s a = some (num z)) (ht : evalX t a = some (num w)) :
    evalX (Wsub1a s t) a = some (num (z - w)) := by
  -- `S(z, w) = z - w + 2πi K(w)` and `S(w, w) = 2πi K(w)` (Lemma A.2 (c))
  have h1 := evalX_Wmul1a evalX_const_i (evalX_S hs ht)
  have h2 := evalX_Wmul1a evalX_const_i (evalX_S_self ht)
  -- `W×(i, S(w, w)) = -2π K(w)` is real, so its unwinding number is `0`
  have hK : unw (I * (2 * Real.pi * I * unw w)) = 0 := by
    apply unw_of_im_eq_zero
    simp
  have h3 := evalX_Wmul1a evalX_const_minus_i (evalX_S h1 h2)
  refine evalX_congr h3 ?_
  rw [hK]
  congr 1
  linear_combination (-(z - w)) * I_sq

/-- **Corollary A.6**: `W_minus(z) := W×(-1, z)`. -/
def Wminus1a (t : Term n) : Term n := Wmul1a const_neg t
/-- **Corollary A.6**: `W₊(z, w) := W₋(z, W_minus(w))`. -/
def Wadd1a (s t : Term n) : Term n := Wsub1a s (Wminus1a t)
/-- **Corollary A.6**: `W_sqr(z) := W×(z, z)`. -/
def Wsqr1a (t : Term n) : Term n := Wmul1a t t
/-- **Corollary A.6**: `W_half(z) := W×(1/2, z)`. -/
def Whalf1a (t : Term n) : Term n := Wmul1a const_half t
/-- **Corollary A.6**: `W_avg(z, w) := W_half(W₊(z, w))`. -/
def Wavg1a (s t : Term n) : Term n := Whalf1a (Wadd1a s t)
/-- **Corollary A.6**: `W/(z, w) := W×(z, W_inv(w))`. -/
def Wdiv1a (s t : Term n) : Term n := Wmul1a s (Winv1a t)

/-- **Corollary A.6**: `W_minus(z) = -z` for every `z ∈ ℂ`. -/
theorem evalX_Wminus1a (ht : evalX t a = some (num z)) : evalX (Wminus1a t) a = some (num (-z)) :=
  evalX_congr (evalX_Wmul1a evalX_const_neg ht) (by ring_nf)

/-- **Corollary A.6**: `W₊(z, w) = z + w` for all `z, w ∈ ℂ`. -/
theorem evalX_Wadd1a (hs : evalX s a = some (num z)) (ht : evalX t a = some (num w)) :
    evalX (Wadd1a s t) a = some (num (z + w)) :=
  evalX_congr (evalX_Wsub1a hs (evalX_Wminus1a ht)) (by ring_nf)

/-- **Corollary A.6**: `W_sqr(z) = z²` for every `z ∈ ℂ`. -/
theorem evalX_Wsqr1a (ht : evalX t a = some (num z)) : evalX (Wsqr1a t) a = some (num (z ^ 2)) :=
  evalX_congr (evalX_Wmul1a ht ht) (by ring_nf)

/-- **Corollary A.6**: `W_half(z) = z/2` for every `z ∈ ℂ`. -/
theorem evalX_Whalf1a (ht : evalX t a = some (num z)) : evalX (Whalf1a t) a = some (num (z / 2)) :=
  evalX_congr (evalX_Wmul1a evalX_const_half ht) (by ring_nf)

/-- **Corollary A.6**: `W_avg(z, w) = (z + w)/2` for all `z, w ∈ ℂ`. -/
theorem evalX_Wavg1a (hs : evalX s a = some (num z)) (ht : evalX t a = some (num w)) :
    evalX (Wavg1a s t) a = some (num ((z + w) / 2)) :=
  evalX_Whalf1a (evalX_Wadd1a hs ht)

/-- **Corollary A.6**: `W/(z, w) = z/w` for every `z ∈ ℂ` and every `w ≠ 0`. -/
theorem evalX_Wdiv1a (hs : evalX s a = some (num z)) (ht : evalX t a = some (num w)) (hw : w ≠ 0) :
    evalX (Wdiv1a s t) a = some (num (z / w)) :=
  evalX_congr (evalX_Wmul1a hs (evalX_Winv1a ht hw)) (by rw [div_eq_mul_inv])

end EML

-- https://raw.githubusercontent.com/VA00/SymbolicRegressionPackage/c3d890ee844146b48bf951261ac5a3fc8a51bfae/EML_toolkit/EML_RPN_complexity/TableChecks.lean
namespace TableChecks

open Complex EML Term XC

variable {n : ℕ} {a : Fin n → ℂ} {s t : Term n} {u v : ℂ} {x y : ℝ}

def invReal (t : Term n) := E (S (eml t t) (E t))
def q : Term n := eml one (E (E (E one)))
def shift : Term n := eml one q
def invC (t : Term n) := E (S (eml (L shift) t) shift)
def logBase (s t : Term n) :=
  eml (eml (L t) (L s)) (E (E (eml (L (L (eml t t))) (L s))))

lemma gap (hy : 0 < y) : 1 < Real.exp y - Real.log y := by
  linarith [Real.add_one_le_exp y, Real.log_le_sub_one_of_pos hy]

lemma safeReal (hx : x ≠ 0) : exp (x : ℂ) - log x ≠ 0 := by
  rcases hx.lt_or_gt with h|h
  · apply ne_zero_of_im_ne_zero
    have ha : arg (x : ℂ) = Real.pi := arg_eq_pi_iff.mpr (by simp [h])
    simp [exp_im, log_im, ha, Real.pi_ne_zero]
  · rw [← ofReal_exp, ← ofReal_log h.le, ← ofReal_sub]
    exact ofReal_ne_zero.mpr (by linarith [gap h])

theorem eval_invReal (hs : eval s a = some (x : ℂ)) (hx : x ≠ 0) :
    eval (invReal s) a = some (1 / (x : ℂ)) := by
  have hn := ofReal_ne_zero.mpr hx
  have h := eval_S_defined (eval_eml hs hs hn) (eval_E hs) (safeReal hx)
  refine eval_congr (eval_E h) ?_
  rw [exp_sub, exp_sub, exp_log hn, exp_log (exp_ne_zero _)]
  field_simp [exp_ne_zero]

lemma eval_q : eval (q : Term n) a =
    some ((Real.exp 1 - Real.exp (Real.exp 1) : ℝ) : ℂ) := by
  have h := eval_eml (eval_one (a := a)) (eval_E (eval_E eval_const_e)) (exp_ne_zero _)
  refine eval_congr h ?_
  rw [← ofReal_exp, ← ofReal_exp, ← ofReal_log (Real.exp_pos _).le, Real.log_exp]
  simp

lemma shift_spec : ∃ c : ℂ, eval (shift : Term n) a = some c ∧ c.im = -Real.pi := by
  have hq : Real.exp 1 - Real.exp (Real.exp 1) < 0 := by
    linarith [Real.add_one_le_exp (Real.exp 1)]
  have ha : arg ((Real.exp 1 - Real.exp (Real.exp 1) : ℝ) : ℂ) = Real.pi :=
    arg_eq_pi_iff.mpr ⟨by rw [ofReal_re]; exact hq, ofReal_im _⟩
  exact ⟨_, eval_eml eval_one eval_q (ofReal_ne_zero.mpr hq.ne),
    by rw [sub_im, log_im, ha]; simp [exp_im]⟩

theorem eval_invC (ht : eval t a = some u) (hu : u ≠ 0) :
    eval (invC t) a = some (1 / u) := by
  obtain ⟨c,hc,hi⟩ := shift_spec (a := a)
  have hn : c ≠ 0 := ne_zero_of_im_ne_zero (by rw [hi]; exact neg_ne_zero.mpr Real.pi_ne_zero)
  have hw : c - log u ≠ 0 := by
    apply ne_zero_of_im_ne_zero
    rw [sub_im,hi,log_im]
    linarith [neg_pi_lt_arg u]
  have h := eval_eml (eval_L hc hn) ht hu
  rw [exp_Lval hn] at h
  refine eval_congr (eval_E (eval_S_defined h hc hw)) ?_
  rw [exp_sub, exp_sub, exp_log hu, exp_log (exp_ne_zero _)]
  field_simp [exp_ne_zero]

theorem eval_expMinus (ht : eval t a = some u) :
    eval (invC (E t)) a = some (exp (-u)) := by
  rw [exp_neg, ← one_div]
  exact eval_invC (eval_E ht) (exp_ne_zero _)

lemma posLog (hs : eval s a = some (x : ℂ)) (hx : 0 < x) (h1 : x ≠ 1) :
    eval (L s) a = some (Real.log x) ∧ (Real.log x : ℂ) ≠ 0 :=
  ⟨eval_L_pos hs hx, ofReal_ne_zero.mpr (Real.log_ne_zero.mpr ⟨hx.ne',h1,by linarith⟩)⟩

lemma expQuotient (hs : eval s a = some u) (ht : eval t a = some v)
    (hu : u ≠ 0) (hv : v ≠ 0) :
    eval (E (eml (L s) t)) a = some (exp u / v) := by
  refine eval_congr (eval_E (eval_eml (eval_L hs hu) ht hv)) ?_
  rw [exp_Lval hu, exp_sub, exp_log hv]

theorem eval_logBase (hs : eval s a = some (x : ℂ)) (ht : eval t a = some (y : ℂ))
    (hx : 0 < x) (h1 : x ≠ 1) (hy : 0 < y) :
    eval (logBase s t) a = some ((Real.log y / Real.log x : ℝ) : ℂ) := by
  obtain ⟨hd,hne⟩ := posLog hs hx h1
  have hA := eval_eml (eval_L ht (ofReal_ne_zero.mpr hy.ne')) hd hne
  rw [exp_Lval (ofReal_ne_zero.mpr hy.ne')] at hA
  have hB := eval_eml ht ht (ofReal_ne_zero.mpr hy.ne')
  rw [← ofReal_exp, ← ofReal_log hy.le, ← ofReal_sub] at hB
  have hb := gap hy
  obtain ⟨hL,hL0⟩ := posLog hB (by linarith) hb.ne'
  have hD := expQuotient hL hd hL0 hne
  rw [← ofReal_exp, Real.exp_log (by linarith : 0 < Real.exp y - Real.log y),
    ← ofReal_div] at hD
  refine eval_congr (eval_eml hA (eval_E hD) (exp_ne_zero _)) ?_
  rw [log_exp (by simp [Real.pi_pos]) (by simp [Real.pi_pos.le]), exp_sub, exp_log hne,
    ← ofReal_exp]
  push_cast
  ring

-- Short multiplication and division in the two-infinity semantics.
def prodX (s t : Term n) := E (eml one (E (eml (L (eml one s)) t)))
def divX (s t : Term n) := E (S (eml one t) (eml one s))
def negLog (t : Term n) := eml const_ninf t

lemma oneZero (hs : evalX s a = some (num 0)) :
    evalX (eml one s) a = some pinf := by
  rw [evalX_eml evalX_one hs]
  simp [EMLop]

lemma eval_prodX (hs : evalX s a = some (num u)) (ht : evalX t a = some (num v)) :
    evalX (prodX s t) a = some (num (u*v)) := by
  have finish (r : Term n) (h : evalX r a = some pinf) :
      evalX (E (eml one (E r))) a = some (num 0) := by
    apply evalX_E_ninf
    rw [evalX_eml evalX_one (evalX_E_pinf h)]
    rfl
  by_cases hu : u = 0
  · subst u
    rw [zero_mul]
    apply finish
    rw [evalX_eml (evalX_L_pinf (oneZero hs)) ht]
    rfl
  have h : evalX (eml one s) a = some (num (exp 1 - log u)) := by
    rw [evalX_eml evalX_one hs, EMLop_num hu]
  by_cases hv : v = 0
  · subst v
    rw [mul_zero]
    apply finish
    by_cases hz : exp 1 - log u = 0
    · rw [hz] at h
      rw [evalX_eml (evalX_L_zero h) ht]
      simp [EMLop]
    · rw [evalX_eml (evalX_L h hz) ht]
      simp [EMLop]
  have h1 := evalX_E (evalX_eml_L h ht hv)
  have h2 : evalX (eml one (E (eml (L (eml one s)) t))) a =
      some (num (exp 1 - log (exp (exp 1 - log u - log v)))) := by
    rw [evalX_eml evalX_one h1, EMLop_num (exp_ne_zero _)]
  refine evalX_congr (evalX_E h2) ?_
  congr 1
  rw [exp_sub, exp_log (exp_ne_zero _), exp_sub, exp_sub, exp_log hu, exp_log hv]
  field_simp [exp_ne_zero]

lemma eval_divX (hs : evalX s a = some (num u)) (ht : evalX t a = some (num v))
    (hv : v ≠ 0) : evalX (divX s t) a = some (num (u/v)) := by
  have h : evalX (eml one t) a = some (num (exp 1 - log v)) := by
    rw [evalX_eml evalX_one ht, EMLop_num hv]
  by_cases hu : u = 0
  · subst u
    rw [zero_div]
    apply evalX_E_ninf
    unfold S
    by_cases hz : exp 1 - log v = 0
    · rw [hz] at h
      rw [evalX_eml (evalX_L_zero h) (evalX_E_pinf (oneZero hs))]
      rfl
    · rw [evalX_eml (evalX_L h hz) (evalX_E_pinf (oneZero hs))]
      rfl
  have h' : evalX (eml one s) a = some (num (exp 1 - log u)) := by
    rw [evalX_eml evalX_one hs, EMLop_num hu]
  refine evalX_congr (evalX_E (evalX_eml_L h (evalX_E h') (exp_ne_zero _))) ?_
  congr 1
  rw [exp_sub, exp_log (exp_ne_zero _), exp_sub, exp_sub, exp_log hv, exp_log hu]
  field_simp [exp_ne_zero]

theorem eval_logBaseX (hs : eval s a = some (x : ℂ)) (ht : eval t a = some (y : ℂ))
    (hx : 0 < x) (h1 : x ≠ 1) (hy : 0 < y) :
    evalX (divX (L t) (L s)) a = some (num ((Real.log y / Real.log x : ℝ) : ℂ)) := by
  obtain ⟨hd,hne⟩ := posLog hs hx h1
  rw [ofReal_div]
  exact eval_divX (evalX_of_eval (eval_L_pos ht hy)) (evalX_of_eval hd) hne

theorem eval_logComplexX (hs : evalX s a = some (num u)) (ht : evalX t a = some (num v))
    (hu : u ≠ 0) (h1 : u ≠ 1) (hv : v ≠ 0) :
    evalX (divX (negLog t) (negLog s)) a = some (num (log v / log u)) := by
  have h : evalX (negLog s) a = some (num (-log u)) := by
    rw [negLog, evalX_eml evalX_const_ninf hs]
    simp [EMLop,hu]
  have h' : evalX (negLog t) a = some (num (-log v)) := by
    rw [negLog, evalX_eml evalX_const_ninf ht]
    simp [EMLop,hv]
  have hn : log u ≠ 0 := by
    intro he
    have := exp_log hu
    rw [he,exp_zero] at this
    exact h1 this.symm
  refine evalX_congr (eval_divX h' h (neg_ne_zero.mpr hn)) ?_
  congr 1
  ring

def shortNeg : Term n := negLog (E one)
def rot : Term n := L shortNeg
def turn : Term n := eml (eml one shift) (E (E (eml one shift)))
def rotated (s t : Term n) := S (prodX rot (S s t)) (prodX rot (S t t))
def mean (s t : Term n) := divX (rotated (prodX shortNeg s) t) turn

lemma eval_shortNeg : evalX (shortNeg : Term n) a = some (num (-1)) := by
  rw [shortNeg, negLog, evalX_eml evalX_const_ninf (evalX_E evalX_one)]
  simp [EMLop, exp_ne_zero, log_exp (by simp [Real.pi_pos] : -Real.pi < (1:ℂ).im)
    (by simp [Real.pi_pos.le])]

lemma eval_rot : evalX (rot : Term n) a = some (num (-(Real.pi * I))) := by
  refine evalX_congr (evalX_L eval_shortNeg (by norm_num)) ?_
  rw [Lval_of_negReal (by simp) (by simp), log_neg_one]
  congr 1
  ring

lemma expBounds :
    12 < Real.exp (Real.exp 1) ∧ Real.exp (Real.exp 1) < 27 := by
  have he := Real.exp_one_gt_d9
  have hf := Real.exp_one_lt_d9
  constructor
  · have h := Real.add_one_le_exp (Real.exp 1 - (1+1))
    rw [Real.exp_sub, Real.exp_add, le_div_iff₀ (by positivity)] at h
    have hh : 12 < (1.7:ℝ) * (2.7 * 2.7) := by norm_num
    apply lt_of_lt_of_le _ h
    exact hh.trans (by gcongr <;> linarith)
  · calc
      _ < Real.exp (1+1+1) := Real.exp_lt_exp.mpr (by linarith)
      _ < 3*3*3 := by rw [Real.exp_add,Real.exp_add]; gcongr <;> linarith
      _ = 27 := by norm_num

lemma shift_re {c : ℂ} (hc : eval (shift : Term n) a = some c) :
    0 < c.re ∧ c.re < 1 := by
  have he := Real.exp_one_gt_d9
  have hf := Real.exp_one_lt_d9
  have h := expBounds.1
  have hq : Real.exp 1 - Real.exp (Real.exp 1) < 0 := by linarith
  have hdef := eval_eml (eval_one (a := a)) eval_q (ofReal_ne_zero.mpr hq.ne)
  rw [shift, hdef, Option.some.injEq] at hc
  subst c
  rw [sub_re,log_re,norm_real,Real.norm_eq_abs,abs_of_neg hq,neg_sub]
  have hr : (exp 1).re = Real.exp 1 := by simp [exp_re]
  rw [hr]
  have hp : 0 < Real.exp (Real.exp 1) - Real.exp 1 := by linarith
  have hl := (Real.log_lt_iff_lt_exp hp).2 (by linarith :
    Real.exp (Real.exp 1) - Real.exp 1 < Real.exp (Real.exp 1))
  have hu : Real.exp 1 - 1 < Real.log (Real.exp (Real.exp 1) - Real.exp 1) := by
    rw [Real.lt_log_iff_exp_lt hp, Real.exp_sub, div_lt_iff₀ (Real.exp_pos _)]
    nlinarith
  constructor <;> linarith

lemma eval_turn : eval (turn : Term n) a = some (2 * Real.pi * I) := by
  obtain ⟨c,hc,hi⟩ := shift_spec (a := a)
  have hn : c ≠ 0 := ne_zero_of_im_ne_zero (by rw [hi]; exact neg_ne_zero.mpr Real.pi_ne_zero)
  have h := eval_E (eval_eml eval_one hc hn)
  rw [exp_sub,exp_log hn] at h
  have him : (exp (exp 1) / c).im = Real.exp (Real.exp 1) * Real.pi / normSq c := by
    have he : exp (exp 1) = ((Real.exp (Real.exp 1) : ℝ) : ℂ) := by simp
    rw [he, div_im, hi, ofReal_im, ofReal_re]
    ring
  have hc' := shift_re hc
  have ha : normSq c < 12 := by
    rw [normSq_apply,hi]
    nlinarith [Real.pi_lt_d2,Real.pi_pos]
  have hb : 9 < normSq c := by
    rw [normSq_apply,hi]
    nlinarith [Real.pi_gt_three, sq_nonneg c.re]
  have hp : 0 < normSq c := by linarith
  have hl : Real.pi < (exp (exp 1) / c).im := by
    rw [him, lt_div_iff₀ hp, mul_comm Real.pi]
    exact mul_lt_mul_of_pos_right (ha.trans expBounds.1) Real.pi_pos
  have hu : (exp (exp 1) / c).im < 3 * Real.pi := by
    rw [him, div_lt_iff₀ hp]
    nlinarith [mul_lt_mul_of_pos_right expBounds.2 Real.pi_pos,
      mul_lt_mul_of_pos_right hb Real.pi_pos]
  have h2 := eval_eml (eval_eml eval_one hc hn) (eval_E h) (exp_ne_zero _)
  rw [exp_sub,exp_log hn] at h2
  refine eval_congr h2 ?_
  rw [log_exp_shift _ 1 (by push_cast; linarith) (by push_cast; linarith)]
  push_cast
  ring

lemma eval_rotated (hs : evalX s a = some (num u)) (ht : evalX t a = some (num v)) :
    evalX (rotated s t) a = some (num (-(Real.pi * I) * (u-v))) := by
  have h := evalX_S (eval_prodX eval_rot (evalX_S hs ht)) (eval_prodX eval_rot (evalX_S_self ht))
  have h0 : (-(Real.pi * I) * (2 * Real.pi * I * unw v) : ℂ).im = 0 := by
    simp [mul_im,mul_re]
  rw [unw_of_im_eq_zero h0] at h
  refine evalX_congr h ?_
  congr 1
  push_cast
  ring

theorem eval_mean (hs : evalX s a = some (num u)) (ht : evalX t a = some (num v)) :
    evalX (mean s t) a = some (num ((u+v)/2)) := by
  have hn : (2 * Real.pi * I : ℂ) ≠ 0 := by
    exact mul_ne_zero (mul_ne_zero two_ne_zero (ofReal_ne_zero.mpr Real.pi_ne_zero)) I_ne_zero
  refine evalX_congr (eval_divX (eval_rotated (eval_prodX eval_shortNeg hs) ht)
    (evalX_of_eval eval_turn) hn) ?_
  congr 1
  rw [div_eq_div_iff hn two_ne_zero]
  ring

end TableChecks
