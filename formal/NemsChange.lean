import NemsCut

/- Detect w = 1 with two cut tests. On the unit circle c*(c-Log w)
   is negative real. Off it the imaginary part is nonzero. Multiplication
   by the sign of the first test keeps just the point w=1 on the cut. -/
namespace Nems.Change
open Complex EML Term TableChecks Nems.Zero Nems.Base Nems.Cut
variable {ρ : Fin 2 → ℂ} {s t : T} {a b : ℂ}

def testCut (s t : T) := eml (L (guard s)) t
def first := testCut (prodX negOne y) (E (guard y))
-- The detector depends only on the sign. Subtracting e rather than the
-- 19-node 2 saves 16 nodes at each of the four occurrences.
def firstSign := F1b (S (eml one negPi) (eml one first)) const_e
def jointTree := prodX firstSign (prodX negPi (guard y))
def detector := testCut jointTree (invC jointTree)
def signTree := S two (divX detector negPi)
def halfZ := divX Shift.logTree two
def addend := F1b (halfArg Shift.logTree) (prodX signTree halfZ)
def top := Shift.undo (S (Shift.guard y) addend)
def result := F1b (S (Shift.guard Shift.logTree) (Shift.guard top)) (decode detector)

noncomputable section
def bit (a : ℂ) : ℝ := if a.arg = Real.pi then 1 else 0
def weight (a : ℂ) : ℝ := if (-a).arg = Real.pi then 3 - Real.exp 1 else 1 - Real.exp 1
def jointValue (a : ℂ) := (weight a : ℂ) * (c * (c-log a))

lemma cutValue (hs : eval s ρ = some a) (ht : eval t ρ = some a⁻¹) (ha : a ≠ 0) :
    eval (testCut s t) ρ = some (signal (bit a)) := by
  have hn := ne_zero_of_im_ne_zero (guard_ne a)
  refine eval_congr (eval_eml (eval_L (guard_value hs ha) hn) ht (inv_ne_zero ha)) ?_
  rw [exp_Lval hn]
  unfold bit
  split_ifs with hc
  · have hh : log a + log a⁻¹ = 2*Real.pi*I := by
      rw [log_inv_eq_ite,ite_eq_left hc]
      apply Complex.ext <;> simp [log_im,hc]
      ring
    simp only [signal,ofReal_one,mul_one,← sub_add_eq_sub_sub,hh]
  · simp [signal,Complex.log_inv a hc]

lemma scaledSign (hs : eval s ρ = some (signal (bit a))) :
    eval (divX s negPi) ρ = some (onCut a + 2) := by
  have hb : bit a = 0 ∨ bit a = 1 := by unfold bit; split_ifs <;> simp
  refine eval_congr (divC hs (show eval negPi ρ = some c from evalNegPi)
    (signal_ne hb) cn (safeArg c_nz)) ?_
  apply (div_eq_iff cn).mpr
  unfold signal bit onCut c
  split_ifs <;> push_cast <;> ring

lemma firstValue (hw : ρ 1 ≠ 0) : eval firstSign ρ = some (weight (ρ 1) : ℂ) := by
  have hm := signedMul evalNegOne (eval_var (a := ρ) 1) (Or.inr rfl) hw
  rw [neg_one_mul] at hm
  have ht : eval (E (guard y)) ρ = some (-(ρ 1))⁻¹ := by
    refine eval_congr (eval_E (guard_value (eval_var 1) hw)) ?_
    rw [exp_sub,c,exp_neg,exp_pi_mul_I,exp_log hw]
    simp [div_eq_mul_inv]
  have h := scaledSign (cutValue hm ht (neg_ne_zero.mpr hw))
  change eval (E (S (eml one negPi) (eml one first))) ρ = _ at h
  refine eval_congr (rawReal h eval_const_e) ?_
  unfold weight onCut
  split_ifs <;> push_cast <;> ring

lemma notOnCut (a : ℂ) : (- (c * (c - log a))).arg ≠ Real.pi := by
  intro eq
  have hn := (arg_eq_pi_iff.mp eq).1
  have hneg : (c - log a).im < 0 := by
    rw [sub_im,c,neg_im,mul_I_im,ofReal_re]
    linarith [neg_pi_lt_log_im a]
  have hh : (c * (c-log a)).re = Real.pi * (c-log a).im := by
    rw [mul_re, show c.re = 0 by simp [c], show c.im = -Real.pi by simp [c]]
    ring
  rw [neg_re,hh] at hn
  exact (neg_pos.mpr (mul_neg_of_pos_of_neg Real.pi_pos hneg)).not_gt hn

lemma jointCut (ha : a ≠ 0) : (jointValue a).arg = Real.pi ↔ a = 1 := by
  rw [← intersection a ha]
  unfold jointValue weight
  split_ifs with h
  · rw [arg_real_mul _ (by linarith [Real.exp_one_lt_d9] : 0 < 3 - Real.exp 1)]
    simp [h]
  · have eq : ((1 - Real.exp 1 : ℝ) : ℂ) * (c * (c - log a)) =
        ((Real.exp 1 - 1 : ℝ) : ℂ) * (-(c * (c - log a))) := by push_cast; ring
    rw [eq,arg_real_mul _ (by linarith [Real.exp_one_gt_d9] : 0 < Real.exp 1 - 1)]
    simp [h,notOnCut]

lemma detectorValue (hw : ρ 1 ≠ 0) :
    eval detector ρ = some (signal (bit (jointValue (ρ 1)))) := by
  have hn := ne_zero_of_im_ne_zero (guard_ne (ρ 1))
  have hi := mulC (show eval negPi ρ = some c from evalNegPi)
    (guard_value (eval_var 1) hw) c_nz hn
  have hp : (weight (ρ 1) : ℂ) ≠ 0 := by
    apply ofReal_ne_zero.mpr
    unfold weight
    split_ifs <;> linarith [Real.exp_one_lt_d9, Real.exp_one_gt_d9]
  have safe : exp 1 - log (weight (ρ 1) : ℂ) ≠ 0 := by
    intro he
    have hu := exp_log hp
    rw [← sub_eq_zero.mp he] at hu
    have hr := congrArg Complex.re hu
    rw [← ofReal_one,← ofReal_exp,← ofReal_exp,ofReal_re,ofReal_re] at hr
    unfold weight at hr
    split_ifs at hr <;> linarith [expBounds.1,Real.exp_one_gt_d9]
  have h : eval jointTree ρ = some (jointValue (ρ 1)) := by
    have hh := expQuotient (eval_eml eval_one (firstValue hw) hp) hi safe (mul_ne_zero cn hn)
    refine eval_congr (eval_E (eval_eml eval_one hh
      (div_ne_zero (exp_ne_zero _) (mul_ne_zero cn hn)))) ?_
    rw [exp_sub,exp_log (div_ne_zero (exp_ne_zero _) (mul_ne_zero cn hn)),exp_sub,exp_log hp]
    unfold jointValue
    field_simp [exp_ne_zero]
  have he : jointValue (ρ 1) ≠ 0 := mul_ne_zero hp (mul_ne_zero cn hn)
  have hh := eval_invC h he
  rw [one_div] at hh
  exact cutValue h hh he

lemma signValue (hw : ρ 1 ≠ 0) :
    eval signTree ρ = some (if ρ 1 = 1 then (-1:ℂ) else 1) := by
  have h := scaledSign (detectorValue hw)
  have hr : (onCut (jointValue (ρ 1)) + 2).im = 0 := by
    unfold onCut; split_ifs <;> simp
  refine eval_congr (eval_S strictTwo h two_ne_zero
    (by rw [hr]; exact neg_lt_zero.mpr Real.pi_pos) (by rw [hr]; exact Real.pi_pos.le)) ?_
  simp only [onCut, jointCut hw]
  split_ifs <;> ring

lemma deltaValue (hw : ρ 1 ≠ 0) :
    eval (decode detector) ρ = some ((if ρ 1 = 1 then 1 else 0 : ℝ) : ℂ) := by
  have h := decodeValue (detectorValue hw) (by unfold bit; split_ifs <;> simp)
  simpa only [bit,jointCut hw] using h

def correction (z w : ℂ) := if w = 1 then log z else 0

lemma linear (hb : eval halfZ ρ = some (log (ρ 0)/2)) (hn : log (ρ 0) ≠ 0)
    (hw : ρ 1 ≠ 0) : eval addend ρ = some (correction (ρ 0) (ρ 1)) := by
  have hm := signedMul (signValue hw) hb (by split_ifs <;> simp) (div_ne_zero hn two_ne_zero)
  have hi : -Real.pi < ((if ρ 1 = 1 then (-1:ℂ) else 1)*(log (ρ 0)/2)).im ∧
       ((if ρ 1 = 1 then (-1:ℂ) else 1)*(log (ρ 0)/2)).im ≤ Real.pi := by
    split_ifs <;> simp only [neg_one_mul,one_mul,neg_im,half_im] <;>
      constructor <;> linarith [neg_pi_lt_log_im (ρ 0),log_im_le_pi (ρ 0),Real.pi_pos]
  refine eval_congr (takeS (s := halfArg Shift.logTree) hb hm hi.1 hi.2) ?_
  unfold correction
  split_ifs <;> ring

lemma numeratorValue (hz : ρ 0 ≠ 0) (hn : log (ρ 0) ≠ 0) (hw : ρ 1 ≠ 0) :
    eval top ρ = some (if ρ 1 = 1 then log (ρ 0) else log (ρ 1)) := by
  have h := linear (divTwo (Shift.log67 hz) hn) hn hw
  have hi : -Real.pi < (correction (ρ 0) (ρ 1)).im ∧
      (correction (ρ 0) (ρ 1)).im ≤ Real.pi := by
    unfold correction
    split_ifs
    · exact ⟨neg_pi_lt_log_im _,log_im_le_pi _⟩
    · simp [Real.pi_pos,Real.pi_pos.le]
  have hs := eval_S (Shift.guarded (eval_var 1) hw) h (Shift.good _) hi.1 hi.2
  have eq : eval (S (Shift.guard y) addend) ρ =
      some (Shift.A-log (if ρ 1 = 1 then ρ 0 else ρ 1)) := by
    refine eval_congr hs ?_
    unfold correction
    split_ifs with he
    · rw [he,log_one]; ring
    · ring
  refine eval_congr (Shift.undoValue eq (Shift.good _)) ?_
  split_ifs <;> ring

theorem base1623 (hz : ρ 0 ≠ 0) (h1 : ρ 0 ≠ 1) (hw : ρ 1 ≠ 0) :
    eval result ρ = some (log (ρ 1)/log (ρ 0)) := by
  have hn := log_nz hz h1
  have hu := numeratorValue hz hn hw
  have he : (if ρ 1 = 1 then log (ρ 0) else log (ρ 1)) ≠ 0 := by
    split_ifs with h
    · exact hn
    · exact log_nz hw h
  have hd := Shift.quotientValue hu (Shift.log67 hz) he hn
  change eval (E (S (Shift.guard Shift.logTree) (Shift.guard top))) ρ = _ at hd
  refine eval_congr (rawReal hd (deltaValue hw)) ?_
  split_ifs with h
  · rw [h,log_one,zero_div,div_self hn]; simp
  · simp
end
end Nems.Change
