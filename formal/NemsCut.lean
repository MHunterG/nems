import NemsShift

/- An exact cut indicator in finite complex arithmetic. The intermediate
   c or 3c never vanishes, so its quotient is safe even off the cut. -/
namespace Nems.Cut
open Complex EML Term TableChecks Nems.Zero
variable {ρ : Fin 2 → ℂ} {s t : T} {a b : ℂ} {r : ℝ}

def halfMinusArg : T := eml one (F1b (eml one negOne) (E const_e))
def decode (s : T) := F1b halfMinusArg (divX s turn)
def freq : T := S (L shift) x
def pulse : T := S (eml freq negOne) (E freq)
def atZero := decode pulse
def positiveBase := Wadd1b x atZero
def closedRoot := F1b (Shift.rootArg positiveBase) atZero
def closedPower := F1b (Shift.powerArg positiveBase) atZero

noncomputable section
def signal (d : ℝ) : ℂ := c - (2 * Real.pi * I) * d

lemma signal_ne {d : ℝ} (hd : d=0 ∨ d=1) : signal d ≠ 0 := by
  rcases hd with rfl|rfl
  · simpa [signal] using Base.cn
  · rw [show signal 1 = 3*c by unfold signal c; push_cast; ring]
    exact mul_ne_zero (by norm_num) Base.cn

lemma halfMinus : eval (E halfMinusArg) ρ = some (-(1/2:ℂ)) := by
  have he := eval_eml (eval_one (a:=ρ)) evalNegOne (by norm_num)
  have he' : eval (E (eml one negOne)) ρ = some (-(exp (exp 1))) := by
    refine eval_congr (eval_E he) ?_
    rw [exp_sub,exp_log (by norm_num : (-1:ℂ) ≠ 0)]
    ring
  have ht := rawReal he' (eval_E_real eval_const_e)
  have ht' : eval (F1b (eml one negOne) (E const_e)) ρ =
      some (-2 * exp (exp 1)) := by
    refine eval_congr ht ?_
    push_cast
    ring
  have hn : (-2 : ℂ) * exp (exp 1) ≠ 0 := mul_ne_zero (by norm_num) (exp_ne_zero _)
  refine eval_congr (eval_E (eval_eml eval_one ht' hn)) ?_
  rw [exp_sub,exp_log hn]
  field_simp [exp_ne_zero]

lemma decodeValue (hs : eval s ρ = some (signal r)) (hd : r=0 ∨ r=1) :
    eval (decode s) ρ = some (r : ℂ) := by
  have hi : (2 * Real.pi * I : ℂ).im ≠ 0 := by simp [Real.pi_ne_zero]
  have h := divC hs eval_turn (signal_ne hd) (ne_zero_of_im_ne_zero hi) (safeArg hi)
  have eq : signal r / (2 * Real.pi * I) = ((-1/2-r : ℝ) : ℂ) := by
    apply (div_eq_iff (ne_zero_of_im_ne_zero hi)).mpr
    unfold signal c
    push_cast
    ring
  rw [eq] at h
  refine eval_congr (rawReal halfMinus h) ?_
  push_cast
  ring

lemma pulseValue (hr : 0 ≤ r) (hx : ρ 0 = (r:ℂ)) :
    eval pulse ρ = some (signal (indicator r)) := by
  let v : ℂ := Shift.A / (Real.exp r : ℂ)
  have hv : eval (E freq) ρ = some v := scale_ok Shift.shiftValue Shift.anz hx
  have hi : v.im = -Real.pi / Real.exp r := by
    unfold v
    rw [div_ofReal_im, Shift.aim]
  have hneg : v.im < 0 := by
    rw [hi]
    exact div_neg_of_neg_of_pos (neg_lt_zero.mpr Real.pi_pos) (Real.exp_pos r)
  have hn : v - log (-1) ≠ 0 := by
    apply ne_zero_of_im_ne_zero
    rw [sub_im,log_neg_one,mul_I_im,ofReal_re]
    linarith [Real.pi_pos]
  have ht := raw hv evalNegOne (by norm_num)
  refine eval_congr (raw (eval_E (eval_L ht hn)) (eval_E hv) (exp_ne_zero _)) ?_
  rw [exp_Lval hn,log_neg_one]
  rcases hr.eq_or_lt with he|hp
  · have hm : v.im = -Real.pi := by rw [hi,← he,Real.exp_zero,div_one]
    rw [log_exp_shift v (-1) (by rw [hm]; push_cast; linarith [Real.pi_pos])
      (by rw [hm]; push_cast; linarith [Real.pi_pos])]
    simp only [signal,c,indicator,ite_eq_left he.symm]
    push_cast
    ring
  · have lo : -Real.pi < v.im := by
      rw [hi,lt_div_iff₀ (Real.exp_pos _)]
      nlinarith [Real.pi_pos,Real.one_lt_exp_iff.mpr hp]
    rw [log_exp lo (le_trans hneg.le Real.pi_pos.le)]
    simp [signal,c,indicator,hp.ne']

lemma atZeroValue (hr : 0 ≤ r) (hx : ρ 0 = (r:ℂ)) :
    eval atZero ρ = some (indicator r : ℂ) :=
  decodeValue (pulseValue hr hx) (by unfold indicator; split_ifs <;> simp)

lemma positiveBaseValue (hr : 0 ≤ r) (hx : ρ 0 = (r:ℂ)) :
    eval positiveBase ρ = some ((r+indicator r : ℝ) : ℂ) := by
  have ht : ValC ρ x r := by rw [ValC,x,eval_var,hx]
  exact val_Wadd1b (strictVal_eval ρ) ht (atZeroValue hr hx)

theorem root441 (u : ℝ) (hu : 0 ≤ u) (hx : ρ 0 = (u:ℂ)) :
    eval closedRoot ρ = some (Real.sqrt u : ℂ) := by
  have f := Shift.rootValue (positiveBaseValue hu hx) (positive hu)
  refine eval_congr (rawReal f (atZeroValue hu hx)) ?_
  rcases hu.eq_or_lt with he|hp
  · simp [←he,indicator]
  · simp [indicator,hp.ne']

theorem power631 (u v : ℝ) (hx : ρ 0 = (u:ℂ)) (hy : ρ 1 = (v:ℂ))
    (h : 0 < u ∨ u = 0 ∧ 0 < v) :
    eval closedPower ρ = some ((u^v : ℝ):ℂ) := by
  have hu : 0 ≤ u := h.elim le_of_lt (fun z => z.1.ge)
  have f := Shift.powerValue (positiveBaseValue hu hx) (positive hu) hy
  refine eval_congr (rawReal f (atZeroValue hu hx)) ?_
  rcases h with hp|⟨he,hv⟩
  · simp [indicator,hp.ne']
  · simp [he,indicator,Real.zero_rpow hv.ne']
end
end Nems.Cut
