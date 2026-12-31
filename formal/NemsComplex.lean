import NemsReal

namespace Nems
open EML Term XC Complex TableChecks
variable {ρ : Fin 2 → ℂ} {s t : T} {a b : ℂ}

def negOne : T := F1b (L (F1b one one)) const_e
def negPi : T := eml one (S q const_e)
def rot21 : T := eml one (negLog (E (E const_e)))
def logArg : T := eml (L negPi) x
def logTerm : T := eml (eml one (E (eml (L (eml one negOne)) logArg))) negOne
def root43Term : T := E (divX (L x) two)
def root63Term : T := E (negLog (E (divX (negLog x) two)))

lemma evalNegOne : eval negOne ρ = some (-1) := by
  have H := strictVal_eval ρ
  have hn := val_F1b H H.one H.one
  have hp : 0 < Real.exp 1 - 1 := by linarith [Real.exp_one_gt_d9]
  have h : ValC ρ negOne (-1) := by
    refine val_congr (val_F1b H (val_L H hn hp) (val_const_e H)) ?_
    rw [Real.exp_log hp]
    ring
  simpa [ValC] using h

lemma evalNegPi : eval negPi ρ = some (-(Real.pi * I)) := by
  have hq : Real.exp 1 - Real.exp (Real.exp 1) < 0 := by
    linarith [Real.add_one_le_exp (Real.exp 1)]
  have he := eval_S_real (eval_q (a := ρ)) eval_const_e (ofReal_ne_zero.mpr hq.ne)
  have he' : eval (S q const_e) ρ = eval (N (E const_e)) ρ := by
    rw [he, eval_N_real (eval_E_real eval_const_e)]
    push_cast
    ring_nf
  rw [← eval_const_minus_ipi (a := ρ),negPi, const_minus_ipi]
  rw [eval,he']; rfl

lemma evalNegLog (ha : evalX s ρ = some (num a)) (hn : a ≠ 0) :
    evalX (negLog s) ρ = some (num (-log a)) := by
  rw [negLog,evalX_eml evalX_const_ninf ha]
  simp [EMLop,hn]

lemma evalRot : evalX rot21 ρ = some (num (-(Real.pi * I))) := by
  have ht := evalX_of_eval (eval_E (eval_E_real (eval_const_e (a := ρ))))
  have h := evalNegLog ht (exp_ne_zero _)
  rw [log_exp (neg_pi_lt_ofReal_im _) (ofReal_im_le_pi _)] at h
  have h' := evalX_of_eval (eval_N_real (eval_E_real (eval_const_e (a := ρ))))
  rw [ofReal_neg] at h'
  rw [← evalX_of_eval (eval_const_minus_ipi (a := ρ)),rot21,const_minus_ipi,
    evalX_eml evalX_one h,evalX_eml evalX_one h']

theorem log79 (hz : ρ 0 ≠ 0) : eval logTerm ρ = some (log (ρ 0)) := by
  have hc : -(Real.pi * I : ℂ) ≠ 0 := ne_zero_of_im_ne_zero (by simp [Real.pi_ne_zero])
  have hu : -(Real.pi * I : ℂ) - log (ρ 0) ≠ 0 := by
    apply ne_zero_of_im_ne_zero
    rw [sub_im,neg_im,mul_I_im,ofReal_re]
    linarith [neg_pi_lt_log_im (ρ 0)]
  have h : eval logArg ρ = some (-(Real.pi * I) - log (ρ 0)) := by
    rw [logArg,x,eval_eml (eval_L evalNegPi hc) (eval_var 0) hz,exp_Lval hc]
  have hm := eval_eml (eval_one (a := ρ)) evalNegOne (by norm_num)
  have hp : exp 1 - log (-1) ≠ 0 := by
    apply ne_zero_of_im_ne_zero
    simp [log_neg_one, exp_im, Real.pi_ne_zero]
  have he := expQuotient hm h hp hu
  have hn := div_ne_zero (exp_ne_zero (exp 1 - log (-1))) hu
  refine eval_congr (eval_eml (eval_eml eval_one he hn) evalNegOne (by norm_num)) ?_
  rw [exp_sub,exp_log hn,exp_sub,exp_log (by norm_num : (-1:ℂ) ≠ 0),log_neg_one]
  field_simp [exp_ne_zero]
  ring

lemma twoC : evalX two ρ = some (num 2) := by
  have h : eval two ρ = some ((2:ℝ):ℂ) := R.two_ok (strictVal_eval ρ)
  push_cast at h
  exact evalX_of_eval h

theorem root43 (u : ℝ) (hp : 0 < u) (hx : ρ 0 = (u:ℂ)) :
    evalX root43Term ρ = some (num (Real.sqrt u)) := by
  have e : eval x ρ = some (u:ℂ) := by rw [x,eval_var,hx]
  refine evalX_congr (evalX_E (eval_divX (evalX_of_eval (eval_L_pos e hp)) twoC
    (by norm_num))) ?_
  rw [Real.sqrt_eq_rpow,Real.rpow_def_of_pos hp,ofReal_exp]
  push_cast
  ring_nf

theorem root63 : evalX root63Term ρ = some (num ((ρ 0) ^ (1 / 2 : ℂ))) := by
  by_cases hz : ρ 0 = 0
  · have hx : evalX x ρ = some (num 0) := by rw [x,evalX_var,hz]
    have hn : evalX (negLog x) ρ = some pinf := by
      rw [negLog,evalX_eml evalX_const_ninf hx]; simp [EMLop]
    have h1 : evalX (eml one two) ρ = some (num (exp 1 - log 2)) := by
      rw [evalX_eml evalX_one twoC,EMLop_num (by norm_num : (2:ℂ) ≠ 0)]
    have h2 : exp 1 - log 2 ≠ 0 := by
      have h : 0 < Real.exp 1 - Real.log 2 := by
        linarith [Real.exp_one_gt_d9, Real.log_le_sub_one_of_pos (show (0:ℝ)<2 by norm_num)]
      have hh := ofReal_ne_zero.mpr h.ne'
      rw [ofReal_sub,ofReal_exp,ofReal_log (by norm_num)] at hh
      push_cast at hh
      exact hh
    have hu : evalX (eml one (negLog x)) ρ = some ninf := by
      rw [evalX_eml evalX_one hn]; rfl
    have h3 : evalX (S (eml one two) (eml one (negLog x))) ρ = some pinf := by
      rw [S,evalX_eml (evalX_L h1 h2) (evalX_E_ninf hu)]; simp [EMLop]
    have h4 : evalX (negLog (E (divX (negLog x) two))) ρ = some ninf := by
      rw [negLog,divX,evalX_eml evalX_const_ninf (evalX_E_pinf (evalX_E_pinf h3))]; rfl
    rw [hz,Complex.zero_cpow (by norm_num : (1/2:ℂ) ≠ 0)]
    exact evalX_E_ninf h4
  · have hd := eval_divX (evalNegLog (evalX_var (a := ρ) 0) hz) twoC (by norm_num)
    have h := evalNegLog (evalX_E hd) (exp_ne_zero _)
    have hi : (-log (ρ 0) / 2).im = -(log (ρ 0)).im / 2 := by
      simp
    rw [log_exp (by rw [hi]; linarith [log_im_le_pi (ρ 0),Real.pi_pos])
      (by rw [hi]; linarith [neg_pi_lt_log_im (ρ 0),Real.pi_pos])] at h
    refine evalX_congr (evalX_E h) ?_
    rw [cpow_def_of_ne_zero hz]
    ring_nf

end Nems
