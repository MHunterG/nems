import NemsComplex
namespace Nems
open EML Term XC Complex TableChecks
variable {ρ : Fin 2 → ℂ} {s t : T} {a b : ℂ}

def fused (s t : T) : T :=
  match s with
  | eml r one => eml r (E t)
  | other => S other t

theorem fuseValue (hs : evalX s ρ = some (num a)) (ht : evalX t ρ = some (num b)) :
    evalX (fused s t) ρ = evalX (S s t) ρ := by
  match s with
  | one | var _ | eml _ (var _) | eml _ (eml _ _) => rfl
  | eml r one =>
    rw [S,evalX_eml_L hs (evalX_E ht) (exp_ne_zero _)]
    change evalX (eml r (E t)) ρ = _
    cases hr : evalX r ρ with
    | none => simp [evalX,hr] at hs
    | some z =>
      rw [evalX_eml hr (evalX_E ht)]
      rw [evalX_eml hr evalX_one] at hs
      cases z with
      | num v =>
        simp [EMLop] at hs
        simp [EMLop,exp_ne_zero,hs]
      | ninf =>
        simp [EMLop] at hs
        simp [EMLop,exp_ne_zero,← hs]
      | pinf => simp [EMLop] at hs

theorem fuseS (hs : evalX s ρ = some (num a)) (ht : evalX t ρ = some (num b)) :
    evalX (fused s t) ρ = some (num (a-b+2*Real.pi*I*unw b)) :=
  (fuseValue hs ht).trans (evalX_S hs ht)

def sq (s : T) := prodX s s
def oneMinusTerm := prodX shortNeg (fused x one)
def normTerm := fused (sq x) (negLog (E (sq y)))

theorem oneMinus41 : evalX oneMinusTerm ρ = some (num (1 - ρ 0)) := by
  have H := fuseS (evalX_var (a := ρ) 0) evalX_one
  rw [unw_of_im_eq_zero (by simp : (1:ℂ).im = 0)] at H
  refine evalX_congr (eval_prodX eval_shortNeg H) ?_
  push_cast
  ring_nf

theorem norm49 (u v : ℝ) (hx : ρ 0 = (u:ℂ)) (hy : ρ 1 = (v:ℂ)) :
    evalX normTerm ρ = some (num ((u^2 + v^2 : ℝ) : ℂ)) := by
  have h := evalX_var (a := ρ) 0
  have k := evalX_var (a := ρ) 1
  rw [hx] at h
  rw [hy] at k
  have n := evalNegLog (evalX_E (eval_prodX k k)) (exp_ne_zero _)
  rw [log_exp (by simp [Real.pi_pos]) (by simp [Real.pi_pos.le])] at n
  have f := fuseS (eval_prodX h h) n
  rw [unw_of_im_eq_zero (by simp : (-((v:ℂ)*v)).im = 0)] at f
  refine evalX_congr f ?_
  push_cast
  ring_nf

-- The two short constants use the same winding as TableChecks.turn.
def pivot : T := eml one shift
def ipi45 : T := eml pivot (negLog (E (E (E pivot))))

private lemma expUpper : Real.exp (Real.exp 1) < 18 := by
  have he := Real.exp_one_lt_d9
  have h := Real.add_one_le_exp (1+1+1-Real.exp 1)
  rw [Real.exp_sub, le_div_iff₀ (by positivity), Real.exp_add, Real.exp_add] at h
  by_contra! h'
  have hsmall : Real.exp 1 * Real.exp 1 * Real.exp 1 < 3*3*2.72 := by
    gcongr <;> linarith
  nlinarith [mul_le_mul_of_nonneg_right
    (show (1.27:ℝ) ≤ 1+1+1-Real.exp 1+1 by linarith) (Real.exp_pos (Real.exp 1)).le]

private lemma shiftSmall (hc : eval (shift : T) ρ = some a) : a.re < 1/3 := by
  have hq : Real.exp 1 - Real.exp (Real.exp 1) < 0 := by
    linarith [Real.add_one_le_exp (Real.exp 1)]
  have he := eval_eml (eval_one (a := ρ)) eval_q (ofReal_ne_zero.mpr hq.ne)
  rw [shift,he,Option.some.injEq] at hc
  subst a
  rw [sub_re,log_re,norm_real,Real.norm_eq_abs,abs_of_neg hq,neg_sub]
  have hr : (exp 1).re = Real.exp 1 := by simp [exp_re]
  rw [hr]
  have hp : 0 < Real.exp (Real.exp 1) - Real.exp 1 := by linarith
  have hh := Real.log_le_sub_one_of_pos
    (div_pos (Real.exp_pos (Real.exp 1)) hp)
  rw [Real.log_div (Real.exp_pos _).ne' hp.ne',Real.log_exp] at hh
  have he' : Real.exp (Real.exp 1) / (Real.exp (Real.exp 1) - Real.exp 1) < 4/3 := by
    rw [div_lt_iff₀ hp]
    linarith [TableChecks.expBounds.1,Real.exp_one_lt_d9]
  linarith

lemma turnBounds (hc : eval (shift : T) ρ = some a) (hi : a.im = -Real.pi) :
    let u := exp (exp 1) / a
    Real.pi < u.im ∧ u.im < 2*Real.pi ∧ u.re < 1 := by
  dsimp only
  have h₀ := shift_re hc
  have h₁ := shiftSmall hc
  have ha : normSq a < 12 := by
    rw [normSq_apply,hi]
    nlinarith [Real.pi_lt_d2,Real.pi_pos]
  have hb : 9 < normSq a := by
    rw [normSq_apply,hi]
    nlinarith [Real.pi_gt_three, sq_nonneg a.re]
  have hp : 0 < normSq a := by linarith
  have he : exp (exp 1) = ((Real.exp (Real.exp 1) : ℝ) : ℂ) := by simp
  rw [he,div_im,div_re,ofReal_im,ofReal_re,hi]
  simp only [zero_mul, zero_div, zero_sub, mul_neg, neg_div, neg_neg, neg_zero, add_zero]
  refine ⟨?_,?_,?_⟩
  · rw [lt_div_iff₀ hp]
    nlinarith [mul_lt_mul_of_pos_right (ha.trans expBounds.1) Real.pi_pos]
  · rw [div_lt_iff₀ hp]
    nlinarith [mul_lt_mul_of_pos_right (show Real.exp (Real.exp 1) < 2*normSq a by
      linarith [expUpper]) Real.pi_pos]
  · rw [div_lt_iff₀ hp]
    nlinarith [mul_lt_mul_of_pos_left h₁ (Real.exp_pos (Real.exp 1)),expUpper]

lemma evalIpi : evalX ipi45 ρ = some (num (Real.pi*I)) := by
  obtain ⟨c,hc,hi⟩ := shift_spec (a := ρ)
  have hn : c ≠ 0 := ne_zero_of_im_ne_zero (by rw [hi]; exact neg_ne_zero.mpr Real.pi_ne_zero)
  let u := exp (exp 1) / c
  obtain ⟨hl,hu,hr⟩ := turnBounds hc hi
  have he : evalX (E pivot) ρ = some (num u) := by
    have H := eval_E (eval_eml eval_one hc hn)
    rw [exp_sub,exp_log hn] at H
    exact evalX_of_eval H
  have hb : |(exp u).im| < Real.pi := by
    apply lt_of_le_of_lt (abs_im_le_norm _)
    rw [norm_exp]
    exact (Real.exp_lt_exp.mpr hr).trans (by linarith [Real.exp_one_lt_d9, Real.pi_gt_three])
  have H := evalNegLog (evalX_E (evalX_E he)) (exp_ne_zero _)
  rw [log_exp (abs_lt.mp hb).1 (abs_lt.mp hb).2.le] at H
  have heq : -exp u = exp (u-Real.pi*I) := by
    rw [exp_sub,exp_pi_mul_I]; ring
  have hlog : log (-exp u) = u-Real.pi*I := by
    rw [heq, log_exp]
    · simp only [sub_im,mul_I_im,ofReal_re]
      change -Real.pi < (exp (exp 1) / c).im - Real.pi
      linarith [Real.pi_pos]
    · simp only [sub_im,mul_I_im,ofReal_re]
      change (exp (exp 1) / c).im - Real.pi ≤ Real.pi
      linarith
  have t := evalX_of_eval (eval_eml (eval_one (a := ρ)) hc hn)
  unfold pivot at H
  rw [ipi45,pivot,evalX_eml t H,EMLop_num (neg_ne_zero.mpr (exp_ne_zero u)),hlog,
    exp_sub, exp_log hn]
  unfold u
  ring_nf

def spun (s t : T) :=
  fused (prodX rot21 (fused s t)) (prodX rot21 (fused t t))
def diffTerm := divX (spun x y) rot21
def sumOf (s t : T) := divX (spun (prodX shortNeg s) t) ipi45
def meanTerm := divX (spun (prodX shortNeg x) y) turn

lemma spin_ok (hs : evalX s ρ = some (num a)) (ht : evalX t ρ = some (num b)) :
    evalX (spun s t) ρ = some (num (-(Real.pi*I)*(a-b))) := by
  have H := fuseS (eval_prodX evalRot (fuseS hs ht)) (eval_prodX evalRot (fuseS ht ht))
  rw [sub_self,zero_add] at H
  have hi : (-(Real.pi * I) * (2 * Real.pi * I * unw b) : ℂ).im = 0 := by
    simp [mul_im,mul_re]
  rw [unw_of_im_eq_zero hi] at H
  refine evalX_congr H ?_
  push_cast
  ring_nf

theorem diff131 : evalX diffTerm ρ = some (num (ρ 0 - ρ 1)) := by
  have hn : -(Real.pi*I:ℂ) ≠ 0 := neg_ne_zero.mpr
    (mul_ne_zero (ofReal_ne_zero.mpr Real.pi_ne_zero) I_ne_zero)
  refine evalX_congr (eval_divX (spin_ok (evalX_var 0) (evalX_var 1)) evalRot hn) ?_
  rw [mul_div_cancel_left₀ _ hn]

theorem sum_ok (hs : evalX s ρ = some (num a)) (ht : evalX t ρ = some (num b)) :
    evalX (sumOf s t) ρ = some (num (a+b)) := by
  have hn : (Real.pi*I:ℂ) ≠ 0 := mul_ne_zero (ofReal_ne_zero.mpr Real.pi_ne_zero) I_ne_zero
  refine evalX_congr (eval_divX (spin_ok (eval_prodX eval_shortNeg hs) ht) evalIpi hn) ?_
  congr 1
  rw [div_eq_iff hn]
  ring

theorem sum177 : evalX (sumOf x y) ρ = some (num (ρ 0 + ρ 1)) :=
  sum_ok (evalX_var 0) (evalX_var 1)

theorem mean163 : evalX meanTerm ρ = some (num ((ρ 0 + ρ 1)/2)) := by
  have hn : (2 * Real.pi * I : ℂ) ≠ 0 :=
    mul_ne_zero (mul_ne_zero two_ne_zero (ofReal_ne_zero.mpr Real.pi_ne_zero)) I_ne_zero
  have H := spin_ok (eval_prodX eval_shortNeg (evalX_var (a := ρ) 0)) (evalX_var 1)
  refine evalX_congr (eval_divX H (evalX_of_eval eval_turn) hn) ?_
  congr 1
  rw [div_eq_div_iff hn two_ne_zero]
  ring

theorem squares233 : evalX (sumOf (sq x) (sq y)) ρ = some (num ((ρ 0)^2 + (ρ 1)^2)) := by
  simpa only [pow_two,Nems.sq,x,y] using (sum_ok (eval_prodX (evalX_var (a := ρ) 0) (evalX_var 0)) (eval_prodX (evalX_var 1) (evalX_var 1)))

/- Automatically proposed by the subtree search. Only the denominator's
   inner eml(1,iπ) is replaced. Its principal logarithm correction is exact. -/
def divisor45 : T := eml (L (eml one rot21)) shortNeg
def sumShort (s t : T) : T :=
  E (S divisor45 (eml one (spun (prodX shortNeg s) t)))

lemma divisor45_ok : evalX divisor45 ρ = evalX (eml one ipi45) ρ := by
  have hn : (Real.pi*I:ℂ) ≠ 0 := mul_ne_zero (ofReal_ne_zero.mpr Real.pi_ne_zero) I_ne_zero
  have h : evalX (eml one rot21) ρ = some (num (exp 1 - log (-(Real.pi*I)))) := by
    rw [evalX_eml evalX_one evalRot, EMLop_num (neg_ne_zero.mpr hn)]
  rw [divisor45,evalX_eml_L h eval_shortNeg (by norm_num),
      evalX_eml evalX_one evalIpi, EMLop_num hn, ← mul_neg,
      log_ofReal_mul Real.pi_pos (neg_ne_zero.mpr I_ne_zero),
      log_ofReal_mul Real.pi_pos I_ne_zero,log_neg_one,log_neg_I,log_I]
  ring_nf

lemma sumShort_ok (hs : evalX s ρ = some (num a)) (ht : evalX t ρ = some (num b)) :
    evalX (sumShort s t) ρ = some (num (a+b)) := by
  have eq : evalX (sumShort s t) ρ = evalX (sumOf s t) ρ := by
    unfold sumShort sumOf divX S L E
    simp only [evalX,divisor45_ok]
  exact eq.trans (sum_ok hs ht)

theorem sum175 : evalX (sumShort x y) ρ = some (num (ρ 0 + ρ 1)) :=
  sumShort_ok (evalX_var 0) (evalX_var 1)

theorem squares231 : evalX (sumShort (sq x) (sq y)) ρ = some (num ((ρ 0)^2 + (ρ 1)^2)) := by
  simpa only [pow_two,Nems.sq,x,y] using
    (sumShort_ok (eval_prodX (evalX_var (a := ρ) 0) (evalX_var 0))
      (eval_prodX (evalX_var 1) (evalX_var 1)))

end Nems
