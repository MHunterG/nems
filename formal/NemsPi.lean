import NemsZero

/- The two shifts combine before the last logarithm. In strict complex arithmetic
   all log inputs must be nonzero. The extended version shortens just two constants. -/
namespace Nems.Pi
open EML Term Complex XC TableChecks
variable {ρ : Fin 2 → ℂ} {s t : T} {a b : ℂ}

def gapB : T := eml const_e const_e
def ratioLog : T := S (L gapB) const_e
def ratioLogX : T := negLog (E (eml one gapB))
def shift (r : T) : T := eml one (eml r const_e)
def angle (r : T) : T := halfLog (shift r)
def core (r c : T) := eml (angle r) c
def lnTerm (r c : T) := F1b one (core r c)
def piTerm (r c : T) := E (lnTerm r c)
def minusTerm (r c : T) := E (F1b (angle r) (eml one c))

noncomputable section
private abbrev e := Real.exp 1
private abbrev h : ℂ := 2 * ↑e - Real.pi * I
private abbrev c : ℂ := -(Real.pi * I)
private lemma c_ne : c ≠ 0 := neg_ne_zero.mpr (mul_ne_zero
  (ofReal_ne_zero.mpr Real.pi_ne_zero) I_ne_zero)
private lemma gapGt : 1 < Real.exp e - 1 := by linarith [TableChecks.expBounds.1]

private lemma gapVal : eval gapB ρ = some (↑(Real.exp e - 1) : ℂ) := by
  have H := strictVal_eval ρ
  exact val_F1b H (val_const_e H) H.one

private lemma ratioVal :
    eval ratioLog ρ = some ((↑(Real.log (Real.exp e - 1) - e)) : ℂ) := by
  have H := strictVal_eval ρ
  have hv : ValC ρ gapB (Real.exp e - 1) := gapVal
  have hl := val_L H hv (lt_trans zero_lt_one gapGt)
  exact val_congr (val_F1b H (val_L H hl (Real.log_pos gapGt)) (val_const_e H))
    (by rw [Real.exp_log (Real.log_pos gapGt)])

private lemma ratioXVal : evalX ratioLogX ρ = evalX ratioLog ρ := by
  have H := strictVal_eval ρ
  have hv : ValC ρ gapB (Real.exp e - 1) := gapVal
  have ht := H.eml H.one hv (lt_trans zero_lt_one gapGt)
  have he := evalX_of_eval (eval_E (show eval (eml one gapB) ρ = some
    ((↑(e - Real.log (Real.exp e - 1))) : ℂ) from ht))
  rw [evalX_of_eval ratioVal]
  refine evalX_congr (evalNegLog he (exp_ne_zero _)) ?_
  rw [log_exp (neg_pi_lt_ofReal_im _) (ofReal_im_le_pi _)]
  simp [neg_sub]

private lemma shiftVal : eval (shift ratioLog) ρ = some h := by
  have H := strictVal_eval ρ
  have hv : ValC ρ ratioLog (Real.log (Real.exp e - 1) - e) := ratioVal
  have hn : ValC ρ (eml ratioLog const_e) (-Real.exp (-e)) := by
    refine val_congr (val_F1b H hv H.one) ?_
    rw [Real.exp_sub, Real.exp_log (lt_trans zero_lt_one gapGt), Real.exp_neg]
    field_simp [Real.exp_ne_zero]
    ring
  have hv' : eval (eml ratioLog const_e) ρ =
      some ((Real.exp (-e) : ℂ) * (-1)) := eval_congr hn (by simp)
  refine eval_congr (eval_eml eval_one hv' (mul_ne_zero
    (ofReal_ne_zero.mpr (Real.exp_ne_zero _)) (by norm_num))) ?_
  rw [log_ofReal_mul (Real.exp_pos _) (by norm_num : (-1:ℂ) ≠ 0),
    Real.log_exp,log_neg_one]
  unfold h e
  push_cast
  ring

private lemma halfVal : eval (E (angle ratioLog)) ρ = some (h/2) := by
  have h0 : h ≠ 0 := ne_zero_of_im_ne_zero (by simp [h, exp_im, Real.pi_ne_zero])
  exact Zero.divTwo shiftVal h0

private lemma coreVal :
    eval (core ratioLog negPi) ρ = some ((↑(e - Real.log Real.pi)) : ℂ) := by
  refine eval_congr (Zero.raw halfVal evalNegPi c_ne) ?_
  rw [← mul_neg,log_ofReal_mul Real.pi_pos (neg_ne_zero.mpr I_ne_zero),log_neg_I]
  unfold h
  push_cast
  ring

theorem logPi91 : eval (lnTerm ratioLog negPi) ρ = some (↑(Real.log Real.pi) : ℂ) := by
  refine eval_congr (Zero.rawReal (eval_E (eval_one (a:=ρ))) coreVal) ?_
  unfold e
  push_cast
  ring

theorem pi93 : eval (piTerm ratioLog negPi) ρ = some (Real.pi : ℂ) := by
  refine eval_congr (eval_E_real logPi91) ?_
  rw [Real.exp_log Real.pi_pos]

theorem expPi95 : eval (E (piTerm ratioLog negPi)) ρ = some (↑(Real.exp Real.pi) : ℂ) :=
  eval_E_real pi93

theorem minusPi93 : eval (minusTerm ratioLog negPi) ρ = some (-(Real.pi : ℂ)) := by
  have ht := eval_eml (eval_one (a:=ρ)) evalNegPi c_ne
  refine eval_congr (Zero.unwrapped halfVal ht) ?_
  have eq : h/2 - (exp 1 - log c) = log (-I) + log c := by
    rw [log_neg_I]
    unfold h e
    push_cast
    ring
  change exp (h/2 - (exp 1 - log c)) = _
  rw [eq,exp_add,exp_log (neg_ne_zero.mpr I_ne_zero),exp_log c_ne]
  unfold c
  rw [neg_mul_neg,← mul_assoc,mul_comm I, mul_assoc,I_mul_I,mul_neg_one]

private lemma replaceNode {a b c d : T}
    (l : evalX a ρ = evalX b ρ) (r : evalX c ρ = evalX d ρ) :
    evalX (eml a c) ρ = evalX (eml b d) ρ := by rw [evalX,evalX,l,r]

private lemma sameAngle : evalX (angle ratioLogX) ρ = evalX (angle ratioLog) ρ := by
  unfold angle halfLog F1b E shift
  repeat' first | exact ratioXVal | rfl | apply replaceNode

private lemma sameC : evalX rot21 ρ = evalX negPi ρ := by
  rw [evalRot,evalX_of_eval evalNegPi]

theorem logPi87 : evalX (lnTerm ratioLogX rot21) ρ =
    some (num (Real.log Real.pi)) := by
  rw [← evalX_of_eval (logPi91 (ρ:=ρ))]
  exact replaceNode rfl (replaceNode (replaceNode sameAngle sameC) rfl)

theorem pi89 : evalX (piTerm ratioLogX rot21) ρ = some (num Real.pi) := by
  refine evalX_congr (evalX_E logPi87) ?_
  rw [← ofReal_exp,Real.exp_log Real.pi_pos]

theorem expPi91 : evalX (E (piTerm ratioLogX rot21)) ρ =
    some (num (Real.exp Real.pi)) :=
  evalX_congr (evalX_E pi89) (by rw [ofReal_exp])

theorem minusPi89 : evalX (minusTerm ratioLogX rot21) ρ = some (num (-(Real.pi : ℂ))) := by
  rw [← evalX_of_eval (minusPi93 (ρ:=ρ))]
  exact replaceNode (replaceNode sameAngle (replaceNode (replaceNode rfl sameC) rfl)) rfl

end
end Nems.Pi
