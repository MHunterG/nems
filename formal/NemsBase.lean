import NemsZero

/- Strict complex change of base, including w=1. The only leaves are
   1, x (base z) and y (argument w). No extended values occur. -/
namespace Nems.Base
open Complex EML Term TableChecks Nems.Zero
variable {ρ : Fin 2 → ℂ} {s t : T} {a b : ℂ}

def negTwo : T := F1b (L (F1b (L (F1b one one)) one)) const_e
def guard (t : T) := eml (L negPi) t
def ratioC (s t : T) := E (S (guard t) (guard s))
def halfArg (t : T) := S (eml one two) (eml one t)
def rayArg (t : T) := F1b (halfArg (guard t)) (divX (guard (invC t)) negTwo)
def ray (t : T) := E (rayArg t)
def realRayArg := rayArg (prodX negOne y)
def circle := ray (prodX negPi (guard y))
def joint := F1b realRayArg (S one circle)
def signTerm := ray joint
def delta := F1b (halfArg one) (divX signTerm two)
def halfBase := divX logTerm two
def quarter := divX halfBase two
def adjust := F1b (halfArg halfBase) (prodX signTerm quarter)
def offsetC := F1b (S (eml one negTwo) (eml one negPi)) adjust
def numerator := F1b (S (eml one negTwo) (eml one (guard y))) offsetC
def result := F1b (S (guard halfBase) (guard numerator)) delta

lemma takeS (hs : eval (E s) ρ = some a) (ht : eval t ρ = some b)
    (lo : -Real.pi < b.im) (hi : b.im ≤ Real.pi) :
    eval (F1b s t) ρ = some (a-b) := by
  rw [F1b,raw hs (eval_E ht) (exp_ne_zero _),log_exp lo hi]

lemma cn : c ≠ 0 := ne_zero_of_im_ne_zero c_nz
lemma guard_ne (a : ℂ) : (c - log a).im ≠ 0 := by
  rw [sub_im,c,neg_im,mul_I_im,ofReal_re]
  linarith [neg_pi_lt_log_im a]

lemma guard_value (ht : eval t ρ = some a) (ha : a ≠ 0) :
    eval (guard t) ρ = some (c-log a) := by
  have hc : eval negPi ρ = some c := evalNegPi
  rw [guard,eval_eml (eval_L hc cn) ht ha,exp_Lval cn]

lemma ratio_ok (hs : eval s ρ = some a) (ht : eval t ρ = some b)
    (ha : a ≠ 0) (hb : b ≠ 0) : eval (ratioC s t) ρ = some (a/b) := by
  have H := eval_S_defined (guard_value ht hb) (guard_value hs ha)
    (ne_zero_of_im_ne_zero (guard_ne b))
  refine eval_congr (eval_E H) ?_
  rw [exp_sub,exp_log (exp_ne_zero _),exp_sub,exp_sub,exp_log ha,exp_log hb]
  field_simp [exp_ne_zero]

lemma eval_negTwo : eval negTwo ρ = some (-2) := by
  have H := strictVal_eval ρ
  have hp : 0 < Real.exp 1 - 1 := by linarith [Real.exp_one_gt_d9]
  have h := val_F1b H (val_L H (val_F1b H H.one H.one) hp) H.one
  rw [Real.exp_log hp] at h
  have hq : 0 < Real.exp 1 - 1 - 1 := by linarith [Real.exp_one_gt_d9]
  have h' : ValC ρ negTwo (-2) := by
    refine val_congr (val_F1b H (val_L H h hq) (val_const_e H)) ?_
    rw [Real.exp_log hq]
    ring
  simpa [ValC] using h'

lemma divNegTwo (ht : eval t ρ = some a) (ha : a ≠ 0) :
    eval (divX t negTwo) ρ = some (a / -2) := by
  apply divC ht eval_negTwo ha (by norm_num)
  apply ne_zero_of_im_ne_zero
  have h : arg (-2:ℂ) = Real.pi := arg_eq_pi_iff.mpr (by norm_num)
  simp [sub_im,exp_im,log_im,h,Real.pi_ne_zero]

lemma signedMul (hs : eval s ρ = some a) (ht : eval t ρ = some b)
    (ha : a = 1 ∨ a = -1) (hb : b ≠ 0) :
    eval (prodX s t) ρ = some (a*b) := by
  have hn : a ≠ 0 := by rcases ha with h|h <;> rw [h] <;> norm_num
  have hp : exp 1 - log a ≠ 0 := by
    rcases ha with h|h
    · simp [h,exp_ne_zero]
    · apply ne_zero_of_im_ne_zero
      simp [h,log_neg_one,exp_im,Real.pi_ne_zero]
  have H := expQuotient (eval_eml eval_one hs hn) ht hp hb
  refine eval_congr (eval_E (eval_eml eval_one H (div_ne_zero (exp_ne_zero _) hb))) ?_
  rw [exp_sub,exp_log (div_ne_zero (exp_ne_zero _) hb),exp_sub,exp_log hn]
  field_simp [exp_ne_zero]

noncomputable def onCut (a : ℂ) : ℂ := if a.arg = Real.pi then 1 else -1

lemma ray_ok (ht : eval t ρ = some a) (ha : a ≠ 0) :
    eval (ray t) ρ = some (onCut a) := by
  have h := divTwo (guard_value ht ha) (ne_zero_of_im_ne_zero (guard_ne _))
  have hi := eval_invC ht ha
  rw [one_div] at hi
  have k := divNegTwo (guard_value hi (inv_ne_zero ha))
    (ne_zero_of_im_ne_zero (guard_ne _))
  change eval (E (halfArg (guard t))) ρ = _ at h
  refine eval_congr (unwrapped h k) ?_
  unfold onCut
  split_ifs with hc
  · have hs : log a + log a⁻¹ = 2*Real.pi*I := by
      rw [log_inv_eq_ite,ite_eq_left hc]
      apply Complex.ext <;> simp [log_im,hc]
      ring
    rw [show (c - log a)/2 - (c - log a⁻¹)/ (-2) = -(2*Real.pi*I) by
          unfold c; linear_combination -hs/2,exp_neg,exp_two_pi_mul_I,inv_one]
  · rw [Complex.log_inv a hc]
    rw [show (c-log a)/2 - (c - -log a)/ (-2) = -(Real.pi*I) by unfold c; ring,
        exp_neg,exp_pi_mul_I]
    norm_num

lemma intersection (a : ℂ) (ha : a ≠ 0) :
    ((-a).arg = Real.pi ∧ (c * (c-log a)).arg = Real.pi) ↔ a=1 := by
  constructor
  · rintro ⟨hr,hs⟩
    obtain ⟨hn,hz⟩ := arg_eq_pi_iff.mp hr
    rw [neg_re] at hn
    rw [neg_im] at hz
    have hc := (arg_eq_pi_iff.mp hs).2
    have hzero : (log a).re = 0 := by
      have h : (c * (c-log a)).im = Real.pi * (log a).re := by
        simp [c,mul_im,mul_re]
      rw [h] at hc
      exact (mul_eq_zero.mp hc).resolve_left Real.pi_ne_zero
    have him : (log a).im = 0 := by
      rw [log_im]
      exact arg_eq_zero_iff.mpr ⟨by linarith, by linarith⟩
    have hl := exp_log ha
    rw [show log a = 0 by exact Complex.ext hzero him,exp_zero] at hl
    exact hl.symm
  · rintro rfl
    constructor
    · exact arg_eq_pi_iff.mpr (by simp)
    · apply arg_eq_pi_iff.mpr
      simp [c,mul_re,mul_im]

lemma joint_sign {p q : ℂ} (h : eval (E s) ρ = some (onCut p))
    (k : eval t ρ = some (onCut q)) :
    eval (ray (F1b s (S one t))) ρ =
      some (if p.arg = Real.pi ∧ q.arg = Real.pi then (-1:ℂ) else 1) := by
  have pi0 : (onCut q).im = 0 := by unfold onCut; split_ifs <;> simp
  have v := eval_S eval_one k one_ne_zero (by rw [pi0]; exact neg_lt_zero.mpr Real.pi_pos)
    (by rw [pi0]; exact Real.pi_pos.le)
  have he : (1-onCut q).im = 0 := by simp [pi0]
  have hv := takeS h v (by rw [he]; exact neg_lt_zero.mpr Real.pi_pos)
    (by rw [he]; exact Real.pi_pos.le)
  have hn : onCut p - (1-onCut q) ≠ 0 := by unfold onCut; split_ifs <;> norm_num
  refine eval_congr (ray_ok hv hn) ?_
  by_cases hp : p.arg = Real.pi <;> by_cases hq : q.arg = Real.pi <;>
    simp only [onCut,hp,hq] <;> norm_num [arg_eq_pi_iff,Ne.symm Real.pi_ne_zero]

lemma sign_spec (hw : ρ 1 ≠ 0) :
    eval signTerm ρ = some (if ρ 1 = 1 then (-1:ℂ) else 1) := by
  have h := signedMul evalNegOne (eval_var (a := ρ) 1) (Or.inr rfl) hw
  rw [neg_one_mul] at h
  have k := mulC (show eval negPi ρ = some c from evalNegPi)
    (guard_value (eval_var 1) hw) c_nz (ne_zero_of_im_ne_zero (guard_ne _))
  have H := joint_sign (s := realRayArg) (ray_ok h (neg_ne_zero.mpr hw))
    (ray_ok k (mul_ne_zero cn (ne_zero_of_im_ne_zero (guard_ne _))))
  simp only [intersection _ hw] at H
  exact H

lemma half_im (z : ℂ) : (z/2).im = z.im/2 := by simp

lemma log_nz (ha : a ≠ 0) (h1 : a ≠ 1) : log a ≠ 0 := by
  intro hl
  have H := exp_log ha
  rw [hl,exp_zero] at H
  exact h1 H.symm

lemma delta_value (hw : ρ 1 ≠ 0) :
    eval delta ρ = some ((if ρ 1 = 1 then 1 else 0 : ℝ) : ℂ) := by
  have H := sign_spec hw
  have hn : (if ρ 1 = 1 then (-1:ℂ) else 1) ≠ 0 := by split_ifs <;> norm_num
  have hh : eval (E (halfArg one)) ρ = some (1/2) := divTwo eval_one one_ne_zero
  have hd := divTwo H hn
  have hr : eval (divX signTerm two) ρ =
      some (((if ρ 1 = 1 then -1 else 1)/2 : ℝ) : ℂ) := by
    refine eval_congr hd ?_
    split_ifs <;> norm_num
  refine eval_congr (rawReal hh hr) ?_
  split_ifs <;> norm_num

noncomputable def piece (z w : ℂ) : ℂ := if w = 1 then log z/2 else 0

lemma piece_im (z w : ℂ) : -Real.pi/2 < (piece z w).im ∧ (piece z w).im ≤ Real.pi/2 := by
  unfold piece
  split_ifs
  · rw [half_im]
    constructor <;> linarith [neg_pi_lt_log_im z, log_im_le_pi z]
  · simp only [zero_im]
    constructor <;> linarith [Real.pi_pos]

lemma adjust_value (hb : eval halfBase ρ = some (log (ρ 0)/2)) (hn : log (ρ 0) ≠ 0)
    (hw : ρ 1 ≠ 0) : eval adjust ρ = some (piece (ρ 0) (ρ 1)) := by
  have hq := divTwo hb (div_ne_zero hn two_ne_zero)
  have ss := sign_spec hw
  have hm := signedMul ss hq (by split_ifs <;> simp)
    (div_ne_zero (div_ne_zero hn two_ne_zero) two_ne_zero)
  have hi : -Real.pi < ((if ρ 1 = 1 then (-1:ℂ) else 1)*(log (ρ 0)/2/2)).im ∧
       ((if ρ 1 = 1 then (-1:ℂ) else 1)*(log (ρ 0)/2/2)).im ≤ Real.pi := by
    split_ifs <;> simp only [neg_one_mul,one_mul,neg_im,half_im] <;>
      constructor <;> linarith [neg_pi_lt_log_im (ρ 0),log_im_le_pi (ρ 0),Real.pi_pos]
  refine eval_congr (takeS (s := halfArg halfBase) hq hm
    hi.1 hi.2) ?_
  unfold piece
  split_ifs <;> ring

lemma numerator_value (hb : eval halfBase ρ = some (log (ρ 0)/2)) (hn : log (ρ 0) ≠ 0)
    (hw : ρ 1 ≠ 0) : eval numerator ρ = some (log (ρ 1)/2 + piece (ρ 0) (ρ 1)) := by
  obtain ⟨hl,hu⟩ := piece_im (ρ 0) (ρ 1)
  have k := divNegTwo (show eval negPi ρ = some c from evalNegPi) cn
  have hs := takeS (s := S (eml one negTwo) (eml one negPi)) k (adjust_value hb hn hw)
      (by linarith [Real.pi_pos]) (by linarith [Real.pi_pos])
  have hc : (c / (-2)).im = Real.pi/2 := by
    rw [div_neg, neg_im, half_im]
    simp [c]
    ring
  have hx := divNegTwo (guard_value (eval_var (a := ρ) 1) hw)
    (ne_zero_of_im_ne_zero (guard_ne _))
  refine eval_congr (takeS (s := S (eml one negTwo) (eml one (guard y))) hx hs ?_ ?_) ?_
  · rw [sub_im,hc]; linarith [Real.pi_pos]
  · rw [sub_im,hc]; linarith
  · ring

theorem changeBase3355 (hz : ρ 0 ≠ 0) (h1 : ρ 0 ≠ 1) (hw : ρ 1 ≠ 0) :
    eval result ρ = some (log (ρ 1)/log (ρ 0)) := by
  have hn := log_nz hz h1
  have hb := divTwo (log79 hz) hn
  have hu := numerator_value hb hn hw
  have hne : log (ρ 1)/2 + piece (ρ 0) (ρ 1) ≠ 0 := by
    unfold piece
    split_ifs with h
    · rw [h, log_one,zero_div,zero_add]
      exact div_ne_zero hn two_ne_zero
    · rw [add_zero]
      exact div_ne_zero (log_nz hw h) two_ne_zero
  have he := ratio_ok hu hb hne (div_ne_zero hn two_ne_zero)
  change eval (E (S (guard halfBase) (guard numerator))) ρ = _ at he
  refine eval_congr (rawReal he (delta_value hw)) ?_
  unfold piece
  split_ifs with h
  · rw [h,log_one,zero_div,zero_add,div_self (div_ne_zero hn two_ne_zero)]
    simp
  · push_cast
    field_simp
    ring

end Nems.Base
