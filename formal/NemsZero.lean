import NemsRotate

/- Zero extension with finite complex intermediates only.
   The discontinuity of L(exp(i*pi/exp x)) on the nonnegative axis
   gives a one-point indicator. -/
namespace Nems.Zero
open Complex EML Term TableChecks
variable {ρ : Fin 2 → ℂ} {s t : T} {a b : ℂ} {r : ℝ}

def ipi47 : T := eml pivot (S (eml one (E (E (E pivot)))) const_e)
def scale (s : T) := E (S (L s) x)
def signHalf := divX (L (E (scale ipi47))) (scale turn)
def flag := F1b (S (eml one two) (eml one one)) signHalf
def safe := Wadd1b x flag
def shifted := eml (L negPi) safe
def sqrtCore := F1b (S (eml one two) (eml one negPi)) (divX shifted two)
def mulArg (a b : T) := eml one (E (eml (L (eml one a)) b))
def powCore := F1b (mulArg shifted (S negPi y)) (prodX negPi (S shifted y))
def sqrtTermC := F1b sqrtCore flag
def powerTermC := F1b powCore flag

noncomputable def c : ℂ := -(Real.pi * I)

lemma raw (h : eval (E s) ρ = some a) (k : eval t ρ = some b) (hb : b ≠ 0) :
    eval (eml s t) ρ = some (a - log b) := by
  cases hs : eval s ρ with
  | none => rw [E, eval_eml_undef_left hs] at h; contradiction
  | some v =>
    rw [eval_E hs,Option.some.injEq] at h
    rw [eval_eml hs k hb,h]

lemma rawReal (h : eval (E s) ρ = some a) (k : eval t ρ = some (r:ℂ)) :
    eval (F1b s t) ρ = some (a-r) := by
  rw [F1b,raw h (eval_E k) (exp_ne_zero _),
    log_exp (neg_pi_lt_ofReal_im r) (ofReal_im_le_pi r)]

lemma unwrapped (h : eval (E s) ρ = some a) (k : eval t ρ = some b) :
    eval (E (F1b s t)) ρ = some (exp (a-b)) := by
  refine eval_congr (eval_E (raw h (eval_E k) (exp_ne_zero _))) ?_
  rw [exp_sub,exp_log (exp_ne_zero _),exp_sub]

lemma safeArg (hi : a.im ≠ 0) : exp 1 - log a ≠ 0 := by
  intro he
  have hn := ne_zero_of_im_ne_zero hi
  have ha := exp_log hn
  rw [← sub_eq_zero.mp he] at ha
  have h := congrArg Complex.im ha
  simp [exp_im] at h
  exact hi h.symm

lemma divC (hs : eval s ρ = some a) (ht : eval t ρ = some b)
    (ha : a ≠ 0) (hb : b ≠ 0) (hd : exp 1 - log b ≠ 0) :
    eval (divX s t) ρ = some (a/b) := by
  have h := eval_S_defined (eval_eml eval_one ht hb) (eval_eml eval_one hs ha) hd
  refine eval_congr (eval_E h) ?_
  rw [exp_sub,exp_log (exp_ne_zero _),exp_sub,exp_sub,exp_log ha,exp_log hb]
  field_simp [exp_ne_zero]

lemma mulC (hs : eval s ρ = some a) (ht : eval t ρ = some b)
    (ha : a.im ≠ 0) (hb : b ≠ 0) :
    eval (prodX s t) ρ = some (a*b) := by
  have h := expQuotient (eval_eml eval_one hs (ne_zero_of_im_ne_zero ha)) ht
    (safeArg ha) hb
  have hn := div_ne_zero (exp_ne_zero (exp 1 - log a)) hb
  refine eval_congr (eval_E (eval_eml eval_one h hn)) ?_
  rw [exp_sub,exp_log hn,exp_sub,exp_log (ne_zero_of_im_ne_zero ha)]
  field_simp [exp_ne_zero]

lemma strictTwo : eval two ρ = some 2 := by
  simpa [ValC] using R.two_ok (strictVal_eval ρ)

lemma divTwo (hs : eval s ρ = some a) (ha : a ≠ 0) :
    eval (divX s two) ρ = some (a/2) := by
  have ht : 0 < Real.exp 1 - Real.log 2 := by
    linarith [Real.exp_one_gt_d9, Real.log_le_sub_one_of_pos (show (0:ℝ)<2 by norm_num)]
  have he := ofReal_ne_zero.mpr ht.ne'
  rw [ofReal_sub,ofReal_exp,ofReal_log (by norm_num)] at he
  push_cast at he
  exact divC hs strictTwo ha two_ne_zero he

lemma strictPi : eval ipi47 ρ = some (Real.pi*I) := by
  obtain ⟨z,hz,hi⟩ := shift_spec (a := ρ)
  have hn : z ≠ 0 := ne_zero_of_im_ne_zero (by rw [hi]; exact neg_ne_zero.mpr Real.pi_ne_zero)
  let u := exp (exp 1) / z
  obtain ⟨hl,hu,hr⟩ := turnBounds hz hi
  have hp : eval pivot ρ = some (exp 1 - log z) := eval_eml eval_one hz hn
  have he : eval (E pivot) ρ = some u := by
    rw [eval_E hp,exp_sub,exp_log hn]
  have hb : ‖exp u‖ < Real.exp 1 :=
    (norm_exp u).trans_lt (Real.exp_lt_exp.mpr hr)
  have hb' : |(exp u).im| < Real.pi := (abs_im_le_norm _).trans_lt
    (hb.trans (by linarith [Real.exp_one_lt_d9,Real.pi_gt_three]))
  have h := eval_eml eval_one (eval_E (eval_E he)) (exp_ne_zero _)
  rw [log_exp (abs_lt.mp hb').1 (abs_lt.mp hb').2.le] at h
  have hne : exp 1 - exp u ≠ 0 := by
    intro heq
    rw [← sub_eq_zero.mp heq,norm_exp] at hb
    simp at hb
  have hk := eval_S_real h eval_const_e hne
  have hs : exp 1 - exp u - (Real.exp 1 : ℂ) = -exp u := by
    push_cast
    ring
  rw [hs] at hk
  have hlog : log (-exp u) = u-Real.pi*I := by
    have hh : -exp u = exp (u-Real.pi*I) := by rw [exp_sub,exp_pi_mul_I]; ring
    rw [hh,log_exp]
    · simp only [sub_im,mul_I_im,ofReal_re,u]
      linarith [Real.pi_pos]
    · simp only [sub_im,mul_I_im,ofReal_re,u]
      linarith
  refine eval_congr (eval_eml hp hk (neg_ne_zero.mpr (exp_ne_zero _))) ?_
  rw [exp_sub,exp_log hn,hlog]
  unfold u
  ring

lemma scale_ok (hs : eval s ρ = some a) (ha : a.im ≠ 0) (hx : ρ 0 = (r:ℂ)) :
    eval (scale s) ρ = some (a / (Real.exp r : ℂ)) := by
  have hz := ne_zero_of_im_ne_zero ha
  have h1 := ne_one_of_im_ne_zero ha
  have tx : eval x ρ = some (r:ℂ) := by rw [x,eval_var,hx]
  refine eval_congr (eval_E (eval_S_real (eval_L hs hz) tx (Lval_ne_zero hz h1))) ?_
  rw [exp_sub,exp_Lval hz,ofReal_exp]

lemma reflected {z : ℂ} (lo : -Real.pi < z.im) (hi : z.im < Real.pi) :
    Lval (exp z) = z := by
  rw [← Lval_eq,log_exp lo hi.le,log_exp]
  · ring
  · simp [exp_im,hi]
  · simp [exp_im]; linarith

noncomputable def indicator (r : ℝ) : ℝ := if r = 0 then 1 else 0

lemma sign_ok (hr : 0 ≤ r) (hx : ρ 0 = (r:ℂ)) :
    eval signHalf ρ = some ((1/2 - indicator r : ℝ) : ℂ) := by
  let u : ℂ := Real.pi*I / (Real.exp r : ℂ)
  have hu : u.im = Real.pi / Real.exp r := by unfold u; rw [div_ofReal_im, mul_I_im, ofReal_re]
  have up : 0 < u.im := by rw [hu]; positivity
  have un := ne_zero_of_im_ne_zero up.ne'
  have h := scale_ok strictPi (by simp [Real.pi_ne_zero]) hx
  have k := scale_ok eval_turn (by simp [Real.pi_ne_zero]) hx
  have hd : (2 * Real.pi * I / (Real.exp r : ℂ)) = 2*u := by unfold u; ring
  rw [hd] at k
  have hd' : (2*u).im ≠ 0 := by simp [two_mul,show u.im ≠ 0 from up.ne']
  have ht : eval (L (E (scale ipi47))) ρ = some (Lval (exp u)) :=
    eval_L (eval_E h) (exp_ne_zero _)
  rcases hr.eq_or_lt with he|hp
  · have eq : Lval (exp u) = -u := by
      have h0 : u = Real.pi * I := by simp [u,←he]
      rw [h0,exp_pi_mul_I,Lval_of_negReal (by simp) (by simp),log_neg_one]
      ring
    rw [eq] at ht
    refine eval_congr (divC ht k (neg_ne_zero.mpr un) (ne_zero_of_im_ne_zero hd') (safeArg hd')) ?_
    rw [indicator,ite_eq_left he.symm]
    push_cast
    field_simp
    ring
  · have ul : u.im < Real.pi := by
      rw [hu,div_lt_iff₀ (Real.exp_pos _)]
      exact lt_mul_of_one_lt_right Real.pi_pos (Real.one_lt_exp_iff.mpr hp)
    rw [reflected (by linarith [Real.pi_pos] : -Real.pi < u.im) ul] at ht
    refine eval_congr (divC ht k un (ne_zero_of_im_ne_zero hd') (safeArg hd')) ?_
    rw [indicator,ite_eq_right hp.ne']
    push_cast
    field_simp
    ring

lemma flag_ok (hr : 0 ≤ r) (hx : ρ 0 = (r:ℂ)) :
    eval flag ρ = some (indicator r : ℂ) := by
  have hh : eval (divX one two) ρ = some (1/2) := divTwo eval_one one_ne_zero
  have ht : eval (E (S (eml one two) (eml one one))) ρ = some (1/2) := hh
  refine eval_congr (rawReal ht (sign_ok hr hx)) ?_
  push_cast
  ring

lemma safe_ok (hr : 0 ≤ r) (hx : ρ 0 = (r:ℂ)) :
    eval safe ρ = some ((r+indicator r : ℝ):ℂ) := by
  have ht : ValC ρ x r := by rw [ValC,x,eval_var,hx]
  exact val_Wadd1b (strictVal_eval ρ) ht (flag_ok hr hx)

lemma positive (hr : 0 ≤ r) : 0 < r + indicator r := by
  rcases hr.eq_or_lt with he|hp
  · simp [←he,indicator]
  · simpa [indicator,hp.ne'] using hp

lemma c_im (u : ℝ) : (c-(u:ℂ)).im ≠ 0 := by
  simp [c,Real.pi_ne_zero]

lemma c_nz : c.im ≠ 0 := by simp [c,Real.pi_ne_zero]

lemma shifted_ok (hr : 0 ≤ r) (hx : ρ 0 = (r:ℂ)) :
    eval shifted ρ = some (c - (Real.log (r+indicator r) : ℂ)) := by
  have ep : eval negPi ρ = some c := evalNegPi
  have hn := ne_zero_of_im_ne_zero c_nz
  rw [shifted,eval_eml (eval_L ep hn) (safe_ok hr hx) (ofReal_ne_zero.mpr (positive hr).ne'),
    exp_Lval hn,ofReal_log (positive hr).le]

theorem root489 (u : ℝ) (hu : 0 ≤ u) (hx : ρ 0 = (u:ℂ)) :
    eval sqrtTermC ρ = some (Real.sqrt u : ℂ) := by
  have p := positive hu
  have h : eval (E (S (eml one two) (eml one negPi))) ρ = some (c/2) :=
    divTwo evalNegPi (ne_zero_of_im_ne_zero c_nz)
  have f : eval (E sqrtCore) ρ = some (Real.sqrt (u+indicator u) : ℂ) := by
    refine eval_congr (unwrapped h (divTwo (shifted_ok hu hx)
      (ne_zero_of_im_ne_zero (c_im _)))) ?_
    rw [Real.sqrt_eq_rpow,Real.rpow_def_of_pos p,ofReal_exp]
    push_cast
    ring_nf
  refine eval_congr (rawReal f (flag_ok hu hx)) ?_
  rcases hu.eq_or_lt with he|hp
  · simp [←he,indicator]
  · simp [indicator,hp.ne']

lemma exp_core {v : ℝ} (hu : 0 ≤ r) (hx : ρ 0 = (r:ℂ)) (hy : ρ 1 = (v:ℂ)) :
    eval (E powCore) ρ = some (((r+indicator r)^v : ℝ):ℂ) := by
  have hneg : eval negPi ρ = some c := evalNegPi
  have ht : eval y ρ = some (v:ℂ) := by rw [y,eval_var,hy]
  have hw := eval_S_real hneg ht (ne_zero_of_im_ne_zero c_nz)
  have h₁ := mulC (shifted_ok hu hx) hw (c_im _) (ne_zero_of_im_ne_zero (c_im _))
  have hs := eval_S_real (shifted_ok hu hx) ht (ne_zero_of_im_ne_zero (c_im _))
  have hn : c - (Real.log (r+indicator r) : ℂ) - v ≠ 0 := by
    apply ne_zero_of_im_ne_zero
    simp [c,Real.pi_ne_zero]
  have h₂ := mulC hneg hs c_nz hn
  change eval (E (mulArg shifted (S negPi y))) ρ = _ at h₁
  refine eval_congr (unwrapped h₁ h₂) ?_
  rw [Real.rpow_def_of_pos (positive hu),ofReal_exp,ofReal_mul]
  ring_nf

theorem power715 (u v : ℝ) (hx : ρ 0 = (u:ℂ)) (hy : ρ 1 = (v:ℂ))
    (h : 0 < u ∨ u = 0 ∧ 0 < v) :
    eval powerTermC ρ = some ((u^v : ℝ):ℂ) := by
  have hu : 0 ≤ u := h.elim le_of_lt (fun z => z.1.ge)
  refine eval_congr (rawReal (exp_core hu hx hy) (flag_ok hu hx)) ?_
  rcases h with hp|⟨he,hv⟩
  · simp [indicator,hp.ne']
  · simp [he,indicator,Real.zero_rpow hv.ne']
end Nems.Zero
