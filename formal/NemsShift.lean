import NemsBase

/- Reuse the finite complex shift from TableChecks.invC. Its real part need
   not vanish. The negative real q/exp(e) cancels the shift on the exact cut. -/
namespace Nems.Shift
open Complex EML Term TableChecks Nems.Zero
variable {ρ : Fin 2 → ℂ} {s t : T} {a b : ℂ} {r : ℝ}

def guard (t : T) := eml (L shift) t
def normalizer : T := F1b (F1b const_0 const_e) one
def undo (t : T) := eml (mulArg negOne t) normalizer
def logTree := undo (guard x)
def quotient (s t : T) := E (S (guard t) (guard s))
def powerArg (s : T) :=
  F1b (mulArg (guard s) (S shift y)) (prodX shift (S (guard s) y))
def rootArg (s : T) := F1b (halfLog shift) (divX (guard s) two)

noncomputable section
private abbrev e := Real.exp 1
private abbrev q₀ := e - Real.exp e
def A : ℂ := exp 1 - log (q₀ : ℂ)
private lemma qneg : q₀ < 0 := by
  unfold q₀
  linarith [Real.add_one_le_exp e]

lemma shiftValue : eval (shift : T) ρ = some A :=
  eval_eml eval_one eval_q (ofReal_ne_zero.mpr qneg.ne)

lemma aim : A.im = -Real.pi := by
  obtain ⟨z,h,hz⟩ := shift_spec (a := fun _ : Fin 2 => (0:ℂ))
  rw [shiftValue,Option.some.injEq] at h
  exact h.symm ▸ hz

lemma anz : A.im ≠ 0 := by rw [aim]; exact neg_ne_zero.mpr Real.pi_ne_zero
lemma an : A ≠ 0 := ne_zero_of_im_ne_zero anz

lemma off (z : ℂ) : (A-log z).im < 0 := by
  rw [sub_im,aim]
  linarith [neg_pi_lt_log_im z]

lemma good (z : ℂ) : A-log z ≠ 0 := ne_zero_of_im_ne_zero (off z).ne

lemma guarded (ht : eval t ρ = some a) (ha : a ≠ 0) :
    eval (guard t) ρ = some (A-log a) := by
  rw [guard,eval_eml (eval_L shiftValue an) ht ha,exp_Lval an]

private lemma normalize : ∃ v : ℂ, eval normalizer ρ = some v ∧ v ≠ 0 ∧ log v = -A := by
  have H := strictVal_eval ρ
  have h : ValC ρ normalizer (Real.exp (1-e) - 1) := by
    refine val_congr (val_F1b H (val_F1b H (val_const_0 H) (val_const_e H)) H.one) ?_
    rw [Real.exp_zero]
  have eq : Real.exp (1-e) - 1 = Real.exp (-e) * q₀ := by
    rw [Real.exp_sub,Real.exp_neg]
    unfold q₀
    change e / Real.exp e - 1 = _
    field_simp [Real.exp_ne_zero]
  refine ⟨_,h,ofReal_ne_zero.mpr (eq ▸ mul_ne_zero (Real.exp_ne_zero _) qneg.ne),?_⟩
  rw [eq,ofReal_mul,log_ofReal_mul (Real.exp_pos _) (ofReal_ne_zero.mpr qneg.ne),Real.log_exp]
  unfold A e
  push_cast
  ring

lemma undoValue (hs : eval s ρ = some a) (ha : a ≠ 0) :
    eval (undo s) ρ = some (-a + A) := by
  obtain ⟨v,hv,hn,hl⟩ := normalize (ρ:=ρ)
  have he := Base.signedMul evalNegOne hs (Or.inr rfl) ha
  change eval (E (mulArg negOne s)) ρ = _ at he
  refine eval_congr (raw he hv hn) ?_
  rw [hl,neg_one_mul,sub_neg_eq_add]

theorem log67 (hz : ρ 0 ≠ 0) : eval logTree ρ = some (log (ρ 0)) := by
  refine eval_congr (undoValue (guarded (eval_var 0) hz) (good _)) ?_
  ring

lemma quotientValue (hs : eval s ρ = some a) (ht : eval t ρ = some b)
    (ha : a ≠ 0) (hb : b ≠ 0) : eval (quotient s t) ρ = some (a/b) := by
  have H := eval_S_defined (guarded ht hb) (guarded hs ha) (good b)
  refine eval_congr (eval_E H) ?_
  rw [exp_sub,exp_log (exp_ne_zero _),exp_sub,exp_sub,exp_log ha,exp_log hb]
  field_simp [exp_ne_zero]

lemma realGuard (hs : eval s ρ = some (r : ℂ)) (hr : 0 < r) :
    eval (guard s) ρ = some (A - (Real.log r : ℂ)) := by
  rw [guarded hs (ofReal_ne_zero.mpr hr.ne'), ofReal_log hr.le]

lemma imag (v : ℝ) : (A-(v:ℂ)).im ≠ 0 := by simpa using anz

lemma powerValue (hs : eval s ρ = some (r : ℂ)) (hr : 0 < r)
    {v : ℝ} (hy : ρ 1 = (v : ℂ)) :
    eval (E (powerArg s)) ρ = some ((r^v : ℝ) : ℂ) := by
  have ht : eval y ρ = some (v:ℂ) := by rw [y,eval_var,hy]
  have hu := realGuard hs hr
  have hw := eval_S_real shiftValue ht an
  have h₁ := mulC hu hw (imag _) (ne_zero_of_im_ne_zero (imag _))
  have hv := eval_S_real hu ht (ne_zero_of_im_ne_zero (imag _))
  have hn : A - (Real.log r : ℂ) - v ≠ 0 := ne_zero_of_im_ne_zero (by simpa using anz)
  have h₂ := mulC shiftValue hv anz hn
  change eval (E (mulArg (guard s) (S shift y))) ρ = _ at h₁
  refine eval_congr (unwrapped h₁ h₂) ?_
  rw [Real.rpow_def_of_pos hr,ofReal_exp,ofReal_mul]
  ring_nf

theorem power113 (u v : ℝ) (hx : ρ 0 = (u:ℂ)) (hy : ρ 1 = (v:ℂ)) (hu : 0 < u) :
    eval (E (powerArg x)) ρ = some ((u^v : ℝ) : ℂ) :=
  powerValue (by rw [x,eval_var,hx]) hu hy

lemma rootValue (hs : eval s ρ = some (r : ℂ)) (hr : 0 < r) :
    eval (E (rootArg s)) ρ = some (Real.sqrt r : ℂ) := by
  have h : eval (E (halfLog shift)) ρ = some (A/2) := divTwo shiftValue an
  refine eval_congr (unwrapped h (divTwo (realGuard hs hr)
    (ne_zero_of_im_ne_zero (imag _)))) ?_
  rw [Real.sqrt_eq_rpow,Real.rpow_def_of_pos hr,ofReal_exp]
  push_cast
  ring_nf

end
end Nems.Shift
