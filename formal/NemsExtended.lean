import NemsReal

/- Power at zero using extended reals only. Write r = max(x,y), m = r-y.
   Then y log x = r log x - m log r on x > 0. We implement the correction
   without ever evaluating a logarithm of a negative number. -/
namespace Nems.Ext
open EML Term Real
variable {ρ : Fin 2 → ℝ} {a b : ℝ} {s t : T}

-- Replace every variable in a unary tree. A fresh copy is counted at every use.
def plug (u : T) : T → T
  | one => one
  | var _ => u
  | eml v w => eml (plug u v) (plug u w)

lemma plug_ok (h : ValE ρ s a) (u : T) :
    evalE (plug s u) ρ = evalE u (fun _ => a) := by
  induction u with
  | one => rfl
  | var _ => exact h
  | eml l r hl hr => simp only [plug,evalE,hl,hr]

def diff : T := S x y
def absDiff := plug (square (plain diff)) sqrtTerm
def twiceMax := Wadd1b x (Wadd1b y absDiff)
def logMax := halfLog twiceMax
def mx := E logMax
def excess := F1b logMax y
def reciproc (s : T) := E (eml const_ninf1c s)
def kernel (s : T) := eml s s
def first (s m : T) := eml (L (L (kernel s))) (reciproc m)
def correction := F1b (first mx excess) (E (eml logMax (reciproc excess)))
def power0 := E (F1b (addLog (plain x) mx) (F1b (first x mx) correction))

lemma diff_ok (ha : 0 ≤ ρ 0) : ValE ρ diff (ρ 0-ρ 1) := by
  have H := strictVal_evalE ρ
  have hx : ValE ρ x (ρ 0) := evalE_var 0
  have hy : ValE ρ y (ρ 1) := evalE_var 1
  rcases ha.eq_or_lt with he|hp
  · rw [←he] at hx ⊢
    change evalE (eml (L x) (E y)) ρ = _
    rw [evalE_eml (evalE_L_zero hx) (val_E H hy), emlE_bot_coe (exp_pos _), log_exp,zero_sub]
  · refine val_congr (val_F1b H (val_L H hx hp) hy) ?_
    rw [exp_log hp]

lemma max_ok (ha : 0 ≤ ρ 0) : ValE ρ twiceMax (2*max (ρ 0) (ρ 1)) := by
  have H := strictVal_evalE ρ
  have hd := R.square_ok H (R.natural H (diff_ok ha))
  have hs : ValE ρ absDiff |ρ 0-ρ 1| := by
    change evalE (plug (square (plain diff)) sqrtTerm) ρ = _
    rw [plug_ok hd, sqrt81ext (ρ := fun _ => (ρ 0-ρ 1)^2) (sq_nonneg _),Real.sqrt_sq_eq_abs]
  refine val_congr (val_Wadd1b H (evalE_var 0) (val_Wadd1b H (evalE_var 1) hs)) ?_
  rcases le_total (ρ 0) (ρ 1) with l|l
  · rw [abs_of_nonpos (sub_nonpos.mpr l),max_eq_right l]; ring
  · rw [abs_of_nonneg (sub_nonneg.mpr l),max_eq_left l]; ring

lemma recip_ok (h : ValE ρ s a) (ha : 0 < a) : ValE ρ (reciproc s) a⁻¹ := by
  have hn : ValE ρ (eml const_ninf1c s) (-log a) := by
    rw [ValE,evalE_eml evalE_const_ninf1c h,emlE_bot_coe ha]
  refine val_congr (val_E (strictVal_evalE ρ) hn) ?_
  rw [exp_neg,exp_log ha]

lemma recip_zero (h : ValE ρ s 0) : evalE (reciproc s) ρ = some ⊤ := by
  apply evalE_E_top
  rw [evalE_eml evalE_const_ninf1c h,emlE_right_zero]

noncomputable def U (a : ℝ) := exp a - log a

lemma logU (h : ValE ρ s a) (ha : 0 < a) : ValE ρ (L (L (kernel s))) (log (log (U a))) := by
  have H := strictVal_evalE ρ
  have hp : 1 < U a := TableChecks.gap ha
  exact val_L H (val_L H (H.eml h h ha) (show 0 < U a by linarith)) (log_pos hp)

lemma first_ok (h : ValE ρ s a) (ha : 0 < a) (j : ValE ρ t b) (hb : 0 < b) :
    ValE ρ (first s t) (log (U a) + log b) := by
  have H := strictVal_evalE ρ
  refine val_congr (H.eml (logU h ha) (recip_ok j hb) (inv_pos.mpr hb)) ?_
  rw [exp_log (log_pos (show 1 < U a from TableChecks.gap ha)),log_inv,sub_neg_eq_add]

lemma correct (hl : ValE ρ logMax (log a)) (hm : ValE ρ excess b)
    (ha : 0 < a) (hb : 0 ≤ b) : ValE ρ correction (-(b*log a)) := by
  have H := strictVal_evalE ρ
  have hr : ValE ρ mx a := val_congr (val_E H hl) (exp_log ha)
  rcases hb.eq_or_lt with he|hp
  · subst b
    have top := recip_zero hm
    have h1 : evalE (first mx excess) ρ = some ⊥ := by
      rw [first,evalE_eml (logU hr ha) top,emlE_coe_top]
    have h2 : evalE (eml logMax (reciproc excess)) ρ = some ⊥ := by
      rw [evalE_eml hl top,emlE_coe_top]
    rw [zero_mul,neg_zero,ValE,correction,F1b,
      evalE_eml h1 (val_E H (show ValE ρ (E (eml logMax (reciproc excess))) 0 from
        evalE_E_bot h2)), emlE_bot_coe (exp_pos _), log_exp, neg_zero]
  · have h2 := H.eml hl (recip_ok hm hp) (inv_pos.mpr hp)
    refine val_congr (val_F1b H (first_ok hr ha hm hp) (val_E H h2)) ?_
    rw [exp_log ha, log_inv, sub_neg_eq_add, exp_add, exp_add, exp_log hp,
      exp_log (show 0 < U a from lt_trans one_pos (TableChecks.gap ha))]
    unfold U
    ring

theorem power5739 (h : 0 < ρ 0 ∨ ρ 0 = 0 ∧ 0 < ρ 1) :
    evalE power0 ρ = some ((ρ 0 ^ ρ 1 : ℝ) : EReal) := by
  let r := max (ρ 0) (ρ 1)
  have H := strictVal_evalE ρ
  have hx : ValE ρ x (ρ 0) := evalE_var 0
  have hy : ValE ρ y (ρ 1) := evalE_var 1
  have hr : 0 < r := h.elim (fun p => p.trans_le (le_max_left _ _))
    (fun z => z.2.trans_le (le_max_right _ _))
  have ha := h.elim le_of_lt (fun z => z.1.ge)
  have hL : ValE ρ logMax (log r) := by
    refine val_congr (R.half_ok H (max_ok ha) (mul_pos two_pos hr)) ?_
    change log (2*r) - log 2 = log r
    rw [log_mul two_ne_zero hr.ne']; ring
  have hm : ValE ρ mx r := val_congr (val_E H hL) (exp_log hr)
  have hh : ValE ρ excess (r-ρ 1) :=
    val_congr (val_F1b H hL hy) (by rw [exp_log hr])
  have hc := correct hL hh hr (sub_nonneg.mpr (le_max_right _ _))
  have ht := R.add_ok H (R.natural H hx) hm hr
  rcases h with hp|⟨he,hp⟩
  · refine val_congr (val_E H (val_F1b H ht (val_F1b H (first_ok hx hp hm hr) hc))) ?_
    rw [exp_add,exp_add,exp_log hr,
      exp_log (show 0 < U (ρ 0) from lt_trans one_pos (TableChecks.gap hp)),
      rpow_def_of_pos hp]
    congr 1
    unfold r U
    rcases le_total (ρ 0) (ρ 1) with hh'|hh'
    · rw [max_eq_right hh']; ring
    · rw [max_eq_left hh']; ring
  · rw [he, Real.zero_rpow hp.ne']
    rw [he] at hx
    have hu : evalE (kernel x) ρ = some ⊤ := by
      rw [kernel,evalE_eml hx hx,emlE_right_zero]
    have hf : evalE (first x mx) ρ = some ⊤ := by
      rw [first,evalE_eml (evalE_L_top (evalE_L_top hu)) (recip_ok hm hr),
        emlE_top_coe (inv_pos.mpr hr)]
    have hb : evalE (F1b (first x mx) correction) ρ = some ⊤ := by
      rw [F1b,evalE_eml hf (val_E H hc),emlE_top_coe (exp_pos _)]
    exact evalE_E_bot (evalE_F1b_top ht hb)
end Nems.Ext
