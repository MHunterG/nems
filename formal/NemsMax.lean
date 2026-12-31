import NemsNonneg

/- Extended real power at zero. The same positive exponential dominates
   |x-y|, x and y. This allows one copy of (x-y)^2 inside the absolute
   value and three copies of max x y in the final tree. -/
namespace Nems.MaxPower
open EML Term Real Nems.Nonneg
variable {ρ : Fin 2 → ℝ} {a b d : ℝ} {s t : T}

def gapY := gap (plain y)
def weight := addLog (plain x) gapY
def aTerm := Wadd1b x gapY
def bTerm := Wadd1b x (Wadd1b x (F1b (L gapY) y))
def dSquared := F1b (sumLogs aTerm aTerm) (E (addLog (plain y) bTerm))
def magnitude := E (F1b (eml (L weight) two) (E (halfLog (eml weight dSquared))))
def maxLog := halfLog (Wadd1b x (Wadd1b y magnitude))
def mx := E maxLog
def excess := F1b maxLog y
def scaled (s t : T) := sumLogs (eml weight s) t
def adj := F1b (scaled mx excess) (E (eml (L weight) (Ext.reciproc gapY)))
def result := E (F1b (addLog (plain y) (E weight)) (F1b (scaled x mx) adj))

noncomputable section
def Tval (u v : ℝ) := u + log (R.g v)

lemma gVal : ValE ρ gapY (R.g (ρ 1)) :=
  R.gap_ok (strictVal_evalE ρ) (R.natural (strictVal_evalE ρ) (evalE_var 1))

lemma wt : ValE ρ weight (Tval (ρ 0) (ρ 1)) :=
  R.add_ok (strictVal_evalE ρ) (R.natural (strictVal_evalE ρ) (evalE_var 0)) gVal (R.gp _)

lemma wtPos (ha : 0 ≤ a) : 0 ≤ Tval a b := add_nonneg ha (log_nonneg (R.g1 b))

lemma wtBound (ha : 0 ≤ a) (b : ℝ) : a + |b| ≤ exp (Tval a b) := by
  unfold Tval
  rw [exp_add,exp_log (R.gp b)]
  have hg : |b| ≤ R.g b := abs_le.mpr ⟨by unfold R.g; linarith [exp_pos b],(gapGt b).le⟩
  nlinarith [R.g1 b, mul_le_mul_of_nonneg_right (add_one_le_exp a) (R.gp b).le]

lemma dVal (ha : 0 ≤ ρ 0) : ValE ρ dSquared ((ρ 0 - ρ 1)^2) := by
  have H := strictVal_evalE ρ
  have hx : ValE ρ x (ρ 0) := evalE_var 0
  have hy : ValE ρ y (ρ 1) := evalE_var 1
  have va := val_Wadd1b H hx gVal
  have hp : 1 ≤ ρ 0 + R.g (ρ 1) := by linarith [R.g1 (ρ 1)]
  have ap : 0 < ρ 0 + R.g (ρ 1) := by linarith
  have vb := val_Wadd1b H hx (val_Wadd1b H hx (val_F1b H (val_L H gVal (R.gp _)) hy))
  rw [exp_log (R.gp _)] at vb
  have bp : 0 < ρ 0 + (ρ 0 + (R.g (ρ 1) - ρ 1)) := by linarith [gapGt (ρ 1)]
  have v := R.add_ok H (R.natural H hy) vb bp
  refine val_congr (val_F1b H (sumLogs_ok va hp va ap) (val_E H v)) ?_
  rw [exp_add,exp_add,exp_log ap,exp_log bp]
  unfold R.g
  ring

lemma magVal (ha : 0 ≤ ρ 0) : ValE ρ magnitude |ρ 0 - ρ 1| := by
  have H := strictVal_evalE ρ
  have hw := wt (ρ:=ρ)
  have hl := raw hw (wtPos ha) (R.two_ok H) two_pos
  have hd := dVal ha
  by_cases he : ρ 0 - ρ 1 = 0
  · rw [he,zero_pow (by decide : 2 ≠ 0)] at hd
    have hu : evalE (eml weight dSquared) ρ = some ⊤ := by
      rw [evalE_eml hw hd,emlE_right_zero]
    have hn : evalE (eml one (eml weight dSquared)) ρ = some ⊥ := by
      rw [evalE_eml evalE_one hu,emlE_coe_top]
    have hh := evalE_F1b_bot (R.first_ok H) hn
    rw [he,abs_zero]
    exact evalE_E_bot (evalE_F1b_top hl (evalE_E_top hh))
  · have hp := sq_pos_of_ne_zero he
    have hpos : 0 < exp (Tval (ρ 0) (ρ 1)) - log ((ρ 0 - ρ 1)^2) := by
      have hh := gapGt (log |ρ 0 - ρ 1|)
      unfold R.g at hh
      rw [exp_log (abs_pos.mpr he)] at hh
      rw [log_pow,← log_abs (ρ 0 - ρ 1)]
      push_cast
      linarith [wtBound ha (ρ 1), abs_sub (ρ 0) (ρ 1), abs_of_nonneg ha]
    have hk := R.half_ok H (H.eml hw hd hp) hpos
    refine val_congr (val_E H (val_F1b H hl (val_E H hk))) ?_
    suffices exp (Tval (ρ 0) (ρ 1) - log 2) -
        exp (log (exp (Tval (ρ 0) (ρ 1)) - log ((ρ 0 - ρ 1)^2)) - log 2) =
        log |ρ 0 - ρ 1| by rw [this, exp_log (abs_pos.mpr he)]
    rw [exp_sub,exp_sub,exp_log hpos,exp_log two_pos,log_pow,← log_abs (ρ 0 - ρ 1)]
    push_cast
    ring

lemma maximum (ha : 0 ≤ ρ 0) (hr : 0 < max (ρ 0) (ρ 1)) :
    ValE ρ maxLog (log (max (ρ 0) (ρ 1))) := by
  have H := strictVal_evalE ρ
  have hv : ValE ρ (Wadd1b x (Wadd1b y magnitude)) (2 * max (ρ 0) (ρ 1)) := by
    refine val_congr (val_Wadd1b H (evalE_var 0) (val_Wadd1b H (evalE_var 1) (magVal ha))) ?_
    rcases le_total (ρ 0) (ρ 1) with h|h
    · rw [abs_of_nonpos (sub_nonpos.mpr h),max_eq_right h]; ring
    · rw [abs_of_nonneg (sub_nonneg.mpr h),max_eq_left h]; ring
  refine val_congr (R.half_ok H hv (mul_pos two_pos hr)) ?_
  rw [log_mul two_ne_zero hr.ne']; ring

lemma big (ha : 0 ≤ a) (b : ℝ) (hd : 0 < d) (hle : d ≤ max a b) :
    1 < exp (Tval a b) - log d := by
  have h1 : exp a ≤ exp (Tval a b) := exp_le_exp.mpr (le_add_of_nonneg_right (log_nonneg (R.g1 b)))
  have h2 : R.g b ≤ exp (Tval a b) := by
    simpa only [exp_log (R.gp b)] using
      exp_le_exp.mpr (show log (R.g b) ≤ Tval a b from le_add_of_nonneg_left ha)
  rcases le_max_iff.mp hle with h|h
  · linarith [exp_le_exp.mpr h, TableChecks.gap hd]
  · linarith [gapGt b, log_le_sub_one_of_pos hd]

lemma adjVal (hs : ValE ρ mx a) (ht : ValE ρ excess b) (ha : 0 < a) (hb : 0 ≤ b)
    (hu : 1 < exp (Tval (ρ 0) (ρ 1)) - log a) (hx : 0 ≤ ρ 0) :
    ValE ρ adj (b*(exp (Tval (ρ 0) (ρ 1))-log a) - exp (Tval (ρ 0) (ρ 1))*R.g (ρ 1)) := by
  have H := strictVal_evalE ρ
  have he := H.eml wt hs ha
  have hp := lt_trans one_pos hu
  have hg := val_E H (addPositive wt (wtPos hx) gVal (R.gp _))
  rw [exp_add,exp_log (R.gp _)] at hg
  rcases hb.eq_or_lt with h|h
  · subst b
    have h1 : evalE (scaled mx excess) ρ = some ⊥ := by
      have hl := val_L H (val_L H he hp) (log_pos hu)
      rw [scaled,sumLogs,evalE_eml hl (Ext.recip_zero ht),emlE_coe_top]
    rw [zero_mul,ValE,adj,F1b,evalE_eml h1 (val_E H hg),emlE_bot_coe (exp_pos _),
        log_exp,zero_sub]
  · refine val_congr (val_F1b H (sumLogs_ok he hu.le ht h) hg) ?_
    rw [exp_add,exp_log h,exp_log hp,mul_comm _ b]

theorem power1169 (h : 0 < ρ 0 ∨ ρ 0 = 0 ∧ 0 < ρ 1) :
    evalE result ρ = some ((ρ 0 ^ ρ 1 : ℝ) : EReal) := by
  let r := max (ρ 0) (ρ 1)
  have H := strictVal_evalE ρ
  have hx : ValE ρ x (ρ 0) := evalE_var 0
  have hy : ValE ρ y (ρ 1) := evalE_var 1
  have hr : 0 < r := h.elim (fun p => p.trans_le (le_max_left _ _))
    (fun z => z.2.trans_le (le_max_right _ _))
  have ha := h.elim le_of_lt (fun z => z.1.ge)
  have hL := maximum ha hr
  have hm : ValE ρ mx r := val_congr (val_E H hL) (exp_log hr)
  have hh : ValE ρ excess (r-ρ 1) := val_congr (val_F1b H hL hy) (by rw [exp_log hr])
  have hc := adjVal hm hh hr (sub_nonneg.mpr (le_max_right _ _)) (big ha _ hr le_rfl) ha
  have ht := R.add_ok H (R.natural H hy) (val_E H wt) (exp_pos _)
  rw [log_exp] at ht
  rcases h with hp|⟨he,hp⟩
  · have hu := big ha (ρ 1) hp (le_max_left _ _)
    have hf := sumLogs_ok (H.eml wt hx hp) hu.le hm hr
    refine val_congr (val_E H (val_F1b H ht (val_F1b H hf hc))) ?_
    rw [exp_add,exp_add,exp_log hr,exp_log (lt_trans one_pos hu),rpow_def_of_pos hp]
    congr 1
    unfold r R.g
    rcases le_total (ρ 0) (ρ 1) with hh'|hh'
    · rw [max_eq_right hh']; ring
    · rw [max_eq_left hh']; ring
  · rw [he, Real.zero_rpow hp.ne']
    rw [he] at hx
    have hu : evalE (eml weight x) ρ = some ⊤ := by
      rw [evalE_eml wt hx,emlE_right_zero]
    have hf : evalE (scaled x mx) ρ = some ⊤ := by
      rw [scaled,sumLogs,evalE_eml (evalE_L_top (evalE_L_top hu)) (Ext.recip_ok hm hr),
        emlE_top_coe (inv_pos.mpr hr)]
    have hb : evalE (F1b (scaled x mx) adj) ρ = some ⊤ := by
      rw [F1b,evalE_eml hf (val_E H hc),emlE_top_coe (exp_pos _)]
    exact evalE_E_bot (evalE_F1b_top ht hb)
end
end Nems.MaxPower
