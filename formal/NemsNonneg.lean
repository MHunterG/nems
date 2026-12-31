import NemsExtended

/- In extended real arithmetic exp(log 0) = 0. For a ≥ 1 and b > 0
   this gives a shorter expression for log a + log b, even at a=1. -/
namespace Nems.Nonneg
open EML Term Real
variable {ρ : Fin 2 → ℝ} {a b d : ℝ} {s t : T} {p q : Pair}

def sumLogs (s t : T) := eml (L (L s)) (Ext.reciproc t)
def pairLog (p q : Pair) := sumLogs (gap p) (gap q)
def sq (p : Pair) :=
  F1b (pairLog p p) (E (addLog p (eml (L (gap p)) p.e)))
def inv := fraction (offset (E x)) (offset (gap (plain x))) (sq (plain x))
def quot (p q : Pair) :=
  fraction (J (addLog p q.e) (pairLog p q))
    (J (addLog p (gap q)) (addLog q (gap p))) (sq q)
def product (p q : Pair) :=
  F1b (L (pairMinus (addLog p q.e) (pairLog p q)))
    (pairMinus (addLog p (gap q)) (addLog q (gap p)))

lemma raw (hs : ValE ρ s a) (ha : 0 ≤ a) (ht : ValE ρ t b) (hb : 0 < b) :
    ValE ρ (eml (L s) t) (a - log b) := by
  have H := strictVal_evalE ρ
  rcases ha.eq_or_lt with he|hp
  · subst a
    rw [ValE,evalE_eml (evalE_L_zero hs) ht,emlE_bot_coe hb,zero_sub]
  · refine val_congr (H.eml (val_L H hs hp) ht hb) ?_
    rw [exp_log hp]

lemma addPositive (hs : ValE ρ s a) (ha : 0 ≤ a) (ht : ValE ρ t b) (hb : 0 < b) :
    ValE ρ (eml (L s) (Ext.reciproc t)) (a + log b) :=
  val_congr (raw hs ha (Ext.recip_ok ht hb) (inv_pos.mpr hb))
    (by rw [log_inv,sub_neg_eq_add])

lemma sumLogs_ok (hs : ValE ρ s a) (ha : 1 ≤ a) (ht : ValE ρ t b) (hb : 0 < b) :
    ValE ρ (sumLogs s t) (log a + log b) :=
  addPositive (val_L (strictVal_evalE ρ) hs (lt_of_lt_of_le one_pos ha))
    (log_nonneg ha) ht hb

private lemma eqPair (hp : R.Rep (ValE ρ) p a) (hq : R.Rep (ValE ρ) q b) :
    evalE (pairLog p q) ρ = evalE (both p (gap q)) ρ := by
  have H := strictVal_evalE ρ
  exact (sumLogs_ok (R.gap_ok H hp) (R.g1 a) (R.gap_ok H hq) (R.gp b)).trans
    (R.both_ok H hp (R.gap_ok H hq) (R.gp b)).symm

lemma sq_ok (hp : R.Rep (ValE ρ) p a) : ValE ρ (sq p) (a^2) := by
  have h := eqPair hp hp
  have e : evalE (sq p) ρ = evalE (square p) ρ := by
    unfold sq square F1b
    rw [evalE,evalE,h]
  exact e.trans (R.square_ok (strictVal_evalE ρ) hp)

lemma quot_ok (hp : R.Rep (ValE ρ) p a) (hq : R.Rep (ValE ρ) q b) (hb : b ≠ 0) :
    ValE ρ (quot p q) (a/b) := by
  have H := strictVal_evalE ρ
  have h := eqPair hp hq
  have k := (sq_ok hq).trans (R.square_ok H hq).symm
  have e : evalE (quot p q) ρ = evalE (quotient p q) ρ := by
    unfold quot quotient fraction J L F1b E
    simp only [evalE,h,k]
  exact e.trans (R.quotient_ok H hp hq hb)

lemma product_ok (hp : R.Rep (ValE ρ) p a) (hq : R.Rep (ValE ρ) q b) :
    ValE ρ (product p q) (a*b) := by
  have h := eqPair hp hq
  have e : evalE (product p q) ρ = evalE (times p q) ρ := by
    unfold product times pairMinus L F1b E
    simp only [evalE,h]
  exact e.trans (R.times_ok (strictVal_evalE ρ) hp hq)

theorem square73 : ValE ρ (sq (plain x)) ((ρ 0)^2) :=
  sq_ok (R.natural (strictVal_evalE ρ) (evalE_var 0))

theorem inv205 (ha : ρ 0 ≠ 0) : ValE ρ inv (1 / ρ 0) := by
  have H := strictVal_evalE ρ
  have hp := R.natural H (evalE_var (a := ρ) 0)
  have k := (sq_ok hp).trans (R.square_ok H hp).symm
  have e : evalE inv ρ = evalE invTerm ρ := by
    unfold inv invTerm fraction F1b E
    simp only [x,evalE,k]
  exact e.trans (evalE_of_evalR (inv217 ha))

theorem div313 (hb : ρ 1 ≠ 0) : ValE ρ (quot (plain x) (plain y)) (ρ 0 / ρ 1) :=
  quot_ok (R.natural (strictVal_evalE ρ) (evalE_var 0))
    (R.natural (strictVal_evalE ρ) (evalE_var 1)) hb

theorem mul137 : ValE ρ (product (plain x) (plain y)) (ρ 0 * ρ 1) :=
  product_ok (R.natural (strictVal_evalE ρ) (evalE_var 0))
    (R.natural (strictVal_evalE ρ) (evalE_var 1))

theorem log397 (ha : 0 < ρ 0) (hne : ρ 0 ≠ 1) (hb : 0 < ρ 1) :
    ValE ρ (quot (logged y) (logged x)) (Real.logb (ρ 0) (ρ 1)) := by
  have H := strictVal_evalE ρ
  exact quot_ok (R.logpair H (evalE_var 1) hb) (R.logpair H (evalE_var 0) ha)
    (log_ne_zero.mpr ⟨ha.ne', hne, by linarith⟩)

theorem power155 (ha : 0 < ρ 0) :
    ValE ρ (E (product (plain y) (logged x))) (ρ 0 ^ ρ 1) := by
  have H := strictVal_evalE ρ
  rw [Real.rpow_def_of_pos ha,mul_comm]
  exact val_E H (product_ok (R.natural H (evalE_var 1)) (R.logpair H (evalE_var 0) ha))
lemma gapGt (v : ℝ) : v < R.g v := by
  have H := add_one_le_exp (v - log 2)
  rw [exp_sub, exp_log (by norm_num : (0:ℝ)<2)] at H
  have h2 : log 2 < 1 := (log_lt_iff_lt_exp (by norm_num : (0:ℝ)<2)).2
    (by linarith [exp_one_gt_d9])
  unfold R.g
  linarith

def tailArg (p : Pair) := addLog p (eml (L (gap p)) p.e)
def sumOfSquares (p q : Pair) :=
  F1b (L (pairMinus (pairLog p p) (pairLog q q))) (pairMinus (tailArg p) (tailArg q))

lemma tailValue (hp : R.Rep (ValE ρ) p a) :
    ValE ρ (tailArg p) (a + log (R.g a - a)) := by
  have H := strictVal_evalE ρ
  have ht := H.eml (val_L H (R.gap_ok H hp) (R.gp a)) hp.2 (exp_pos a)
  rw [exp_log (R.gp a), log_exp] at ht
  exact R.add_ok H hp ht (sub_pos.mpr (gapGt a))

theorem norm175 :
    ValE ρ (sumOfSquares (plain x) (plain y)) ((ρ 0)^2 + (ρ 1)^2) := by
  have H := strictVal_evalE ρ
  have hx := R.natural H (evalE_var (a := ρ) 0)
  have hy := R.natural H (evalE_var (a := ρ) 1)
  have lead := R.pair_ok H
    (sumLogs_ok (R.gap_ok H hx) (R.g1 _) (R.gap_ok H hx) (R.gp _))
    (sumLogs_ok (R.gap_ok H hy) (R.g1 _) (R.gap_ok H hy) (R.gp _))
  have rest := R.pair_ok H (tailValue hx) (tailValue hy)
  simp only [exp_add,exp_log (R.gp _)] at lead
  simp only [exp_add,exp_log (sub_pos.mpr (gapGt _))] at rest
  have pos : 0 < R.g (ρ 0) * R.g (ρ 0) + R.g (ρ 1) * R.g (ρ 1) - 1 := by
    nlinarith [R.g1 (ρ 0),R.g1 (ρ 1)]
  refine val_congr (val_F1b H (val_L H lead pos) rest) ?_
  rw [exp_log pos]
  unfold R.g
  ring

end Nems.Nonneg
