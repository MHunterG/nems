import Reference

/- Explicit, unshared trees. StrictVal permits reusing the domain proof in
   each of the paper's interpretations that extends strict real arithmetic. -/
namespace Nems
open EML Term
abbrev T := Term 2
def x : T := var 0
def y : T := var 1

def nodes : T → Nat
  | one | var _ => 1
  | eml a b => nodes a + nodes b + 1

def rpn : T → String
  | one => "1"
  | var i => if i.val = 0 then "x" else "y"
  | eml a b => rpn a ++ rpn b ++ "E"

-- The second field is a complete tree for the exponential, not a pointer.
structure Pair where
  t : T
  e : T

def plain (t : T) : Pair := ⟨t, E t⟩
def logged (t : T) : Pair := ⟨L t, t⟩
def gap (p : Pair) : T := eml p.t p.e
def addLog (p : Pair) (r : T) := F1b p.t (eml (L (gap p)) r)
def both (p : Pair) (q : T) := addLog (logged (gap p)) q
def square (p : Pair) :=
  F1b (both p (gap p)) (E (addLog p (eml (L (gap p)) p.e)))

def J (s t : T) := F1b s (F1b one (F1b const_e (F1b one (E t))))
def offset (s : T) := F1b const_e (F1b one s)
def fraction (s t d : T) := F1b (eml (L (L s)) d) (E (eml (L (L t)) d))
def quotient (p q : Pair) :=
  fraction (J (addLog p q.e) (both p (gap q)))
    (J (addLog p (gap q)) (addLog q (gap p))) (square q)
def invTerm := fraction (offset (E x)) (offset (gap (plain x))) (square (plain x))
def divTerm := quotient (plain x) (plain y)
def baseTerm := quotient (logged y) (logged x)
def pairMinus (a b : T) := F1b a (F1b const_0 (E b))
def times (p q : Pair) := F1b (L (pairMinus (addLog p q.e) (both p (gap q))))
    (pairMinus (addLog p (gap q)) (addLog q (gap p)))
def powTerm := E (times (plain y) (logged x))

-- The 19-node 2 is the real addition witness on two copies of 1.
def two : T := Wadd1b one one
def halfLog (s : T) := F1b (L (eml one two)) (eml one s)
def sqrtTerm := E (F1b (halfLog x) (E (halfLog (gap (logged x)))))

namespace R
open Real
variable {V : T → ℝ → Prop} {p q : Pair} {s t d : T} {a b u v w : ℝ}

def Rep (V : T → ℝ → Prop) (p : Pair) (a : ℝ) := V p.t a ∧ V p.e (exp a)
noncomputable def g (a : ℝ) := exp a - a
noncomputable def shift := exp (exp 1) - 2*exp 1

theorem g1 (a : ℝ) : 1 ≤ g a := by
  unfold g
  linarith [add_one_le_exp a]
theorem gp (a : ℝ) : 0 < g a := lt_of_lt_of_le one_pos (g1 a)
theorem shift_gt : 1 < shift := by
  unfold shift
  linarith [TableChecks.expBounds.1, exp_one_lt_d9]

variable (h : StrictVal V)
include h
theorem natural (hs : V s a) : Rep V (plain s) a := ⟨hs,val_E h hs⟩
theorem logpair (hs : V s a) (ha : 0 < a) : Rep V (logged s) (log a) := by
  refine ⟨val_L h hs ha,?_⟩
  change V s (exp (log a))
  rwa [exp_log ha]

theorem gap_ok (hp : Rep V p a) : V (gap p) (g a) := by
  exact val_congr (h.eml hp.1 hp.2 (exp_pos a)) (by rw [log_exp]; rfl)

theorem add_ok (hp : Rep V p a) (ht : V t b) (hb : 0 < b) :
    V (addLog p t) (a + log b) := by
  have H := h.eml (val_L h (gap_ok h hp) (gp a)) ht hb
  refine val_congr (val_F1b h hp.1 H) ?_
  rw [exp_log (gp a)]
  unfold g
  ring

theorem both_ok (hp : Rep V p a) (ht : V t b) (hb : 0 < b) :
    V (both p t) (log (g a) + log b) :=
  add_ok h (logpair h (gap_ok h hp) (gp a)) ht hb

theorem square_ok (hp : Rep V p a) : V (square p) (a^2) := by
  have hW : 0 < g a - a := by
    have H := add_one_le_exp (a - log 2)
    rw [exp_sub, exp_log (by norm_num : (0:ℝ) < 2)] at H
    have h2 : log 2 < 1 := (log_lt_iff_lt_exp (by norm_num : (0:ℝ)<2)).2
      (by linarith [exp_one_gt_d9])
    unfold g
    linarith
  have ht := h.eml (val_L h (gap_ok h hp) (gp a)) hp.2 (exp_pos a)
  rw [log_exp, exp_log (gp a)] at ht
  have rhs := val_E h (add_ok h hp ht hW)
  refine val_congr (val_F1b h (both_ok h hp (gap_ok h hp) (gp a)) rhs) ?_
  rw [exp_add, exp_add, exp_log (gp a), exp_log hW]
  unfold g
  ring

theorem j_ok (hs : V s u) (ht : V t v) :
    V (J s t) (exp u + exp v + shift) := by
  refine val_congr (val_F1b h hs (val_F1b h h.one
    (val_F1b h (val_const_e h) (val_F1b h h.one (val_E h ht))))) ?_
  unfold shift
  ring

theorem offset_ok (hs : V s u) : V (offset s) (u + (exp (exp 1) - exp 1)) :=
  val_congr (val_F1b h (val_const_e h) (val_F1b h h.one hs)) (by ring)

theorem fraction_ok (hs : V s u) (ht : V t v) (hd : V d w)
    (hu : 1 < u) (hv : 1 < v) (hw : 0 < w) :
    V (fraction s t d) ((u-v)/w) := by
  have part {r : T} {z : ℝ} (hr : V r z) (hz : 1 < z) :
      V (eml (L (L r)) d) (log z - log w) := by
    have hz' := log_pos hz
    refine val_congr (h.eml (val_L h (val_L h hr (by linarith)) hz') hd hw) ?_
    rw [exp_log hz']
  refine val_congr (val_F1b h (part hs hu) (val_E h (part ht hv))) ?_
  rw [exp_sub, exp_sub, exp_log hw, exp_log (show 0 < u by linarith),
    exp_log (show 0 < v by linarith), sub_div]

theorem quotient_ok (hp : Rep V p a) (hq : Rep V q b) (hb : b ≠ 0) :
    V (quotient p q) (a/b) := by
  have A := add_ok h hp hq.2 (exp_pos b)
  rw [log_exp] at A
  have B := both_ok h hp (gap_ok h hq) (gp b)
  have C := add_ok h hp (gap_ok h hq) (gp b)
  have H := add_ok h hq (gap_ok h hp) (gp a)
  have pos (i j : ℝ) : 1 < exp i + exp j + shift := by
    linarith [shift_gt,exp_pos i,exp_pos j]
  refine val_congr (fraction_ok h (j_ok h A B) (j_ok h C H) (square_ok h hq)
    (pos _ _) (pos _ _) (sq_pos_of_ne_zero hb)) ?_
  simp only [exp_add, exp_log (gp _)]
  unfold g
  field_simp
  ring

theorem inv_ok (hx : V x a) (ha : a ≠ 0) : V invTerm (1/a) := by
  have p := natural h hx
  have he : 1 < exp (exp 1) - exp 1 := by linarith [TableChecks.expBounds.1, exp_one_lt_d9]
  refine val_congr (fraction_ok h (offset_ok h p.2) (offset_ok h (gap_ok h p))
    (square_ok h p) (by linarith [exp_pos a]) (by linarith [gp a]) (sq_pos_of_ne_zero ha)) ?_
  unfold g
  field_simp
  ring

theorem pair_ok (hs : V s u) (ht : V t v) : V (pairMinus s t) (exp u + exp v - 1) := by
  refine val_congr (val_F1b h hs (val_F1b h (val_const_0 h) (val_E h ht))) ?_
  rw [exp_zero]
  ring

theorem times_ok (hp : Rep V p a) (hq : Rep V q b) : V (times p q) (a*b) := by
  have A := add_ok h hp hq.2 (exp_pos b)
  rw [log_exp] at A
  have B := both_ok h hp (gap_ok h hq) (gp b)
  have C := add_ok h hp (gap_ok h hq) (gp b)
  have H := add_ok h hq (gap_ok h hp) (gp a)
  have hP : 0 < exp (a+b) + exp (log (g a)+log (g b)) - 1 := by
    rw [exp_add (log _),exp_log (gp a),exp_log (gp b)]
    nlinarith [g1 a,g1 b,exp_pos (a+b)]
  refine val_congr (val_F1b h (val_L h (pair_ok h A B) hP) (pair_ok h C H)) ?_
  rw [exp_log hP]
  simp only [exp_add, exp_log (gp _)]
  unfold g
  ring

theorem two_ok : V two 2 := val_const_2_1b h

theorem first_ok : V (L (eml one two)) (log (exp 1 - log 2)) := by
  have p : 0 < exp 1 - log 2 := by
    linarith [exp_one_gt_d9, log_le_sub_one_of_pos (show (0:ℝ)<2 by norm_num)]
  exact val_L h (h.eml h.one (two_ok h) (by norm_num)) p

theorem half_ok (hs : V s u) (hu : 0 < u) :
    V (halfLog s) (log u - log 2) := by
  have p : 0 < exp 1 - log 2 := by
    linarith [exp_one_gt_d9, log_le_sub_one_of_pos (show (0:ℝ)<2 by norm_num)]
  refine val_congr (val_F1b h (first_ok h) (h.eml h.one hs hu)) ?_
  rw [exp_log p]
  ring

theorem root_ok (hx : V x a) (ha : 0 < a) : V sqrtTerm (Real.sqrt a) := by
  have q := logpair h hx ha
  have b := gap_ok h q
  refine val_congr (val_E h (val_F1b h (half_ok h hx ha)
    (val_E h (half_ok h b (gp (log a)))))) ?_
  rw [sqrt_eq_rpow,rpow_def_of_pos ha]
  congr 1
  rw [exp_sub,exp_sub,exp_log ha,exp_log (gp _),exp_log (by norm_num : (0:ℝ)<2)]
  unfold g
  rw [exp_log ha]
  ring
end R
variable {ρ : Fin 2 → ℝ}

theorem inv217 (ha : ρ 0 ≠ 0) : evalR invTerm ρ = some (1 / ρ 0) :=
  R.inv_ok (strictVal_evalR ρ) (evalR_var 0) ha

theorem div331 (hb : ρ 1 ≠ 0) : evalR divTerm ρ = some (ρ 0 / ρ 1) :=
  R.quotient_ok (strictVal_evalR ρ)
    (R.natural (strictVal_evalR ρ) (evalR_var 0))
    (R.natural (strictVal_evalR ρ) (evalR_var 1)) hb

theorem log439 (ha : 0 < ρ 0) (hne : ρ 0 ≠ 1) (hb : 0 < ρ 1) :
    evalR baseTerm ρ = some (Real.logb (ρ 0) (ρ 1)) := by
  have H := strictVal_evalR ρ
  exact R.quotient_ok H (R.logpair H (evalR_var 1) hb)
    (R.logpair H (evalR_var 0) ha) (Real.log_ne_zero.mpr ⟨ha.ne', hne, by linarith⟩)

theorem power161 (ha : 0 < ρ 0) : evalR powTerm ρ = some (ρ 0 ^ ρ 1) := by
  have H := strictVal_evalR ρ
  rw [Real.rpow_def_of_pos ha,mul_comm]
  exact val_E H (R.times_ok H (R.natural H (evalR_var 1)) (R.logpair H (evalR_var 0) ha))

theorem sqrt81 (ha : 0 < ρ 0) : evalR sqrtTerm ρ = some (Real.sqrt (ρ 0)) :=
  R.root_ok (strictVal_evalR ρ) (evalR_var 0) ha

theorem sqrt81ext (ha : 0 ≤ ρ 0) :
    evalE sqrtTerm ρ = some (Real.sqrt (ρ 0) : EReal) := by
  rcases ha.eq_or_lt with he|hp
  · have hx : evalE x ρ = some ((0 : ℝ) : EReal) := by rw [x,evalE_var,he]
    have h1 := R.first_ok (strictVal_evalE ρ)
    have h2 : evalE (eml one x) ρ = some ⊤ := by
      rw [evalE_eml evalE_one hx,emlE_right_zero]
    have h3 : evalE (gap (logged x)) ρ = some ⊤ := by
      change evalE (eml (L x) x) ρ = _
      rw [evalE_eml (evalE_L_zero hx) hx,emlE_right_zero]
    have h4 : evalE (eml one (gap (logged x))) ρ = some ⊥ := by
      rw [evalE_eml evalE_one h3,emlE_coe_top]
    have h5 : evalE (halfLog x) ρ = some ⊥ := evalE_F1b_top h1 h2
    have h6 : evalE (halfLog (gap (logged x))) ρ = some ⊤ := evalE_F1b_bot h1 h4
    have h7 : evalE (F1b (halfLog x) (E (halfLog (gap (logged x))))) ρ = some ⊥ := by
      rw [F1b,evalE_eml h5 (evalE_E_top (evalE_E_top h6)),emlE_bot_top]
    rw [← he,Real.sqrt_zero]
    exact evalE_E_bot h7
  · exact evalE_of_evalR (sqrt81 hp)
end Nems
