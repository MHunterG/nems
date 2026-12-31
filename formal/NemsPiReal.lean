import Reference
import Mathlib.FieldTheory.AlgebraicClosure
import Mathlib.RingTheory.AlgebraicIndependent.TranscendenceBasis
import Mathlib.FieldTheory.IntermediateField.Adjoin.Algebra

/- The Schanuel bound is an explicit hypothesis, not an axiom or a numerical test.
   Its type matches OAI.NumberTheory.Transcendence.schanuel. -/
namespace Nems.PiReal
open Complex EML IntermediateField
open scoped IntermediateField.algebraAdjoinAdjoin
noncomputable section

def SchanuelBound : Prop := ∀ (n : ℕ) (z : Fin n → ℂ), LinearIndependent ℚ z →
    (n : Cardinal) ≤ Algebra.trdeg ℚ (IntermediateField.adjoin ℚ
      (Set.range z ∪ Set.range (Complex.exp ∘ z)))

private lemma simple (K : IntermediateField ℚ ℂ) (w : ℂ) : Algebra.trdeg K (K⟮w⟯) ≤ 1 := by
  rw [← trdeg_add_eq K (Algebra.adjoin K ({w} : Set ℂ)),
    trdeg_eq_zero (R:=↥(Algebra.adjoin K ({w} : Set ℂ))) (A:=↥K⟮w⟯), add_zero]
  let deg (S : Subalgebra K ℂ) := Algebra.trdeg K S
  change deg (Algebra.adjoin K ({w} : Set ℂ)) ≤ 1
  rw [Algebra.adjoin_singleton_eq_range_aeval]
  unfold deg
  simpa using trdeg_le_of_surjective (Polynomial.aeval (R:=↥K) w).rangeRestrict
    (AlgHom.rangeRestrict_surjective _)

/-- We charge one generator for each new independent real exponential argument. -/
private structure Stage where
  n : ℕ
  z : Fin n → ℂ
  lin : LinearIndependent ℚ z
  reals : ∀ i, (z i).im = 0
  K : IntermediateField ℚ ℂ
  budget : Algebra.trdeg ℚ K ≤ n
  pair : ∀ i, z i ∈ algebraicClosure K ℂ ∧ exp (z i) ∈ algebraicClosure K ℂ

private def Stage.cl (s : Stage) : IntermediateField ℚ ℂ :=
  (algebraicClosure s.K ℂ).restrictScalars ℚ

private def start : Stage where
  n := 0
  z := Fin.elim0
  lin := linearIndependent_empty_type
  reals := fun i => Fin.elim0 i
  K := ⊥
  budget := by simp [trdeg_eq_zero]
  pair := fun i => Fin.elim0 i

private lemma closedPow (s : Stage) {x : ℂ} {n : ℕ} (hn : 0 < n) (h : x ^ n ∈ s.cl) :
    x ∈ s.cl :=
  mem_algebraicClosure_iff.mpr (IsAlgebraic.of_pow hn
    (mem_algebraicClosure_iff.mp (show x ^ n ∈ algebraicClosure s.K ℂ from h)))

private lemma inSpan (s : Stage) {t : ℂ} (ht : t ∈ Submodule.span ℚ (Set.range s.z)) :
    t ∈ s.cl ∧ exp t ∈ s.cl ∧ t.im = 0 := by
  induction ht using Submodule.span_induction with
  | mem x hx =>
    obtain ⟨i,rfl⟩ := hx
    exact ⟨(s.pair i).1, (s.pair i).2, s.reals i⟩
  | zero => simp
  | add x y _ _ hx hy =>
    rw [exp_add, add_im,hx.2.2,hy.2.2,add_zero]
    exact ⟨s.cl.add_mem hx.1 hy.1, s.cl.mul_mem hx.2.1 hy.2.1,rfl⟩
  | smul q x _ hx =>
    refine ⟨s.cl.smul_mem hx.1, closedPow s q.den_pos ?_, ?_⟩
    · have hq : (q.den : ℂ) * (q : ℂ) = q.num := by exact_mod_cast q.den_mul_eq_num
      rw [← exp_nat_mul, Rat.smul_def, ← mul_assoc, hq, exp_int_mul]
      exact zpow_mem hx.2.1 _
    · simp [Rat.smul_def,mul_im,hx.2.2]

private lemma step (s : Stage) (t : ℂ) (ht : t.im = 0) (h : t ∈ s.cl ∨ exp t ∈ s.cl) :
    ∃ r : Stage, s.cl ≤ r.cl ∧ t ∈ r.cl ∧ exp t ∈ r.cl := by
  by_cases dep : t ∈ Submodule.span ℚ (Set.range s.z)
  · exact ⟨s,le_rfl,(inSpan s dep).1,(inSpan s dep).2.1⟩
  classical
  let w := if t ∈ s.cl then exp t else t
  let J := (s.K⟮w⟯).restrictScalars ℚ
  have grow : s.cl ≤ (algebraicClosure J ℂ).restrictScalars ℚ := by
    intro x hx
    change x ∈ algebraicClosure (s.K⟮w⟯) ℂ
    exact mem_algebraicClosure_iff.mpr
      ((mem_algebraicClosure_iff.mp (show x ∈ algebraicClosure s.K ℂ from hx)).tower_top _)
  have hw : w ∈ (algebraicClosure J ℂ).restrictScalars ℚ :=
    (algebraicClosure J ℂ).algebraMap_mem ⟨w,mem_adjoin_simple_self s.K w⟩
  have hw' : t ∈ (algebraicClosure J ℂ).restrictScalars ℚ ∧
      exp t ∈ (algebraicClosure J ℂ).restrictScalars ℚ := by
    by_cases h' : t ∈ s.cl
    · exact ⟨grow h',by simpa [w,h'] using hw⟩
    · exact ⟨by simpa [w,h'] using hw,grow (h.resolve_left h')⟩
  refine ⟨⟨s.n+1, Fin.cons t s.z, s.lin.finCons dep, ?_, J, ?_, ?_⟩,grow,hw'⟩
  · intro i
    cases i using Fin.cases with
    | zero => simpa using ht
    | succ i => simpa using s.reals i
  · change Algebra.trdeg ℚ (s.K⟮w⟯) ≤ _
    rw [← trdeg_add_eq ℚ s.K, Nat.cast_add, Nat.cast_one]
    exact add_le_add s.budget (simple s.K w)
  · intro i
    cases i using Fin.cases with
    | zero => exact hw'
    | succ i => exact ⟨grow (s.pair i).1, grow (s.pair i).2⟩

private lemma exclude (bound : SchanuelBound) (s : Stage) : (Real.pi : ℂ) ∉ s.cl := by
  intro hp
  have hi : I ∈ s.cl := by
    apply closedPow s (by decide : 0 < 2)
    rw [I_sq]; exact s.cl.neg_mem (one_mem _)
  have hnot : (Real.pi : ℂ)*I ∉ Submodule.span ℚ (Set.range s.z) := by
    intro hx
    have := (inSpan s hx).2.2
    simp at this
  let v : Fin (s.n+1) → ℂ := Fin.cons ((Real.pi : ℂ)*I) s.z
  have hv : ∀ i, v i ∈ s.cl ∧ exp (v i) ∈ s.cl := by
    intro i
    cases i using Fin.cases with
    | zero =>
      simp only [v,Fin.cons_zero,exp_pi_mul_I]
      exact ⟨s.cl.mul_mem hp hi, s.cl.neg_mem (one_mem _)⟩
    | succ i => exact s.pair i
  have sub : IntermediateField.adjoin ℚ (Set.range v ∪ Set.range (exp ∘ v)) ≤ s.cl := by
    apply adjoin_le_iff.mpr
    rintro _ (⟨i,rfl⟩|⟨i,rfl⟩)
    · exact (hv i).1
    · exact (hv i).2
  have hdeg : Algebra.trdeg ℚ s.cl ≤ (s.n : Cardinal) := by
    change Algebra.trdeg ℚ (algebraicClosure s.K ℂ) ≤ _
    rw [← trdeg_add_eq ℚ s.K, trdeg_eq_zero (R:=↥s.K) (A:=↥(algebraicClosure s.K ℂ)),add_zero]
    exact s.budget
  have bad := (bound _ v (s.lin.finCons hnot)).trans
    ((trdeg_le_of_injective (inclusion sub) (inclusion_injective sub)).trans hdeg)
  have : s.n+1 ≤ s.n := by exact_mod_cast bad
  exact Nat.not_succ_le_self _ this

/-- Real constants formed without variables or named inputs other than one. -/
private inductive Built : ℝ → Prop where
  | one : Built 1
  | sub {x y : ℝ} : Built x → Built y → Built (x-y)
  | exponential {x : ℝ} : Built x → Built (Real.exp x)
  | logarithm {x : ℝ} : Built x → 0 < x → Built (Real.log x)

private lemma build {x : ℝ} (h : Built x) (s : Stage) :
    ∃ r : Stage, s.cl ≤ r.cl ∧ (x : ℂ) ∈ r.cl := by
  induction h generalizing s with
  | one => exact ⟨s,le_rfl,by simp⟩
  | sub _ _ ih ih' =>
    obtain ⟨u,hu,hx⟩ := ih s
    obtain ⟨v,hv,hy⟩ := ih' u
    exact ⟨v,hu.trans hv,by rw [ofReal_sub]; exact v.cl.sub_mem (hv hx) hy⟩
  | @exponential x _ ih =>
    obtain ⟨u,hu,hx⟩ := ih s
    obtain ⟨v,hv,_,he⟩ := step u x (ofReal_im _) (Or.inl hx)
    exact ⟨v,hu.trans hv,by rwa [ofReal_exp]⟩
  | @logarithm x _ hp ih =>
    obtain ⟨u,hu,hx⟩ := ih s
    have hl : exp (↑(Real.log x) : ℂ) ∈ u.cl := by rwa [← ofReal_exp,Real.exp_log hp]
    obtain ⟨v,hv,ht,_⟩ := step u _ (ofReal_im _) (Or.inr hl)
    exact ⟨v,hu.trans hv,ht⟩

private lemma builtZero : Built 0 := by simpa using Built.sub Built.one Built.one

private lemma builtNode {p q r : EReal} (hp : Built p.toReal) (hq : Built q.toReal)
    (h : emlE p q = some r) : Built r.toReal := by
  by_cases hn : q < 0
  · rw [emlE_neg hn] at h; contradiction
  by_cases hz : q = 0
  · simp [emlE,hz] at h
    subst r; simpa using builtZero
  by_cases ht : q = ⊤
  · subst q
    by_cases hpt : p = ⊤
    · simp [emlE,hpt] at h
    · simp [emlE,hpt] at h
      subst r; simpa using builtZero
  have pos := EReal.toReal_pos (lt_of_le_of_ne (le_of_not_gt hn) (Ne.symm hz)) ht
  have hl := Built.logarithm hq pos
  by_cases hpt : p = ⊤
  · simp [emlE, hn, hz, ht, hpt] at h
    subst r; simpa using builtZero
  by_cases hpb : p = ⊥
  · simp [emlE,hn,hz,ht,hpb] at h
    subst r; simpa using Built.sub builtZero hl
  simp only [emlE,ite_eq_right hn,ite_eq_right hz,ite_eq_right ht,ite_eq_right hpt,ite_eq_right hpb,Option.some.injEq] at h
  subst r; rw [EReal.toReal_coe]; exact Built.sub (Built.exponential hp) hl

private lemma builtEval {t : Term 0} {ρ : Fin 0 → ℝ} {x : EReal}
    (h : evalE t ρ = some x) : Built x.toReal := by
  induction t generalizing x with
  | one => rw [evalE_one,Option.some.injEq] at h; subst x; simpa using Built.one
  | var i => exact Fin.elim0 i
  | eml a b ia ib =>
    cases ha : evalE a ρ with
    | none => rw [evalE_eml_undef_left ha] at h; contradiction
    | some p =>
      cases hb : evalE b ρ with
      | none => rw [evalE_eml_undef_right hb] at h; contradiction
      | some q =>
        rw [evalE_eml ha hb] at h
        exact builtNode (ia ha) (ib hb) h

/-- Conditional exclusion, including every finite result of extended-real evaluation. -/
theorem noExtendedPi (bound : SchanuelBound) (t : Term 0) (ρ : Fin 0 → ℝ) :
    evalE t ρ ≠ some (Real.pi : EReal) := by
  intro h
  have bp : Built Real.pi := by simpa using builtEval h
  obtain ⟨s,_,hp⟩ := build bp start
  exact exclude bound s hp

theorem noRealPi (bound : SchanuelBound) (t : Term 0) (ρ : Fin 0 → ℝ) :
    evalR t ρ ≠ some Real.pi :=
  fun h => noExtendedPi bound t ρ (evalE_of_evalR h)

end
end Nems.PiReal
