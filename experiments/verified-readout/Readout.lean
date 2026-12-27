import IntervalAward

/-! Lowest index wins a tie. A bounded continuation can move the score for
each label by at most the remaining radius, in either direction. -/

namespace Readout
open MathEconLib.Examples.Choice.IntervalAward

def priority (n : Nat) : Fin n ↪ Nat where
  toFun i := n - i.val
  inj' := by intro i j h; dsimp at h; omega

def stop {n : Nat} (s : Fin n → Int) (r : Nat) (a : Fin n) : Bool :=
  certify (priority n) a (fun i => s i - r) (fun i => s i + r) (List.finRange n)

theorem stop_iff {n : Nat} (s : Fin n → Int) (r : Nat) (a : Fin n) :
    stop s r a = true ↔
      ∀ u : Fin n → Int, (∀ i, s i - r ≤ u i ∧ u i ≤ s i + r) →
        ∀ b, u b ≤ u a ∧ (u b = u a → a.val ≤ b.val) := by
  unfold stop
  rw [certify_iff _ _ _ _ _ (by intros; omega)]
  simp only [wins_iff, Set.mem_ofPred_eq, List.mem_finRange, true_implies, true_and]
  have hp (i j : Fin n) : priority n i ≤ priority n j ↔ j.val ≤ i.val := by
    change n - i.val ≤ n - j.val ↔ _
    omega
  simp only [hp]

theorem boundary : stop (n := 2) (fun i => if i.val = 0 then 6 else 0) 3 0 = true ∧
    stop (n := 2) (fun i => if i.val = 0 then 0 else 6) 3 1 = false := by decide
end Readout

namespace Readout

structure Frame (n : Nat) where
  score : Fin n → Int
  radius : Nat
  candidate : Fin n

variable {n : Nat}

def ready (x : Frame n) : Bool := stop x.score x.radius x.candidate

/-- The first certified checkpoint along a realized path. -/
def first (xs : List (Frame n)) := xs.find? ready

theorem earliest {xs : List (Frame n)} {x : Frame n} :
    first xs = some x ↔ ∃ pre post, xs = pre ++ x :: post ∧
      (∀ y ∈ pre, ready y = false) ∧ ready x = true := by
  unfold first
  simp only [List.find?_eq_some_iff_append, Bool.not_eq_true']
  constructor
  · rintro ⟨hx, a, b, hab, ha⟩
    exact ⟨a, b, hab, ha, hx⟩
  · rintro ⟨a, b, hab, ha, hx⟩
    exact ⟨hx, a, b, hab, ha⟩

/-- Each realized checkpoint must cover the final score. No independence assumption. -/
theorem adaptive {xs : List (Frame n)} {x : Frame n} (h : first xs = some x)
    (u : Fin n → Int) (covers : ∀ y ∈ xs, ∀ i,
      y.score i - y.radius ≤ u i ∧ u i ≤ y.score i + y.radius) :
    ∀ b, u b ≤ u x.candidate ∧ (u b = u x.candidate → x.candidate.val ≤ b.val) := by
  obtain ⟨pre, post, rfl, _, hx⟩ := earliest.mp h
  exact (stop_iff _ _ _).mp hx u (covers x (by simp))

/-- A tighter later box preserves a certified label. -/
theorem persist (s t : Fin n → Int) (r d : Nat) (a : Fin n)
    (nested : ∀ i, s i - r ≤ t i - d ∧ t i + d ≤ s i + r)
    (h : stop s r a = true) : stop t d a = true := by
  apply (stop_iff _ _ _).mpr
  intro u hu
  apply (stop_iff _ _ _).mp h u
  intro i
  exact ⟨le_trans (nested i).1 (hu i).1, le_trans (hu i).2 (nested i).2⟩

end Readout
