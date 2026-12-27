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
