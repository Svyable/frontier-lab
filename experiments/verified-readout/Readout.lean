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

namespace Readout

/-- Binary observation tree. The two continuations are observed after paying advance. -/
inductive Tree (n : Nat) where
  | finish (cost : Nat)
  | node (frame : Frame n) (exitFee advance : Nat) (left right : Tree n)

variable {n : Nat}

/-- Worst cost of an admissible adaptive policy. Leaves run the exact model. -/
inductive Attains : Tree n → Nat → Prop
  | finish (c) : Attains (.finish c) c
  | exitNow {x : Frame n} {fee step l r} : ready x = true →
      Attains (.node x fee step l r) fee
  | wait {x : Frame n} {fee step l r a b} : Attains l a → Attains r b →
      Attains (.node x fee step l r) (step + max a b)

/-- Minimax cost and whether to exit now. Prefer a certified exit on a tie. -/
def quote : Tree n → Nat × Bool
  | .finish c => (c, false)
  | .node x fee step l r =>
    let next := step + max (quote l).1 (quote r).1
    if ready x && decide (fee ≤ next) then (fee,true) else (next,false)

theorem attainable (t : Tree n) : Attains t (quote t).1 := by
  induction t with
  | finish c => exact .finish c
  | node x fee step l r hl hr =>
    rw [quote]
    split
    next h => exact .exitNow ((Bool.and_eq_true _ _).mp h).1
    next => exact .wait hl hr

theorem optimal {t : Tree n} {c : Nat} (h : Attains t c) : (quote t).1 ≤ c := by
  induction h with
  | finish => exact Nat.le_refl _
  | exitNow hx =>
    simp only [quote, hx, Bool.true_and, decide_eq_true_eq]
    split <;> dsimp only <;> omega
  | wait _ _ hl hr =>
    simp only [quote, Bool.and_eq_true, decide_eq_true_eq]
    split <;> dsimp only <;> omega

theorem budget_iff (t : Tree n) (budget : Nat) :
    (∃ c, Attains t c ∧ c ≤ budget) ↔ (quote t).1 ≤ budget := by
  constructor
  · rintro ⟨_, h, le⟩
    exact Nat.le_trans (optimal h) le
  · exact fun le => ⟨_, attainable t, le⟩

/-- A safe label can still be too expensive to emit at this checkpoint. -/
theorem exit_iff (x : Frame n) (fee step : Nat) (l r : Tree n) :
    (quote (.node x fee step l r)).2 = true ↔
      ready x = true ∧ fee ≤ step + max (quote l).1 (quote r).1 := by
  simp only [quote, Bool.and_eq_true, decide_eq_true_eq]
  split <;> simp_all

end Readout

namespace Readout

/-- Integer masses on terminal scenarios encode a finite rational probability law.
All costs below are numerators relative to the same total mass. -/
inductive Scenarios (n : Nat) where
  | leaf (weight cost : Nat)
  | test (x : Frame n) (fee step : Nat) (left right : Scenarios n)

namespace Scenarios
variable {n : Nat}

def mass : Scenarios n → Nat
  | .leaf w _ => w
  | .test _ _ _ l r => l.mass + r.mass

def forget : Scenarios n → Tree n
  | .leaf _ c => .finish c
  | .test x f s l r => .node x f s l.forget r.forget

/-- An admissible policy pays at the current node before observing the next branch. -/
inductive Total : Scenarios n → Nat → Prop
  | leaf (w c) : Total (.leaf w c) (w*c)
  | exitNow {x : Frame n} {f s l r} : ready x = true →
      Total (.test x f s l r) ((l.mass + r.mass)*f)
  | wait {x : Frame n} {f s l r a b} : Total l a → Total r b →
      Total (.test x f s l r) ((l.mass + r.mass)*s + a + b)

def expected : Scenarios n → Nat × Bool
  | .leaf w c => (w*c,false)
  | .test x f s l r =>
    let m := l.mass + r.mass
    let later := m*s + l.expected.1 + r.expected.1
    if ready x && decide (m*f ≤ later) then (m*f,true) else (later,false)

theorem realized (t : Scenarios n) : Total t t.expected.1 := by
  induction t with
  | leaf w c => exact .leaf w c
  | test x f s l r hl hr =>
    rw [expected]
    split
    next h => exact .exitNow ((Bool.and_eq_true _ _).mp h).1
    next => exact .wait hl hr

theorem minimum {t : Scenarios n} {a} (h : Total t a) : t.expected.1 ≤ a := by
  induction h with
  | leaf => exact Nat.le_refl _
  | exitNow hx =>
    simp only [expected, hx, Bool.true_and, decide_eq_true_eq]
    split <;> dsimp only <;> omega
  | wait _ _ hl hr =>
    simp only [expected, Bool.and_eq_true, decide_eq_true_eq]
    split <;> dsimp only <;> omega

theorem exit_threshold (x : Frame n) (f s : Nat) (l r : Scenarios n) :
    (test x f s l r).expected.2 = true ↔ ready x = true ∧
      (l.mass + r.mass)*f ≤ (l.mass + r.mass)*s + l.expected.1 + r.expected.1 := by
  simp only [expected, Bool.and_eq_true, decide_eq_true_eq]
  split <;> simp_all

/-- The optimal expected cost is bounded by the original minimax quote. -/
theorem le_worst (t : Scenarios n) : t.expected.1 ≤ t.mass * (quote t.forget).1 := by
  induction t with
  | leaf => exact Nat.le_refl _
  | test x f s l r hl hr =>
    rw [forget, quote]
    split
    next h => exact minimum (.exitNow ((Bool.and_eq_true _ _).mp h).1)
    next =>
      let m := max (quote l.forget).1 (quote r.forget).1
      have a : l.expected.1 ≤ l.mass * m := Nat.le_trans hl
        (Nat.mul_le_mul_left _ (Nat.le_max_left _ _))
      have b : r.expected.1 ≤ r.mass * m := Nat.le_trans hr
        (Nat.mul_le_mul_left _ (Nat.le_max_right _ _))
      refine Nat.le_trans (minimum (.wait (realized l) (realized r))) ?_
      change _ ≤ (l.mass + r.mass) * (s + m)
      rw [Nat.mul_add, Nat.add_mul _ _ m]
      omega

end Scenarios
end Readout

namespace Readout.Robust

/-- At this observation the left probability can be k/d for lo ≤ k ≤ hi. -/
structure Band where
  lo : Nat
  hi : Nat
  d : Nat
  ordered : lo ≤ hi
  bounded : hi ≤ d
  positive : 0 < d

def mix (b : Band) (k a c : Nat) := k*a + (b.d-k)*c
def adversary (b : Band) (a c : Nat) := if c ≤ a then b.hi else b.lo
def risk (b : Band) (a c : Nat) := mix b (adversary b a c) a c

theorem endpoint (b : Band) (a c : Nat) :
    b.lo ≤ adversary b a c ∧ adversary b a c ≤ b.hi ∧
    ∀ k, b.lo ≤ k → k ≤ b.hi → mix b k a c ≤ risk b a c := by
  have h := b.ordered
  have u := b.bounded
  refine ⟨by unfold adversary; split <;> omega, by unfold adversary; split <;> omega, ?_⟩
  intro k hk hu
  unfold risk adversary mix
  split
  next le =>
    have step := Nat.mul_le_mul_left (b.hi-k) le
    rw [show b.d-k = (b.d-b.hi)+(b.hi-k) by omega, Nat.add_mul]
    have eq := Nat.add_mul k (b.hi-k) a
    rw [show k+(b.hi-k) = b.hi by omega] at eq
    omega
  next gt =>
    have step := Nat.mul_le_mul_left (k-b.lo) (show a ≤ c by omega)
    rw [show b.d-b.lo = (b.d-k)+(k-b.lo) by omega, Nat.add_mul]
    have eq := Nat.add_mul b.lo (k-b.lo) a
    rw [show b.lo+(k-b.lo) = k by omega] at eq
    omega

theorem risk_mono (b : Band) {a c x y : Nat} (ha : a ≤ x) (hc : c ≤ y) :
    risk b a c ≤ risk b x y := by
  obtain ⟨l,u,_⟩ := endpoint b a c
  exact Nat.le_trans (Nat.add_le_add (Nat.mul_le_mul_left _ ha)
    (Nat.mul_le_mul_left _ hc)) ((endpoint b x y).2.2 _ l u)

/-- Separate bands at each node model rectangular uncertainty. -/
inductive Experiment (n : Nat) where
  | leaf (cost : Nat)
  | node (x : Frame n) (band : Band) (fee step : Nat) (l r : Experiment n)

variable {n : Nat}

def scale : Experiment n → Nat
  | .leaf _ => 1
  | .node _ b _ _ l r => b.d * scale l * scale r

theorem scale_pos (t : Experiment n) : 0 < scale t := by
  induction t with
  | leaf => exact Nat.zero_lt_one
  | node _ b _ _ _ _ hl hr => exact Nat.mul_pos (Nat.mul_pos b.positive hl) hr

/-- Cost numerator for a policy, with a fresh worst-case choice at every node. -/
inductive Cost : Experiment n → Nat → Prop
  | leaf (c) : Cost (.leaf c) c
  | exitNow {x : Frame n} {b f s l r} : ready x = true →
      Cost (.node x b f s l r) (scale (.node x b f s l r) * f)
  | wait {x : Frame n} {b f s l r a c} : Cost l a → Cost r c →
      Cost (.node x b f s l r) (scale (.node x b f s l r)*s +
        risk b (a * scale r) (c * scale l))

def solve : Experiment n → Nat × Bool
  | .leaf c => (c,false)
  | .node x b f s l r =>
    let m := scale (.node x b f s l r)
    let later := m*s + risk b ((solve l).1 * scale r) ((solve r).1 * scale l)
    if ready x && decide (m*f ≤ later) then (m*f,true) else (later,false)

theorem attained (t : Experiment n) : Cost t (solve t).1 := by
  induction t with
  | leaf c => exact .leaf c
  | node x b f s l r hl hr =>
    rw [solve]
    split
    next h => exact .exitNow ((Bool.and_eq_true _ _).mp h).1
    next => exact .wait hl hr

theorem optimal {t : Experiment n} {v} (h : Cost t v) : (solve t).1 ≤ v := by
  induction h with
  | leaf => exact Nat.le_refl _
  | exitNow hx =>
    simp only [solve,hx,Bool.true_and,decide_eq_true_eq]
    split <;> dsimp only <;> omega
  | @wait x b f s l r a c _ _ hl hr =>
    have := risk_mono b (Nat.mul_le_mul_right (scale r) hl) (Nat.mul_le_mul_right (scale l) hr)
    simp only [solve,Bool.and_eq_true,decide_eq_true_eq]
    split <;> dsimp only <;> omega

end Readout.Robust

namespace Readout.Coupled

/-- Two weighted continuation costs from the same latent scenario. -/
abbrev Scenario := Nat × Nat

def top (f : Scenario → Nat) : List Scenario → Nat
  | [] => 0
  | x::xs => max (f x) (top f xs)

def joint := top (fun x => x.1 + x.2)
def box (xs : List Scenario) := top Prod.fst xs + top Prod.snd xs

theorem top_least (f : Scenario → Nat) (xs : List Scenario) (v : Nat) :
    top f xs ≤ v ↔ ∀ x ∈ xs, f x ≤ v := by
  induction xs with
  | nil => simp [top]
  | cons x xs ih => rw [top,max_le_iff,ih,List.forall_mem_cons]

theorem maximizer (f : Scenario → Nat) (xs : List Scenario) (ne : xs ≠ []) :
    ∃ x ∈ xs, f x = top f xs := by
  induction xs with
  | nil => contradiction
  | cons x xs ih =>
    rw [top]
    by_cases h : top f xs ≤ f x
    · exact ⟨x,List.mem_cons_self,(max_eq_left h).symm⟩
    · have hn : xs ≠ [] := by intro he; subst xs; simp [top] at h
      obtain ⟨y,hy,e⟩ := ih hn
      exact ⟨y,List.mem_cons_of_mem _ hy,by rw [max_eq_right (by omega),e]⟩

theorem bounded (xs : List Scenario) (x : Scenario) (h : x ∈ xs) :
    x.1 ≤ top Prod.fst xs ∧ x.2 ≤ top Prod.snd xs :=
  ⟨(top_least _ _ _).mp le_rfl x h, (top_least _ _ _).mp le_rfl x h⟩

theorem box_bound (xs : List Scenario) : joint xs ≤ box xs := by
  apply (top_least _ _ _).mpr
  intro x hx
  exact Nat.add_le_add (bounded xs x hx).1 (bounded xs x hx).2

/-- The excess equals the minimum sum of coordinate shortfalls. -/
def slack (xs : List Scenario) (x : Scenario) :=
  (top Prod.fst xs - x.1) + (top Prod.snd xs - x.2)

theorem gap (xs : List Scenario) (ne : xs ≠ []) :
    (∃ x ∈ xs, slack xs x = box xs - joint xs) ∧
      ∀ x ∈ xs, box xs - joint xs ≤ slack xs x := by
  constructor
  · obtain ⟨x,hx,e⟩ := maximizer (fun x => x.1 + x.2) xs ne
    change x.1 + x.2 = joint xs at e
    have := bounded xs x hx
    exact ⟨x,hx,by unfold slack box; omega⟩
  · intro x hx
    have ht : x.1 + x.2 ≤ joint xs :=
      (top_least (fun y => y.1+y.2) xs _).mp le_rfl x hx
    unfold box slack
    omega

theorem exact_iff (xs : List Scenario) (ne : xs ≠ []) :
    box xs = joint xs ↔ ∃ x ∈ xs, x.1 = top Prod.fst xs ∧ x.2 = top Prod.snd xs := by
  constructor
  · intro eq
    obtain ⟨x,hx,s⟩ := (gap xs ne).1
    have := bounded xs x hx
    unfold slack at s
    exact ⟨x,hx,by omega⟩
  · rintro ⟨x,hx,a,b⟩
    have le := (gap xs ne).2 x hx
    have := box_bound xs
    simp [slack,a,b] at le
    omega

/-- True cost incurred by acting on the rectangular approximation. -/
def paid (safe : Bool) (fee forecast actual : Nat) :=
  if safe && decide (fee ≤ forecast) then fee else actual

theorem regret (safe : Bool) (fee : Nat) (xs : List Scenario) :
    paid safe fee (box xs) (joint xs) - paid safe fee (joint xs) (joint xs) =
      if safe && decide (fee ≤ box xs) then fee - joint xs else 0 := by
  have := box_bound xs
  unfold paid
  simp only [Bool.and_eq_true,decide_eq_true_eq]
  cases safe with
  | false => simp
  | true => simp only [true_and]; split_ifs <;> omega

theorem sharp (n : Nat) :
    paid true (2*n) (box [(n,0),(0,n)]) (joint [(n,0),(0,n)]) -
      paid true (2*n) (joint [(n,0),(0,n)]) (joint [(n,0),(0,n)]) = n := by
  rw [regret]
  simp [box,joint,top,two_mul]

end Readout.Coupled
