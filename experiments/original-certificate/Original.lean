import Std

/-! The score vector is the floor of the untouched logits in ticks.
    Local error obligations concern *one* row of the original block.
    No bound on the unobserved final margin and no contraction are assumed. -/

namespace Original

abbrev Scores (ι : Type) := ι → Int

/-- The same upward divisions as the executable gate. -/
def hidden (a t l : Int) : Int :=
  (65536 * (a+t) + l*a + 131071) / 131072 + 66

def logits (a t l g : Int) : Int :=
  (g * hidden a t l + 65535) / 65536 + 66

/-- In order: attention error, FF remainder and gain, readout gain.
    Numbers are integer ticks, gains are also scaled by 65536. -/
structure Budget where
  a : Int
  t : Int
  l : Int
  g : Int
  hl : 0 ≤ l
  hg : 0 ≤ g

/-- The bridge to the numerical backend. ea, ef and eh are ceilings of
    errors, *not* the computed radii. No final winner occurs in the bridge. -/
structure Local {ι : Type} (b : Budget) (center actual : Scores ι) where
  ea : Int
  ef : Int
  eh : Int
  attention : ea ≤ b.a
  feed : 65536 * ef ≤ 65536 * b.t + b.l * ea
  mix : 2 * eh ≤ ea + ef + 132
  read : ∀ i, 65536 * (actual i - center i) ≤ b.g * eh + 65536 * 66 ∧
              65536 * (center i - actual i) ≤ b.g * eh + 65536 * 66

variable {ι : Type} {b : Budget} {center actual : Scores ι}

theorem hidden_bound (p : Local b center actual) :
    p.eh ≤ hidden b.a b.t b.l := by
  have h := Int.mul_le_mul_of_nonneg_left p.attention b.hl
  have ha := p.attention
  have hf := p.feed
  have hm := p.mix
  unfold hidden
  omega

/-- A bound on this transition at the query token. No global Banach
    contraction, or contraction on other inputs, follows. -/
theorem query_contracts (p : Local b center actual)
    (move offset previous : Int)
    (triangle : move ≤ offset + p.eh)
    (test : offset + hidden b.a b.t b.l < previous) :
    move < previous := by
  have := hidden_bound p
  omega

theorem encloses (p : Local b center actual) (i : ι) :
    actual i ≤ center i + logits b.a b.t b.l b.g ∧
    center i ≤ actual i + logits b.a b.t b.l b.g := by
  have h := Int.mul_le_mul_of_nonneg_left (hidden_bound p) b.hg
  have hr := p.read i
  unfold logits
  omega

def Wins (z : Scores ι) (i : ι) : Prop := ∀ j, j ≠ i → z j < z i

theorem preserve (p : Local b center actual) (i : ι) (runner : Int)
    (other : ∀ j, j ≠ i → center j ≤ runner)
    (gap : runner + 2 * logits b.a b.t b.l b.g < center i) :
    Wins actual i := by
  intro j hj
  have := other j hj
  have := encloses p i
  have := encloses p j
  omega

/-- Only accepted rows require a witness. Ties and rejected rows use
    the original suffix, including its original tie convention. -/
theorem dispatch (pick : ι) (accept : Bool) (reference : ι)
    (consistent : Wins actual pick → reference = pick)
    (proof : accept = true → ∃ b : Budget, Nonempty (Local b center actual) ∧
      ∃ runner : Int, (∀ j, j ≠ pick → center j ≤ runner) ∧
        runner + 2 * logits b.a b.t b.l b.g < center pick) :
    (if accept then pick else reference) = reference := by
  by_cases h : accept = true
  · obtain ⟨_, ⟨p⟩, r, others, gap⟩ := proof h
    simp [h, consistent (preserve p pick r others gap)]
  · simp [h]

/-- Normalization identity in squared-distance units. The cross term
    is twice the inner product. The difference is the squared radial gap. -/
theorem radial (r s cross : Int) :
    2*r*s - cross ≤ r*r + s*s - cross := by
  have hs : 0 ≤ (r-s)*(r-s) := by
    rcases Int.le_total s r with h | h
    · exact Int.mul_nonneg (by omega) (by omega)
    · have := Int.mul_nonneg (show 0 ≤ s-r by omega) (show 0 ≤ s-r by omega)
      rw [show r-s = -(s-r) by omega, Int.neg_mul_neg]
      exact this
  rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm s r] at hs
  rw [Int.mul_assoc]
  omega

/-- Scalar projection of the attention remainder after subtracting the
    surrogate barycenter. A pair stores (signed remainder, absolute budget). -/
def totals : List (Int × Int) → Int × Int
  | [] => (0,0)
  | (x,r)::xs => (x + (totals xs).1, r + (totals xs).2)

theorem summed (xs : List (Int × Int))
    (h : ∀ p ∈ xs, -p.2 ≤ p.1 ∧ p.1 ≤ p.2) :
    -(totals xs).2 ≤ (totals xs).1 ∧ (totals xs).1 ≤ (totals xs).2 := by
  induction xs with
  | nil => simp [totals]
  | cons x xs ih =>
    have hx := h x (by simp)
    have rest := ih (fun p hp => h p (by simp [hp]))
    simp only [totals]
    omega

/-- The denominator cannot amplify the absolute budget once it is at
    least the reference mass. All quantities may be in common integer units. -/
theorem barycentric (xs : List (Int × Int)) {d mass change : Int}
    (hd : mass ≤ d) (hm : 0 < mass)
    (h : ∀ p ∈ xs, -p.2 ≤ p.1 ∧ p.1 ≤ p.2)
    (cancel : d * change = (totals xs).1) :
    -(totals xs).2 ≤ mass * change ∧ mass * change ≤ (totals xs).2 := by
  have hs := summed xs h
  rcases Int.le_total 0 change with hp | hn
  · have := Int.mul_le_mul_of_nonneg_right hd hp
    have := Int.mul_nonneg (show 0 ≤ mass by omega) hp
    omega
  · have := Int.mul_le_mul_of_nonneg_right hd (show 0 ≤ -change by omega)
    have := Int.mul_nonneg (show 0 ≤ mass by omega) (show 0 ≤ -change by omega)
    simp only [Int.mul_neg] at *
    omega

/-- If an interval fails the strict test, the coordinate box alone
    cannot rule out a tie or reversal against that competitor. -/
theorem sharp (z : Scores ι) (i j : ι) (ne : j ≠ i)
    {r : Int} (hr : 0 ≤ r) (fail : z i ≤ z j + 2*r) :
    ∃ y : Scores ι, (∀ k, z k - r ≤ y k ∧ y k ≤ z k + r) ∧ y i ≤ y j := by
  classical
  refine ⟨fun k => if k = i then z k - r else z k + r, ?_, ?_⟩
  · intro k
    by_cases h : k = i <;> simp [h] <;> omega
  · simp [ne]
    omega

end Original

#print axioms Original.hidden_bound
#print axioms Original.query_contracts
#print axioms Original.encloses
#print axioms Original.preserve
#print axioms Original.dispatch
#print axioms Original.radial
#print axioms Original.barycentric
#print axioms Original.sharp
