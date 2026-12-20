import Std

/- Integer top-1 certificates, including an optional readout measurement error.
   The raw proposals can be arbitrary, even adversarial. -/
namespace Margin

abbrev Scores (ι : Type) := ι → Int

def Within {ι} (a b : Scores ι) (r : Int) : Prop :=
  ∀ i, a i - r ≤ b i ∧ b i ≤ a i + r

def Wins {ι} (a : Scores ι) (i : ι) : Prop :=
  ∀ j, j ≠ i → a j < a i

def Clears {ι} (a : Scores ι) (i : ι) (r : Int) : Prop :=
  ∀ j, j ≠ i → a j + 2 * r < a i

theorem chain {ι} {a b c : Scores ι} {s t : Int}
    (h : Within a b s) (g : Within b c t) : Within a c (s+t) := by
  intro i
  have := h i
  have := g i
  omega

theorem preserve {ι} {a b : Scores ι} {i : ι} {r : Int}
    (h : Within a b r) (m : Clears a i r) : Wins b i := by
  intro j hj
  have := h i
  have := h j
  have := m j hj
  omega

/-- Bounds for an unchanged readout need an actual future-step hypothesis. -/
theorem contraction {ι} {a b c observed : Scores ι} {i : ι} {e r s : Int}
    (measurement : Within observed a e) (first : Within a b r)
    (next : Within b c s) (halves : 2*s ≤ r)
    (gap : ∀ j, j ≠ i → observed j + 2*e + 3*r < observed i) : Wins c i := by
  apply preserve (chain (chain measurement first) next)
  intro j hj
  have := gap j hj
  omega

def clip {ι} (a raw : Scores ι) (r : Int) : Scores ι :=
  fun i => max (a i - r) (min (a i + r) (raw i))

theorem clipped {ι} (a raw : Scores ι) {r : Int} (hr : 0 ≤ r) :
    Within a (clip a raw r) r := by
  intro i
  simp only [clip]
  omega

/-- A computable runner-up score only has to upper bound all competitors. -/
theorem runnerUp {ι} {a : Scores ι} {i : ι} {second r : Int}
    (h : ∀ j, j ≠ i → a j ≤ second) (test : second + 2*r < a i) :
    Clears a i r := by
  intro j hj
  have := h j hj
  omega

def full {ι} (a b c : Scores ι) (k : Int) :=
  clip (clip a b (2*k)) c k

/-- At depth four, the two remaining moves have caps 2k and k. -/
theorem early {ι} {a : Scores ι} (b c : Scores ι) {k : Int} (hk : 0 ≤ k)
    {i : ι} (h : Clears a i (3*k)) : Wins (full a b c k) i := by
  apply preserve (chain (clipped a b (r := 2*k) (by omega)) (clipped _ c hk))
  intro j hj
  have := h j hj
  omega

theorem late {ι} (a b c : Scores ι) {k : Int} (hk : 0 ≤ k)
    {i : ι} (h : Clears (clip a b (2*k)) i k) : Wins (full a b c k) i :=
  preserve (clipped _ c hk) h

/-- Full and compact paths may have different later proposals after acceptance.
    On rejection use the exact reference winner, including its tie rule. -/
theorem dispatch {ι} (a b c : Scores ι) {k : Int} (hk : 0 ≤ k)
    (pick : Scores ι → ι) (correct : ∀ z i, Wins z i → pick z = i)
    (i j : ι) (go₄ go₆ : Bool)
    (h₄ : go₄ = true → Clears a i (3*k))
    (h₆ : go₆ = true → Clears (clip a b (2*k)) j k) :
    (if go₄ then i else if go₆ then j else pick (full a b c k)) =
        pick (full a b c k) := by
  by_cases p : go₄ = true
  · simp [p, correct _ _ (early b c hk (h₄ p))]
  · by_cases q : go₆ = true
    · simp [p, q, correct _ _ (late a b c hk (h₆ q))]
    · simp [p, q]

/-- Equality in the margin test permits a tie. -/
theorem boundary :
    let a : Scores Bool := fun i => if i then 6 else 0
    let b : Scores Bool := fun i => if i then 0 else 6
    full a b b 1 true = full a b b 1 false := by decide

/-- The strict threshold is necessary as well as sufficient for a unique
    winner against every possible continuation of this readout. -/
theorem sharp {ι} (a : Scores ι) (i : ι) {k : Int} (hk : 0 ≤ k) :
    Clears a i (3*k) ↔ ∀ b c, Wins (full a b c k) i := by
  constructor
  · intro h b c
    exact early b c hk h
  · classical
    intro h j hj
    let z : Scores ι := fun l => if l = i then a l - 3*k else a l + 3*k
    have wi : clip a z (2*k) i = a i - 2*k := by
      simp only [clip, z, if_pos rfl]
      omega
    have wj : clip a z (2*k) j = a j + 2*k := by
      simp only [clip, z, if_neg hj]
      omega
    have w := h z z j hj
    unfold full at w
    unfold clip at w wi wj
    simp only [z, if_neg hj, if_pos rfl] at w wi wj
    omega

/-- Without a constraint on the suffix, even a constant observed prefix
    and an arbitrarily large positive margin cannot force the same label. -/
theorem unboundedSuffix (m : Int) (hm : 0 < m) :
    ∃ a b c : Scores Bool, Within a b 0 ∧ Clears b true 0 ∧
      b true - b false = m ∧ Wins c false := by
  let a : Scores Bool := fun i => if i then m else 0
  let c : Scores Bool := fun i => if i then 0 else m
  refine ⟨a, a, c, ?_, ?_, ?_, ?_⟩
  · intro i
    omega
  · intro j hj
    cases j <;> simp_all [a]
  · simp [a]
  · intro j hj
    cases j <;> simp_all [c]

end Margin

#print axioms Margin.contraction
#print axioms Margin.runnerUp
#print axioms Margin.dispatch
#print axioms Margin.boundary
#print axioms Margin.sharp
#print axioms Margin.unboundedSuffix
