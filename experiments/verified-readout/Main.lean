import Readout
import Lean.Data.Json
open Lean
structure Input where
  scores : Array Int
  k : Nat
  depth : Nat
  costs? : Option (List Nat)
  scenarios? : Option (List (Nat × Nat))
  deriving FromJson

def main : IO UInt32 := do
  let data ← (← IO.getStdin).getLine
  let .ok (q : Input) := Json.parse data >>= fromJson? | return 2
  if q.depth != 4 && q.depth != 6 then return 2
  let scores := q.scores
  if h : 0 < scores.size then
    let s := fun i : Fin scores.size => scores[i]
    let a := (List.finRange scores.size).foldl
      (fun best i => if s best < s i then i else best) ⟨0,h⟩
    let r := if q.depth == 4 then 3*q.k else q.k
    if let some costs := q.costs? then
      let frame : Readout.Frame scores.size := ⟨s,r,a⟩
      if let some rows := q.scenarios? then
        let [fee] := costs | return 2
        if rows.isEmpty then return 2
        let actual := Readout.Coupled.joint rows
        let approxCost := Readout.Coupled.box rows
        let safe := Readout.ready frame
        let pay := Readout.Coupled.paid safe fee
        let loss := pay approxCost actual - pay actual actual
        let action := if safe && fee ≤ actual then toString a.val else "continue"
        IO.println s!"{actual} {approxCost} {loss} {action}"
        return 0
      if let [fee, step, left, right, lo, hi, d] := costs then
        if hl : lo ≤ hi then
          if hu : hi ≤ d then
            if hd : 0 < d then
              let band : Readout.Robust.Band := ⟨lo,hi,d,hl,hu,hd⟩
              let t := Readout.Robust.Experiment.node frame band fee step (.leaf left) (.leaf right)
              let (num,exitNow) := Readout.Robust.solve t
              let worst := Readout.Robust.adversary band left right
              IO.println s!"{num} {d} {worst} {if exitNow then toString frame.candidate.val else "continue"}"
              return 0
        return 2
      if let [fee, step, left, right, a, b] := costs then
        if a+b == 0 then return 2
        let t := Readout.Scenarios.test frame fee step (.leaf a left) (.leaf b right)
        let (num, exitNow) := t.expected
        IO.println s!"{num} {t.mass} {if exitNow then toString frame.candidate.val else "continue"}"
        return 0
      let [fee, step, left, right] := costs | return 2
      let (cost,exitNow) := Readout.quote (.node frame fee step (.finish left) (.finish right))
      IO.println s!"{cost} {if exitNow then toString a.val else "continue"}"
      return 0
    IO.println (if Readout.stop s r a then toString a.val else "continue")
    return 0
  else return 2
