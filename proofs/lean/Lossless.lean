import Init

namespace MVCF

-- A locus can be a (tensor, offset) pair. Width is per locus, not global.
variable {L : Type} {width : L → Nat}

abbrev Model (w : L → Nat) := (i : L) → BitVec (w i)
abbrev Patch (w : L → Nat) :=
  (i : L) → Option (BitVec (w i) × BitVec (w i))

def diff (r v : Model width) : Patch width :=
  fun i => if r i = v i then none else some (r i, v i)

def applyAt (r : Model width) (p : Patch width) (i : L) :
    Option (BitVec (width i)) :=
  match p i with
  | none => some (r i)
  | some (old, alt) =>
    if old = r i ∧ old ≠ alt then some alt else none

theorem sparse (r v : Model width) (i : L) :
    diff r v i = none ↔ r i = v i := by
  by_cases h : r i = v i <;> simp [diff, h]

-- Every coordinate succeeds and is bitwise equal, including NaN payloads.
theorem lossless (r v : Model width) :
    applyAt r (diff r v) = fun i => some (v i) := by
  funext i
  by_cases h : r i = v i <;> simp [applyAt, diff, h]

-- MVCF uses 1-based coordinates while Rust uses 0-based offsets.
theorem position (i : Nat) : (i + 1) - 1 = i := by rfl

#print axioms MVCF.lossless
end MVCF
