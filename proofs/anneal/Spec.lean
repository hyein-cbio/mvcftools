module
prelude
public import Trusted.MirSemantics

@[expose] public section
namespace Spec
open Trusted.MirAst Trusted.MirSemantics

def inputs (r v other : Bool) : Query :=
  { args := [.bool r, .bool v, .bool other] }

def expected (v : Bool) : TerminalOut := .returned ⟨.bool v, ⟨[]⟩⟩

noncomputable def lossless (program : Program) : Prop :=
  ∀ r v other : Bool,
    let p := entryProgForBody program 0
    let q := inputs r v other
    SatisfiesPost p q (fun out => out = expected v) ∧
      (¬ Diverges p q) ∧ Behavior p q (expected v)

noncomputable def specs : Specs := ⟨fun _ _ => True, lossless⟩
end Spec
end
