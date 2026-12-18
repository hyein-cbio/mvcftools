module
prelude
public import Expected
import Anneal.MirWp

namespace Proof
open Trusted.MirAst Trusted.MirSemantics Anneal.MirWp

private theorem total : Spec.lossless Captured.program := by
  intro r v other
  have execution : execProg (entryProgForBody Captured.program 0) 64
      (Spec.inputs r v other) (fun out => out = Spec.expected v) := by
    cases r <;> cases v <;> cases other <;> rfl
  have ⟨post, terminates, out, returned, result⟩ :=
    wellFormed_and_spec_of_wp (entryProgForBody Captured.program 0)
      (Spec.inputs r v other) 64 (fun out => out = Spec.expected v)
      (wpProg_of_execProg execution)
  exact ⟨post, terminates, result ▸ returned⟩

public theorem verify : Expected.claim := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, ?_, total⟩
  intro id body found
  cases id with
  | succ id => cases found
  | zero =>
    have same : Captured.program.bodies[0] = body := Option.some.inj found
    subst body
    refine ⟨found, rfl, ?_⟩
    intro args valid _
    change checkArgsMatch args [.bool, .bool, .bool] = true at valid
    let ⟨a, as₁, eq₁, ha, h₁⟩ := checkArgsMatch_cons_iff.mp valid
    let ⟨b, as₂, eq₂, hb, h₂⟩ := checkArgsMatch_cons_iff.mp h₁
    let ⟨c, as₃, eq₃, hc, h₃⟩ := checkArgsMatch_cons_iff.mp h₂
    let ⟨r, ra⟩ := checkVal_bool_iff.mp ha
    let ⟨v, vb⟩ := checkVal_bool_iff.mp hb
    let ⟨other, oc⟩ := checkVal_bool_iff.mp hc
    rw [eq₁, eq₂, eq₃, checkArgsMatch_nil_iff.mp h₃, ra, vb, oc]
    exact (total r v other).1.1
end Proof
