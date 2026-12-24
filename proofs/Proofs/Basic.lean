import Mathlib

/-!
# Formal statements behind the expert-grafting architecture

Notation used in the paper:
* the expert is `f = o ∘ φ`, with hidden activations `φ x` and output `f x`;
* a *tool interface* lets the rest of the system see only `f x`;
* the *graft* reads `φ x` and writes into the expert's hidden layers.

Everything here is elementary.  The point of formalising it is that the
ceilings we report for tool-calling baselines are theorems, not tuned baselines.
-/

set_option linter.unusedDecidableInType false
set_option linter.unusedSectionVars false

open Finset

namespace Graft

/-! ## 1. Conservative extension: a closed gate leaves the base model unchanged -/

section Preservation

variable {V : Type*} [AddCommGroup V] [Module ℝ V] {Out : Type*}

/-- Upper half of the LLM applied to the residual stream `h` after the bridge
adds the gated expert read-out `g • r`. -/
def fused (upper : V → Out) (g : ℝ) (h r : V) : Out := upper (h + g • r)

/-- With the gate closed the fused model computes exactly the base model,
whatever the expert and the bridge compute. -/
theorem fused_gate_closed (upper : V → Out) (h r : V) :
    fused upper 0 h r = upper h := by
  simp [fused]

/-- Consequently any two bridges/experts agree with each other when the gate is closed. -/
theorem fused_gate_closed_indep (upper : V → Out) (h r r' : V) :
    fused upper 0 h r = fused upper 0 h r' := by
  simp [fused]

end Preservation

/-! ## 2. Interface ceiling: what any system can do if it only sees the expert's output -/

section Interface

variable {X Y Z : Type*} [Fintype X] [DecidableEq X] [DecidableEq Y]

/-- **Interface ceiling.**  `f x` is what the interface exposes about input `x`
(for a tool call: the expert's output).  `ok x z` says answer/action `z` is
acceptable on input `x`.  If, among inputs with `f x = y`, no single answer is
acceptable more than `m y` times, then *every* decoder `D` that sees only `f x`
is right on at most `∑ y, m y` inputs. -/
theorem interface_ceiling (f : X → Y) (ok : X → Z → Prop) [∀ x z, Decidable (ok x z)]
    (m : Y → ℕ)
    (hm : ∀ y z, (univ.filter fun x => f x = y ∧ ok x z).card ≤ m y) (D : Y → Z) :
    (univ.filter fun x => ok x (D (f x))).card ≤ ∑ y ∈ univ.image f, m y := by
  have hsub : (univ.filter fun x => ok x (D (f x))) ⊆
      (univ.image f).biUnion (fun y => univ.filter fun x => f x = y ∧ ok x (D y)) := by
    intro x hx
    simp only [mem_filter, mem_univ, true_and] at hx
    simp only [mem_biUnion, mem_image, mem_univ, true_and, mem_filter]
    exact ⟨f x, ⟨x, rfl⟩, rfl, hx⟩
  calc (univ.filter fun x => ok x (D (f x))).card
      ≤ ((univ.image f).biUnion
          (fun y => univ.filter fun x => f x = y ∧ ok x (D y))).card := card_le_card hsub
    _ ≤ ∑ y ∈ univ.image f, (univ.filter fun x => f x = y ∧ ok x (D y)).card :=
        card_biUnion_le
    _ ≤ ∑ y ∈ univ.image f, m y := sum_le_sum (fun y _ => hm y (D y))

/-- Uniform version: if no answer is acceptable on more than `k` inputs of any
fibre of `f`, a decoder through `f` is right on at most `k * |range f|` inputs. -/
theorem interface_ceiling_uniform (f : X → Y) (ok : X → Z → Prop)
    [∀ x z, Decidable (ok x z)] (k : ℕ)
    (hk : ∀ y z, (univ.filter fun x => f x = y ∧ ok x z).card ≤ k) (D : Y → Z) :
    (univ.filter fun x => ok x (D (f x))).card ≤ k * (univ.image f).card := by
  have h := interface_ceiling f ok (fun _ => k) hk D
  simpa [mul_comm] using h

/-- Fibre decomposition: the number of inputs a decoder `D` gets right is the sum over
exposed values `y` of the number it gets right inside the fibre `f ⁻¹ y`.
(Attainment of the ceiling is `interface_ceiling_attained` in `Proofs/Theory.lean`.) -/
theorem interface_fibre_decomposition (f : X → Y) (ok : X → Z → Prop)
    [∀ x z, Decidable (ok x z)] (D : Y → Z) :
    (univ.filter fun x => ok x (D (f x))).card
      = ∑ y ∈ univ.image f, (univ.filter fun x => f x = y ∧ ok x (D y)).card := by
  rw [← card_biUnion]
  · congr 1
    ext x
    simp only [mem_filter, mem_univ, true_and, mem_biUnion, mem_image]
    constructor
    · intro hx; exact ⟨f x, ⟨x, rfl⟩, rfl, hx⟩
    · rintro ⟨y, -, rfl, hx⟩; exact hx
  · intro y _ y' _ hne
    simp only [Function.onFun]
    rw [Finset.disjoint_left]
    intro x hx hx'
    simp only [mem_filter, mem_univ, true_and] at hx hx'
    exact hne (hx.1.symm.trans hx'.1)

end Interface

/-! ## 3. Where to write: steering at the last layer versus inside the expert -/

section Steering

variable {n d : ℕ}

/-- **Last-layer additive steering is a state-independent logit shift.**
With a linear head `a ↦ W a + b`, adding `s` to the penultimate activation
changes every input's logits by the same vector `W s`. -/
theorem last_layer_additive_is_logit_shift
    (W : Matrix (Fin n) (Fin d) ℝ) (b : Fin n → ℝ) (a s : Fin d → ℝ) :
    W.mulVec (a + s) + b = (W.mulVec a + b) + W.mulVec s := by
  rw [Matrix.mulVec_add]; abel

/-- A constant logit shift can never reorder two actions differently on two
inputs that have the same logits: the steered choice is a function of the
unsteered logits alone. -/
theorem logit_shift_factors_through_logits
    (W : Matrix (Fin n) (Fin d) ℝ) (b : Fin n → ℝ) (a a' s : Fin d → ℝ)
    (h : W.mulVec a + b = W.mulVec a' + b) :
    W.mulVec (a + s) + b = W.mulVec (a' + s) + b := by
  rw [last_layer_additive_is_logit_shift, last_layer_additive_is_logit_shift, h]

/-- **Gain modulation can negate the expert.**  A FiLM write at the penultimate
layer with gain `γ = -2` on every unit and an offset `δ` with `W δ = -2 b`
turns the logits `ℓ` into `-ℓ` on every input: the expert's preference order is
exactly reversed, with no training. -/
theorem film_negates_logits
    (W : Matrix (Fin n) (Fin d) ℝ) (b : Fin n → ℝ) (a δ : Fin d → ℝ)
    (hδ : W.mulVec δ = (-2 : ℝ) • b) :
    W.mulVec ((fun i => a i * (1 + (-2 : ℝ))) + δ) + b = -(W.mulVec a + b) := by
  have h1 : (fun i => a i * (1 + (-2 : ℝ))) = -a := by
    funext i; simp only [Pi.neg_apply]; ring
  rw [h1, Matrix.mulVec_add, Matrix.mulVec_neg, hδ]
  funext i
  simp only [Pi.add_apply, Pi.neg_apply, Pi.smul_apply, smul_eq_mul]
  ring

/-- Reversing the logits turns the expert's favourite action into its least
favourite: if `i` maximises `ℓ` then `i` minimises `-ℓ`... equivalently an action
maximising `-ℓ` minimises `ℓ`. -/
theorem argmax_neg_is_argmin (ℓ : Fin n → ℝ) (i : Fin n)
    (hi : ∀ j, (-ℓ) j ≤ (-ℓ) i) : ∀ j, ℓ i ≤ ℓ j := by
  intro j
  have := hi j
  simp only [Pi.neg_apply] at this
  linarith

end Steering

end Graft
