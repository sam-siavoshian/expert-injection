import Mathlib
import Proofs.Basic

/-!
# Statements with content

* `interface_ceiling_attained`      : an optimal decoder of an interface exists and attains the fibre-wise maximum.
* `generation_preserved`            : closed gate at every generated position ⇒ identical generation, any length.
* `logit_decoder_blind`, `gain_separates`, `kernel_separation` :
    no function of the logits distinguishes two activation vectors that differ only along the kernel of the
    output head; a gain write does.
* `writeLogits_affine`, `write_objective_convex`, `write_dataset_objective_convex_on`, `write_local_min_is_global`, `writeLogits_eq_rehead` :
    logits are affine in a last-layer gain-and-offset write, so every convex loss of the logits is convex in
    the write; the write is a diagonal rescaling of the head plus a logit shift.
* `multi_expert_all_closed`, `multi_expert_single_open` : separately trained bridges do not interfere on any
    prompt where at most one gate is open.
* `hard_gate_optimal`               : the loss-minimising hard gate opens exactly when opening pays for its price.
-/

set_option linter.style.longLine false
set_option linter.style.header false
set_option linter.unusedDecidableInType false
set_option linter.unusedSectionVars false

open Finset

namespace Graft

/-! ## 1. The ceiling is attained -/
section Ceiling
variable {X Y Z : Type*} [Fintype X] [DecidableEq X] [DecidableEq Y]

/-- There is a decoder that is at least as good as every other decoder of the interface `f`,
and the number of inputs it gets right is the sum over exposed values of the best count in each fibre. -/
theorem interface_ceiling_attained [Finite Z] [Nonempty Z] (f : X → Y) (ok : X → Z → Prop)
    [∀ x z, Decidable (ok x z)] :
    ∃ D : Y → Z,
      (∀ D' : Y → Z, (univ.filter fun x => ok x (D' (f x))).card ≤ (univ.filter fun x => ok x (D (f x))).card) ∧
      (∀ y z, (univ.filter fun x => f x = y ∧ ok x z).card ≤ (univ.filter fun x => f x = y ∧ ok x (D y)).card) := by
  have hmax : ∀ y : Y, ∃ z0 : Z, ∀ z : Z,
      (univ.filter fun x => f x = y ∧ ok x z).card ≤ (univ.filter fun x => f x = y ∧ ok x z0).card :=
    fun y => Finite.exists_max (fun z : Z => (univ.filter fun x => f x = y ∧ ok x z).card)
  choose D hD using hmax
  refine ⟨D, fun D' => ?_, hD⟩
  have h := interface_ceiling f ok (fun y => (univ.filter fun x => f x = y ∧ ok x (D y)).card) hD D'
  rw [interface_fibre_decomposition f ok D]
  exact h

end Ceiling

/-! ## 2. Preservation over a whole generation -/
section Generation
variable {S : Type*}

/-- `S` is everything the generation loop carries from one step to the next (the token prefix, the
key/value caches and, for sampling, the random stream).  If the fused step coincides with the base step
whenever the gate is closed, and the gate is closed at every state the base model visits, then the
fused model and the base model produce the same sequence of states, for every length. -/
theorem generation_preserved (base fusedStep : S → S) (closed : S → Prop)
    (hstep : ∀ s, closed s → fusedStep s = base s)
    (s0 : S) (hclosed : ∀ n, closed (base^[n] s0)) :
    ∀ n, fusedStep^[n] s0 = base^[n] s0 := by
  intro n
  induction n with
  | zero => rfl
  | succ k ih =>
    rw [Function.iterate_succ_apply', Function.iterate_succ_apply', ih, hstep _ (hclosed k)]

end Generation

/-! ## 3. Kernel separation -/
section Kernel
variable {n k : ℕ}

/-- Whatever is computed from the logits `W a + b` takes the same value on two activation vectors
whose difference lies in the kernel of the head. -/
theorem logit_decoder_blind (W : Matrix (Fin k) (Fin n) ℝ) (b : Fin k → ℝ) {Out : Type*}
    (dec : (Fin k → ℝ) → Out) (a a' : Fin n → ℝ) (h : W.mulVec (a - a') = 0) :
    dec (W.mulVec a + b) = dec (W.mulVec a' + b) := by
  have h2 : W.mulVec a = W.mulVec a' := by
    rw [Matrix.mulVec_sub] at h
    exact sub_eq_zero.mp h
  rw [h2]

/-- An additive write along the kernel of the head changes no logit. -/
theorem kernel_offset_invisible (W : Matrix (Fin k) (Fin n) ℝ) (b : Fin k → ℝ)
    (a δ : Fin n → ℝ) (h : W.mulVec δ = 0) :
    W.mulVec (a + δ) + b = W.mulVec a + b := by
  rw [Matrix.mulVec_add, h, add_zero]

/-- A gain write is not blind: if two activation vectors differ in a unit `i` that the head uses
(some logit `j` has a non-zero weight on it), a gain on that unit alone gives them different logits. -/
theorem gain_separates (W : Matrix (Fin k) (Fin n) ℝ) (a a' : Fin n → ℝ) (i : Fin n) (j : Fin k)
    (hi : a i ≠ a' i) (hW : W j i ≠ 0) :
    ∃ g : Fin n → ℝ, W.mulVec (g * a) ≠ W.mulVec (g * a') := by
  refine ⟨Pi.single i 1, fun h => ?_⟩
  have hj := congrFun h j
  simp only [Matrix.mulVec, dotProduct, Pi.mul_apply, Pi.single_apply] at hj
  rw [Finset.sum_eq_single i, Finset.sum_eq_single i] at hj
  · simp only [if_true, one_mul] at hj
    rcases mul_eq_mul_left_iff.mp hj with h1 | h1
    · exact hi h1
    · exact hW h1
  · intro x _ hx; simp [hx]
  · intro hx; exact absurd (mem_univ i) hx
  · intro x _ hx; simp [hx]
  · intro hx; exact absurd (mem_univ i) hx

/-- **Kernel separation.**  Two inputs whose activations differ only along the kernel of the head, in a
unit the head uses: every decoder of the logits answers them identically, and a gain write followed by
the same head does not. -/
theorem kernel_separation (W : Matrix (Fin k) (Fin n) ℝ) (b : Fin k → ℝ) (a a' : Fin n → ℝ)
    (hker : W.mulVec (a - a') = 0) (i : Fin n) (j : Fin k) (hi : a i ≠ a' i) (hW : W j i ≠ 0) :
    (∀ {Out : Type} (dec : (Fin k → ℝ) → Out), dec (W.mulVec a + b) = dec (W.mulVec a' + b)) ∧
    (∃ g : Fin n → ℝ, W.mulVec (g * a) + b ≠ W.mulVec (g * a') + b) := by
  refine ⟨fun dec => logit_decoder_blind W b dec a a' hker, ?_⟩
  obtain ⟨g, hg⟩ := gain_separates W a a' i j hi hW
  exact ⟨g, fun h => hg (add_right_cancel h)⟩

end Kernel

/-! ## 4. The last-layer write is an affine reparametrisation of the logits -/
section Convex
variable {n k : ℕ}

/-- Logits after the write `a ↦ (1 + γ) ⊙ a + δ` at the layer that feeds the linear head `(W, b)`.
`θ = (γ, δ)`. -/
def writeLogits (W : Matrix (Fin k) (Fin n) ℝ) (b : Fin k → ℝ) (a : Fin n → ℝ)
    (θ : (Fin n → ℝ) × (Fin n → ℝ)) : Fin k → ℝ :=
  W.mulVec ((1 + θ.1) * a + θ.2) + b

/-- The write is a diagonal rescaling of the head's inputs plus a logit shift in the range of the head. -/
theorem writeLogits_eq_rehead (W : Matrix (Fin k) (Fin n) ℝ) (b : Fin k → ℝ) (a : Fin n → ℝ)
    (θ : (Fin n → ℝ) × (Fin n → ℝ)) :
    writeLogits W b a θ = W.mulVec ((1 + θ.1) * a) + (W.mulVec θ.2 + b) := by
  simp [writeLogits, Matrix.mulVec_add, add_assoc]

theorem writeLogits_affine (W : Matrix (Fin k) (Fin n) ℝ) (b : Fin k → ℝ) (a : Fin n → ℝ)
    (θ θ' : (Fin n → ℝ) × (Fin n → ℝ)) (s t : ℝ) (hst : s + t = 1) :
    writeLogits W b a (s • θ + t • θ') = s • writeLogits W b a θ + t • writeLogits W b a θ' := by
  have hv : (1 + (s • θ + t • θ').1) * a + (s • θ + t • θ').2
      = s • ((1 + θ.1) * a + θ.2) + t • ((1 + θ'.1) * a + θ'.2) := by
    funext i
    simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, Pi.add_apply, Pi.mul_apply,
      Pi.smul_apply, Pi.one_apply, smul_eq_mul]
    linear_combination (-(a i)) * hst
  unfold writeLogits
  rw [hv, Matrix.mulVec_add, Matrix.mulVec_smul, Matrix.mulVec_smul]
  funext j
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  linear_combination (-(b j)) * hst

/-- For every loss that is convex in the logits (cross-entropy to any target policy is), the training
objective of the last-layer write is convex in the write.  Sums and expectations over inputs preserve this. -/
theorem write_objective_convex (W : Matrix (Fin k) (Fin n) ℝ) (b : Fin k → ℝ) (a : Fin n → ℝ)
    (ℓ : (Fin k → ℝ) → ℝ) (hℓ : ConvexOn ℝ Set.univ ℓ) :
    ConvexOn ℝ Set.univ (fun θ : (Fin n → ℝ) × (Fin n → ℝ) => ℓ (writeLogits W b a θ)) := by
  refine ⟨convex_univ, fun x _ y _ s t hs ht hst => ?_⟩
  show ℓ (writeLogits W b a (s • x + t • y)) ≤ s • ℓ (writeLogits W b a x) + t • ℓ (writeLogits W b a y)
  rw [writeLogits_affine W b a x y s t hst]
  exact hℓ.2 (Set.mem_univ _) (Set.mem_univ _) hs ht hst

/-- The same over a finite data set with non-negative weights. -/
theorem write_dataset_objective_convex {ι : Type*} (I : Finset ι) (w : ι → ℝ) (hw : ∀ i ∈ I, 0 ≤ w i)
    (W : Matrix (Fin k) (Fin n) ℝ) (b : Fin k → ℝ) (a : ι → Fin n → ℝ)
    (ℓ : ι → (Fin k → ℝ) → ℝ) (hℓ : ∀ i, ConvexOn ℝ Set.univ (ℓ i)) :
    ConvexOn ℝ Set.univ (fun θ : (Fin n → ℝ) × (Fin n → ℝ) => ∑ i ∈ I, w i • ℓ i (writeLogits W b (a i) θ)) := by
  classical
  revert hw
  refine Finset.induction_on I ?_ ?_
  · intro _
    simpa using (convexOn_const (0 : ℝ)
      (convex_univ : Convex ℝ (Set.univ : Set ((Fin n → ℝ) × (Fin n → ℝ)))))
  · intro i I hi ih hw
    simp only [Finset.sum_insert hi]
    exact ((write_objective_convex W b (a i) (ℓ i) (hℓ i)).smul
      (hw i (Finset.mem_insert_self i I))).add (ih (fun j hj => hw j (Finset.mem_insert_of_mem hj)))

/-- The data-set objective stays convex on any convex constraint set, for instance a box on gains and offsets. -/
theorem write_dataset_objective_convex_on {ι : Type*} (I : Finset ι) (w : ι → ℝ) (hw : ∀ i ∈ I, 0 ≤ w i)
    (W : Matrix (Fin k) (Fin n) ℝ) (b : Fin k → ℝ) (a : ι → Fin n → ℝ)
    (ℓ : ι → (Fin k → ℝ) → ℝ) (hℓ : ∀ i, ConvexOn ℝ Set.univ (ℓ i))
    (C : Set ((Fin n → ℝ) × (Fin n → ℝ))) (hC : Convex ℝ C) :
    ConvexOn ℝ C (fun θ : (Fin n → ℝ) × (Fin n → ℝ) => ∑ i ∈ I, w i • ℓ i (writeLogits W b (a i) θ)) :=
  (write_dataset_objective_convex I w hw W b a ℓ hℓ).subset (Set.subset_univ C) hC

/-- Every local minimum of the write objective on a convex constraint set is a global minimum on that set:
a solver that stops at a local optimum has found the best write of the family. -/
theorem write_local_min_is_global {ι : Type*} (I : Finset ι) (w : ι → ℝ) (hw : ∀ i ∈ I, 0 ≤ w i)
    (W : Matrix (Fin k) (Fin n) ℝ) (b : Fin k → ℝ) (a : ι → Fin n → ℝ)
    (ℓ : ι → (Fin k → ℝ) → ℝ) (hℓ : ∀ i, ConvexOn ℝ Set.univ (ℓ i))
    (C : Set ((Fin n → ℝ) × (Fin n → ℝ))) (hC : Convex ℝ C) (θ₀ : (Fin n → ℝ) × (Fin n → ℝ)) (hθ₀ : θ₀ ∈ C)
    (hloc : IsLocalMinOn (fun θ : (Fin n → ℝ) × (Fin n → ℝ) => ∑ i ∈ I, w i • ℓ i (writeLogits W b (a i) θ)) C θ₀) :
    IsMinOn (fun θ : (Fin n → ℝ) × (Fin n → ℝ) => ∑ i ∈ I, w i • ℓ i (writeLogits W b (a i) θ)) C θ₀ :=
  IsMinOn.of_isLocalMinOn_of_convexOn hθ₀ hloc (write_dataset_objective_convex_on I w hw W b a ℓ hℓ C hC)

/-- **A writer that is linear in the language model's state.**  Let the write for example `i` be `A i θ`, where
`θ` are the writer's parameters and `A i` is linear (for a writer `θ = (Γ, Δ)` and control state `h i`,
`A i θ = (Γ (h i), Δ (h i))`; a constant term is the special case of a constant coordinate of `h`).  Then the
whole language-conditioned training objective, over any weighted set of (instruction, input) pairs, is convex in
the writer's parameters.  Every local optimum of training is global. -/
theorem conditioned_write_objective_convex {Θ : Type*} [AddCommGroup Θ] [Module ℝ Θ] {ι : Type*}
    (I : Finset ι) (w : ι → ℝ) (hw : ∀ i ∈ I, 0 ≤ w i)
    (W : Matrix (Fin k) (Fin n) ℝ) (b : Fin k → ℝ) (a : ι → Fin n → ℝ)
    (A : ι → Θ →ₗ[ℝ] ((Fin n → ℝ) × (Fin n → ℝ)))
    (ℓ : ι → (Fin k → ℝ) → ℝ) (hℓ : ∀ i, ConvexOn ℝ Set.univ (ℓ i)) :
    ConvexOn ℝ Set.univ (fun θ : Θ => ∑ i ∈ I, w i • ℓ i (writeLogits W b (a i) (A i θ))) := by
  classical
  have single : ∀ i, ConvexOn ℝ Set.univ (fun θ : Θ => ℓ i (writeLogits W b (a i) (A i θ))) := by
    intro i
    have h := (write_objective_convex W b (a i) (ℓ i) (hℓ i)).comp_linearMap (A i)
    simpa [Set.preimage_univ, Function.comp_def] using h
  revert hw
  refine Finset.induction_on I ?_ ?_
  · intro _
    simpa using (convexOn_const (0 : ℝ) (convex_univ : Convex ℝ (Set.univ : Set Θ)))
  · intro i I hi ih hw
    simp only [Finset.sum_insert hi]
    exact ((single i).smul (hw i (Finset.mem_insert_self i I))).add
      (ih (fun j hj => hw j (Finset.mem_insert_of_mem hj)))

/-- Any write that enters the logits affinely (an additive change of the whole final layer, a mixing of
channels, a scale and offset on the outputs): the weighted objective is convex in the write's parameters. -/
theorem affine_write_objective_convex {Θ : Type*} [AddCommGroup Θ] [Module ℝ Θ] {ι : Type*}
    (I : Finset ι) (w : ι → ℝ) (hw : ∀ i ∈ I, 0 ≤ w i)
    (L : ι → Θ →ᵃ[ℝ] (Fin k → ℝ))
    (ℓ : ι → (Fin k → ℝ) → ℝ) (hℓ : ∀ i, ConvexOn ℝ Set.univ (ℓ i)) :
    ConvexOn ℝ Set.univ (fun θ : Θ => ∑ i ∈ I, w i • ℓ i (L i θ)) := by
  classical
  have single : ∀ i, ConvexOn ℝ Set.univ (fun θ : Θ => ℓ i (L i θ)) := by
    intro i
    have h := (hℓ i).comp_affineMap (L i)
    simpa [Set.preimage_univ, Function.comp_def] using h
  revert hw
  refine Finset.induction_on I ?_ ?_
  · intro _
    simpa using (convexOn_const (0 : ℝ) (convex_univ : Convex ℝ (Set.univ : Set Θ)))
  · intro i I hi ih hw
    simp only [Finset.sum_insert hi]
    exact ((single i).smul (hw i (Finset.mem_insert_self i I))).add
      (ih (fun j hj => hw j (Finset.mem_insert_of_mem hj)))

end Convex

/-! ## 5. Several experts -/
section Multi
variable {V : Type*} [AddCommGroup V] [Module ℝ V] {Out : Type*} {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- All gates closed: the base model, whatever the experts and bridges compute. -/
theorem multi_expert_all_closed (upper : V → Out) (h : V) (r : ι → V) (g : ι → ℝ) (hg : ∀ i, g i = 0) :
    upper (h + ∑ i, g i • r i) = upper h := by
  simp [hg]

/-- At most one gate open: the fused model with several experts computes exactly what the
single-expert model with that one bridge computes.  Bridges trained separately therefore do not
interfere, and adding an expert changes nothing on prompts where its gate is closed. -/
theorem multi_expert_single_open (upper : V → Out) (h : V) (r : ι → V) (g : ι → ℝ) (j : ι)
    (hg : ∀ i, i ≠ j → g i = 0) :
    upper (h + ∑ i, g i • r i) = upper (h + g j • r j) := by
  have : ∑ i, g i • r i = g j • r j := by
    apply Finset.sum_eq_single j
    · intro i _ hi; simp [hg i hi]
    · intro hj; exact absurd (mem_univ j) hj
  rw [this]

end Multi

/-! ## 6. What a hard gate with a price learns -/

/-- With loss `lopen` when the gate is open, `lclosed` when it is closed, and a price `lam` for opening,
the better of the two hard decisions is to open exactly when opening lowers the loss by more than its price. -/
theorem hard_gate_optimal (lopen lclosed lam : ℝ) :
    min (lopen + lam) lclosed = if lam < lclosed - lopen then lopen + lam else lclosed := by
  split_ifs with h
  · exact min_eq_left (by linarith)
  · exact min_eq_right (by linarith)


/-! ## Blending two writes: a switch for each input, not a dial -/

/-- Along the segment between two writes, the set of blend weights at which the steered expert weakly prefers a
given action `j` to every other action is convex, i.e. an interval of `[0,1]`.  For a single input the chosen
action is therefore a step function of the blend weight: each action is chosen on one interval and never
returns.  Graded behaviour under greedy play can only arise in aggregate, as the fraction of inputs that have
already switched. -/
theorem blend_preferred_set_convex (W : Matrix (Fin k) (Fin n) ℝ) (b : Fin k → ℝ) (a : Fin n → ℝ)
    (θ θ' : (Fin n → ℝ) × (Fin n → ℝ)) (j : Fin k) :
    Convex ℝ {t : ℝ | ∀ i, writeLogits W b a ((1 - t) • θ + t • θ') i
                          ≤ writeLogits W b a ((1 - t) • θ + t • θ') j} := by
  intro s hs t ht p q hp hq hpq i
  have key : ∀ (r : ℝ) (m : Fin k), writeLogits W b a ((1 - r) • θ + r • θ') m
      = (1 - r) * writeLogits W b a θ m + r * writeLogits W b a θ' m := by
    intro r m
    have h := congrFun (writeLogits_affine W b a θ θ' (1 - r) r (by ring)) m
    simpa [Pi.add_apply, Pi.smul_apply, smul_eq_mul] using h
  have h1 := hs i
  have h2 := ht i
  rw [key s i, key s j] at h1
  rw [key t i, key t j] at h2
  show writeLogits W b a ((1 - (p • s + q • t)) • θ + (p • s + q • t) • θ') i
      ≤ writeLogits W b a ((1 - (p • s + q • t)) • θ + (p • s + q • t) • θ') j
  rw [key (p • s + q • t) i, key (p • s + q • t) j]
  simp only [smul_eq_mul]
  have e : q = 1 - p := by linarith
  subst e
  nlinarith [mul_le_mul_of_nonneg_left h1 hp, mul_le_mul_of_nonneg_left h2 hq]

/-- **An action never returns.**  If the steered expert weakly prefers action `j` at two blend weights, it does
so at every blend weight between them. -/
theorem blend_action_never_returns (W : Matrix (Fin k) (Fin n) ℝ) (b : Fin k → ℝ) (a : Fin n → ℝ)
    (θ θ' : (Fin n → ℝ) × (Fin n → ℝ)) (j : Fin k) {t₁ t₂ t₃ : ℝ} (h12 : t₁ ≤ t₂) (h23 : t₂ ≤ t₃)
    (h1 : ∀ i, writeLogits W b a ((1 - t₁) • θ + t₁ • θ') i ≤ writeLogits W b a ((1 - t₁) • θ + t₁ • θ') j)
    (h3 : ∀ i, writeLogits W b a ((1 - t₃) • θ + t₃ • θ') i ≤ writeLogits W b a ((1 - t₃) • θ + t₃ • θ') j) :
    ∀ i, writeLogits W b a ((1 - t₂) • θ + t₂ • θ') i ≤ writeLogits W b a ((1 - t₂) • θ + t₂ • θ') j := by
  have hc := (blend_preferred_set_convex W b a θ θ' j).ordConnected
  exact hc.out (x := t₁) (y := t₃) h1 h3 ⟨h12, h23⟩

end Graft
