# Lean proofs

Lean 4 (toolchain in `lean-toolchain`, Mathlib pinned in `lake-manifest.json`) checks of the elementary statements the paper
calls propositions. Build with `lake build` in this directory.

- `Proofs/Basic.lean`: the ceiling of an output interface, a closed gate leaves the language model unchanged, a last-layer
  offset is a shift of the logits, and a gain of minus two reverses a policy.
- `Proofs/Theory.lean`: the ceiling is attained, invisibility of the kernel of the final layer, convexity of writes that
  enter the logits affinely (including writes conditioned on a fixed signal), and the statements about several experts.

The paper's appendix lists where its wording goes beyond what is proved here (a concentration bound that is cited and not
proved; `gain_separates` uses a mask that keeps one unit, not a gain; convexity of the cross-entropy is a hypothesis).
