# Round 5: two independent referees on commit 49720b7 (24 Dec 2026)

Two separate reviewers read the PDF, the code, the results and the proofs, re-derived numbers and ran their own checks.
Neither saw the other's report or the earlier reviews. Both were asked for an honest score and told that an inflated
score would harm the authors.

| | NeurIPS overall | soundness / presentation / contribution | authors' scale (10 = "Attention Is All You Need") |
| --- | --- | --- | --- |
| Referee A (full review) | 4 / 10 | 2 / 2 / 2 | 2.6 |
| Referee B (audit) | 3 / 10 | 2 / 2 / 2 | 2.5 |

Both: every number traced reproduces from the result files; no leakage between fit and test data; tests pass; Lean
files compile with no `sorry`. Both: the method is an assembly of known parts, the paper itself shows that a pipeline
outside the model does as well, and no experiment shows a task that needs hidden access.

## Findings they verified, and what was done about each

1. **Maia has a value head that the reading table left out.** A linear probe on its three win/draw/loss logits reads
   "who is better" at 77.0% balanced accuracy; the paper's best hidden-layer figure was 76.8%. The claim "hidden
   activations answer what outputs do not" was false for Maia. The other chess questions are computable from the
   position by a rule.
   -> `experiments/47_chess_read_controls.py`: value head, all outputs, input-only reader, untrained network; two
   questions with no rule and no output head. Claim withdrawn for chess.
2. **Solved game: no input-side baseline and no untrained-network control for the probes.** Untrained network, all
   taps: 72.6% on value (above the 69.8% "best reader of the outputs"); a two-layer network on the raw board with the
   same labels: 82.8%; trained expert, all taps: 89.7%. The expert-specific gain is about 7 points, not 15.
   -> `experiments/49_c4_read_controls.py`; table and text changed.
3. **Table 3 compared unequal metrics** (open-vocabulary first token for the trained bridge, answer-set choice for the
   graft) and the graft rows were computed analytically (router x probe), not generated. Under one metric the graft
   wins one or two of four question types, not three.
   -> table rebuilt with one metric; caption states what is computed.
4. **"Optimum certified" was not supported.** The chess last-layer solves ran 60 L-BFGS iterations with no convergence
   flag; continued to 180 iterations the gap closed moves from 16.5% to about 21%. Two style writes carry
   `converged: false`. The solver clamped log-probabilities.
   -> solves rerun to convergence on the same positions as the in-tower writes, gradient norms recorded
   (`experiments/34`), exact objective in `graft/solve.py`, game-level bootstrap intervals (`experiments/51`).
5. **A sentence about the ordering of interfaces in the chess reading table was false** for two columns. Removed.
6. **The chess blind prompts were scored at least four times** over the course of the work; "used for no design
   decision" was too strong. Reworded.
7. **"Without gradient training" in the title contradicted the chess system**, where the two strength behaviours use a
   write fitted by Adam through the expert. Title and abstract changed.
8. **Missing baselines**: the language model choosing from the menu itself (function calling), a sentence encoder, the
   language model reading the input itself. -> `experiments/50_llm_baselines.py`.
9. **Strength claims had no intervals**; on move matching the difference between last-layer and in-tower writes is
   inside the noise; only the log-likelihood contrast is established. -> intervals added, claim restricted.
10. **Theory is elementary** and three statements in the abstract were stronger than what is proved (the Lean
    theorems are about an abstract iteration and about local minima of a convex function; whether the code and the
    solver satisfy the hypotheses is empirical). -> wording restricted to what is proved.
11. **Presentation**: 54 pages, organised around the history of a superseded system. -> main text rewritten as a short
    study; the trained-bridge material reduced to a summary.

## What they say would be needed for a clear accept

- A task where hidden access beats all of the expert's real outputs, a reader of the input trained on the same
  labels, and an untrained-network control, on a strong public expert.
- A demonstration that the language model uses the expert beyond a forced word (multi-token, compositional), at a
  scale that needs GPUs, with the present system as the baseline.
- Larger experts and language models from more than one family; human-written prompts; games for playing strength.

Referee B's estimate of acceptance at the NeurIPS main track: about 2% as submitted, 10-15% after the fixes above;
about 60% at a workshop in a short form.
