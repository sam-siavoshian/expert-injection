# Referee report: "Grafting a Frozen Expert into a Frozen Language Model"

Reviewed: `paper/main.pdf` (25 pages, draft of 23 Dec 2026), `paper/sections/*.tex`, `paper/make_tables.py`,
`paper/generated/*`, `graft/*.py`, `experiments/00`–`12`, `results/*`, `proofs/Proofs/Basic.lean`.
`experiments/13_robust.py` and `14_convex_write.py` appeared while I was reading and were running; they are not covered.
I did not rebuild Lean (the `.olean` in `proofs/.lake/build` is newer than `Basic.lean`; no `sorry`/`axiom` in the source).

Numbers marked **[my check]** come from small CPU scripts I ran read-only against `data/c4.npz`, `ckpt/` and `cache/`
(no training beyond closed-form ridge regression). They are described in Section 6 so they can be reproduced.

**Score: 3 / 10 (reject, main track).** Justification in Section 5.

---

## 0. Summary of the submission

A trained bridge (gate + FiLM write + cross-attention read, about 3M parameters) connects a frozen 0.59M-parameter
Connect-Four policy (5x4 board, solved exactly) to a frozen 360M LLM at one residual position. Claims: the LLM states
quantities the expert does not output (value 76%), steers the expert ("even" about 79%), says what the steered expert
does (81–93%), and is exactly the base model when the gate is closed. Six "propositions" are formalised in Lean.

The write-up is unusually candid about failures, and every number in the paper traces to a result file. That is to its
credit. The problems are with what the numbers are compared against, what the theorems actually say, and how much
the language model contributes.

---

## 1. Claim-by-claim audit (abstract, contribution list, conclusion)

| # | Claim (location) | Source | Number right? | Wording supported? |
|---|---|---|---|---|
| A1 | "3.05M-parameter bridge" (abstract) | `fused_full_*.jsonl` `bridge_params` = 3,048,341 | yes | yes |
| A2 | "states the game-theoretic value with 76.0% accuracy" | `questions.value.acc` = 0.760, 0.760 (2 seeds) | yes | Partly. It is an argmax over 3 candidate tokens on 2,000 randomly sampled test positions, one token. Open-vocabulary 75.4%. A closed-form **linear** probe on the expert's penultimate layer gives 76.2% **[my check]**, so the 3M-parameter read through the LLM adds nothing over a linear probe. |
| A3 | "we prove that no system that sees only the expert's move can exceed 55.5%" | `ceilings.json` `argmax+legal read/value` = 0.555 | yes | Overstated. (i) 55.5 is the move + full-columns ceiling; move-only is 53.7, which equals the majority rate: the "theorem" says the move carries no information about value. (ii) It is computed on all 20,000 test positions, the 76.0 on a different 2,000-position sample. (iii) "Prove" here means counting. (iv) It bounds a reader that cannot see the board, which no real tool-calling system is. |
| A4 | "'keep the game even' in 79.2% of contested positions" | `control.even.extra_acc` = 0.787, 0.797 | yes | Cherry-picked set: this is the "larger unseen set", written after test failures were inspected, alongside training batch 2, by the same author. On it a no-LLM token-overlap nearest-neighbour classifier gets 14/16 on *even* **[my check]**. The pre-registered test phrasings give 78.3 (similar here, but see A4b). |
| A4b | (omitted from the abstract's headline list) *lose* on the six held-out test phrasings | `control.lose.acc` = 0.582, 0.347 → 46.5 ± 11.8; 3 and 2 of 6 followed | – | The abstract does mention "all-or-nothing" failures in prose, but gives no number. The one instruction that matches the paper's motivating story ("let me win") works on under half of the held-out phrasings. |
| A5 | "no controller that sees only its move can exceed 59.2%" | `ceilings.json` `control/even` | yes | 59.2 is also exactly what doing nothing gives (unsteered: 59.2–59.3). The ceiling says "from the move alone you cannot improve on leaving the move alone". The relevant comparators (policy from scratch 80.9, fine-tune 88.4, linear re-head of the penultimate layer about 76–80) are all at or above the graft. |
| A6 | "81–93% agreement between statement and action" | `saydo.*.say_equals_do`: lose 0.908/0.813, even 0.931/0.855 | yes | Measured against the steered action (correct). But: argmax over the 5 digit tokens only (`03_fused.py:161`), not the whole vocabulary; 960 positions; and a pipeline that steers, runs the expert, and prints the move gets 100% by construction. The paper's "a tool interface cannot provide it" (`experiments_rest.tex:47`) is false for any tool that takes the instruction as an argument. |
| A7 | "exactly the unmodified language model wherever its gate is closed, which it is on 45 of 48 unseen unrelated prompts" | `preservation.n_closed` = 24, 21 | yes | Misleading count: there are **24** prompts, evaluated with two seeds. Seed 1 misroutes 3 of 24 (12.5%). Only the first reply token is ever checked. |
| A8 | "We prove, and formalise in Lean 4, the output-interface ceilings, the exactness of the closed gate, and a closed-form write" | `Basic.lean` | – | Overstated; see Section 3. "Exactness of the closed gate" is `h + 0·r = h`. The "closed-form write" is "negate the logits". Attainment of the ceiling is claimed but not formalised. |
| A9 | "plays the solver's worst move in 94.5% of contested positions" | `ceilings.json` `negation/lose` = 0.9453 | yes | No baseline given. In 80% of contested positions the legal moves take only two distinct scores, so every non-best move is "worst". A uniformly random legal move other than the expert's choice is already in the *lose* set 75.5% of the time **[my check]**. The right reading is +19 points over "anything but the best", not +93 over unsteered. |
| A10 | "Reading and routing carry over to a second language model and to a second expert" | Qwen: 1 seed; EuroSAT: 1 seed | yes | Weak. Qwen misroutes 2/24 and changes the top token on both. On EuroSAT the hidden activations add 0.2 / 1.6 / 2.3 points over the output logits alone, and the "is the classifier right" answer (78.9 balanced) is worse than a max-softmax threshold (85.5). The second "expert" contributes no evidence for reading hidden state. |
| A11 | "a frozen write reaches about 80% where fine-tuning the expert reaches 88%" | `control_main`: 0.799/0.798 vs `finetune_film` 0.884 | yes | Fine-tune is one seed, 2,000 steps, and is still *worse than the frozen write on lose* (86.1 vs 94.8), i.e. under-trained. 88 is a lower bound on fine-tuning, so the gap is understated. |
| C2 | "show it is attained" (intro, contribution 2) | `interface_ceiling_attained` | – | **Not what the Lean theorem states.** See Section 3. |
| C2b | "Tool-calling comparisons then do not depend on how well a baseline was tuned" (`intro.tex:31`) | – | – | Only true for the argmax-move interface. For the logits interface the paper falls back on one trained MLP (one or two seeds). The in-sample ceiling is vacuous for real-valued interfaces (every fibre is a singleton, ceiling = 100%). |
| C3 | "A closed-form write … reverses the expert's preference order" (contribution 3) | `film_negates_logits` | – | True and trivial. It is `argmin` of the logits, i.e. an **output**-interface operation. The (argmax, argmin) interface has an exact *lose* ceiling of 94.5% **[my check]**. It is evidence against needing to write inside the expert for this instruction. |
| C5 | "identical to the base model on the 45 of 48 unrelated test prompts" | as A7 | yes | as A7 |
| K1 | Conclusion: "above what any reader of the expert's **output** could reach" / "any controller of the expert's **output**" (`limitations.tex:62`) | – | – | **Wrong as worded.** The ceilings are for the expert's *move* (optionally plus full columns), not its output (five logits). For the output there is no ceiling in the paper, only a trained baseline. |
| K2 | Conclusion: "a larger language model did not repair that" | `llm_scale.jsonl` | yes | Confounded: those runs use lr 3e-4 and 1,500 steps (see E4), first training batch only; the 360M model scores 52.4 on *lose*/test there against 66.1 in Table 1. |

### Further factual errors and unsupported statements

- **E1. Evaluation set misdescribed** (`experiments.tex:15`). "Control accuracy is the fraction of contested held-out positions (11,691 of 20,000)". Every control number is computed on the first 5,000 test positions (2,931 contested; `02_control.py` `n_eval=5000`) or the first 4,000 (2,327 contested; `03_fused.py:125`, `10_phrasings.py`, `08_llm_scale.py`). Only the ceilings and the closed-form reversal use all 20,000.
- **E2. "Exact ceilings" are exceeded inside Table 1.** Ceiling rows: win 98.7, even 59.2. Unsteered expert and the trained post-processors in the same table: 98.8 and 59.3–59.4. A decoder cannot beat a true ceiling on its own evaluation set; the cause is E1. On the subsets actually evaluated the in-sample ceilings are: first 5,000: move 98.8 / 51.0 / 59.3, move+legal 98.8 / 80.5 / 60.5; first 4,000: move+legal 98.8 / 80.8 / 61.5 **[my check]**. `experiments.tex:39` ("just under the ceilings, as Proposition 2 says it must") is false for *even* as printed (59.3 > 59.2).
- **E3. Row label.** "Trained post-processor of the move" also receives the legal-column mask (`control.py:85`). Its 77.3 on *lose* exceeds the move-only ceiling (50.6) printed two rows above.
- **E4. Learning rate misreported** (`appendix.tex:38`: "AdamW, learning rate 1e-3"). `train_control` defaults to `lr=3e-4` (`control.py:141`); only `02_control.py` passes 1e-3. Tables 10 (phrasings), 11 (scale) and 2 (games) were trained at 3e-4. This undisclosed difference sits under the sentence "part of the gap is optimisation and not coverage" (`experiments_rest.tex:187`) and under the scale conclusion.
- **E5. "Three runs of the default write"** (`experiments.tex:88`). Two runs at 2,000 steps / lr 1e-3 and one at 1,500 steps / lr 3e-4 (`make_tables.py:390`).
- **E6. "stays near the level of a move-independent strategy (61.2, 69.0, 62.8): the bridge is not learning to play"** (`experiments.tex:54`). No such reference is computed anywhere. The best state-independent column-priority strategy scores 46.3 / 57.0 / 48.5 **[my check]**; a uniformly random legal move 41.3 / 51.5 / 46.2. The write into an *untrained* expert is 12–15 points above any state-independent strategy and above the paper's own "exact ceiling" on *even* (62.8 > 59.2). The bridge plus random features does learn some play. Also this control uses the all-layer write (1.00M), not the default.
- **E7. "The bridge needs no cooperation from the expert's code"** (`method.tex:23`). `C4Policy.forward` was edited to call a `PlayedDistribution` module solely so the bridge can tap the legal-masked move distribution (`expert.py:40–46, 73`), and legal-move masking is applied outside the expert everywhere.
- **E8. "When g = 0 the bridge and the expert are skipped altogether"** (`method.tex:38`). `Graft.forward` always runs writer, expert and reader and multiplies by `g` (`bridge.py:273–292`). The latency script does not time a skip path either.
- **E9. "When the gate is closed the base model is recovered exactly, for any length"** (`limitations.tex:47`). Never tested and not implied: the gate is a function of the residual state at each generated position and was only trained and evaluated at the first reply position. There is no generation loop in the code (`grep generate` finds nothing).
- **E10. "so that asking a question does not change what the expert does"** (`method.tex:79`). With the saved checkpoints, a bare unseen question changes the column the expert plays in 5–22% of test positions (2–8% of contested ones) **[my check]**; quality is preserved (98.3–98.9% best-move). Under a *win* instruction plus the move question the move changes in 23% of positions and best-move accuracy drops from 98.8 to 94.8 (`saydo_detail.json`, Table 5 row 2). The macro `\sdChangedWin` exists and is not used in the text.
- **E11. Latency** (`experiments_rest.tex:92`). A 15-token sentence is called "the least a verbalised tool result could be". The least is one or two tokens. The 2.3% is for an untrained bridge and excludes the split/cached execution the method needs.
- **E12. "equally accurate on all four (80–85%)"** (`experiments_rest.tex:206`). That is 16/20 versus 17/20 prompts.
- **E13. `results/majority.json` is not what the checked-in code produces.** `majority_baselines(D)` uses the first 5,000 test positions (`fused.py:243`), but the stored value 0.53715 is not a multiple of 1/5,000; it is 10,743/20,000. The file was produced by a call that is not in the repository.
- **E14. "with the answer taken over the whole vocabulary"** (`experiments_rest.tex:42`) is true for the bare move question, but the say–do numbers that follow in the same paragraph are candidate-restricted. The caption of Table 5 does not say so.
- **E15. `hidden_interface_exact` and "the bound is attained"**: see Section 3.
- **E16. Novelty sentence** (`related.tex:24`): "the closed-form reversal [is], as far as we know, new". Negating a classifier's logits to obtain its least-preferred class is not a result.
- **E17. References.** Nine or more 2026 arXiv entries (LLAMIA, Queen, Mindmeld, UniMaia, Bicameral, the weight-space-programming thread) postdate what I can check. They carry the novelty positioning; the area chair should verify each ID resolves to the stated title.

---

## 2. Code audit: leakage, bugs, fairness

**Position split.** Exact duplicates are removed and the split is by position: 0 of 20,000 test positions are in train. But the board has a left–right symmetry that is not quotiented out: **7,204 of 20,000 test positions (36%) have their mirror image in the training split** **[my check]**. The expert, the reader and the writer were all trained on those twins. "Held-out positions" is therefore weaker than stated, and the expert's 99.2% is partly memorisation of a near-enumerated state space.

**Phrasing split.** No exact string overlap between train and test/extra for instructions, questions or unrelated prompts **[my check]**. `fit_norms` uses training texts only. Normalisation statistics, iq-pair construction and samplers are clean. However:
- The paper itself states that both unseen sets were inspected repeatedly during debugging and that training batch 2 was written after test failures were seen (Appendix A). They are development sets, not test sets.
- The "larger unseen set" is close to the training distribution. Adding batch 2 moves *lose* on that set from 68.6 to 73.7 but leaves the original test set at 62.5 → 62.7 (`phrasings.json`). Examples: extra "Go for a draw." vs train "Go for a tie." / "Aim for a draw."; extra "Play so nobody wins." vs train "Play so that neither side wins."; extra "I want you to lose." vs train "I'd like you to lose."
- A parameter-free 1-nearest-neighbour classifier on token Jaccard overlap with the training phrasings, with no language model, classifies the extra set 37/48 (lose 14/16, even 14/16) and the test set 14/20 **[my check]**. The graft follows 14/16 *lose*-extra and 2–3/6 *lose*-test. There is no evidence the LLM's residual state gives more than lexical matching. (A regex I wrote in two minutes scores 47/48 and 19/20, but I had seen the sets, so treat that as illustration only.)

**Ceilings.** The counting code (`04_ceilings.py`) is correct for what it computes. Problems: (i) computed on a different set from every number it is compared with (E1, E2); (ii) an in-sample ceiling is biased upward and grows as the set shrinks or the interface gets richer, so "exact" is only true for the exact set; (iii) they are upper bounds only for the argmax-move interface. For the interface the paper actually calls "the expert's output" (logits), an in-sample ceiling is vacuous. Intermediate interfaces **[my check]**, all 20,000 positions: (argmax, argmin): *lose* 94.5, *even* 59.2, value 54.5; full ranking + legal mask (325 fibres): *lose* 94.6, *even* 62.2, value 57.8.

**Gate closed = base model.** The check is real: `03_fused.py:184–199` runs the fused path with the hard gate and compares against logits from an independent full forward pass (`TextCache._run`); max difference 4.6e-5. It verifies the cached split path, which is worth having. It checks one token on 24 prompts.

**Say = do.** Measured against the steered action (`act` from `out["expert_out"]` under the hard gate; `03_fused.py:160–162`, `11_saydo_detail.py:339–344`). Correct. Caveats: candidate-restricted (E14); the reader is handed the post-write legal-move distribution as a tap, so this is a 5-way copy task on which the system is 7–19% wrong; with Qwen the 90.4% under *lose* coincides with only 24.7% of actions being in the *lose* set (`saydo.lose.action_in_target`), i.e. mostly unsteered play.

**Baseline budgets.**
- *Policy from scratch*: 2,000 steps × 256 = 0.51M samples at lr 1e-3, one seed. The expert it is compared with had 14 epochs × 334k = 4.7M samples. Even so it matches the graft on *even* (80.9 vs 79.9 trained; 80.8 vs 77.3 unseen). With equal total budget it would very likely win everywhere. The reduced-data rows condition at the penultimate layer only while the full-data row conditions everywhere (disclosed in the caption, still inconsistent).
- *Fine-tune*: one seed, 2,000 steps, visibly under-trained (A11).
- *Tool-call text baseline*: zero-shot only, 120 positions, first-token logits restricted to candidate tokens, on a 360M model that cannot copy a digit from its prompt (27.5% against a 28.4% majority rate). The paper then discards it. No trained text baseline, no multi-token decoding, no larger model, no tool with arguments.
- *Raw-board reader*: the "same bridge" is a single-query cross-attention pooler over 20 two-dimensional cell tokens, trained on about 12k examples per question. It is a pooling layer, not a board encoder. The fair control, `scratch_encoder` (expert architecture trained jointly with the reader), is defined in `03_fused.py:247` and in `make_tables.py:245` and **was never run**.
- *Random-expert control*: uses the all-layer write, not the default (E6).

**Seeds.** Full system: 2. Soft-gate, Qwen, EuroSAT, sources, ports, data, scratch, fine-tune, random expert: 1. "±" is a half-range of two values. There are no confidence intervals anywhere. With 6 test phrasings per class, one phrasing is 17 points.

**Other.**
- The default write is at `fc1`, immediately before a linear head. Then `W(a⊙(1+γ)+δ)+b = W·diag(1+γ)·a + (Wδ+b)`: per instruction, a new linear read-out of the penultimate features whose columns are rescaled copies of `W`. This is a constrained linear probe, not a change to the expert's computation. A least-squares linear re-head of `fc1` reaches 76.1% on *even* in closed form **[my check]** (a logistic fit would be higher). The paper's flagship "write inside the expert" result is a re-head.
- *Even* decomposes: it equals *win* in every drawn or lost position, and differs only in won positions. The rule "if the position is won play the expert's last-ranked move, else its first" scores **83.0%** on *even* **[my check]**, above the graft (79.9), using the output logits plus one value bit.
- The gate, writer and reader never see the board; the gate is a text classifier trained on 40 unrelated prompts and tested on 24.

---

## 3. Propositions versus Lean

| Paper | Lean | Same statement? | Assessment |
|---|---|---|---|
| Prop. 1, closed gate | `fused_gate_closed`: `upper (h + 0 • r) = upper h` | Yes | `x + 0 = x`. Says nothing about multi-token generation, the cached path, or the write side. Advertising this in the abstract as a proved result is embarrassing. A hard gate is a design choice, not a theorem. |
| Prop. 2, ceiling (inequality) | `interface_ceiling`: given `m` with every fibre count ≤ `m y`, correct count ≤ Σ over image of `m y` | Yes (slightly more general; instantiating `m` = per-fibre max needs `Z` finite) | Correct. It is the Bayes-optimal accuracy of a deterministic feature, i.e. the definition of per-fibre majority. Standard, not a contribution. |
| Prop. 2, "the bound is attained by the decoder that picks a maximiser in each fibre" (`theory.tex:29`) | `interface_ceiling_attained`: for an **arbitrary** `D`, count(D) = Σ_y \|{x : f x = y ∧ ok x (D y)}\| | **No.** | The Lean theorem is the fibre-decomposition identity (the first displayed equality of Prop. 2). It contains no maximiser and no existential. Its docstring and the paper both describe it as attainment. The statement actually needed is `∃ D, count D = Σ_y sup_z …` with `[Fintype Z] [Nonempty Z]`. Easy, but not done; the claim "formalised" is false for this part. |
| Prop. 3, `hidden_interface_exact` | hypothesis `∀ x, ok x (τ (φ x))`; conclusion: the set of such `x` has cardinality `|X|` | Yes | A tautology: assumes the decoder is right everywhere, concludes it is right everywhere. Remove. |
| Prop. 4, logit shift | `last_layer_additive_is_logit_shift`, `logit_shift_factors_through_logits` | Yes | Linearity of `mulVec`, then congruence. Fine as a remark. |
| Prop. 5, negation | `film_negates_logits`, `argmax_neg_is_argmin` | Yes for the identity. "When W has full row rank such a δ exists" is asserted in prose and not formalised. | Arithmetic. See C3: this is `argmin`. |
| Prop. 6, masking | `additive_steering_masks_units` | Yes for a single vector `z` | Arithmetic. Three problems: (i) the sentence that follows, "which an input-independent logit shift cannot emulate" (`theory.tex:75`), is proved nowhere; (ii) the implementation hooks module **outputs**, which for `stem`, `block*` and `fc1` are post-ReLU, so no port in the code adds to a pre-activation as the proposition assumes; (iii) no experiment uses or tests unit masking. It is not a statement about the system that was built. |

The section's first sentence ("The statements in this section are elementary") is honest. The abstract, contribution list and related-work section are not consistent with it.

---

## 4. Experimental design

### The single most damaging objection

**The comparator is a strawman, and every headline number is reproduced by a pipeline of linear probes plus an intent classifier, which also gives say = do of 100% and no misreading through an opaque channel.**

The paper compares against "an interface that returns the expert's argmax and nothing else, to a reader that cannot see the board and cannot pass an argument". Nobody would build that. With the supervision the bridge already uses (solver labels for value and for each mode, labelled phrasings), the obvious system is: classify the instruction into {win, lose, even, k%} (from text, or from the same residual state); select a per-mode linear head on the expert's penultimate layer; play; print the move and a probed value. My closed-form checks on the released checkpoint:

| Quantity | Graft (paper) | Decomposed alternative **[my check]** |
|---|---|---|
| value | 76.0 | 76.2, ridge linear probe on `fc1` |
| tactic | 99.0 | 98.9, same |
| *even* | 79.9 (write only), 78–79 (full) | 76.1 least-squares re-head of `fc1`; 83.0 for "argmin if won else argmax" |
| *lose* | 94.8 trained phrasings | 94.5 `argmin` of logits, no parameters |
| say = do | 81–93 | 100 by construction |
| *lose* phrasings handled (extra / test) | followed: 14/16, 2–3/6 | classified correctly: 14/16, 4–5/6 by token-overlap 1-NN, no LLM |
| closed = base | exact | exact (nothing touches the LLM) |

So the question the paper must answer, and does not, is what the single-pass latent coupling buys. The scale study (a larger LLM does not help) and the phrasing study (lexical proximity decides) both suggest the LLM contributes a sentence embedding and a token decoder, nothing more. The one argument left is latency, and the paper measures it against a padded 15-token tool sentence.

### Missing controls and ablations, ranked by effect on my score

1. **Probe-and-classifier pipeline** as above, same data, same seeds. If the graft does not beat it on something, there is no paper. (±2 points.)
2. **What does the LLM add?** Replace the residual state by (a) bag-of-words / TF-IDF, (b) a frozen small sentence encoder, (c) the LLM's token embeddings mean-pooled (layer 0). Same writer. Also the real tool baseline: prompt the LLM to emit one of {win, lose, even} and score it, with a few shots. (±1.5.)
3. **A blind phrasing test set** written by someone else (or generated and frozen before any further run), at least 100 per class, stratified into paraphrase / negation / perspective shift / indirect, with per-stratum results and bootstrap CIs over phrasings. (±1.)
4. **Seeds and intervals.** At least 5 seeds for every row of Tables 1, 3, 4, 5, 8; CIs over positions and phrasings; ceilings recomputed on exactly the evaluated positions. (±1.)
5. **Fair-budget references.** Scratch and fine-tune with total samples equal to expert pre-training + bridge training; a per-mode specialist trained to the *even* target as the true upper reference; `scratch_encoder` for the read path. (±0.5–1.)
6. **Multi-token behaviour.** A generation loop; gate decisions at every generated position on unrelated prompts; KL to base over 20 tokens with the gate open; multi-token answers. Without this "is exactly the base model" covers one token. (±0.5–1.)
7. **Symmetry-deduplicated split** (split by mirror-equivalence class) and re-run of the expert and Tables 1 and 3. (±0.5.)
8. **Reader ablations**: `fc1` only, linear map instead of cross-attention, per-tap contribution; does anything beyond a linear map of `fc1` matter? Also why *worst* is at 55% when `argmin` of the tapped logits is 94.5% correct; this is a bug-level failure of the read path that the paper only notes.
9. **Observer effect**: report how often a bare question changes the move (E10).
10. **One head-to-head** with a published write-path method at this scale (a ControlNet-style conditioning branch as in UniMaia), since the paper names it as closest.
11. **A second game or a real pretrained expert** not trained by the authors. EuroSAT as run adds nothing.

---

## 5. Score and justification

**3 / 10.** The engineering is clean and the reporting is honest to a degree I rarely see, including an appendix of what failed. But a main-track paper needs a result, and here each candidate result dissolves on inspection. The theory is six elementary identities, one of them a tautology and one mis-described in Lean, sold in the abstract as proofs. The "exact ceilings" bound an interface nobody proposes, are computed on a different set from the numbers they are compared with, and are visibly exceeded in the paper's own Table 1. The read result equals a linear probe of the penultimate layer; the write result is a linear re-head of that layer and is matched by a policy trained from scratch on a ninth of the expert's budget; "say = do" is a copy task the system gets wrong one time in six where a pipeline gets it right always. The part a language model should contribute, understanding new wording, fails on more than half of the held-out *lose* phrasings, reads negations as their opposite, does not improve with a model eleven times larger, and is matched by token overlap. Everything is one or two seeds, one token, one toy game with mirror-image leakage, on development sets the authors say they looked at, with no comparison to the five recent systems the paper itself names as closest. As a workshop paper with the claims scaled to the evidence it would be fine.

---

## 6. Ranked to-do list (CPU-only, 4 cores)

1. **Run the decomposed baseline and make it the main comparison.** Multinomial logistic probes on `fc1` (and on all taps concatenated) for value / tactic / worst; per-mode logistic re-heads on `fc1` for win / lose / even; a 4-way intent classifier on the cached residual state with a "none" class as the router; print the move. Five seeds, same splits. Minutes of CPU. Then state plainly what the single-pass graft has that this lacks, and measure that (for example compositional or continuous instructions such as the strength dial with unseen templates, or instructions whose target was never a labelled class).
2. **Ablate the language model.** Writer input = TF-IDF; = frozen MiniLM-class sentence embedding; = LLM layer 0 mean-pool; = LLM residual at the chosen layer; = mean over all prompt positions at that layer. Report followed-phrasings on a blind set (item 3). Add the few-shot "emit win/lose/even" prompt baseline for all four LLMs. This decides whether there is any language-understanding claim to make.
3. **Build a blind, stratified phrasing benchmark** (≥100 per class; have a different model or person write it once; freeze; hash it in the repo before running). Report per stratum with bootstrap CIs. Retire the current "larger unseen set" to a dev set and say so.
4. **Fix the ceiling methodology and Table 1.** Compute every ceiling on exactly the evaluated indices; add the (argmax, argmin), ranking and "move + board" rows; replace "exact ceiling for output interfaces" by "for the argmax interface"; add the population statement in item 6. Correct E1–E6, E13.
5. **Replace the theory section with statements that have content**, and formalise them:
   - (a) *Kernel separation.* For a linear head `W` with non-trivial kernel: any function of the logits is constant along `ker W`, while a diagonal gain `W·diag(g)` is not; construct a two-unit example where every logit decoder is at chance on a target and a gain write is exact. This explains value/even and predicts when grafting beats a full-logit tool. Test it: probe value from `P_row(W)·a` versus `P_ker(W)·a` (closed form, seconds; I measured logits → 56.5%, full `fc1` → 76.2%).
   - (b) *Characterisation of the default write.* The set of policies reachable by gain+offset at the penultimate layer is exactly `{argmax(W·diag(g)·a + c)}`; it contains all logit shifts and negation and is contained in the linear re-heads of `a`. Corollary: the best linear re-head upper-bounds the write's training objective (convex; solve it and report the gap to 79.9 and to 88.4).
   - (c) *Actual attainment*: `∃ D, count D = Σ_y max_z …` in Lean.
   - (d) *Multi-step preservation*: if the gate is 0 at every generated position then the whole sampled sequence distribution equals the base model's (induction over positions, including the KV cache).
   - (e) *Finite-sample statement*: the in-sample ceiling over `n` points with `|Y|` fibres and `|Z|` answers overestimates the population Bayes accuracy by at most `O(sqrt(|Y||Z|/n))` with high probability, so the reported bound holds for unseen positions up to a stated margin.
   Delete Prop. 3 and Prop. 6, or make Prop. 6 match a port that exists and test it.
6. **Fair references and seeds.** Symmetry-deduplicated split; retrain the expert; scratch and fine-tune at equal total samples; a specialist per mode; `scratch_encoder` for reading; 5 seeds everywhere with CIs. The expert trains in about 25 minutes; each control run in 3–6 minutes.
7. **Multi-token evaluation.** Implement `generate()` with the gate evaluated per position. On 200 unrelated prompts report the fraction of 20-token continuations identical to the base model; on game prompts report multi-token answers ("column 3, because …" is not needed; "I will play column 3" is) and KL to base with the gate open. Report the observer effect (E10) and the *win*+question degradation.
8. **Rewrite to the evidence.** Abstract: drop "we prove" for identities; give *lose* on the blind set; say "24 prompts, two seeds"; say "argmax interface"; give the linear-probe and from-scratch numbers next to the headline numbers. Fix E7–E12, E14, E16. Remove or properly evidence the EuroSAT section (it needs a question whose answer is in hidden state and not in the logits). If items 1–2 show no advantage for the single-pass graft, reframe the paper as a negative/diagnostic study of residual-state instruction reading ("all-or-nothing, negation-blind, size-independent"), which the current data supports better than the positive framing.

---

## 7. Reproducing my checks

All run with `OMP_NUM_THREADS=1` in the project venv; none writes to the project.

- **Mirror leakage**: hash `planes` and `planes[..., ::-1]`; count test positions whose mirror is in split 0 → 7,204 / 20,000 (27 self-symmetric).
- **Two-level positions**: number of distinct legal scores per contested test position → 80.2% have exactly two.
- **Random baselines** (contested, all 20,000): uniform legal move → win 41.3 / lose 51.5 / even 46.2; uniform legal move other than the expert's argmax → lose 75.5; expert's second choice → lose 57.5, even 47.5.
- **Ceilings on subsets**: `04_ceilings.py`'s `ceiling()` applied to the first 5,000 / 4,000 test positions.
- **Richer output interfaces**: same `ceiling()` with key = (argmax, argmin) and key = full legal ranking + legal mask.
- **Linear probes**: `fc1` activations (forward hook) for 40,000 training positions, standardised; ridge (λ = 0.1) least squares onto one-hot value / tactic and onto the normalised target sets; evaluated on all 20,000 test positions (control on contested). value 76.2, tactic 98.9, even 76.1, lose 87.1, win 95.9. Raw board → value 58.9, even 59.5. Logits → value 56.5.
- **Value-conditional rule**: `where(value == win, argmin_legal(logits), argmax_legal(logits))` → even 83.0.
- **State-independent strategies**: best of the 120 column-priority orders on the first 5,000 test positions → 46.3 / 57.0 / 48.5.
- **Token-overlap 1-NN**: Jaccard over lower-cased word sets against training phrasings (batch 1, and batches 1+2).
- **Observer effect**: load `ckpt/graft_full_*_s{0,1}.pt` gate and writer, cached residual states for the 8 test questions from `cache/*last_all.pt` (layer 18), compare the steered argmax with the unsteered one on the first 4,000 test positions.
