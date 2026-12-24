# Third-round referee report: "Grafting a Frozen Expert into a Frozen Language Model"

Scope: the five tasks set for this round. Everything was checked by reading sources, generated tables and aggregate result files. Nothing was trained, evaluated, built or compiled. The four held-out data files were not opened. One light computation was run: the value-class distribution of the test positions from `data/c4.npz` through `graft.fused.add_labels` (one thread), to settle item N1 below. The `[pending]` macros and the `BINDINTERP` placeholder are not reported.

## Short version

Most of round 2 is fixed, and fixed honestly. The headline claim that injection beats text has been withdrawn in the abstract, introduction, limitations, conclusion and README. The new numbers match the result files with one factual error and a handful of imprecisions. The three new Lean theorems say what the paper says.

What remains:

1. One false sentence in the binding section: the majority value is a draw, not a win (N1).
2. The isolating control for "select, not blend" is half of what was asked, and its eight points depend on an underconfident softmax, not on blending as such (A.2 no. 4).
3. The paper now states a null ("no better than text") more firmly than its own table supports: with the true value on both sides, injection is 2 to 11 points ahead of text in single runs (O1).
4. A few round-2 items were disclosed, not repaired, and three were not touched (`theory.tex:7`, Remark 2, ungrouped cross-validation).

**Scores: NeurIPS 4/10 (unchanged). Author scale 3.5/10 (was 3).**

---

## 1. Status of the round-2 findings

### A.2 (18 items)

| No. | Status | Evidence, and what is still wrong |
|---|---|---|
| 1 | **Fixed** | `abstract.tex:7` now quotes 72.1% (blind) against 69.8% (trained reader of the output) and 53.7%. |
| 2 | **Fixed** | `experiments_rest.tex:55` and the caption at `:43` say "five column tokens". `:48` says "whole vocabulary" for the bare move question, which is correct (`acc_open`, `graft/fused.py:200`). |
| 3 | **Fixed** | `experiments_rest.tex:169`, `limitations.tex:22`: 10 to 11% against 15 to 22%. |
| 4 | **Partly fixed** | See below the table. |
| 5 | **Fixed by disclosure; margin understated** | `experiments.tex:19`, `experiments_rest.tex:19`. "About three points" covers only the 2,000-position sample. The ceiling is computed on a different sample (first 4,000), so the two-sample margin is about 1.9 + 2.7 = 4.6 points at delta = 0.05 each. The gaps (22 and 12 points) survive. Fix: write "about five points". |
| 6 | **Fixed** | Every cell of Table binding gives both metrics; the caption says so. Still not in the text: with both held out the bridge names losses in 18% of cases, below chance (`binding.jsonl` row 0). |
| 7 | **Fixed** | `experiments_rest.tex:137` lists the values. |
| 8 | **Fixed** | `experiments_rest.tex:140`: "70 to 80%", "within noise". |
| 9 | **Fixed** | `experiments_rest.tex:212` calls it a regression test. Typo there: "token for token, This is". `limitations.tex:51` still says "we verified this". |
| 10 | **Fixed** | `experiments_rest.tex:213`: 4% and 13.3 nats. Matches `fused_full_v3_*.jsonl` (`top1_same_forced_open` 0.0417, `kl_forced_open` 13.30). |
| 11 | **Fixed** | Table newfull row "left unsteered (gate closed or no write)": 16 / 6 / 6. The 6 comes from the offline selector files, not from `full_eval.jsonl` (`make_tables.py:749-750`); say so in the caption. |
| 12 | **Fixed by caption** | `experiments_rest.tex:152`. Not rescored with the same code. |
| 13 | **Fixed** | `intro.tex:34`: "between 31 and 72%". |
| 14 | **Partly fixed** | `experiments_rest.tex:300` is rewritten and cites 69.8 / 93.1. It still says the reader lands "at or below the exact ceilings" with 87.2 against a ceiling of 86.8. 87.2 is above 86.8. Fix: "at the ceilings, within sampling error". |
| 15 | **Fixed** | `experiments.tex:52`: "between the readers we trained ... a measurement, not a bound". |
| 16 | **Partly fixed** | `experiments.tex:84` says the re-head is a lower bound. The next line (`:85`) still says "The 3.9 points ... are the price". It is at least 3.9. `limitations.tex:29` quotes 84.7 with no caveat. `README.md:89` still says `solve_write` "returns the global optimum" without the convergence flag. |
| 17 | **Fixed** | `experiments_rest.tex:217` gives both samples; `limitations.tex:34` uses the final system. |
| 18 | **Fixed** | All four minor points. |

**No. 4 in detail.** The control exists (`experiments/25_select_vs_blend.py`) and the text now separates "what is fitted" from "how it is used" (`experiments_rest.tex:161-166`). Three problems remain.

- (a) Half the requested control is missing. Round 2 asked for the soft selector against its argmax *and* for the regressed write snapped to the nearest solved write. Only the first was run.
- (b) The blend is not a neutral blend. The weights are the softmax of a logistic regression fitted with C = 0.01, which is underconfident: 72 of 150 blind instructions have confidence below 0.9. The blend runs over five classes, three of which have zero write, so it is mostly shrinkage towards "no write". The result file shows exactly that pattern and the paper does not report it: target-set rate under the blend is **92.9 on *win* (select 88.4), 64.8 on *lose* (82.8), 74.4 on *even* (75.3)**. The eight points are a property of this selector's temperature. A sharper softmax would shrink the gap continuously to zero.
- (c) `experiments_rest.tex:166` ("the rest of the distance ... comes from fitting a classifier instead of a regression") is an unisolated attribution. The regressors and the five-class selector also differ in training data (1,123 phrasings against 2,910 prompts) and in class structure.

Further: the control was run on the blind set that served as the development set, and the interval is [2, 14]. `theory.tex:109` still attributes the convex writer's failure to "the expert's decision rule and not ... optimisation", which contradicts `experiments_rest.tex:166`: that sentence assigns about 20 of the 28 points to classifier against regression.

Fixes: report the by-behaviour numbers; add a temperature sweep and the snap control; write "consistent with" at `experiments_rest.tex:165`; delete or soften `:166` and `theory.tex:109`.

### E (11 items)

| No. | Status | Comment |
|---|---|---|
| 1, 2, 5, 6, 10, 11 | **Fixed** | |
| 3 | **Mostly fixed** | `intro.tex:34` now says "which suggests"; `limitations.tex:31` and `method.tex:62` state that the *even* line is graded. Residue: `theory.tex:109` (above). |
| 4 | **Fixed** except the "at or below" clause (A.2 no. 14). |
| 7 | **Fixed in wording; one misdescription left** | `experiments.tex:119` says "The same write applied to an untrained expert" directly after the paragraph on the penultimate-layer write (0.16M). The run is the all-layer write (`control_main_*.jsonl`, `random_expert_film`, seven ports, 1.00M). Fix: "the all-layer write". "By exploiting the legal-move structure" (`:120`) is an untested explanation. |
| 8 | **Partly fixed** | A sentence at `experiments_rest.tex:4` and at `theory.tex:33`. The structure is unchanged: Section 5.5 still analyses the superseded system at length. `method.tex:89` calls the 3.05M system "our main configuration"; the final one has 2.76M. |
| 9 | n/a | `README.md:89` "Proposition 5" is correct (remarks have their own counter). |

### C (unformalised or overstated theory)

| Item | Status |
|---|---|
| `theory.tex:7` "are predicted" | **Not fixed.** Unchanged. Fix: "are explained". |
| Remark 2 title "What a priced hard gate learns", and "therefore" (`theory.tex:29, 32`) | **Not fixed.** A scope sentence was added (`:33`); the title and the inference are unchanged and `hard_gate_optimal` is still the definition of `min`. |
| `theory.tex:6` "Every statement except Proposition 3 ... is machine-checked" | **Partly fixed.** Appendix C now lists the gaps (cross-entropy convexity as a hypothesis; the aggregate sentences of Remark 3). Not listed and not formalised: Proposition 5(1), second sentence ("The reachable behaviours contain every such shift and are contained in the linear re-heads", `theory.tex:100`). Fix: add it to `appendix.tex:96-98`. |
| Prop. 5(2), box constraints and local = global | **Fixed** by the two new theorems (Section 4 below). |
| Remark 3, second sentence | **Fixed** by `blend_action_never_returns`. |
| Prop. 4(3) near-vacuous | **Fixed by caveat** (`theory.tex:88`). Abstract wording now matches the theorem. |
| "both statements are theorems" | **Fixed** (`limitations.tex:69`: "a theorem ... a measurement against a bound"). |
| Prop. 3: margin for the subset used; inputs not independent draws | **Partly.** Subset margin now quoted (understated, A.2 no. 5). The iid assumption is stated as a hypothesis (`theory.tex:59`); that test positions are a split of an enumerated set with mirror images is not put next to it. |
| Textbook theory listed as contribution 1 | **Unchanged** (`intro.tex:58`, `abstract.tex:5`). A judgement, not an error. |

### D (fairness)

| Item | Status |
|---|---|
| Blind set used as a development set | **Fixed** by disclosure (`appendix.tex:40`, `limitations.tex:55`) and by the fresh set. |
| "Independent parties" | **Fixed in the paper.** `README.md:136, 138-140` still say "written independently". |
| Never-read claim | **New contradiction.** `appendix.tex:38` discloses that one blind instruction was displayed by an error message. `experiments.tex:22` ("only aggregate scores on it were ever printed"), `appendix.tex:36` ("We never printed the blind benchmark's contents"), `limitations.tex:55` ("was not read"), `abstract.tex:7` ("not read by us") and `README.md:137` ("never read by the authors") say otherwise. Fix: "except for one instruction shown by an error message" at `experiments.tex:22` and `appendix.tex:36`. |
| Fresh set: overlap with training | **New, unreported.** For the blind sets, training items coinciding with a blind item were removed (12 of 960 instructions, 26 of 360 unrelated prompts). The fresh set was written after training by the same generator and `26_fresh.py` does no such check. At the earlier collision rates one expects one or two of 120 instructions and several of 120 unrelated prompts to be verbatim training items. Fix: report the number of normalised coincidences and the scores without them. This needs no second scoring run. I could not check it without opening the file. |
| Unrelated prompts from a public corpus | **Not done.** |
| Ungrouped cross-validation of the selector | **Not fixed.** `22_select_writer.py:57` still uses `LogisticRegressionCV(cv=5)`. `appendix.tex:46` says the five-class selector was "fitted with a fixed regularisation weight"; the code cross-validates over four values and picks 0.01. Fix the sentence or the code. |
| TF-IDF against language-model state | **Disclosed only.** `experiments_rest.tex:178` now says "from a grid suited to each representation". Grids still differ (`24_route_compare.py:62`), the chosen C is not stored, there is no out-of-vocabulary feature and no sentence-encoder router. |
| 47% against 94% with 40 unrelated prompts | **Not fixed.** `experiments_rest.tex:176-177` still presents an unbalanced, out-of-vocabulary artefact as the language model's "sample efficiency", under the heading "Where the language model does matter". |
| Binding: unequal training of the text baseline | **Fixed.** Text + one trained vector, few-shot text, oracle, probe and random-expert rows; the claim is withdrawn. Remaining inequalities, disclosed or visible: 300 against 900 training prompts, one vector against three, solver's value against the expert's. The few-shot row uses ChatML without the model's own system prompt (`17_binding.py:110`). |
| Binding: earlier run | **Fixed** (table rows and `experiments_rest.tex:286`). The reported figures are rescaled by 1500/1536 (`make_tables.py:871`) and the paper does not say so; see N5. |
| One seed, one model, one held-out wording | **Unchanged, disclosed** (`experiments_rest.tex:287`). Seeds pending. Note for the pending runs: `--seed` also redraws the training prompts and the four test sets (`17_binding.py:38, 92-97`), so the seed range will mix bridge variance with test-set variance, and `pick()` in `make_tables.py:801` takes the last seed-0 row, so the pending text-fact run will overwrite the 77.5 now in the abstract. |

First-round leftovers seen in passing: E3 (post-processor label) fixed; E12 fixed (`experiments_rest.tex:388`); E13 fixed (`graft/fused.py:243`, `09_games_and_zeroshot.py:65`); E11 unchanged (the 2.3% is an untrained bridge of the first architecture, `12_latency.py:25-27`, and it is now the paper's only remaining motivation, `intro.tex:45`).

---

## 2. New numerical claims against the result files

Checked and **matching**:

- Select against blend (`select_vs_blend.json`): 87.3 / 79.3, paired difference 8 [2, 14], 72 unsure, 74 / 57 on those, opposite 10 / 18. Paired counts 16 against 4 (exact two-sided p = 0.012).
- Fresh set (`fresh_test.json`): 87.5 [81, 93] of 120; 100 / 83 / 92 / 96 / 67 by category; opposite 7.5%; gate closed 98.3 [96, 100] of 120.
- Timestamps agree with the protocol: selector 00:33, final checkpoint 01:00, `data/fresh_test.json` 02:03, result 02:06, one log, one state cache.
- Binding table: all 10 rows, both metrics and the balanced column recomputed from `binding.jsonl`, `binding_fewshot.jsonl`, `binding_v1.jsonl`.
- Binding text: 76.7 / 72.0 / 71.9 / 69.7; 47.4 and 39 (random expert); 65 balanced; loss 38%; oracle 84.0 (loss 61%); gap 12; text 15.0 to 50.0 and 44 to 61; few-shot 42.5 and 50.4; text + vector 77.5 and 84.0, above the bridge on all four sets; 896 trained parameters; 300 prompts.
- Probe row 52.2: the log shows a final loss of 1.58 against 0.31 for the oracle, so "did not converge" is accurate.
- Two experts (`two_experts.json`): 1.4% and 2.7% on unrelated prompts, never both; 34%; five of six.
- Joint router (`joint_router.json`): 18 image training questions, 2,928 prompts, 100% and 99% to the game expert, none to the image expert, 86.0%, 98.6%, five of six, 22 of 24.
- Forced open, final system: 4% and 13.3 nats; 3 wrongly opened prompts, 2 replies unchanged.

**Mismatches and misstatements:**

| # | Location | Paper | Result files | Fix |
|---|---|---|---|---|
| N1 | `experiments_rest.tex:269` | "54.2% of positions are **wins** for the player to move, and a bridge that learned only 'say whatever the prompt assigns to *win*' would score that much" | On the 1,500 evaluated positions: win 30.5%, **draw 54.2%**, loss 15.3% (`graft/fused.py`: value 0 = win, 1 = draw, 2 = loss; recomputed, and consistent with every `by_value` row). | "54.2% are draws ... 'say whatever the prompt assigns to *draw*'". |
| N2 | `experiments_rest.tex:270` | The untrained-expert bridge "learns roughly that" | Recall by value on held-out symbols: win 0.44, draw 0.58, loss 0.16; on the held-out wording: win 0.68, draw 0.29. It is not a constant answer. It scores 47.4, **below** the 54.2 of the constant answer, with balanced accuracy 39 against chance 33. | Describe it as below the majority rate and slightly above chance when balanced. |
| N3 | `abstract.tex:10`, `intro.tex:42` | 72.0% "(47.4% when the expert is untrained)" | The no-information reference is 54.2% (always the draw symbol). 47.4 is the weaker comparator. | Quote 54.2, or the balanced pair 65 against 39 (chance 33). |
| N4 | `experiments_rest.tex:278` | Text + vector is "7 points below the injected true value" | 6.5 on held-out symbols only. Other sets: 2.5 (seen), 9.1 (held-out wording), 11.0 (both). | "2 to 11 points below, depending on the test set". |
| N5 | `experiments_rest.tex:286`, table row "earlier run" | 78.4 / 65.0 / 49.5 / 40.5 | `binding_v1.jsonl` stores 80.3 / 66.6 / 50.7 / 41.5. The generator multiplies by 1500/1536 because that run divided 1,536 scored items by 1,500. The correction is right (`says_one_of_three` = 1.024 in the file). It is undisclosed. | One clause in the caption. |
| N6 | `experiments_rest.tex:437`, `table_twoexperts.tex:9` | Image gate opens on "92%" of blind game questions | 0.925 = 74 of 80. Python rounds 92.5 to 92. | "74 of 80" or 92.5%. |
| N7 | `experiments_rest.tex:437` | "34% of the blind game instructions" | n = 100: *lose* and *even* only; the 50 *win* instructions were not evaluated (`23_two_experts.py:32`). | "of the blind *lose* and *even* instructions". |
| N8 | `experiments_rest.tex:443` | 86.0% "(\feNewFollowed{} without the image class)" | 86.0 is class accuracy; the 87.3 cited is "followed" (played out). The like-for-like figure is `\rcLLMInstr` (also 87.3, by coincidence). Not reported: with the joint router 78.75% of blind game questions leave the expert alone, against 81% without it. | Cite `\rcLLMInstr`; add the 79 against 81. |
| N9 | `experiments_rest.tex:207` | "The blind numbers replicate" | Aggregate yes (87.5 against 87.3). By behaviour: *lose* followed 75% (blind 86%), *win* 95% (88%), *even* 92.5% (88%); 10% of *lose* and *even* left unsteered (blind 6%). | Add the by-behaviour line. |
| N10 | `abstract.tex:9`, `limitations.tex:73` | "one instruction in ten is read as its opposite" | 10% of *win* and *lose* instructions (10 of 100), which is 6.7% of all 150; 7.5% (5% of all) on the fresh set. `README.md:117` has it right. | "one *win* or *lose* instruction in ten". |

Not errors, but missing from the new sections:

- Table binding has no intervals. The trained rows score 1,500 positions on only 100 (or 60) test codes from a single training run; the untrained rows use 240 positions (standard error about 3 points).
- `experiments_rest.tex:445` ("The readers need no retraining") is an argument. The joint router was scored for routing only; no answer was generated through it.
- `limitations.tex:47` says the joint router "removed the collision". Simultaneous opening is removed by construction; 2 of 24 image questions (1 of the 6 unseen) are still sent to the game expert.

---

## 3. Abstract, introduction, limitations and conclusion, README

No sentence in the four files still asserts that injection beats text. The withdrawal is explicit (`abstract.tex:10`, `intro.tex:41-45`, `limitations.tex:6`, `limitations.tex:72`, `README.md:119-123`). What I would still change:

**Over-claims, in either direction**

- **O1.** `intro.tex:41` (heading "... and no better than it uses text"), `README.md:120-122` ("with equal training it is not"), `limitations.tex:72` ("so this is not an advantage of injection"). The table does not show a null.
  - The bridge (expert's information, about 79% accurate) is 5.5 points below text + vector (solver's true value): unequal information.
  - With the true value on both sides, injection through three vectors is ahead of text + one vector on every test set: 82.9 / 84.0 / 93.1 / 85.4 against 80.4 / 77.5 / 84.0 / 74.4. Those are single runs with 900 against 300 training prompts.
  - The supported statement is `intro.tex:45`: "no accuracy advantage that we could demonstrate". The rows that decide it are the pending ones. Use that wording in all three places until they land.
- **O2.** `abstract.tex:4`: "the first is the larger part". The paper's own finding is that fusing contributes nothing measurable (`limitations.tex:6`: "We have no evidence that fusing buys accuracy"). Fix: "the first accounts for all of the gain we could measure".
- **O3.** `abstract.tex:10`, `experiments_rest.tex:251, 265`: "Nothing the bridge learned can point at a symbol it never saw, so ... the frozen upper blocks must be combining". The reader's output is an MLP of the query plus the attention summaries (`graft/bridge.py:223`), so the trained bridge sees the prompt state that encodes the code. The inference is not forced for the bridge row. The clean evidence is the oracle row (three prompt-independent vectors, 84% on unseen symbols). Fix: rest the sentence on the oracle row.
- **O4.** `intro.tex:8`: "two weaknesses that no amount of prompt engineering removes". Section 5.8 shows that a tool with a richer interface (a probe of the hidden layer, a solved write selected by a classifier) removes both. The weaknesses belong to an output-only tool. Say that.
- **O5.** `intro.tex:39`: "Where its state did help is in knowing what is not an instruction". Rests on one fit with unequal regularisation grids (D).
- **O6.** `README.md:122-123`: "an exact guarantee that the language model is untouched when the gate is closed" as something grafting "keeps". A pipeline that does not call its tool is also untouched.

**Contradictions**

- `intro.tex:28` gives 56.7% for "the outputs" (linear reader) and says the kernel "is where the value of a position lives". `abstract.tex:7` and `experiments.tex:53` give 69.8% for a trained reader of the outputs and say part of the value is recoverable from the logits. Fix: quote 69.8 in the introduction as well.
- The never-read sentences against `appendix.tex:38` (D).
- `theory.tex:109` against `experiments_rest.tex:166` (A.2 no. 4).
- `README.md:89` against `experiments.tex:84` (A.2 no. 16).
- `README.md:146`: "the two critical reviews"; `notes/` holds three, and this is the fourth.

**Residual implication that the text route is inherently poor (main text, not the four files)**

- `experiments_rest.tex:26` (heading "The base model cannot use a textual tool result at this scale") and `table_read.tex:8` ("board + expert's move as text (tool call)", 27.5%, set against 89.5% for the fused model). This is the same untrained baseline that produced the withdrawn binding claim. A disclaimer was added at `:31`, but the equal-training row (text + one trained vector, SmolLM2-360M, the four questions) was never run for the main testbed. Fix: run it, or relabel the row "untrained" and change the heading to "does not".
- `experiments_rest.tex:239` repeats it ("often fail to use even a sentence that states the answer").

---

## 4. The three new Lean theorems

Read from `proofs/Proofs/Theory.lean`; not built. No `sorry`, `axiom`, `admit` or `native_decide` in either file. All three names are present in the compiled `Theory.olean`. That file is dated 02:25:45; the source was last written at 02:26:20, 35 seconds later, so a rebuild is needed before "builds" (`appendix.tex:86`) can be asserted for the current source.

| Theorem | Lean statement | Paper | Verdict |
|---|---|---|---|
| `write_dataset_objective_convex_on` (`:180-185`) | For non-negative weights, losses convex on the whole logit space and any convex set C of writes, the weighted sum of losses of `writeLogits` is `ConvexOn ℝ C`. Proof: restriction of the unconstrained theorem. | `theory.tex:101`: "convex ... also under the box constraints of a bounded write" | **Same statement.** That a box is convex and that cross-entropy is convex are hypotheses; the appendix says the second. |
| `write_local_min_is_global` (`:189-195`) | If θ₀ ∈ C is `IsLocalMinOn` for that objective on convex C, then it is `IsMinOn` on C. One line from Mathlib's `IsMinOn.of_isLocalMinOn_of_convexOn`. | `theory.tex:101`: "every local optimum is global" | **Same statement.** The theorem is about a local minimum. A solver stopped at its iteration limit (the re-head, `convex_write.json`) is not one, so the docstring's "a solver that stops at a local optimum has found the best write" does not cover that run. The paper claims this only for the dataset objective; the docstring of `conditioned_write_objective_convex` asserts it for the conditioned writer without a theorem. |
| `blend_action_never_returns` (`:289-295`) | If action j is weakly preferred to all others at blend weights t₁ and t₃, it is at every t₂ between them. From convexity of the preferred set, via `ordConnected`. | `theory.tex:121`: the chosen action "takes each action on one interval and never returns to it" | **Same content, for weak preference.** The "chosen action" under a tie-break rule is a one-line corollary (the strict-preference sets are convex for the same reason) and is not in Lean. Stated for two writes; the experiment blends five class prototypes, where the same argument holds on the simplex. As in round 2: true of every argmax along every affine path, and silent on how fast the aggregate moves. |

Also checked: `kernel_separation` (`:112-118`) is the conjunction of `logit_decoder_blind` and `gain_separates` and matches Proposition 4. Every theorem name cited in the paper exists in the two files. `proofs/README.md` is the unedited GitHub template. The header comment of `Theory.lean` omits the two blend theorems.

---

## 5. Assessment

**NeurIPS: 4/10 (unchanged). Reject for the main track; accept at a workshop.**

**Author scale: 3.5/10 (was 3).**

The revision is more correct and more trustworthy: the fresh one-shot set replicates the headline (87.5 against 87.3), the equal-training control was run and its outcome reported against the authors' interest, and the theory is now formalised where the text said it was. That raises confidence in the paper, not its significance. With the delivery claim withdrawn there is no positive result left for the architecture: a 5 x 4 game, language models up to 1.5B on four CPU cores, textbook theory, and a conclusion that the pipeline should be built instead. What survives are two findings that do not need a language model (the kernel of the head holds what the output discards; a solved last-layer gain reaches a behaviour above the ranking ceiling) and an untested cost argument.

**Venue.** A workshop on interpretability, modular systems or negative results, after N1 to N3, O1, O2 and the never-read contradiction are fixed. Not the main track of NeurIPS, ICML or ICLR in this form. Reframed around the interface results, a TMLR submission is realistic.

**The one experiment that would raise the score most.** Take the two surviving claims to a public pretrained expert at real scale, against an equally trained text route. Concretely: Maia-2 or Lc0 (or KataGo) with a language model of a few billion parameters on a GPU, and three systems given the same data and steps:

1. the graft;
2. a pipeline that probes the same hidden layer, writes the result into the prompt and trains one soft vector;
3. a tool call that returns outputs only, with the same trained vector.

Measure (a) questions whose answer is not a function of the policy output, with the kernel and row-space split; (b) strength control by a solved last-layer gain against post-processing of the policy (temperature, top-k), scored against rating-labelled human games; (c) wall-clock latency at matched accuracy, with multi-token answers and three seeds. If (a) and (b) hold on an expert the authors did not train, the paper has a result about interfaces that practitioners can use. If the graft also wins (c) at equal accuracy, it has its architecture claim back. The cheap precondition, already queued, is to finish the binding matrix (seeds, probe-as-text, probe through vectors trained on true values) and to write the conclusion that matrix supports, whichever way it falls.
