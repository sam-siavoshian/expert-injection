# Second-round referee report: "Grafting a Frozen Expert into a Frozen Language Model"

Scope of this round: sections A to G as requested. Everything below was checked by reading sources and result files; nothing was trained, built or run through a language model, and the three blind data files were not opened (existence and sizes only: 15,626 / 6,910 / 11,575 bytes). The four known unfinished items (pending binding controls, two-experts placeholder and table, the "--" column of Table newfull) are not reported.

Short version. The revision is far more honest than the first submission: it now contains the decomposed pipeline, the blind benchmark, the linear and nonlinear probes, the observer effect, a generation function, and a limitations section that concedes the main point. Most first-round errors are fixed. What remains is (i) an abstract that puts a development-wording number in the sentence about blind material, (ii) several statements that the paper's own tables contradict, (iii) a causal story ("select, because blends switch") that no experiment isolates and that the paper's own data contradict in two places, and (iv) a single remaining positive claim, "delivery", that rests on an unequal comparison, one seed, one small language model and an undisclosed earlier run in which the effect was absent. The theory is correct, machine-checked for what it states, and textbook.

Scores: **NeurIPS 4/10** (reject for the main track, accept at a workshop). **Author scale 3/10.**

---

## A. Number verification

### A.1 Claims that match the result files (38 checked)

| # | Claim (location) | Source | Status |
|---|---|---|---|
| 1 | Final system follows 87.3% [82, 93] of blind instructions (abstract.tex:7; experiments_rest.tex:193) | `results/full_eval.jsonl` v3 | match |
| 2 | 68.0% with the regressing writer (abstract.tex:7) | `full_eval.jsonl` v1 | match |
| 3 | 88.7% for selecting writer with trained gate (Table newfull) | `full_eval.jsonl` v2sel | match |
| 4 | Opposite reading 10% final, 22% old (experiments_rest.tex:191, 193) | same, `A.opposite` | match |
| 5 | By category 97 / 87 / 80 / 90 / 83 (Table newfull) | same | match |
| 6 | Gate closed on 98.6% [97, 100] of 220 unrelated prompts; 100 / 100 / 95 by kind | same, 217 of 220 | match |
| 7 | 88.6% for the trained gate ("one in nine" opened) | v2sel | match |
| 8 | Replies identical on 215/215, 195/195, 217/217 closed-gate prompts | same | match (but see A.2 no. 9) |
| 9 | Blind questions 92 / 72 / 66 / 84 final, 76 / 68 / 43 / 74 old | `full_eval.jsonl` F | match |
| 10 | Development wording 96 / 83 / 66 / 99 | same | match |
| 11 | Blind questions that change the expert's play: 19% final, 96% old | same | match |
| 12 | First generated token names the played column 97.5% of 120 (93.3% old) | `full_eval.jsonl` E | match |
| 13 | 2.76M bridge parameters, 17 minutes, 2,910 selector prompts (374 unrelated, 213 questions) | `fused_full_v3_*.jsonl`, `select5_*.json` | match |
| 14 | Routing with word counts 92.3% [89, 95] against 98.6% [97, 100]; shared-word prompts 85 against 95 | `results/route_compare.json` | match |
| 15 | Instructions assigned to the right class 84.0% [78, 90] against 87.3% [82, 93]; questions left alone 92% against 81% | same | match |
| 16 | Selector rows of Table writers: 89.3% [84, 94], opposite 11; TF-IDF 88.0% | `results/pipeline_blind.json` | match |
| 17 | With 40 unrelated training prompts: 47% against 94% left alone | same | match |
| 18 | Table language: TF-IDF 88.0; SmolLM2-360M bridge block 87.3, best block 90.7 [85, 95]; mean embedding 80.0; few-shot 58.0 / 64.7 | `results/language.json` | match |
| 19 | Table writers, regress rows: 72.0 (lose 55.1), 68.0, 30.7, 61.3 (plain 70), 58.0 | `robust_blind.jsonl`, `convex_language.json` | match |
| 20 | Section 5.5: value 76.0, tactic 99.0; say-do 91 and 81 (lose), 93 and 86 (even); 45 of 48; 3.05M; 27 minutes | `fused_full_*.jsonl` (two seeds) | match |
| 21 | Kernel component 78.8, row space 56.7, hidden layer 78.9 (linear) | `results/pipeline.json` | match |
| 22 | Nonlinear readers: hidden 83.9 / 99.7, logits with legal mask 69.8 / 93.1 | `results/nonlinear_probes.json` | match |
| 23 | Most frequent value 53.7, tactic 86.8 | `results/majority.json` | match (see B, E13) |
| 24 | Closed-form reversal plays a solver-worst move in 94.5% | `results/ceilings.json` | match |
| 25 | Solved write on *even* 80.9; new linear head 84.7; gap 3.9 | `results/convex_write.json` | match (see A.2 no. 16) |
| 26 | Restarts agree to 2.8e-11; 60,000 training positions | same | match |
| 27 | Dial along the line to *lose*: 98.3 / 70.2 / 13.7 at 0.5 / 0.7 / 0.8 | same | match |
| 28 | Finite-sample margins 1.1 and 2.2 points (n = 11,691, delta = 0.05) | recomputed from Proposition 3 | match |
| 29 | Ranking interface margin "exceeds ten points" | recomputed, about 15 | match |
| 30 | Subset ceilings on the first 4,000: value 54.0, tactic 86.6; 2,327 and 2,931 contested | `ceilings.json` | match |
| 31 | Cross table: *lose* write gives a best move in 1.7%, *even* write in 63.3% | `pipeline.json` | match |
| 32 | Table control rows (random legal move 41.7 / 51.2 / 45.7; untrained expert 61.2 / 69.0 / 62.8; fine-tune 88.4 on *even*) | control result files through `paper/generated/numbers.tex` | match |
| 33 | Binding, bridge: 76.7 / 72.0 / 71.9 / 69.7; balanced 68 / 65 / 63 / 60 | `results/binding.jsonl` | match (see A.2 no. 6) |
| 34 | Binding, text: 20.0 / 15.0 / 50.0 / 44.6; most frequent value 54.2 | same | match |
| 35 | 900 prompts, 64 training symbols, 22 held-out symbols | same | match |
| 36 | Say-do in the final system 94 to 96% | `fused_full_v3_*.jsonl` | match (see A.2 no. 2) |
| 37 | Latency overhead 2.3% | `results/latency.json` | match (untrained bridge) |
| 38 | Conclusion: "about one instruction in ten was read as its opposite" | no. 4 | match |

### A.2 Mismatches, overclaims and misdescriptions, by severity

1. **The abstract reports a development-wording number as a blind result.** `abstract.tex:7`: "On instructions, questions and unrelated prompts written by independent parties and never read by us, the resulting system ... states the value of a position ... in 79.5% of cases". `\newQValue` (`make_tables.py:765-772`) is `questions.value.acc_open` of `fused_full_v3`, measured on the authors' two development phrasings of the value question. On the blind questions the same system scores **72.1%** (`\feNewQBlindValue`, Table newfull). *Fix:* write 72.1% in that sentence. The comparator should change too: against 72.1%, "most frequent value 53.7%" is the weakest reference available; a small network on the expert's five output logits reaches 69.8% (`experiments.tex:43`), a linear probe of the layer 78.9%, a nonlinear one 83.9%. On blind wording the headline "states what the expert never outputs" is two points above a reader of the outputs.

2. **Say-do agreement is not scored "over the whole vocabulary".** `experiments_rest.tex:52` and the caption of Table saydo say it is. The code takes the argmax over the five digit tokens: `experiments/03_fused.py:169` (`said = out["logits"][:, cand].argmax(1)`) and `experiments/11_saydo_detail.py:48`. This was E14 in round 1; the revision turned an omission into a false statement. It applies to the 94 to 96% of the final system as well. *Fix:* say "among the five column tokens", or rescore over the vocabulary. The whole-vocabulary number that does exist is the 97.5% of 120 generated replies.

3. **Selecting versus regressing and "the opposite": the text contradicts the tables.** `experiments_rest.tex:161`: the selecting writer "reads 11% ... as their opposite and then acts on it, where the regressing writer mostly did nothing". `limitations.tex:22`: the selecting writer "does this more often than the regressing writer it replaced". By the paper's own metric the regressing writers read *more* instructions as their opposite: 22% for the system it replaced (Table newfull, column 1), 15% and 19% for the convex regressors (Table writers), against 10 to 11% for selection. The gradient-descent regressor of Table writers has "--" in that column, so the sentence has no number behind it. *Fix:* delete both sentences or measure the missing cell; the honest statement is that selection roughly halves opposite readings and costs ten points on *win*.

4. **"Select, because blends switch" is asserted as the cause and never tested.** `abstract.tex:6`, `intro.tex:34`, `method.tex:62`, `experiments_rest.tex:159`, `limitations.tex:67`. No experiment separates "committing" from the other differences between the two writers: a 246k-parameter regression onto 256 gains (ridge weight picked on 68 development phrasings) against a 4 x 961-parameter classifier onto three fixed targets. The paper's own data speak against the explanation twice: (a) along the line to the *even* write the aggregate is graded, not a switch (`results/convex_write.json`, `dial.even`: 59.5, 61.0, 64.7, 72.1, 80.9 at 0.6 to 1.0), and only the *lose* line is quoted (`experiments.tex:89`); (b) Section 5.4 "A dial, not three switches" (`experiments.tex:145-149`) shows a regressing writer producing monotone graded behaviour at unseen levels. *Fix:* run the isolating control, which costs seconds: the same logistic selector applied softly (probability-weighted blend of the solved writes) against its argmax, and the regressed write snapped to the nearest solved write. Until then write "a selecting writer does better; one candidate reason is ...". Also state that the final system gives up the graded dial and the indirect requests of Section 5.4.

5. **"On the same positions" is false for questions and say-do.** `experiments_rest.tex:17` and `experiments.tex:19` say full-system numbers and their ceilings share the first 4,000 test positions. Questions are scored on 2,000 positions sampled at random from all 20,000 (`graft/fused.py:209`), say-do on 960 random positions (`03_fused.py:162`), blind questions on 1,000 (`20_full_eval.py`, section F). Only the control numbers use the first 4,000. *Fix:* compute the ceilings on the sampled indices, or evaluate questions on the first 4,000.

6. **Binding table mixes two metrics without saying so.** `experiments_rest.tex:244`: the main entries are exact match over the vocabulary; the parenthesised "averaged over the three values" entries come from `by_value`, which uses the argmax among the three symbols of the prompt (`experiments/17_binding.py:152`). *Fix:* state it, and report both metrics for every row. Related: `experiments_rest.tex:252` gives the no-information range as "14.6% to 30.8%"; the table's held-out-symbols column is 9.6%.

7. **"Within two points" is false.** `experiments_rest.tex:134`: "the other three language models are within two points of that" (87.3 at the bridge block, 90.7 at the best block). The others are 84.7 / 84.0 / 88.0 at the bridge block and 86.0 / 90.0 / 88.0 at their best block: up to 3.3 and 4.7 points away. *Fix:* "within five points, inside the confidence interval".

8. **Negation range is selective.** `experiments_rest.tex:137` gives "77% to 80%" for language-model states against 70% for TF-IDF. Across the language-model rows of the same table the range is 70 to 80% (Qwen-0.5B bridge block 70, SmolLM2-135M 73, Qwen-1.5B 73), on 30 items. *Fix:* give the full range and say 30 items cannot separate them.

9. **"Proposition 1(ii) observed" is a regression test of a no-op.** `experiments_rest.tex:199`, `limitations.tex:48`, `theory.tex:19`. With the gate closed the hook in `graft/api.py:233-243` returns `None` and Hugging Face `generate` runs unmodified; `base_generate` (`api.py:270-276`) is the same call without the hook. 217 of 217 identical replies cannot come out otherwise. *Fix:* call it a regression test. The empirical quantity is how often the gate closes, which the paper does report.

10. **The final reader is unprotected when the gate errs, and this is not reported.** `fused_full_v3_*.jsonl`, `preservation`: with the gate forced open on the 24 development unrelated prompts the top token survives in 4% and the KL to the base model is 13.3 nats. Section 5.5 (`experiments_rest.tex:76`) reports the far milder figures of the old system (KL 3.79 / 0.53). The final system has no quiet-reader term at all; preservation rests on the selector alone. *Fix:* report the final system's forced-open figures next to "2 of 3 replies unchanged", and say that a false opening rewrites the reply.

11. **Table newfull, "lose or even ignored: 0"** (`make_tables.py:749`; `20_full_eval.py:87`) counts only a closed gate. In the selecting systems an instruction can also be sent to the question or *win* class, which leaves the expert as it was: 6% of *lose* and *even* instructions in `select5_*.json`. *Fix:* count "no write applied".

12. **Caption of Table writers misdescribes the selector rows.** `experiments_rest.tex:150` says "contested positions among the first 4,000" and "followed = target set in more than 70% of positions". For the two selector rows, "followed" is classifier accuracy (`experiments/18_pipeline_blind.py:54`) and the target-set columns are looked up in the cross table of `pipeline.json`, computed on all test positions. Numerically close, differently defined from the rows above. *Fix:* apply the selected writes and score with the same code as the other rows.

13. **"Four kinds" of regressing writer, "58 to 72%".** `intro.tex:34`. Table writers has five regressing rows; the fifth scores 30.7%. *Fix:* "five kinds, 31 to 72%".

14. **Output readers: two sentences contradict each other.** `experiments.tex:43` reports 69.8% (value) and 93.1% (tactic) for trained readers of the logits. `experiments_rest.tex:276` says of the bridge reading the same logits (50.4 / 87.2) that "the five numbers the expert emits contain essentially nothing about these questions beyond the move itself", and calls 87.2 "at or below" a ceiling of 86.8. The bridge is a weak reader of logits; the logits hold 16 points of value accuracy that it does not find. The gap "hidden against output through the bridge" in Table read therefore overstates the gap between the two interfaces (about 28 points through the bridge, 14 with matched readers). *Fix:* rewrite line 276 and put the 69.8 / 93.1 row in the table.

15. **"A gap ... that no consumer of the output can close"** (`experiments.tex:52`) is a universal statement supported by two trained readers. No bound exists for real-valued logits; `limitations.tex:57` says so. *Fix:* "that the readers we trained did not close".

16. **The linear-head reference did not converge.** `results/convex_write.json`, `families.head.lose` and `.even`: `converged: false`, stopped at the 2,000-iteration limit. The 84.7% and the "3.9 points are the price" (`experiments.tex:84-85`) are a lower bound on the head and on the gap. *Fix:* run to convergence or say so.

17. Two values for the same quantity are used where each helps: value accuracy of the final system on development wording is 82.6% (1,000 positions, `20_full_eval.py`) in "better on every type" and 79.5% (2,000 positions, `03_fused.py`) elsewhere (`experiments_rest.tex:203`). `limitations.tex:34` uses 76.0%, the old system, for "the fused model". *Fix:* one number, one sample.

18. Minor. `experiments.tex:78` renders "within -0.0 points of the optimum" (`make_tables.py:604`). `experiments_rest.tex:253`: "ahead by 25 points where the wording suits the model": the held-out-wording gap is 21.9. `limitations.tex:35`: "wrong between one time in ten and one in five" describes the old system; the final one is at 4 to 6%. Abstract: "identical ... on 98.6%" is the gate-closed rate; 219 of 220 replies are identical.

---

## B. First-round errors

| Item | Status | Evidence |
|---|---|---|
| E1 evaluation set misdescribed | **Partly fixed** | `experiments.tex:19` now states the subsets; the statement is wrong for questions and say-do (A.2 no. 5). |
| E2 ceilings exceeded in Table control | **Partly fixed** | Subset ceilings added and the caption admits the mismatch; the table still prints all-position ceilings (98.7, 59.2) above unsteered values (98.8, 59.3). `experiments_rest.tex:276` repeats the pattern (87.2 "at or below" 86.8). |
| E3 "post-processor of the move" also gets the legal mask | **Not fixed** | Row label unchanged (`paper/generated/table_control.tex:13`); `graft/control.py:85` still concatenates `legal`. Its 77.3 on *lose* still exceeds the move-only ceiling. |
| E4 learning rate misreported | **Fixed** | `appendix.tex:56` states both groups and that they are not comparable. |
| E5 "three runs" | **Fixed** | `experiments.tex:155` says the runs differ in length and phrasing set. |
| E6 "not learning to play" without a reference | **Partly fixed** | Random-move reference added (`experiments.tex:119`). The untrained expert is 17 to 20 points above it, so the write does extract play from an untrained network; `experiments.tex:120` still concludes the opposite. Still the all-layer write (1.00M), not the default. |
| E7 "no cooperation from the expert's code" | **Fixed by disclosure** | `method.tex:31`. |
| E8 "skipped altogether" | **Fixed** | `method.tex:86` says the training code evaluates the batched expression; `api.py:242-243` does skip at inference. `method.tex:41` could say "at inference". |
| E9 preservation for any length | **Fixed in substance** | `generate` exists, the gate is evaluated once, Proposition 1(ii) added. The "verification" is tautological (A.2 no. 9). |
| E10 observer effect | **Fixed** | Reported in Table newfull; the final system changes play on 19% of blind questions. |
| E11 latency | **Partly fixed** | "a short verbalised tool result" (`experiments_rest.tex:98`). The 2.3% is still an untrained bridge (`experiments/12_latency.py`) and excludes the split execution and the key-value cache the method needs. |
| E12 "equally accurate on all four (80-85%)" | **Not fixed** | `experiments_rest.tex:364`, unchanged; 16 against 17 of 20 prompts. |
| E13 `majority.json` not produced by the code | **Not fixed** | `fused.py:243` defaults to 5,000 positions; the stored 0.53715 is 10,743 / 20,000. The call that produced it is not in the repository. |
| E14 whole-vocabulary say-do | **Not fixed, now worse** | A.2 no. 2. |
| E15 tautological Lean statement, attainment not proved | **Fixed** | `hidden_interface_exact` and the masking proposition are gone; `interface_ceiling_attained` (`Theory.lean:35-47`) now constructs an optimal decoder. |
| E16 novelty sentence | **Fixed** | `related.tex:31`: "we would not be surprised if they are folklore". |
| E17 references | **Cannot be checked offline** | 54 entries in `main.bbl`; the 2026 arXiv identifiers still need an area chair's check. |
| "Single most damaging objection" (pipeline) | **Addressed** | Section 5.8 and the first limitations paragraph concede it. |

Propositions versus Lean, round 1: the closed gate is now presented as a design property (`theory.tex:18`); attainment is proved; the tautology and the masking proposition were removed. All four first-round objections there are resolved.

---

## C. Theory against Lean

`grep` finds no `sorry`, `axiom`, `admit` or `native_decide` in `proofs/Proofs/`. The compiled `Theory.olean` (00:13:44) postdates the last edit of `Theory.lean` (00:13:33), and likewise for `Basic`, so the claim that the files build is plausible; I did not build.

| Paper | Lean | Same statement? | Comment |
|---|---|---|---|
| Prop. 1(i) | `fused_gate_closed` (`Basic.lean:34`) | yes | `h + 0 r = h`. Now called a design property. Fine. |
| Prop. 1(ii) | `generation_preserved` (`Theory.lean:59-67`) | yes | Induction on iterates under the hypothesis that the fused step equals the base step whenever the gate is closed. In the implementation the gate is evaluated once and later steps are the base step by construction, so the hypothesis is the code. Correct, with no content beyond the definition. |
| Remark 1 | `multi_expert_all_closed`, `_single_open` (`Theory.lean:211-225`) | yes | A sum in which all but one term is zero. Assumes every bridge reads the same `h` and adds at the same block. |
| Remark 2 | `hard_gate_optimal` (`Theory.lean:233-237`) | yes for the identity | It is the definition of `min`. The title "what a priced hard gate **learns**" and the sentence "the gate therefore closes ..." (`theory.tex:31`) are claims about straight-through training and are proved nowhere. The remark is also irrelevant to the final system, whose gate is a class of the selector. *Fix:* retitle "the optimal priced hard decision"; drop "therefore". |
| Prop. 2 | `interface_ceiling`, `interface_fibre_decomposition`, `interface_ceiling_attained` | yes | Lean needs `Nonempty Z`, omitted in the paper; harmless. Textbook, as the paper says. |
| Prop. 3 | not formalised (stated) | n/a | Both parts are correct; I recomputed the margins. The sentence at `theory.tex:68` ("no consumer exceeds ...") is valid because it suffices to apply part 1 to the decoder that is best under P. Two caveats: the 1.1 points are for n = 11,691, while the comparisons use subsets (2,327 contested gives 2.5 points; 2,000 random positions give 2.7); and test positions are a split of an enumerated set, not independent draws. *Fix:* quote the margin for the subset actually used. |
| Prop. 4(1) | `logit_decoder_blind` | yes | `W a = W a'` implies `dec(W a + b) = dec(W a' + b)`. |
| Prop. 4(2) | `kernel_offset_invisible`, `last_layer_additive_is_logit_shift` | yes | Linearity. |
| Prop. 4(3) | `gain_separates` (`Theory.lean:93-107`) | yes, and it is nearly vacuous | The witness is `g = e_i`: every other unit is set to zero (gamma = -1 on 255 of 256 units in the paper's parametrisation), which destroys the expert's computation. The hypothesis `a - a' in ker W` is not used. The statement is "two vectors that differ in a coordinate the head reads can be told apart after deleting all other coordinates", with a witness that depends on the pair. It does not show that an input-independent rescaling makes a quantity stored in the kernel available: `W diag(g)` still has rank at most k = 5. |
| Abstract, `abstract.tex:5` | same | **overstated** | "the component ... in the kernel ... is ... reachable by a rescaling of that layer" is not what `gain_separates` says. `limitations.tex:66` ("a rescaling there obtains a behaviour that no consumer of its ranking can obtain; both statements are theorems") is worse: no theorem compares a rescaling with consumers of the ranking; that comparison is empirical (an in-sample ceiling with hundreds of fibres, which the paper itself calls an upper bound only). *Fix:* "an additive write cannot expose it, a multiplicative one can separate any two such inputs"; remove "both statements are theorems". |
| Prop. 5(1), first sentence | `writeLogits_eq_rehead` | yes | |
| Prop. 5(1), second sentence | none | **not formalised** | "The reachable behaviours contain every such shift and are contained in the linear re-heads" (`theory.tex:98`) has no Lean counterpart. True and immediate. |
| Prop. 5(2) | `writeLogits_affine`, `write_objective_convex`, `write_dataset_objective_convex` | partly | Convexity on the whole space is proved. "Also under the box constraints" and "every local optimum is global" (`theory.tex:99`) are not stated in Lean. Both follow in a line. |
| Prop. 5(3) | `conditioned_write_objective_convex` | yes | Composition of a convex function with a linear map. |
| Prop. 6 | `last_layer_additive_is_logit_shift`, `film_negates_logits`, `argmax_neg_is_argmin` | yes | Arithmetic; argmin of the logits written as a write, as the paper now says. |
| Remark 3 | `blend_preferred_set_convex` (`Theory.lean:247-267`) | first sentence yes | Lean proves that for each action the set of blend weights at which it is weakly preferred to all others is convex. The paper's next sentence, "the chosen action is a step function that takes each action on one interval and never returns to it" (`theory.tex:119`), is not in Lean. **It is nevertheless correct**: under any fixed tie-break by index the chosen set is an intersection of open and closed half-lines. So the remark is correctly described. It is also true of every argmax classifier along every affine path of its logits, and it says nothing about how fast the aggregate moves, which is the property the paper's argument for selection needs (A.2 no. 4). |

Consequences for the text:

- `theory.tex:6`, "All statements except Proposition 3 ... are machine-checked": not exactly. Unchecked: Prop. 5(1) second sentence, the box-constraint and local-global clauses of Prop. 5(2), the second and third sentences of Remark 3, the "therefore" sentences of Remarks 1 and 2. *Fix:* "the displayed identities and inequalities are machine-checked; their one-line corollaries are not".
- `theory.tex:7`, "two empirical regularities ... are predicted": Prop. 4 permits hidden reads to beat output reads and does not predict that the expert stores value in the kernel; convexity at the last layer guarantees reliable training there and predicts nothing about earlier layers. *Fix:* "are explained".
- Nothing is vacuous in the sense of an unsatisfiable hypothesis. Several statements are definitional: `fused_gate_closed`, `hard_gate_optimal`, `multi_expert_*`, `logit_decoder_blind`, `gain_separates`.
- Novelty of the theory: Bayes-optimal decoding of a deterministic feature, Hoeffding with a union bound, the kernel of a linear map, convexity of a convex loss composed with an affine map, argmax of affine functions. All textbook; the paper says so for most of them. The contribution is their use as exact references in the experiments, which is good practice and not a theoretical result. Contribution 1 in `intro.tex:57` and the abstract's "We prove, and formalise in Lean 4" still present it as one.

---

## D. Leakage and fairness

**Blind protocol.** What I could verify from code: the ridge weight, the block and the selector's regularisation are chosen on training or development data (`15_language.py`, `21_convex_language.py`, `22_select_writer.py`); scripts print aggregates. What weakens the word "blind":

1. *The blind set served as a development set for the design.* Timestamps in `results/`: blind instructions were scored at 22:49 (`language.json`: every block of every model, with the per-block blind curve stored), 23:22 (`robust_blind.jsonl`), 23:38 (`convex_language.json`), 00:15 (the selecting system with a trained gate: 88.6% on the blind unrelated prompts), 00:27 (the old system), 00:29 (`pipeline_blind.json`), 00:39 (`route_compare.json`), and the final system at 01:14. The final design (select instead of regress, a fifth class for questions, the gate taken from the selector) was fixed after the blind scores of its two predecessors were known, and the paper's argument for it is made on blind numbers (Table writers, Table newfull). The appendix sentence "every configuration choice ... was made on training or development data" (`appendix.tex:39`) is true of hyperparameters and not of the architecture. *Fix:* say so, and have a fresh set written for the final number.
2. *Same generator, same strata.* Training phrasings and blind phrasings come from instances of a language model given the same description. 12 of 960 training instructions, 3 questions and **26 of 360 unrelated training prompts** coincided with a blind or development item after normalisation (`appendix.tex:35-37`). A 7% exact-collision rate says the two sets are samples of one distribution; the training unrelated prompts were written "in the same three kinds" as the blind ones (`data/train_v2_questions_unrelated.json`, written an hour after `unrelated_blind.json`). 98.6% is an in-distribution number. *Fix:* "independent parties" (`abstract.tex:7`) should read "separate instances of a language model"; add unrelated prompts from a public corpus.
3. `graft/prompts.py:254-294` loads the blind files to remove exact matches. That is a legitimate use; it removes only exact normalised matches, so near-paraphrases remain.
4. Cross-validation of the selector (`22_select_writer.py`, `LogisticRegressionCV`, 5 folds) is not grouped: instruction-plus-question pairs share the instruction text across folds. The chosen C = 0.01 is interior, so the effect is probably small. *Fix:* `GroupKFold` by instruction.

**Selector regularisation.** Chosen by cross-validation on training prompts only. Correct. The library hard-codes the result (`graft/api.py:189`, `C=0.01`), which is a value tuned on this benchmark presented as a default.

**TF-IDF against language-model state** (`24_route_compare.py:62`). Not equal: the grid for the language-model state is `[1e-3 ... 10]`, for TF-IDF `[1, 10, 100]`; the chosen C is not stored; the lexical baseline has no out-of-vocabulary feature, so a prompt with no known word falls to the class prior. The 47% against 94% of `experiments_rest.tex:168` comes from 40 unrelated training prompts without class balancing (`18_pipeline_blind.py`) and is mostly that artefact. The fairer comparison, 92.3 against 98.6 with non-overlapping intervals, is the one result in the paper that favours the language model, and it rests on one fit on a benchmark with the caveats above. *Fix:* same grid, log the chosen C, add an "unknown words" feature and a sentence-embedding baseline.

**Binding experiment** (`17_binding.py`).

- Held-out symbols are disjoint by first token (asserted at line 59). They come from the same categories as the training symbols.
- Clause order is randomised for every prompt at training and test (line 74), so there is no positional shortcut.
- One held-out wording. One seed. Qwen2.5-0.5B only, which is neither the paper's main model nor the final system, and it is run in ChatML without the system prompt its own template supplies (`graft/llm.py:34`), which can only hurt the zero-shot text rows.
- **The text baseline is not a fair comparison.** The bridge is trained for 2,000 steps on 900 prompts of exactly this format; the text rows are the unmodified model, zero-shot. Exact match over the vocabulary then measures format compliance as much as use of the fact: among the three symbols the text rows score 49.6 / 44.2 / 60.8 / 49.6 (no information: 37 / 33 / 37 / 35), so the gap to the bridge is 11 to 28 points, not "25 to more than 50" (`experiments_rest.tex:253`; `abstract.tex:10`). The missing row is the fact as text plus a trained value-independent vector or soft prompt of the same size, which gives the text condition the same adaptation.
- **An earlier run of the same experiment showed no advantage and is not mentioned.** `results/binding_v1.jsonl` (23:09; 18 training and 12 held-out symbols, 400 prompts): bridge 50.7% against text 55.4% on the held-out wording, 41.5% against 40.8% with both held out. The reported run (01:43) uses 64 symbols and 900 prompts. The held-out wording was thus evaluated twice, and the effect depends on the amount of bridge training. *Fix:* report both runs as a data-scaling curve.
- Losses are named correctly in 39 / 38 / 30 / 18% of cases, chance being 33. "Far less often" (`experiments_rest.tex:260`) hides that with both held out the bridge is below chance on one of three values; the result is closer to delivering one bit than a three-way value.
- "The frozen language model treats it as a fact about the position" (`experiments_rest.tex:264`) reads more into this than a trained vector that triggers the copying of a clause supports.

---

## E. Internal consistency

1. Abstract against Table newfull: 79.5% against 72.1% (A.2 no. 1).
2. Selection and opposite readings: text against Tables writers and newfull (A.2 no. 3).
3. "Blends switch" (`abstract.tex:6`, `method.tex:62`, `limitations.tex:31`) against the graded dial of `experiments.tex:145-149` and the graded *even* line (A.2 no. 4).
4. Outputs "contain essentially nothing" (`experiments_rest.tex:276`) against 69.8 / 93.1 from the same outputs (`experiments.tex:43`) (A.2 no. 14).
5. "Whole vocabulary" in text and caption against the candidate-restricted code and against `appendix.tex:50`, which says candidate restriction is the default (A.2 no. 2).
6. `theory.tex:19` cites Section 5.5 for the token-for-token check of whole replies; that check is reported in Section 5.7 (`experiments_rest.tex:199`). Section 5.5 checks the first token only.
7. `experiments.tex:120`, "the write does not turn an untrained network into a player", next to numbers 17 to 20 points above random play on the line before.
8. Remark 2 describes a priced trained gate; the final system has none. Section 5.5 analyses a system that Section 5.7 replaces; a reader has to track which of three systems each number belongs to. Limitations still quotes the old one (`limitations.tex:34-35`). *Fix:* make the final system the subject of 5.5 and move the old one to an ablation.
9. `README.md` says "Proposition 5" for convexity. Correct under the current numbering.
10. Contribution list (`intro.tex:57`) lists "the switch-like behaviour of blended writes" as theory. The theorem is per input; the switch-like aggregate is an observation on one of two lines.
11. "At any size we could run" (`abstract.tex:9`): four models from 135M to 1.5B, linear probes of frozen states on 150 items. Supported at that resolution; "no better" means "not distinguishable with intervals of ten points".

---

## F. Significance

**Correct?** The theory, yes. The experiments are mostly reported accurately at the level of individual numbers (38 of the claims I traced match). The errors are in what the numbers are said to mean: one headline number in the wrong sentence, one false description of a metric, three statements contradicted by the paper's own tables, and one causal claim without its control.

**New?** The system is a FiLM write, a cross-attention read and a hard gate between two frozen networks. Each part is known, and the related-work section now says so. The analysis that is the paper's own: exact in-sample ceilings for discrete interfaces used as references (good practice, textbook mathematics); the kernel and row-space decomposition of a probe (a clean observation, and standard in interpretability work on unembedding null spaces); convex solution of a last-layer gain and offset (a constrained re-head of frozen features, which is multinomial regression with a diagonal constraint); the reversal (argmin). None is a new result. The honest negative findings (a pipeline matches; the language model reads no better than word counts; a larger model does not help) are worth having on record and are the most credible part of the paper.

**Significant?** Not yet. A 0.59M-parameter policy for a 5 x 4 board, language models up to 1.5B run on a CPU, one seed for the final system, single-token answers. The paper's own conclusion is that the decomposed pipeline should be built instead. The remaining claim, delivery, is the one experiment in the paper whose comparison is not fair, and its controls are pending.

**NeurIPS score: 4/10.** Up from 3. Reasons for the increase: the paper tests its own thesis against the right alternative and reports the outcome; the blind benchmark exists; the theory no longer oversells identities; the code is cleaner. Reasons it is not higher: toy scale with no head-to-head against any published system; textbook theory presented as a contribution; a headline claim resting on the weakest experiment; the errors of A.2 nos. 1 to 5 in the abstract and main text.

**Author scale: 3/10.** It is above the bottom of the scale because it does more than connect working parts: it measures where the gain comes from and concludes, against its own interest, that most of it is not from fusion. It is far from 7 because nothing in it changes what a practitioner would do, and it says so.

**Venue.** Main track: reject. Workshop (interpretability, modular or neurosymbolic systems, negative results): accept after A.2 nos. 1 to 5 are fixed.

**The one experiment that would raise the score most.** Settle the delivery claim with an equal comparison, since it is the only advantage the paper still asserts. Same codes task, with these rows: (a) bridge reading the expert; (b) fact as text plus a trained value-independent vector or soft prompt of the same parameter count and steps; (c) fact as text, few-shot, in the model's own chat template; (d) the pending probe and oracle rows. Exact match and among-three for every row, accuracy per value, at least three seeds, at least five held-out wordings, the 18-symbol and 64-symbol runs as a curve, and language models from 135M to the largest that runs. If (a) beats (b) and the gap does not vanish with model size, the paper has a finding; if not, it is a careful negative result and should be titled as one. The larger alternative, which would move the score further and is out of reach on four cores, is a public pretrained expert (Maia or Lc0, or a public vision model) with multi-token answers against a trained tool-calling baseline.

---

## G. Library

Read: `README.md`, `graft/api.py`, `graft/solve.py`, `tests/test_graft.py`, `examples/quickstart_digits.py`, `pyproject.toml`. Not run.

**Is it easy to use?** For the case it was written for, yes. `ports`, `attach`, `fit`, `generate`, `save` and `load` are a small, readable surface; the quickstart is 66 lines; the README has an honest "what works and what does not" section. `graft.solve` is usable on its own and is the most reusable part.

**What breaks for a real user, by severity.**

1. **Any model that is not ChatML.** `graft/llm.py:34` hard-codes `<|im_start|>user ... <|im_start|>assistant`. Llama, Mistral, Gemma and Phi templates differ, and Qwen's own template adds a system prompt. The call does not fail; it runs the model off its template. *Fix:* `tok.apply_chat_template(..., add_generation_prompt=True)` with an override argument.
2. **Any model whose blocks are not at `model.model.layers`.** `llm.py:29` and `llm.py:46-50` (which temporarily replaces the layer list). GPT-2 (`transformer.h`), T5, and most multimodal wrappers raise `AttributeError`. *Fix:* a `layers_path` argument or a search for the block list; use hooks instead of swapping the `ModuleList`.
3. **GPU.** There is no device handling: `llm.py:22` loads float32 on CPU, `api.py:239` creates `torch.ones(1)` on CPU, bridge modules and cached tensors are created on CPU, `api.py:287` calls `torch.load(path)` with no `map_location`. Moving the language model to CUDA gives device-mismatch errors in the hook. Half precision is unsupported. *Fix:* a `device` and `dtype` argument to `attach`, `.to()` on the core, `map_location` and `weights_only=True` in `load`.
4. **A non-linear last layer.** `fit_steering` raises `ValueError` unless `head` is an `nn.Linear` fed directly by exactly one flat write port (`api.py:165-178`). Experts ending in a normalisation layer, an MLP head, a convolutional head, or with a skip connection around the port are refused, or accepted wrongly when the port does not feed the head directly (the shape check at `api.py:178` cannot detect an intervening activation). The README states the linear requirement. `fit` still works for such experts.
5. `pyproject.toml` declares `transformers>=4.45`, but `llm.py:22` passes `dtype=`, which older releases spell `torch_dtype`. The declared minimum is probably wrong; the environment has 5.27.
6. `api.py:189` hard-codes `C=0.01`, tuned on this paper's benchmark, and `class_weight="balanced"`. No way to set or cross-validate it.
7. `generate` (`api.py:224-267`): one prompt and one expert input per call, greedy only, no sampling or stopping arguments, the expert's input cannot change during the reply, and the modification lives in the key-value cache of the first step, so a generation config with `use_cache=False` silently drops it after the first token. The answer the bridge was trained for is the first token only (README says so).
8. `__call__` reads `self._x_shape`, which only `attach` sets (`api.py:308`); constructing `Grafted` directly fails later with an `AttributeError`. `__call__` uses the on-disk text cache and `generate` does not, so the two paths can disagree after the language model or template changes; the cache grows without bound.
9. Tests: five tests, all of which download a 135M model; none covers a second architecture, a GPU, a batch, or a prompt longer than a sentence. `test_closed_gate_is_the_base_model_for_a_whole_reply` tests the no-op path described in A.2 no. 9. The README's "97% in our run" for the quickstart matches `results/quickstart.log` (0.970 on 200 images, one run).
10. `solve_write` defaults to `offset=False` and `max_gain=3.0` (`solve.py:37`); the README calls it "the global optimum", which holds for the bounded gain-only family and only when `info["converged"]` is true. The function returns that flag and the README does not mention it.

---

## Verdict

The authors did what the first round asked and reported the result even where it went against them: the pipeline matches the fused model, the language model's reading is lexical, and a larger model does not help. That honesty is the paper's main asset and the reason the score rises. It does not rise far, because what is left to claim is small and not yet secured. The theory is correct and elementary. The system works on a toy game with one seed. The abstract places a development number in its blind sentence; the say-do metric is misdescribed; the argument for the final design ("select, because blends switch") is contradicted by the paper's own dial and by its own opposite-reading rates, and lacks a control that would take seconds; and the delivery result compares a trained bridge with an untrained text prompt, on exact match, in one small model, after an earlier run with fewer symbols showed nothing. Fix A.2 nos. 1 to 5, run the equalised delivery experiment with seeds and model sizes, and present the paper as what it is: a careful account of where the benefit of a latent interface does and does not come from.

**NeurIPS: 4/10, reject for the main track, accept at a workshop. Author scale: 3/10.**
