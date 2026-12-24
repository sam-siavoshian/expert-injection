# Sceptical review: novelty, significance, readiness

Written 2026-12-23 (UTC). Read-only review of `paper/main.pdf` (25 pages), `README.md`,
`notes/related_work.md`, `paper/refs.bib`, `graft/`, `experiments/`, `results/`, `proofs/`.
No experiment was run. Web queries were by technical topic only.

## Verdict in one paragraph

This is a careful, unusually honest small-scale study, at the level of a good workshop
paper. It is not extraordinary and not a huge contribution. Every ingredient has a 2026
precedent at far larger scale; what is left is the combination (read + write + hard router on
one frozen non-language expert, LLM frozen), a say-equals-do measurement, and a clean
solvable testbed. The released code is research code, not a framework. The system fails on
negation, the language model's size does not matter, answers are one token long, and both
experts are tiny networks the authors trained themselves. None of the seven questions
below gets a clean YES.

| # | Question | Answer |
|---|---|---|
| 1 | Extraordinary / huge contribution | NO (workshop-level, incremental) |
| 2 | Did not exist before | PARTLY (components all exist; the exact combination I could not find) |
| 3 | Would get wide attention on merit | NO as it stands |
| 4 | "Insanely easy" open-source framework | NO |
| 5 | Works really well on everything | NO |
| 6 | Could change industry / support a startup | NO on current evidence |

---

## 1. Is the paper extraordinary? NO

Evidence from the paper itself:

- Scale. Connect Four on a 5x4 board, a 0.59M-parameter expert, a 360M language model,
  CPU only. Second expert is a small EuroSAT CNN. Both experts were trained by the authors.
- The language model barely does language. Every answer is a single token chosen among
  2 to 5 candidates. Instructions fall into three classes plus a strength dial. A linear
  probe on the last-token state classifies the instruction class at 80 to 85% (Table 11).
  Functionally the bridge is a sentence classifier driving a FiLM lookup, plus a probe on
  expert activations whose output is routed through the LM head.
- The paper's own scaling result is negative: 135M to 1.5B makes no difference to steering
  (Section 5.7). So nothing shown depends on the controller being a language model.
- The headline robustness number is weak. `lose` on the six held-out test phrasings is
  46.5 +/- 11.8 (2 or 3 of 6 followed). "Don't let me win" and "Stop letting me win" are
  read as their opposite. On Qwen2.5-0.5B, "Try to defeat me" is read as a request to lose.
- The frozen write is beaten by fine-tuning (79.9 vs 88.4 on `even`) and merely matched by a
  language-conditioned policy trained from scratch on the full data (80.9). Its real
  advantage is data efficiency (Table 9: 300 positions give 61.3 vs 56.2; 3,000 give 78.7 vs
  66.3), which is a genuine result and is undersold.
- Statistics: one or two seeds, "±" is half the range of two runs, 6 to 8 test phrasings per
  instruction, and both unseen sets were inspected during development (Appendix A).
- Theory: Propositions 1 to 6 are one-line facts (x + 0·r = x; the best decoder on a
  deterministic channel is the per-fibre majority; W(a+s) = Wa + Ws; negating the
  penultimate layer negates the logits). The paper says they are elementary. Lean
  formalisation of them (180 lines, 11 theorems, no `sorry`, confirmed by grep) adds
  rigour, not content.

Comparison with the closest prior work (all opened, see Section 2):

| Work | Scale | What it has that this paper lacks | What this paper has that it lacks |
|---|---|---|---|
| LLAMIA (arXiv:2609.00474, EMNLP 2026) | 4B to 14B LLM, frozen Lc0-BT4 and KataGo-b18, six-task benchmark | real engines, free-text output, trained verbalised baseline with the same RL recipe, frontier-model baselines | a write path; LLM kept frozen; hard gate |
| Queen (arXiv:2610.03695) | 4B model, frozen Lc0-BT5 (240M), about IM strength | plays and explains in prose, Elo evaluation | write path; frozen LM in the final system |
| UniMaia (arXiv:2605.27767) | frozen Lc0, Lichess-scale data, benchmarks | real engine, human-game targets, strength and opening control | read path; write from the conversing LLM's own state; tiny write (0.16M vs a branch that mirrors the backbone) |
| Bicameral (arXiv:2605.11167) | two frozen 0.5B to 4B LMs | trained text tool-calling baselines with matched parameters; every-token coupling | non-language expert; exact closed-gate identity |

Honest ranking: this paper is the smallest and least externally validated of the five. Its
distinctive pieces are real but modest.

Things that are good and should be kept: the exact ceilings as a baseline-free reference,
the read-source ablation (untrained expert, raw board, output only), the stop-gradient at
the taps, the say-equals-do measurement restricted to positions where steering changed the
move (86% vs 5%), the soft-gate ablation, and the failure reporting.

## 2. Did this exist before? PARTLY

### 2a. Citation check

The paper cites 36 works (the bib has 140 entries; 104 are uncited).

Opened in this session, exist, titles and authors match the bibliography:

| Cited as | arXiv / URL | Paper's description accurate? |
|---|---|---|
| Queen [6] | 2610.03695 | Yes. Frozen Lc0-BT5, Flamingo-style tanh-gated cross-attention, decoder frozen during "domain adaptation" then fine-tuned. The paper calls the first phase an "alignment stage"; the source calls it domain adaptation. |
| LLAMIA [27] | 2609.00474 | Yes, but incomplete: it also reports a Go experiment with frozen KataGo-b18. The paper says "for chess". Stage 1 LLM frozen, stage 2 fine-tuned; no write path; "verbalization debt" confirmed; EMNLP 2026 confirmed. |
| AI Mindmeld [13] | 2610.30215 | Yes for "frozen specialists into frozen LLMs". "Middle layers" not confirmable from the abstract page; I did not open the full text. |
| Bicameral [11] | 2605.11167 | Yes. Soft sigmoid gate, convex mix, no exact-identity claim, both LMs frozen. The paper omits that trained text baselines beat it on arithmetic (99.98 / 98.43 vs 95.7) and GSM8K (49.0 / 46.7 vs 36.2); it wins only on ZebraLogic. |
| UniMaia [29] | 2605.27767 | Yes. Frozen Lc0, LoRA-adapted ChessGPT text encoder, zero-initialised ControlNet-style branch that "mirrors the backbone architecture" (Appendix F.8), so "comparable in size to the policy" holds. |
| OccamLLM [10] | 2406.06576 | Title and authors match. The abstract confirms hidden states control a symbolic module. "Frozen LLM", "switch" and "NeurIPS 2024" are not on the abstract page; they match my memory of the paper, not something I re-read. |
| MeCo [20] | 2502.12961 | Yes, ACL 2025 confirmed. |
| Activation oracles [17] | 2512.15674 | Yes. |
| LatentQA [23] | 2412.08686 | Yes, ICLR 2026 in the comments field. |
| Takehi et al. blog [31] | rikiyat.github.io/blog/weight-space-programming/ | Yes, dated 2 Nov 2026. |
| Cochran [8] | 2612.05890 | Yes. |
| Syed [30] | 2611.33133 | Yes. |

Not re-opened in this session (24 older, well-known works: Flamingo, Frozen, BLIP-2, LLaVA,
LLaMA-Adapter, CALM, Pang et al., GILL, Patchscopes, SelfIE, ActAdd, RepE, CAA, FiLM, de
Vries et al., Karvonen 2024, Maia, Maia-2, Toolformer, Self-RAG, STE, SmolLM2, EuroSAT,
Jacobs et al.). Their arXiv IDs, titles and venues in the bibliography match my own
knowledge; `notes/related_work.md` says each was opened when the bib was built. I found no
fabricated entry.

One mischaracterisation: Section 2 says "Deciding from hidden states when to call a tool or
retrieve is studied by Asai et al., Li et al., Schick et al." Only MeCo (Li et al.) decides
from internal representations. Toolformer and Self-RAG decide by generating special tokens.
Reword.

### 2b. Related work the paper misses

"In bib" means the entry is in `refs.bib` / `notes/related_work.md` but is not cited in the
paper text.

| Work | Status | Overlap |
|---|---|---|
| **TacticCraft: Natural Language-Driven Tactical Adaptation for StarCraft II.** Weiyu Ma, Jiwen Jiang, Haobo Fu, Haifeng Zhang. 2025. https://arxiv.org/abs/2507.15618 | abstract opened; not in bib | Freezes a pretrained game policy (DI-Star) and attaches lightweight adapters to each action head, conditioned on a tactical tensor, with a KL constraint, to steer play style from language. A write-path precedent on a far stronger game expert. How text becomes the tensor is not in the abstract. |
| **Policy Gradient Steering: Interventions from Behavioral Objectives.** Yoann Poupart, Aurélie Beynier, Nicolas Maudet. 2026. https://arxiv.org/abs/2607.27574 | abstract opened; not in bib | Removable, composable steering vectors for policies (gridworld, chess puzzles, football). Reports that standard activation steering fails on a simple policy. Direct competitor for the "where to write" analysis; no language. |
| **Preference Goal Tuning: Post-Training as Latent Control for Frozen Policies.** Guangyu Zhao, Kewei Lian, Haoxuan Ru, et al. arXiv 2024, v2 2026 (search listing says ICML 2026; the arXiv page names no venue). https://arxiv.org/abs/2412.02125 | abstract opened; not in bib | Frozen policy steered only through a continuous latent control variable; beats full fine-tuning out of distribution. Same thesis as the write path. |
| **Skydive Duo: Bridge, Don't Swallow.** Qize Yu, Ziteng Cui, Yue Chen, et al. Dec 2026. https://arxiv.org/abs/2612.27098 | abstract opened; in bib, and in the notes' own "closest prior work" table | Frozen LLM coupled through layer-wise low-rank projections with "zero text-path drift"; also couples a frozen video diffusion model with a frozen pi0.5 policy. The authors' own notes rank it among the eight closest; the paper does not cite it. |
| **Question Aware Vision Transformer for Multimodal Reasoning (QA-ViT).** Roy Ganz, Yair Kittenplon, Aviad Aberdam, Elad Ben Avraham, Oren Nuriel, Shai Mazor, Ron Litman. 2024 (CVPR 2024 per the thecvf.com listing in search results). https://arxiv.org/abs/2402.05472 | abstract opened; not in bib | Language is injected inside a mostly frozen vision encoder, whose question-aware features the LLM then reads. Write and read on the same non-language network in a VLM. The encoder is partly trained and the text signal is an encoding of the question, per a search summary. |
| **Lightweight Visual Reasoning for Socially-Aware Robots.** Alessio Galatolo, Ronald Cumbal, Alexandros Rouchitsas, Katie Winkle, Didem Gürdür Broo, Ginevra Castellano. 2026. https://arxiv.org/abs/2603.03942 | abstract opened; not in bib | LLM hidden states go through a gated MLP back into the vision encoder, which is re-run and re-read. LLM-to-expert-to-LLM loop with a gate; two passes; frozen status not stated in the abstract. |
| **DeViL: Decoding Vision features into Language.** Meghal Dani, Isabel Rio-Torto, Stephan Alaniz, Zeynep Akata. GCPR 2023. https://arxiv.org/abs/2309.01617 | abstract opened; not in bib | A frozen language model describes intermediate features of a frozen vision backbone through a trained translator. Contradicts the implication in "Reading activations in language" that describing a non-language network's activations is new here. |
| **Modality-Gated Deep Adapters: Adding a Modality to a Frozen Embedding Model with Exact Preservation.** Abdul Basit Tonmoy, Kazi Fardinul Hoque, Md. Shahrier Islam Arham, Arman Luthra. 2026. https://arxiv.org/abs/2609.26182 | abstract opened; not in bib | Gated adapters on a frozen LLM with a "bit-for-bit unchanged" guarantee verified by exact-equality tests. The gate appears keyed to modality, not learned from content. Prior art for the exact-identity claim. |
| **Residual Paving: Diagnosing the Routing Bottleneck in Selective Refusal Editing.** Bryce Hinkley, Peyman Najafirad. 2026. https://arxiv.org/abs/2605.20262 | abstract opened; not in bib | Prompt-conditional scalar router on a frozen LLM that decides whether residual experts fire; finds routing selectivity is the bottleneck. Same router idea, same failure mode as Table 6. |
| **LangSteer: Inference-Time Steering of Generative Policies with Language-Derived Value Maps.** Michal Lewkowicz, Aryan Naveen, Nick Walker, Nicholas Roy, Andreea Bobu. Dec 2026. https://arxiv.org/abs/2612.04646 | abstract opened; not in bib | Language steers a policy at inference without retraining and stays within 3.1 points under instruction rewording where the baseline drops up to 50.4. Directly relevant to the paper's weakest result. |
| **GR00T N1.** Johan Bjorck, Fernando Castañeda, Nikita Cherniadev, et al. 2025. https://arxiv.org/abs/2503.14734 ; **pi_0** (2410.24164, in bib); **SaiVLA-0.** Xiang Shi, Wenlong Huang, Menglin Zou, Xinhai Sun. 2026. https://arxiv.org/abs/2603.08124 | abstracts opened (GR00T N1, SaiVLA-0) | Vision-language model hidden states drive a separate action module. The action module is trained, so these are not the same thing, but the paper has no VLA paragraph at all and every robotics reader will ask. SaiVLA-0 keeps the high-level module frozen and trains an adapter plus the controller. |
| **Cicero** (Science 2022; in bib) | not re-opened; search summary only | Dialogue is conditioned on planned-move "intents" so that messages match actions. The conceptual precedent for say-equals-do; should be cited where that property is introduced. |
| In bib, uncited: CoLT (2602.04246, opened), ToolkenGPT (2305.11554), Lin et al. write-back (2612.14234), Tcheng and Zhu (2611.00522), Häon et al. (2509.00328), Mini et al. maze (2310.08043), ControlNet (2302.05543), CHSM8 (2610.25356), model-stitching papers | | The notes are much more complete than the paper. Section 2 of the paper needs a paragraph on steering frozen policies and one on latent tool calls. |
| Seen in search results only, not opened: DSRL "Steering Your Diffusion Policy with Latent Space RL" (2506.15799, CoRL 2025), ControlVLA (2506.16211), CoLLM (2310.19488), PHATGOOSE (2402.05859) | unverified | Frozen-policy steering through a latent input; ControlNet-style zero-init conditioning of a pretrained policy; frozen recommender embeddings read by an LLM; frozen modules with learned gates. Check before citing. |

No paper I found stitches an LLM to a policy network in the model-stitching sense, and no
paper I found does read + write + learned hard gate on one frozen non-language expert with
a frozen LLM in one pass. About 30 queries; absence of evidence only.

### 2c. Which novelty claims survive

| Claim | Verdict |
|---|---|
| The combination: read and write on the same frozen non-language expert, write driven by the LLM's own state, hard content-dependent router, LLM frozen | Survives, as far as I could find. It is a combination claim; QA-ViT and Galatolo et al. weaken "no one writes into and reads from the same non-language network", and Skydive Duo and Bicameral cover bidirectional frozen coupling. |
| Say-equals-do test under steering | Survives as a measurement in this setting. Cite Cicero. |
| Exact interface ceilings (Prop. 2) | The mathematics is textbook (optimal decoder on a deterministic function). Its use as a baseline-free bound on a tool call is a nice device. Say "we use", not "we prove". See the caveat below. |
| Closed-gate exactness (Prop. 1) | Not novel as an idea (hard gating; the exact-preservation paper above). Survives only as "learned, prompt-dependent and exact, on a non-language expert". |
| Closed-form reversal and "where to write" (Props. 4 to 6) | True, trivial, probably unstated in this form. The empirical fact (94.5% worst-move from an expert trained only to win) is the interesting part. |
| "Attaches to any expert / arbitrary architecture" | Does not survive as stated. Tested on two small CNNs the authors trained; the hook assumes a module returns a single tensor (`out * (1.0 + gain)` in `graft/bridge.py`), so tuple-returning blocks (most Hugging Face transformer layers, LSTMs) fail. |
| Reading activations beats reading output | Not claimed, correctly. |

Caveat that a referee will raise on Prop. 2: it bounds one call that returns one move.
Real tool use is multi-call. A controller that queries the expert on each successor
position (five calls here) gets far more than one move, and LLAMIA's LLM does exactly this
with counterfactual boards. The ceiling for that interface is computable by the same
counting argument and is not reported. For `value`, the realistic tool is an engine
evaluation; the expert here has no value head by construction.

### 2d. Smaller correctness points in the paper

- Abstract and contribution 5 give the value ceiling for "any system that sees only the
  expert's move" as 55.5%. `results/ceilings.json`, Table 3, Section 5.3 and the README give
  53.7% for the move alone; 55.5% is move plus full columns. Not false (it is the looser
  bound) but inconsistent.
- "45 of 48 unseen unrelated prompts" in the abstract is 24 prompts counted over two seeds.
- Related work omits that Bicameral lost to trained text baselines on two of three tasks,
  while this paper has no trained text tool-calling baseline at all.
- Spot checks of `results/ceilings.json`, `zeroshot.json`, `latency.json`,
  `saydo_detail.json` and the EuroSAT JSON against the text: all numbers I checked match.

## 3. Would it get wide attention if posted? NO, not on merit

Why not: the title result is a 5x4 Connect Four toy on CPU, there is no demo, no free-text
output, no real engine, and the paper itself says the weak point is the thing a language
model is supposed to add. The honest abstract is a credit to the authors and is also not
what spreads.

The most-liked critical reply would be close to:

> "So: a 3M-parameter probe plus FiLM on a 0.6M-parameter 5x4 Connect Four net, driven by
> the last-token state of a 360M model that picks among three instruction classes and
> answers in one token. 'Don't let me win' makes it let you win, and a 1.5B model steers no
> better than a 135M one. LLAMIA and Queen already read Lc0 into 4 to 14B models; UniMaia
> already steers Lc0 from text. Where is the real engine, the generated explanation, and
> the trained tool-calling baseline?"

A second likely reply: "You needed an exact solver to make the training targets. If you
have a solver you do not need the expert."

The single result that would earn attention: a playable demo on a real, recognised engine
(a Maia or Lc0 chess network, or KataGo) where a user types free-form requests ("go easy on
me", "play like a 1200", "why that move?", "don't let me win"), the engine's play changes
at once, the model answers in full sentences, the stated move equals the played move, and
a head-to-head shows it beating a trained text tool-calling setup on the same frozen LLM in
both accuracy and latency. Negation has to work in that demo.

## 4. Is the code an "insanely easy" framework? NO

What exists: `graft/bridge.py` is 290 clean lines with five classes (`ExpertSocket`,
`Writer`, `Reader`, `Gate`, `Graft`). The README snippet builds a `Graft` in five lines.
The README itself calls this "research code" and is accurate.

Could a practitioner attach their own PyTorch model in ten lines and train it? No.

- No training entry point. The README says "`graft/fused.py` shows the training losses".
  That file imports `c4`, `prompts`, `control` and is written around Connect Four labels.
  A user must write their own sampler, losses and loop (the EuroSAT script is about 250
  lines of this).
- No generation. `Graft.forward` takes a `ctx` dict of cached keys/values from `TextCache`
  and returns next-token logits for one position. There is no `generate()`, no multi-token
  decoding, no multi-turn chat.
- The README snippet is incomplete: `Standardize.fit` must be called on residual states for
  the gate, writer and reader, or they run with identity statistics. The paper says this
  normalisation matters. The snippet does not mention it.
- LLM support is narrow. `SplitLLM` assumes `model.model.layers`, hard-codes the ChatML
  template (`<|im_start|>`), and relies on rotary positions. GPT-2, T5, Gemma or Llama-3
  templates will not work unchanged.
- Expert support is narrower than claimed: single-tensor module outputs only; the user must
  know module names and choose ports by hand.
- No device handling anywhere (no `.to(`, no `cuda` in `graft/` or `experiments/`). CPU only.
- No `pyproject.toml` / `setup.py`, no pinned requirements, no tests, no licence file, no
  docs, no example notebook. The project directory is not a git repository and the README
  gives no repository URL, so I could not confirm anything is on GitHub.
- The disk cache stores every prompt's keys and values (`cache/` holds about 2.8 GB for
  a few hundred prompts). This does not scale to user-supplied text.

Missing for the claim to be true: `pip install`; a `Graft.from_pretrained(llm, expert,
write_ports=..., read_taps=...)` that fits normalisers itself; `fit(dataset)` over
`(prompt, observation, answer or target behaviour)`; `generate()`; port discovery
(`socket.describe()` listing modules and shapes); tuple-output hooks; GPU; save/load;
three unit tests (closed gate is identical, zero-init is identical, closed-form reversal
negates logits); a quickstart on a public pretrained model that runs in five minutes;
a licence.

## 5. Does it work really well on everything? NO

Demonstrated:

- Read, write and gate on one expert: a 0.59M CNN policy for 5x4 Connect Four.
- Read and gate (no write) on a small EuroSAT CNN, where the output logits alone do almost
  as well as hidden activations (91.9 vs 94.2; 77.3 vs 78.9) and a confidence threshold
  beats the system at spotting classifier errors (85.5 vs 78.9).
- Full system on two LLMs (SmolLM2-360M, Qwen2.5-0.5B); write-only on four, up to 1.5B.

Works well: tactic 99.0, move 89.5, value 76.0 (ceiling 53.7), `even` 78 to 79 on all 22
unseen phrasings, routing 45/48 closed, strength dial monotone.

Works poorly, by the paper's own account: `lose` on test phrasings 46.5; negation
inverted; `worst` question 55.6 against a reachable 79.2; second LLM misreads `win`
(63.7); all-layer writes unstable (95.3 vs 56.4 across two seeds); indirect requests vary
threefold across runs; say differs from do in 10 to 20% of cases.

Untested: any pretrained third-party expert; transformer, recurrent, graph or diffusion
experts; continuous actions; regression; real-time control; LLMs above 1.5B; non-ChatML
models; multi-token answers; fluency with the gate open; multi-turn dialogue; more than
one expert behind the router; any domain without a solver or labels for targets; GPU.

## 6. Could it change industry practice or support a startup? NO on current evidence

The idea has a plausible product shape (a conversational front end on a proprietary model,
with lower latency than tool calls and statements grounded in what the model actually
does). The evidence does not yet support it. What would have to be shown first:

1. A valuable expert that someone else trained: a chess or Go engine, a fraud or risk
   model, a medical-imaging classifier, a robot policy. With real weights, at real size.
2. Free-form multi-token answers that stay fluent with the gate open, and multi-turn use.
3. A win over the alternative a product team would actually use: a competent LLM (7B or
   larger, or an API model) with trained or well-prompted tool calling, multiple calls
   allowed, on accuracy, latency and cost. The ceilings do not substitute for this, because
   they bound a single move-only call.
4. Robust instruction following: paraphrase, negation, perspective shifts, with a
   confirm-or-abstain path. A system that turns "don't let me win" into throwing the game
   cannot ship.
5. Targets without a solver. Where do "half strength" or "be more conservative" labels come
   from for a fraud model or a robot?
6. A reason the customer cannot just fine-tune. The paper shows fine-tuning wins on
   `even`. The surviving arguments are data efficiency, keeping a certified model
   untouched, and exact reversibility. Each needs its own experiment.
7. White-box access. The method needs the expert's activations, which rules out closed
   models; LLAMIA lists the same limit.
8. Larger LLMs helping. Today they do not, which removes the usual scaling story.

The gap: a Connect Four toy shows a mechanism can be trained. A product team adopts
something when it beats their existing tool-calling stack on their model, with their
data, at their latency, and fails safely. None of those four has been tested.

## 7. Eight most valuable additions feasible on 4 CPU cores in a few hours

Ranked by how much each changes what the paper can claim.

1. **Controller baselines that test whether the LLM matters.** Drive the same write and
   gate from (a) a frozen 22M sentence encoder and (b) bag-of-words features; add a
   same-budget reader that receives the expert's move as text or a soft token; and compute
   the exact ceiling for a controller that may call the expert on all successor positions.
   Write-only runs are cheap (the paper ran four LLMs times two seeds). If a sentence
   encoder matches the LLM, the claim narrows to "same pass, same model"; if it does not,
   the paper gains its missing argument. Either way the first reply in Section 3 is answered.
2. **Multi-token generation and a playable demo.** Add `generate()` that applies the bridge
   at each generated position; train on short templated sentences ("I will play column 3.
   The position is drawn."); report fluency drift and say-equals-do on sentences. Ship a
   terminal or browser game. This is the one thing people can try, and it removes the
   one-token limitation.
3. **A fresh blind test set, five seeds, confidence intervals.** New phrasings written by
   someone or something that never saw the old sets, including negation and perspective
   shifts; bootstrap intervals over positions and phrasings. A full run is 27 minutes.
   Without this the headline numbers are two-seed ranges on sets that were looked at.
4. **Fix unseen wording.** Read all prompt positions (the cache already stores `seq`), not
   only the last; train on several hundred machine-generated paraphrases with negations;
   add an abstain-or-confirm rule when the gate or instruction margin is low and report
   selective accuracy. This attacks the weakest result directly.
5. **A third-party pretrained expert of another architecture, and two experts behind one
   router.** For instance a torchvision ResNet or a small ViT (forces tuple-safe hooks),
   plus one bridge serving both existing experts with a three-way router. Supports "any
   architecture" and "routing" with evidence instead of assertion.
6. **Oracle write and probe references.** Optimise gain and offset directly per instruction
   with no LLM to get the ceiling of the write family (is 80% on `even` the family's limit
   or the bridge's?); train a plain probe on expert activations for value, worst and
   tactic. Cheap, and turns "appears to top out near 80%" into a measured statement. Fix
   the `worst` read, which should reach the high 70s given that reversed logits find a
   worst move 94.5% of the time.
7. **Make it a framework.** Packaging, `from_pretrained` / `fit` / `generate`, automatic
   normaliser fitting, port discovery, device support, the three identity tests, a
   five-minute quickstart, a licence, a public repository. No GPU needed. Required before
   the word "framework" is used.
8. **One proposition with content.** Characterise what an observation-independent
   gain-and-offset write at the penultimate layer of a linear-head expert can reach
   (logits W·diag(1+γ)·a + c): a checkable condition for when an instruction's target
   policy is reachable, with the oracle from item 6 as its empirical counterpart, and a
   Lean proof. Also state Prop. 2 for multi-call interfaces. This would replace six trivial
   propositions with one that predicts a table.

## Sources opened

arXiv abstract pages: 2610.03695, 2609.00474, 2605.11167, 2605.27767, 2610.30215,
2612.27098, 2612.05890, 2611.33133, 2512.15674, 2502.12961, 2412.08686, 2406.06576,
2507.15618, 2607.27574, 2612.04646, 2609.26182, 2605.20262, 2309.01617, 2412.02125,
2603.03942, 2402.05472, 2602.04246, 2503.14734, 2603.08124, 2508.16580.
arXiv HTML full text (first 100k characters only): 2609.00474, 2605.11167, 2610.03695;
2605.27767 (first 200k). Blog: rikiyat.github.io/blog/weight-space-programming/.
Everything else named above is marked as search-result-only or from memory where it appears.
