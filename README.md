# graft: what does the inside of a frozen expert offer a language model?

A language model normally uses a specialised network (a game policy, a classifier) as a tool: it sees the
network's output and cannot change how the output was computed. This repository is a study of what access
to the *inside* of such an expert buys, for reading it and for steering it, with both networks frozen, and a
small library that implements the baseline system used in the study.

The baseline, the **convex graft**, is deliberately simple. In one forward pass the language model's hidden state

* **routes**: a logistic regression on the state decides whether the prompt concerns the expert at all;
  if not, the output is the unmodified language model's, token for token;
* **steers**: the same classifier selects a behaviour, and the behaviour is a small *write* into the expert:
  a gain and an offset on the layer that feeds its linear head, obtained by solving a convex problem
  (optionally gated by a probe of the expert's own state, which is still convex; or, for behaviours the last
  layer cannot express, a small write below it, fitted by gradient descent through the expert only);
* **reads**: logistic-regression probes of the expert's activations answer questions about what the
  expert computed, and the answer word is placed at the start of the reply.

It is a pipeline of linear models inside a forward pass, and the paper says so. Its use is that every part
has a computable optimum or ceiling, so that claims about "reading" and "steering" a frozen expert can be
checked against exact reference points and against controls (all of the expert's real outputs, a reader of
the input trained on the same labels, an untrained network).

**Current paper.** `paper/` now holds the paper of the registered GPU study in `study/` (a trained bridge from a
frozen image classifier into a frozen language model, with every arm differing only in what the bridge is given;
see `study/README.md`). The paper of the convex graft described on this page is at commit `627155b`
(`git show 627155b:paper/main.tex`, with its table generators beside it); the library, experiments and results
it used are unchanged here. The elementary statements that paper relies on are checked in
Lean 4 (`proofs/`); they are a few lines each and make hypotheses explicit, nothing more.

## Install

```bash
python -m venv .venv && . .venv/bin/activate
```

```bash
pip install -e .
```

Requires Python 3.10 or later; installs PyTorch, `transformers`, SciPy and scikit-learn. For the experiments add
`pip install matplotlib pyarrow pillow`.

## The whole interface

```python
import graft

graft.ports(expert, example_batch)             # names and shapes of every sub-module you can use

g = graft.attach("Qwen/Qwen2.5-1.5B-Instruct", expert, example_batch,
                 read=["body"],                # sub-modules whose activations are probed
                 write=["body"])               # the sub-module that feeds the expert's final nn.Linear

g.fit_steering(                                # routing and steering: convex solves only
    {"reverse": dict(instructions=["Pick the option you rank last.", ...],   # what users say
                     X=inputs, targets=target_distributions)},               # what the expert should then do
    head="head",                               # the expert's final nn.Linear
    questions=["Which class is this?", ...],   # prompts about the expert that must not change it
    unrelated=["What is the capital of France?", ...])

g.fit_answers(                                 # reading: one probe per question
    {"sure": dict(prompts=["Are you sure?", ...], answers=["no", "yes"], X=inputs, labels=is_clear),
     "which": dict(prompts=["Which class is this?", ...], answers=["A", "B", "C", "D"], X=inputs, labels="output")})

out = g.generate("Give me the answer you like least.", x)   # {'text', 'gate_open', 'expert_output', 'tokens', ...}
g.save("graft.pt"); g.load("graft.pt")
```

`fit_steering` solves, for each behaviour, the best gain and offset at the layer feeding the head (a
convex problem: paper, Proposition 4) and fits one logistic regression on the language model's state over
{unrelated, about the expert, each behaviour}. `fit_answers` fits one logistic regression that names the
question and one probe per question on the read taps; `labels` can be class indices, the string
`"output"` (the answer is the expert's own, possibly steered, arg-max) or a function of the output.
Regularisation is chosen by cross-validation in both.

A behaviour that the last layer cannot express can use a write below it, fitted through the expert only
(not convex, no optimality guarantee):

```python
w = graft.solve.fit_port_write(expert, ["block1", "block2"], X, targets)        # {port: (offset, gain)}
g.fit_steering({"beginner": dict(instructions=[...], write=w, scale=1.0),
                "club":     dict(instructions=[...], write=w, scale=0.5)}, head="head", port="body", ...)
```

The solver on its own:

```python
A = graft.solve.activations(expert, "body", X)
gain, offset, info = graft.solve.solve_write(A, expert.head.weight, expert.head.bias, targets)
y = graft.solve.apply_write(expert, "body", X, gain, offset)

gain, offset, _ = graft.solve.reversal_write(expert.head.weight, expert.head.bias)   # prefer what was ranked last

# a write whose strength depends on what a probe reads in the activation (still convex):
gates = torch.stack([torch.ones(len(A)), probe_probability], 1)                      # (N, m)
G, D, info = graft.solve.solve_gated_write(A, expert.head.weight, expert.head.bias, targets, gates)
A_steered = graft.solve.apply_gated_write(A, G, D, gates)
```

A bridge trained by gradient descent through both networks (`g.fit(examples)`, a cross-attention reader
that adds the expert's state to the residual stream) is still in the library and described in the paper's
appendix; on our testbed it answered no better than the probes.

## Examples

```bash
pip install scikit-learn && python examples/quickstart_digits.py
```

trains a small digit classifier, grafts it into SmolLM2-135M with the trained bridge, and shows that an
unrelated prompt gets the base model's reply unchanged (about three minutes).

```bash
pip install -e ".[chess]" && python examples/chess_maia.py
```

attaches the public Maia-1900 chess network to a frozen language model: an "aggressive" behaviour, an
"are you in check?" probe, and a selector, fitted on positions from self-play (about ten minutes on four cores).

## Results in one screen

Four frozen experts: a policy for a Connect Four variant that we solve exactly, the public Maia chess
networks, a public tweet-sentiment classifier, and a public image-moderation classifier. Prompts were written by separate language-model instances
and the test prompts were not read by us.

| question | answer |
| --- | --- |
| **Does reading the hidden state beat reading the outputs?** | Yes when the outputs are narrow. Image classifier (2 logits, asked which of ten objects a photograph shows): 24.2% from the logits, 91.5% from the last hidden layer, 56.2% for a network trained on the pixels with the same labels, 40.5% for an untrained network; the public encoder it was fine-tuned from gives 99.1%, so what is read is what its pretraining left in it. Tweet classifier (3 logits): emotion 59.6% from the logits, 78.3% from the last hidden layer; irony 65.4% against 75.1%; a reader of the text with the same labels 66.1% / 65.1%; an untrained network 46.0% / 55.5%. **No for Maia** (1,858 logits and a value head): "who is better" 77.0% from the value head, 76.8% from hidden blocks; two questions without a rule or an output head are read better from the outputs (62.4%, 64.9%) than from the hidden layers (59.4%, 58.7%). Solved game: 89.7% from hidden layers against 69.8% from the outputs, but the expert's own architecture trained from scratch on the board with the same labels reaches 87.2%, so the gain is about 2.5 points |
| **Does a language model that can read the input need the expert's hidden layer?** | Not for tweets. A linear probe of a frozen Qwen2.5-1.5B's own state on the tweet, with the same labels, reads emotion at 76.6% (expert's hidden layer 78.3%, difference not significant), irony at 79.4% (75.1%, the language model is ahead) and offensive language at 75.1% (77.6%, not significant). The 0.5B model is 3 to 6 points behind the expert |
| **Is that about narrow outputs or about pretraining?** | Both, for different comparisons. A pretrained ViT with 1,000 logits has an invertible head (rank 768 of 768), so its logits determine its hidden layer; the 3 to 6 points we measure (breed 88.8% to 91.4%, texture 57.4% to 62.9%) are a reader artefact, not information. A two-logit CNN trained from scratch gains 26 points over its outputs (29.8% to 56.2%) but loses to the same architecture trained on the pixels with the reader's labels (71.0%). Narrow outputs decide whether hidden beats outputs; among narrow experts, pretraining decides whether hidden beats learning from the input. One network and one seed per cell |
| **What can a convex last-layer write do?** | Reverse a policy exactly; obtain a behaviour with no output rule on the solved game (80.8% against a ceiling of 62.2% for any consumer of its complete ranking); playing styles in part (captures and checks 43% unsteered, 73.7% with the write, 70.0% with a scale and offset on the outputs when each side's penalty is chosen on held-out games, 100% for a rule on the outputs; an earlier comparison against an offset alone, 60.1%, was unequal) |
| **What can it not do?** | Retarget playing strength: the largest convex family closes 49% [46, 52] of the log-likelihood gap between Maia-1900 and Maia-1100 and 21% [4, 36] of the move-matching gap; a scale and offset on the outputs already closes 42%. Inside the tower, 896 numbers close 59% and 24,576 close 72% (gradient descent, no guarantee). See the next row for conditional behaviours |
| **Does Maia's hidden state know more about a chess puzzle than its outputs and the board?** | No. On 60,000 Lichess puzzles with a bar fixed in advance (`pilots/gate`), the hidden state predicts puzzle rating at Spearman 0.52 and ten tactical themes at AUC 0.842; the outputs of three Maia networks plus the board give 0.55 and 0.847 |
| **What about a behaviour that depends on a property of the input?** | ("Reverse the polarity if the tweet is ironic.") With every family fitted under one protocol (`experiments/64`): doing nothing gives the requested label on 69.8% of test tweets, a network on the three logits 72.3%, the fixed convex write 74.5%, a write gated by a probe of the hidden state (still convex) 77.7%, and reading the property with a probe and applying a hand-written rule 83.9%. Earlier versions reported that the fixed write fails and gating repairs it; that was an artefact of the fitting protocol (soft targets, no unpenalised fit) and of a score that a property-blind rule could game. For a second behaviour ("moderate", 35 test tweets that need a change) nothing beats doing nothing |
| **Is the language model's state a good router?** | From about 3B parameters, on the harder task. Chess instructions (five behaviours) sent to the right one: 74.0 (135M), 78.5, 79.5, 85.0, 92.0 (3B), 93.5 (7B); word counts 83.0, sentence encoder 78.5, the 3B model choosing from a menu 47.0. Paired difference 3B state against the word-count router of the main table: 8.0 points [2, 14]; against the best of five word-count variants (85.5%) it is 5.5 points with p = 0.09, uncorrected, so the advantage is suggestive only. On a three-way tweet task the state (93.3) is no better than a sentence encoder (93.3) or the model's menu choice with examples (94.2, which however opens on 16% of unrelated prompts; the state on none) |
| **Does the assembled system work?** | Chess, frozen Maia-1900 + frozen Qwen2.5-3B: 90.5% of 200 instructions read correctly, 98.8% of 260 unrelated prompts left to the base model with identical replies (60 of 60 checked), 89.4% of generated answers correct. Tweets, frozen sentiment classifier + Qwen2.5-3B: 93.3% of 120 instructions read correctly, all 260 unrelated prompts left alone, 82.5% of answers correct; but the fixed writes it then applies give the requested label in 56% (moderate) and 39% (sarcasm) of cases, on a draw of tweets where doing nothing gives 40%; with probe-gated writes indexed by the same selector, 64% and 70%, still below the roughly 78 to 80% that applying the change to every tweet would give on that draw |
| **Is it better than a pipeline outside the model?** | No. The same parts as separate programs are as accurate, and for a one-word fact text was as good a channel as injection. What the fused form gives is no expert call and exact identity with the base model on unrelated prompts |

Tests:

```bash
pip install pytest && python -m pytest tests -q
```

They check that an untrained bridge changes nothing, that a closed gate reproduces the base model's reply
for twenty generated tokens, that modules returning tuples (attention layers) can be read, that a saved
graft reloads, that the solved write and the closed-form reversal do what the propositions say, that
`fit_steering` makes an unseen instruction steer the expert while an unseen question and an unrelated
prompt do not, that `fit_answers` answers unseen questions from probes, and that a write below the last
layer is applied and leaves the expert's weights untouched.

## What works and what does not

Read this before building on the library.

* **It is a pipeline inside a forward pass.** A classifier of the prompt, a table of writes and a set of probes.
  The same parts run as separate programs are as accurate.
* **Answers are one word**, forced at the start of the reply; the rest is the language model continuing on
  its own. The language model does not reason with the expert's state.
* **Reading from inside pays only where the outputs are narrow.** Check against all of the expert's outputs
  (including any value head) and against a reader of the input before concluding that a probe found something.
* **Fixed menus.** Behaviours and questions are the ones you fitted. The selector commits, so a misread
  instruction is carried out in full (3% of chess instructions are read as their opposite at 3B).
* **The language model's size matters for reading instructions.** Below about 1.5B parameters the selector is no
  better than word counts on our prompts.
* **Convex last-layer writes re-rank.** For playing strength they close half of the gap, of which a temperature closes a third. If a rule on the outputs achieves your behaviour
  exactly, use the rule. For a behaviour that depends on a property of the input, reading the property and
  applying a rule beat every write we fitted; a probe-gated write (`graft.solve.solve_gated_write`) was about
  3 points better than a fixed one.
* **Convex means the family's optimum can be computed, not that the solver has reached it.** Every solve
  returns `info["converged"]` and `info["grad_norm"]`; check them.
* `fit_steering` needs an expert whose final layer is an `nn.Linear` fed by the write port (a final
  convolution can be unrolled into one: see `graft/chess_public.py`).
* The chat format is ChatML without a system prompt, and `graft/llm.py` assumes a Hugging Face causal model
  whose blocks are at `model.model.layers`. CPU only: there is no device handling.
* All prompts in the evaluation were written by a language model, none by people; the chess test prompts were
  scored four times during the work.

## Layout

| Path | What it is |
| --- | --- |
| `graft/api.py` | `attach`, `fit_steering`, `fit_answers`, `generate`, `save`, `load`, `ports`, `fit` |
| `graft/solve.py` | Convex solver for last-layer writes (`solve_write`), probe-gated writes (`solve_gated_write`), closed-form reversal; `fit_port_write` for writes below the last layer |
| `graft/tweets_public.py` | The public tweet-sentiment classifier as an expert with read and write ports |
| `graft/chess_public.py` | The public Maia networks rebuilt in PyTorch, Leela move encoding, `LinearHeadNet` |
| `graft/bridge.py` | `ExpertSocket` (forward hooks), `Writer`, `SelectWriter`, `SelectGate`, `Reader`, `Gate`, `Graft` |
| `graft/llm.py` | Frozen language model split at one block; last-position upper pass on cached keys/values |
| `graft/textcache.py` | Per-prompt cache of residual states, upper-block keys/values and base logits |
| `graft/c4.py`, `graft/expert.py` | The game (5 x 4 Connect Four, exact solver) and the experts used in the paper |
| `graft/control.py`, `graft/fused.py`, `graft/prompts.py` | Training and evaluation code and all prompts of the paper's experiments |
| `data/chess_prompts_train.json`, `data/chess_prompts_blind.json` | Chess prompts written by two separate model instances (the blind file was not read by the authors) |
| `data/phrasings_train_v2.json` | 960 training instructions written independently to a category grid |
| `data/phrasings_blind_test.json` | Blind benchmark: 150 instructions (not read by the authors; aggregate scores only; one was shown by an error message, see the paper's appendix) |
| `data/unrelated_blind.json` | 220 independently written prompts on which the gate should stay closed |
| `data/questions_blind.json` | 80 independently written questions (20 per question type), blind |
| `data/train_v2_questions_unrelated.json` | Independently written training questions and unrelated prompts |
| `examples/`, `tests/` | Quickstart and tests |
| `experiments/` | One numbered script per experiment |
| `proofs/` | Lean 4 + Mathlib formalisation (no `sorry`) |
| `paper/` | LaTeX source of the current paper (the GPU study) and `make_bridge.py`, which computes every number, table and figure from `results/study/` |
| `study/` | The GPU study: registered files, training and scoring code, AWS scripts |
| `results/` | Raw outputs (JSON / JSONL) and logs |
| `notes/` | Annotated related work and the critical reviews of earlier versions, unedited |

## Reproducing the earlier paper (the convex graft)

Run one job at a time; the full set takes roughly a day on four cores.

```bash
python experiments/00_build_game_data.py && python experiments/01_train_expert.py
```

```bash
python experiments/04_ceilings.py && python experiments/14_convex_write.py && python experiments/16_pipeline.py && python experiments/19_nonlinear_probes.py
```

```bash
python experiments/15_language.py --blind && python experiments/13_robust.py --variants base,bow,embmean --train v1+v2 --steps 3000 --blind --tag _blind && python experiments/21_convex_language.py --lams 1e-5,1e-6,1e-7,1e-8 --iters 300
```

```bash
python experiments/22_select_writer.py && python experiments/18_pipeline_blind.py
```

The final system (one convex classifier routes and steers; only the reader is trained by gradient descent):

```bash
python experiments/22_select_writer.py --five && python experiments/24_route_compare.py
```

```bash
python experiments/03_fused.py --suite full --only full --v2 --writer select --gate select --tag _v3 --steps 3000 --bs 32
```

```bash
python experiments/20_full_eval.py --ckpt graft_full_v3_SmolLM2-360M-Instruct_s0.pt --name v3_s0
```

Controls for the final system (the last is a one-shot test and refuses to run twice):

```bash
python experiments/25_select_vs_blend.py && python experiments/26_fresh.py
```

Does the language model use what is injected, and is injection better than text? The first command is the
bridge; add `--expert random`, `--source oracle`, `--source probe [--probe_train true]`,
`--source textfact [--also_probe_facts]`, `--fewshot_only` or `--seed N` for the controls:

```bash
python experiments/17_binding.py --llm Qwen/Qwen2.5-0.5B-Instruct --steps 2000 --n_train_prompts 900
```

Two experts behind one language model (separately trained gates, then one joint router):

```bash
python experiments/07_eurosat_fused.py --save_only --steps 1500 --bs 32 && python experiments/23_two_experts.py graft_full_v3_SmolLM2-360M-Instruct_s0.pt && python experiments/27_joint_router.py
```

The convex graft on the solved game (probes and first-token delivery in place of the trained reader):

```bash
python experiments/28_convex_graft.py
```

Public chess networks. The first three commands download Maia weights, Lichess evaluations and Lichess games
(CC0) and need `pip install -e ".[chess]"` and Stockfish on the path (`apt install stockfish`):

```bash
python experiments/30_build_chess_public.py && python experiments/31_build_chess_humans.py --per_band 20000 --files 6
```

```bash
python experiments/31_build_chess_humans.py --per_band 6000 --bands 900 1300 1700 2100 --suffix _extra --first_file 10 --files 6
```

```bash
python experiments/35_stockfish_moves.py --per_band 1000 --depth 10 && python experiments/42_chess_reference.py
```

Reading, last-layer writes, writes inside the tower, styles, the strength dial:

```bash
python experiments/37_chess_read.py --nets maia1900 && python experiments/34_chess_steer.py && python experiments/40_chess_styles.py
```

```bash
python experiments/39_chess_deep_write.py --families film lowrank8 lowrank32 finetune && python experiments/43_chess_dial.py
```

The selector against the size of the language model (run `32_states.py` once per model; only the blocks below
the tap are loaded, so the 7B model fits in 16 GB):

```bash
python experiments/32_states.py --llm Qwen/Qwen2.5-3B-Instruct --files data/chess_prompts_train.json data/chess_prompts_blind.json data/c4_selector_train.json data/phrasings_blind_test.json data/questions_blind.json data/unrelated_blind.json
```

```bash
python experiments/33_scale_select.py --task chess && python experiments/33_scale_select.py --task c4
```

The whole chess system through the library, with a frozen 3B language model:

```bash
python experiments/41_chess_system.py
```

A public tweet classifier (downloads the checkpoint and TweetEval), reading and writing with controls, the
whole system with a frozen 3B language model (needs about 10 GB of free memory):

```bash
python experiments/44_build_tweets.py && python experiments/45_tweets_read_write.py && python experiments/48_tweets_controls.py
```

```bash
python experiments/46_tweets_system.py && python experiments/55_tweets_system_gated.py
```

Controls and baselines asked for by reviewers: input-only and untrained-network readers, intervals for the
strength writes, routing baselines (word counts, sentence encoders, the language model choosing from a menu)
with paired tests, probe-gated convex writes, and a public image classifier read on ordinary photographs:

```bash
python experiments/49_c4_read_controls.py && python experiments/47_chess_read_controls.py && python experiments/51_chess_steer_ci.py
```

```bash
python experiments/50_llm_baselines.py --parts embed tfidf && python experiments/50_llm_baselines.py --parts menu read && python experiments/52_route_paired.py
```

```bash
python experiments/53_gated_writes.py && python experiments/54_image_expert.py --n_train 800 --n_test 400
```

```bash
python experiments/57_confound.py && python experiments/58_c4_board_conv.py && python experiments/56_image_compose.py
```

```bash
python experiments/59_style_output_families.py && python experiments/60_route_wordcount_variants.py
python experiments/61_tweets_llm_state.py --llm Qwen/Qwen2.5-1.5B-Instruct && python experiments/62_behaviour_trivial_rules.py
```

The remaining scripts (`02`, `03`, `05` to `13`, `15` to `27`) belong to the trained bridge that preceded the
graft (earlier paper, last appendix); each script's docstring says what it produces. The table generators of
that paper are at commit `627155b` under `paper/`.

Proofs:

```bash
cd proofs && lake exe cache get && lake build
```

## Licence

MIT.
