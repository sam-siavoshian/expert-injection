# graft: a frozen expert inside a frozen language model

`graft` connects a frozen task network (the *expert*: a game policy, a classifier, any `torch.nn.Module`)
to a frozen language model in both directions, without training anything through either network.
In one forward pass the language model's hidden state

* **routes**: a logistic regression on the state decides whether the prompt concerns the expert at all;
  if not, the output is the unmodified language model's, token for token;
* **steers**: the same classifier selects a behaviour, and the behaviour is a small *write* into the expert:
  a gain and an offset on the layer that feeds its linear head, obtained by solving a convex problem
  (or, for behaviours the last layer cannot express, a small write below it);
* **reads**: logistic-regression probes of the expert's activations answer questions about what the
  expert computed and never output, and the answer word is placed at the start of the reply.

Everything is fitted from forward passes: minutes on a CPU. Three guarantees are machine-checked in
Lean 4 (`proofs/`): a closed gate reproduces the base model exactly over a whole generation, each
last-layer write is a global optimum, and what lies in the kernel of the expert's head is invisible to
any consumer of its outputs.

This repository holds the library (`graft/`), every experiment of the paper (`experiments/`), the
proofs (`proofs/`), and the paper (`paper/main.pdf`, source in `paper/`).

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
convex problem: paper, Proposition 5) and fits one logistic regression on the language model's state over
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

On a Connect Four variant that we solve exactly (so every instruction has a known target and every question a
known answer) and on the public Maia chess networks with human games played after their training period:

| | result |
| --- | --- |
| **Whole system, chess** (frozen Maia-1900 + frozen Qwen2.5-3B; prompts written by a separate model instance and not read by us) | 90.5% of 200 instructions sent to the right behaviour; gate closed on 98.8% of 260 unrelated prompts, replies there identical to the base model's (60 of 60 checked); 89.4% of generated answers correct over seven question types |
| **Whole system, solved game** (frozen SmolLM2-360M) | 87.3% of 150 blind instructions followed (87.5% on a set scored once); gate closed on 98.6% of 220 unrelated prompts; the value of a position, which the expert never outputs, stated correctly in 85.3% of cases (best trained reader of the outputs: 69.8%; a bridge trained end to end: 72.1%) |
| **Reading** (Maia-1900, who is better, balanced accuracy, chance 33%) | from the move 48.8%, from the policy on legal moves 59.3%, from the last hidden layer 71.6%, from three earlier blocks 76.8% |
| **Selecting**, by size of the frozen language model (blind instructions read correctly; word counts: 84.0% / 81.0%) | Connect Four: 72.0 (135M), 89.3 (360M), 82.0 (0.5B), 85.3 (1.5B), 94.0 (3B), 94.7 (7B); chess: 74.0, 78.5, 79.5, 85.0, 92.0, 93.5 |
| **Steering styles** (convex last-layer write) | captures and checks where there is a choice: 43.2% unsteered, 73.7% with the write, 60.1% with the best offset on the outputs, 100% for a rule on the outputs (which is what to use when a rule exists) |
| **Steering strength** | last-layer writes cannot do it: the largest convex family closes 16% of the move-matching gap between Maia-1900 and Maia-1100. Writes inside the tower close 27% (896 numbers) to 37% (24,576); training every weight with the same data, 58%. One such write, scaled, moves the network across rating bands it was never fitted on |
| **What does not favour the design** | a pipeline of the same parts outside the model is as accurate; for a one-word fact, injection was not a better channel than text; the selector acts on a misread instruction in full |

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
  The same parts run as separate programs are as accurate; what you get from placing them inside the
  model is one model with one input, exact identity with the base model when the expert is not needed,
  and no second generation step.
* **Answers are one word**, forced at the start of the reply; the rest is the language model continuing on
  its own. The language model does not reason with the expert's state.
* **Fixed menus.** Behaviours and questions are the ones you fitted. The selector commits, so a misread
  instruction is carried out in full.
* **The language model's size matters for reading instructions.** Below about 3B parameters the selector is no
  better than word counts on our blind prompts; at 3B it is clearly better (94% against 84%, 92% against 81%).
  Small models confuse neighbouring behaviours ("full strength" and "aggressive").
* **Last-layer writes re-rank; they do not retarget.** On Maia they implement "aggressive" and "quiet" in part
  and cannot move the network toward another rating band. A write below the last layer does that partly,
  without guarantees. If a rule on the outputs achieves your behaviour exactly, use the rule.
* `fit_steering` needs an expert whose final layer is an `nn.Linear` fed by the write port (a final
  convolution can be unrolled into one: see `graft/chess_public.py`).
* The chat format is ChatML without a system prompt, and `graft/llm.py` assumes a Hugging Face causal model
  whose blocks are at `model.model.layers`. CPU only: there is no device handling. `dtype=torch.bfloat16`
  is about three times faster on CPUs with AVX512-BF16.
* Experts tested: three small networks we trained, and the public Maia networks. Several experts need
  one selector over the union of their classes (`experiments/27_joint_router.py`); the library does not
  build it for you yet.

## Layout

| Path | What it is |
| --- | --- |
| `graft/api.py` | `attach`, `fit_steering`, `fit_answers`, `generate`, `save`, `load`, `ports`, `fit` |
| `graft/solve.py` | Convex solver for last-layer writes; closed-form reversal; `fit_port_write` for writes below the last layer |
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
| `paper/` | LaTeX source and the generator that turns `results/` into every number and table |
| `results/` | Raw outputs (JSON / JSONL) and logs |
| `notes/` | Annotated related work and the critical reviews (three rounds) this version responds to |

## Reproducing the paper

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

The training-free graft on the solved game (probes and first-token delivery in place of the trained reader):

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

The remaining scripts (`02`, `03 --suite sources`, `05` to `12`) produce the earlier tables; each
script's docstring says which. Then:

```bash
python paper/make_tables.py && python paper/make_tables_chess.py && python paper/make_convex_figure.py && (cd paper && latexmk -pdf main.tex)
```

Proofs:

```bash
cd proofs && lake exe cache get && lake build
```

## Licence

MIT.
