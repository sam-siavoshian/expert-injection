# graft: a frozen expert inside a frozen language model

A small trained bridge puts a frozen task network (the *expert*: a game policy, a classifier, any
`torch.nn.Module`) between two blocks of a frozen language model. In one forward pass the language model's
state

* **routes**: a hard gate decides whether the expert is relevant to this prompt; if not, the model is the
  unmodified language model, token for token;
* **writes**: it steers the expert's behaviour by rescaling activations at the layer before the expert's head;
* **reads**: it attends to the expert's hidden activations, so the language model can report things the
  expert computed and never output.

Neither network is fine-tuned. Everything here was developed and run on four CPU cores.

This repository holds the library (`graft/`), every experiment of the paper (`experiments/`), the Lean 4
proofs (`proofs/`), and the paper source (`paper/`).

## Install

```bash
python -m venv .venv && . .venv/bin/activate
```

```bash
pip install -e .
```

Requires Python 3.10 or later; installs PyTorch, `transformers`, SciPy and scikit-learn. For the experiments add
`pip install matplotlib pyarrow pillow`.

## Quickstart (about three minutes on a laptop CPU)

```bash
pip install scikit-learn && python examples/quickstart_digits.py
```

The script trains a small digit classifier, grafts it into SmolLM2-135M, and prints how often the language
model names the classifier's digit on unseen images and an unseen phrasing (97% in our run), then shows
that an unrelated prompt gets the base model's reply unchanged.

The whole interface:

```python
import graft

graft.ports(expert, example_batch)            # names and shapes of every sub-module you can use

g = graft.attach("HuggingFaceTB/SmolLM2-135M-Instruct", expert, example_batch,
                 read=["body", "head"],        # sub-modules whose activations the language model reads
                 write=["body"])               # optional: sub-modules it may steer

g.fit(examples, steps=600)                     # trains the bridge only
out = g.generate("Which digit is this?", x)    # {'text', 'gate_open', 'expert_output', 'tokens'}
g.save("bridge.pt"); g.load("bridge.pt")
```

`examples` is a list of dicts with keys `prompt`, `x` (one expert input), and either or both of `answer`
(what the language model should say first) and `target` (a probability vector over the expert's outputs:
what the expert should do under this prompt). Unrelated prompts that teach the gate to stay closed are
built in and can be replaced.

Teaching the expert new behaviours and teaching the language model when to use them, without gradient
descent (the paper's final configuration; the expert's last layer must be linear):

```python
g = graft.attach(llm_name, expert, example_batch, read=["body"], write=["body"])
g.fit_steering(
    {"reverse": dict(instructions=["Pick the option you rank last.", ...],   # what users say
                     X=inputs, targets=target_distributions)},               # what the expert should then do
    head="head",                                   # the expert's final nn.Linear
    questions=["Which class is this?", ...],       # prompts about the expert that must not change it
)
g.fit(examples, steps=600)                         # then train the reader, as above
```

For each behaviour the best write is solved as a convex problem, and one logistic regression on the
language model's state decides between "not about the expert", "about the expert" and each behaviour.

The solver on its own:

```python
A = graft.solve.activations(expert, "body", X)
gain, offset, info = graft.solve.solve_write(A, expert.head.weight, expert.head.bias, targets)
y = graft.solve.apply_write(expert, "body", X, gain, offset)

gain, offset, _ = graft.solve.reversal_write(expert.head.weight, expert.head.bias)   # prefer what was ranked last
```

The problem is convex (paper, Proposition 5), so when the solver converges (`info["converged"]`) what
`solve_write` returns is the global optimum of the family; raise `iters` if it stops at the limit.

Tests:

```bash
pip install pytest && python -m pytest tests -q
```

They check that an untrained bridge changes nothing, that a closed gate reproduces the base model's reply
for twenty generated tokens, that modules returning tuples (attention layers) can be read, that a saved
bridge reloads, that the solved write and the closed-form reversal do what the propositions say, and that
`fit_steering` makes an unseen instruction steer the expert while an unseen question and an unrelated
prompt do not.

## What works and what does not

Read this before building on the library.

* The answer the bridge is trained to give is the **first generated token**. Later tokens are the language
  model continuing on its own.
* The language models used are small (135M to 1.5B parameters) and the chat format is ChatML without a
  system prompt. `graft/llm.py` assumes a Hugging Face causal model whose blocks are at `model.model.layers`.
* CPU only: there is no device handling yet, so models and tensors stay on the CPU.
* `fit_steering` needs an expert whose final layer is an `nn.Linear` fed by the write port; it refuses anything else.
* The experts we tested are three small networks we trained ourselves (a CNN with one attention block, a
  plain CNN, a fully connected classifier). The hooks handle tuple-returning modules, but we have not
  attached a large public pretrained model.
* Instructions in wording far from the training phrasings are still misread: on our blind benchmarks 87% are
  followed and about one in ten *win* or *lose* instructions is read as its opposite. Negated instructions are the
  weak spot (67 to 83%). See the paper's limitations section.
* Several experts: two bridges trained separately stay out of the way on unrelated prompts, but each gate
  opens on the other expert's prompts. Route with one joint classifier that has a class per expert
  (`experiments/27_joint_router.py`); the library does not do this for you yet.
* In our testbed a decomposed pipeline (linear probes on the expert, a classifier of the instruction,
  solved writes) matches the fused model's accuracy. We also tested whether injecting the expert's state is
  a better way to inform the language model than writing the fact into the prompt: with equal training we
  could not show that it is. If accuracy on fixed questions is all you need, build the pipeline. What grafting keeps is a single
  forward pass (a constant, small cost at one position where a tool call adds tokens).

## Layout

| Path | What it is |
| --- | --- |
| `graft/api.py` | `attach`, `fit`, `generate`, `save`, `load`, `ports` |
| `graft/solve.py` | Convex solver for last-layer writes; closed-form reversal |
| `graft/bridge.py` | `ExpertSocket` (forward hooks), `Writer`, `SelectWriter`, `SelectGate`, `Reader`, `Gate`, `Graft` |
| `graft/llm.py` | Frozen language model split at one block; last-position upper pass on cached keys/values |
| `graft/textcache.py` | Per-prompt cache of residual states, upper-block keys/values and base logits |
| `graft/c4.py`, `graft/expert.py` | The game (5 x 4 Connect Four, exact solver) and the experts used in the paper |
| `graft/control.py`, `graft/fused.py`, `graft/prompts.py` | Training and evaluation code and all prompts of the paper's experiments |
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

The remaining scripts (`02`, `03 --suite sources`, `05` to `12`) produce the earlier tables; each
script's docstring says which. Then:

```bash
python paper/make_tables.py && (cd paper && latexmk -pdf main.tex)
```

Proofs:

```bash
cd proofs && lake exe cache get && lake build
```

## Licence

MIT.
