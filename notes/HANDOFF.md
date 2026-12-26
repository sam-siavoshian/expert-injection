# Handoff: continuing on a machine with AWS access (written 25 Dec 2026)

This file is for a new session that has not seen the earlier conversation. It records what the owner asked for,
where the project stands, what was decided, and the next step. Read it together with `README.md`,
`notes/agents_search_for_six.md` and `notes/referee_round7.md`.

## State on 26 Dec 2026 (read this first; the sections below are the plan as it was written before the study)

- The trained-bridge study is done and `paper/main.pdf` is written around it: 212 runs, 24 registered predictions (52
  clauses: 35 held, 17 failed).  Registrations and addenda: `study/REGISTERED_gate.md`, `study/REGISTERED_stage3.md`.
- Independent referees, scores as given (conference scale; significance in brackets).  Round 1: 5, 5, 4 (4, 3.5, 3.5).
  Round 2: 5, 5, 5 (3.5 each).  Round 3: 4, 4, 4 (3.5 each).  Round 4, on commit `76da143`: 4, 5, 5 (3, 3.5, 3.5).
  **The owner's bar of 6 is not met.**  Block Q and the corrections after round 4 have not been refereed.
- What the referees say limits it: no result that is both surprising and secure, a small conditioner, one possibly
  contaminated face set behind the on-task claim, a probe close to its target, mostly single seeds, and a
  registration kept in our own repository.  More runs of the same kind do not change the first of these.
- Spent: about $397 (`notes/spend_ledger.md`).  The registered stop rule was $400, so no further run fits under it.
  The three buckets `bridge-study-*` still hold about 220 GB, about $0.17 per day.

**New line of work (26 Dec 2026): random seeds in published LoRA adapters.**  Results and limits: `results/seedleak/README.md`.
The core
effect was already published by others (see that file).  Open and untested: do copy-tracing tools wrongly link strangers who
used the same default seed?

## What the owner wants

An architecture that injects any frozen task-specific network (the "expert") into a frozen language model as if it
were one of its layers, so the model understands the expert, can control it, and decides when to route through it.
The owner's bar: an independent sceptical referee gives the paper 6/10 or more on their scale (10 = "Attention is
all you need", 7 = a strong industrial lab paper, 1 = three existing frameworks connected together). They want
autonomous work without check-ins, and honest reporting: no fabricated results or citations, failures reported, no
promises of a score.

## Where the project stands

- Paper: `paper/main.pdf`, 30 pages, a candid measurement study. Last independent referees: 4/10 and 4/10
  (`notes/referee_round7.md`). No referee round has been run since commit `4fa895d`.
- Main finding so far, mostly negative: when the consumer can see the same input, the hidden layer of a frozen
  expert adds little or nothing over its outputs plus the input. It adds a lot only when the outputs are narrow
  (the two-logit image classifier: about 70 points on reading the object) and even there most of it comes from the
  expert's pretrained backbone.
- A search by thirty agents for a CPU-feasible route to 6/10 found none (`notes/agents_search_for_six.md`). Three
  pilots failed their own bars, and so did a gate experiment on chess puzzles (`pilots/gate`): Maia-1900's hidden
  state does not beat its outputs plus the board. A trained bridge on chess is therefore not worth buying.
- Everything training-free in this repository runs on CPU. No GPU experiment has been run. No money has been spent.

## What was agreed

The owner can provide at most **$500 of AWS credit**. The plan is one GPU study: a trained bridge (a small
projector; expert and language model both frozen) from an expert's hidden layer into a language model of about 4B
parameters, compared with the same bridge fed the expert's complete outputs, with tool calling in text, and with
controls. The prediction to test: the hidden-layer bridge beats the outputs bridge only in proportion to what the
expert's output interface discards.

My estimate of the chance this lifts the paper to a 6: 15 to 20%. Say so again if asked; do not raise it without
evidence.

### Spending rules

- Hard cap $500 including storage. Ask the owner to set an AWS Budget alert at $500 if none exists.
- State the instance type and its hourly price to the owner before each launch. Check current prices; the figures
  below are from memory.
- Stop the instance whenever nothing is running on it. Long jobs run on the instance under `nohup` with logs and
  checkpoints, never tied to a laptop's terminal.
- One single-GPU instance is enough: `g6e.xlarge` (one L40S, 48 GB, roughly $1.9/hour on demand) fits a 4B model in
  half precision with room to train a projector, and an 8B model for a replication. At that price $500 is roughly
  230 GPU-hours after disk. Spot capacity is cheaper if every run checkpoints.
- A new AWS account often has zero quota for GPU instances. Check "Running On-Demand G and VT instances" in the
  chosen region first; request 8 vCPUs if it is zero. Approval can take a day or two.

### Order of work

1. **Write and smoke-test the training code on CPU (or the laptop) first**, on a 0.5B model and a few hundred
   examples, so no paid hour is spent on debugging. Nothing of this exists yet: `graft/bridge.py` is an older
   module for a different design.
2. **Register the go/no-go test before running it** (design, arms, metric, bar, in a file committed before the
   run). Arms: hidden-layer bridge; outputs bridge through the same projector; outputs as text; shuffled hidden
   states; no expert. One expert, one 4B model, one seed, about 5 GPU-hours. Suggested bar: the hidden bridge must
   beat the best non-hidden arm by a margin fixed in advance, on multi-token questions the outputs cannot answer.
3. If it fails, stop and tell the owner; the remaining credit is theirs. If it passes: 2 or 3 experts, 3 seeds,
   tuned baselines (including a fine-tuned reader of the input and a LoRA arm), then one 8B replication of the key
   comparison.
4. Use experts whose input the language model cannot read itself and whose outputs are narrow. The image-moderation
   classifier (`Falconsai/nsfw_image_detection`, experiment 54) is the one case here with a large hidden-over-output
   gap. Chess and the tweet classifier are poor choices, for the reasons above.
5. Rewrite the paper to nine pages around whatever the study shows, then run a fresh independent referee round and
   report the score as given.

### What a referee will say, so design for it now

- A trained projector into a language model is how existing vision-language models work, and a latent-injection
  chess system was published in 2026. The contribution has to be the controls (above all the outputs-through-the-
  same-projector arm) or a capability those systems lack.
- Every earlier headline in this project was matched by a trivial baseline once someone ran it. Run the trivial
  baselines first: property-blind rules, the un-fine-tuned backbone, a reader trained on the input with the same
  labels, equal tuning on both sides.

## Constraints that still hold

- Do not read or print the blind benchmark files (`data/*blind*.json`, `data/fresh_test.json`); aggregates only.
- Keep the owner's name, email and project out of requests to outside services. Web searches use generic terms.
- Verify every new citation by opening its page.
- Referees must be independent and not steered toward leniency.
- Push to `main`; no pull request unless the owner asks. Do not commit large data, caches or checkpoints.
- Player names from the Lichess games are never stored or printed.

## What is not in this repository

Large data and caches stayed in the cloud container that produced them and are not in git: `data/tweets.npz`,
the chess position files, `cache/`, the pilots' feature files. Each is regenerated by the script named in the
README (public downloads). The image features for experiment 54 are rebuilt by `experiments/54_image_expert.py`.

## Build and test

```
python -m venv .venv && . .venv/bin/activate && pip install -e .
python -m pytest -q tests
cd paper && python make_tables_chess.py && python make_tables_v2.py && latexmk -pdf main.tex
```

The table scripts need the result files under `results/`, which are committed.

## 26 Dec 2026, later: the seed line of work is closed
The false-accusation test was run at no cloud cost.  LoRA-Hash accuses 0.2 to 0.4% of same-seed strangers; the rule fixed before
the run said to stop below 5%.  It stays a small finding (`results/seedleak/README.md`).  Do not reopen it without a new reason.
