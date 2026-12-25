# Search for a route to 6/10: thirty agents (25 Dec 2026)

Twenty agents each proposed one research direction after reading the referee reports and searching the literature; six
sceptical critics assessed all twenty (two for prior art, one for feasibility on this machine, two as referees, one for
confounds); three pilots were run, one at a time, for the top-ranked CPU-feasible proposals; one independent referee read
everything. Critics and the final referee were told not to be lenient. Scores below are the two referee-critics'
judgments, made before the pilots; they are opinions, not measurements.

## Verdict of the final referee

Nothing on the list plausibly reaches 6/10 on this machine. Predicted score for the best plan executed well: most
likely 5, range 4 to 5.5; probability of 6 or more about 10%. With the full GPU study (about $120 to $150) about 20%.
The same controls paper judged in an evaluations-and-datasets track: about 25 to 30% for a 6.

## Ranking before the pilots

| proposal | new? (1-5) | runs here? (1-5) | score if it works | chance it works |
| --- | --- | --- | --- | --- |
| What a planner knows before it moves: public and private foresight in frozen Sokoban policies, and plan writes | 3 | 4 | 5.5 / 6 | 0.3 / 0.25 |
| Rigor-only repair (seeds, tuned input readers, human-written routing text, second model family, corrected pair | 2 | 4 | 5 / 5 | 0.6 / 0.6 |
| The Inside Premium: a pre-registered controls paper in the Hewitt–Liang / Kantamneni mould (one claim, one met | 2 | 5 | 5 / 5 | 0.55 / 0.55 |
| The Hidden-Surplus Census: what the last hidden layer of ~340 public fine-tuned classifiers carries beyond the | 3 | 4 | 5 / 4.5 | 0.55 / 0.6 |
| Compute access and price of the GPU centrepiece: a frozen-LLM bridge with the controls latent-injection work l | 3 | 1 | 5.5 / 5.5 | 0.25 / 0.3 |
| The K−1 law: a classifier's outputs tell a reader what the top K−1 principal components of its last hidden lay | 3 | 4 | 5.5 / 5 | 0.3 / 0.35 |
| The missing arm: a CPU-trained projector into a frozen LM, used to test whether the "verbalization debt" is an | 3 | 3 | 5 / 5.5 | 0.25 / 0.3 |
| Convex edits at every depth: a two-channel ("decoupled") write into a frozen expert with certified optima, and | 2 | 4 | 5 / 5 | 0.35 / 0.3 |
| Certified ceilings for affine writes: what duality can and cannot prove about steering a frozen network (and o | 3 | 4 | 4.5 / 4.5 | 0.6 / 0.6 |
| Seeing more is not knowing better: an expert's hidden layer tells an overseer what it sees, not whether it is  | 2 | 5 | 5 / 4.5 | 0.3 / 0.55 |
| Closed-form stitching of a frozen expert into a frozen LM: an error budget against the nearest-anchor rule (as | 2 | 4 | 4.5 / 4.5 | 0.6 / 0.55 |
| Is the untrained-network null enough? Re-testing published "the network knows X" probing claims on game expert | 3 | 3 | 5.5 / 5 | 0.2 / 0.2 |
| Neither alone: a four-interface separation for reading a frozen expert (outputs, hidden, input, hidden×input), | 2 | 5 | 5 / 4.5 | 0.3 / 0.4 |
| ECG as the domain testbed: what a task-trained narrow expert's inside offers beyond an untrained network and a | 2 | 4 | 4.5 / 4.5 | 0.5 / 0.5 |
| The stranger test: a frozen expert's inside knows the input, not itself (contrarian angle; close to a dead end | 2 | 5 | 4.5 / 4.5 | 0.4 / 0.55 |
| Read the state or read the prompt? Human-written, open-set routing to 10-350 tools from a frozen language mode | 2 | 3 | 4.5 / 4.5 | 0.4 / 0.5 |
| Zero-shot, language-specified conditional writes into a frozen narrow-output expert that the language model ca | 2 | 4 | 5.5 / 5.5 | 0.12 / 0.15 |
| Does it play nicer? Dose-response and a control ladder for language-steered frozen game policies | 2 | 5 | 5.5 / 5 | 0.08 / 0.1 |
| The output-reweighting control: an exactly solved last-layer optimum as a reference point for language-model s | 2 | 2 | 4.5 / 4.5 | 0.12 / 0.2 |
| Where tool-call latency goes, and how little of it fusion alone removes: a matched four-interface cost account | 2 | 4 | 4 / 4 | 0.7 / 0.7 |

## Pilots

| pilot | outcome | what it showed |
| --- | --- | --- |
| Sokoban planning agents (public DRC checkpoints) | mixed | With a properly trained board reader the hidden-state advantage on far-ahead plans falls from 20 points to about 6, and to under 1 at 32+ steps; a second agent rolled forward in the simulator predicts the first agent's future as well as a probe of its own state (96.1 vs 95.8%); a scripted action prefix ties the hidden write (51 vs 55%, p = 0.64). |
| Census of 12 public fine-tuned classifiers, 48 model-property pairs | no | Hidden beats logits in 33 of 48, but beats logits, the un-fine-tuned base encoder and a general language model together in 0 of 48; the base encoder beats the expert's hidden layer in 17 of 48; a DistilBERT fine-tuned on the same 600 labels beats the hidden probe in 33 of 48 and never loses. |
| "K-1 law" for the hidden-over-output gain | no | Fails its own registered error bound in every family; in fine-tuned experts the head's row space is nearly orthogonal to the top principal components (overlap 0.03 to 0.12). |

Pilot code and outputs: `pilots/` (large intermediate files are not committed).

## Errors in the paper that the search exposed, and what was done

| finding | action |
| --- | --- |
| The "fixed write fails on sarcasm, gating repairs it" result was an artefact of soft targets and a penalty grid without zero | `experiments/64`: one protocol for every family. Doing nothing 69.8%, network on the outputs 72.3%, fixed write 74.5%, gated write 77.7%, probe then rule 83.9%. Section, abstract, introduction and README rewritten |
| The 1,000-logit ViT's head has rank 768 of 768, so its logits determine its hidden layer; the reported 3 to 6 point gain is a reader artefact | Stated in the reading section, abstract, introduction and README |

## What the final referee recommends

1. A gate experiment before any GPU spending: does a chess network's hidden layer carry anything about puzzles that all
   non-hidden inputs together do not (registered bar: +0.05 Spearman on rating and +5 AUC points on themes).
2. If it fails, no trained bridge on chess; write the nine-page controls paper (one claim: when the consumer sees the same
   input, the inside of a frozen expert saves computation and labels, not information), aimed at TMLR or an
   evaluations track.
3. A result that would more reliably reach 6 lies outside every proposal: a trained bridge into a 4B+ language model that
   shows a capability on a real task and beats tool calling under strong controls, at a budget of hundreds to thousands
   of dollars.

## The gate experiment, run afterwards (`pilots/gate`)

60,000 Lichess puzzles (36,000 / 12,000 / 12,000), targets: puzzle rating and ten themes. The bar was written down
before any reader was fitted: the hidden state of Maia-1900 must beat everything non-hidden together by 0.05 Spearman
on rating and 5 AUC points on themes.

| reader | rating (Spearman) | themes (macro-AUC) |
| --- | --- | --- |
| untrained network's hidden state | 0.317 | 0.762 |
| board alone | 0.407 | 0.799 |
| outputs of the three Maia networks alone | 0.445 | 0.794 |
| hidden state of Maia-1900 (8,512 numbers; linear or MLP) | 0.521 | 0.842 |
| everything non-hidden together (outputs + board; linear, MLP or boosted trees) | 0.546 | 0.847 |
| the same plus statistics of the solution line | 0.820 | 0.943 |

Hidden minus non-hidden: -0.026 Spearman [-0.038, -0.013] and -0.5 AUC points [-0.8, -0.1]. **The gate fails.**
The hidden state is ahead of the board alone (+0.11, +4.3 points) and of the outputs alone (+0.08, +4.8 points), but
not of the two together given boosted trees. Post hoc, with the same reader class on both sides the hidden state is
slightly ahead (MLP against MLP: +0.015 Spearman, +2.4 AUC points), still far below the bar. Limits: one split, no
grouping by game (the file has no game id), the stronger Leela network was not run (31 minutes over the budget).

Consequence: on this evidence a trained bridge from a chess network's hidden state into a language model has nothing
to carry that its outputs and the board do not, so the GPU study on chess should not be bought.
