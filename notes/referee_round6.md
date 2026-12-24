# Round 6: two independent referees on commit ff1d68c (24 Dec 2026)

Two fresh reviewers read the PDF, the code, the results and the proofs, traced numbers to result files and ran their own
checks. Neither saw the other's report or any earlier review. Both were told that an inflated score would harm the authors.

| | NeurIPS overall | soundness / presentation / contribution | authors' scale (10 = "Attention Is All You Need") |
| --- | --- | --- | --- |
| Referee A (full review) | 4 / 10 | 3 / 3 / 2 | 3.0 |
| Referee B (claims and novelty audit) | 4 / 10 | 2 / 3 / 2 | 2.8 |

Round 5 was 4 and 3 (2.6 and 2.5 on the authors' scale). Both referees call the paper a candid measurement study with
mostly negative results and an engineering baseline, not a new method, and its main-track case weak.

## What held up (both)

Every generated number traced matches its result file. No leakage between fitting and test data; penalties, epochs and
tap depth are chosen on training or validation data. The image and tweet reading gaps reproduce and are large (emotion,
hidden minus best output reader: paired interval [+16, +22]). The sarcasm result, the ordering of the strength families
in log-likelihood and the Maia negative hold. Tests pass (9); Lean files have no `sorry`.

## Why the score is 4

1. **Novelty.** The positive reading result is that fine-tuned pretrained encoders with two or three logits keep
   pretraining features in the penultimate layer, which the transfer and probing literature leads one to expect; the
   encoder the image classifier was fine-tuned from does better than its hidden layer. Routing is a replication. The
   convex write is a rescaled last-layer refit. The assembled system equals a pipeline.
2. **Confound.** Across the four experts, narrow output coincides with "fine-tuned pretrained encoder" and wide output
   with "trained on its task alone". Questions were chosen by the authors, two of them after first results.
3. **The language model does little**, and nothing shows it doing something a probe and a rule cannot.
4. **Statistics.** Single seeds; prompts for fitting and testing written by one language model; the chess prompt set
   scored four times; small numbers of tweets behind some comparisons.

## Errors they verified, and what was done

| Finding | Action |
| --- | --- |
| Tweet system: three of every five tweets require a change, so doing nothing gives 40%, not 50%; fixed sarcasm (39%) equals nothing | Text, README and script comments corrected |
| "Nothing we asked is read better from Maia's hidden layers": false for material and mate in one, which a rule computes | Reworded to "no question that a rule does not compute" |
| Paired routing statistics come from a refit at 91.0%, the table says 92.0% | Stated in the text |
| Stronger word-count baselines (referee B): 79.5 to 85.5%; against the best the 3B state leads by 5.5 points, p = 0.09 | Rerun by us, confirmed, reported; the routing claim is now "suggestive" |
| Strength: one temperature closes 33% of the log-likelihood gap (referee A) | Added to `experiments/51` and the table; gains are now also reported over that baseline |
| Solved game: the expert's architecture trained from scratch on the board reads value at 86.4% (referee B) | `experiments/58`: 87.2% over three seeds; the hidden-state gain is about 2.5 points, not 7 |
| Chess dial table: "best band" column is by log-likelihood, caption said move matching | Header and caption corrected |
| Style writes inside the chess system had not converged (80 iterations) and were not marked | Marked in the text and the limits |
| `moderate` comparisons rest on 35 tweets; system intervals treat draws as independent | Stated; the `moderate` claims are withdrawn |
| Zero-shot language-model row: degenerate for two tasks, probably a readout fault | Row removed; described as a failed control |
| README: "6% read as opposite at 3B" (it is 3%) | Corrected |
| Citations for two statements were swapped; a withdrawn near-duplicate figure | Corrected; both overlap measurements given |
| Uncited prior work: Yang, Steinhardt and Hu 2023; ViM; Song and Shmatikov; Merchant et al.; SSF; Lugoloobi et al. | Each page opened and verified; cited, with what each already establishes |
| Table of Maia readers did not say what the output network is given; "best reader" is chosen on the test set | Stated in the caption |
| Proposition 4 and Proposition 3(iii) are worded slightly beyond the Lean statements | Stated in the appendix |

## Experiments added in response

- `experiments/57_confound.py`: a pretrained encoder with a wide head (ImageNet-1k ViT) and a network trained from scratch
  with a narrow head, to separate "narrow outputs" from "pretrained encoder". Result: the wide pretrained expert gains 3 to 6
  points from its hidden layer; the narrow from-scratch expert gains 26 points over its outputs (29.8% to 56.2%) and loses to
  the same architecture trained on the pixels with the reader's labels (71.0%). Narrow outputs decide whether hidden beats
  outputs; pretraining decides whether hidden beats learning from the input. One network and one seed each.
- `experiments/56_image_compose.py`: whether the language model adds its own knowledge to a hidden read. It does not, with
  the 3B model and our prompt: given the true object it answers "no" to 94% of object-question pairs.
- `experiments/55_tweets_system_gated.py`, `experiments/58_c4_board_conv.py`, a temperature row in `experiments/51`.

## What they say would raise the score

1. A testbed where hidden access is valuable in a way that is not expected: a task-trained policy with a narrow head and a
   rich input, with strong input controls, seeds and intervals (feasible on CPU for small policies).
2. The language model doing something with the expert's state that a probe and a rule cannot: multi-token, compositional
   answers, against the present pipeline as the baseline (referee B: not feasible on this machine; needs GPUs).
3. Repaired evaluation: fresh single-use test prompts, ideally written by people; a second model family; tuned prompting
   baselines; paired tests everywhere.

The changes made after these reports have not been seen by a referee.
