# Round 7: two independent referees on commit b03bb5b (24 Dec 2026)

Two fresh reviewers, with no access to earlier reviews or to each other, read the PDF and the code, traced numbers to
result files and recomputed several from cached data. Both were told that an inflated score would harm the authors.

| | NeurIPS overall | soundness / presentation / contribution | authors' scale (10 = "Attention Is All You Need") |
| --- | --- | --- | --- |
| Referee C (full review) | 4 / 10 | 3 / 2 / 2 | 3.0 |
| Referee D (claims and novelty audit) | 4 / 10 | 2 / 3 / 2 | 3.5 |

Round 6 was 4 and 4 (3.0 and 2.8). Four rounds in a row have returned 4 or below. Both referees again describe a candid
measurement study of largely expected effects at small scale, with no new mechanism and no capability shown, and a weak
main-track case.

## What held up

Every number either referee recomputed matched (image reading, tweet reading, routing, the style baseline as specified,
strength, the Maia readers, the Connect Four controls, the confound experiment). No leakage between fitting and test data.
The "even" behaviour on the solved game survives a baseline the paper omitted (a network on the real-valued logits and
the legal mask: 62 to 63% against 80.8%; now `experiments/63`). The propositions match the Lean theorems with the gaps the appendix discloses.
Tests pass.

## Errors they verified, and what was done

| Finding | Action |
| --- | --- |
| **Conditional behaviours had no property-blind floor.** "Always reverse" scores 72.2% on the balanced score for sarcasm (gated write 73.6%, probe of outputs then rule 70.8%); "always negative" scores 74.8% for moderate, above every method. On the draw of the system experiment the blind rule would deliver about 78 to 80%, above the gated system's 64 and 70% | `experiments/62`; both trivial rules and plain accuracy added to the table; the claims now rest on accuracy, where the gated write (76.4%) and the hidden probe with a rule (83.8%) beat doing nothing (69.8%) and output-based methods do not; all `moderate` claims withdrawn |
| **Style comparison unequal.** The output side had an offset only, with the penalty selected for the hidden write | `experiments/59`: both output families and the hidden write, each with its own penalty chosen on held-out games. The hidden write leads by 4 points (aggressive, 73.7 against 70.0%) and 6 points (quiet, 84.1 against 77.7%), not 13 |
| Solved game said to "lose to learning from the input" (hidden 89.7%, board reader 87.2%) | Corrected: 2.5 points ahead |
| Numbers typed by hand with no script: word-count variants, composition figures | `experiments/60` and an addition to `experiments/56`; the text now uses generated values |
| Routing section called the advantage "suggestive" and then "established" | One statement: suggestive on chess, none on tweets, not tested on Connect Four |
| "Four experts in all parts of the study" (the image classifier is read only) | Corrected |
| "Hidden access beat every output reader on the tweet classifier" (not for offensive language) | Corrected |
| A caption said the outputs "do not carry" offensive language | Corrected |
| "Temperature 0.69" is a logit scale (temperature 1.45) | Corrected |
| A dangling forward reference; a boilerplate `proofs/README.md`; README overstating the generator | Corrected |
| Uncited: Hewitt et al. 2021 (conditional probing), Pimentel et al. 2020, Mukhoti et al. (concept forgetting); tension with Jiao et al., who retarget skill by fine-tuning only Maia-2's final layer | Pages opened and verified; cited; the tension is discussed |
| Missing control: a probe of a general language model's own state on the tweets | `experiments/61`: a frozen 1.5B model's state is level with the expert's hidden layer on emotion and offensive language and 4 points ahead on irony (0.5B: 3 to 6 points behind). The paper now says that a language model that can read the tweet gains nothing from this expert's hidden layer |
| Abstract was a wall of numbers | Rewritten, about half the length |

Not done: the paper is far over the nine-page limit; input readers are still small and untuned; one seed for most trained
items; no human-written prompts; no fine-tuned text encoder as the tweet input reader; Maia's unpooled tower not probed.

## What they say would raise the score

1. A controlled sweep in place of six single experts: head width by pretrained or not, three to five seeds, tuned input
   readers. Feasible on CPU for small networks; a GPU is needed for anything with rich input.
2. A language model doing something with the expert's state that a probe and a rule cannot. Both referees: not feasible
   on this machine.
3. Or cut to a short methodology paper on controls for "the model knows more than it says" claims: rewriting only, with a
   lower ceiling.

The changes made after these reports have not been seen by a referee.
