# Seeds in published LoRA adapters: results of 26 Dec 2026

Registration: `study/REGISTERED_seedleak.md` (commit a79c5e3, before the run).  Data: `survey.json`, `seedleak.json`.

**Survey (public adapters, totals only).**  With 12 guessed seeds, the exact seed of 138 of 176 adapters (83 of 114
authors) can be named from one small published matrix: 68 used 3407, 58 used 42.  Wrong seeds: 0 matches in 5,280
comparisons, largest cosine 0.02 (matches: above 0.2, up to 1.0).  Sample: up to 60 listed adapters for each of eight
popular bases, only those with a readable safetensors file; it favours one training tool and is not a rate for the hub.

**Planted words (own adapters, public text, Qwen3-4B).**  Mean AUC over three text sets, words seen 16 times:

| scored from | 60 steps | 600 steps |
| --- | --- | --- |
| published matrix | 0.59 | 0.54 |
| start removed (seed known) | 0.78 | 0.76 |
| start estimated from two other same-seed adapters | 0.75 | 0.73 |
| the start alone (control) | 0.57 | 0.47 |
| black box: how much likelier the tuned model makes the word | 0.79 | 0.71 |

Predictions: 1 failed (0.78, needed 0.80); 2 held (+0.19); 3 held (0.03 apart); 4 held (0.76); 5 failed (words seen
once: 0.50, chance).  Removing the start raised the score in all six adapters.

**What this does not show.**  Words seen once do not leak and words seen four times barely do (0.58).  The highest-ranked
words are mostly rare "glitch" tokens, so this does not print a readable list of training words.  Asking the tuned model
does about as well, so the matrix adds no clear advantage to someone who can run it.  One model, one rank, one seed.

**Known before us (reading of 26 Dec 2026; corrects the first version of this note, which claimed more).**
- That lora_A is alike because of a shared start and not because of what was learned: "Asymmetry in Low-Rank Adapters"
  (arXiv 2402.16842) and "Rethinking Parameter Sharing" (arXiv 2509.25414, ACL Findings 2026).
- That a shared start misled a published claim about a set of about 500 Mistral adapters, half of which share one A:
  Holdout Labs, "Shared Initialisation Confounds the LoRA Evidence for Universal Weight Subspaces" (GitHub, Oct 2026).
- That seeds leave traces in trained language models: SeedPrints (arXiv 2509.26404, ICLR 2026); seeds recovered from
  untouched rows of full models: checkpoint forensics (Nov 2026).
- Sharing the start on purpose to merge better: shared-LoRA (GitHub).  A maintainer's test of the same start in successive
  runs found no measurable difference (unsloth issue 14327), which lowers our interest in the merging test.
- Tokens from gradients by the same span argument (DAGER, arXiv 2405.15586); document words from adapters by another
  route (arXiv 2611.09454).

**Not found in about a dozen searches:** the exact seed named for adapters across many unrelated authors; the start removed to
expose training words (weak, see above).
- Seeds rotate the input side of an update and leave the output side alone: "Weight-Space Geometry of Offline Reasoning
  Training" (arXiv 2606.23740).

## Do copy detectors accuse strangers who share a default seed?  (26 Dec 2026)

Registration and stop rule: `study/REGISTERED_falsecopy.md` (commit 973c47b, before the run).  Data: `falsecopy.json`.
After that commit and before any result, the fetcher was fixed (it hid rate-limit errors, so five listings came back
empty) and the pair loop was replaced by matrix products with the same maths; the design did not change.

594 public adapters, 382 authors; seed named for 455 (77%).  12,765 same-seed and 17,500 different-seed stranger pairs.
Each threshold flags 0.1% of different-seed pairs.  Eight pairs with nearly equal B (possible real copies) are left out.

| detector | same-seed strangers accused |
| --- | --- |
| the published numbers compared directly | 88.9% |
| overlap of input subspaces | 77.6% |
| cosine of the update B x A | 11.9% |
| LoRA-Hash, 128 / 1024 bits (our reimplementation) | 0.18% / 0.42% |

Predictions: 1 failed (88.9%, needed 90%); 2 failed (77.6%, needed 90%); 3 held; 4 held; 5 held (swapping the shared start
for a random one clears 1,514 of 1,560 first-layer accusations).  The detectors work: made copies were caught 95 to 100%.

**Decision by the rule fixed before the run: under 5%, so this is a short note and we stop.**  The published tool is safe
because it compares the update and not the raw numbers.  Only simple comparisons are fooled, and the remedy is already
known practice: compare B x A.  Limits: six modules and not the whole adapter; LoRA-Hash was made for image adapters and
its code was not found; pairs are not independent of each other, since one adapter sits in many pairs; same-seed strangers
also share a training tool and perhaps a tutorial.  MoTHer and modelDNA were not run.
