# Go/no-go test: does a trained bridge from a frozen expert's hidden layer beat every way of using its outputs?

Registered 2026-12-25 (UTC), BEFORE any run with the 4B language model and before any image of the test split was
given to any model.  The rule is implemented once, in `study/score.py::gate_verdict`, and committed with this file.

## What had been looked at before writing this

- The schema of the caption index.  One row of the test split was printed while checking it (image 391895, two of
  its captions).  No other test caption or image was read by us or by a model.
- A smoke test of the code on a laptop with a **0.6B** language model (Qwen3-0.6B), 3,000 training images and 200
  validation images.  Its purpose was to find bugs.  Its numbers are in the section "Smoke test" at the end; they
  are not results.
- A check of the three image networks on 32 training images (shapes, ranks of the output layers, that stored
  logits equal the networks' outputs).

## Question

Both networks are frozen.  The expert is a public image-moderation classifier (`Falconsai/nsfw_image_detection`, a
ViT-B/16 with two output logits).  The language model (`Qwen/Qwen3-4B`, text only) cannot see the image.  Only a
small conditioner is trained.  Does the conditioner fed the expert's hidden layer let the language model write a
caption of the image better than every arm that is given only what the expert outputs, by a margin fixed here?

With a two-logit expert the answer is expected to be yes if the bridge trains at all.  The test protects against a
bridge that does not train within the budget, fixes the analysis before the data are seen, and gives the reference
points that the later comparison with a wide expert needs.  Passing it is necessary for the rest of the study and
says nothing by itself about novelty: a trained projector into a language model is how vision-language models are
built.

## Data

COCO captions, Karpathy split, from the public index `yerevann/coco-karpathy` (pinned commit in
`study/__init__.py`) and the official 2014 image archives.  Train: train plus restval, 113,287 images.
Validation: the first 1,000 of 5,000 images by image id (not used for any decision in this test).  Test: all 5,000
images.  All images are ordinary photographs; the expert was never trained to describe them.

## Task and prompt

One prompt for every arm, in the language model's own chat template with thinking disabled:
user turn = `[8 soft tokens][facts]Write a one-sentence caption for the image.`; the reply is the caption.
`[facts]` is empty except in the text arm.  Training target: one of the image's reference captions, drawn with a
seeded generator.

## Arms

Every arm trains the same 8 free soft tokens (initialised from the embeddings of a fixed phrase).  In arms with a
projection, the projection's output (a three-layer MLP, hidden width 1,024, input standardised with training-set
statistics, last layer initialised at zero) is added to those tokens, so all arms start as the same function.

| arm | what the language model is given about the image |
| --- | --- |
| `nsfw_hidden` | the expert's pooled last hidden state (768 numbers, the activation that feeds its output layer), through the projection |
| `nsfw_outputs` | the expert's complete outputs (both logits), through the same projection |
| `nsfw_text` | the expert's outputs as text in the prompt ("An image classifier reports: normal 0.97; nsfw 0.03."), plus the free soft tokens |
| `nsfw_shuffled` | as `nsfw_hidden`, but the hidden state of a different image at training and at test time |
| `none` | nothing: the free soft tokens only |

## Training

One seed (0).  The order of images and the caption drawn for each are a function of the seed only, so every arm
sees the same examples in the same order.  Two passes over the training images, batch 64 (3,540 steps), AdamW,
no weight decay, gradient norm clipped at 1.0, linear warm-up over 3% of the steps then cosine decay to zero.
Language model in bfloat16, conditioner in float32.  The same settings for every arm; no arm is tuned.

Learning rate: 1e-3 for every arm (the usual value for training a projector in front of a language model; it
trained stably in the smoke test).  A comparison with 3e-4 on the small model was planned and dropped because the
laptop ran out of memory; no arm is tuned in this test, and tuning each arm on validation data belongs to the
study that follows a pass.

Budget rule, decided by a speed measurement that evaluates nothing: if two passes for `nsfw_hidden` are predicted
to take more than 75 minutes on the instance, every arm gets one pass (1,770 steps) instead.

## Evaluation

Greedy decoding, at most 30 new tokens, first line of the reply.  Primary metric: CIDEr-D on the 5,000 test
images, times 100, with the COCO toolkit's tokenizer and parameters (n-grams up to 4, sigma 6, document
frequencies from the test references).  `study/cider.py` re-implements the toolkit's scorer and is tested against
it.  Also reported: the negative log-likelihood of the reference captions (nats per caption), and for
`nsfw_hidden` the same two numbers with the hidden state of a different image given at test time only.

## Bar

Let H be the CIDEr-D of `nsfw_hidden` and B the highest CIDEr-D among `nsfw_outputs`, `nsfw_text`,
`nsfw_shuffled` and `none` (the best arm is picked on the test set itself, which favours the baselines).

**PASS** if and only if H - B >= 20.0 points and the 95% interval of the paired difference (bootstrap over the
5,000 test images, 10,000 draws, seed 0, document frequencies held fixed) lies entirely above 10.0 points.
Anything else is **FAIL**.  If FAIL: stop, report to the owner, spend nothing more.

## If it passes: arms run next, with predictions written now

Same model, data, settings and seed.  These are not part of the bar.

| arm | given to the language model |
| --- | --- |
| `in21k_hidden` | pooled hidden state of the public encoder the expert was fine-tuned from (`google/vit-base-patch16-224-in21k`) |
| `untrained_hidden` | pooled hidden state of the expert's architecture with fresh weights |
| `nsfw_grid` | the expert's last-layer tokens: CLS plus the 14x14 patch tokens averaged in 2x2 blocks (50 tokens), each through a two-layer projection, after the 8 soft tokens |
| `in1k_hidden` | pooled hidden state of a wide expert (`google/vit-base-patch16-224`, 1,000 logits; same architecture, same pretraining) |
| `in1k_outputs` | all 1,000 logits of the wide expert, through the same projection |
| `in1k_text` | the wide expert's five most probable labels with probabilities, as text |

Predictions (each will be reported as held or failed):

1. **The encoder before fine-tuning is at least as good as the expert.**  `in21k_hidden` >= `nsfw_hidden` in
   CIDEr-D.  If so, what the bridge carries is what pretraining left in the expert, as the probes of the earlier
   paper found.
2. **An untrained network carries little.**  `untrained_hidden` is less than 10 points above `none`.
3. **A wide head discards nothing that the pooled state has.**  The wide expert's output layer has rank 768 of
   768, so its logits determine its pooled hidden state.  Prediction: |`in1k_hidden` - `in1k_outputs`| <= 5
   points.  If the hidden arm leads by more, the difference is not information; it is that the logits are a
   badly conditioned encoding (singular values of the head from 0.008 to 4.7) that this projection does not
   invert within the budget.
4. **Text is the lossy step for a wide expert.**  `in1k_outputs` - `in1k_text` >= 10 points.
5. **The narrow expert's outputs carry almost nothing.**  `nsfw_outputs` and `nsfw_text` are each less than 5
   points above the higher of `none` and `nsfw_shuffled`.  (The smoke test showed that an arm with a projection
   can fit the caption style better than the free tokens alone without using its input, so `nsfw_shuffled`, which
   has the same parameters and no information, is the floor that matters.)
6. **The hidden arm uses the image.**  `nsfw_hidden` with another image's state at test time falls to within 5
   points of `none`.
7. **Tokens beat the pooled state.**  `nsfw_grid` > `nsfw_hidden`.

Predictions 3 and 4 are the two ends of the claim the study is about: that a bridge from the hidden layer beats
a bridge from the outputs only by what the output interface discards (nearly everything for two logits, nothing
for a full-rank head), and that the rest of the gap to tool calling is the cost of writing outputs as text.

## Cost

One `g6e.xlarge` (one L40S, 48 GB), on demand in us-east-1, $1.861 per hour at the time of writing (AWS price
list, 25 Dec 2026).  Expected: about 6 hours for the five registered arms, about 13 hours if the test passes and
the six further arms run; the instance powers itself off when the script ends and in any case after 16 hours.
Expected cost $12 to $25, at most $30 plus a few dollars of disk.

## Smoke test (0.6B model, laptop; not results)

Qwen3-0.6B, 3,000 training images, two passes, batch 16, learning rate 1e-3, 200 validation images, seed 0.
Negative log-likelihood of the reference captions, nats per caption (lower is better):

| arm | validation | with another image's state at test time |
| --- | --- | --- |
| `nsfw_hidden` | 35.18 | 43.29 |
| `nsfw_outputs` | 38.23 | 38.34 |
| `none` | 39.92 | |

The hidden arm uses the image (8 nats worse with another image's state).  The outputs arm is 1.7 nats better
than `none` but does not change when its input is swapped, so that gain is capacity, not information.  The text,
shuffled and grid arms were run for a few steps each on the same model to check that they execute (the full
smoke runs of those arms stalled when the laptop ran out of memory and were stopped).  No caption score was
computed, and the test split was not touched.

## Addendum, 25 Dec 2026, written before the pilot below was started and before any 4B run

The account had no GPU quota and the request went to a support case.  While waiting, the same protocol is run at
small scale on a CPU instance (`study/aws/run_pilot_cpu.sh`): Qwen3-0.6B, all eleven arms above, the full training
set, the same settings, **scored on the 5,000 validation images only**.  The test split is not extracted on that
machine and no test image is given to any model.  Nothing in the rule, the arms, the settings or the predictions
above is changed after seeing the pilot; if the pilot suggests a change, it is made in the study that follows a
pass and is reported as made after the pilot.  The pilot's numbers will be reported as a third model size, with
the statement that they were seen before the 4B test.

## Note, 25 Dec 2026 (still before any 4B run and before any pilot score)

The two on-instance scripts, `study/aws/run_gate.sh` and `study/aws/run_pilot_cpu.sh`, were not in the commits
above: an old rule in `.gitignore` (`run_*.sh`) hid them, and this was noticed only when an edit to the pilot
script did not show up in `git status`.  They are tracked from commit f1fa9de.  The rule, arms and settings they
run are the ones written above; the commit history cannot show that for the time before f1fa9de, so it is stated
here.  The pilot script picks one pass or two by its own speed rule (one pass if two would take more than 180
minutes for one arm); the choice it makes is reported with the pilot's numbers.

## Note 2, 25 Dec 2026, 08:30 UTC (before any 4B run; no score of any kind exists yet)

* **The CPU pilot was cancelled.**  It was stopped while it was still extracting features, before any arm was
  trained, and its machine was terminated at 08:21 UTC.  No pilot score exists, so nothing was seen before the
  4B test.  The 0.6B model will be run later as a further model size, on the same footing as the others.
* **The test runs as SageMaker training jobs, not on a rented machine.**  The account's EC2 GPU quota is still
  zero; training jobs on `ml.g6e.xlarge` (one L40S with 48 GB, the GPU named above) were accepted.  One job
  extracts the features for all three splits (`study/aws/run_extract.sh`).  One job on `ml.g6e.xlarge` measures
  training speed and applies the registered rule once (two passes unless two would take more than 75 minutes),
  and that choice is used for every arm.  The five arms are then trained and evaluated by
  `study/aws/run_arms.sh` in three jobs that run at the same time on `ml.g6e.xlarge`, `ml.g6e.2xlarge` and
  `ml.g6e.4xlarge`; each has one L40S and they differ only in CPU count.  The generated captions are copied to
  the laptop and scored there with the same command, `python -m study.score --split test --gate`, with the
  PTB tokenizer.  `study/aws/run_gate.sh`, the one-machine version, is kept but is not what runs.
* The rule, the arms, the settings and the predictions above are unchanged.
* Added 09:25 UTC, still before any score: `nsfw_text` ran out of GPU memory at step 50 on the 48 GB card (its
  prompts are longer), so that arm is run with the same settings on `ml.g7e.2xlarge` (one 96 GB card).
* Added 09:50 UTC.  At this time the validation losses of `nsfw_hidden` and `nsfw_outputs` had been printed (no
  caption score yet).  The 96 GB instance types had no capacity for 25 minutes, so those two requests were
  cancelled and `nsfw_text` is run on a 48 GB card with `--accum 2`: each batch of 64 is computed as two halves
  whose gradients are added before the one optimiser step.  This is the same gradient (a test in
  `tests/test_study.py` checks that the trained weights agree), and it is the only arm run this way.
