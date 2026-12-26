# Stage 3: what a language model gets from a frozen expert, by interface

Written 25 Dec 2026, about 10:00 UTC, and committed before any run listed here was started.  It is carried out
only if the go/no-go test (`study/REGISTERED_gate.md`) returns PASS.

## What was known when this was written

* Two of the five gate arms had finished and were scored on the test split: `nsfw_hidden` 79.2 CIDEr-D,
  `nsfw_outputs` 6.4 (difference 72.9, interval 71.1 to 74.7).  The other three (`nsfw_shuffled`, `none`,
  `nsfw_text`) were still training; the verdict did not exist yet.
* No arm of this file had been run at any model size.  The six arms of block A have predictions written in the
  gate file; they are not changed here.
* A sceptical reading of the design was done by a separate agent before the gate finished.  Its main points, which
  this stage is built to answer, were: (1) a trained projection into a frozen language model is known (Frozen,
  ClipCap, LiMBeR), so the hidden arm alone is not new; (2) a hidden layer beating two logits is forced by the
  amount of information, and the moderation logits are nearly constant on these images; (3) if the general
  encoder does as well as the expert, the expert plays no part; (4) the text arm is weak (five labels, two
  decimals, frozen model); (5) one task, one metric, one seed, one untuned learning rate.

## Questions

1. **Width.**  At an equal number of values passed, does it matter whether they are the expert's outputs or a
   summary of its hidden layer?  (Blocks B, C.)
2. **Real narrow experts.**  Does the gate result hold for narrow experts whose outputs do vary on these images,
   with other architectures and other pretraining?  (Block C.)
3. **What narrow training costs.**  How much of the general encoder's usefulness for description is left in an
   expert fine-tuned from it, and where in depth is it lost?  (Blocks A, C, J.)
4. **Text against vectors.**  How much of the gap between the outputs as a vector and the outputs as text is the
   text's fault: fewer classes listed, rounding, a frozen reader?  (Block G.)
5. **Where the numbers stand.**  The same bridge on a language-supervised encoder, on a self-supervised one, and
   with the image encoder trained on the captions.  (Block D.)
6. **Do the orderings survive** a learning rate chosen per arm, other seeds, two other model sizes, a second task
   and a second metric?  (Blocks E, F, H, I, and the stored-caption analysis.)

## Settings

Unless a block says otherwise, every run uses the gate's settings: Qwen3-4B frozen, seed 0, two passes over the
113,287 training images, batch 64, AdamW, learning rate 1e-3 with 3% warm-up and cosine decay, gradient norm
clipped at 1.0, 8 soft tokens, projection with two hidden layers of 1,024, greedy decoding of at most 30 new
tokens, evaluation on 1,000 validation images and the 5,000 test images, and a second evaluation with another
image's features.  Runs whose prompts or model do not fit a 48 GB card at batch 64 use `--accum` (the batch is
computed in pieces and the gradients added: the same gradient).  Features come from one extraction per network
(`study/extract.py`); every repository is pinned by commit in `study/__init__.py`.

Scores: CIDEr-D x100 on the test split with the PTB tokenizer, paired bootstrap over images (10,000 draws, seed
0) for every difference quoted.  Where a block has three seeds, the mean and the standard deviation over seeds
are given beside the per-seed intervals.  A choice between settings (block E) is made on the 1,000 validation
images only.  Object-mention precision and recall against the COCO instance labels (`study/analyze.py`) are
computed for every arm from the stored captions and reported beside CIDEr.

## Blocks

**A. Reference arms and the wide expert (6 runs; predictions 1 to 7 of the gate file).**
`in21k_hidden`, `untrained_hidden`, `in1k_hidden`, `in1k_outputs`, `in1k_text`, `nsfw_grid`.

**B. Width within one expert (10 runs).**  The 1,000-class expert cut to k values, k = 2, 10, 100:
`in1k_outputs_k{k}` (k of its logits, a fixed random choice of classes), `in1k_hidden_pca{k}` (the k leading
principal components of its hidden layer), `in1k_hidden_rand{k}` (k random directions); and `nsfw_hidden_pca2`.

**C. Six further narrow experts (24 runs).**  Public classifiers, chosen before any of them was run, for variety of
task, architecture and pretraining; none was trained to describe scenes.

| name | repository | architecture | classes | fine-tuned from |
| --- | --- | --- | --- | --- |
| `emotion` | dima806/facial_emotions_image_detection | ViT-B/16 | 7 | ImageNet-21k ViT |
| `gender` | NTQAI/pedestrian_gender_recognition | BEiT-B/16 | 2 | BEiT (22k) |
| `leaf` | cvmil/dinov2-base_rice-leaf-disease-augmented_fft | DINOv2 ViT-B/14 | 8 | DINOv2 |
| `aigen` | Ateeqq/ai-vs-human-image-detector | SigLIP ViT-B/16 | 2 | SigLIP (language-supervised) |
| `cells` | rukundob451/convnext-tiny-224-finetuned-papsmear | ConvNeXt-T | 6 | ConvNeXt-T (ImageNet) |
| `defect` | varcoder/resnet-101-CivilEng11k_3Classes | ResNet-101 | 3 | ResNet-101 (ImageNet) |

For each: `<name>_hidden` (the input of its final linear layer), `<name>_outputs` (its logits), `<name>_text`
(every class with its probability, two decimals), `<name>_hidden_pca<k>` with k = its number of classes.

**D. Reference points (10 runs).**  `clip_hidden`, `clip_grid` (CLIP ViT-B/16 image tower, pooled and 50 tokens),
`dinov2_hidden`, `resnet50_hidden`, `resnet50_outputs` (a 1,000-class convolutional classifier),
`pixels_in21k`, `pixels_scratch` (the image encoder trained with the bridge on the same captions, from the public
encoder and from fresh weights), and `nsfw_hidden`, `in1k_hidden`, `in1k_outputs` with a single linear layer as
projection (`--hidden 0`).

**E. Learning rate per arm (10 runs).**  `none`, `nsfw_hidden`, `in1k_hidden`, `in1k_outputs`, `in1k_text` at 3e-4
and at 3e-3.  For each arm the rate with the best validation CIDEr among 3e-4, 1e-3, 3e-3 is its tuned setting.

**F. Seeds (14 runs).**  Seeds 1 and 2 for `none`, `nsfw_hidden`, `nsfw_outputs`, `in21k_hidden`, `in1k_hidden`,
`in1k_outputs`, `in1k_text`.

**G. A stronger text interface (5 runs).**  `in1k_text_top20` (20 classes, four decimals); and with LoRA on the
language model (rank 16 on the attention query and value projections, its learning rate 1e-4): `none`,
`in1k_text`, `in1k_outputs`, `in1k_hidden`.

**H. Model size (24 runs).**  `none`, `nsfw_hidden`, `nsfw_outputs`, `in1k_hidden`, `in1k_outputs`, `in1k_text` on
Qwen3-0.6B with seeds 0, 1, 2 and on Qwen3-8B with seed 0.

**I. A second task (7 runs).**  Visual question answering on VQAv2 restricted to the same image split
(`--task vqa`): one question per training image per pass, two passes, answers scored with the standard accuracy
on a fixed sample of 10,000 test questions, bootstrap over images.  Arms: `none`, `nsfw_hidden`, `nsfw_outputs`,
`in1k_hidden`, `in1k_outputs`, `in1k_text`, `clip_hidden`.

**J. Depth (4 runs).**  The CLS token after blocks 6 and 9 of the expert and of the encoder it was fine-tuned from:
`nsfw_hidden_l6`, `nsfw_hidden_l9`, `in21k_hidden_l6`, `in21k_hidden_l9`.

## Predictions (CIDEr points unless stated)

8. **Width, one expert.**  For k = 10 and 100, `in1k_hidden_pca{k}` is at least 5 above `in1k_outputs_k{k}`; for
   every k, `in1k_outputs_k{k}` is within 8 of `in1k_hidden_rand{k}`.  All three rise with k.  `nsfw_hidden_pca2`
   is at least 5 above `nsfw_outputs`.
9. **Further experts.**  For each of the six, `hidden` is at least 20 above `outputs`.  For the experts with 2 or
   3 classes, `outputs` is less than 10 above `none`.  For each, `hidden_pca<k>` is at or above `outputs`.
   `outputs` is within 5 of `text` for each (with every class listed, the text carries the same numbers).
10. **Cost of narrow training.**  `in21k_hidden` is at or above `emotion_hidden` and `nsfw_hidden`;
    `dinov2_hidden` is at or above `leaf_hidden`.  The gap `in21k` minus `nsfw` is smaller at block 9 than at the
    last layer.
11. **Reference points.**  `clip_hidden` is at least 10 above `in21k_hidden`; `clip_grid` is above `clip_hidden`;
    `pixels_in21k` is above `in21k_hidden`; `pixels_scratch` is at least 20 below `nsfw_hidden`.  The linear
    projection is within 5 of the three-layer one for the two hidden arms and more than 5 below it for
    `in1k_outputs`.
12. **Learning rate.**  The order of the five arms at their tuned rates is the order at 1e-3.
13. **Seeds.**  The standard deviation over three seeds is below 2 for each of the seven arms.
14. **Text.**  `in1k_text_top20` is above `in1k_text` and at least 10 below `in1k_outputs`.  With LoRA,
    `in1k_outputs` stays above `in1k_text` (no size predicted) and `in1k_hidden` stays within 5 of `in1k_outputs`.
15. **Size.**  At 0.6B and at 8B: `nsfw_hidden` is at least 20 above `nsfw_outputs`; `in1k_outputs` is above
    `in1k_text`; `in1k_hidden` and `in1k_outputs` are within 5 of each other.
16. **Second task (accuracy points).**  `nsfw_outputs` is within 1 of `none`; `nsfw_hidden` is at least 3 above
    `none`; `in1k_outputs` is above `in1k_text`; `clip_hidden` is the highest.

A prediction that fails is reported as failed, in the paper's main text if it concerns questions 1 to 4.

## What would change the paper's claim

* If outputs and hidden summaries score the same at equal width (prediction 8's first part fails, the second
  holds), the claim is that the interface's width, not its being "latent", decides what the model gets.
* If the full 1,000 logits stay clearly below the hidden layer after tuning (gate prediction 3 fails and block E
  does not close it), the claim is that interfaces carrying the same information are not equally usable.
* If `in21k_hidden` is not above the narrow experts' hidden layers, narrow training costs nothing for description
  and the expert is, for this purpose, its encoder.

## Cost and order

About 114 runs, roughly 65 GPU-hours on L40S cards at about $3.2 per GPU-hour with job overheads: about $210.
Spent before this stage: about $20.  Order: A, C, B, D, F, E, H, G, I, J.  If the total spent reaches $400 the
remaining blocks are dropped and listed as not run.

## Addendum, 25 Dec 2026, about 13:10 UTC: block K (added after results; not part of the registration above)

**What was known when this was added.**  Blocks A and B were scored on the test split, with part of C and E:
`gender_hidden` 96.0, `in1k_hidden` 92.8, `in21k_hidden` 92.6, `in1k_outputs` 89.2, `emotion_hidden` 87.7,
`nsfw_hidden` 79.4, `nsfw_grid` 55.4, `in1k_text` 52.6, `none` 8.6.  A narrow expert on a BEiT encoder scored
above the general ViT encoder, so question 3 cannot be answered for four of the six experts without their own
parents: the registration compared only the two ViT experts and the DINOv2 one with theirs.

**K. Parents (4 runs).**  The pooled hidden state, read at the same place as in the expert, of the public
checkpoint each of the other four experts was fine-tuned from: `beit22k_hidden`
(microsoft/beit-base-patch16-224-pt22k-ft22k, parent of `gender`), `siglip2_hidden`
(google/siglip2-base-patch16-224, `aigen`), `convnext_hidden` (facebook/convnext-tiny-224, `cells`),
`resnet101_hidden` (microsoft/resnet-101, `defect`).  The parent of `aigen` is not named on its card; its
configuration is that of SigLIP 2 B/16 at 224 pixels.  Every expert-parent pair is checked on the weights
(`study/lineage.py`: distance between shared tensors relative to their norm); a pair whose weights are as far
apart as unrelated networks is reported as unverified and left out of the comparison.

17. **Prediction.**  Each of the four parents is at or above its expert (`beit22k_hidden` >= `gender_hidden`, and
    so on).  Together with prediction 10 this gives, for every expert, the share of its parent's score that
    narrow fine-tuning kept; no size is predicted.

Results from this block are marked in the paper as added after the first results were seen.

## Addendum, 25 Dec 2026, 13:20 UTC: block L (added after results; not part of the registration above)

**What was known.**  As for block K, plus the width block: for the 1,000-class expert, k of its logits scored within
3.3 points of k random directions of its hidden state at k = 2, 10 and 100, and the k leading principal components
scored 8 to 21 above the logits.  No `outputs` arm of the six further experts had been scored.

**L. Random directions for the narrow experts (7 runs).**  `<name>_hidden_rand<k>` with k = the number of classes,
for `nsfw` and the six experts of block C: k random directions of the hidden state, through the same projection.
It asks whether the one-expert finding (logits are worth about as much as random directions of the same width)
holds for narrow heads.

18. **Prediction.**  For each of the seven narrow experts, `outputs` is within 8 points of `hidden_rand<k>` (the
    tolerance of prediction 8).  No direction is predicted.

## Addendum, 25 Dec 2026, 13:27 UTC: a probe's predictions for arms not yet scored

Added after results, as an analysis; it starts no training run.  `study/probe.py` fits, for every arm that passes
a vector, a ridge regression from that vector to the presence of the 80 COCO object categories (20,000 training
images) and scores it by mean average precision on the test images.  On the 18 vector arms whose bridges had been
scored when this was written, a quadratic from probe score to CIDEr-D had a leave-one-out error of 3.5 points on
average and 10.5 at most (rank correlation 0.98).  `study/REGISTERED_probe_predictions.json`, committed with this
note, holds that curve and its predictions for the 27 vector arms that were stored but not yet scored (the
experts' `outputs`, reduced and four remaining `hidden` arms, and the reference encoders).  No result of those
arms had been pulled or read.  The four parents of block K and the depth arms get predictions when their features
exist, from the same frozen curve.

19. **Prediction.**  Over the arms in that file, the mean absolute error of the predicted CIDEr-D is below 6
    points and the rank correlation between predicted and measured scores is above 0.9.

## Addendum, 25 Dec 2026, 14:35 UTC: the DINOv2 parent read at the expert's place

Known when written: `leaf_hidden` 100.3 (the highest score so far); `dinov2_hidden` not yet scored.  The leaf
expert's head reads 1,536 numbers (the CLS token joined to the mean patch token), while the registered
`dinov2_hidden` arm passes the 768-number CLS token only, so prediction 10's comparison for this expert is not
like for like.  One arm is added, `dinov2cat_hidden`: the public DINOv2 checkpoint read where its classifier
reads it.  The registered comparison is still reported as registered; the share of the parent's score that the
leaf expert kept is computed against `dinov2cat_hidden`.  Its probe prediction is added to
`REGISTERED_probe_predictions.json` from the frozen curve before the run.

## Addendum, 25 Dec 2026, 19:07 UTC: blocks M and N, after an independent review of the paper

(The heading first said 19:15; the commit that added this note, 4aefbaf, is from 19:07 UTC, before any job of these
blocks was submitted.  Nothing else in the note was changed.)

**What was known.**  Every result above, and three independent referee reports on the nine-page paper.  Two of
their points can be tested with runs and are tested here.  (i) Each "k logits against k random directions"
comparison rests on one random choice of classes and one of directions, and the four experts with two or three
classes sit at the score of no input, so only the 1,000-class expert at k = 10 and 100 and the experts with six
to eight classes say anything.  (ii) The text arms train 20,480 parameters (8 soft tokens) and the vector arms
about 23 million, so "text gave nothing for narrow experts" may be the frozen reader and not the text; adapters
on the language model were run for the 1,000-class expert only.

**M. Other random choices (14 runs).**  `<arm>_d1` and `<arm>_d2`: the same arm with a second and a third random
choice (`study/arms.py`, `DRAWN`), for `in1k_outputs_k10`, `in1k_hidden_rand10`, `in1k_outputs_k100`,
`in1k_hidden_rand100`, `cells_hidden_rand6`, `emotion_hidden_rand7`, `leaf_hidden_rand8`.  Qwen3-4B, seed 0,
everything else as in block B.  With the registered choice that makes three draws per cell.

**N. Narrow experts with a trained reader (6 runs).**  `cells_text`, `emotion_text`, `leaf_text`, `cells_outputs`,
`emotion_outputs`, `leaf_outputs` with rank-16 adapters on the language model, the settings of block G
(`--lora 16 --accum 4`).  The comparison arm with no input exists (`none` with adapters, 5.1).

20. **Prediction (block M).**
    (a) At k = 10 and at k = 100, the mean over three draws of `in1k_outputs_k<k>` is within 5 points of the mean
    over three draws of `in1k_hidden_rand<k>`.
    (b) For each of `cells`, `emotion`, `leaf`, `outputs` is within 5 points of the mean over three draws of
    `hidden_rand<k>`.
    (c) The standard deviation over the three draws is at most 5 points in each of the seven cells.
    (d) The frozen probe curve's predictions for the 14 new arms, added to
    `REGISTERED_probe_predictions.json` in the commit that holds this note, have a mean absolute error below 6.
    If (a) or (b) fails the paper says that a head's directions differ from random ones by that much; if (c)
    fails it says single draws cannot carry the comparison.

21. **Prediction (block N).**
    (a) With adapters, `text` is at least 5 points above `none` with adapters for each of the three experts: a
    trained reader does read the numbers.
    (b) With adapters, `text` is still below `outputs` for each of the three.
    If (a) holds, the paper's statement that text passed names and not numbers is rewritten as a statement about
    a frozen reader.  If (a) fails, it stands with the reader's capacity controlled.  We hold (a) at about 60%.

**Cost.**  About $48 on single-GPU machines (ml.g6e.xlarge at $2.61 per hour, ml.g6e.2xlarge at $2.80), which
brings the total to about $382.  The stop rule above is unchanged: nothing is started that would take the total
past $400, and block N is started first.

Results from both blocks are marked in the paper as added after the first results and after review.


## Addendum, 26 Dec 2026, 00:25 UTC: block O, tasks in an expert's own domain, after a second review

**What was known.**  Every result above, and three further independent referee reports on the revised paper.
All three name the same gap: no task in the study needs what a narrow expert was trained for, so "the parent is
the better source" and "nothing the fine-tune added helps" are measured only where the expert's knowledge could
hardly help.  This block measures three experts on a task of their own domain.

Also known, and computed before this note was written: for each data set below, a linear read-out of the label
from each vector interface (ridge regression to one-hot labels; `python -m study.domain --probe`).  No bridge of
this block has been trained.  The read-outs are in `study/REGISTERED_own_predictions.json`, committed with this
note.  Exploratory read-outs on parts of these data sets, and on one further set of faces that is not used
because its copy on the hub states no licence, were looked at first and are what the thresholds below were set
from; the thresholds are therefore not blind to the read-out, only to the bridge.

**Data.**  Three public labelled image sets with open licences, pinned in `study/__init__.py`.
`leaf`: 5,932 photographs of rice leaves with four diseases (CC BY 4.0); one of the four, tungro, is not a class
of the expert.  `emotion`: 20,214 cropped grey-scale faces with four of the expert's seven classes (MIT); its
source is not stated and it may overlap with the expert's training data.  `aigen`: 13,999 images, generated or
photographed (MIT); 76% of the test images are photographs.  A split fixed by the name of the set: 20% test, 10%
validation, 70% training.  The task is a fixed question ("Which disease does this rice leaf show?", "Which
emotion does this face show?", "Is this image real or generated?") with the label as the answer; the score is the
share of test images whose greedy answer equals the label after the normalisation of the second task.

**O. Runs.**  Qwen3-4B, 500 steps of batch 64 for every arm (`--task domain --steps 500`), everything else as in
block B.  Per domain, with E the expert and P the checkpoint it was fine-tuned from, read where the expert's head
reads: `none`, `E_shuffled`, `E_outputs`, `E_hidden`, `E_hidden_rand<k>` (k the number of classes of the head),
`P_hidden`, `clip_hidden`, `E_text`, at seed 0 (24 runs); seeds 1 and 2 for `E_outputs`, `E_hidden` and `P_hidden`
(18 runs); and with adapters on the language model (`--lora 16 --accum 4`) `none`, `E_text` and `E_outputs` at
seed 0 (9 runs).  Features were extracted on a laptop GPU with `python -m study.domain`.

22. **Prediction (block O).**  Accuracy in points, seed 0, intervals by paired bootstrap over test images.
    (a) Faces: `emotion_outputs` is at least 10 points above `in21k_hidden`.  Where the data are like the
    expert's own, seven logits pass more than the 768 values of its parent (read-out: 92.2 against 74.6).
    (b) Rice leaves: `dinov2cat_hidden` is at least 5 points above `leaf_outputs` (read-out: 100.0 against 82.8).
    Generated images: `siglip2_hidden` is above `aigen_outputs` with the interval above zero (read-out: 99.5
    against 96.9).  In its own domain but on other data, the head passes less than the parent's hidden state.
    (c) In each of the three domains `E_outputs` is at least 2 points above `E_hidden_rand<k>`: for its own domain
    the head's directions are better than random ones (read-outs: 82.8 and 77.7; 92.2 and 85.7; 96.9 and 93.6).
    (d) With the frozen language model, `E_text` is at least 20 points above `none` for leaves and faces and at
    least 10 for generated images: a frozen reader does use the sentence when the answer is close to a class
    name in it.  We hold this at about one half; on captioning the frozen reader used nothing.
    (e) With adapters, `E_text` is within 5 points of `E_outputs` in each domain.
    (f) Over the 15 vector arms, the bridge's accuracy is within 5 points of the read-out on average (mean
    absolute error below 5), and the rank correlation between the two is above 0.8.
    If (a) and (b) hold, the paper's practical statement becomes conditional: the parent, or a general encoder,
    is the better source unless the data are like the expert's own.  If (a) fails, the paper says the parent's
    hidden state is enough even there.  If (f) fails, the paper says the probe's link to the bridge does not
    carry over to these tasks.

**Cost.**  At most $20 on ml.g6e.xlarge ($2.61 per hour) and ml.g6e.2xlarge ($2.80), which keeps the total below
the stop rule of $400.  The seed-0 runs with the frozen model start first; the other seeds and the adapter runs
are started only if the measured time per run keeps the block within that amount.


## Addendum, 26 Dec 2026, 02:30 UTC: block P, the sentence's numbers as a vector, after a third review

(The heading says 02:30; the commit that added this note, 3a594e5, is from 02:20 UTC, before any job of this block
was submitted.  Nothing else in the note was changed.)

**What was known.**  Every result above, and three further independent referee reports on the paper with block O.
All three name the same gap in the comparison of text with a vector: the sentence holds each class's probability
rounded to two decimals, the vector holds the logits, and the vector arm trains a projection that the text arm
does not, so the 7 to 8 points that text costs with a trained reader (block N) and the 15 to 16 points it costs on
two of the own-domain tasks (block O) are not shown to be a cost of the form.

This block adds one arm per expert, `E_shown` (`study/arms.py`): the numbers the sentence of `E_text` shows, every
class's probability rounded to two decimals and formatted by the same code, as a vector through the same
projection as `E_outputs`.  It holds what the sentence holds and has the form, and the trained parameters, of the
vector arm.

Also known, computed before this note and committed with it in `study/REGISTERED_shown_predictions.json`: the
object probe of the new arms on COCO with the CIDEr-D the frozen curve gives for them (14.4, 11.9 and 12.8 for
cells, emotion and leaf), and on the three own-domain sets a ridge read-out and a small MLP read-out of the label
from the rounded values (MLP: 80.4, 91.6 and 81.4% for leaves, faces and generated images, where the frozen text
arms of block O scored 79.8, 91.7 and 81.8).  The thresholds below were set with these read-outs in view; they are
blind to the bridges only.

**P. Runs (6).**  Captioning with adapters on the language model, the settings of block N (`--lora 16 --accum 4`,
Qwen3-4B, seed 0, two passes): `cells_shown`, `emotion_shown`, `leaf_shown`.  The own-domain tasks with the frozen
model, the settings of block O (`--task domain --steps 500`, seed 0): `leaf_shown`, `emotion_shown`, `aigen_shown`.

23. **Prediction (block P).**  Seed 0; captioning in CIDEr-D points, own-domain tasks in points of accuracy.
    (a) Captioning, with adapters: `E_shown` is at least 3 points below `E_outputs` for each of the three experts.
    Rounding costs a vector too.
    (b) Captioning, with adapters: `E_shown` is within 4 points of `E_text` for each of the three.  With the same
    numbers and a trained reader, the form makes little difference.  We hold this at about one half.
    (c) The frozen probe curve's predictions for the three captioning arms have a mean absolute error below 6
    (the curve was calibrated on runs with a frozen model; with adapters `E_outputs` moved by at most 1.0).
    (d) Own-domain tasks: `E_shown` is within 3 points of `E_text` (frozen) in each of the three domains.
    (e) Own-domain tasks: `E_shown` is at least 10 points below `E_outputs` for leaves and for generated images,
    and within 3 points of it for faces.
    If (a) and (b) hold, the paper says that what text cost with a trained reader was the rounding of the
    sentence and not its form.  If `E_shown` is more than 4 points above `E_text`, the paper says a vector passes
    the same numbers better than a sentence, with the projection's parameters not separated from the form.  If
    it is more than 4 points below, the paper says the sentence is the better carrier of these numbers.

**Cost.**  At most $10: three captioning runs of about 45 minutes on ml.g6e.xlarge ($2.61 per hour) and three
own-domain runs of about 12 minutes on ml.g6e.2xlarge ($2.80 per hour).  The total stays below the stop rule of
$400; the own-domain runs start only if the captioning runs leave room for them under that rule, and no run is
repeated if repeating it would pass it.

Results from this block are marked in the paper as added after a third review.

## Addendum, 26 Dec 2026, 04:55 UTC: block Q, a sentence that prints logits, after a fourth review

**What was known.**  Every result above, and three further independent referee reports on the paper with block P.
All three say the same of block P: its arm passes probabilities rounded to two decimals, so what it measures
against the logits is the softmax and the rounding together, and no arm separates them.

Also known, computed before this note and committed with it (`results/study/bridge-readout-*/readout/`, three CPU
jobs, `study.domain.softmax_readout`, no language model): a small MLP reads the label of the three own-domain sets
from the expert's logits, from the centred logits (all the softmax keeps), from the probabilities at full
precision, and from the probabilities rounded to four and to two decimals.  Test accuracy, mean of five
initialisations, for leaves, faces and generated images:

| read from | leaves | faces | generated |
| --- | --- | --- | --- |
| logits | 98.7 | 92.3 | 97.0 |
| centred logits | 98.5 | 92.3 | 96.5 |
| probabilities, full precision | 80.6 | 92.1 | 81.0 |
| probabilities, four decimals | 80.7 | 92.2 | 81.0 |
| probabilities, two decimals (the sentence) | 79.6 | 92.2 | 80.5 |

The read-out puts the loss at the softmax and not at the rounding: the centred logits read as well as the logits,
their softmax reads 16 to 18 points worse on leaves and generated images although it is the same information
before rounding, and rounding it takes at most one point more.  The frozen bridges of blocks O and P scored 98.4,
92.4 and 97.0 with `E_outputs`, 79.8, 91.7 and 81.8 with `E_text`, and 77.9, 91.7 and 80.2 with `E_shown`.

This block adds one arm per own-domain expert, `E_text_logits` (`study/arms.py`): the sentence of `E_text` with
each class's logit, to two decimals, in place of its probability ("An image classifier reports logits: ...").
Same classes, same order, same reader, the same 20,480 trained parameters as `E_text`; no projection.

**Q. Runs (3).**  The own-domain tasks with the frozen model, the settings of block O (`--task domain --steps
500`, Qwen3-4B, seed 0), all three with `--accum 2` as `leaf_text` had (the same gradient): `leaf_text_logits`,
`emotion_text_logits`, `aigen_text_logits`.

24. **Prediction (block Q).**  Seed 0, points of accuracy, frozen language model.
    (a) `E_text_logits` is at least 10 points above `E_text` for leaves and for generated images.  The sentence's
    loss was in the probabilities it printed.  We hold this at about two in three.
    (b) `E_text_logits` is within 3 points of `E_outputs` for leaves and for generated images.  We hold this
    below one half: the frozen reader must compute the label from eight signed numbers in its prompt, and for
    leaves the label is not linear in them (ridge reads 82.8 from the logits where the MLP reads 98.7).
    (c) For faces `E_text_logits` is within 3 points of `E_text`.
    If (a) and (b) hold, the paper says that on the expert's own task a sentence carries what the vector carries
    once it prints logits, and that the cost of text there was the convention of printing probabilities.  If (a)
    holds and (b) fails, it says part of the cost was the numbers and part remains with the form or the frozen
    reader.  If (a) fails, it says a frozen reader does not read from printed logits what a read-out reads from
    them, and the read-out above stands alone as the evidence about the softmax.

**Cost.**  At most $3: three own-domain runs of about 16 minutes on ml.g6e.xlarge ($2.61 per hour), each stopped
by the service after 0.38 hours at the latest.  The six read-out jobs before this note cost $0.20 on
ml.m5.2xlarge ($0.46 per hour; three failed on an import and were run again).  The total stays below the stop
rule of $400; no run is repeated if repeating it would pass it.

Results from this block are marked in the paper as added after a fourth review.

(Added after the runs, 26 Dec 2026: an earlier version of the read-out had also been run on a laptop before this note,
with three initialisations, and was not mentioned above.  It took one softmax over all images of a split instead of
one per image, so its probabilities and log-probabilities were wrong and shifted between training and test images;
its lines for logits and rounded values, which do not use that step, agree with the table within 1 point except four
decimals on leaves (79.4 against 80.7).  Nothing else in the note was changed.)
