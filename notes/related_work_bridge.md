# Prior art for the GPU study's controls (25 Dec 2026)

A search agent ran about 38 web searches and opened the arXiv or ar5iv page of every paper below unless marked.
No OpenReview or Semantic Scholar pass was made, so this is not exhaustive.  Reopen each page before citing it in
the paper.  The study it was checked against: `study/REGISTERED_gate.md`.

## 1. Hidden features against output logits through the same trained connector

Not found for a frozen language model (about 8 queries).  Closest:

- Wu, Shen, Liu, Dick, van den Hengel, "What value do explicit high level concepts have in vision to language
  problems?", CVPR 2016, arXiv:1506.01144 (full text read).  A trained LSTM is fed either the CNN's last hidden
  layer (fc7, 4,096 numbers) or a 256-way attribute-probability vector.  The outputs win: COCO CIDEr 0.94
  (attributes) against 0.56 (fc7) and 0.73 (fine-tuned CNN).  Differs: the decoder is trained, there is no language
  model, the 256-way head was built for captioning, there is no text arm.  **The direction is the opposite of what
  a two-logit head will show, and it must be cited.**
- Pham et al., CIPHER, ICLR 2024, arXiv:2310.06272 (abstract).  Passes the expected embedding under a language
  model's output distribution in place of sampled text.  Between language models, no training, no hidden-state arm.
- LiMBeR (arXiv:2209.15162), DeViL (arXiv:2309.01617), HeLM (arXiv:2307.09018): hidden features only.

## 2. Latent against text with the text side trained too

Partly found; not with a frozen language model and a soft prefix (about 6 queries).

- LLAMIA, EMNLP 2026, arXiv:2609.00474 (full text).  The text arm's language model is trained: same base model,
  data, rewards and recipe, compute matched (21.4 against 22.6 GPU-hours at 14B); the latent arm also gets a first
  alignment stage on 5M pairs.  No soft prompt on the text arm.  No arm sends the policy or value outputs through
  the projector.  Has shuffled-token and alternative-encoder controls.  Calls verbalisation "a lossy bottleneck"
  and does not measure output against hidden information.
- Belyaeva et al., HeLM, arXiv:2307.09018, 2023 (full text).  Frozen language model; a text-only soft-prompt arm
  against encoder soft tokens (diabetes AUC 0.68 against 0.77).  Differs: raw tabular data, not an expert's
  outputs; 1,000 against 10,000 examples; binary prediction.
- Azevedo, Loures, "Can LLMs Use Relational Transformer Embeddings?", ICML 2026 workshop, arXiv:2609.00457
  (abstract).  Frozen relational encoder into a LoRA-trained language model; the hybrid does not consistently beat
  the expert alone.
- Jiao et al., arXiv:2401.17981 (abstract).  Detector outputs as text with the multimodal model fine-tuned; no
  latent arm stated.
- Unverified (page blocked): preprints.org 202611.1279, text against latent at matched bits in small frozen models.

## 3. Does the value of hidden access scale with the width of the output head?

Not found as a stated result for probes or bridges (about 8 queries).  The ingredients are old:

- Müller, Kornblith, Hinton, "Subclass Distillation", arXiv:2002.03936 (abstract): distillation works best with
  many classes; with few, outputs expose little.  The nearest statement of the width idea.
- Dosovitskiy, Brox, CVPR 2016, arXiv:1506.02753 (abstract): colours and rough contours can be reconstructed from
  the class probabilities of a 1,000-way network.  Teterwak et al., ICML 2021, arXiv:2103.07470 (abstract): images
  reconstructed from ImageNet logits.
- Finlayson, Ren, Swayamdipta, arXiv:2403.09539; Carlini et al., arXiv:2403.06634 (abstracts): outputs lie in a
  subspace of hidden size; the projection layer can be recovered from logits.
- Kornblith et al., NeurIPS 2021, arXiv:2010.16402 (abstract): more class separation in the penultimate layer,
  worse transfer.
- Mukhoti et al., TMLR, arXiv:2308.13320 ("concept forgetting") against Mai et al., NeurIPS 2024, arXiv:2409.16223
  (features preserved, the damage is in logit scale): they disagree on what fine-tuning destroys.
- Fedzechkina et al., arXiv:2604.09885 (abstract): a vision-language model's top-k logits can leak about as much
  as residual-stream projections.
- Li, Ma, Wang, arXiv:2610.27455 (abstract): hidden states add 0.004 to 0.039 AUROC over strong output-side
  signals in language-model error detection.

## 4. An encoder fine-tuned for a narrow task as the image encoder of a captioning model

Not found as a before-and-after comparison (about 5 queries).  Nearest:

- DeViL, GCPR 2023 (full text): frozen ImageNet ResNet-50 into frozen OPT-125M, CC3M CIDEr 65.73 against 86.29 for
  CLIP ViT.  Different backbones.
- Prismatic VLMs, ICML 2024, arXiv:2402.07865 (full text): includes an ImageNet-21k to 1k classification ViT;
  CLIP and SigLIP are much better; the language model is trained.
- Robust-LLaVA, arXiv:2502.01576 (full text): an adversarially trained ImageNet classifier ViT-G as the LLaVA
  encoder, COCO CIDEr 110.40 against 126.49 for CLIP; the language model is trained.

## 5. Verdict of the search

1. Closest single paper to the whole design: LLAMIA.
2. It lacks a frozen language model, a soft-prefix text arm, an outputs-through-the-projector arm and any analysis
   by head width.
3. Appears unpublished: the hidden arm against the outputs arm through one projector into a frozen language model,
   and the before-and-after cost of a narrow fine-tune for captioning.
4. Weak novelty: the 1,000-logit half is linear algebra (a full-rank head) plus the 2016 to 2021 inversion results;
   "few classes expose little" is Subclass Distillation.  A reviewer can call the width claim expected.
5. Counter-evidence to cite: Wu et al. 2016 (outputs beat hidden features with a wide head built for the task) and
   HeLM (a trained text arm exists, unmatched).
