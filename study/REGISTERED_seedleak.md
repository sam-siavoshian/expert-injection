# Registered before the run: do published LoRA adapters show their training words once the default-seed start is removed?

26 Dec 2026.  A new question, separate from the bridge study; it has its own spending limit of $30.

**Already seen, not predictions.**  In 176 public adapters for eight popular base-model listings (first-layer q_proj
lora_A only, authors hashed, identities not kept), 127 share their starting noise with an adapter by a different
author (|cosine| above 0.3, chance about 0.004); one group spans 28 authors and 3 base models.  The sample favours one
training tool and is not a rate for the whole hub.  That seeds can be recovered from untouched rows of full models was
shown by others (checkpoint forensics, November 2026); DAGER (2024) recovers tokens from gradients with the same span
argument.  No word of any stranger's adapter is scored here or will be.

**Design.**  Qwen3-4B, LoRA rank 16, alpha 16, AdamW 2e-4, weight decay 0.01, 5 warm-up steps, batch 8, seed 3407.
Three public text sets, 60 and 600 steps: six adapters.  In each, 40 words are inserted once, 40 four times and 40
sixteen times at random places; 120 words drawn the same way are held out.  All are absent from the text.  Score: how
strongly the first layer's lora_A change (q, k, v) points at the word's input vector, with Adam's column scaling undone
and the vocabulary's covariance whitened (`token_scores`, default options).  Measure: AUC of planted against held-out
words; 0.5 is chance.  With 40 against 120 words its standard error is about 0.05.

**Predictions**, on the mean over the three text sets.
1. 60 steps, start removed: AUC at least 0.80 for words seen 16 times.
2. 60 steps: removing the start raises that AUC by at least 0.10 over the published matrix scored as it is.  If this
   fails, the shared seed does not matter for the leak, and the paper idea in its present form is dead.
3. Estimating the start by averaging two other adapters with the same seed and other data does within 0.05 as well as
   the true start.  The attacker needs no knowledge of the seed.
4. 600 steps, start removed: AUC at least 0.65 for words seen 16 times (the same words in ten times more text).
5. Words seen once, 60 steps, start removed: AUC at least 0.60.  Held at about one half.
Controls that must sit within 0.10 of 0.5: the start alone.  Comparison reported whatever it shows: the black-box lift,
how much likelier the tuned model makes each word on unrelated text.  If that is as good, weights add nothing over queries.
