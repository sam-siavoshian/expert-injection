Registered before any probe was fitted (written after model selection, before feature extraction).

Models: out/selection.json (12 DistilBERT fine-tunes, 3 per label-count stratum, download-rank order, rules in select_models.py).
Properties (probe pools drawn ONLY from validation/test splits, never train splits): TweetEval emotion (4), irony (2),
offensive (2), AG News topic (4), surface control = word-count tertile of the emotion-pool texts (3). 1100 items per pool; 600 train / 500 test.
Readers: logits (LR, MLP; best on inner validation), hidden (taps: head-feeding layer = pre_classifier+ReLU, last-block CLS,
last-block mean; tap and C chosen on inner validation 450/150), base distilbert-base-uncased (taps: last-block CLS, mean; same rule),
frozen Qwen2.5-1.5B (taps chosen the same way), frozen all-MiniLM-L6-v2, TF-IDF LR, random-init DistilBERT.
Primary split = resample 0; 5 resamples of the 600/500 partition for stability.
Expert-specific surplus pair: hidden beats logits AND base AND Qwen AND TF-IDF each by > 2 paired SE on the 500 test items.
Continue rule (from proposal): (i) per-model retention (hidden - base, mean over the 4 real properties) has between-model SD >= 5 points
AND |Spearman| >= 0.6 with log(label count) or relative weight drift; or (ii) >= 15% of model x property pairs show hidden above
logits, base and the language model by > 2 SE.
A-priori "adjacent" (training-task sibling) pairs, reported as a separate stratum:
 Hemg/EMOTION-AI-distilbert x emotion; tabularisai/robust-sentiment-analysis x emotion;
 Vrandan/Comment-Moderation x offensive; eliasalbouzidi/distilbert-nsfw-text-classifier x offensive;
 Xtiphyn/News-classification x agnews; WealthFromAI/empire-content-distilbert x agnews (topic classifier).
