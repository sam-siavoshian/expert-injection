"""Trivial floors for the two conditional behaviours on the tweet classifier.

"Moderate" asks for the label negative on offensive tweets and the expert's own label elsewhere; "sarcasm" asks for the
reversed polarity on ironic tweets and the own label elsewhere. Experiments 45 and 53 score a method by the mean of two
rates: changed where a change is asked, and kept where it is not. A reviewer of the paper pointed out that a rule which
ignores the property altogether ("always negative", "always reverse") scores far above one half on that mean, because a
tweet whose own label already equals the changed label counts as kept. This script computes both property-blind rules
(leave every label alone; apply the change to every tweet) on both metrics, and their expected score on the draw of the
system experiments (46 and 55), in which three of every five tweets require a change.

    python experiments/62_behaviour_trivial_rules.py     ->  results/tweets_trivial_rules.json
"""
import os, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); Z = np.load(os.path.join(ROOT, "data", "tweets.npz")); NEG, NEU, POS = 0, 1, 2; FLIP = np.array([POS, NEU, NEG]); res = {}
for name, task in (("moderate", "offensive"), ("sarcasm", "irony")):
    z, y = Z[f"{task}_test_z"], Z[f"{task}_test_y"]; own = z.argmax(1); want = np.where(y == 1, NEG, own) if task == "offensive" else np.where(y == 1, FLIP[own], own); ch = want != own
    res[name] = dict(n=int(len(y)), n_change=int(ch.sum()))
    for rule, pred in (("unchanged", own), ("always_apply", np.full_like(own, NEG) if task == "offensive" else FLIP[own])):
        changed, kept = float((pred[ch] == want[ch]).mean()), float((pred[~ch] == own[~ch]).mean())
        res[name][rule] = dict(right=float((pred == want).mean()), changed_where_asked=changed, kept_where_not_asked=kept, balanced=0.5 * (changed + kept), expected_on_system_draw=0.6 * changed + 0.4 * kept)
    print(name, json.dumps(res[name]))
json.dump(res, open(os.path.join(ROOT, "results", "tweets_trivial_rules.json"), "w"), indent=1)
