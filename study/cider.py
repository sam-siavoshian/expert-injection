"""CIDEr-D (Vedantam et al., 2015) with the parameters of the COCO caption toolkit: n-grams up to 4, sigma 6,
inverse document frequencies from the references of the images being scored.

A plain re-implementation of the toolkit's scorer that keeps per-image scores, so paired tests are possible.
``tests/test_study.py`` checks it against the toolkit's own scorer.
"""
from __future__ import annotations

import math
import re
import shutil
from collections import Counter

N_MAX = 4
SIGMA = 6.0
_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def simple_tokens(text: str) -> list[str]:
    """Lower-case words and numbers; punctuation dropped.  Used when the toolkit's Java tokenizer is unavailable."""
    return _WORD.findall(text.lower())


def ptb_tokens(captions: dict[str, list[str]]) -> dict[str, list[list[str]]]:
    """The COCO toolkit's tokenizer (Stanford PTB tokenizer, lower-cased, punctuation removed).  Needs Java."""
    if shutil.which("java") is None:
        raise RuntimeError("the PTB tokenizer needs Java; pass --tokenizer simple to use the regular-expression tokenizer")
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

    out = PTBTokenizer().tokenize({k: [{"caption": c} for c in v] for k, v in captions.items()})
    return {k: [c.split() for c in v] for k, v in out.items()}


def ngram_counts(words: list[str]) -> Counter:
    return Counter(tuple(words[i:i + k]) for k in range(1, N_MAX + 1) for i in range(len(words) - k + 1))


class CiderD:
    """Scores candidate captions against the references of a fixed set of images."""

    def __init__(self, references: dict[str, list[list[str]]]):
        if not references:
            raise ValueError("no references")
        self.refs = {k: [ngram_counts(r) for r in v] for k, v in references.items()}
        self.df: Counter = Counter()
        for counts in self.refs.values():
            self.df.update({g for c in counts for g in c})
        self.log_n = math.log(len(self.refs))
        self.ref_vecs = {k: [self._vec(c) for c in v] for k, v in self.refs.items()}

    def _vec(self, counts: Counter):
        """tf-idf weights per n-gram order, their norms, and the toolkit's length (it counts bigrams)."""
        vec = [dict() for _ in range(N_MAX)]
        length = 0
        for gram, tf in counts.items():
            idf = self.log_n - math.log(max(1.0, self.df.get(gram, 0)))
            vec[len(gram) - 1][gram] = tf * idf
            if len(gram) == 2:
                length += tf
        norms = [math.sqrt(sum(w * w for w in v.values())) for v in vec]
        return vec, norms, length

    def score(self, key: str, candidate: list[str]) -> float:
        """CIDEr-D of one candidate for image ``key`` (the toolkit's value: 10 times the mean over n-gram orders)."""
        vec, norms, length = self._vec(ngram_counts(candidate))
        total = 0.0
        for ref_vec, ref_norms, ref_length in self.ref_vecs[key]:
            penalty = math.exp(-((length - ref_length) ** 2) / (2 * SIGMA ** 2))
            for n in range(N_MAX):
                dot = sum(min(w, ref_vec[n].get(g, 0.0)) * ref_vec[n].get(g, 0.0) for g, w in vec[n].items())
                if norms[n] and ref_norms[n]:
                    dot /= norms[n] * ref_norms[n]
                total += dot * penalty
        return 10.0 * total / N_MAX / len(self.ref_vecs[key])

    def scores(self, candidates: dict[str, list[str]]) -> dict[str, float]:
        if set(candidates) != set(self.refs):
            raise ValueError("candidates and references cover different images")
        return {k: self.score(k, c) for k, c in candidates.items()}
