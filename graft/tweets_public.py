"""A public text classifier as an expert: cardiffnlp/twitter-roberta-base-sentiment-latest (RoBERTa-base, three sentiment classes).

The network is rebuilt so that its parts are named sub-modules the library can read and write:
    mid6, mid9 : mean over tokens of the states after encoder layers 6 and 9
    feat       : a = tanh(dense(state of the first token)), the 768 numbers that feed the final linear layer
    head       : the final nn.Linear(768, 3); logits = W a + b, rank 3, so the kernel of W has dimension 765
Input: a LongTensor of token ids (batch, length), padded with the tokenizer's pad id.
"""
from __future__ import annotations
import torch, torch.nn as nn

NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"
LABELS = ["negative", "neutral", "positive"]


class TweetSentiment(nn.Module):
    batch_size = 128                         # inputs per forward pass when the library collects activations
    def __init__(self, name: str = NAME):
        super().__init__()
        from transformers import AutoModelForSequenceClassification
        m = AutoModelForSequenceClassification.from_pretrained(name)
        self.roberta = m.roberta; self.dense = m.classifier.dense; self.head = m.classifier.out_proj
        self.mid6 = nn.Identity(); self.mid9 = nn.Identity(); self.feat = nn.Identity()
        self.pad = m.config.pad_token_id
        for p in self.parameters(): p.requires_grad_(False)
        self.eval()

    def forward(self, ids):
        mask = (ids != self.pad)
        hs = self.roberta(input_ids=ids, attention_mask=mask.long(), output_hidden_states=True).hidden_states
        w = mask.unsqueeze(-1).to(hs[0].dtype); mean = lambda h: (h * w).sum(1) / w.sum(1)
        self.mid6(mean(hs[6])); self.mid9(mean(hs[9]))
        return self.head(self.feat(torch.tanh(self.dense(hs[-1][:, 0]))))


def tokenizer(name: str = NAME):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name)


def encode(tok, texts, length: int = 64):
    """Token ids for a list of tweets, with user names and links replaced as in the model's training."""
    def clean(t): return " ".join("@user" if w.startswith("@") and len(w) > 1 else "http" if w.startswith("http") else w for w in t.split(" "))
    return tok([clean(t) for t in texts], padding="max_length", truncation=True, max_length=length, return_tensors="pt").input_ids
