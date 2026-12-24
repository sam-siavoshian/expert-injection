"""Frozen LLM, split at one layer so a bridge can sit between its lower and upper halves.

lower(text)  -> residual stream entering layer L   (no gradient needed, cacheable)
upper(h)     -> next-token logits                   (gradient flows to h only)

The split uses the model's own code path: `upper` is the same model object with
its layer list temporarily replaced by layers[L:], fed through `inputs_embeds`.
Positions are rotary (relative), so left padding does not change the result.
"""
from __future__ import annotations

import contextlib
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM


class SplitLLM:
    def __init__(self, name: str, layer: int | None = None, frac: float = 0.5, dtype=torch.float32):
        """dtype=torch.bfloat16 halves the memory and, on CPUs with AVX512-BF16 or AMX, is about three
        times faster; the bridge itself always works in float32."""
        self.name = name
        self.dtype = dtype
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.n_layers = self.model.config.num_hidden_layers
        self.d = self.model.config.hidden_size
        self.layer = layer if layer is not None else int(round(self.n_layers * frac))
        self._all_layers = self.model.model.layers

    def format(self, user_text: str) -> str:
        """ChatML user turn followed by the assistant header.  No system prompt: it would
        only add identical tokens to every sequence."""
        return f"<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n"

    @torch.no_grad()
    def lower(self, user_text: str, raw: bool = False) -> torch.Tensor:
        """Residual stream entering layer L for one prompt.  Shape (T, d)."""
        s = user_text if raw else self.format(user_text)
        ids = self.tok(s, return_tensors="pt", add_special_tokens=False).input_ids
        out = self.model(input_ids=ids, output_hidden_states=True)
        return out.hidden_states[self.layer][0].float().clone()

    @contextlib.contextmanager
    def _upper_only(self):
        self.model.model.layers = nn.ModuleList(list(self._all_layers)[self.layer:])
        try:
            yield
        finally:
            self.model.model.layers = self._all_layers

    def upper(self, h: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        """h: (B,T,d) residual stream entering layer L.  Returns logits (B,T,V)."""
        with self._upper_only():
            out = self.model(inputs_embeds=h.to(self.dtype), attention_mask=attn_mask)
        return out.logits.float()

    def upper_last(self, h: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        """Next-token logits at the last position only.  (B,V)"""
        with self._upper_only():
            out = self.model.model(inputs_embeds=h.to(self.dtype), attention_mask=attn_mask)
        return self.model.lm_head(out.last_hidden_state[:, -1]).float()

    def upper_cached(self, h_last: torch.Tensor, K: torch.Tensor, attn_mask: torch.Tensor,
                     pos: torch.Tensor) -> torch.Tensor:
        """Next-token logits when only the LAST position's residual state was changed.

        Every earlier position is exactly the base model's, so its upper-layer keys/values
        are the base model's and can be cached once per prompt.
        h_last (B,d); K (B, n_upper, 2, kv_heads, T-1, head_dim) left-padded;
        attn_mask (B,T); pos (B,1) position index of the last token.  Returns (B,V)."""
        from transformers import DynamicCache
        n_up = K.shape[1]; K = K.to(self.dtype); h_last = h_last.to(self.dtype)
        dummy = (K[:, 0, 0], K[:, 0, 1])   # layers below L are never run
        cache = DynamicCache([dummy] * self.layer + [(K[:, l, 0], K[:, l, 1]) for l in range(n_up)])
        with self._upper_only():
            out = self.model.model(inputs_embeds=h_last[:, None], attention_mask=attn_mask, cache=cache,
                                   position_ids=pos, use_cache=True)
        return self.model.lm_head(out.last_hidden_state[:, -1]).float()

    @torch.no_grad()
    def full_logits(self, user_text: str, raw: bool = False) -> torch.Tensor:
        s = user_text if raw else self.format(user_text)
        ids = self.tok(s, return_tensors="pt", add_special_tokens=False).input_ids
        return self.model(input_ids=ids).logits[0].float()

    def first_token(self, word: str) -> int:
        ids = self.tok(word, add_special_tokens=False).input_ids
        return ids[0]


def pad_left(hs: list[torch.Tensor]):
    """Left-pad a list of (T_i, d) tensors.  Returns (B,T,d), mask (B,T)."""
    T = max(h.shape[0] for h in hs)
    d = hs[0].shape[1]
    out = torch.zeros(len(hs), T, d)
    mask = torch.zeros(len(hs), T, dtype=torch.long)
    for i, h in enumerate(hs):
        out[i, T - h.shape[0]:] = h
        mask[i, T - h.shape[0]:] = 1
    return out, mask
