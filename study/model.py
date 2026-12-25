"""The bridge: a small trained conditioner in front of a frozen language model.

Every arm of the study puts ``m`` soft tokens at the start of the user turn.  The tokens are a free learned prefix
plus, in arms that read the expert through the bridge, a projection of what the expert exposes.  The projection's
last layer starts at zero, so every arm starts as the same function (the prefix alone) and arms differ only in what
the projection is given.  The language model's weights never change.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import revision

SOFT = "<<SOFT>>"
FACTS = "<<FACTS>>"
ASK = "<<ASK>>"
INSTRUCTION = "Write a one-sentence caption for the image."
PREFIX_INIT_TEXT = "This is a photograph. "


class Conditioner(nn.Module):
    """Soft tokens for a batch: ``prefix + mlp(x)`` (m tokens), then one token per grid position if a grid is used.

    in_dim    width of the vector input ``x`` (the expert's pooled hidden state, or its logits); None for no vector
    grid_dim  width of each grid token; None for no grid
    encoder   an image encoder trained together with the conditioner; its pooled state then replaces ``x``
    """

    def __init__(self, d_lm: int, prefix_init: torch.Tensor, emb_rms: float, in_dim: int | None = None,
                 in_mean: torch.Tensor | None = None, in_std: torch.Tensor | None = None,
                 grid_dim: int | None = None, hidden: int = 1024, encoder: nn.Module | None = None):
        super().__init__()
        self.encoder = encoder
        self.d_lm, self.m = d_lm, prefix_init.shape[0]
        self.prefix = nn.Parameter(prefix_init.detach().clone().float())
        self.mlp = self.grid = None
        if in_dim is not None:
            if hidden == 0:                                       # a single linear map, as in linear-probe style bridges
                self.mlp = nn.Sequential(nn.Linear(in_dim, self.m * d_lm))
            else:
                self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                         nn.Linear(hidden, self.m * d_lm))
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)
            self.register_buffer("in_mean", torch.zeros(in_dim) if in_mean is None else in_mean.detach().clone().float())
            self.register_buffer("in_std", torch.ones(in_dim) if in_std is None else in_std.detach().clone().float().clamp_min(1e-6))
        if grid_dim is not None:
            # Two-layer projection per token (as in LLaVA-1.5), normalised to the scale of the model's own embeddings.
            self.grid = nn.Sequential(nn.Linear(grid_dim, d_lm), nn.GELU(), nn.Linear(d_lm, d_lm), nn.LayerNorm(d_lm))
            self.register_buffer("grid_scale", torch.tensor(float(emb_rms)))

    def n_soft(self, grid_tokens: int = 0) -> int:
        return self.m + (grid_tokens if self.grid is not None else 0)

    def forward(self, batch: int, x: torch.Tensor | None = None, grid: torch.Tensor | None = None,
                pixels: torch.Tensor | None = None) -> torch.Tensor:
        soft = self.prefix.unsqueeze(0).expand(batch, -1, -1)
        if self.encoder is not None:
            if pixels is None:
                raise ValueError("this conditioner needs images")
            x = self.encoder(pixel_values=pixels).last_hidden_state[:, 0]
        if self.mlp is not None:
            if x is None:
                raise ValueError("this conditioner needs a vector input")
            soft = soft + self.mlp((x.float() - self.in_mean) / self.in_std).view(batch, self.m, self.d_lm)
        if self.grid is not None:
            if grid is None:
                raise ValueError("this conditioner needs a grid input")
            soft = torch.cat([soft, self.grid(grid.float()) * self.grid_scale], dim=1)
        return soft


class LoRALinear(nn.Module):
    """A frozen linear layer plus a trained low-rank update, ``base(x) + (alpha / r) * B A x``.

    The update is kept in float32 whatever the precision of the base layer, and starts at zero (B = 0).
    """

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=5 ** 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        update = (x.float() @ self.A.T) @ self.B.T
        return self.base(x) + (self.scale * update).to(x.dtype)


def add_lora(model: nn.Module, r: int, alpha: float, targets: tuple[str, ...] = ("q_proj", "v_proj")) -> nn.ParameterList:
    """Wrap every linear layer whose name ends in one of ``targets``; returns the new trainable parameters."""
    params = nn.ParameterList()
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if name in targets and isinstance(child, nn.Linear):
                wrapped = LoRALinear(child, r, alpha)
                setattr(parent, name, wrapped)
                params.extend([wrapped.A, wrapped.B])
    if not len(params):
        raise ValueError(f"no linear layer named {targets} to adapt")
    return params


class BridgedLM:
    """A frozen causal language model that accepts soft tokens inside the user turn of its own chat template.

    The prompt is ``<chat prefix><soft tokens><facts><instruction><chat suffix>``; the reply is trained and scored
    token by token.  ``facts`` is text (empty in arms that give the model no text about the image).  ``instruction``
    is the same sentence for every example unless an example brings its own (a question about the image).
    """

    def __init__(self, name: str, device: torch.device, dtype: torch.dtype | None = None, instruction: str = INSTRUCTION,
                 lora_rank: int = 0, lora_alpha: float = 32.0):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name, self.device, self.instruction = name, device, instruction
        if dtype is None:
            dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(name, revision=revision(name))
        self.lm = AutoModelForCausalLM.from_pretrained(name, revision=revision(name), dtype=dtype, use_safetensors=True)
        self.lm.eval().to(device)
        for p in self.lm.parameters():
            p.requires_grad_(False)
        # Optional baseline in which the language model is adapted too (low-rank updates of its attention layers).
        self.lora = add_lora(self.lm, lora_rank, lora_alpha) if lora_rank > 0 else nn.ParameterList()
        self.embed, self.head, self.body = self.lm.get_input_embeddings(), self.lm.get_output_embeddings(), self.lm.base_model
        self.d = self.embed.weight.shape[1]
        self.emb_rms = float(self.embed.weight.float().pow(2).mean().sqrt())
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id

        user = {"role": "user", "content": SOFT + FACTS + ASK}
        prompt = self._template([user], add_generation_prompt=True)
        if any(prompt.count(mark) != 1 for mark in (SOFT, FACTS, ASK)):
            raise ValueError("the chat template does not keep the user text verbatim")
        pre, self._post = prompt.split(SOFT)
        self.pre_ids = self._ids(pre)
        # The token that ends an assistant turn, read off the template rather than assumed.
        closed = self._template([user, {"role": "assistant", "content": "X"}], add_generation_prompt=False)
        tail = self._ids(closed[closed.rindex("X") + 1:])
        if not tail:
            raise ValueError("the chat template has no end-of-turn token")
        self.eos_id = tail[0]
        self._post_cache: dict[str, list[int]] = {}

    def _template(self, messages, add_generation_prompt: bool) -> str:
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt, enable_thinking=False)

    def _ids(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False).input_ids

    def post_ids(self, facts: str = "", instruction: str | None = None) -> list[int]:
        """Token ids of everything after the soft tokens, for a given facts text.

        With the fixed instruction the result is cached; with an example's own ``instruction`` it is not (there are
        as many of those as examples).
        """
        if instruction is None and facts in self._post_cache:
            return self._post_cache[facts]
        ask = self.instruction if instruction is None else instruction
        if any(mark in text for text in (facts, ask) for mark in (SOFT, FACTS, ASK)):
            raise ValueError("facts or instruction text contains a reserved marker")
        ids = self._ids(self._post.replace(FACTS, facts + "\n" if facts else "").replace(ASK, ask))
        if instruction is None:
            self._post_cache[facts] = ids
        return ids

    def caption_ids(self, captions: list[str], max_tokens: int = 48) -> list[list[int]]:
        return [ids[:max_tokens] for ids in self.tok(captions, add_special_tokens=False).input_ids]

    def prefix_init(self, m: int) -> torch.Tensor:
        """Embeddings of a fixed phrase, cycled to ``m`` tokens: the starting point of the free prefix in every arm."""
        ids = self._ids(PREFIX_INIT_TEXT)
        ids = (ids * (m // len(ids) + 1))[:m]
        return self.embed.weight[torch.tensor(ids, device=self.device)].detach().float().clone()

    def build(self, soft: torch.Tensor, post: list[list[int]], caps: list[list[int]] | None = None):
        """Embeddings, attention mask and reply labels for a batch.

        Prompts are padded on the left and replies on the right, so every reply starts at column ``lp``.
        Returns (embeddings (B, L, d), mask (B, L), labels (B, L - lp) or None, lp).
        """
        b, s, _ = soft.shape
        if len(post) != b or (caps is not None and len(caps) != b):
            raise ValueError("batch sizes differ")
        p = len(self.pre_ids)
        lp = p + s + max(len(x) for x in post)
        lc = max(len(c) for c in caps) + 1 if caps is not None else 0
        ids = torch.full((b, lp + lc), self.pad_id, dtype=torch.long)
        mask = torch.zeros((b, lp + lc), dtype=torch.long)
        soft_mask = torch.zeros((b, lp + lc), dtype=torch.bool)
        labels = torch.full((b, lc), -100, dtype=torch.long) if caps is not None else None
        pre = torch.tensor(self.pre_ids, dtype=torch.long)
        for i in range(b):
            start = lp - (p + s + len(post[i]))
            ids[i, start:start + p] = pre
            soft_mask[i, start + p:start + p + s] = True
            ids[i, start + p + s:lp] = torch.tensor(post[i], dtype=torch.long)
            mask[i, start:lp] = 1
            if caps is not None:
                reply = torch.tensor(list(caps[i]) + [self.eos_id], dtype=torch.long)
                ids[i, lp:lp + len(reply)] = reply
                mask[i, lp:lp + len(reply)] = 1
                labels[i, :len(reply)] = reply
        emb = self.embed(ids.to(self.device))
        emb = emb.masked_scatter(soft_mask.to(self.device).unsqueeze(-1), soft.to(emb.dtype))
        return emb, mask.to(self.device), (labels.to(self.device) if labels is not None else None), lp

    def nll(self, soft: torch.Tensor, post: list[list[int]], caps: list[list[int]]):
        """Negative log-likelihood of each reply in nats (B,), and its number of scored tokens (B,), end token included."""
        emb, mask, labels, lp = self.build(soft, post, caps)
        hidden = self.body(inputs_embeds=emb, attention_mask=mask, use_cache=False).last_hidden_state
        scored = labels != -100                                   # column j of labels is predicted at column lp - 1 + j
        logits = self.head(hidden[:, lp - 1:-1][scored]).float()
        token_nll = F.cross_entropy(logits, labels[scored], reduction="none")
        rows = torch.arange(labels.shape[0], device=self.device).unsqueeze(1).expand_as(labels)[scored]
        return torch.zeros(labels.shape[0], device=self.device).index_add(0, rows, token_nll), scored.sum(1)

    @torch.no_grad()
    def generate(self, soft: torch.Tensor, post: list[list[int]], max_new_tokens: int = 30) -> list[str]:
        """Greedy replies, one line each."""
        emb, mask, _, _ = self.build(soft, post)
        out = self.lm.generate(inputs_embeds=emb, attention_mask=mask, max_new_tokens=max_new_tokens, do_sample=False,
                               temperature=None, top_p=None, top_k=None, eos_token_id=self.eos_id, pad_token_id=self.pad_id)
        return [first_line(t) for t in self.tok.batch_decode(out, skip_special_tokens=True)]


def first_line(text: str) -> str:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[0] if lines else ""
