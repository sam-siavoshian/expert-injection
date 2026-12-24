"""The bridge: the only trained part.

It attaches to ANY expert nn.Module through forward hooks.  The caller names
  * write ports: expert sub-modules whose outputs the LLM may modulate, and
  * read taps:   expert sub-modules whose outputs the LLM may attend to.
Shapes are discovered with one dry run, so nothing here is specific to an
expert architecture.

One fused forward pass at LLM layer L (h = residual state at the position being generated):
    g = Gate(h)                -> route through the expert or not (hard 0/1 at inference)
    z = g * Write(h)           -> modulation of the expert's hidden activations
    a, y = Expert(x ; z)       -> steered activations a, expert output y
    h' = h + g * Read(h, a)    -> the expert's state enters the residual stream
    logits = UpperLLM(h')
The prompt positions are never modified, so their keys/values are the base model's.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _get(module: nn.Module, name: str) -> nn.Module:
    m = module
    for part in name.split("."):
        m = getattr(m, part)
    return m


class ExpertSocket(nn.Module):
    """Wraps a frozen expert and exposes write ports and read taps via hooks."""

    def __init__(self, expert: nn.Module, example_input: torch.Tensor,
                 write_ports: list[str], read_taps: list[str]):
        super().__init__()
        self.expert = expert
        self.expert.eval()
        for p in self.expert.parameters():
            p.requires_grad_(False)
        self.write_ports = list(write_ports)
        self.read_taps = list(read_taps)
        self._mod: dict[str, tuple[torch.Tensor | None, torch.Tensor | None]] = {}
        self._cap: dict[str, torch.Tensor] = {}
        names = list(dict.fromkeys(self.write_ports + self.read_taps))
        for n in names:
            _get(self.expert, n).register_forward_hook(self._make_hook(n))
        with torch.no_grad():
            self._mod = {}
            self.expert(example_input)
        self.shapes = {n: tuple(self._cap[n].shape[1:]) for n in names}
        self.scales = {n: float(self._cap[n].float().std()) for n in names}

    def _make_hook(self, name):
        def hook(module, inp, out):
            # modules that return a tuple (attention layers, transformer blocks): the first element
            # is the activation; the rest is passed through untouched
            rest = None
            if isinstance(out, (tuple, list)):
                out, rest = out[0], tuple(out[1:])
            mod = self._mod.get(name)
            if mod is not None:
                add, gain = mod
                if gain is not None:
                    out = out * (1.0 + gain)
                if add is not None:
                    out = out + add
            self._cap[name] = out
            return out if rest is None else (out,) + rest
        return hook

    def train(self, mode=True):  # the expert always stays in eval mode
        super().train(mode)
        self.expert.eval()
        return self

    def forward(self, x, mods: dict | None = None):
        self._mod = mods or {}
        self._cap = {}
        y = self.expert(x)
        caps = {n: self._cap[n] for n in self.read_taps}
        self._mod = {}
        return y, caps


def _as_tokens(a: torch.Tensor) -> torch.Tensor:
    """(B,C,H,W) -> (B,HW,C);  (B,N,C) stays;  (B,D) -> (B,1,D)."""
    if a.dim() == 4:
        return a.flatten(2).transpose(1, 2)
    if a.dim() == 3:
        return a
    if a.dim() == 2:
        return a.unsqueeze(1)
    return a.flatten(1).unsqueeze(1)


class Standardize(nn.Module):
    """Per-feature standardisation of LLM residual states, with statistics fitted once on
    training prompts.  (The residual stream has a few very large coordinates; without this
    they dominate everything downstream.)"""

    def __init__(self, d):
        super().__init__()
        self.register_buffer("mu", torch.zeros(d))
        self.register_buffer("sd", torch.ones(d))

    @torch.no_grad()
    def fit(self, H):  # H: (N,d)
        self.mu.copy_(H.mean(0)); self.sd.copy_((H.std(0) if H.shape[0] > 1 else torch.ones_like(H[0])) + 1e-6)

    def forward(self, h):
        return (h - self.mu) / self.sd


class Writer(nn.Module):
    """LLM residual state -> modulation of the expert's activations.

    mode 'add'  : a <- a + delta
    mode 'film' : a <- a * (1 + gamma) + delta
    Writes are bounded and expressed in units of each port's activation scale:
        delta = scale_p * delta_max * tanh(.),   gamma = gamma_max * tanh(.)
    The final projection is zero-initialised: at init the expert is untouched.
    per_channel=True shares one value per channel across spatial positions.
    """

    def __init__(self, d_llm: int, shapes: dict, ports: list[str], rank: int = 64,
                 mode: str = "add", per_channel: bool = False, p_drop: float = 0.5,
                 scales: dict | None = None, delta_max: float = 3.0, gamma_max: float = 3.0):
        super().__init__()
        self.ports, self.mode, self.per_channel = list(ports), mode, per_channel
        self.shapes = {p: shapes[p] for p in ports}
        self.scales = {p: float((scales or {}).get(p, 1.0)) for p in ports}
        self.delta_max, self.gamma_max = delta_max, gamma_max
        self.norm = Standardize(d_llm)
        self.enc = nn.Sequential(nn.Dropout(p_drop), nn.Linear(d_llm, 128), nn.GELU(), nn.Linear(128, rank))
        self.heads = nn.ModuleDict()
        mult = 2 if mode == "film" else 1
        for p in ports:
            shp = self.shapes[p]
            n = shp[0] if (per_channel and len(shp) == 3) else math.prod(shp)
            lin = nn.Linear(rank, n * mult)
            nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)
            self.heads[p.replace(".", "_")] = lin

    def code(self, h_last):
        return self.enc(self.norm(h_last))

    def forward(self, h_last: torch.Tensor) -> dict:
        z = self.code(h_last)
        mods = {}
        for p in self.ports:
            shp = self.shapes[p]
            o = self.heads[p.replace(".", "_")](z)
            if self.mode == "film":
                d_raw, g_raw = o.chunk(2, dim=-1)
            else:
                d_raw, g_raw = o, None
            delta = self.scales[p] * self.delta_max * torch.tanh(d_raw)
            gamma = None if g_raw is None else self.gamma_max * torch.tanh(g_raw)
            outs = []
            for t in (delta, gamma):
                if t is None:
                    outs.append(None)
                elif self.per_channel and len(shp) == 3:
                    outs.append(t.view(-1, shp[0], 1, 1))
                else:
                    outs.append(t.view(-1, *shp))
            mods[p] = (outs[0], outs[1])
        return mods


class SelectWriter(nn.Module):
    """A writer that SELECTS one of a small set of fixed writes instead of regressing a write.

    Motivation (paper, Section "what a write can reach"): along the straight line between two solved
    writes the expert's behaviour is switch-like, so a blend of two writes gives neither behaviour.  A
    writer that is unsure should therefore commit.  Both parts are convex problems: each prototype is
    the global optimum of the last-layer write for one behaviour, and the selector is a multinomial
    logistic regression on the language model's state.  Class 0 is "leave the expert alone".
    Nothing here is trained by the bridge's gradient steps (`frozen`)."""
    frozen = True

    def __init__(self, d_llm: int, port: str, n: int, n_classes: int):
        super().__init__()
        self.ports, self.port = [port], port
        self.norm = Standardize(d_llm)
        self.sel = nn.Linear(d_llm, n_classes)
        self.register_buffer("gamma", torch.zeros(n_classes, n))
        self.register_buffer("delta", torch.zeros(n_classes, n))
        self.extra = {}              # class index -> {port: (offset, gain)}: fixed writes below the last layer
        for p in self.parameters():
            p.requires_grad_(False)

    def choose(self, h_last):
        return self.sel(self.norm(h_last)).argmax(-1)

    def forward(self, h_last: torch.Tensor) -> dict:
        k = self.choose(h_last)
        out = {self.port: (self.delta[k], self.gamma[k])}
        if self.extra:
            ks = set(int(v) for v in k.reshape(-1).tolist())
            if len(ks) > 1 and any(c in self.extra for c in ks):
                raise NotImplementedError("writes below the last layer are applied one prompt at a time")
            for port, (add, gain) in self.extra.get(next(iter(ks)), {}).items():
                if port == self.port:
                    out[port] = (out[port][0] + add, out[port][1] + gain)
                else:
                    out[port] = (add, gain)
        return out


class SelectGate(nn.Module):
    """Router read off the same convex classifier as a SelectWriter: closed exactly when the selector's
    choice is class 0 ("this prompt is not about the expert").  Nothing is trained by gradient steps."""
    frozen = True

    def __init__(self, writer: SelectWriter, threshold: float = 0.5):
        super().__init__()
        self.w = [writer]            # not registered: the selector's weights live in the writer
        self.threshold = threshold

    def forward(self, h_last, mode: str = "hard"):
        z = self.w[0].sel(self.w[0].norm(h_last))
        p = 1 - torch.softmax(z, -1)[:, 0]
        return (z.argmax(-1) != 0).float(), p


class Reader(nn.Module):
    """Cross-attention from the LLM residual state to the expert's activations.

    Every tapped layer gets its own attention (its own softmax), so a layer with one token
    (a feature vector, the output) is not diluted by a layer with many (a conv map).
    The per-layer summaries are added to the query, passed through an MLP and projected
    to the residual stream.  The output projection is zero-initialised."""

    def __init__(self, d_llm: int, shapes: dict, taps: list[str], d_b: int = 256,
                 heads: int = 4, n_blocks: int = 1):
        super().__init__()
        self.taps = list(taps)
        self.proj = nn.ModuleDict()
        self.pos = nn.ParameterDict()
        for t in taps:
            shp = shapes[t]
            if len(shp) == 3:
                n_tok, c = shp[1] * shp[2], shp[0]
            elif len(shp) == 2:
                n_tok, c = shp
            else:
                n_tok, c = 1, math.prod(shp)
            k = t.replace(".", "_")
            self.proj[k] = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, d_b))
            self.pos[k] = nn.Parameter(torch.randn(1, n_tok, d_b) * 0.02)
        self.q_norm = Standardize(d_llm)
        self.q_proj = nn.Linear(d_llm, d_b)
        self.blocks = nn.ModuleList()
        for _ in range(n_blocks):
            self.blocks.append(nn.ModuleDict(dict(
                ln_q=nn.LayerNorm(d_b),
                ln_m=nn.ModuleDict({t.replace(".", "_"): nn.LayerNorm(d_b) for t in taps}),
                attn=nn.ModuleDict({t.replace(".", "_"): nn.MultiheadAttention(d_b, heads, batch_first=True) for t in taps}),
                ln2=nn.LayerNorm(d_b),
                mlp=nn.Sequential(nn.Linear(d_b, 2 * d_b), nn.GELU(), nn.Linear(2 * d_b, d_b)))))
        self.out_norm = nn.LayerNorm(d_b)
        self.out = nn.Linear(d_b, d_llm)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def memory(self, caps: dict) -> dict:
        return {t.replace(".", "_"): self.proj[t.replace(".", "_")](_as_tokens(caps[t])) + self.pos[t.replace(".", "_")]
                for t in self.taps}

    def forward(self, h: torch.Tensor, caps: dict) -> torch.Tensor:
        """h (B,Q,d) query states.  Returns the update to add to them, expressed in units of
        each residual coordinate's standard deviation."""
        mem = self.memory(caps)
        q = self.q_proj(self.q_norm(h))
        for b in self.blocks:
            qn = b["ln_q"](q)
            upd = 0
            for k, m in mem.items():
                m = b["ln_m"][k](m)
                upd = upd + b["attn"][k](qn, m, m, need_weights=False)[0]
            q = q + upd
            q = q + b["mlp"](b["ln2"](q))
        return self.out(self.out_norm(q)) * self.q_norm.sd


class Gate(nn.Module):
    """Router.  One scalar per sequence, computed from the LLM's own state at the
    last position.  Below `threshold` it is exactly zero at inference, in which
    case the fused model IS the base model and the expert need not run."""

    def __init__(self, d_llm: int, threshold: float = 0.5, init_bias: float = 2.0):
        super().__init__()
        self.norm = Standardize(d_llm)
        self.net = nn.Sequential(nn.Dropout(0.5), nn.Linear(d_llm, 128), nn.GELU(), nn.Linear(128, 1))
        nn.init.constant_(self.net[-1].bias, init_bias)   # starts open, learns to close
        self.threshold = threshold

    def logit(self, h_last):
        return self.net(self.norm(h_last)).squeeze(-1)

    def forward(self, h_last, mode: str = "soft"):
        """Returns (g, p).  p is the open probability.  g is what multiplies the bridge:
        'soft' g = p;  'hard' g = 1[p >= threshold];
        'st'   hard value in the forward pass, gradient of p in the backward pass, so that the
               bridge is trained under exactly the gating it will have at inference."""
        p = torch.sigmoid(self.logit(h_last))
        if mode == "soft":
            return p, p
        hard = (p >= self.threshold).float()
        if mode == "hard":
            return hard, p
        return hard + p - p.detach(), p


class Graft(nn.Module):
    """Frozen LLM + frozen expert + trained bridge."""

    def __init__(self, llm, socket: ExpertSocket, writer: Writer | None,
                 reader: Reader | None, gate: Gate | None):
        super().__init__()
        self.llm = llm  # SplitLLM (not an nn.Module; its weights are frozen)
        self.socket, self.writer, self.reader, self.gate = socket, writer, reader, gate
        self.detach_read = True

    def bridge_parameters(self):
        ps = []
        for m in (self.writer, self.reader, self.gate):
            if m is not None:
                ps += [p for p in m.parameters() if p.requires_grad]
        return ps

    def forward(self, ctx, x, gate_mode: str = "soft", use_write: bool = True):
        """ctx: dict from TextCache.batch (h_last (B,d) + cached prompt keys/values).
        x: expert input.  Returns dict(logits=(B,V), expert_out, gate, gate_p)."""
        h_last = ctx["h_last"]
        if self.gate is not None:
            g, p = self.gate(h_last, gate_mode)
        else:
            g = p = torch.ones(h_last.shape[0])
        mods = self.writer(h_last) if (self.writer is not None and use_write) else None
        if mods is not None and self.gate is not None:
            mods = {k: tuple(None if t is None else t * g.view(-1, *([1] * (t.dim() - 1))) for t in v)
                    for k, v in mods.items()}
        y, caps = self.socket(x, mods)
        out = {"expert_out": y, "gate": g, "gate_p": p}
        if self.reader is not None:
            if self.detach_read:   # the answer loss trains the reader, never the writer or the expert
                caps = {k: v.detach() for k, v in caps.items()}
            delta = self.reader(h_last[:, None], caps)[:, 0]
            out["logits"] = self.llm.upper_cached(h_last + g[:, None] * delta, ctx["K"], ctx["mask"], ctx["pos"])
        return out
