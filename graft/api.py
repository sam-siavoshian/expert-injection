"""High-level interface.

    import graft

    g = graft.attach("HuggingFaceTB/SmolLM2-360M-Instruct", expert, example_input,
                     read=["body", "head"], write=["body"])
    g.fit(examples, steps=1000)                 # only the bridge is trained
    out = g.generate("Which digit is this?", x)  # {'text': ..., 'gate_open': ..., 'expert_output': ...}
    g.save("bridge.pt")

`examples` is a list of dicts (or a function returning one dict per call):
    prompt  : str               what the user says
    x       : tensor            one input of the expert (no batch dimension)
    answer  : str, optional     what the language model should say first (its first token is the target)
    target  : tensor, optional  what the expert should output under this prompt: a probability vector
                                over the expert's outputs (use it to teach behaviours)
    mask    : bool tensor, optional   outputs the expert may choose (e.g. legal moves)
Prompts in `unrelated` teach the gate when to stay closed.  With the gate closed the fused model is
the unmodified language model, exactly.
"""
from __future__ import annotations

import random
import tempfile
import torch
import torch.nn as nn
import torch.nn.functional as F

from .bridge import ExpertSocket, Writer, SelectWriter, SelectGate, Reader, Gate, Graft
from . import solve as _solve
from .llm import SplitLLM
from .textcache import TextCache

DEFAULT_UNRELATED = [
    "What is the capital of France?", "Write a haiku about autumn.", "How do I boil an egg?", "Translate 'good morning' into Spanish.",
    "What is 17 times 3?", "Give me a synonym for happy.", "Who wrote Hamlet?", "Explain what a prime number is.",
    "What should I pack for a hiking trip?", "Tell me a fun fact about octopuses.", "How does a bicycle stay upright?",
    "Suggest a name for a bakery.", "What is the boiling point of water?", "Summarise the plot of Cinderella in one sentence.",
    "Why is the sky blue?", "What rhymes with orange?", "How many days are in a leap year?", "Recommend a book for a long flight.",
    "What does a conductor do in an orchestra?", "Convert 10 kilometres to miles.", "What is the past tense of 'run'?",
    "Describe the smell of rain.", "How do vaccines work?", "What is a good stretch for a stiff neck?",
]


def ports(expert: nn.Module, example_input: torch.Tensor) -> list[tuple[str, tuple]]:
    """Names and output shapes of every sub-module you can read from or write into."""
    found, hooks = [], []
    for name, m in expert.named_modules():
        if name:
            def hook(mod, inp, out, name=name):
                o = out[0] if isinstance(out, (tuple, list)) else out
                if torch.is_tensor(o):
                    found.append((name, tuple(o.shape[1:])))
            hooks.append(m.register_forward_hook(hook))
    was = expert.training
    expert.eval()
    with torch.no_grad():
        expert(example_input)
    expert.train(was)
    for h in hooks:
        h.remove()
    return found


class Grafted:
    def __init__(self, llm, expert: nn.Module, example_input: torch.Tensor, read=None, write=None,
                 gate: bool = True, layer_frac: float = 0.5625, cache_dir: str | None = None):
        self.llm = llm if isinstance(llm, SplitLLM) else SplitLLM(llm, frac=layer_frac)
        self.read, self.write = list(read or []), list(write or [])
        if not self.read and not self.write:
            raise ValueError("name at least one sub-module to read or write; graft.ports(expert, example_input) lists them")
        self.socket = ExpertSocket(expert, example_input, write_ports=self.write, read_taps=self.read)
        d = self.llm.d
        writer = Writer(d, self.socket.shapes, self.write, mode="film", scales=self.socket.scales) if self.write else None
        reader = Reader(d, self.socket.shapes, self.read) if self.read else None
        self.core = Graft(self.llm, self.socket, writer, reader, Gate(d) if gate else None)
        self.cache = TextCache(self.llm, cache_dir or tempfile.mkdtemp(prefix="graft_cache_"))
        self._fitted_norm = False

    # ------------------------------------------------------------------ training
    def _fit_norms(self, texts):
        H = torch.stack([self.cache.last(t) for t in texts])
        for m in (self.core.writer, self.core.gate):
            if m is not None and not getattr(m, "frozen", False):
                m.norm.fit(H)
        if self.core.reader is not None:
            self.core.reader.q_norm.fit(H)
        self._fitted_norm = True

    def fit(self, examples, unrelated=None, steps: int = 1000, batch_size: int = 32, aux_write: int = 128,
            lr: float = 1e-3, gate_price: float = 0.02, p_unrelated: float = 0.15, seed: int = 0, log=print, log_every: int = 100):
        rng = random.Random(seed)
        torch.manual_seed(seed)
        sample = examples if callable(examples) else (lambda: rng.choice(examples))
        pool = [sample() for _ in range(2000)] if callable(examples) else list(examples)
        unrelated = list(DEFAULT_UNRELATED if unrelated is None else unrelated) if self.core.gate is not None else []
        texts = sorted({e["prompt"] for e in pool} | set(unrelated))
        for t in texts:
            self.cache.batch([t])
        self._fit_norms(texts)
        with_target = [e for e in pool if e.get("target") is not None]
        frozen_writer = getattr(self.core.writer, "frozen", False)
        params = self.core.bridge_parameters()
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
        self.core.train()
        for step in range(steps):
            batch = []
            for _ in range(batch_size):
                if unrelated and rng.random() < p_unrelated:
                    batch.append(dict(prompt=rng.choice(unrelated), x=rng.choice(pool)["x"], unrelated=True))
                else:
                    batch.append(sample())
            x = torch.stack([e["x"] for e in batch])
            out = self.core(self.cache.batch([e["prompt"] for e in batch]), x, gate_mode="st")
            logp_tok = F.log_softmax(out["logits"], -1) if "logits" in out else None
            terms = []
            for i, e in enumerate(batch):
                li = torch.zeros(())
                if e.get("answer") is not None and logp_tok is not None:
                    li = li - logp_tok[i, self.llm.first_token(e["answer"])]
                elif logp_tok is not None and self.core.gate is not None:     # nothing to say about the expert: keep the model's own reply
                    pb = F.softmax(self.cache.base(e["prompt"]), -1)
                    li = li + (pb * (torch.log(pb + 1e-12) - logp_tok[i])).sum()
                if e.get("target") is not None and self.core.writer is not None and not frozen_writer:
                    li = li + self._behaviour_loss(out["expert_out"][i], e)
                terms.append(li)
            loss = torch.stack(terms).mean()
            if self.core.gate is not None:
                loss = loss + gate_price * out["gate_p"].mean()
            if self.core.writer is not None and with_target and aux_write and not frozen_writer:      # extra steering examples: no language-model pass needed
                aux = [rng.choice(with_target) for _ in range(aux_write)]
                h = torch.stack([self.cache.last(e["prompt"]) for e in aux])
                mods = self.core.writer(h)
                if self.core.gate is not None:
                    gt, _ = self.core.gate(h, "st")
                    mods = {k: tuple(None if t is None else t * gt.view(-1, *([1] * (t.dim() - 1))) for t in v) for k, v in mods.items()}
                y, _ = self.socket(torch.stack([e["x"] for e in aux]), mods)
                loss = loss + torch.stack([self._behaviour_loss(y[i], e) for i, e in enumerate(aux)]).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step()
            if log and (step % log_every == 0 or step == steps - 1):
                log(f"step {step:5d}  loss {loss.item():.4f}")
        self.core.eval()
        return self

    def fit_steering(self, behaviours: dict, head: str, questions=(), native=(), unrelated=None, max_gain: float = 3.0,
                     C: float = 0.01, log=print):
        """Steering and routing without gradient descent (the paper's final configuration).

        behaviours : {name: dict(instructions=[str, ...], X=inputs (N, ...), targets=(N, k) target
                      distributions over the expert's outputs, mask=optional (N, k) bool)}
        head       : name of the expert's final nn.Linear; the write port given to `attach`
                     (one port, with a flat output) must be the module whose output feeds it
        questions  : prompts about the expert that should open the gate and leave its behaviour alone
        native     : instructions that ask for the expert's own behaviour (gate open, no write)
        unrelated  : prompts on which the gate must stay closed (defaults to a small built-in list;
                     more, and closer to your domain, is better)
        C          : inverse regularisation strength of the selector (cross-validate it if you have enough prompts)

        For each behaviour the best write is solved as a convex problem (graft.solve.solve_write); a
        multinomial logistic regression on the language model's state then selects among
        {unrelated, about the expert, one class per behaviour}.  Call `fit` afterwards to train the reader."""
        from sklearn.linear_model import LogisticRegression
        if len(self.write) != 1:
            raise ValueError("fit_steering needs exactly one write port")
        port = self.write[0]
        lin = dict(self.socket.expert.named_modules())[head]
        if not isinstance(lin, nn.Linear):
            raise ValueError(f"{head!r} is not an nn.Linear")
        names = list(behaviours)
        K = 2 + len(names)
        sw = SelectWriter(self.llm.d, port, lin.in_features, K)
        info = {}
        for j, name in enumerate(names):
            bh = behaviours[name]
            A = _solve.activations(self.socket.expert, port, bh["X"])
            if A.shape[1] != lin.in_features:
                raise ValueError(f"port {port!r} has {A.shape[1]} features but {head!r} takes {lin.in_features}")
            gain, offset, inf = _solve.solve_write(A, lin.weight, lin.bias, bh["targets"], mask=bh.get("mask"), max_gain=max_gain)
            sw.gamma[2 + j] = gain; sw.delta[2 + j] = offset; info[name] = inf
            if log:
                log(f"solved write for {name!r}: loss {inf['loss_unsteered']:.3f} -> {inf['loss']:.3f}")
        unrelated = list(DEFAULT_UNRELATED if unrelated is None else unrelated)
        texts = [(t, 0) for t in unrelated] + [(t, 1) for t in list(questions) + list(native)]
        texts += [(t, 2 + j) for j, name in enumerate(names) for t in behaviours[name]["instructions"]]
        H = torch.stack([self.cache.last(t) for t, _ in texts])
        y = torch.tensor([c for _, c in texts])
        sw.norm.fit(H)
        clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(sw.norm(H).numpy(), y.numpy())
        with torch.no_grad():
            W = torch.zeros(K, self.llm.d); b = torch.full((K,), -1e9)
            for r, c in enumerate(clf.classes_):
                W[c] = torch.tensor(clf.coef_[r], dtype=torch.float32); b[c] = float(clf.intercept_[r])
            sw.sel.weight.copy_(W); sw.sel.bias.copy_(b)
        self.core.writer = sw
        self.core.gate = SelectGate(sw)
        self.behaviours = names
        info["selector_train_accuracy"] = float((clf.predict(sw.norm(H).numpy()) == y.numpy()).mean())
        return info

    @staticmethod
    def _behaviour_loss(y, e):
        if e.get("mask") is not None:
            y = y.masked_fill(~e["mask"], -1e9)
        return -(e["target"] * F.log_softmax(y, -1).clamp(min=-50)).sum()

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def __call__(self, prompt: str, x: torch.Tensor) -> dict:
        """One fused pass: the next-token distribution and the (possibly steered) expert output."""
        self.core.eval()
        xb = x[None] if x.dim() == len(self.socket_input_shape()) else x
        out = self.core(self.cache.batch([prompt]), xb, gate_mode="hard")
        res = dict(gate_open=bool(out["gate"][0] > 0), gate_probability=float(out["gate_p"][0]), expert_output=out["expert_out"][0])
        if "logits" in out:
            res["logits"] = out["logits"][0]
            res["next_token"] = self.llm.tok.decode([int(out["logits"][0].argmax())])
        return res

    def socket_input_shape(self):
        return self._x_shape

    @torch.no_grad()
    def generate(self, prompt: str, x: torch.Tensor, max_new_tokens: int = 16) -> dict:
        """Greedy generation.  The bridge acts once, at the first generated position; the rest of the
        reply is the language model continuing from that state.  If the gate is closed nothing is
        touched and the reply is the base model's, token for token."""
        self.core.eval()
        xb = x[None]
        state = dict(done=False, open=False, expert_out=None)
        core, llm = self.core, self.llm

        def pre_hook(module, args, kwargs):
            if state["done"]:
                return None
            state["done"] = True
            hidden = args[0] if args else kwargs["hidden_states"]
            h = hidden[:, -1]
            g = torch.ones(1)
            if core.gate is not None:
                g, _ = core.gate(h, "hard")
            if float(g[0]) == 0.0:
                return None                      # closed: the language model is not touched
            state["open"] = True
            mods = core.writer(h) if core.writer is not None else None
            y, caps = core.socket(xb, mods)
            state["expert_out"] = y[0]
            if core.reader is None:
                return None
            hidden = hidden.clone()
            hidden[:, -1] = h + core.reader(h[:, None], caps)[:, 0]
            if args:
                return (hidden,) + tuple(args[1:]), kwargs
            kwargs["hidden_states"] = hidden
            return args, kwargs

        handle = llm._all_layers[llm.layer].register_forward_pre_hook(pre_hook, with_kwargs=True)
        try:
            ids = llm.tok(llm.format(prompt), return_tensors="pt", add_special_tokens=False).input_ids
            out = llm.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens, do_sample=False,
                                     pad_token_id=llm.tok.eos_token_id)
        finally:
            handle.remove()
        if state["expert_out"] is None:        # closed gate: the expert still acts, unsteered
            state["expert_out"] = core.socket(xb)[0][0]
        new = out[0, ids.shape[1]:]
        return dict(text=llm.tok.decode(new, skip_special_tokens=True), tokens=new.tolist(), gate_open=state["open"], expert_output=state["expert_out"])

    @torch.no_grad()
    def base_generate(self, prompt: str, max_new_tokens: int = 16) -> dict:
        """The unmodified language model on the same prompt (for comparison)."""
        ids = self.llm.tok(self.llm.format(prompt), return_tensors="pt", add_special_tokens=False).input_ids
        out = self.llm.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.llm.tok.eos_token_id)
        new = out[0, ids.shape[1]:]
        return dict(text=self.llm.tok.decode(new, skip_special_tokens=True), tokens=new.tolist())

    # ------------------------------------------------------------------ persistence
    def state_dict(self):
        return {k: m.state_dict() for k, m in (("writer", self.core.writer), ("reader", self.core.reader), ("gate", self.core.gate)) if m is not None}

    def save(self, path: str):
        sel = self.core.writer.gamma.shape if isinstance(self.core.writer, SelectWriter) else None
        torch.save(dict(bridge=self.state_dict(), read=self.read, write=self.write, llm=self.llm.name, layer=self.llm.layer, select=sel), path)

    def load(self, path: str):
        ck = torch.load(path)
        assert ck["read"] == self.read and ck["write"] == self.write, "bridge was trained for different ports"
        assert ck["layer"] == self.llm.layer, "bridge was trained at a different block"
        if ck.get("select") is not None:
            self.core.writer = SelectWriter(self.llm.d, self.write[0], ck["select"][1], ck["select"][0])
            self.core.gate = SelectGate(self.core.writer)
        for k, m in (("writer", self.core.writer), ("reader", self.core.reader), ("gate", self.core.gate)):
            if m is not None:
                m.load_state_dict(ck["bridge"][k])
        self.core.eval()
        return self

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.core.bridge_parameters())


def attach(llm, expert: nn.Module, example_input: torch.Tensor, read=None, write=None, **kw) -> Grafted:
    """Attach a frozen `expert` to a frozen language model.  `llm` is a Hugging Face model name or a
    graft.SplitLLM.  `example_input` is a small batch of expert inputs (used once to discover shapes
    and activation scales).  `read` / `write` name sub-modules of the expert."""
    g = Grafted(llm, expert, example_input, read=read, write=write, **kw)
    g._x_shape = tuple(example_input.shape[1:])
    return g
