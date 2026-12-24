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


def _fit_selector(X, y, C):
    """Multinomial logistic regression; C=None chooses it from (0.01, 0.1, 1) by five-fold cross-validation."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    import numpy as np, warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if C is None:
            counts = np.bincount(y); folds = int(min(5, counts[counts > 0].min())); C = 1.0
            if folds >= 2:
                grid = (0.01, 0.1, 1.0)
                scores = [cross_val_score(LogisticRegression(C=c, max_iter=2000, class_weight="balanced"), X, y, cv=folds).mean() for c in grid]
                C = grid[int(np.argmax(scores))]
        return LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(X, y), float(C)


class Grafted:
    def __init__(self, llm, expert: nn.Module, example_input: torch.Tensor, read=None, write=None,
                 gate: bool = True, layer_frac: float = 0.5625, cache_dir: str | None = None, dtype=torch.float32):
        self.llm = llm if isinstance(llm, SplitLLM) else SplitLLM(llm, frac=layer_frac, dtype=dtype)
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
                     C: float | None = None, log=print, port: str | None = None, **solve_kw):
        """Steering and routing without gradient descent (the paper's final configuration).

        behaviours : {name: dict(instructions=[str, ...], X=inputs (N, ...), targets=(N, k) target
                      distributions over the expert's outputs, mask=optional (N, k) bool)}
        head       : name of the expert's final nn.Linear; the write port given to `attach`
                     (one port, with a flat output) must be the module whose output feeds it
        questions  : prompts about the expert that should open the gate and leave its behaviour alone
        native     : instructions that ask for the expert's own behaviour (gate open, no write)
        unrelated  : prompts on which the gate must stay closed (defaults to a small built-in list;
                     more, and closer to your domain, is better)
        C          : inverse regularisation strength of the selector (default: chosen by five-fold cross-validation)
        port       : the write port that feeds `head` (default: the only write port)
        solve_kw   : passed to graft.solve.solve_write (offset=True, l2=..., iters=..., dtype=torch.float32, ...)

        A behaviour may instead carry a ready write, dict(instructions=[...], write={port: (offset, gain)},
        scale=1.0), for example from graft.solve.fit_port_write: a write below the last layer, which is not
        convex and comes with no optimality guarantee.  Every port it names must be a write port of `attach`.

        For each behaviour the best write is solved as a convex problem (graft.solve.solve_write); a
        multinomial logistic regression on the language model's state then selects among
        {unrelated, about the expert, one class per behaviour}.  Call `fit` afterwards to train the reader."""
        from sklearn.linear_model import LogisticRegression
        if port is None:
            if len(self.write) != 1:
                raise ValueError("several write ports: say which one feeds the head with port=...")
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
            if "write" in bh:
                sc = float(bh.get("scale", 1.0)); w = {k: v for k, v in bh["write"].items() if not k.startswith("_")}
                missing = [k for k in w if k not in self.write]
                if missing:
                    raise ValueError(f"write for {name!r} names ports that are not write ports: {missing}")
                sw.extra[2 + j] = {k: (sc * d, sc * g_) for k, (d, g_) in w.items()}; info[name] = dict(given_write=True, scale=sc, ports=list(w))
                continue
            A = _solve.activations(self.socket.expert, port, bh["X"])
            if A.shape[1] != lin.in_features:
                raise ValueError(f"port {port!r} has {A.shape[1]} features but {head!r} takes {lin.in_features}")
            gain, offset, inf = _solve.solve_write(A, lin.weight, lin.bias, bh["targets"], mask=bh.get("mask"), max_gain=max_gain, **solve_kw)
            sw.gamma[2 + j] = gain; sw.delta[2 + j] = offset; info[name] = inf
            if log:
                log(f"solved write for {name!r}: loss {inf['loss_unsteered']:.3f} -> {inf['loss']:.3f}")
        unrelated = list(DEFAULT_UNRELATED if unrelated is None else unrelated)
        texts = [(t, 0) for t in unrelated] + [(t, 1) for t in list(questions) + list(native)]
        texts += [(t, 2 + j) for j, name in enumerate(names) for t in behaviours[name]["instructions"]]
        self.cache.warm_last([t for t, _ in texts])
        H = torch.stack([self.cache.last(t) for t, _ in texts])
        y = torch.tensor([c for _, c in texts])
        sw.norm.fit(H)
        clf, info["selector_C"] = _fit_selector(sw.norm(H).numpy(), y.numpy(), C)
        with torch.no_grad():
            W = torch.zeros(K, self.llm.d); b = torch.full((K,), -1e9)
            for r, c in enumerate(clf.classes_):
                W[c] = torch.tensor(clf.coef_[r], dtype=torch.float32); b[c] = float(clf.intercept_[r])
            sw.sel.weight.copy_(W); sw.sel.bias.copy_(b)
        self.core.writer = sw
        self.core.gate = SelectGate(sw)
        self.behaviours = names
        self._other_texts = unrelated + [t for name in names for t in behaviours[name]["instructions"]] + list(native)
        info["selector_train_accuracy"] = float((clf.predict(sw.norm(H).numpy()) == y.numpy()).mean())
        return info

    def _tap_features(self, caps):
        pool = getattr(self, "_pool", False)
        return torch.cat([caps[k].mean((2, 3)) if (pool and caps[k].dim() == 4) else caps[k].flatten(1) for k in self.read], 1)

    def fit_answers(self, questions: dict, other=None, C: float | None = None, l2=(1e-4, 1e-3, 1e-2, 1e-1, 1.0), pool: bool = False,
                    balanced: bool = False, log=print):
        """Reading without gradient descent (use instead of, or before, `fit`).

        questions : {name: dict(prompts=[str, ...], answers=[word, ...], X=inputs (N, ...),
                     labels=(N,) class indices or (N, k) target distributions over the k answers)}
                    With labels="output" the answer is the expert's own (possibly steered) arg-max and
                    `answers` gives one word per output; nothing is fitted for that question.  `labels`
                    may also be a function (expert_output (k,), x) -> answer index, for answers that are
                    computed from the expert's output (it is not stored by `save`).
        other     : prompts that are none of these questions (defaults to the unrelated prompts and
                    instructions given to `fit_steering`)
        l2        : penalty of the probes; a sequence is searched on a held-out fifth of the observations
                    (the probe is then refitted on all of them)
        pool      : average convolutional taps (B, C, H, W) over space before probing them
        balanced  : weight observations by inverse class frequency (for rare answers)

        Two convex fits: a multinomial logistic regression on the language model's state that names
        the question, and one on the expert's read taps per question that answers it.  At inference
        the answer is delivered as an offset on the first generated token's logits: a write at the
        language model's last layer, where the logits are affine in the write.  Closed gate or
        unrecognised question: nothing is added."""
        from sklearn.linear_model import LogisticRegression
        if not self.read:
            raise ValueError("fit_answers needs at least one read tap")
        names = list(questions)
        other = list(other if other is not None else getattr(self, "_other_texts", DEFAULT_UNRELATED))
        texts = [(t, 0) for t in other] + [(t, 1 + j) for j, n in enumerate(names) for t in questions[n]["prompts"]]
        self.cache.warm_last([t for t, _ in texts])
        H = torch.stack([self.cache.last(t) for t, _ in texts]); y = torch.tensor([c for _, c in texts])
        mu, sd = H.mean(0), H.std(0).clamp(min=1e-6)
        clf, C_used = _fit_selector(((H - mu) / sd).numpy(), y.numpy(), C)
        Wq = torch.zeros(1 + len(names), self.llm.d); bq = torch.full((1 + len(names),), -1e9)
        for r, c in enumerate(clf.classes_):
            Wq[c] = torch.tensor(clf.coef_[r], dtype=torch.float32); bq[c] = float(clf.intercept_[r])
        ans = dict(names=names, q_mu=mu, q_sd=sd, q_W=Wq, q_b=bq, tokens={}, words={}, probes={}, pool=bool(pool)); self._pool = bool(pool)
        grid = [float(l2)] if isinstance(l2, (int, float)) else [float(v) for v in l2]
        info = {"question_train_accuracy": float((clf.predict(((H - mu) / sd).numpy()) == y.numpy()).mean()), "question_C": C_used}
        for n in names:
            q = questions[n]
            ans["words"][n] = list(q["answers"]); ans["tokens"][n] = [self.llm.first_token(w) for w in q["answers"]]
            if len(set(ans["tokens"][n])) != len(q["answers"]):
                raise ValueError(f"answers of {n!r} do not start with distinct tokens")
            if isinstance(q["labels"], str) or callable(q["labels"]):
                ans["probes"][n] = q["labels"] if callable(q["labels"]) else None; continue
            with torch.no_grad():
                bs = int(getattr(self.socket.expert, "batch_size", 2048))
                Xf = torch.cat([self._tap_features(self.socket(q["X"][i:i + bs])[1]) for i in range(0, len(q["X"]), bs)])
            T = q["labels"]
            T = F.one_hot(T, len(q["answers"])).float() if T.dim() == 1 else T.float()
            fm, fs = Xf.mean(0), Xf.std(0).clamp(min=1e-6); Xs = (Xf - fm) / fs
            wt = torch.ones(len(T))
            if balanced:
                wt = (T / T.sum(0).clamp(min=1e-9)).sum(1); wt = wt * len(T) / wt.sum()
            def fit_probe(rows, lam, iters=200):
                Wp = torch.zeros(T.shape[1], Xs.shape[1], requires_grad=True); bp = torch.zeros(T.shape[1], requires_grad=True)
                opt = torch.optim.LBFGS([Wp, bp], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe"); Xr, Tr, wr = Xs[rows], T[rows], wt[rows]
                def closure():
                    opt.zero_grad(); loss = -(wr * (Tr * F.log_softmax(Xr @ Wp.T + bp, 1)).sum(1)).mean() + lam * (Wp ** 2).sum(); loss.backward(); return loss
                opt.step(closure)
                return Wp.detach(), bp.detach()
            lam = grid[0]
            if len(grid) > 1 and len(T) >= 50:
                perm = torch.randperm(len(T), generator=torch.Generator().manual_seed(0)); va, tr_ = perm[:len(T) // 5], perm[len(T) // 5:]; best = None
                for cand in grid:
                    Wc, bc = fit_probe(tr_, cand, iters=100)
                    score = float((wt[va] * (T[va] * F.log_softmax(Xs[va] @ Wc.T + bc, 1)).sum(1)).mean())
                    if best is None or score > best:
                        best, lam = score, cand
                    acc_va = float((wt[va] * (T[va].gather(1, (Xs[va] @ Wc.T + bc).argmax(1, keepdim=True)).squeeze(1) > 0).float()).sum() / wt[va].sum())
                    info.setdefault(n + "/held_out_accuracy_by_l2", {})[str(cand)] = acc_va
                info[n + "/l2"] = lam
            Wp, bp = fit_probe(torch.arange(len(T)), lam)
            ans["probes"][n] = dict(mu=fm, sd=fs, W=Wp, b=bp)
            info[n] = float((T.gather(1, (Xs @ Wp.T + bp).argmax(1, keepdim=True)) > 0).float().mean())
            if log:
                ho = info.get(n + "/held_out_accuracy_by_l2", {}).get(str(lam))
                log(f"answer probe for {n!r}: training accuracy {info[n]:.3f}" + ("" if ho is None else f", held-out {ho:.3f} at l2={lam:g}"))
        self.answers = ans
        return info

    def _answer(self, h, caps, y, x=None):
        """(question name, answer index, token id) for one prompt state, or None."""
        ans = getattr(self, "answers", None)
        if ans is None:
            return None
        c = int((((h - ans["q_mu"]) / ans["q_sd"]) @ ans["q_W"].T + ans["q_b"]).argmax(-1)[0])
        if c == 0:
            return None
        n = ans["names"][c - 1]; pr = ans["probes"][n]
        if callable(pr):
            k = int(pr(y[0], None if x is None else x[0]))
        elif pr is None:
            k = int(y[0, :len(ans["tokens"][n])].argmax())
        else:
            k = int((((self._tap_features(caps) - pr["mu"]) / pr["sd"]) @ pr["W"].T + pr["b"]).argmax(-1)[0])
        return n, k, ans["tokens"][n][k]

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
        if isinstance(self.core.writer, SelectWriter) and getattr(self, "behaviours", None) is not None:
            c = int(self.core.writer.choose(self.cache.last(prompt)[None])[0])
            res["selected"] = (["unrelated", "about the expert"] + list(self.behaviours))[c]
        if "logits" in out:
            res["logits"] = out["logits"][0]
            if res["gate_open"] and getattr(self, "answers", None) is not None:
                h = self.cache.last(prompt)[None]
                y, caps = self.core.socket(xb[:1], self.core.writer(h) if self.core.writer is not None else None)
                a = self._answer(h, caps, y, xb)
                if a is not None:
                    res["question"], res["answer"] = a[0], self.answers["words"][a[0]][a[1]]
                    res["logits"] = res["logits"].clone(); res["logits"][a[2]] = res["logits"].max() + 10.0
            res["next_token"] = self.llm.tok.decode([int(res["logits"].argmax())])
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
            h = hidden[:, -1].float()
            g = torch.ones(1)
            if core.gate is not None:
                g, _ = core.gate(h, "hard")
            if float(g[0]) == 0.0:
                return None                      # closed: the language model is not touched
            state["open"] = True
            mods = core.writer(h) if core.writer is not None else None
            y, caps = core.socket(xb, mods)
            state["expert_out"] = y[0]
            state["answer"] = self._answer(h, caps, y, xb)
            if core.reader is None:
                return None
            hidden = hidden.clone()
            hidden[:, -1] = (h + core.reader(h[:, None], caps)[:, 0]).to(hidden.dtype)
            if args:
                return (hidden,) + tuple(args[1:]), kwargs
            kwargs["hidden_states"] = hidden
            return args, kwargs

        handle = llm._all_layers[llm.layer].register_forward_pre_hook(pre_hook, with_kwargs=True)
        try:
            ids = llm.tok(llm.format(prompt), return_tensors="pt", add_special_tokens=False).input_ids
            n_prompt = ids.shape[1]

            def first_token(input_ids, scores):      # the answer, as an offset on the logits of the reply's first token(s)
                j = input_ids.shape[1] - n_prompt
                if state.get("answer") is not None:
                    if "ids" not in state:           # every token of the answer word and a full stop, so that the word is neither cut nor continued
                        word = self.answers["words"][state["answer"][0]][state["answer"][1]]
                        state["ids"] = llm.tok(word, add_special_tokens=False).input_ids + llm.tok(".", add_special_tokens=False).input_ids[:1]
                    if j < len(state["ids"]):
                        scores = scores.clone(); scores[:, state["ids"][j]] = scores.max() + 10.0
                return scores
            out = llm.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens, do_sample=False,
                                     pad_token_id=llm.tok.eos_token_id, logits_processor=[first_token])
        finally:
            handle.remove()
        if state["expert_out"] is None:        # closed gate: the expert still acts, unsteered
            state["expert_out"] = core.socket(xb)[0][0]
        new = out[0, ids.shape[1]:]
        res = dict(text=llm.tok.decode(new, skip_special_tokens=True), tokens=new.tolist(), gate_open=state["open"], expert_output=state["expert_out"])
        if state.get("answer") is not None:
            res["question"], res["answer"] = state["answer"][0], self.answers["words"][state["answer"][0]][state["answer"][1]]
        return res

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
        extra = self.core.writer.extra if isinstance(self.core.writer, SelectWriter) else None
        torch.save(dict(bridge=self.state_dict(), read=self.read, write=self.write, llm=self.llm.name, layer=self.llm.layer, select=sel, extra=extra,
                        select_port=(self.core.writer.port if sel is not None else None),
                        answers=self._answers_for_save(), behaviours=getattr(self, "behaviours", None)), path)

    def _answers_for_save(self):
        ans = getattr(self, "answers", None)
        if ans is None:
            return None
        return dict(ans, probes={k: (None if callable(v) else v) for k, v in ans["probes"].items()})

    def load(self, path: str):
        ck = torch.load(path)
        assert ck["read"] == self.read and ck["write"] == self.write, "bridge was trained for different ports"
        assert ck["layer"] == self.llm.layer, "bridge was trained at a different block"
        if ck.get("select") is not None:
            self.core.writer = SelectWriter(self.llm.d, ck.get("select_port") or self.write[0], ck["select"][1], ck["select"][0])
            self.core.writer.extra = ck.get("extra") or {}
            self.core.gate = SelectGate(self.core.writer)
        for k, m in (("writer", self.core.writer), ("reader", self.core.reader), ("gate", self.core.gate)):
            if m is not None:
                m.load_state_dict(ck["bridge"][k])
        if ck.get("answers") is not None:
            self.answers = ck["answers"]; self._pool = bool(ck["answers"].get("pool", False))
        if ck.get("behaviours") is not None:
            self.behaviours = ck["behaviours"]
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
