"""Steering a frozen network at the layer before its linear head, without gradient training.

The logits after the write  a -> (1 + gain) * a + offset  are  W ((1 + gain) * a + offset) + b,
which is affine in (gain, offset).  Cross-entropy to any target distribution is convex in the logits,
so the best write for a behaviour is the solution of a convex problem (paper, Proposition 5;
Lean: write_dataset_objective_convex).  `solve_write` finds it; `reversal_write` is the closed form
that makes the network prefer what it ranked last.

    import graft
    A = graft.solve.activations(expert, "body", X)             # activations feeding the head
    gain, offset, info = graft.solve.solve_write(A, expert.head.weight, expert.head.bias, targets)
    y = graft.solve.apply_write(expert, "body", X, gain, offset)   # steered outputs
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def activations(expert: torch.nn.Module, port: str, X: torch.Tensor, batch: int = 4096) -> torch.Tensor:
    """Output of the sub-module `port` on inputs X (first element if the module returns a tuple)."""
    store = {}
    mod = dict(expert.named_modules())[port]
    h = mod.register_forward_hook(lambda m, i, o: store.__setitem__("a", (o[0] if isinstance(o, (tuple, list)) else o).detach()))
    out = []
    try:
        for i in range(0, len(X), batch):
            expert(X[i:i + batch]); out.append(store["a"].flatten(1))
    finally:
        h.remove()
    return torch.cat(out)


def solve_write(A: torch.Tensor, W: torch.Tensor, b: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor | None = None,
                gain: bool = True, offset: bool = False, max_gain: float | None = 3.0, max_offset: float | None = None,
                iters: int = 1000, l2: float = 0.0, dtype=torch.double):
    """Globally optimal last-layer write.

    A (N, n) activations feeding the head; W (k, n), b (k,) the frozen head; targets (N, k) rows are
    target distributions over outputs; mask (N, k) bool marks outputs that may be chosen.
    Returns (gain (n,), offset (n,), info).  Offsets can only shift the logits by a vector in the range
    of W, the same for every input, so they are off by default.  `l2` adds l2 * (|gain|^2 + |offset|^2) to the
    objective (still convex; useful when the targets are sampled moves rather than distributions); pass
    dtype=torch.float32 for large problems."""
    from scipy.optimize import minimize
    A, W, b, T = A.to(dtype), W.detach().to(dtype), b.detach().to(dtype), targets.to(dtype)
    n = A.shape[1]
    parts = [("gain", gain, max_gain), ("offset", offset, max_offset)]
    size = n * sum(1 for _, on, _ in parts if on)
    if size == 0:
        raise ValueError("enable gain or offset")

    def unpack(v):
        g = v[:n] if gain else torch.zeros(n, dtype=dtype)
        d = v[-n:] if offset else torch.zeros(n, dtype=dtype)
        return g, d

    def logits(g, d):
        z = (A * (1 + g) + d) @ W.T + b
        return z if mask is None else z.masked_fill(~mask, -1e9)

    def fun(v):
        v = torch.tensor(v, dtype=dtype, requires_grad=True)
        loss = -(T * F.log_softmax(logits(*unpack(v)), 1).clamp(min=-30)).sum(1).mean() + l2 * (v ** 2).sum()
        loss.backward()
        return float(loss.detach()), v.grad.double().numpy()

    bounds = []
    for _, on, mx in parts:
        if on:
            bounds += [(None, None) if mx is None else (-mx, mx)] * n
    r = minimize(fun, np.zeros(size), jac=True, method="L-BFGS-B", bounds=bounds,
                 options=dict(maxiter=iters, maxfun=2 * iters, ftol=1e-12, gtol=1e-7, maxcor=30))
    g, d = unpack(torch.tensor(r.x, dtype=dtype))
    with torch.no_grad():
        base = float(-(T * F.log_softmax(logits(torch.zeros(n, dtype=dtype), torch.zeros(n, dtype=dtype)), 1).clamp(min=-30)).sum(1).mean())
    return g.float(), d.float(), dict(loss=float(r.fun), loss_unsteered=base, iterations=int(r.nit), converged=bool(r.success))


def reversal_write(W: torch.Tensor, b: torch.Tensor):
    """Closed form: gain -2 and an offset with W offset = -2 b turn logits y into -y on every input
    (exact when b lies in the range of W; otherwise the least-squares offset is returned and `residual`
    says how far off it is)."""
    W, b = W.detach().double(), b.detach().double()
    off = torch.linalg.lstsq(W, (-2 * b)[:, None]).solution[:, 0]
    return torch.full((W.shape[1],), -2.0), off.float(), dict(residual=float((W @ off + 2 * b).norm()))


@torch.no_grad()
def apply_write(expert: torch.nn.Module, port: str, X: torch.Tensor, gain: torch.Tensor, offset: torch.Tensor | None = None):
    """Run the expert with the write applied at `port`."""
    mod = dict(expert.named_modules())[port]

    def hook(m, i, o):
        first = o[0] if isinstance(o, (tuple, list)) else o
        new = first * (1 + gain.view(1, *first.shape[1:])) + (0 if offset is None else offset.view(1, *first.shape[1:]))
        return (new,) + tuple(o[1:]) if isinstance(o, (tuple, list)) else new

    h = mod.register_forward_hook(hook)
    try:
        return expert(X)
    finally:
        h.remove()


def fit_port_write(expert: torch.nn.Module, ports: list[str], X: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor | None = None,
                   epochs: int = 8, lr: float = 3e-3, batch: int = 256, seed: int = 0, log=None) -> dict:
    """A small write BELOW the last layer: one gain and one offset per channel at each named port
    (per feature for a flat port), fitted by Adam through the frozen expert only; no language model is
    involved.  X (N, ...) inputs, targets (N, k) target distributions over the expert's outputs, mask
    (N, k) bool marks outputs that may be chosen.  Returns {port: (offset, gain)}, shaped to broadcast
    over the port's output, in the form `Grafted.fit_steering(..., write=...)` takes.

    Unlike `solve_write` this objective is NOT convex and nothing guarantees an optimum.  Use it for
    behaviours that the layer feeding the head cannot express (paper, playing strength on Maia)."""
    mods = dict(expert.named_modules()); par = {}; shapes = {}
    def probe(name):
        def hook(m, i, o):
            shapes[name] = (o[0] if isinstance(o, (tuple, list)) else o).shape
        return hook
    hs = [mods[n].register_forward_hook(probe(n)) for n in ports]
    with torch.no_grad():
        expert(X[:2])
    for h in hs: h.remove()
    def bshape(sh):                                     # (B,C,H,W) -> (1,C,1,1);  (B,N,C) -> (1,1,C);  (B,D) -> (1,D)
        return (1, sh[1], 1, 1) if len(sh) == 4 else ((1, 1, sh[2]) if len(sh) == 3 else (1, sh[1]))
    torch.manual_seed(seed)
    for n in ports:
        par[n] = (torch.zeros(bshape(shapes[n]), requires_grad=True), torch.zeros(bshape(shapes[n]), requires_grad=True))   # offset, gain
    def write(name):
        def hook(m, i, o):
            d, g = par[name]
            if isinstance(o, (tuple, list)):
                return (o[0] * (1 + g) + d,) + tuple(o[1:])
            return o * (1 + g) + d
        return hook
    hs = [mods[n].register_forward_hook(write(n)) for n in ports]
    was_training = expert.training; expert.eval()
    opt = torch.optim.Adam([t for pair in par.values() for t in pair], lr=lr); N = len(X); steps = epochs * max(1, N // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1); first = last = None; k = 0
    try:
        for ep in range(epochs):
            perm = torch.randperm(N); run = 0.0; nb = 0
            for i in range(0, N - batch + 1, batch) if N >= batch else [0]:
                idx = perm[i:i + batch]; z = expert(X[idx])
                if mask is not None:
                    z = z.masked_fill(~mask[idx], -1e9)
                loss = -(targets[idx] * F.log_softmax(z, 1).clamp(min=-50)).sum(1).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                if k < steps - 1: sched.step()
                k += 1; lv = float(loss.detach()); run += lv; nb += 1; first = lv if first is None else first
            last = run / max(nb, 1)
            if log: log(f"port write epoch {ep + 1}/{epochs} loss {last:.4f}")
    finally:
        for h in hs: h.remove()
        expert.train(was_training)
    out = {n: (d.detach(), g.detach()) for n, (d, g) in par.items()}
    out["_info"] = dict(loss_first_batch=first, loss_last_epoch=last, n_params=sum(d.numel() + g.numel() for d, g in par.values()), convex=False)
    return out
