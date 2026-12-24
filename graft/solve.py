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
                iters: int = 1000):
    """Globally optimal last-layer write.

    A (N, n) activations feeding the head; W (k, n), b (k,) the frozen head; targets (N, k) rows are
    target distributions over outputs; mask (N, k) bool marks outputs that may be chosen.
    Returns (gain (n,), offset (n,), info).  Offsets can only shift the logits by a vector in the range
    of W, the same for every input, so they are off by default."""
    from scipy.optimize import minimize
    A, W, b, T = A.double(), W.detach().double(), b.detach().double(), targets.double()
    n = A.shape[1]
    parts = [("gain", gain, max_gain), ("offset", offset, max_offset)]
    size = n * sum(1 for _, on, _ in parts if on)
    if size == 0:
        raise ValueError("enable gain or offset")

    def unpack(v):
        g = v[:n] if gain else torch.zeros(n, dtype=torch.double)
        d = v[-n:] if offset else torch.zeros(n, dtype=torch.double)
        return g, d

    def logits(g, d):
        z = (A * (1 + g) + d) @ W.T + b
        return z if mask is None else z.masked_fill(~mask, -1e9)

    def fun(v):
        v = torch.tensor(v, dtype=torch.double, requires_grad=True)
        loss = -(T * F.log_softmax(logits(*unpack(v)), 1).clamp(min=-30)).sum(1).mean()
        loss.backward()
        return float(loss.detach()), v.grad.numpy()

    bounds = []
    for _, on, mx in parts:
        if on:
            bounds += [(None, None) if mx is None else (-mx, mx)] * n
    r = minimize(fun, np.zeros(size), jac=True, method="L-BFGS-B", bounds=bounds,
                 options=dict(maxiter=iters, maxfun=2 * iters, ftol=1e-12, gtol=1e-7, maxcor=30))
    g, d = unpack(torch.tensor(r.x, dtype=torch.double))
    with torch.no_grad():
        base = float(-(T * F.log_softmax(logits(torch.zeros(n, dtype=torch.double), torch.zeros(n, dtype=torch.double)), 1).clamp(min=-30)).sum(1).mean())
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
