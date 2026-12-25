"""PyTorch port of the public DRC(3,3) Sokoban agent (flax checkpoint) and a numpy Sokoban. Pilot code only."""
import sys
import numpy as np
import torch
import torch.nn.functional as F


def load_params(path, pylib):
    sys.path.insert(0, pylib)
    import msgpack

    def ext_hook(code, data):
        if code == 1:
            shape, dtype, buf = msgpack.unpackb(data, raw=False)
            return np.frombuffer(buf, dtype=np.dtype(dtype)).reshape(shape)
        return msgpack.ExtType(code, data)

    obj = msgpack.unpackb(open(path, "rb").read(), ext_hook=ext_hook, raw=False, strict_map_key=False)
    return obj["params"]["params"]


def _k(a):  # HWIO (leading learner dim) -> OIHW
    return torch.tensor(np.array(a[0])).permute(3, 2, 0, 1).contiguous()


class DRC:
    def __init__(self, params=None, n_layers=3, ticks=3, random_like=None, seed=0):
        p = params
        net = p["network_params"]
        self.D, self.N = n_layers, ticks
        self.emb = [(_k(net[f"conv_list_{i}"]["kernel"]), torch.tensor(np.array(net[f"conv_list_{i}"]["bias"][0]))) for i in range(2)]
        self.cells = []
        for d in range(n_layers):
            c = net[f"cell_list_{d}"]
            self.cells.append(dict(ih=_k(c["ih"]["kernel"]), ihb=torch.tensor(np.array(c["ih"]["bias"][0])), hh=_k(c["hh"]["kernel"]),
                                   fence=_k(c["fence"]["kernel"]), proj=torch.tensor(np.array(c["project"][0]))))
        self.Wd = torch.tensor(np.array(net["dense_list_0"]["kernel"][0])).T.contiguous()
        self.bd = torch.tensor(np.array(net["dense_list_0"]["bias"][0]))
        self.Wa = torch.tensor(np.array(p["actor_params"]["Output"]["kernel"][0])).T.contiguous()
        self.ba = torch.tensor(np.array(p["actor_params"]["Output"]["bias"][0]))
        self.Wc = torch.tensor(np.array(p["critic_params"]["Output"]["kernel"][0])).T.contiguous()
        self.bc = torch.tensor(np.array(p["critic_params"]["Output"]["bias"][0]))
        if random_like:  # untrained control: same shapes, re-drawn weights with matched per-tensor scale
            g = torch.Generator().manual_seed(seed)
            def rnd(t):
                return torch.randn(t.shape, generator=g) * t.std()
            self.emb = [(rnd(k), torch.zeros_like(b)) for k, b in self.emb]
            for c in self.cells:
                for n in ("ih", "hh", "fence", "proj"):
                    c[n] = rnd(c[n])
                c["ihb"] = torch.zeros_like(c["ihb"])
        fence = torch.ones(1, 1, 12, 12)
        fence[:, :, 1:-1, 1:-1] = 0
        for c in self.cells:
            c["fence_out"] = F.conv2d(fence, c["fence"])  # (1,128,10,10)

    def init(self, B):
        return [(torch.zeros(B, 32, 10, 10), torch.zeros(B, 32, 10, 10)) for _ in range(self.D)]  # (c, h)

    def embed(self, obs):  # obs float (B,3,10,10) in [0,1]
        x = obs
        for k, b in self.emb:
            x = F.conv2d(F.pad(x, (1, 2, 1, 2)), k, b)
        return x

    @torch.no_grad()
    def step(self, carry, obs):
        e = self.embed(obs)
        carry = list(carry)
        for _ in range(self.N):
            prev = carry[-1][1]
            for d, cl in enumerate(self.cells):
                c, h = carry[d]
                pooled = cl["proj"][0][None, :] * h.amax((2, 3)) + cl["proj"][1][None, :] * h.mean((2, 3))
                inp = torch.cat([e, prev, pooled[:, :, None, None].expand(-1, -1, 10, 10)], 1)
                g = F.conv2d(inp, cl["ih"], cl["ihb"], padding=1) + F.conv2d(h, cl["hh"], padding=1) + cl["fence_out"]
                i, j, f, o = g.chunk(4, 1)
                c = c * torch.sigmoid(f) + torch.tanh(i) * torch.sigmoid(j)
                h = torch.tanh(c) * torch.tanh(o)
                carry[d] = (c, h)
                prev = h
        pre = carry[-1][1] + e
        z = torch.relu(pre.permute(0, 2, 3, 1).reshape(pre.shape[0], -1) @ self.Wd.T + self.bd)
        logits = z @ self.Wa.T + self.ba
        value = z @ self.Wc.T + self.bc
        return carry, logits, value[:, 0], z


# ---------------- Sokoban (same rules, colours and action order as the reference environment) -------------
WALL, EMPTY, TARGET, BOXT, BOX, PLAYER, PLAYERT = range(7)
COL = np.array([[0, 0, 0], [243, 248, 238], [254, 126, 125], [254, 95, 56], [142, 121, 56], [160, 212, 56], [219, 212, 56]], dtype=np.float32) / 255.0
DXY = [(0, -1), (0, 1), (-1, 0), (1, 0)]  # up, down, left, right as (dx, dy)
CH = {"#": WALL, " ": EMPTY, ".": TARGET, "$": BOX, "@": PLAYER, "*": BOXT, "+": PLAYERT}


def load_levels(path):
    levels, cur = [], []
    for line in open(path):
        line = line.rstrip("\n")
        if line.startswith(";"):
            if cur:
                levels.append(cur)
            cur = []
        elif line:
            cur.append([CH[ch] for ch in line])
    if cur:
        levels.append(cur)
    return np.array(levels, dtype=np.int8)  # (n,10,10) indexed [y,x]


def render(w):  # (B,10,10) -> float (B,3,10,10)
    return torch.tensor(COL[w]).permute(0, 3, 1, 2).contiguous()


def step_env(w, a):
    """w (10,10) int8 modified in place; returns (moved_box_from(y,x) or None, direction)."""
    ys, xs = np.where((w == PLAYER) | (w == PLAYERT))
    y, x = int(ys[0]), int(xs[0])
    dx, dy = DXY[a]
    def at(i):
        yy, xx = y + dy * i, x + dx * i
        return WALL if not (0 <= yy < 10 and 0 <= xx < 10) else int(w[yy, xx])
    ar = [at(0), at(1), at(2)]
    box_moves = ar[1] in (BOX, BOXT) and ar[2] in (EMPTY, TARGET)
    moves = ar[1] in (EMPTY, TARGET) or box_moves
    pushed = None
    if moves:
        ist = [t in (BOXT, TARGET, PLAYERT) for t in ar]
        w[y, x] = TARGET if ist[0] else EMPTY
        w[y + dy, x + dx] = PLAYERT if ist[1] else PLAYER
        if box_moves:
            w[y + 2 * dy, x + 2 * dx] = BOXT if ist[2] else BOX
            pushed = (y + dy, x + dx)
    return pushed


def solved(w):
    return not (w == BOX).any()
