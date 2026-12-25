"""Gate experiment, step 1: sample puzzles, build every feature family.  See REGISTERED.md.
Rows are written in the order train (36000), validation (12000), test (12000)."""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(2)
import chess
import pyarrow.parquet as pq
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, ROOT)
from graft import chess_public as cp

PARQUET = "/tmp/claude-0/s/444555599426/scratchpad/puzzledata/rg0.parquet"
NTOT = int(os.environ.get("GATE_N", 60000)); FE = os.path.join(HERE, "feats"); os.makedirs(FE, exist_ok=True)
THEMES = ["crushing", "mate", "advantage", "fork", "kingsideAttack", "sacrifice", "advancedPawn", "defensiveMove", "pin", "discoveredAttack"]
t0 = time.time(); log = lambda *a: print(*a, f"[{time.time() - t0:.0f}s]", flush=True)

# ------------------------------------------------------------------ sample and split
t = pq.read_table(PARQUET)
rd = t["RatingDeviation"].to_numpy(); fen_all = t["FEN"].to_pylist()
ok = rd <= 100
seen = set(); uniq = np.zeros(len(fen_all), bool)
for i, f in enumerate(fen_all):
    if f not in seen: seen.add(f); uniq[i] = True
pool = np.nonzero(ok & uniq)[0]
rng = np.random.default_rng(0)
rows = rng.choice(pool, NTOT, replace=False)          # uniform sample, already in random order
ntr, nva = int(0.6 * NTOT), int(0.2 * NTOT)
split = np.r_[np.zeros(ntr, np.int8), np.ones(nva, np.int8), 2 * np.ones(NTOT - ntr - nva, np.int8)]
sub = t.take(rows)
fens, moves_s, rating, themes = sub["FEN"].to_pylist(), sub["Moves"].to_pylist(), sub["Rating"].to_numpy().astype(np.float32), sub["Themes"].to_pylist()
Y = np.array([[th in set(x) for th in THEMES] for x in themes], dtype=np.int8)
log("pool", len(pool), "sampled", NTOT, "theme rates", dict(zip(THEMES, Y.mean(0).round(4))))

# ------------------------------------------------------------------ nets
def fwd(net, x):
    h = F.relu(net.stem(x)); taps = []
    for i, blk in enumerate(net.blocks):
        h = blk(h)
        if i in net.tap_blocks: taps.append(h.mean((2, 3)))
    a = net.policy_feat(h); vh = net.value[:5](h)
    return dict(logits=net.policy_out(a), wdl=net.value[5](vh), hidden=torch.cat([a, h.flatten(1)] + taps + [vh], 1))

NAMES = ["maia-1100", "maia-1500", "maia-1900"]
nets = [cp.load_net(n) for n in NAMES]
assert all(n.tap_blocks == [1, 3, 5] for n in nets)
unt = cp.load_net("maia-1900"); torch.manual_seed(0)
for m_ in unt.modules():
    if hasattr(m_, "reset_parameters"): m_.reset_parameters()
unt.eval()

# from / to square of each policy index (mover-relative)
FROM = np.zeros((cp.N_POLICY, 64), np.float32); TO = np.zeros((cp.N_POLICY, 64), np.float32)
for i, m in enumerate(cp.POLICY_MOVES):
    FROM[i, chess.parse_square(m[:2])] = 1; TO[i, chess.parse_square(m[2:4])] = 1
FROM, TO = torch.from_numpy(FROM), torch.from_numpy(TO)
PT = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]

def move_desc(b, m):
    """capture, check, promotion, moved piece one-hot(6), captured piece one-hot(5) -> 14 numbers"""
    out = np.zeros(14, np.float32); cap = b.is_capture(m)
    out[0], out[1], out[2] = cap, b.gives_check(m), m.promotion is not None
    out[3 + b.piece_type_at(m.from_square) - 1] = 1
    if cap:
        ct = chess.PAWN if b.is_en_passant(m) else b.piece_type_at(m.to_square)
        out[9 + ct - 1] = 1
    return out

HD = 4096 + 4096 + 192 + 128
mm = lambda name, shape, dt: np.lib.format.open_memmap(os.path.join(FE, name), mode="w+", dtype=dt, shape=shape)
H_ = mm("H.npy", (NTOT, HD), np.float16); U_ = mm("U.npy", (NTOT, HD), np.float16)
LOG_ = mm("logits.npy", (NTOT, 3, cp.N_POLICY), np.float16); PR_ = mm("probs.npy", (NTOT, 3, cp.N_POLICY), np.float16)
LEG_ = mm("legal.npy", (NTOT, cp.N_POLICY), np.bool_)
blocks = dict(board=[], rule=[], net=[], shared=[], topmove=[], sol=[]); fen_after = []; bad = 0
legit_min = 1e9
B = 1000
for s in range(0, NTOT, B):
    e = min(s + B, NTOT); boards = []; X = np.zeros((e - s, 112, 8, 8), np.float32); mask = np.zeros((e - s, cp.N_POLICY), bool)
    board_f = np.zeros((e - s, 782), np.float32); rule_f = np.zeros((e - s, 14), np.float32); sol_f = np.zeros((e - s, 63), np.float32)
    idx_moves = []; sol_idx = np.zeros(e - s, np.int64)
    for j in range(e - s):
        mv = moves_s[s + j].split(); b = chess.Board(fens[s + j]); b.push_uci(mv[0]); boards.append(b); fen_after.append(b.fen())
        x = cp.planes(b); X[j] = x
        ep = np.zeros(8, np.float32)
        if b.ep_square is not None: ep[chess.square_file(b.ep_square)] = 1
        board_f[j] = np.r_[x[:12].ravel(), x[104:108, 0, 0], x[108, 0, 0], x[109, 0, 0] / 99.0, ep]
        lm = list(b.legal_moves); im = {}
        ncap = nchk = 0
        for m in lm:
            k = cp.move_to_index(b, m); im[k] = m; mask[j, k] = True
            ncap += b.is_capture(m); nchk += b.gives_check(m)
        idx_moves.append(im)
        us = b.turn
        rule_f[j] = [len(b.pieces(p, us)) for p in PT[:5]] + [len(b.pieces(p, not us)) for p in PT[:5]] + [b.is_check(), len(lm), ncap, nchk]
        # solution line statistics (N+ only)
        sol = mv[1:]; f = np.zeros(63, np.float32); f[0] = len(sol); f[1] = (len(sol) + 1) // 2
        bb = b.copy(stack=False); ncs = nks = nco = 0
        for q, u in enumerate(sol):
            m = chess.Move.from_uci(u)
            if m not in bb.legal_moves:                      # old-style castling notation etc.
                m = bb.parse_uci(u)
            if q == 0: sol_idx[j] = cp.move_to_index(bb, m)
            if q % 2 == 0:
                d = move_desc(bb, m); ncs += d[0]; nks += d[1]
                if q // 2 < 3: f[2 + 15 * (q // 2)] = 1; f[3 + 15 * (q // 2): 17 + 15 * (q // 2)] = d
            else:
                nco += bb.is_capture(m)
            bb.push(m)
        f[47], f[48], f[49], f[50] = ncs, nks, nco, bb.is_checkmate()
        sol_f[j] = f
    xt = torch.from_numpy(X); mt = torch.from_numpy(mask); net_f = []; ps = []; tops = []; top_f = np.zeros((e - s, 42), np.float32)
    with torch.no_grad():
        for n_i, net in enumerate(nets):
            o = fwd(net, xt); z = o["logits"]; legit_min = min(legit_min, float(z[mt].min()))
            zl = z.masked_fill(~mt, -30.0); p = F.softmax(z.masked_fill(~mt, -1e9), 1)
            ent = -(p * p.clamp(min=1e-12).log()).sum(1, keepdim=True); wp = F.softmax(o["wdl"], 1)
            net_f.append(torch.cat([p.topk(10, 1).values, ent, zl.max(1, keepdim=True).values, o["wdl"], wp, wp[:, :1] - wp[:, 2:], p @ FROM, p @ TO], 1))
            LOG_[s:e, n_i] = zl.numpy().astype(np.float16); PR_[s:e, n_i] = p.numpy().astype(np.float16); ps.append(p); tops.append(p.argmax(1))
            if n_i == 2: H_[s:e] = o["hidden"].numpy().astype(np.float16)
            for j in range(e - s):
                top_f[j, 14 * n_i: 14 * n_i + 14] = move_desc(boards[j], idx_moves[j][int(tops[-1][j])])
                pj = p[j]; ps_ = float(pj[sol_idx[j]])
                sol_f[j, 51 + 4 * n_i: 55 + 4 * n_i] = [ps_, np.log(ps_ + 1e-6), np.log1p(float((pj > ps_).sum())), float(int(tops[-1][j]) == sol_idx[j])]
        U_[s:e] = fwd(unt, xt)["hidden"].numpy().astype(np.float16)
    kl = lambda p, q: (p * (p.clamp(min=1e-9).log() - q.clamp(min=1e-9).log())).sum(1, keepdim=True)
    g = lambda p, i: p.gather(1, i[:, None])
    p11, p15, p19 = ps; a11, a15, a19 = tops
    shared = torch.cat([mt.sum(1, keepdim=True).float(), kl(p19, p11), kl(p19, p15), kl(p15, p11), kl(p11, p19), kl(p15, p19), kl(p11, p15),
                        (a11 == a15).float()[:, None], (a11 == a19).float()[:, None], (a15 == a19).float()[:, None],
                        g(p11, a15), g(p11, a19), g(p15, a11), g(p15, a19), g(p19, a11), g(p19, a15)], 1)
    LEG_[s:e] = mask
    blocks["board"].append(board_f); blocks["rule"].append(rule_f); blocks["net"].append(torch.cat(net_f, 1).numpy()); blocks["shared"].append(shared.numpy())
    blocks["topmove"].append(top_f); blocks["sol"].append(sol_f)
    if s % 5000 == 0: log("done", e, "min legal logit", round(legit_min, 2))
for a_ in (H_, U_, LOG_, PR_, LEG_): a_.flush()
blocks = {k: np.concatenate(v).astype(np.float32) for k, v in blocks.items()}
np.savez(os.path.join(FE, "small.npz"), rating=rating, Y=Y, split=split, rows=rows, **blocks)
json.dump(dict(themes=THEMES, n=NTOT, fen_after=fen_after, parquet=PARQUET, block_dims={k: int(v.shape[1]) for k, v in blocks.items()},
               hidden_dims=dict(a=4096, tower_final=4096, taps=192, value_hidden=128), min_legal_logit=legit_min), open(os.path.join(FE, "meta.json"), "w"))
log("saved", {k: v.shape for k, v in blocks.items()}, "min legal logit", legit_min)
