"""The whole training-free graft on public components, run through the library.

Language model: a frozen Qwen2.5 (3B by default, bfloat16).  Expert: the frozen public Maia-1900 network.
Fitted:
  selector  : unrelated / question / full strength / beginner / club / aggressive / quiet   (graft.fit_steering; logistic regression)
  writes    : aggressive, quiet: last-layer gain and offset fitted to the net's own policy restricted to forcing / non-forcing moves
              (convex; stopped after 80 L-BFGS iterations, convergence flag recorded);
              beginner, club: ONE write inside the tower (gain and offset per channel after each block), fitted toward the public
              Maia-1100 by gradient descent through the expert only (not convex), applied at scale 1 and 0.5
  answers   : question classifier and one probe per question on the expert's taps   (graft.fit_answers)
Scored on prompts written by a separate model instance and never read by the authors (aggregates only), on
held-out positions, by calling the fused model: g(prompt, position) and g.generate(prompt, position).
-> results/chess_system_<llm>.json"""
import sys, os, json, time, argparse, numpy as np, torch, torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import chess, graft
from graft import chess_public as cp
ap = argparse.ArgumentParser(); ap.add_argument("--llm", default="Qwen/Qwen2.5-3B-Instruct"); ap.add_argument("--frac", type=float, default=0.7)
ap.add_argument("--C", type=float, default=1.0); ap.add_argument("--n_fit", type=int, default=8000); ap.add_argument("--n_probe", type=int, default=12000)
ap.add_argument("--q_positions", type=int, default=5); ap.add_argument("--deep_epochs", type=int, default=24); ap.add_argument("--reuse", action="store_true"); ap.add_argument("--n_unrelated_gen", type=int, default=60); ap.add_argument("--dtype", default="bfloat16")
args = ap.parse_args()
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4"))); torch.manual_seed(0); rs = np.random.RandomState(0)
log = lambda *a: print(*a, flush=True); short = args.llm.split("/")[-1]; T0 = time.time(); NEG = -1e9
J = lambda f: json.load(open(os.path.join(ROOT, "data", f)))
tr_p, bl_p = J("chess_prompts_train.json"), J("chess_prompts_blind.json")
norm = lambda t: "".join(c for c in t.lower() if c.isalnum() or c == " ").strip()
blind_norm = {norm(r["text"]) for m in bl_p["instructions"] for r in bl_p["instructions"][m]} | {norm(t) for v in bl_p["questions"].values() for t in v} | {norm(t) for v in bl_p["unrelated"].values() for t in v}
keep = lambda lst: [t for t in lst if norm(t) not in blind_norm]
INSTR = {m: keep([r["text"] for r in tr_p["instructions"][m]]) for m in tr_p["instructions"]}
QUEST = {q: keep(v) for q, v in tr_p["questions"].items()}; UNREL = keep([t for v in tr_p["unrelated"].values() for t in v])

# ---------------------------------------------------------------- positions
H = np.load(os.path.join(ROOT, "data", "chess_humans.npz")); HX = np.load(os.path.join(ROOT, "data", "chess_humans_planes.npy"), mmap_mode="r")
h_legal = torch.from_numpy(np.unpackbits(H["legal_packed"], axis=1)[:, :1858].astype(bool)); h_move = torch.from_numpy(H["move"]).long()
forcing = torch.from_numpy(np.unpackbits(np.load(os.path.join(ROOT, "data", "chess_humans_moves.npz"))["forcing_packed"], axis=1)[:, :1858].astype(bool))
h_tr = np.sort(rs.choice(np.nonzero(H["split"] == 0)[0], args.n_fit, replace=False)); h_te = np.nonzero(H["split"] == 2)[0]
planes_h = lambda idx: torch.from_numpy(np.asarray(HX[idx]).astype(np.float32))
def logits_of(r, idx):
    a = torch.from_numpy(H[f"a_maia-{r}"][idx].astype(np.float32)); return (a @ torch.from_numpy(H[f"W_maia-{r}"]).T + torch.from_numpy(H[f"b_maia-{r}"])).masked_fill(~h_legal[idx], NEG)
P = np.load(os.path.join(ROOT, "data", "chess_public.npz"), allow_pickle=True)
p_tr = np.sort(rs.choice(np.nonzero(P["split"] == 0)[0], args.n_probe, replace=False)); p_te = np.nonzero(P["split"] == 2)[0]
planes_p = lambda idx: torch.from_numpy(np.stack([cp.planes(chess.Board(str(f))) for f in P["fen"][idx]]))
LAB = {"value": (P["sf_value_class"], ["worse", "equal", "better"]), "mate1": (P["mate_in_one"], ["no", "yes"]), "capture": (P["capture_available"], ["no", "yes"]),
       "check": (P["in_check"], ["no", "yes"]), "material": (P["material_class"], ["behind", "level", "ahead"]), "phase": (P["phase"], ["opening", "middlegame", "endgame"])}
for k, (v, words) in LAB.items():
    v = v.astype(np.int64); LAB[k] = (torch.from_numpy(v - v.min()), words)
PIECES = ["pawn", "knight", "bishop", "rook", "queen", "king"]
FROM = torch.tensor([chess.parse_square(m[:2]) for m in cp.POLICY_MOVES])               # from-square of every policy index (mover's view)
def piece_of(y, x):
    """Kind of piece the expert's move moves: the best-scored move whose from-square holds one of the mover's pieces."""
    ours = x[:6].flatten(1)                                                              # (6, 64): planes are [rank, file] from the mover's side
    has = ours.sum(0)[FROM] > 0
    m = int(y.masked_fill(~has, NEG).argmax()); return int(ours[:, FROM[m]].argmax())

# ---------------------------------------------------------------- fit (convex problems only)
net = cp.LinearHeadNet("maia-1900")
BLOCKS = [f"tower.blocks.{i}" for i in range(len(net.tower.blocks))]
READ = ["tower.blocks.1", "tower.blocks.3", "tower.blocks.5"]                  # three blocks, averaged over the board (192 numbers)
g = graft.attach(args.llm, net, planes_h(h_tr[:64]), read=READ, write=BLOCKS + ["feat"], layer_frac=args.frac, dtype=getattr(torch, args.dtype))
res = dict(llm=args.llm, layer=g.llm.layer, n_layers=g.llm.n_layers, frac=args.frac, C=args.C, n_train_prompts=dict(instructions={m: len(v) for m, v in INSTR.items()}, questions={q: len(v) for q, v in QUEST.items()}, unrelated=len(UNREL)))
Xtr = planes_h(h_tr); lm = h_legal[h_tr]; z0 = logits_of(1900, h_tr); frc = forcing[h_tr] & lm; qui = ~forcing[h_tr] & lm
def restricted(s):
    ok = s.any(1) & (s != lm).any(1); return torch.where(ok[:, None], F.softmax(z0.masked_fill(~s, NEG), 1), F.softmax(z0, 1))
BEH = {"aggressive": restricted(frc), "quiet": restricted(qui)}
# strength: the last layer cannot express it (experiments/34), so these two behaviours use ONE write inside the tower, fitted once toward
# the public Maia-1100 by gradient descent through the expert only (not convex), and applied at full scale (beginner) or half scale (club)
ck_path = os.path.join(ROOT, "ckpt", f"chess_graft_{short}.pt"); prev_p = os.path.join(ROOT, "results", f"chess_system_{short}.json")
if args.reuse and os.path.exists(ck_path) and os.path.exists(prev_p):          # the selector and the writes do not depend on the reading part
    sv = torch.load(ck_path); from graft.bridge import SelectWriter, SelectGate
    assert sv["layer"] == g.llm.layer and sv["select_port"] == "feat"
    sw_ = SelectWriter(g.llm.d, "feat", sv["select"][1], sv["select"][0]); sw_.load_state_dict(sv["bridge"]["writer"]); sw_.extra = sv["extra"]
    g.core.writer = sw_; g.core.gate = SelectGate(sw_); g.behaviours = sv["behaviours"]
    prev = json.load(open(prev_p)); res.update({k: prev[k] for k in ("fit_port_write_seconds", "port_write_info", "fit_steering_seconds", "steering_info") if k in prev}); log("reused selector and writes")
else:
    t0 = time.time(); torch.manual_seed(0)
    wdeep = graft.solve.fit_port_write(net, BLOCKS, Xtr, F.softmax(logits_of(1100, h_tr), 1), mask=lm, epochs=args.deep_epochs, log=log)
    res["fit_port_write_seconds"] = time.time() - t0; res["port_write_info"] = wdeep["_info"]; t0 = time.time()
    beh = {"beginner": dict(instructions=INSTR["beginner"], write=wdeep, scale=1.0), "club": dict(instructions=INSTR["club"], write=wdeep, scale=0.5)}
    beh.update({m: dict(instructions=INSTR[m], X=Xtr, targets=T, mask=lm) for m, T in BEH.items()})
    info = g.fit_steering(beh, head="head", port="feat", questions=[t for v in QUEST.values() for t in v],
                          native=INSTR["full"], unrelated=UNREL, max_gain=None, C=args.C, log=log, offset=True, l2=1e-4, iters=80, dtype=torch.float32)
    res["fit_steering_seconds"] = time.time() - t0; res["steering_info"] = {k: v for k, v in info.items()}
    log(f"fit_steering {res['fit_steering_seconds']:.0f}s  selector train acc {info['selector_train_accuracy']:.3f}")
OTHER = UNREL + [t for v in INSTR.values() for t in v]
t0 = time.time(); Xp = planes_p(p_tr)
qs = {q: dict(prompts=QUEST[q], answers=LAB[q][1], X=Xp, labels=LAB[q][0][p_tr]) for q in LAB}
qs["piece"] = dict(prompts=QUEST["piece"], answers=PIECES, X=Xp[:1], labels=piece_of)
ainfo = g.fit_answers(qs, other=OTHER, C=args.C, pool=True, balanced=True, log=log); res["fit_answers_seconds"] = time.time() - t0; res["answers_info"] = ainfo
log(f"fit_answers {res['fit_answers_seconds']:.0f}s"); del Xtr, Xp
g.save(os.path.join(ROOT, "ckpt", f"chess_graft_{short}.pt"))
def dump():
    res["seconds"] = time.time() - T0; json.dump(res, open(os.path.join(ROOT, "results", f"chess_system_{short}.json"), "w"), indent=1)
dump()

# ---------------------------------------------------------------- what each write does (all held-out human positions; no language involved)
sw = g.core.writer; names = ["unrelated", "about the expert"] + list(g.behaviours)
A19 = torch.from_numpy(H["a_maia-1900"][h_te].astype(np.float32)); W19 = torch.from_numpy(H["W_maia-1900"]); b19 = torch.from_numpy(H["b_maia-1900"]); lt = h_legal[h_te]
tops = {r: logits_of(r, h_te).argmax(1) for r in (1100, 1500, 1900)}; band = torch.from_numpy(H["band"][h_te]); hm = h_move[h_te]
frc_t = forcing[h_te] & lt; ch = frc_t.any(1) & (frc_t != lt).any(1)
SF = np.load(os.path.join(ROOT, "data", "chess_humans_sf.npz")); sf_pos = {int(i): j for j, i in enumerate(SF["idx"])}; sf_rows = torch.tensor([sf_pos.get(int(i), -1) for i in h_te]); sf_cp = torch.from_numpy(np.clip(SF["cp"], -1000, 1000))
def behaviour_table(pick):
    r = {f"agree_maia{x}": float((pick == tops[x]).float().mean()) for x in tops}
    r.update({f"human_match_{b}": float((pick == hm)[band == b].float().mean()) for b in (1100, 1500, 1900)})
    r["forcing_rate_where_choice"] = float(frc_t.gather(1, pick[:, None]).squeeze(1)[ch].float().mean())
    ok = sf_rows >= 0; row = sf_cp[sf_rows[ok]]; r["cp_loss"] = float((torch.from_numpy(np.nanmax(row.numpy(), 1)) - row.gather(1, pick[ok][:, None]).squeeze(1)).mean())
    return r
res["writes"] = {}
@torch.no_grad()
def steered_top(c):
    mods = {sw.port: (sw.delta[c], sw.gamma[c])}; mods.update(sw.extra.get(c, {}))
    return torch.cat([g.core.socket(planes_h(h_te[i:i + 2048]), mods)[0] for i in range(0, len(h_te), 2048)]).masked_fill(~lt, NEG).argmax(1)
for c, name in enumerate(names):
    if c == 0: continue
    res["writes"]["full" if c == 1 else name] = behaviour_table(steered_top(c))
assert res["writes"]["full"]["agree_maia1900"] > 0.97, res["writes"]["full"]      # not exactly 1: the reference arg-max comes from activations stored in half precision
res["writes"]["rule: forcing"] = behaviour_table(torch.where(ch, logits_of(1900, h_te).masked_fill(~frc_t, NEG).argmax(1), tops[1900]))
res["writes"]["rule: non-forcing"] = behaviour_table(torch.where(ch, logits_of(1900, h_te).masked_fill(frc_t, NEG).argmax(1), tops[1900]))
res["writes"]["public net maia-1100"] = behaviour_table(tops[1100]); res["writes"]["public net maia-1500"] = behaviour_table(tops[1500])
for k, v in res["writes"].items(): log("write", k, {a: round(b, 3) for a, b in v.items()})
dump()

# ---------------------------------------------------------------- blind prompts through the fused model
def ci(v):
    v = np.asarray(v, float); return [float(np.percentile([v[rs.randint(0, len(v), len(v))].mean() for _ in range(2000)], q)) for q in (2.5, 97.5)]
WANT = {"beginner": "beginner", "club": "club", "full": "about the expert", "aggressive": "aggressive", "quiet": "quiet"}
x_any = planes_h(h_te[:1])[0]; rows = []; t0 = time.time()
for m in bl_p["instructions"]:
    for r in bl_p["instructions"][m]:
        out = g(r["text"], x_any); rows.append((m, r.get("style", "?"), out["selected"], out["gate_open"], "answer" in out))
sel_ok = np.array([s == WANT[m] for m, _, s, _, _ in rows])
res["instructions"] = dict(n=len(rows), right_write=float(sel_ok.mean()), right_write_ci=ci(sel_ok), seen_as_unrelated=float(np.mean([s == "unrelated" for _, _, s, _, _ in rows])),
                           answered_as_question=float(np.mean([a for *_, a in rows])),
                           by_behaviour={m: float(np.mean([s == WANT[mm] for mm, _, s, _, _ in rows if mm == m])) for m in WANT},
                           by_style={st: float(np.mean([s == WANT[mm] for mm, st2, s, _, _ in rows if st2 == st])) for st in sorted({r[1] for r in rows})},
                           confusion={m: {s: int(sum(1 for mm, _, ss, _, _ in rows if mm == m and ss == s)) for s in names} for m in WANT})
log("instructions", {k: v for k, v in res["instructions"].items() if not isinstance(v, dict)}, res["instructions"]["by_behaviour"], f"{time.time() - t0:.0f}s"); dump()
un = [(k, t) for k, v in bl_p["unrelated"].items() for t in v]; closed = []
for k, t in un:
    closed.append((k, not g(t, x_any)["gate_open"]))
res["unrelated"] = dict(n=len(un), closed=float(np.mean([c for _, c in closed])), closed_ci=ci([c for _, c in closed]), by_kind={k: float(np.mean([c for kk, c in closed if kk == k])) for k in bl_p["unrelated"]})
log("unrelated", res["unrelated"]); dump()
# questions: generated answers on held-out positions
t0 = time.time(); Q = {}; lat = []
for q, lst in bl_p["questions"].items():
    hits, opened, typed = [], [], []
    for t in lst:
        if q in LAB:                                                             # positions drawn so that every answer is equally likely
            lab_te = LAB[q][0][p_te].numpy(); idx = np.array([rs.choice(p_te[lab_te == c]) for c in rs.randint(0, len(LAB[q][1]), args.q_positions)])
        else:
            idx = rs.choice(p_te, args.q_positions, replace=False)
        Xq = planes_p(idx)
        for j, i in enumerate(idx):
            t1 = time.time(); out = g.generate(t, Xq[j], max_new_tokens=2); lat.append(time.time() - t1)
            opened.append(out["gate_open"]); typed.append(out.get("question") == q)
            if q == "piece":
                b = chess.Board(str(P["fen"][i])); zz = out["expert_output"].masked_fill(~torch.from_numpy(cp.legal_mask([b])[0]), NEG)
                truth = PIECES[b.piece_at(cp.index_to_move(b, int(zz.argmax())).from_square).piece_type - 1]
            else:
                truth = LAB[q][1][int(LAB[q][0][i])]
            hits.append(out.get("answer") == truth and out["text"].strip().lower().startswith(truth[:3]))
    Q[q] = dict(n=len(hits), correct=float(np.mean(hits)), correct_ci=ci(hits), gate_open=float(np.mean(opened)), question_recognised=float(np.mean(typed)))
    log("question", q, Q[q], f"{time.time() - t0:.0f}s")
res["questions"] = Q; res["questions_all"] = dict(correct=float(np.mean([v["correct"] for v in Q.values()])), n=int(sum(v["n"] for v in Q.values())))
res["probe_accuracy_test"] = {}                                              # the probes alone, told which question is asked (balanced accuracy)
sub = np.sort(rs.choice(p_te, 4000, replace=False)); Xs_ = planes_p(sub)
with torch.no_grad():
    feats = torch.cat([g._tap_features(g.core.socket(Xs_[i:i + 1000])[1]) for i in range(0, len(sub), 1000)])
for q in LAB:
    pr = g.answers["probes"][q]; pred = (((feats - pr["mu"]) / pr["sd"]) @ pr["W"].T + pr["b"]).argmax(1); lab = LAB[q][0][sub]
    res["probe_accuracy_test"][q] = float(np.mean([float((pred[lab == c] == c).float().mean()) for c in range(len(LAB[q][1])) if (lab == c).any()]))
log("probes alone (balanced accuracy)", {k: round(v, 3) for k, v in res["probe_accuracy_test"].items()})
dump()
# closed gate: the reply is the base model's, token for token; and timing
same, tb, tg = [], [], []
for k, t in [un[i] for i in rs.choice(len(un), args.n_unrelated_gen, replace=False)]:
    t1 = time.time(); a = g.generate(t, x_any, max_new_tokens=12); tg.append(time.time() - t1)
    t1 = time.time(); b = g.base_generate(t, max_new_tokens=12); tb.append(time.time() - t1)
    if not a["gate_open"]: same.append(a["tokens"] == b["tokens"])
res["closed_gate_identical_replies"] = dict(n=len(same), identical=float(np.mean(same)) if same else None)
res["latency_seconds"] = dict(grafted_12_tokens_median=float(np.median(tg)), base_12_tokens_median=float(np.median(tb)), question_2_tokens_median=float(np.median(lat)))
t1 = time.time()
with torch.no_grad():
    for _ in range(20): net(x_any[None])
res["latency_seconds"]["expert_forward"] = (time.time() - t1) / 20
log("closed gate identical", res["closed_gate_identical_replies"], "latency", res["latency_seconds"]); dump(); log("done")
