"""Positions from public human games, by rating band, with the move the human played.

Source: Hugging Face dataset Lichess/standard-chess-games, February 2020 (after the Maia networks'
training period, so no net has seen these games).  As in the Maia paper: both players inside one 100-point
band, no bullet, positions from ply 10 on with at least 30 seconds on the mover's clock.  Up to four
positions per game; train/test split by game.  The nets are run with the real eight-position history.
Player names are not stored.   ->  data/chess_humans.npz"""
import sys, os, io, re, time, argparse, numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import chess, chess.pgn, pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from graft import chess_public as cp
ap = argparse.ArgumentParser(); ap.add_argument("--per_band", type=int, default=20000); ap.add_argument("--files", type=int, default=4)
ap.add_argument("--bands", type=int, nargs="+", default=[1100, 1500, 1900]); ap.add_argument("--suffix", default=""); ap.add_argument("--first_file", type=int, default=0)
args = ap.parse_args()
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
BANDS = args.bands; NETS = ["maia-1100", "maia-1500", "maia-1900"]
rng = np.random.RandomState(0)


def piece_planes(board, us):
    x = np.zeros((13, 8, 8), dtype=np.float32)
    for sq, piece in board.piece_map().items():
        if us == chess.BLACK: sq = chess.square_mirror(sq)
        x[(piece.piece_type - 1) + (0 if piece.color == us else 6), sq // 8, sq % 8] = 1
    if board.is_repetition(2): x[12] = 1
    return x


def planes_with_history(board):
    """lc0 classical 112 planes; `board` carries its move stack (at least 7 earlier positions)."""
    us, them = board.turn, not board.turn
    x = np.zeros((112, 8, 8), dtype=np.float32)
    b = board.copy()
    for k in range(8):
        x[13 * k:13 * k + 13] = piece_planes(b, us)
        if not b.move_stack: break
        b.pop()
    x[104] = board.has_queenside_castling_rights(us); x[105] = board.has_kingside_castling_rights(us)
    x[106] = board.has_queenside_castling_rights(them); x[107] = board.has_kingside_castling_rights(them)
    x[108] = us == chess.BLACK; x[109] = board.halfmove_clock; x[111] = 1
    return x


rows = {b: [] for b in BANDS}; n_games = {b: 0 for b in BANDS}; t0 = time.time(); gid = 0
for fi in range(args.first_file, args.first_file + args.files):
    if all(len(rows[b]) >= args.per_band for b in BANDS): break
    p = hf_hub_download("Lichess/standard-chess-games", f"data/year=2020/month=02/train-{fi:05d}-of-00168.parquet", repo_type="dataset")
    f = pq.ParquetFile(p)
    for rg in range(f.metadata.num_row_groups):
        t = f.read_row_group(rg, columns=["Event", "WhiteElo", "BlackElo", "Termination", "movetext"]).to_pydict()
        for ev, we, be, term, mt in zip(t["Event"], t["WhiteElo"], t["BlackElo"], t["Termination"], t["movetext"]):
            if not any(k in ev for k in ("Blitz", "Rapid", "Classical")) or term not in ("Normal", "Time forfeit"): continue
            try: we, be = int(we), int(be)
            except (TypeError, ValueError): continue
            band = next((b for b in BANDS if b <= we < b + 100 and b <= be < b + 100), None)
            if band is None or len(rows[band]) >= args.per_band or "%clk" not in mt: continue
            game = chess.pgn.read_game(io.StringIO(mt))
            if game is None: continue
            nodes = list(game.mainline())
            if len(nodes) < 20: continue
            cand = []
            for i, node in enumerate(nodes):
                if i < 10: continue
                prev = node.parent                                   # position before the move of `node`
                clk = nodes[i - 2].clock() if i >= 2 else None        # the mover's clock after their previous move
                if clk is None or clk < 30: continue
                if prev.board().legal_moves.count() < 2: continue
                cand.append(i)
            if not cand: continue
            gid += 1; n_games[band] += 1
            for i in rng.choice(cand, size=min(4, len(cand)), replace=False):
                board = nodes[i].parent.board()
                rows[band].append((gid, board.fen(), planes_with_history(board).astype(np.uint8), cp.move_to_index(board, nodes[i].move),
                                   np.packbits(cp.legal_mask([board])[0]), i))
        print(f"file {fi} group {rg}: " + ", ".join(f"{b}: {len(rows[b])}" for b in BANDS) + f"  {time.time() - t0:.0f}s", flush=True)
        if all(len(rows[b]) >= args.per_band for b in BANDS): break
allr = [(b,) + r for b in BANDS for r in rows[b][:args.per_band]]
band = np.array([r[0] for r in allr]); game = np.array([r[1] for r in allr]); fen = np.array([r[2] for r in allr])
X = np.stack([r[3] for r in allr]); assert X.dtype == np.uint8
move = np.array([r[4] for r in allr]); legal = np.stack([r[5] for r in allr]); ply = np.array([r[6] for r in allr])
del allr, rows
np.save(os.path.join(ROOT, "data", f"chess_humans{args.suffix}_planes.npy"), X)          # uint8 input planes, for writes below the last layer
if os.environ.get("PLANES_ONLY"):
    old = np.load(os.path.join(ROOT, "data", "chess_humans.npz")); assert (old["fen"] == fen).all() and (old["move"] == move).all(); print("planes saved; positions identical to the stored set", flush=True); sys.exit(0)
gsplit = {g: (0 if u < 0.6 else 2) for g, u in zip(sorted(set(game.tolist())), np.random.RandomState(1).rand(len(set(game.tolist()))))}
split = np.array([gsplit[g] for g in game.tolist()])
out = dict(band=band, game=game, fen=fen, move=move, legal_packed=legal, ply=ply, split=split, n_games=np.array([n_games[b] for b in BANDS]))
for name in NETS:
    net = cp.load_net(name); A = []
    with torch.no_grad():
        for i in range(0, len(X), 512):
            A.append(net(torch.from_numpy(X[i:i + 512].astype(np.float32)))["a"].numpy().astype(np.float16))
    out["a_" + name] = np.concatenate(A); W, b = cp.policy_head_linear(net); out["W_" + name] = W; out["b_" + name] = b
    top = np.concatenate([np.where(np.unpackbits(legal[i:i + 4096], axis=1)[:, :cp.N_POLICY].astype(bool),
                                   out["a_" + name][i:i + 4096].astype(np.float32) @ W.T + b, -1e9).argmax(1) for i in range(0, len(move), 4096)])
    print(name, "move-matching by band:", {int(bb): round(float((top == move)[band == bb].mean()), 4) for bb in BANDS}, flush=True)
np.savez(os.path.join(ROOT, "data", os.environ.get("HUMANS_OUT", f"chess_humans{args.suffix}.npz")), **out)
print("saved", len(band), "positions;", {int(b): int((band == b).sum()) for b in BANDS}, "games", n_games, f"{time.time() - t0:.0f}s")
