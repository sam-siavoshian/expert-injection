"""Stockfish's evaluation of every legal move, for a sample of the held-out human positions.

Lets any policy on these positions be scored for strength (centipawn loss and loss of winning chances of the
move it plays).  Stockfish 16 (Ubuntu package), fixed depth, MultiPV = all legal moves, one thread.
    -> data/chess_humans_sf.npz : idx (rows of chess_humans.npz), cp (N, 1858) from the mover's side, NaN = illegal"""
import sys, os, time, argparse, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import chess, chess.engine
from graft import chess_public as cp_
ap = argparse.ArgumentParser(); ap.add_argument("--per_band", type=int, default=1000); ap.add_argument("--depth", type=int, default=10)
args = ap.parse_args()
Z = np.load(os.path.join(ROOT, "data", "chess_humans.npz"))
rs = np.random.RandomState(0); idx = []
for b in (1100, 1500, 1900):
    cand = np.nonzero((Z["band"] == b) & (Z["split"] == 2))[0]; idx += sorted(rs.choice(cand, size=min(args.per_band, len(cand)), replace=False).tolist())
out_p = os.path.join(ROOT, "data", "chess_humans_sf.npz")
done = {}
if os.path.exists(out_p):
    o = np.load(out_p); done = {int(i): c for i, c in zip(o["idx"], o["cp"])}
eng = chess.engine.SimpleEngine.popen_uci("/usr/games/stockfish"); eng.configure({"Threads": 1, "Hash": 64})
t0 = time.time()
def save():
    k = sorted(done); np.savez(out_p, idx=np.array(k), cp=np.stack([done[i] for i in k]).astype(np.float32), depth=args.depth)
for n, i in enumerate(idx):
    if i in done: continue
    board = chess.Board(str(Z["fen"][i])); row = np.full(1858, np.nan, dtype=np.float32)
    for info in eng.analyse(board, chess.engine.Limit(depth=args.depth), multipv=board.legal_moves.count()):
        row[cp_.move_to_index(board, info["pv"][0])] = info["score"].pov(board.turn).score(mate_score=10000)
    done[i] = row
    if n % 200 == 0:
        save(); print(f"{n}/{len(idx)}  {time.time() - t0:.0f}s", flush=True)
eng.quit(); save(); print("saved", len(done), f"{time.time() - t0:.0f}s")
