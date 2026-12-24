"""Build data/chess_public.npz: 60,000 distinct chess positions from the public Lichess
Stockfish-evaluation dataset, with the activations of three public frozen Maia policy nets
(the vector `a` that feeds each net's final linear policy map, W, b, pooled tower taps),
Stockfish labels and python-chess labels.  Deterministic; nothing is trained.

    OMP_NUM_THREADS=2 nice -n 10 python experiments/30_build_chess_public.py
"""
import json
import os
import sys

import chess
import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import HfFileSystem

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from graft import chess_public as cp  # noqa: E402

SEED = 0
N_NATURAL, N_MATE1 = 56_000, 4_000              # random sample + mate-in-one enrichment
NETS = ["maia-1100", "maia-1500", "maia-1900"]
DATA_REPO = "Lichess/chess-position-evaluations"
DATA_REV = "8c5285259fdbf3218bf2582de9775dd1378f520b"
N_FILES, N_SLICES = 22, 6                       # 6 row groups (~1M rows each) from 6 files
PER_SLICE, MATE1_PER_SLICE = 10_000, 750
MIN_DEPTH = 20                                 # keep positions whose deepest evaluation is >= 20
VALUE_CP = 150                                 # |cp| <= 150: roughly equal; forced mate: decided
PIECE_VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
PHASE_OPENING, PHASE_ENDGAME = 54, 26          # non-pawn material of both sides (start: 62)
PHASE_KEEP = (0.6, 1.0, 0.5)                   # sampling keep-probability: opening, middle, endgame
ROOT = os.path.join(os.path.dirname(__file__), "..")
CACHE = os.path.join(ROOT, "cache", "chess_public")
OUT = os.path.join(ROOT, "data", "chess_public.npz")


def read_slice(file_no, group_no):
    """One parquet row group of the evaluation dataset (cached locally), in batches of columns."""
    local = os.path.join(CACHE, "evals_%04d_%02d.parquet" % (file_no, group_no))
    if not os.path.exists(local):
        os.makedirs(CACHE, exist_ok=True)
        path = "datasets/%s@%s/data/data_%04d.parquet" % (DATA_REPO, DATA_REV, file_no)
        with HfFileSystem().open(path, "rb") as f:
            pq.write_table(pq.ParquetFile(f).read_row_group(group_no), local)
    for batch in pq.ParquetFile(local).iter_batches(batch_size=50_000):
        yield batch.to_pydict()


def deepest_per_fen(batches):
    """fen -> (depth, knodes, score, best move, cp, mate) of its deepest evaluation, best line.
    cp / mate are converted from White's point of view (dataset) to the side to move's."""
    best = {}
    for cols in batches:
        for fen, line, depth, knodes, cp_, mate in zip(*[cols[k] for k in ("fen", "line", "depth", "knodes", "cp", "mate")]):
            sign = 1 if fen.split()[1] == "w" else -1
            if mate is not None:
                mate *= sign
                score = (100_000 - abs(mate)) * (1 if mate > 0 else -1)
            elif cp_ is not None:
                cp_ *= sign
                score = cp_
            else:
                continue
            key = (depth, knodes, score)
            if fen not in best or key > best[fen][:3]:
                best[fen] = (depth, knodes, score, line.split()[0] if line else "", cp_ or 0, mate or 0)
    return best


def labels(board):
    """Facts about the position that the policy does not output (python-chess)."""
    us = board.turn
    legal = list(board.legal_moves)
    mat = {c: sum(v * len(board.pieces(p, c)) for p, v in PIECE_VALUE.items()) for c in (us, not us)}
    npm = sum(v * len(board.pieces(p, c)) for p, v in PIECE_VALUE.items() if p != chess.PAWN for c in (us, not us))
    mate1 = False
    for m in legal:
        if board.gives_check(m):
            board.push(m)
            mate1 = mate1 or board.is_checkmate()
            board.pop()
    diff = mat[us] - mat[not us]
    return dict(
        in_check=board.is_check(),
        capture_available=any(board.is_capture(m) for m in legal),
        check_available=any(board.gives_check(m) for m in legal),
        mate_in_one=mate1,
        can_castle=board.has_castling_rights(us),
        material_diff=diff,
        material_class=1 + (diff >= 1) - (diff <= -1),             # 0 behind, 1 equal, 2 ahead
        npm_total=npm,
        phase=0 if npm >= PHASE_OPENING else (2 if npm <= PHASE_ENDGAME else 1),  # 0 open, 1 mid, 2 end
        n_legal=len(legal),
        n_pieces=len(board.piece_map()),
    )


def collect():
    """N distinct valid positions with >= 2 legal moves, in a fixed shuffled order: N_NATURAL
    sampled at random (thinned by phase so that middlegames dominate) plus N_MATE1 extra
    positions that Stockfish scores as mate in one for the mover (flagged `enriched`)."""
    rng = np.random.default_rng(SEED)
    files = sorted(rng.choice(N_FILES, N_SLICES, replace=False).tolist())
    groups = rng.integers(0, 40, N_SLICES).tolist()
    natural, mate1, seen = [], [], set()
    for file_no, group_no in zip(files, groups):
        best = deepest_per_fen(read_slice(file_no, group_no))
        fens = sorted(f for f, v in best.items() if v[0] >= MIN_DEPTH)
        fens = [fens[i] for i in rng.permutation(len(fens))]
        n_nat = n_m1 = 0
        for fen, u in zip(fens, rng.random(len(fens))):
            depth, _, _, uci, cp_, mate = best[fen]
            want_m1 = mate == 1 and n_m1 < MATE1_PER_SLICE
            key = " ".join(fen.split()[:2])                        # placement + side to move
            if key in seen or not (n_nat < PER_SLICE or want_m1):
                continue
            try:
                board = chess.Board(fen + " 0 1")
                move = board.parse_uci(uci) if uci else None       # raises if not legal
            except ValueError:
                continue
            if not board.is_valid() or board.legal_moves.count() < 2:
                continue
            row = dict(fen=fen, board=board, move=move, depth=depth, cp=cp_, mate=mate, lab=labels(board))
            if n_nat < PER_SLICE and u < PHASE_KEEP[row["lab"]["phase"]]:
                natural.append(row)
                n_nat += 1
            elif want_m1 and row["lab"]["mate_in_one"]:
                mate1.append(row)
                n_m1 += 1
            else:
                continue
            seen.add(key)
        print("file %04d row group %02d: %d fens, %d with depth >= %d, kept %d + %d mate-in-one"
              % (file_no, group_no, len(best), len(fens), MIN_DEPTH, n_nat, n_m1), flush=True)
    natural = [natural[i] for i in rng.permutation(len(natural))[:N_NATURAL]]
    mate1 = [dict(mate1[i], enriched=True) for i in rng.permutation(len(mate1))[:N_MATE1]]
    rows = natural + mate1
    return [rows[i] for i in rng.permutation(len(rows))], list(zip(files, groups))


def main():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    rows, slices = collect()
    n = len(rows)
    boards = [r["board"] for r in rows]
    out = {"fen": np.array([r["fen"] for r in rows])}              # 4 fields; clocks assumed "0 1"
    out["enriched"] = np.array([r.get("enriched", False) for r in rows])

    split = np.zeros(n, dtype=np.int8)                             # 0 train, 1 dev, 2 test
    split[int(0.7 * n):int(0.8 * n)] = 1
    split[int(0.8 * n):] = 2
    out["split"] = split

    mask = cp.legal_mask(boards)
    out["legal_packed"] = np.packbits(mask, axis=1)                # np.unpackbits(x, axis=1, count=1858)

    # Stockfish labels from the dataset, side to move's point of view
    cp_stm = np.array([r["cp"] for r in rows])
    mate = np.array([r["mate"] for r in rows])
    out["sf_cp"] = cp_stm.astype(np.int16)                         # 0 where a mate is forced
    out["sf_mate"] = mate.astype(np.int16)                         # +n: mover mates in n; 0: none
    out["sf_depth"] = np.array([r["depth"] for r in rows], dtype=np.uint8)
    win = (mate > 0) | ((mate == 0) & (cp_stm > VALUE_CP))
    lose = (mate < 0) | ((mate == 0) & (cp_stm < -VALUE_CP))
    out["sf_value_class"] = (1 + win.astype(int) - lose.astype(int)).astype(np.int8)  # 0 worse 1 equal 2 better
    out["sf_best"] = np.array([-1 if r["move"] is None else cp.move_to_index(r["board"], r["move"])
                               for r in rows], dtype=np.int16)

    for k in rows[0]["lab"]:                                       # python-chess labels
        v = np.array([r["lab"][k] for r in rows])
        out[k] = v if v.dtype == bool else v.astype(np.int8 if k == "material_diff" else np.uint8)

    tmp = []
    for name in NETS:
        key = name.replace("-", "")
        net = cp.load_net(name)
        tmp.append(os.path.join(CACHE, "a_%s.npy" % key))          # on disk: keeps memory small
        a = np.lib.format.open_memmap(tmp[-1], "w+", np.float16, (n, net.policy_out.conv.in_channels * 64))
        taps, wdl, top1 = [], [], []
        for i in range(0, n, 2000):
            res = cp.run(net, boards[i:i + 2000])
            a[i:i + 2000] = res["a"]
            taps.append(res["taps"].astype(np.float16))
            wdl.append(res["value"].astype(np.float16))
            top1.append(cp.masked(res["logits"], mask[i:i + 2000]).argmax(1).astype(np.int16))
        out["a_" + key] = a
        out["taps_" + key] = np.concatenate(taps)
        out["wdl_" + key] = np.concatenate(wdl)                    # raw win/draw/loss logits
        out["top1_" + key] = np.concatenate(top1)
        out["W_" + key], out["b_" + key] = cp.policy_head_linear(net)
        out["tap_blocks"] = np.array(net.tap_blocks)
        print(name, "done", flush=True)

    out["policy_moves"] = np.array(cp.POLICY_MOVES)
    out["meta"] = np.array(json.dumps(dict(
        seed=SEED, nets={k: cp.NETS[k] for k in NETS}, data_repo=DATA_REPO, data_rev=DATA_REV,
        slices=slices, min_depth=MIN_DEPTH, value_cp=VALUE_CP, history="repeat",
        phase_thresholds=[PHASE_OPENING, PHASE_ENDGAME], phase_keep=PHASE_KEEP)))
    np.savez_compressed(OUT, **out)
    print("wrote", OUT, "%.0f MB" % (os.path.getsize(OUT) / 1e6))
    for k, v in out.items():
        print("  %-18s %-16s %s" % (k, v.shape, v.dtype))
    del out
    for path in tmp:
        os.remove(path)


if __name__ == "__main__":
    main()
