"""Public pretrained chess policy networks (Maia and other Leela-format nets) on CPU.

Everything here comes from public Hugging Face repos; nothing is trained.  The nets are lc0
"classical 112-plane" SE-ResNets.  Their policy head is NOT "vector -> fully connected":

    tower output (C,8,8) -> conv3x3(C->C) -> ReLU =: a   -> conv3x3(C->80) -> flatten(5120)
                                                          -> fixed gather of 1858 entries = logits

The last trainable layer is a convolution followed by a fixed index selection, i.e. a linear
map.  `a` is therefore the flattened (C*64,) post-ReLU activation and `policy_head_linear`
unrolls conv+gather into an explicit W (1858, C*64) and b (1858,) with logits = W @ a + b.

Move encoding: lc0 writes moves from the mover's point of view (board mirrored top-bottom for
Black), castling as king-takes-own-rook (e1h1 / e1a1), and a knight promotion as the plain
move without suffix (q / r / b promotions have their own indices).
"""
import chess
import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from onnx import numpy_helper

# name -> (Hugging Face repo, file, pinned revision)
NETS = {
    "maia-1100": ("lczerolens/maia-1100", "model.onnx", "71df746ad73737198bcc31accb3890c4375ea0d8"),
    "maia-1500": ("lczerolens/maia-1500", "model.onnx", "c71e8fac02d319dabd0e24ad270a8fa561f29b7d"),
    "maia-1900": ("lczerolens/maia-1900", "model.onnx", "73ccc2e94112b6903a770dd31361a672b6e53393"),
    # Self-play Leela nets with the same head form.  Their raw softmax puts only ~3% of its mass
    # on legal moves (consistent with lc0 training that leaves illegal moves out of the loss),
    # so always mask them.
    "t60-384x30": ("lczerolens/384x30-t60-3010", "model.onnx", "f56140d5657c46fac622718023a77cd3273ef531"),  # strong; a has 24576 dims
    "lc0-10-4238": ("lczerolens/lc0-10-4238", "model.onnx", "d2a609b936d9df8fa97f916e6cb1faadf5987a7e"),  # early, weak; 8192 dims
}
N_POLICY = 1858


# ----------------------------------------------------------------------------- move encoding
def _policy_moves():
    """The 1858 lc0 policy moves, in lc0 order: for each from-square (a1, b1, ..., h8) every
    queen-line or knight destination sorted by square index, then the 66 q/r/b promotions."""
    out = []
    for s in range(64):
        f, r = s % 8, s // 8
        for t in range(64):
            df, dr = abs(t % 8 - f), abs(t // 8 - r)
            if t != s and (df == 0 or dr == 0 or df == dr or {df, dr} == {1, 2}):
                out.append(chess.square_name(s) + chess.square_name(t))
    for f in range(8):
        for t in (f - 1, f, f + 1):
            if 0 <= t < 8:
                out += ["%s7%s8%s" % ("abcdefgh"[f], "abcdefgh"[t], p) for p in "qrb"]
    assert len(out) == N_POLICY
    return out


POLICY_MOVES = _policy_moves()
MOVE_INDEX = {m: i for i, m in enumerate(POLICY_MOVES)}


def move_to_index(board, move):
    """Policy index of a legal python-chess move, from the side to move's perspective."""
    a, b = move.from_square, move.to_square
    if board.is_castling(move):                      # king "captures" its own rook
        b = chess.square(7 if chess.square_file(b) > chess.square_file(a) else 0, chess.square_rank(a))
    if board.turn == chess.BLACK:
        a, b = chess.square_mirror(a), chess.square_mirror(b)
    promo = {chess.QUEEN: "q", chess.ROOK: "r", chess.BISHOP: "b"}.get(move.promotion, "")
    return MOVE_INDEX[chess.square_name(a) + chess.square_name(b) + promo]


def legal_index_map(board):
    """{policy index: legal chess.Move} for the position.  One index per legal move."""
    out = {move_to_index(board, m): m for m in board.legal_moves}
    assert len(out) == board.legal_moves.count()
    return out


def index_to_move(board, index):
    """The legal move with this policy index, or None if the index is not a legal move."""
    return legal_index_map(board).get(int(index))


def legal_mask(boards):
    """(B, 1858) bool array, True at the policy indices of legal moves."""
    mask = np.zeros((len(boards), N_POLICY), dtype=bool)
    for i, b in enumerate(boards):
        mask[i, [move_to_index(b, m) for m in b.legal_moves]] = True
    return mask


# ------------------------------------------------------------------------------ input planes
def _piece_planes(board):
    """(13,8,8): our P N B R Q K, their P N B R Q K, repetition (always 0: no game record).
    Index [rank, file] with rank 0 = the mover's own back rank."""
    us = board.turn
    x = np.zeros((13, 8, 8), dtype=np.float32)
    for sq, piece in board.piece_map().items():
        if us == chess.BLACK:
            sq = chess.square_mirror(sq)
        x[(piece.piece_type - 1) + (0 if piece.color == us else 6), sq // 8, sq % 8] = 1
    return x


def planes(board, history="repeat"):
    """lc0 classical 112-plane input for a position given without its game history.

    history="repeat" copies the current position into all 8 history slots, which is what the
    lc0 engine does by default for a position set from a FEN (history-fill = fen_only; in the
    copies a pawn that just made a double step is put back on its start square, as lc0 does).
    history="zeros" leaves slots 1..7 empty (what the nets saw at the first moves of a game).
    """
    x = np.zeros((112, 8, 8), dtype=np.float32)
    cur = _piece_planes(board)
    x[:13] = cur
    if history == "repeat":
        old = cur.copy()
        if board.ep_square is not None:              # undo the opponent's double pawn step
            f = chess.square_file(board.ep_square)
            old[6, 4, f], old[6, 6, f] = 0, 1
        x[13:104] = np.tile(old, (7, 1, 1))
    elif history != "zeros":
        raise ValueError(history)
    us, them = board.turn, not board.turn
    x[104] = board.has_queenside_castling_rights(us)
    x[105] = board.has_kingside_castling_rights(us)
    x[106] = board.has_queenside_castling_rights(them)
    x[107] = board.has_kingside_castling_rights(them)
    x[108] = us == chess.BLACK
    x[109] = board.halfmove_clock                    # raw count; the /99 is folded into weights
    x[111] = 1
    return x


# ----------------------------------------------------------------------------------- network
def _conv(w, b):
    c = nn.Conv2d(w.shape[1], w.shape[0], w.shape[2], padding=w.shape[2] // 2)
    c.weight.data, c.bias.data = torch.from_numpy(w.copy()), torch.from_numpy(b.copy())
    return c


def _linear(w, b):                                   # ONNX MatMul weight is (in, out)
    l = nn.Linear(*w.shape)
    l.weight.data, l.bias.data = torch.from_numpy(w.T.copy()), torch.from_numpy(b.copy())
    return l


class SEBlock(nn.Module):
    """lc0 residual block: conv-relu-conv, squeeze-excitation (gain and offset), skip, relu."""

    def __init__(self, P, p):
        super().__init__()
        self.c1 = _conv(P[p + "conv1/w/kernel"], P[p + "conv1/w/bias"])
        self.c2 = _conv(P[p + "conv2/w/kernel"], P[p + "conv2/w/bias"])
        self.se1 = _linear(P[p + "conv2/se/matmul1/w"], P[p + "conv2/se/add1/w"])
        self.se2 = _linear(P[p + "conv2/se/matmul2/w"], P[p + "conv2/se/add2/w"])

    def forward(self, x):
        y = self.c2(F.relu(self.c1(x)))
        gain, offset = self.se2(F.relu(self.se1(y.mean((2, 3))))).chunk(2, dim=1)
        return F.relu(torch.sigmoid(gain)[:, :, None, None] * y + offset[:, :, None, None] + x)


class PolicyOut(nn.Module):
    """The final linear map of the policy head: a (B, C*64) -> conv3x3 -> 80x64 -> 1858."""

    def __init__(self, conv, table):
        super().__init__()
        self.conv = conv
        self.register_buffer("table", torch.from_numpy(table.astype(np.int64)))

    def forward(self, a):
        return self.conv(a.view(len(a), -1, 8, 8)).flatten(1)[:, self.table]


class LeelaNet(nn.Module):
    """A Leela-format SE-ResNet with a convolutional policy head, rebuilt from the ONNX weights.
    `policy_feat` outputs the vector `a`; `policy_out` is the final linear map (hook either)."""

    def __init__(self, P):
        super().__init__()
        n_blocks = len({k.split("/")[1] for k in P if k.startswith("/block")})
        self.stem = _conv(P["/inputconv/w/kernel"], P["/inputconv/w/bias"])
        self.blocks = nn.ModuleList(SEBlock(P, "/block%d/" % i) for i in range(n_blocks))
        self.policy_feat = nn.Sequential(
            _conv(P["/policy/conv1/w/kernel"], P["/policy/conv1/w/bias"]), nn.ReLU(), nn.Flatten())
        self.policy_out = PolicyOut(
            _conv(P["/policy/conv2/w/kernel"], P["/policy/conv2/w/bias"]), P["/const/mapping_table"])
        self.value = nn.Sequential(
            _conv(P["/value/conv/w/kernel"], P["/value/conv/w/bias"]), nn.ReLU(), nn.Flatten(),
            _linear(P["/value/dense1/matmul/w"], P["/value/dense1/add/w"]), nn.ReLU(),
            _linear(P["/value/dense2/matmul/w"], P["/value/dense2/add/w"]))
        n = n_blocks                                 # read taps: three blocks spread over the tower
        self.tap_blocks = sorted({max(n // 3 - 1, 0), max(2 * n // 3 - 1, 0), n - 1})

    def forward(self, x):
        """planes (B,112,8,8) -> dict(logits (B,1858), a (B,C*64), taps (B,T,C), value (B,3|1)).
        value is the raw value-head output (win/draw/loss logits for Maia)."""
        h = F.relu(self.stem(x))
        taps = []
        for i, block in enumerate(self.blocks):
            h = block(h)
            if i in self.tap_blocks:
                taps.append(h.mean((2, 3)))          # mean over the 64 squares
        a = self.policy_feat(h)
        return {"logits": self.policy_out(a), "a": a, "taps": torch.stack(taps, 1), "value": self.value(h)}


def onnx_path(name):
    repo, file, rev = NETS[name]
    return hf_hub_download(repo, file, revision=rev)


def load_net(name):
    """Download (cached) and rebuild a public net as a frozen torch module."""
    g = onnx.load(onnx_path(name)).graph
    by_out = {n.output[0]: n for n in g.node}
    head = [by_out["/output/policy"]]
    for _ in range(4):                               # walk back: Gather, Reshape, Conv, Relu, Conv
        head.append(by_out[head[-1].input[0]])
    if [n.op_type for n in head] != ["Gather", "Reshape", "Conv", "Relu", "Conv"]:
        raise ValueError("%s: policy head is not conv-relu-conv-gather: %s" % (name, [n.op_type for n in head]))
    P = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    net = LeelaNet(P).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    table = P["/const/mapping_table"]                # check our move list against the net's own map
    assert all(MOVE_INDEX[m] == i for i, m in enumerate(_moves_from_table(table))), "move list mismatch"
    return net


def _moves_from_table(table):
    """Decode the net's 80x64 -> 1858 gather table into UCI strings (AlphaZero-style planes:
    56 queen moves = 8 directions x 7 distances, 8 knight moves, 9 underpromotions)."""
    q = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]       # (file, rank)
    k = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]
    out = []
    for flat in table:
        p, s = divmod(int(flat), 64)
        f, r = s % 8, s // 8
        if p < 56:
            (df, dr), n, promo = q[p // 7], p % 7 + 1, ""
        elif p < 64:
            (df, dr), n, promo = k[p - 56], 1, ""
        else:
            (df, dr), n, promo = ((-1, 1), (0, 1), (1, 1))[(p - 64) // 3], 1, "rbq"[(p - 64) % 3]
        out.append(chess.square_name(s) + chess.square_name((r + dr * n) * 8 + f + df * n) + promo)
    return out


def policy_head_linear(net):
    """W (1858, C*64) and b (1858,), float32, with  logits = W @ a + b  exactly: the final
    conv + gather applied to the identity basis."""
    n = net.policy_out.conv.in_channels * 64
    with torch.no_grad():
        b = net.policy_out(torch.zeros(1, n))[0]
        W = (net.policy_out(torch.eye(n)) - b).T
    return W.contiguous().numpy(), b.numpy()


def run(net, boards, history="repeat", batch_size=256):
    """Run a net on python-chess boards (or FEN strings).  Returns float32 numpy arrays:
    logits (B,1858), a (B,C*64), taps (B,T,C), value (B,3|1)."""
    boards = [chess.Board(b) if isinstance(b, str) else b for b in boards]
    outs = []
    with torch.no_grad():
        for i in range(0, len(boards), batch_size):
            x = torch.from_numpy(np.stack([planes(b, history) for b in boards[i:i + batch_size]]))
            outs.append({k: v.numpy() for k, v in net(x).items()})
    return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}


def masked(logits, mask, fill=-np.inf):
    """Logits with illegal moves set to `fill`."""
    return np.where(mask, logits, fill)


# ------------------------------------------------------------------- the shape graft.attach expects
class _Tower(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.stem, self.blocks = net.stem, net.blocks

    def forward(self, x):
        h = F.relu(self.stem(x))
        for block in self.blocks:
            h = block(h)
        return h


class LinearHeadNet(nn.Module):
    """A public net as `tower` (planes -> (C,8,8)), `feat` (-> the vector a) and `head`, an nn.Linear
    with  logits = head(a)  exactly (the final convolution and move gather, unrolled).  Use with
    graft.attach(llm, LinearHeadNet("maia-1900"), planes, read=["feat"], write=["feat"]) and head="head"."""

    def __init__(self, name):
        super().__init__()
        net = load_net(name)
        self.tower, self.feat = _Tower(net), net.policy_feat
        W, b = policy_head_linear(net)
        self.head = nn.Linear(W.shape[1], W.shape[0])
        with torch.no_grad():
            self.head.weight.copy_(torch.from_numpy(W)); self.head.bias.copy_(torch.from_numpy(b))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        return self.head(self.feat(self.tower(x)))
