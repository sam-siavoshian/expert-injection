import numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
def lin(A, y, B, yt, Cs=(0.01, 0.1, 1.0, 10.0)):
    A, B = np.asarray(A, np.float64), np.asarray(B, np.float64)
    if A.ndim == 1: A, B = A[:, None], B[:, None]
    sc = StandardScaler().fit(A); A, B = sc.transform(A), sc.transform(B); n = len(y); va = np.arange(n) % 5 == 0; best = (-1, None)
    for C in Cs:
        s = LogisticRegression(C=C, max_iter=300).fit(A[~va], y[~va]).score(A[va], y[va])
        if s > best[0]: best = (s, C)
    return float(LogisticRegression(C=best[1], max_iter=500).fit(A, y).score(B, yt))
def mlp(A, y, B, yt, seed=0):
    sc = StandardScaler().fit(A); A, B = sc.transform(A), sc.transform(B)
    return float(MLPClassifier((64,), max_iter=400, alpha=1e-3, random_state=seed).fit(A, y).score(B, yt))
def chance(yt): return float(np.bincount(yt).max() / len(yt))
class Geo:
    """geometry of a hidden layer fitted on reader-train activations fa; std=True -> per-unit standardised first"""
    def __init__(s, fa, std=False):
        fa = np.asarray(fa, np.float64); s.mu = fa.mean(0); s.sd = np.ones(fa.shape[1])
        if std: sd = fa.std(0); s.sd = np.where(sd > 1e-8, sd, 1.0)
        X = (fa - s.mu) / s.sd; U, S, Vt = np.linalg.svd(X, full_matrices=False); s.S, s.Vt = S, Vt
        keep = S > 1e-3 * S[0]; s.rank = int(keep.sum()); s.Wh = Vt[keep].T / S[keep] * np.sqrt(len(fa))
        s.pr = float((S**2).sum()**2 / (S**4).sum())
    def z(s, f): return (np.asarray(f, np.float64) - s.mu) / s.sd
    def top(s, f, m): return s.z(f) @ s.Vt[:m].T
    def white(s, f): return s.z(f) @ s.Wh
    def headQ(s, W):
        Wc = (W - W.mean(0)) * s.sd  # head acting on standardised coordinates
        U, S, Vt = np.linalg.svd(Wc, full_matrices=False); r = int((S > 1e-6 * S[0]).sum()); return Vt[:r].T
    def overlap(s, W, m):  # mean cos^2 of principal angles between row(W centred) and top-m PC subspace
        Q = s.headQ(W); P = s.Vt[:m].T; return float((np.linalg.svd(Q.T @ P, compute_uv=False)**2).sum() / min(Q.shape[1], m))
    def var_in_head(s, W, fa):
        Q = s.headQ(W); X = s.z(fa); return float(((X @ Q)**2).sum() / (X**2).sum())
    def kernel(s, f, W): Q = s.headQ(W); X = s.z(f); return X - (X @ Q) @ Q.T
def sketch(Ha, ya, Hb, yb, m, reps=4, seed0=100):
    return [lin(Ha @ Q, ya, Hb @ Q, yb) for Q in (np.random.RandomState(seed0 + i).randn(Ha.shape[1], m) for i in range(reps))]
