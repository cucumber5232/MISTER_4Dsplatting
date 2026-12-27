"""Mani 3D senza scambi: ogni camera puo' aver visto la destra al posto della sinistra, decide il polso dello scheletro.
uso: mani3d.py <ripresa>"""

import itertools
from comune import *

P = matrici(DATI / "calibration.json")
Z = {c: np.load(PUNTI / f"mani2d_{c}.npz")["R"][..., :2].astype(float) for c in P}
X = np.load(PUNTI / "scheletro3d.npz")["X"]
N = len(X)
K133 = np.stack([X[:, 91:112], X[:, 112:133]], 1)
POL = X[:, [9, 10]]


def al_tempo(c):
    t = np.clip(np.arange(N) + OFF["front"] - OFF[c], 0, N - 1)
    i = np.floor(t).astype(int)
    j = np.minimum(i + 1, N - 1)
    a = (t - i)[:, None, None, None]
    A, B = Z[c][i], Z[c][j]
    v = A * (1 - a) + B * a
    return np.where(
        np.isfinite(v) & (np.linalg.norm(A - B, axis=-1).mean(-1)[..., None, None] < 120),
        v,
        np.where(a < 0.5, A, B),
    )


O = {c: al_tempo(c) for c in P}


def raggi(c, uv):
    K, R, t = P[c]
    d = np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1], np.ones(21)], -1) @ R
    return d / np.linalg.norm(d, axis=-1, keepdims=True), -R.T @ t


def unisci(l):
    A = np.zeros((21, 3, 3))
    b = np.zeros((21, 3))
    for d, o in l:
        Q = np.eye(3) - d[:, :, None] * d[:, None, :]
        A += Q
        b += Q @ o
    Y = np.linalg.solve(A, b[..., None])[..., 0]
    return Y, max(
        np.linalg.norm((Y - o) - ((Y - o) * d).sum(-1, keepdims=True) * d, axis=-1).mean() for d, o in l
    )


def giro(scarto):
    S = np.full((N, 2, 21, 3), np.nan)
    q = np.zeros((N, 2), int)
    scambi = 0
    for k in range(N):
        for h in (0, 1):
            C = [(c, x) for c in P for x in (0, 1) if np.isfinite(O[c][k, x]).all()]
            R = {cx: raggi(cx[0], O[cx[0]][k, cx[1]]) for cx in C}
            best = None
            for r in (5, 4, 3, 2):
                for s in itertools.combinations(C, r):
                    if len({c for c, _ in s}) < r:
                        continue
                    Y, e = unisci([R[x] for x in s])
                    w = np.linalg.norm(Y[0] - POL[k, h] - scarto[h])
                    m = np.linalg.norm(Y[9] - Y[0])
                    f = np.linalg.norm(Y.mean(0) - K133[k, h].mean(0))
                    if e < 0.012 and w < 0.055 and f < 0.075 and 0.065 < m < 0.125:
                        v = e + 0.25 * w + 0.1 * f
                        if best is None or v < best[1]:
                            best = Y, v, r, sum(x != h for _, x in s)
                if best:
                    break
            if best:
                S[k, h], q[k, h] = best[0], best[2]
                scambi += best[3] > 0
    return S, q, scambi


S, q, _ = giro(np.zeros((2, 3)))
sc = np.nanmedian(S[:, :, 0] - POL, 0)
S, q, scambi = giro(sc)
d = np.linalg.norm(S[:, 0] - S[:, 1], axis=-1).mean(-1)
S[d < 0.025] = np.nan  # due mani nello stesso posto: non e' possibile
for h in (0, 1):  # niente salti di un solo fotogramma
    for k in range(1, N - 1):
        if (
            np.isfinite(S[k - 1 : k + 2, h, 0, 0]).all()
            and np.linalg.norm(S[k, h] - (S[k - 1, h] + S[k + 1, h]) / 2, axis=-1).mean() > 0.025
        ):
            S[k, h] = np.nan
ok = np.isfinite(S[:, :, 0, 0])
i = np.arange(N)
for h in (0, 1):  # tremolio
    g = np.nonzero(ok[:, h])[0]
    W = np.stack([np.interp(i, g, S[g, h].reshape(len(g), -1)[:, j]) for j in range(63)], 1)
    vic = np.array([(g[g <= k].max(initial=-99), g[g >= k].min(initial=999)) for k in i])
    pieno = ok[:, h] | (vic[:, 1] - vic[:, 0] <= 4)
    num = 0
    den = 0
    for dt in range(-2, 3):
        w = np.exp(-0.5 * (dt / 0.8) ** 2)
        j = np.clip(i + dt, 0, N - 1)
        num = num + w * W[j] * pieno[j, None]
        den = den + w * pieno[j]
    S[:, h] = np.where(pieno[:, None], num / np.maximum(den, 1e-6)[:, None], np.nan).reshape(N, 21, 3)
ok = np.isfinite(S[:, :, 0, 0])
print(
    "mani valide",
    ok.sum(0).tolist(),
    "scambi corretti",
    scambi,
    "scarto polso cm",
    (sc * 100).round(1).tolist(),
)
np.savez(PUNTI / "mani3d.npz", S=S)
print("MANI FATTE")
