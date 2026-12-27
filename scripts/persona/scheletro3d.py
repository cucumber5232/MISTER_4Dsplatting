"""Scheletro 3D dai punti 2D delle 5 camere, sincronizzato e lisciato nel tempo.
uso: scheletro3d.py <ripresa>"""

from comune import *
import tempi

K2 = np.load(PUNTI / "scheletro2d.npz")
cal = leggi_cal(BASE / "calibration.json")
C = [c for c in cal if c in K2.files]
OFF, scarto = tempi.stima({c: K2[c] for c in C}, cal)
(PUNTI / "tempi.json").write_text(json.dumps(OFF))
print("sfasamenti", OFF, "scarto cm", round(scarto * 100, 2))
P = {c: (np.array(cal[c]["K"]), np.array(cal[c]["R"]), np.array(cal[c]["t"])) for c in C}
n = len(K2[C[0]])
m = K2[C[0]].shape[1]
T = np.arange(n)
obs = {}
for c in C:
    k = K2[c].astype(float)
    t = np.clip(T - OFF[c], 0, n - 1)
    i = np.floor(t).astype(int)
    j = np.minimum(i + 1, n - 1)
    a = (t - i)[:, None, None]
    q = k[i] * (1 - a) + k[j] * a
    q[..., 2] = np.minimum(k[i, :, 2], k[j, :, 2])
    w, h = cal[c]["width"], cal[c]["height"]
    bordo = (q[..., 0] < 8) | (q[..., 0] > w - 8) | (q[..., 1] < 8) | (q[..., 1] > h - 8)
    q[..., 2][bordo] = 0
    obs[c] = q
smax = {c: np.percentile(obs[c][:, :17, 2], 95) for c in C}
print("fiducia tipica", {c: round(v, 1) for c, v in smax.items()})


def raggi(c, uv):
    K, R, t = P[c]
    d = (
        np.stack(
            [(uv[..., 0] - K[0, 2]) / K[0, 0], (uv[..., 1] - K[1, 2]) / K[1, 1], np.ones(uv.shape[:-1])], -1
        )
        @ R
    )
    return d / np.linalg.norm(d, axis=-1, keepdims=True), -R.T @ t


def prj(c, X):
    K, R, t = P[c]
    Y = X @ R.T + t
    return np.stack(
        [K[0, 0] * Y[..., 0] / Y[..., 2] + K[0, 2], K[1, 1] * Y[..., 1] / Y[..., 2] + K[1, 2]], -1
    ), Y[..., 2]


X = np.zeros((n, m, 3))
W = np.zeros((n, m))
err = {c: [] for c in C}
w0 = np.stack(
    [np.clip(obs[c][..., 2] / smax[c], 0, 1) ** 2 * (obs[c][..., 2] > 0.35 * smax[c]) for c in C], -1
)  # n m cam
D = {c: raggi(c, obs[c][..., :2]) for c in C}
foc = np.array([P[c][0][0, 0] for c in C])
w = w0.copy()
for giro in range(8):
    A = np.zeros((n, m, 3, 3))
    b = np.zeros((n, m, 3))
    for k, c in enumerate(C):
        d, o = D[c]
        Q = np.eye(3) - d[..., :, None] * d[..., None, :]
        A += w[..., k, None, None] * Q
        b += w[..., k, None] * (Q @ o)
    ok = (w > 0.02).sum(-1) >= 2
    A[~ok] = np.eye(3)
    X = np.linalg.solve(A, b[..., None])[..., 0]
    e = np.stack(
        [
            np.linalg.norm(
                (X - D[c][1]) - ((X - D[c][1]) * D[c][0]).sum(-1, keepdims=True) * D[c][0], axis=-1
            )
            for c in C
        ],
        -1,
    )  # distanza dal raggio, m
    w = w0 / (1 + (e / 0.03) ** 2) ** 1.5
W = np.where(ok, np.clip(w.sum(-1) / 0.6, 0, 1), 0)
W[:, :23] = np.where(ok[:, :23], np.maximum(W[:, :23], 0.95), 0)
for k, c in enumerate(C):
    u, _ = prj(c, X)
    s = w0[..., k] > 0.3
    print(
        c,
        "errore px corpo",
        np.median(np.linalg.norm(u - obs[c][..., :2], axis=-1)[:, :17][s[:, :17]]).round(1),
        "mani",
        np.median(np.linalg.norm(u - obs[c][..., :2], axis=-1)[:, 91:][s[:, 91:]]).round(1)
        if s[:, 91:].any()
        else None,
        "usati",
        s[:, :17].mean().round(2),
        s[:, 91:].mean().round(2),
    )
# buchi e tremolio: media pesata nel tempo
G = np.exp(-0.5 * (np.arange(-4, 5) / 1.2) ** 2)
S = np.zeros_like(X)
N = np.zeros((n, m))
for g, dt in zip(G, range(-4, 5)):
    i = np.clip(T + dt, 0, n - 1)
    ww = g * (W[i] ** 2 + 1e-5)
    S += X[i] * ww[..., None]
    N += ww
S /= N[..., None]
Wl = np.stack([np.convolve(W[:, j], G / G.sum(), "same") for j in range(m)], 1)
L = lambda a, b: np.linalg.norm(S[:, a] - S[:, b], axis=-1)
for nome, a, b in (
    ("spalle", 5, 6),
    ("omero sx", 5, 7),
    ("omero dx", 6, 8),
    ("avambraccio sx", 7, 9),
    ("avambraccio dx", 8, 10),
    ("coscia sx", 11, 13),
    ("coscia dx", 12, 14),
    ("tibia sx", 13, 15),
    ("tibia dx", 14, 16),
):
    print(nome, "cm", (L(a, b).mean() * 100).round(1), "+-", (L(a, b).std() * 100).round(1))
print("caviglie z", S[:, [15, 16], 2].mean(0).round(3), "naso z", S[:, 0, 2].mean().round(3))
np.savez(PUNTI / "scheletro3d.npz", X=S, W=Wl, crudo=X)
print("SCHELETRO 3D FATTO")
