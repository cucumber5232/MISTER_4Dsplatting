"""Mani 3D. Fra le ipotesi di mani2d.py vince la posa su cui le camere sono d'accordo, con le dita della
lunghezza giusta, dentro la sagoma e simile a quella dei fotogrammi accanto. uso: mani3d.py <ripresa>"""

import itertools

from comune import *
from corpo import _mezzo, _n

P = matrici(DATI / "calibration.json")
X = np.load(PUNTI / "scheletro3d.npz")["X"]
N = len(X)
K133 = np.stack([X[:, 91:112], X[:, 112:133]], 1)
POL = X[:, [9, 10]]
CENTRI = {c: -R.T @ t for c, (K, R, t) in P.items()}
Z = {c: np.load(PUNTI / f"mani2d_{c}.npz")["R"].astype(float).reshape(N, -1, 21, 3) for c in P}
OSSA = [(0, 1), (0, 5), (0, 9), (0, 13), (0, 17), (5, 9), (9, 13), (13, 17)]
OSSA += [(j, j + 1) for j in range(1, 20) if j % 4]
OA, OB = np.array(OSSA).T

ACCORDO = 0.016  # metri fra i raggi di due camere
COPPIA = {2: 1.2, 3: 0.3}  # con meno camere ci si fida meno
NESSUNA = 7.5  # costo di lasciare il fotogramma senza mano
BUCO = 9  # fotogrammi


def lunghezze(S):
    return np.linalg.norm(S[..., OB, :] - S[..., OA, :], axis=-1)


def distanza(p, q):
    return np.linalg.norm(p[:, :2] - q[:, :2], axis=1).mean()


def viste(c, k):
    """Le mani 2D di una camera portate al tempo k."""
    t = float(np.clip(k + OFF["front"] - OFF[c], 0, N - 1))
    i = min(int(t), N - 2)
    a = t - i
    f = P[c][0][0, 0] / 1.9
    A, B = [[q for q in Z[c][j] if np.isfinite(q).all()] for j in (i, i + 1)]
    L = []
    for q in A:
        d = [distanza(q, r) for r in B]
        if d and min(d) < 0.09 * f:
            L.append(q * (1 - a) + B[int(np.argmin(d))] * a)
        elif a < 0.5:
            L.append(q)
    if a > 0.85:
        L += B
    unici = []
    for q in sorted(L, key=lambda q: -q[:, 2].mean()):
        if np.mean(q[:, 2] > 0.15) > 0.4 and all(distanza(q, r) > 0.004 * f for r in unici):
            unici.append(q)
    return unici[:9]


def raggi(c, q):
    K, R, t = P[c]
    d = np.stack([(q[:, 0] - K[0, 2]) / K[0, 0], (q[:, 1] - K[1, 2]) / K[1, 1], np.ones(21)], -1) @ R
    return _n(d)


def pose(k):
    """Tutte le mani 3D possibili al fotogramma k: punti, errore in metri, numero di camere."""
    D = [(c, raggi(c, q), np.clip(q[:, 2], 0.08, 1)) for c in P for q in viste(c, k)]
    buone = set()
    for i, j in itertools.combinations(range(len(D)), 2):
        (c, da, wa), (e, db, wb) = D[i], D[j]
        if c != e:
            fra = np.abs(_n(np.cross(da, db)) @ (CENTRI[c] - CENTRI[e]))
            if (fra * wa * wb).sum() / (wa * wb).sum() < ACCORDO:
                buone.add((i, j))
    G = [
        s
        for r in (2, 3, 4)
        for s in itertools.combinations(range(len(D)), r)
        if all(p in buone for p in itertools.combinations(s, 2))
    ]
    if not G:
        return np.zeros((0, 21, 3)), np.zeros(0), np.zeros(0, int)
    A, B = np.zeros((len(G), 21, 3, 3)), np.zeros((len(G), 21, 3))
    Q = [(np.eye(3) - d[:, :, None] * d[:, None]) * w[:, None, None] for _, d, w in D]
    for g, s in enumerate(G):
        for i in s:
            A[g] += Q[i]
            B[g] += Q[i] @ CENTRI[D[i][0]]
    Y = np.linalg.solve(A, B[..., None])[..., 0]
    e = np.zeros(len(G))
    for g, s in enumerate(G):
        for i in s:
            c, d, w = D[i]
            v = Y[g] - CENTRI[c]
            r = np.linalg.norm(v - (v * d).sum(-1, keepdims=True) * d, axis=-1)
            e[g] = max(e[g], (r * w).sum() / w.sum())
    return Y, e, np.array([len(s) for s in G])


def fuori(k, Y):
    """Quota dei punti che cadono fuori dalla sagoma, media sulle camere."""
    tot = 0
    for c in P:
        m = cv2.imread(str(DATI / f"masks/{c}/{fotogramma(c, k):06d}.png"), 0)
        m = cv2.dilate(m, np.ones((25, 25), np.uint8))
        u = np.floor(prj(P[c], Y)[0] + 0.5).astype(int)
        i = (u >= 0).all(-1) & (u[..., 0] < m.shape[1]) & (u[..., 1] < m.shape[0])
        v = np.zeros(i.shape)
        v[i] = m[u[i][:, 1], u[i][:, 0]] <= 100
        tot = tot + v.mean(-1) / len(P)
    return tot


def terna(Y):
    d = _n((Y[..., 5, :] + Y[..., 17, :]) / 2 - Y[..., 0, :])
    x = Y[..., 5, :] - Y[..., 17, :]
    x = _n(x - (x * d).sum(-1, keepdims=True) * d)
    return np.stack([x, np.cross(d, x), d], -1)


def forma(Y):
    return (Y - Y[0]) @ terna(Y)


POSE = [pose(k) for k in range(N)]
# misura delle ossa e distanza del polso dallo scheletro, dai fotogrammi visti meglio
RIF, SCARTO = np.zeros((2, len(OSSA))), np.zeros((2, 3))
for h in (0, 1):
    sicure = []
    for k, (Y, e, r) in enumerate(POSE):
        polso = np.linalg.norm(Y[:, 0] - POL[k, h], axis=-1)
        mano = np.linalg.norm(Y.mean(1) - K133[k, h].mean(0), axis=-1)
        i = np.nonzero((r >= 3) & (e < 0.01) & (polso < 0.07) & (mano < 0.07))[0]
        if len(i):
            g = i[e[i].argmin()]
            sicure.append((Y[g], Y[g, 0] - POL[k, h]))
    if len(sicure) < 10:
        print("mano", h, "vista troppo poco, resta quella dello scheletro")
        continue
    RIF[h] = np.median(lunghezze(np.array([s[0] for s in sicure])), 0)
    SCARTO[h] = np.median([s[1] for s in sicure], 0)

S = np.full((N, 2, 21, 3), np.nan)
for h in (0, 1):
    if not RIF[h].any():
        continue
    F = []
    for k, (Y, e, r) in enumerate(POSE):
        polso = np.linalg.norm(Y[:, 0] - POL[k, h] - SCARTO[h], axis=-1)
        mano = np.linalg.norm(Y.mean(1) - K133[k, h].mean(0), axis=-1)
        ossa = np.minimum(np.abs(lunghezze(Y) / RIF[h] - 1), 1.5).mean(-1)
        i = np.nonzero((polso < 0.075) & (mano < 0.10) & (e < ACCORDO) & (ossa < 0.45))[0]
        costo = e[i] / 0.006 + ossa[i] / 0.10 + polso[i] / 0.05 + mano[i] / 0.10
        costo = costo + [COPPIA.get(int(x), 0) for x in r[i]]
        o = np.argsort(costo)[:40]
        i, costo = i[o], costo[o]
        if len(i):
            costo = costo + 6 * fuori(k, Y[i])
        scelte = []
        for g in np.argsort(costo):
            y = Y[i[g]]
            if len(scelte) < 12 and all(np.linalg.norm(y - s[1], axis=-1).mean() > 0.004 for s in scelte):
                scelte.append((float(costo[g]), y, forma(y)))
        F.append(scelte + [(NESSUNA, None, None)])
    # la sequenza migliore, non il fotogramma migliore
    T, da = np.array([x[0] for x in F[0]]), []
    for k in range(1, N):
        M = np.zeros((len(F[k]), len(F[k - 1])))
        for i, (_, y, fy) in enumerate(F[k]):
            for j, (_, x, fx) in enumerate(F[k - 1]):
                if y is None or x is None:
                    M[i, j] = 0.8 * ((y is None) != (x is None))
                else:
                    cambia = np.linalg.norm(fy - fx, axis=-1).mean() / 0.008
                    M[i, j] = min(cambia, 4) + max(np.linalg.norm(y[0] - x[0]) - 0.07, 0) / 0.02
        t = T[None] + M
        da.append(t.argmin(1))
        T = t.min(1) + [x[0] for x in F[k]]
    j = int(T.argmin())
    for k in range(N - 1, -1, -1):
        if F[k][j][1] is not None:
            S[k, h] = F[k][j][1]
        j = int(da[k - 1][j]) if k else 0
trovate = np.isfinite(S[:, :, 0, 0])

for h in (0, 1):  # buchi brevi: il polso lo da' lo scheletro, la forma passa da un lato all'altro
    g = np.nonzero(trovate[:, h])[0]
    for a, b in zip(g[:-1], g[1:]):
        if not 1 < b - a <= BUCO:
            continue
        R = terna(S[[a, b], h])
        Fa, Fb = forma(S[a, h]), forma(S[b, h])
        pa, pb = S[a, h, 0] - POL[a, h], S[b, h, 0] - POL[b, h]
        for k in range(a + 1, b):
            w = (k - a) / (b - a)
            giro = _mezzo(R[:1], R[1:], w)[0]
            S[k, h] = (Fa * (1 - w) + Fb * w) @ giro.T + POL[k, h] + pa * (1 - w) + pb * w

valide, S0, i = np.isfinite(S[:, :, 0, 0]), np.nan_to_num(S), np.arange(N)
for h in (0, 1):  # tremolio: a mano ferma si media di piu', nei gesti veloci quasi niente
    v = np.zeros(N)
    v[1:-1] = np.nan_to_num(np.linalg.norm(S[2:, h].mean(1) - S[:-2, h].mean(1), axis=-1) / 2)
    v = np.convolve(np.pad(v, 1, "edge"), np.ones(3) / 3, "valid")
    sigma = np.interp(v, [0.008, 0.03], [0.85, 0.42])
    num = den = 0
    for dt in range(-2, 3):
        j = np.clip(i + dt, 0, N - 1)
        w = np.exp(-0.5 * (dt / sigma) ** 2) * valide[j, h] * np.where(trovate[j, h], 1.0, 0.4)
        num, den = num + w[:, None, None] * S0[j, h], den + w
    S[:, h] = np.where(valide[:, h, None, None], num / np.maximum(den, 1e-6)[:, None, None], np.nan)

print("mani trovate", trovate.sum(0).tolist(), "con i buchi brevi", valide.sum(0).tolist(), "su", N)
np.savez(PUNTI / (sys.argv[1] if len(sys.argv) > 1 else "mani3d.npz"), S=S)
print("MANI FATTE")
