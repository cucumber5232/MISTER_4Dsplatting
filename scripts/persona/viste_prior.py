"""Dalle viste generate ai dati per l'allenamento, in tre passate:
1. taglio tutto cio' che esce dalle sagome vere e do poco peso dove una camera vera vede gia'
2. il viso generato non conta: al suo posto il profilo ricavato dalla superficie 3D vera
3. le mani generate non contano: al loro posto quelle ricostruite dalle riprese
uso: viste_prior.py <ripresa> [processi] [pezzo]"""

import shutil
from multiprocessing import Pool
from viste import *

F, PEZZI, DOVE = piano()
VX = 0.012
DAV = [c for c in DAVANTI if c in CAM]
DIE = [AZC[c] for c in DIETRO if c in CAM] or [(AF + 180) % 360]
ax = [
    np.arange(a + VX / 2, b, VX)
    for a, b in (
        (CENTRO[0] - 0.95, CENTRO[0] + 0.95),
        (CENTRO[1] - 0.95, CENTRO[1] + 0.95),
        (-0.03, ALTO + 0.16),
    )
]
G = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
FORMA = tuple(len(a) for a in ax)
X0, X1, Y0, Y1 = 152, 872, 24, 1016  # ritaglio delle viste, la persona ci sta sempre


def guarda(cam):
    K, R, t, w, h = cam
    Y = G @ R.T.astype(np.float32) + t.astype(np.float32)
    z = Y[:, 2]
    u = np.round(K[0, 0] * Y[:, 0] / z + K[0, 2]).astype(np.int32)
    v = np.round(K[1, 1] * Y[:, 1] / z + K[1, 2]).astype(np.int32)
    ok = (z > 0.05) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return ok, np.where(ok, v * w + u, 0).astype(np.int32)


TV, TA = {}, {}


def tavole():
    if not TV:
        cv2.setNumThreads(1)
        TV.update({c: guarda((*VERE[c], *MISURE[c])) for c in CAM})
        TA.update({az: guarda(anello(az)) for az in AZ})


def generata(j, k):
    p, b = DOVE[k]
    return cv2.imread(str(VIS / f"generate/pezzo_{p}/images/{PRIMA + j:02d}/{b:06d}.jpg"))


def rotto(k):
    """Quante viste di un fotogramma sono rovinate: scheletro scoperto o persona a pezzi."""
    cv2.setNumThreads(1)
    n = 0
    p, b = DOVE[k]
    for j in range(len(AZ)):
        g = generata(j, k)
        s = cv2.imread(str(VIS / f"scene/pezzo_{p}/skeletons/{PRIMA + j:02d}/{b:06d}.jpg")).max(2) > 60
        m = cv2.morphologyEx((g.min(2) < 232).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        q, _, st, _ = cv2.connectedComponentsWithStats(m)
        n += m[s].mean() < 0.9 or (st[1:, 4].max() if q > 1 else 0) < 0.9 * max(m.sum(), 1)
    return n


def fiducia(az, k):
    """Quanto conta una vista generata. Viso: zero dove lo vedono le camere vere. Busto: quasi niente davanti, poco dietro, tutto di lato. Gambe: di piu'."""
    d = lambda b: delta(az, b)
    su = lambda x, a, b, p, q: p + (q - p) * min(max((x - a) / (b - a), 0), 1)
    K, R, t, _, _ = anello(az)

    def px(X):
        u = K @ (R @ np.asarray(X, float) + t)
        return u[:2] / u[2]

    f = np.ones((1024, 1024), np.float32)
    y = int(px([*CENTRO, ANCHE + 0.14])[1])
    dietro = min(map(d, DIE))
    ind = np.array([-math.cos(math.radians(AF)), -math.sin(math.radians(AF)), 0])
    f[:y] = min(su(d(AF), 50, 80, 0.03, 1), su(dietro, 34, 50, 0.3, 1))
    f[y:] = min([su(d(AF), 12, 45, 0.3, 1)] + [su(d(b), 12, 45, 0.4, 1) for b in DIE])
    c = px(NASO[k] + 0.07 * ind + [0, 0, 0.02])
    q = K[0, 0] / 2.5
    testa = np.zeros((1024, 1024), np.uint8)
    cv2.ellipse(testa, (int(c[0]), int(c[1])), (int(0.17 * q), int(0.21 * q)), 0, 0, 360, 1, -1)
    f = np.where(testa > 0, min(su(d(AF), 62, 90, 0, 0.7), 0.25 if d(AF + 180) < 60 else 1), f)
    f[: max(int(px(NASO[k] + [0, 0, 0.11])[1]), 0)] = 0
    return cv2.GaussianBlur(
        f.astype(np.float32), (0, 0), 7
    )  # sopra la fronte i capelli generati sono inventati


def via_bianco(g, n):
    """Toglie lo sfondo bianco rimasto attaccato al bordo della sagoma (bottoni e occhiali stanno piu' dentro)."""
    for _ in range(2):
        d = cv2.distanceTransform((n > 100).astype(np.uint8), cv2.DIST_L2, 3)
        lo, hi = g.min(2).astype(int), g.max(2).astype(int)
        b = ((lo > 120) & (hi - lo < 45) & (d > 0) & (d < 14)).astype(np.uint8)
        if not b.any():
            break
        n = np.where(cv2.dilate(b, np.ones((5, 5), np.uint8)) > 0, 0, n).astype(np.uint8)
    m = cv2.morphologyEx((n > 100).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    q, l, st, _ = cv2.connectedComponentsWithStats(m)
    if q < 2:
        return n
    m = cv2.dilate((l == 1 + st[1:, 4].argmax()).astype(np.uint8), np.ones((3, 3), np.uint8))
    return cv2.GaussianBlur(np.where(m > 0, n, 0).astype(np.uint8), (0, 0), 0.8)


def passata1(k):
    tavole()
    dentro = np.ones(len(G), bool)
    viste = np.zeros(len(G), np.uint8)
    r = np.ones((5, 5), np.uint8)
    for c in CAM:
        ok, i = TV[c]
        m = (
            cv2.dilate(cv2.imread(str(BASE / f"masks/{c}/{fotogramma(c, k):06d}.png"), 0), r).reshape(-1)
            > 100
        )
        dentro &= ~ok | m[i]
        viste += ok
    dentro &= viste >= 2
    persi = 0
    colore = np.zeros((len(G), 3), np.float32)
    peso = np.zeros(len(G), np.float32)
    IM = {}
    for j, az in enumerate(AZ):
        g = generata(j, k)
        a = alfa(g)
        ok, i = TA[az]
        s = np.zeros(1024 * 1024, np.uint8)
        s[i[dentro & ok]] = 255
        s = cv2.dilate(
            cv2.morphologyEx(s.reshape(1024, 1024), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)),
            np.ones((7, 7), np.uint8),
        )
        s = cv2.GaussianBlur(s, (0, 0), 1)
        n = via_bianco(g, np.minimum(a, s))
        persi += float((a > 127).sum() - (n > 127).sum()) / max((a > 127).sum(), 1)
        IM[az] = (g, n)
    corpo = dentro.copy()
    conta = np.zeros(len(G), np.uint8)
    for az in AZ:
        ok, i = TA[az]
        conta += (IM[az][1].reshape(-1)[i] <= 100) & ok
    largo = (corpo & (conta <= 3)).reshape(FORMA)
    corpo &= conta <= 1  # una vista generata puo' sbagliare, due no
    i3 = (
        np.stack(
            [cv2.morphologyEx(x.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) for x in largo]
        ).reshape(-1)
        > 0
    )
    DUBBIO = {}
    for az in (
        AZ
    ):  # sagoma su cui le viste vanno d'accordo: quello che sporge lo taglio, quello che manca non lo impongo
        ok, i = TA[az]
        s = np.zeros(1024 * 1024, np.uint8)
        s[i[i3 & ok]] = 255
        s = cv2.morphologyEx(s.reshape(1024, 1024), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        g, n = IM[az]
        fuori = cv2.GaussianBlur(cv2.dilate(s, np.ones((7, 7), np.uint8)), (0, 0), 1)
        DUBBIO[az] = cv2.dilate(
            ((cv2.erode(s, np.ones((5, 5), np.uint8)) > 0) & (n < 128)).astype(np.uint8),
            np.ones((7, 7), np.uint8),
        ) | cv2.dilate(((n > 128) & (fuori < 100)).astype(np.uint8), np.ones((5, 5), np.uint8))
        IM[az] = (g, np.minimum(n, fuori))
    P_ = np.pad(corpo.reshape(FORMA), 1)
    sup = corpo & ~(
        P_[2:, 1:-1, 1:-1]
        & P_[:-2, 1:-1, 1:-1]
        & P_[1:-1, 2:, 1:-1]
        & P_[1:-1, :-2, 1:-1]
        & P_[1:-1, 1:-1, 2:]
        & P_[1:-1, 1:-1, :-2]
    ).reshape(-1)
    I = np.nonzero(sup)[0]
    rng = np.random.default_rng(k)
    I = rng.choice(I, min(len(I), 10000), replace=False) if len(I) else I
    for az in AZ[::2]:  # colore: dalle viste che vedono quel punto per prime
        K, R, t, w, h = anello(az)
        ok, i = TA[az]
        z = (G[sup] @ R[2].astype(np.float32) + t[2]).astype(np.float32)
        D = np.full((256, 256), 9.0, np.float32)
        pi = i[sup]
        q = (pi // 1024 // 4, pi % 1024 // 4)
        np.minimum.at(D, q, z)
        zi = G[I] @ R[2].astype(np.float32) + t[2]
        pj = i[I]
        davanti = zi < D[pj // 1024 // 4, pj % 1024 // 4] + 0.03
        c = IM[az][0].reshape(-1, 3)[pj]
        colore[I[davanti]] += c[davanti]
        peso[I[davanti]] += 1
    C = np.where(peso[I, None] > 0, colore[I] / np.maximum(peso[I, None], 1), 40)[:, ::-1]
    for az in AZ:
        g, n = IM[az]
        c = (slice(Y0, Y1), slice(X0, X1))
        a = n[c].astype(np.float32) / 255
        V = np.where(
            a[..., None] > 0.02,
            np.clip(
                (g[c].astype(np.float32) - 255 * (1 - a[..., None])) / np.maximum(a[..., None], 0.02), 0, 255
            ),
            0,
        )
        scrivi(
            PRIOR / f"views/g{az:03d}/{k:06d}.png",
            np.dstack([V, n[c]]).round().astype(np.uint8),
            cv2.IMWRITE_PNG_COMPRESSION,
            2,
        )
        W = cv2.GaussianBlur(np.where(DUBBIO[az] > 0, 0, fiducia(az, k)).astype(np.float32), (0, 0), 1.5)
        scrivi(
            PRIOR / f"views/g{az:03d}/{k:06d}_w.png",
            (W[c] * 255).astype(np.uint8),
            cv2.IMWRITE_PNG_COMPRESSION,
            2,
        )
    return (
        k,
        G[I] + rng.uniform(-VX / 2, VX / 2, (len(I), 3)).astype(np.float32),
        C,
        persi / len(AZ),
        int(corpo.sum()),
    )


def ritagliata(az):
    K, R, t, _, _ = anello(az)
    K = K.copy()
    K[0, 2] -= X0
    K[1, 2] -= Y0
    return K, R, t


ANELLO = {f"g{az:03d}": ritagliata(az) for az in AZ}

# --- viso
VI = dict(np.load(PUNTI / "viso3d.npz"))
SV, RV, TT, FV, TRI = VI["S"], VI["R"], VI["t"], VI["F"], VI["tri"]
CAMD = matrici(DATI / "calibration.json")
LV = 448
HV = float(np.median(TT[:, 2]))
AZV = {f"v{int(round(AF + d)) % 360:03d}": (AF + d) % 360 for d in (-99, -84, -69, -56, 56, 69, 84, 99)}


def resa():
    """Quanto ogni camera schiarisce e colora, imparato dal primo corpo."""
    import torch

    T = torch.load(O / "corpo1/corpo.pt", map_location="cpu", weights_only=False)["extra"]["tinta"]
    return {c: np.diag(np.asarray(T[c])[:3]).tolist() for c in T}


def cam_viso(az):
    K, R, t, _, _ = anello(az, h=HV - 0.04, mira=HV, n=LV, fov=11.5)
    return K, R, t


def leggi(c, k, L={}):
    L.clear() if len(L) > 6 else None
    return L.setdefault((c, k), cv2.imread(str(DATI / f"images/{c}/{k:06d}.jpg")))[..., ::-1].astype(
        np.float32
    ) * (np.array(RESA["front"]) / np.array(RESA[c]))


def viso_zero(k):
    n = RV[k][:, 2]
    c = TT[k]
    Q = c + (SV[k] - c) * 1.08
    Q = np.concatenate([Q - n * 0.015, Q + n * 0.05, Q + RV[k][:, 1] * 0.015])
    for v, cam in ANELLO.items():
        if n @ (-cam[1][2]) <= -0.75:
            continue  # da dietro il viso non si vede
        p = PRIOR / f"views/{v}/{k:06d}_w.png"
        w = cv2.imread(str(p), 0)
        m = np.zeros(w.shape, np.uint8)
        cv2.fillConvexPoly(m, cv2.convexHull(prj(cam, Q)[0].round().astype(np.int32)), 1)
        m = cv2.GaussianBlur(cv2.dilate(m, np.ones((7, 7), np.uint8)).astype(np.float32), (0, 0), 2)
        scrivi(p, (w * (1 - m)).round().astype(np.uint8), cv2.IMWRITE_PNG_COMPRESSION, 2)


def viso_punti(k, nv, no):
    """Punti sulla superficie del viso, piu' un velo davanti agli occhi per gli occhiali, colorati dalle riprese vere."""
    r = np.random.default_rng(k)
    X = SV[k]
    T = TRI
    n = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])
    ar = np.linalg.norm(n, axis=1)
    n /= ar[:, None] + 1e-12
    n *= np.sign(n @ RV[k][:, 2])[:, None]

    def su(m, p):
        i = r.choice(len(T), m, p=p / p.sum())
        a = r.random((m, 2))
        a = np.where(a.sum(1, keepdims=True) > 1, 1 - a, a)
        return X[T[i, 0]] + a[:, :1] * (X[T[i, 1]] - X[T[i, 0]]) + a[:, 1:] * (X[T[i, 2]] - X[T[i, 0]]), n[i]

    Y, nn = su(nv, ar)
    if no:
        yo = (FV[33, 1] + FV[263, 1]) / 2
        B, nb = su(no, ar * (np.abs(FV[T].mean(1)[:, 1] - yo) < 0.03))
        Y = np.concatenate([Y, B + RV[k][:, 2] * r.uniform(0.004, 0.022, (no, 1))])
        nn = np.concatenate([nn, nb])
    col = np.zeros((len(Y), 3))
    pes = np.zeros(len(Y))
    for c in DAV:
        I = leggi(c, fotogramma(c, k))
        u, _ = prj(CAMD[c], Y)
        o = -CAMD[c][1].T @ CAMD[c][2]
        d = o - Y
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        w = np.clip((d * nn).sum(1), 0, 1) ** 6 + 1e-4
        ui = u.round().astype(int)
        q = (ui[:, 0] >= 0) & (ui[:, 0] < I.shape[1]) & (ui[:, 1] >= 0) & (ui[:, 1] < I.shape[0])
        w = w * q
        col += I[np.clip(ui[:, 1], 0, I.shape[0] - 1), np.clip(ui[:, 0], 0, I.shape[1] - 1)] * w[:, None]
        pes += w
    return Y.astype(np.float32), (col / np.maximum(pes, 1e-9)[:, None]).round().clip(0, 255), nn


def profilo(v, k, X, C, nn):
    """Il viso visto di lato, dalla superficie vera: dice dove finisce il profilo. Sulla fascia degli occhiali non si pronuncia."""
    K, R, t = cam_viso(AZV[v])
    u, z = prj((K, R, t), X)
    vista = (-R.T @ t) - X
    q = (nn * vista).sum(1) > 0
    ui = np.floor(u + 0.5).astype(int)
    q &= (ui >= 0).all(1) & (ui < LV).all(1)
    I = np.zeros((LV, LV, 3), np.float32)
    A = np.zeros((LV, LV), np.uint8)
    o = np.nonzero(q)[0]
    o = o[np.argsort(-z[o])]
    I[ui[o, 1], ui[o, 0]] = C[o]
    A[ui[o, 1], ui[o, 0]] = 1
    Z = np.full((LV, LV), 9.0, np.float32)
    np.minimum.at(Z, (ui[o, 1], ui[o, 0]), z[o])
    Zm = cv2.erode(Z, np.ones((5, 5), np.uint8))
    buono = (A > 0) & (Z < Zm + 0.012)
    p = buono.astype(np.float32)
    I = cv2.GaussianBlur(I * p[..., None], (0, 0), 1.1) / (cv2.GaussianBlur(p, (0, 0), 1.1)[..., None] + 1e-4)
    A = cv2.morphologyEx(A, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    fronte, yo, mento = FV[10, 1], (FV[33, 1] + FV[263, 1]) / 2, FV[152, 1]
    pr = lambda Q: prj((K, R, t), np.array(Q) @ RV[k].T + TT[k])[0].astype(np.float32)
    a0, ax_, ay = pr([(0, yo, FV[1, 2]), (0, yo + 0.1, FV[1, 2]), (0, yo, FV[1, 2] + 0.1)])
    M = np.stack([(ax_ - a0) / 0.1, (ay - a0) / 0.1], 1)
    gx, gy = np.meshgrid(np.arange(LV), np.arange(LV))
    qq = np.stack([gx - a0[0], gy - a0[1]], -1) @ np.linalg.pinv(M).T
    Y, Zp = qq[..., 0], qq[..., 1] + FV[1, 2]  # quota di ogni pixel sul piano che passa per il naso
    lente = (
        (Y > -0.030)
        & (Y < 0.028)
        & ~((Zp > FV[168, 2] + 0.006) & (Y < -0.016) & (np.abs(Zp - FV[1, 2]) < 0.035))
    )
    d = cv2.distanceTransform(1 - A, cv2.DIST_L2, 5) / (K[0, 0] / 2.5)
    vuoto = (
        (d > 0.006)
        & (d > np.where(Y < mento - yo + 0.035, 0.022, 0))
        & (Y < fronte - yo - 0.012)
        & (Zp > FV[:, 2].min() + 0.055)
        & (Y > mento - yo - 0.03)
        & ~((Y > -0.036) & (Y < 0.034) & (d < 0.045))
        & (d < 0.12)
    )
    pieno = cv2.erode(A, np.ones((5, 5), np.uint8)) > 0
    pieno &= ~lente & (Y < fronte - yo - 0.01) & (Y > mento - yo + 0.01)
    g = np.degrees(np.arccos(np.clip(RV[k][:, 2] @ -R[2], -1, 1)))
    f = np.interp(g, [30, 50, 100, 115], [0, 1, 1, 0])
    W = cv2.GaussianBlur((pieno * 0.3 + vuoto * 0.6).astype(np.float32), (0, 0), 1) * (pieno | vuoto) * f
    scrivi(
        PRIOR / f"views/{v}/{k:06d}.png",
        np.dstack([I[..., ::-1], A * 255.0]).round().clip(0, 255).astype(np.uint8),
        cv2.IMWRITE_PNG_COMPRESSION,
        2,
    )
    scrivi(PRIOR / f"views/{v}/{k:06d}_w.png", (W * 255).astype(np.uint8), cv2.IMWRITE_PNG_COMPRESSION, 2)


def nel_viso(p, k):
    q = (p - TT[k]) @ RV[k]
    ov = cv2.convexHull((FV[:, :2] * 1.02 * 1e4).astype(np.float32))
    d = np.array([cv2.pointPolygonTest(ov, (float(a), float(b)), False) for a, b in q[:, :2] * 1e4])
    i = np.argmin(((q[:, None, :2] - FV[None, ::4, :2]) ** 2).sum(-1), 1)
    return (d >= 0) & (q[:, 2] > FV[::4][i, 2] - 0.03) & (q[:, 2] < 0.2)


# --- mani
DITA = [(1, 2, 0.012, 0.011), (2, 3, 0.011, 0.010), (3, 4, 0.010, 0.009)] + [
    (a + i, a + i + 1, r, q)
    for a in (5, 9, 13, 17)
    for i, (r, q) in enumerate(((0.0105, 0.0095), (0.0095, 0.0085), (0.0085, 0.0075)))
]
PALMO = [(0, 1, 5), (1, 2, 5), (0, 5, 9), (0, 9, 13), (0, 13, 17)]
OSSA = [(a, b) for a, b, _, _ in DITA] + [(0, 1), (0, 5), (0, 9), (0, 13), (0, 17)]
SM = np.load(PUNTI / "mani3d.npz")["S"]
SK = np.stack([XS[:, 91:112], XS[:, 112:133]], 1)


def mano(X, n, r):
    """Punti e normali sulla superficie di una mano."""
    pts, nor = [], []
    L = np.array([np.linalg.norm(X[b] - X[a]) * (p + q) for a, b, p, q in DITA])
    m = np.maximum((n * 0.62 * L / L.sum()).astype(int), 4)
    for (a, b, p, q), c in zip(DITA, m):
        d = X[b] - X[a]
        l = np.linalg.norm(d) + 1e-9
        d = d / l
        punta = b in (4, 8, 12, 16, 20)
        s = r.uniform(-0.1, 1.12 if punta else 1.05, c)
        u = np.cross(d, [0.3, 0.5, 0.8])
        u /= np.linalg.norm(u)
        v = np.cross(d, u)
        t = r.uniform(0, 2 * np.pi, c)
        o = np.cos(t)[:, None] * u + np.sin(t)[:, None] * v
        R = np.interp(s, [0, 1, 1.12], [p, q, q * 0.4])
        pts.append(X[a] + s[:, None] * l * d + o * R[:, None])
        nor.append(o)
    T = np.array(PALMO)
    fn = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])
    ar = np.linalg.norm(fn, axis=1) + 1e-12
    fn /= ar[:, None]
    c = n - sum(m)
    i = r.choice(len(T), c, p=ar / ar.sum())
    w = r.dirichlet((1, 1, 1), c)
    g = np.where(r.random(c) < 0.5, 1, -1)[:, None]
    q = (X[T[i]] * w[..., None]).sum(1)
    pts.append(q + fn[i] * g * r.uniform(0.009, 0.012, (c, 1)))
    nor.append(fn[i] * g)
    return np.concatenate(pts), np.concatenate(nor)


def colora(Y, nn, k):
    col = np.zeros((len(Y), 3))
    pes = np.full(len(Y), 1e-6)
    for c in DAV:
        j = fotogramma(c, k)
        I = leggi(c, j)
        m = cv2.erode(cv2.imread(str(DATI / f"masks/{c}/{j:06d}.png"), 0), np.ones((5, 5), np.uint8))
        u, z = prj(CAMD[c], Y)
        o = -CAMD[c][1].T @ CAMD[c][2]
        d = o - Y
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        ui = u.round().astype(int)
        q = (ui >= 0).all(1) & (ui[:, 0] < I.shape[1]) & (ui[:, 1] < I.shape[0])
        ui = np.clip(ui, 0, [I.shape[1] - 1, I.shape[0] - 1])
        w = np.clip((d * nn).sum(1), 0, 1) ** 3 * q * (m[ui[:, 1], ui[:, 0]] > 200)
        g = (ui // 6) @ [1, 4096]
        D = {}
        [D.__setitem__(a, min(D.get(a, 9.0), b)) for a, b in zip(g.tolist(), z.tolist())]
        w = w * (z < np.array([D[a] for a in g.tolist()]) + 0.012)  # solo quello che la camera vede davvero
        col += I[ui[:, 1], ui[:, 0]] * w[:, None]
        pes += w
    C = col / pes[:, None]
    b = pes > 0.02
    pelle = np.median(C[b], 0) if b.sum() > 30 else np.array([150.0, 110, 90])
    L = C.mean(1)
    strano = b & (L < pelle.mean() * 0.45)
    C[~b | strano] = pelle * 0.9
    return C.clip(0, 255)


def distanza(p, X):
    d = np.full(len(p), 9.0)
    for a, b in OSSA:
        v = X[b] - X[a]
        s = np.clip(((p - X[a]) @ v) / (v @ v + 1e-9), 0, 1)
        d = np.minimum(d, np.linalg.norm(p - X[a] - s[:, None] * v, axis=1))
    return d


def passata3(k, vecchi):
    S = SM[k]
    H = [h for h in (0, 1) if np.isfinite(S[h]).all()]
    if not H:
        return np.ones(len(vecchi), bool), np.zeros((0, 3)), np.zeros((0, 3))
    r = np.random.default_rng(k)
    tieni = np.ones(len(vecchi), bool)
    for h in H:
        for X in (S[h], SK[k, h]):
            tieni &= ~((distanza(vecchi, X) < 0.045) & (np.linalg.norm(vecchi - X[0], axis=1) > 0.035))
    A = [mano(S[h], 1800, r) for h in H]
    Y = np.concatenate([x[0] for x in A])
    C = np.concatenate([colora(*x, k) for x in A])
    B = [mano(S[h], 16000, r) for h in H]
    Yb = np.concatenate([x[0] for x in B])
    Cb = np.concatenate([colora(*x, k) for x in B])
    corpo = vecchi[tieni]
    for v, cam in ANELLO.items():
        g = cv2.imread(str(PRIOR / f"views/{v}/{k:06d}.png"), -1)
        w = cv2.imread(str(PRIOR / f"views/{v}/{k:06d}_w.png"), 0).astype(np.float32)
        hh, ww = w.shape
        s = cam[0][0, 0] / 2.5
        zona = np.zeros((hh, ww), np.uint8)
        for h in H:
            for X in (S[h], SK[k, h]):
                cv2.fillConvexPoly(zona, cv2.convexHull(prj(cam, X[1:])[0].round().astype(np.int32)), 1)
        zona = cv2.dilate(zona, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(0.026 * s) + 1,) * 2))

        def prof(X, n):
            u, z = prj(cam, X)
            ui = u.round().astype(int)
            q = (ui >= 0).all(1) & (ui[:, 0] < ww) & (ui[:, 1] < hh)
            Z = np.full((hh, ww), 9.0, np.float32)
            np.minimum.at(Z, (ui[q, 1], ui[q, 0]), z[q].astype(np.float32))
            return cv2.erode(Z, np.ones((n, n), np.uint8)), ui, z, q

        Zc = prof(corpo, 9)[0]
        Zm, ui, z, q = prof(Yb, 3)
        o = np.nonzero(q)[0]
        o = o[np.argsort(-z[o])]
        I = np.zeros((hh, ww, 3), np.float32)
        M = np.zeros((hh, ww), np.uint8)
        I[ui[o, 1], ui[o, 0]] = Cb[o][:, ::-1]
        M[ui[o, 1], ui[o, 0]] = 1
        p = M.astype(np.float32)
        I = cv2.GaussianBlur(I * p[..., None], (0, 0), 0.8) / (
            cv2.GaussianBlur(p, (0, 0), 0.8)[..., None] + 1e-4
        )
        M = cv2.morphologyEx(M, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) & (Zm < Zc + 0.02)
        bordo = cv2.dilate(M, np.ones((5, 5), np.uint8)) > 0
        dentro = cv2.erode(M, np.ones((3, 3), np.uint8)) > 0
        vuoto = (zona > 0) & ~bordo & (cv2.dilate(g[..., 3], np.ones((3, 3), np.uint8)) < 20)
        w = np.where(zona > 0, 0, w)
        f = np.interp(delta(int(v[1:]), AF), [25, 60], [0.25, 1])
        w[vuoto] = 255 * 0.5 * f
        w[dentro] = 255 * 0.35 * f
        w[bordo & ~dentro] = 0
        g[M > 0, :3] = I[M > 0].clip(0, 255)
        g[..., 3] = np.where(M > 0, 255, np.where(vuoto, 0, g[..., 3]))
        scrivi(PRIOR / f"views/{v}/{k:06d}.png", g, cv2.IMWRITE_PNG_COMPRESSION, 2)
        scrivi(
            PRIOR / f"views/{v}/{k:06d}_w.png",
            np.minimum(w, 255).round().astype(np.uint8),
            cv2.IMWRITE_PNG_COMPRESSION,
            2,
        )
    return tieni, Y, C


def avvia(r):
    global RESA
    RESA = r
    cv2.setNumThreads(1)


def tutto(k):
    """Le tre passate su un fotogramma. Restituisce i punti di partenza."""
    _, P_, C, persi, vol = passata1(k)
    viso_zero(k)
    X, Cx, nn = viso_punti(k, 90000, 0)
    [profilo(v, k, X, Cx, nn) for v in AZV]
    q = nel_viso(P_, k)
    A, Ca, _ = viso_punti(k, 3000, 700)
    P_, C = np.concatenate([P_[~q], A]), np.concatenate([C[~q], Ca])
    t, Y, Cy = passata3(k, P_.astype(float))
    return k, np.concatenate([P_[t], Y]).astype(np.float32), np.concatenate([C[t], Cy]), persi, vol


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    F = [k for k in F if len(sys.argv) < 3 or DOVE[k][0] == int(sys.argv[2])]
    shutil.rmtree(PRIOR, ignore_errors=True)
    PRIOR.mkdir(parents=True)
    r = resa()
    print("resa delle camere", {c: np.round(v, 2).tolist() for c, v in r.items()}, flush=True)
    with Pool(n, avvia, (r,)) as P:
        g = dict(zip(F, P.map(rotto, F, 4)))
        buoni = [k for k in F if g[k] < 3]
        print(
            "fotogrammi rovinati:",
            {k: int(v) for k, v in g.items() if v >= 3},
            "viste dubbie",
            int(sum(v for v in g.values() if v < 3)),
            flush=True,
        )
        ris = P.map(tutto, buoni, 2)
    if len(buoni) < len(F) * 0.5:
        print("troppi fotogrammi rovinati")
        sys.exit(1)
    np.savez(
        PRIOR / "partenza.npz",
        **{f"{a}{k}": v for k, p, c, _, _ in ris for a, v in (("p", p), ("c", c.astype(np.uint8)))},
    )
    V = {}
    for v, (K, R, t) in ANELLO.items():
        V[v] = dict(width=X1 - X0, height=Y1 - Y0, K=K.tolist(), R=R.tolist(), t=t.tolist())
    for v, az in AZV.items():
        K, R, t = cam_viso(az)
        V[v] = dict(width=LV, height=LV, K=K.tolist(), R=R.tolist(), t=t.tolist())
    (PRIOR / "prior.json").write_text(json.dumps(dict(frames=buoni, views=V)))
    p = np.array([x[3] for x in ris])
    print(
        "tagliato fuori dalle sagome vere: media %.1f%% massimo %.1f%%" % (p.mean() * 100, p.max() * 100),
        "volume",
        min(x[4] for x in ris),
        max(x[4] for x in ris),
    )
    print("VISTE PRONTE", len(buoni), "fotogrammi per", len(V), "viste")
