"""Un corpo solo per tutto il video.

Invece di ricostruire ogni istante da capo, i Gaussiani stanno in una posa di riferimento e restano gli stessi
dall'inizio alla fine. Li muovono dei nodi sparsi sulla superficie: partono da scheletro, mani e viso e poi si
aggiustano sulle riprese. Cosi' ogni pezzo di stoffa o di pelle viene visto da tutti i fotogrammi del video.
"""

import math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F


# ---------------------------------------------------------------- ossa
def _n(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _base(d, h):
    """Terna con l'asse z lungo d e x il piu' vicino possibile ad h. [K,3] -> [K,3,3] a colonne."""
    z = _n(d)
    x = _n(h - (h * z).sum(-1, keepdims=True) * z)
    return np.stack([x, np.cross(z, x), z], -1)


def _liscia(v, s):
    r = int(3 * s) + 1
    g = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
    g /= g.sum()
    p = np.pad(v, ((r, r),) + ((0, 0),) * (v.ndim - 1), "edge")
    return sum(w * p[i : i + len(v)] for i, w in enumerate(g))


def _q(R):
    from scipy.spatial.transform import Rotation

    q = Rotation.from_matrix(R.reshape(-1, 3, 3)).as_quat()[:, [3, 0, 1, 2]].reshape(R.shape[:-2] + (4,))
    return q


def _R(q):
    w, x, y, z = np.moveaxis(_n(q), -1, 0)
    return np.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ],
        -1,
    ).reshape(q.shape[:-1] + (3, 3))


def _mezzo(Ra, Rb, a):
    qa, qb = _q(Ra), _q(Rb)
    qb = np.where((qa * qb).sum(-1, keepdims=True) < 0, -qb, qb)
    return _R(qa * (1 - a) + qb * a)


def riempi_mani(S, X):
    """Dove le mani precise mancano uso quelle dello scheletro, spostate con continuita'."""
    N = len(S)
    K = np.stack([X[:, 91:112], X[:, 112:133]], 1)
    O = np.empty_like(K)
    for h in (0, 1):
        i = np.nonzero(np.isfinite(S[:, h, 0, 0]))[0]
        if not len(i):
            O[:, h] = K[:, h]
            continue
        D = (S[i, h] - K[i, h]).reshape(len(i), -1)
        D = np.stack([np.interp(np.arange(N), i, D[:, j]) for j in range(63)], 1)
        O[:, h] = K[:, h] + D.reshape(N, 21, 3)
    return O


def ossa(X, M, Rt, tt):
    """Trasformazioni rigide per fotogramma. Ritorna nomi, R [K,B,3,3], o [K,B,3], segmenti (a, b, raggio), parentele."""
    from scipy.ndimage import median_filter

    X = X.copy()
    X[:, 11:23] = _liscia(median_filter(X[:, 11:23], size=(9, 1, 1), mode="nearest"), 1.5)
    M = median_filter(M, size=(3, 1, 1, 1), mode="nearest")
    N = len(X)
    L = {}
    mid = lambda a, b: (X[:, a] + X[:, b]) / 2
    anche, spalle = mid(11, 12), mid(5, 6)
    su = spalle - anche

    def metti(nome, R, o, a, b, r, padre):
        L[nome] = (R, o, a, b, r, padre)

    Rb = _base(su, X[:, 11] - X[:, 12])
    Rt_ = _base(su, X[:, 5] - X[:, 6])
    testa_su = Rt[:, :, 1]
    metti("bacino", Rb, anche, X[:, 11], X[:, 12], 0.15, None)
    metti(
        "vita", _mezzo(Rb, Rt_, 0.5), (anche + spalle) / 2, anche + su * 0.3, anche + su * 0.6, 0.17, "bacino"
    )
    metti("petto", Rt_, spalle, anche + su * 0.72, anche + su * 0.92, 0.17, "vita")
    metti(
        "collo",
        _mezzo(Rt_, Rt, 0.5),
        spalle * 0.5 + tt * 0.5,
        spalle + su * 0.04,
        spalle + su * 0.1 + (tt - spalle) * 0.25,
        0.07,
        "petto",
    )
    metti(
        "testa",
        Rt,
        tt,
        tt - Rt[:, :, 2] * 0.07 + testa_su * 0.0,
        tt - Rt[:, :, 2] * 0.07 + testa_su * 0.08,
        0.10,
        "collo",
    )
    for l, (s, g, p, an, gi, ca, al, tal), h in (
        ("sx", (5, 7, 9, 11, 13, 15, 17, 19), 0),
        ("dx", (6, 8, 10, 12, 14, 16, 20, 22), 1),
    ):
        S, G = X[:, s], X[:, g]
        P = M[:, h, 0]
        H = M[:, h]
        n = np.cross(G - S, P - G)
        n = _liscia(n, 1.5)
        metti("braccio_" + l, _base(G - S, n), S, S, G, 0.07, "petto")
        metti("avambraccio_" + l, _base(P - G, n), G, G, G + (P - G) * 0.55, 0.055, "braccio_" + l)
        dm = (H[:, 5] + H[:, 17]) / 2 - H[:, 0]
        tr = H[:, 5] - H[:, 17]
        pal = np.cross(dm, tr)
        Rm = _base(dm, tr)
        metti(
            "polso_" + l,
            _base(P - G, _liscia(tr, 1.0)),
            P,
            G + (P - G) * 0.65,
            G + (P - G) * 0.95,
            0.04,
            "avambraccio_" + l,
        )
        metti("mano_" + l, Rm, H[:, 0], H[:, 0] + dm * 0.2, (H[:, 5] + H[:, 17]) / 2, 0.035, "polso_" + l)
        for d, j0 in enumerate((1, 5, 9, 13, 17)):
            for f in range(3):
                j = j0 + f
                metti(
                    f"dito{d}{f}_{l}",
                    _base(H[:, j + 1] - H[:, j], pal if d == 0 else tr),
                    H[:, j],
                    H[:, j],
                    H[:, j + 1],
                    0.011,
                    "mano_" + l if f == 0 else f"dito{d}{f - 1}_{l}",
                )
        lato = X[:, 11] - X[:, 12]
        metti(
            "coscia_" + l,
            _base(X[:, gi] - X[:, an], lato),
            X[:, an],
            X[:, an] + (X[:, gi] - X[:, an]) * 0.12,
            X[:, gi],
            0.09,
            "bacino",
        )
        metti(
            "gamba_" + l, _base(X[:, ca] - X[:, gi], lato), X[:, gi], X[:, gi], X[:, ca], 0.065, "coscia_" + l
        )
        metti(
            "piede_" + l,
            _base(X[:, al] - X[:, tal], np.tile([[0, 0, 1.0]], (N, 1))),
            X[:, ca],
            X[:, tal],
            X[:, al],
            0.05,
            "gamba_" + l,
        )
    nomi = list(L)
    B = len(nomi)
    R = np.stack([L[x][0] for x in nomi], 1)
    o = np.stack([L[x][1] for x in nomi], 1)
    seg = (
        np.stack([L[x][2] for x in nomi], 1),
        np.stack([L[x][3] for x in nomi], 1),
        np.array([L[x][4] for x in nomi]),
    )
    V = np.eye(B, dtype=bool)
    for i, x in enumerate(nomi):
        if L[x][5]:
            j = nomi.index(L[x][5])
            V[i, j] = V[j, i] = True
    # la stoffa delle spalle e dei fianchi e' continua
    for a, b in (
        ("braccio_sx", "collo"),
        ("braccio_dx", "collo"),
        ("vita", "coscia_sx"),
        ("vita", "coscia_dx"),
        ("bacino", "petto"),
        ("coscia_sx", "coscia_dx"),
    ):
        i, j = nomi.index(a), nomi.index(b)
        V[i, j] = V[j, i] = True
    return nomi, R, o, seg, V


def a_capsule(p, a, b, r):
    v = b - a
    s = np.clip(((p[:, None] - a) * v).sum(-1) / np.maximum((v * v).sum(-1), 1e-9), 0, 1)
    return np.linalg.norm(p[:, None] - a - s[..., None] * v, axis=-1) / r


def riferimento(X, M, ok):
    """Il fotogramma in cui braccia, mani e dita stanno piu' staccate fra loro e si muovono meno."""
    w = X[:, [9, 10]]
    c = (X[:, 5] + X[:, 6] + X[:, 11] + X[:, 12]) / 4
    lib = np.minimum(
        np.linalg.norm(w[:, 0] - w[:, 1], axis=1), np.linalg.norm(w - c[:, None], axis=-1).min(1)
    )
    gom = np.linalg.norm(
        X[:, [7, 8]] - np.stack([X[:, 5] * 0.4 + X[:, 11] * 0.6, X[:, 6] * 0.4 + X[:, 12] * 0.6], 1), axis=-1
    ).min(1)
    T = M[:, :, [8, 12, 16, 20]]
    ap = np.linalg.norm(T[:, :, 1:] - T[:, :, :-1], axis=-1).min(-1).min(1)
    v = np.linalg.norm(np.gradient(X[:, [9, 10]], axis=0), axis=-1).max(1)
    s = (
        0.8 * np.minimum(np.linalg.norm(w[:, 0] - w[:, 1], axis=1), 0.6)
        + np.minimum(lib, 0.35)
        + np.minimum(gom, 0.2)
        + 4 * np.minimum(ap, 0.025)
        - 10 * v
    )
    s[~ok] = -9
    s[:3] = s[-3:] = -9
    return int(s.argmax())


def sparsi(p, passo, primi=None):
    """Punti distanti almeno passo[i] l'uno dall'altro."""
    from scipy.spatial import cKDTree

    t = cKDTree(p)
    vivo = np.ones(len(p), bool)
    scelti = []
    if primi is not None:
        for q, r in primi:
            for i in t.query_ball_point(q, r):
                vivo[i] = False
    for i in np.random.default_rng(0).permutation(len(p)):
        if vivo[i]:
            scelti.append(i)
            vivo[t.query_ball_point(p[i], passo[i])] = False
    return np.array(scelti)


# ---------------------------------------------------------------- modello
def qmul(a, b):
    w, x, y, z = a.unbind(-1)
    W, X, Y, Z = b.unbind(-1)
    return torch.stack(
        [
            w * W - x * X - y * Y - z * Z,
            w * X + x * W + y * Z - z * Y,
            w * Y - x * Z + y * W + z * X,
            w * Z + x * Y - y * X + z * W,
        ],
        -1,
    )


def ruota(q, v):
    u = q[..., 1:]
    t = 2 * torch.cross(u, v, dim=-1)
    return v + q[..., :1] * t + torch.cross(u, t, dim=-1)


def qexp(r):
    a = r.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return torch.cat([torch.cos(a / 2), torch.sin(a / 2) / a * r], -1)


def coseni(N, B):
    """Come puo' cambiare lentamente il colore: pieghe e ombre."""
    t = (torch.arange(N) + 0.5) / N
    return torch.stack([torch.cos(math.pi * (b + 1) * t) for b in range(B)], 1)


class Corpo(nn.Module):
    PASSO = 8  # un nodo di controllo grosso ogni tanti fotogrammi

    def __init__(self, nodi, pos, quat, vicini, raggi, BASI=10):
        super().__init__()
        N = pos.shape[0]
        f = lambda n, x: self.register_buffer(n, torch.as_tensor(x))
        f("nodi", np.float32(nodi))
        f("pos", np.float32(pos))
        f("quat", np.float32(quat))
        f("vicini", np.int64(vicini))
        f("raggi", np.float32(raggi))
        f("basi", coseni(N, BASI))
        m = len(nodi)
        G = (N - 1) // self.PASSO + 4
        self.grosso = nn.Embedding(G, m * 6, sparse=True)
        self.fine = nn.Embedding(N, m * 6, sparse=True)
        nn.init.zeros_(self.grosso.weight)
        nn.init.zeros_(self.fine.weight)
        self.N = N
        self.cotto = None

    def mossa(self, k):
        """Posizione e rotazione dei nodi ai fotogrammi interi k [T]."""
        k = k.clamp(0, self.N - 1)
        u = k.float() / self.PASSO
        i = u.floor().long()
        t = (u - i)[:, None, None]
        b = [
            (1 - t) ** 3 / 6,
            (3 * t**3 - 6 * t**2 + 4) / 6,
            (-3 * t**3 + 3 * t**2 + 3 * t + 1) / 6,
            t**3 / 6,
        ]
        m = len(self.nodi)
        d = self.fine(k).view(-1, m, 6) + sum(w * self.grosso(i + j).view(-1, m, 6) for j, w in enumerate(b))
        return self.pos[k] + d[..., :3] * 0.01, F.normalize(
            qmul(qexp(d[..., 3:] * 0.1), self.quat[k]), dim=-1
        )  # centimetri e decimi di radiante

    def pesi(self, x):
        with torch.no_grad():
            p = torch.cat([torch.cdist(y, self.nodi).argmin(1) for y in x.split(50000)])
        i = self.vicini[p]
        d = ((x[:, None] - self.nodi[i]) ** 2).sum(-1)
        w = torch.exp(-d / (2 * (self.raggi[i] * 0.75) ** 2)) + 1e-9
        return i, w / w.sum(1, keepdim=True)

    def stato(self, P, f, ip=None, mv=None):
        """Gaussiani al tempo f (anche a meta' fra due fotogrammi)."""
        f = min(max(float(f), 0.0), self.N - 1.0)
        a = min(int(f), self.N - 2)
        t = f - a
        if mv is not None:
            pn, qn = mv
        elif self.cotto is not None:
            pn, qn = self.cotto[0][a : a + 2], self.cotto[1][a : a + 2]
        else:
            pn, qn = self.mossa(torch.tensor([a, a + 1], device=self.nodi.device))
        q1 = torch.where((qn[0] * qn[1]).sum(-1, keepdim=True) < 0, -qn[1], qn[1])
        p = pn[0] * (1 - t) + pn[1] * t
        q = F.normalize(qn[0] * (1 - t) + q1 * t, dim=-1)
        x = P["means"]
        i, w = ip or self.pesi(x)
        qi = q[i]
        y = (w[..., None] * (ruota(qi, x[:, None] - self.nodi[i]) + p[i])).sum(1)
        s = torch.where((qi * qi[:, :1]).sum(-1, keepdim=True) < 0, -1.0, 1.0)
        qg = F.normalize((w[..., None] * qi * s).sum(1), dim=-1)
        b = self.basi[a] * (1 - t) + self.basi[a + 1] * t
        return dict(
            means=y,
            quats=qmul(qg, F.normalize(P["quats"], dim=-1)),
            scales=torch.exp(P["scales"]),
            opacities=torch.sigmoid(P["opacities"]),
            colors=self.tinge(P, b),
        ), (pn, qn)

    @staticmethod
    def tinge(P, b):
        """Nel tempo cambia solo la luce (pieghe, ombre), non la tinta."""
        if P["amp"].shape[1] == len(b):
            return (
                P["rgb"] * torch.exp((P["amp"] * b[None]).sum(1, keepdim=True).clamp(-1.5, 1.5))
            ).clamp_min(0)
        return (P["rgb"] + (P["amp"].view(-1, len(b), 3) * b[None, :, None]).sum(1)).clamp_min(0)

    def cuoci(self):
        with torch.no_grad():
            r = [
                self.mossa(torch.arange(a, min(a + 60, self.N), device=self.nodi.device))
                for a in range(0, self.N, 60)
            ]
            self.cotto = torch.cat([x[0] for x in r]), torch.cat([x[1] for x in r])
        return self


def costruisci(X, S, R, t, F0, M, k0, punti, nodi=None):
    """Nodi e loro traiettoria iniziale. punti = superficie nel fotogramma di riferimento."""
    nomi, Rb, ob, (sa, sb, r), V = ossa(X, M, R, t)
    d = a_capsule(punti, sa[k0], sb[k0], r)
    g = d.argmin(1)
    fine = np.array([x.startswith(("dito", "mano")) for x in nomi])
    testa = nomi.index("testa")
    collo = nomi.index("collo")
    viso = S[k0][::3]
    passo = np.where(fine[g], 0.014, np.where((g == testa) | (g == collo), 0.025, 0.045))
    vicino = (
        np.min(np.linalg.norm(punti[:, None] - viso[None], axis=-1), 1) < 0.012
        if len(viso)
        else np.zeros(len(punti), bool)
    )
    buoni = (d.min(1) < 4) & ~vicino
    idx = np.nonzero(buoni)[0]
    idx = idx[sparsi(punti[idx], passo[idx])]
    if nodi is not None:  # stessi nodi di un corpo gia' allenato, traiettorie ricalcolate
        idx = np.arange(len(nodi) - len(viso))
        punti = np.asarray(nodi, float)[idx]
        g = a_capsule(punti, sa[k0], sb[k0], r).argmin(1)
        viso = np.asarray(nodi, float)[len(idx) :]
    nd = np.concatenate([punti[idx], viso])
    gr = np.concatenate([g[idx], np.full(len(viso), testa)])
    dn = a_capsule(nd, sa[k0], sb[k0], r)
    dn = np.where(V[gr], dn, 99)
    w = np.exp(-(np.maximum(dn - dn.min(1, keepdims=True), 0) ** 2) / (2 * 0.22**2))
    w /= w.sum(1, keepdims=True)
    w[len(idx) :] = 0
    w[len(idx) :, testa] = 1
    Rr = Rb @ np.swapaxes(Rb[k0], -1, -2)[None]
    q = _q(Rr)
    K, B = q.shape[:2]
    pos = np.einsum(
        "nb,kbni->kni", w, np.einsum("kbij,bnj->kbni", Rr, nd[None] - ob[k0][:, None]) + ob[:, :, None]
    )
    s = np.sign(np.einsum("kbi,kni->kbn", q, q[:, w.argmax(1)]))
    s[s == 0] = 1
    qn = _n(np.einsum("nb,kbn,kbi->kni", w, s, q))
    pos[:, len(idx) :] = S[:, ::3]
    D = np.linalg.norm(nd[:, None] - nd[None], axis=-1)
    D2 = np.where(V[gr][:, gr], D, 9.0)
    vic = np.argsort(D2, 1)[:, :9]
    dv = np.take_along_axis(D2, vic, 1)
    vic = np.where(dv < 9, vic, vic[:, :1])
    rag = np.clip(dv[:, 1:4].mean(1), 0.006, 0.06)
    print("nodi", len(nd), "di cui viso", len(viso), "mani", int(fine[gr].sum()), "| riferimento", k0)
    return nd, pos, qn, vic, rag, gr, nomi


def salva(p, C, P, extra):
    C.cuoci()
    torch.save(
        dict(
            nodi=C.nodi.cpu(),
            pos=C.cotto[0].cpu(),
            quat=C.cotto[1].cpu(),
            vicini=C.vicini.cpu(),
            raggi=C.raggi.cpu(),
            basi=C.basi.shape[1],
            P={k: v.detach().cpu() for k, v in P.items()},
            extra=extra,
        ),
        p,
    )
    C.cotto = None


class CorpoRun:
    """Stessa faccia di mister4d.run.Run, per i video."""

    def __init__(self, p, device="cpu"):
        d = torch.load(p, map_location="cpu", weights_only=False)
        self.device = torch.device(device)
        self.C = Corpo(
            d["nodi"].numpy(),
            d["pos"].numpy(),
            d["quat"].numpy(),
            d["vicini"].numpy(),
            d["raggi"].numpy(),
            d["basi"],
        ).to(device)
        self.C.cotto = (self.C.pos, self.C.quat)
        self.P = {k: v.to(device) for k, v in d["P"].items()}
        self.extra = d["extra"]
        self.num_frames = self.C.N
        with torch.no_grad():
            self.ip = self.C.pesi(self.P["means"])

    def stato(self, f):
        with torch.no_grad():
            return self.C.stato(self.P, f, self.ip)[0]

    def camera_colors(self, f):
        return self.extra["colori"]
