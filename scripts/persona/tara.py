"""Taratura delle camere dal pannello a scacchi. Prima parte: trova il pannello in tutti i fotogrammi.
uso: tara.py <ripresa>"""

from multiprocessing import Pool
from comune import *
from mister4d.charuco import BoardSpec, Detector

PANNELLO = dict(squares_x=4, squares_y=6, square=0.066, marker=0.0495, dictionary="DICT_4X4_50")


def pannello():
    f = RIP / "taratura.json"
    p = {**PANNELLO, **(json.loads(f.read_text()) if f.exists() else {})}
    return p, BoardSpec(
        int(p["squares_x"]), int(p["squares_y"]), float(p["square"]), float(p["marker"]), p["dictionary"]
    )


def cerca(f):
    cv2.setNumThreads(1)
    I = cv2.imread(f, 0)
    i, u = Detector(pannello()[1]).detect(I)
    c, k = Path(f).parent.name, int(Path(f).stem)
    if not len(i):
        return c, k, np.zeros(0, int), np.zeros((0, 2)), I.shape[::-1]
    return c, k, np.asarray(i).reshape(-1), np.asarray(u, float).reshape(-1, 2), I.shape[::-1]


def rileva(frames, uscita, n=8):
    F = sorted(str(p) for p in Path(frames).glob("*/*.jpg"))
    R = []
    with Pool(n) as P:
        for r in P.imap_unordered(cerca, F, 8):
            R.append(r)
    C = sorted({r[0] for r in R})
    q = [r for r in R if len(r[2]) >= 4]
    print("pannello visto in fotogrammi:", {c: sum(r[0] == c for r in q) for c in C}, flush=True)
    np.savez(
        uscita,
        cam=np.concatenate([np.full(len(r[2]), C.index(r[0])) for r in q]),
        k=np.concatenate([np.full(len(r[2]), r[1]) for r in q]),
        i=np.concatenate([r[2] for r in q]),
        u=np.concatenate([r[3] for r in q]),
        nomi=np.array(C),
        misure=np.array([next(r[4] for r in R if r[0] == c) for c in C]),
    )


# --- seconda parte: posizione e obiettivo di ogni camera, tutte insieme
import math
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix


def rod(v):
    """Vettori di rotazione -> matrici, tutti insieme."""
    a = np.linalg.norm(v, axis=-1, keepdims=True)
    a = np.where(a < 1e-9, 1e-9, a)
    x, y, z = np.moveaxis(v / a, -1, 0)
    K = np.zeros(v.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0], K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -z, y, z, -x, -y, x
    a = a[..., None]
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def proietta(I, Y):
    """I = log f, cx, cy, k1, k2"""
    x, y = Y[..., 0] / Y[..., 2], Y[..., 1] / Y[..., 2]
    r = x * x + y * y
    d = 1 + I[..., 3] * r + I[..., 4] * r * r
    f = np.exp(I[..., 0])
    return np.stack([f * x * d + I[..., 1], f * y * d + I[..., 2]], -1)


def mat(r, t):
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = r, np.asarray(t).reshape(3)
    return M


def vec(M):
    return np.concatenate([cv2.Rodrigues(M[:3, :3])[0][:, 0], M[:3, 3]])


def medoide(L):
    c = [
        sum(np.linalg.norm(A[:3, 3] - B[:3, 3]) + np.linalg.norm(A[:3, :3] - B[:3, :3]) / 2 for B in L)
        for A in L
    ]
    return L[int(np.argmin(c))]


def risolvi(npz, corpo=None, rif="front"):
    """corpo = punti dello scheletro visti da ogni camera {nome: (pixel [istanti, giunti, 2], buoni)}: aiuta le camere che vedono poco il pannello."""
    p, s = pannello()
    P3 = s.corners_3d()
    z = np.load(npz)
    nomi = [str(x) for x in z["nomi"]]
    mis = z["misure"]
    D = {}
    for c, k, i, u in zip(z["cam"], z["k"], z["i"], z["u"]):
        D.setdefault((int(c), int(k)), []).append((int(i), *u))
    D = {a: (np.array([x[0] for x in v]), np.array([x[1:] for x in v])) for a, v in D.items() if len(v) >= 6}
    passo = int(np.median(np.diff(sorted({k for _, k in D}))))

    def fermo(c, k):
        """Quanti pixel si muove il pannello attorno a questo istante: da fermo e' nitido e le camere non devono essere sincrone."""
        m = [
            np.median(
                np.linalg.norm(
                    D[c, k][1][np.isin(D[c, k][0], D[c, j][0])] - D[c, j][1][np.isin(D[c, j][0], D[c, k][0])],
                    axis=1,
                )
            )
            for j in (k - passo, k + passo)
            if (c, j) in D and np.isin(D[c, j][0], D[c, k][0]).any()
        ]
        return min(m) if m else 99.0

    moto = {a: fermo(*a) for a in D}
    I0 = {}
    posa = {}
    for c in range(len(nomi)):  # ogni camera per conto suo: solo la focale, su viste ferme e diverse fra loro
        w, h = map(int, mis[c])
        q = sorted((k for a, k in D if a == c), key=lambda k: moto[c, k] - 0.3 * len(D[c, k][0]))
        q = q[: 200 : max(1, min(len(q), 200) // 50)]
        K = np.array([[w * 0.6, 0, w / 2 - 0.5], [0, w * 0.6, h / 2 - 0.5], [0, 0, 1]])
        best = None
        for f0 in (0.3, 0.6, 1.0):
            K[0, 0] = K[1, 1] = w * f0
            e, K1, d1, _, _ = cv2.calibrateCamera(
                [P3[D[c, k][0]].astype(np.float32) for k in q],
                [D[c, k][1].astype(np.float32) for k in q],
                (w, h),
                K.copy(),
                np.zeros(5),
                flags=cv2.CALIB_USE_INTRINSIC_GUESS
                | cv2.CALIB_FIX_ASPECT_RATIO
                | cv2.CALIB_FIX_PRINCIPAL_POINT
                | cv2.CALIB_ZERO_TANGENT_DIST
                | cv2.CALIB_FIX_K2
                | cv2.CALIB_FIX_K3,
            )
            if best is None or e < best[0]:
                best = e, K1, d1.reshape(-1)
        e, K1, d1 = best
        I0[c] = np.array([math.log(K1[0, 0]), K1[0, 2], K1[1, 2], np.clip(d1[0], -0.5, 0.5), 0.0])
        print(nomi[c], "da sola: focale", round(K1[0, 0]), "errore", round(e, 2), flush=True)
        Kc, dc = K1, np.array([d1[0], 0, 0, 0, 0.0])
        for (a, k), (i, u) in D.items():
            if a != c:
                continue
            ok, r, t = cv2.solvePnP(P3[i], u, Kc, dc, flags=cv2.SOLVEPNP_IPPE)
            if ok:
                posa[c, k] = mat(cv2.Rodrigues(r)[0], t)
    r0 = nomi.index(rif)
    T = {r0: np.eye(4)}  # catena delle camere, passando dal pannello visto insieme
    while len(T) < len(nomi):
        cand = {}
        for a in T:
            for b in range(len(nomi)):
                if b not in T:
                    k = [k for (c, k) in posa if c == b and (a, k) in posa]
                    k = sorted(k, key=lambda k: moto[a, k] + moto[b, k])[:60]
                    cand[a, b] = k
        (a, b), k = max(cand.items(), key=lambda x: len(x[1]))
        if len(k) < 3:
            sys.exit(
                f"La camera {nomi[b]} non vede mai il pannello insieme alle altre: rifare la taratura mostrandolo anche a lei"
            )
        T[b] = medoide([posa[b, j] @ np.linalg.inv(posa[a, j]) for j in k]) @ T[a]
    # fotogrammi: visti da almeno due camere, prima i fermi, e tanti per ogni coppia
    ist = sorted({k for _, k in posa})
    vede = {k: [c for c in range(len(nomi)) if (c, k) in posa] for k in ist}
    ist = [k for k in ist if len(vede[k]) > 1]
    scelti = set()
    costo = lambda k: float(np.mean([moto[c, k] for c in vede[k]]))
    for a in range(len(nomi)):
        for b in range(a):
            scelti |= set(sorted((k for k in ist if a in vede[k] and b in vede[k]), key=costo)[:60])
    scelti = sorted(scelti)
    n = len(nomi)
    lib = [c for c in range(n) if c != r0]

    def risolvi_(scelti, I, T, tav, soglia, usa, S3=None):
        o = [(c, j, k) for j, k in enumerate(scelti) for c in vede[k] if (c, k) in usa]
        oc = np.concatenate([np.full(len(D[c, k][0]), c) for c, j, k in o])
        oj = np.concatenate([np.full(len(D[c, k][0]), j) for c, j, k in o])
        X = np.concatenate([P3[D[c, k][0]] for c, j, k in o])
        U = np.concatenate([D[c, k][1] for c, j, k in o])
        scala = np.array([mis[c][0] / 3840 for c in range(n)])[oc]
        x0 = np.concatenate(
            [
                np.concatenate([I[c] / [1, 100, 100, 1, 1] for c in range(n)]),
                np.concatenate([vec(T[c]) for c in lib]),
                np.concatenate([vec(tav[k]) for k in scelti]),
            ]
        )
        nI, nT = 5 * n, 6 * len(lib)
        nB = nI + nT + 6 * len(scelti)
        hc, hp, hu = (np.zeros(0, int), np.zeros(0, int), np.zeros((0, 2)))
        if S3 is not None:
            x0 = np.concatenate([x0, S3.reshape(-1)])
            q_ = [(nomi.index(c), *np.nonzero(ok), u) for c, (u, ok) in corpo.items()]
            hc = np.concatenate([np.full(len(a), c) for c, a, b, u in q_])
            hp = np.concatenate([a * S3.shape[1] + b for c, a, b, u in q_])
            hu = np.concatenate([u[a, b] for c, a, b, u in q_])

        def apri(x):
            return (
                x[:nI].reshape(n, 5) * [1, 100, 100, 1, 1],
                x[nI : nI + nT].reshape(-1, 6),
                x[nI + nT : nB].reshape(-1, 6),
            )

        cen = np.array([[(mis[c][0] - 1) / 2, (mis[c][1] - 1) / 2] for c in range(n)])

        def bordo(I_):  # dove il pannello non arriva la lente resta ragionevole: agli angoli corregge poco
            q2 = (cen / np.exp(I_[:, :1])) ** 2
            a = q2.sum(1)
            return np.concatenate([(I_[:, 3] * v + I_[:, 4] * v * v) / 0.15 * 3 for v in (a, a * 0.5)])

        def res(x):
            I_, C_, B_ = apri(x)
            Rc = np.zeros((n, 3, 3))
            Rc[r0] = np.eye(3)
            tc = np.zeros((n, 3))
            Rc[lib] = rod(C_[:, :3])
            tc[lib] = C_[:, 3:]
            Rb = rod(B_[:, :3])
            Y = np.einsum("nij,nj->ni", Rb[oj], X) + B_[oj, 3:]
            Y = np.einsum("nij,nj->ni", Rc[oc], Y) + tc[oc]
            e = (proietta(I_[oc], Y) - U) / scala[:, None]
            Z = (
                np.einsum("nij,nj->ni", Rc[hc], x[nB:].reshape(-1, 3)[hp]) + tc[hc]
                if len(hc)
                else np.zeros((0, 3))
            )
            g = (
                (proietta(I_[hc], Z) - hu) / (np.exp(I_[hc, 0]) * 0.012 / Z[:, 2])[:, None] * 0.12 * soglia
                if len(hc)
                else hu
            )  # lo scheletro sbaglia di un paio di centimetri: pesa poco
            return np.concatenate(
                [
                    e.reshape(-1),
                    g.reshape(-1),
                    ((I_[:, 1:3] - cen) / 12 * (3840 / mis[:, :1])).reshape(-1),
                    (I_[:, 3:] / [0.3, 0.3]).reshape(-1) * 2,
                    bordo(I_),
                ]
            )

        m = len(U)
        mh = len(hc)
        S = lil_matrix((2 * (m + mh) + 6 * n, len(x0)), dtype=int)
        r = np.arange(m)
        for a in range(5):
            S[2 * r, 5 * oc + a] = 1
            S[2 * r + 1, 5 * oc + a] = 1
        dove = np.array([lib.index(c) if c in lib else -1 for c in range(n)])[oc]
        v = dove >= 0
        for a in range(6):
            S[2 * r[v], nI + 6 * dove[v] + a] = 1
            S[2 * r[v] + 1, nI + 6 * dove[v] + a] = 1
            S[2 * r, nI + nT + 6 * oj + a] = 1
            S[2 * r + 1, nI + nT + 6 * oj + a] = 1
        for c in range(n):
            for a in range(2):
                S[2 * (m + mh) + 2 * c + a, 5 * c + 1 + a] = 1
                S[2 * (m + mh) + 2 * n + 2 * c + a, 5 * c + 3 + a] = 1
            for a in (0, 1):
                S[2 * (m + mh) + 4 * n + a * n + c, [5 * c, 5 * c + 3, 5 * c + 4]] = 1
        if mh:
            r = 2 * m + 2 * np.arange(mh)
            dove = np.array([lib.index(c) if c in lib else -1 for c in range(n)])[hc]
            v = dove >= 0
            for h_ in (0, 1):
                for a in range(5):
                    S[r + h_, 5 * hc + a] = 1
                for a in range(6):
                    S[r[v] + h_, nI + 6 * dove[v] + a] = 1
                for a in range(3):
                    S[r + h_, nB + 3 * hp + a] = 1
        q = least_squares(
            res, x0, jac_sparsity=S, loss="soft_l1", f_scale=soglia, x_scale="jac", method="trf", max_nfev=60
        )
        I_, C_, B_ = apri(q.x)
        e = np.linalg.norm(res(q.x)[: 2 * m].reshape(-1, 2), axis=1)
        T2 = {r0: np.eye(4), **{c: mat(rod(C_[a, :3]), C_[a, 3:]) for a, c in enumerate(lib)}}
        return (
            {c: I_[c] for c in range(n)},
            T2,
            {k: mat(rod(B_[j, :3]), B_[j, 3:]) for j, k in enumerate(scelti)},
            {(c, k): float(np.median(e[(oc == c) & (oj == j)])) for c, j, k in o},
        )

    I, usa = I0, set(posa)
    tav = {
        k: np.linalg.inv(T[c]) @ posa[c, k]
        for k in scelti
        for c in [min(vede[k], key=lambda c: np.linalg.norm(posa[c, k][:3, 3]))]
    }
    for giro, (soglia, taglia) in enumerate(((20.0, 25.0), (5.0, 6.0), (1.5, 3.0), (1.0, 2.5))):
        I, T, tav, e = risolvi_(scelti, I, T, tav, soglia, usa)
        usa -= {a for a, v in e.items() if v > taglia}
        scelti = [k for k in scelti if sum((c, k) in usa for c in vede[k]) > 1]
        print(
            "giro",
            giro + 1,
            "errore mediano per camera",
            {nomi[c]: round(float(np.median([v for a, v in e.items() if a[0] == c])), 2) for c in range(n)},
            "istanti",
            len(scelti),
            {nomi[c]: sum((c, k) in usa for k in scelti) for c in range(n)},
            flush=True,
        )
    if corpo:
        for _ in range(3):
            S3, ok = triangola({c: (I[i], T[i]) for i, c in enumerate(nomi)}, corpo)
            corpo = {c: (u, b & ok) for c, (u, b) in corpo.items()}
            I, T, tav, e = risolvi_(scelti, I, T, tav, 1.5, usa, S3)
        print(
            "con lo scheletro",
            {nomi[c]: round(float(np.median([v for a, v in e.items() if a[0] == c])), 2) for c in range(n)},
            flush=True,
        )
    return I, T, tav, nomi, mis


def raggio(I, T, u):
    f = math.exp(I[0])
    K = np.array([[f, 0, I[1]], [0, f, I[2]], [0, 0, 1]])
    q = cv2.undistortPoints(
        np.asarray(u, float).reshape(-1, 1, 2), K, np.array([I[3], I[4], 0, 0, 0.0])
    ).reshape(u.shape)
    d = np.concatenate([q, np.ones(q.shape[:-1] + (1,))], -1) @ T[:3, :3]
    return d / np.linalg.norm(d, axis=-1, keepdims=True), -T[:3, :3].T @ T[:3, 3]


def triangola(cam, corpo):
    """Punti 3D dello scheletro e quali sono affidabili (visti da almeno tre camere e d'accordo fra loro)."""
    A = b = conta = 0
    L = {}
    for c, (u, ok) in corpo.items():
        d, o = raggio(*cam[c], u)
        Q = (np.eye(3) - d[..., :, None] * d[..., None, :]) * ok[..., None, None]
        A = A + Q
        b = b + Q @ o
        conta = conta + ok.astype(int)
        L[c] = d, o, ok
    A = np.where((conta >= 3)[..., None, None], A, np.eye(3))
    X = np.linalg.solve(A, b[..., None])[..., 0]
    e = np.max(
        [
            np.linalg.norm((X - o) - ((X - o) * d).sum(-1, keepdims=True) * d, axis=-1) * ok
            for d, o, ok in L.values()
        ],
        0,
    )
    return X, (conta >= 3) & (e < 0.08)


def per_terra(I, T, tav, nomi, npz, terra=None):
    """Quando il pannello e' steso sul pavimento: orizzontale, fermo, e il piu' in basso di tutti. Restituisce la sua posa."""
    _, s = pannello()
    P3 = s.corners_3d()
    z = np.load(npz)
    L = {}
    su = np.mean([-T[c][1, :3] for c in T], 0)
    su /= np.linalg.norm(su)
    for c in T:
        f = math.exp(I[c][0])
        K = np.array([[f, 0, I[c][1]], [0, f, I[c][2]], [0, 0, 1]])
        d = np.array([I[c][3], I[c][4], 0, 0, 0.0])
        a = z["cam"] == c
        for k in np.unique(z["k"][a]):
            q = a & (z["k"] == k)
            if q.sum() < 8:
                continue
            ok, r, t = cv2.solvePnP(P3[z["i"][q]], z["u"][q], K, d, flags=cv2.SOLVEPNP_IPPE)
            if (
                ok
                and np.linalg.norm(
                    cv2.projectPoints(P3[z["i"][q]], r, t, K, d)[0][:, 0] - z["u"][q], axis=1
                ).mean()
                < 4
            ):
                L.setdefault(int(k), []).append(
                    (float(np.linalg.norm(t)), np.linalg.inv(T[c]) @ mat(cv2.Rodrigues(r)[0], t))
                )
    P = {k: min(v, key=lambda x: x[0])[1] for k, v in L.items()}
    if terra is not None:
        k = min(P, key=lambda k: abs(k - int(terra)))
        return k, P[k], su
    f = sorted(P)
    m = np.array([P[k][:3, :3] @ [s.size_m[0] / 2, s.size_m[1] / 2, 0] + P[k][:3, 3] for k in f])
    n = np.array([P[k][:3, 2] for k in f])
    piatto = np.abs(n @ su) > math.cos(math.radians(25))
    gruppi, g = [], []
    for i in range(len(f)):
        if g and (
            not piatto[i]
            or np.linalg.norm(m[i] - m[g[-1]]) > 0.02
            or abs(n[i] @ n[g[-1]]) < math.cos(math.radians(4))
        ):
            gruppi.append(g)
            g = []
        if piatto[i]:
            g.append(i)
    gruppi = [q for q in gruppi + [g] if len(q) >= 4]
    if not gruppi:
        sys.exit(
            'Non trovo un momento in cui il pannello sta fermo per terra: scrivi in taratura.json il fotogramma, per esempio {"terra": 11850}'
        )
    q = min(gruppi, key=lambda q: float(np.median(m[q] @ su)))
    i = min(
        q,
        key=lambda i: (
            np.linalg.norm(m[i] - np.median(m[q], 0))
            + np.linalg.norm(np.abs(n[i]) - np.median(np.abs(n[q]), 0))
        ),
    )
    return f[i], P[f[i]], su


def salva(r, npz, uscita, rif="front"):
    from mister4d.camera import Rig, Camera

    I, T, tav, nomi, mis = r
    p, s = pannello()
    k, B, su = per_terra(I, T, tav, nomi, npz, p.get("terra"))
    w, h = s.size_m
    o = B[:3, :3] @ [w / 2, h / 2, 0] + B[:3, 3]
    z = B[:3, 2] * np.sign(B[:3, 2] @ su)
    x = B[:3, 0]
    W = np.eye(4)
    W[:3, :3] = np.stack([x, np.cross(z, x), z])
    W[:3, 3] = -W[:3, :3] @ o
    Wi = np.linalg.inv(W)
    cam = {}
    for c, nome in enumerate(nomi):
        f = math.exp(I[c][0])
        M = T[c] @ Wi
        cam[nome] = Camera(
            nome,
            int(mis[c][0]),
            int(mis[c][1]),
            np.array([[f, 0, I[c][1]], [0, f, I[c][2]], [0, 0, 1]]),
            np.array([I[c][3], I[c][4], 0, 0, 0.0]),
            M[:3, :3],
            M[:3, 3],
            info={},
        )
    Rig(
        cam,
        volume={"center": [0.0, 0.0, 1.05], "size": [3.0, 3.0, 2.4]},
        undistorted=False,
        report={"board": s.to_dict(), "reference_camera": rif, "world_mode": "floor_board", "floor_frame": k},
    ).save(uscita)
    print(
        "pannello per terra al fotogramma",
        k,
        "altezza delle camere",
        {n: round(float((-cam[n].R.T @ cam[n].t)[2]), 2) for n in nomi},
    )
