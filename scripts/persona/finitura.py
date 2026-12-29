"""Ultima passata sui colori: la camicia e' di una tinta sola, il verde e il rosso che restano sono luce delle camere.
uso: finitura.py <ripresa>"""

import math
from comune import *
import torch
import corpo as Q

LU = torch.tensor([0.299, 0.587, 0.114])
CORPO = O / (sys.argv[1] if len(sys.argv) > 1 else "corpo")  # corpo1 = primo giro, solo riprese


def cromia(x):
    x = x.clamp_min(0) + 0.03
    return torch.stack([torch.log(x[:, 0] / x[:, 1]), torch.log(x[:, 2] / x[:, 1])], -1)


def gruppi(z):
    X = np.load(PUNTI / "scheletro3d.npz")["X"]
    vi = np.load(PUNTI / "viso3d.npz")
    M = Q.riempi_mani(np.load(PUNTI / "mani3d.npz")["S"], X)
    nd = z["nodi"].numpy()
    gr, nomi = Q.costruisci(X, vi["S"], vi["R"], vi["t"], vi["F"], M, int(z["extra"]["k0"]), nd, nd)[5:7]
    return [nomi[i] for i in np.asarray(gr)]


def pulisci(z, n, v):
    """Leviga il contorno di busto e gambe come un volume pieno: quello che sporge come una scheggia va via."""
    from scipy.ndimage import binary_fill_holes, distance_transform_edt, label

    P = z["P"]
    o = torch.sigmoid(P["opacities"]).numpy()
    m = P["means"].numpy().copy()
    x = P["opacities"].clone()
    passo = 0.004
    g = np.array(n)[v.numpy()]
    gambe = np.char.startswith(g, ("coscia",)) | np.char.startswith(g, "gamba") | (g == "bacino")
    busto = np.isin(g, ("vita", "petto"))
    corpo = gambe | busto
    tolti = 0
    lo = m[corpo & (o > 0.1)].min(0) - 0.06
    dim = np.ceil(
        (np.append(m[corpo & (o > 0.1)].max(0)[:2] + 0.06, m[o > 0.1, 2].max() + 0.06) - lo) / passo
    ).astype(int)
    c = np.floor((m - lo) / passo).astype(int)
    dentro = ((c >= 0) & (c < dim)).all(1)
    B = np.zeros(dim, np.float32)
    i = dentro & (o > 0.05)
    np.add.at(B, tuple(c[i].T), o[i])
    B = B > 0.05
    B = np.pad(B, 8)
    B = distance_transform_edt(~B) <= 4
    B = binary_fill_holes(B)
    for a in range(3):
        U = np.moveaxis(B, a, 0)
        U[:] = np.stack([binary_fill_holes(u) for u in U])
    B = distance_transform_edt(B) > 4
    B = B[8:-8, 8:-8, 8:-8]
    fo = (
        CORPO / "forma.npz"
    )  # a fine allenamento i punti stanno solo in superficie e il guscio e' aperto: il pieno lo da' la forma ricavata dalle riprese
    if fo.exists():
        from scipy.ndimage import map_coordinates, gaussian_filter

        F = np.load(fo)
        q = [((np.arange(dim[a]) + 0.5) * passo + lo[a] - F["lo"][a]) / float(F["v"]) - 0.5 for a in range(3)]
        S = (
            map_coordinates(
                gaussian_filter(F["B"].astype(np.float32), 1.0),
                np.stack(np.meshgrid(*q, indexing="ij")).reshape(3, -1),
                order=1,
            ).reshape(dim)
            > 0.45
        )
        giu = int((z["extra"]["anche"] - 0.04 - lo[2]) / passo)
        B[:, :, :giu] = S[:, :, :giu]
        B[:, :, giu:] |= S[:, :, giu:]
        print("pieno dalla forma delle riprese")
    D1 = distance_transform_edt(B)
    for r, chi in ((3.5, gambe), (2.0, busto)):
        A = D1 > r
        l, q = label(A)
        A = l == 1 + np.bincount(l.reshape(-1))[1:].argmax() if q and chi is busto else A
        E = distance_transform_edt(~A) - r
        i = chi & dentro & (o > 0.02)
        f = E[tuple(c[i].T)] > 1.8
        k = np.nonzero(i)[0][f]
        x[torch.from_numpy(k)] = -12.0
        tolti += len(k)
    # cosce e gambe: gli spigoli lasciati dai contorni rientrano sulla superficie levigata
    from scipy.ndimage import gaussian_filter, map_coordinates

    A = gaussian_filter(B.astype(np.float32), 5.0)
    A = A > 0.5
    sd = (
        gaussian_filter((distance_transform_edt(~A) - distance_transform_edt(A)).astype(np.float32), 1.0)
        * passo
    )
    gr_ = np.gradient(sd, passo)
    i = np.nonzero(
        (
            np.char.startswith(g, "coscia")
            | np.char.startswith(g, "gamba")
            | (corpo & (m[:, 2] < z["extra"]["anche"] + 0.22))
        )
        & dentro
        & (o > 0.02)
        & (m[:, 2] > 0.17)
    )[0]
    toll = np.where(m[i, 2] > z["extra"]["anche"] - 0.08, 0.005, 0.0005)
    y = m[i].copy()
    map_coordinates(sd, ((y - lo) / passo - 0.5).T, order=1)
    for _ in range(12):
        u = ((y - lo) / passo - 0.5).T
        e = map_coordinates(sd, u, order=1)
        h = np.stack([map_coordinates(a, u, order=1) for a in gr_], 1)
        h /= np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-6)
        y -= h * np.clip(e - toll, 0, None)[:, None] * 0.8
    spostati = np.linalg.norm(y - m[i], axis=1)
    m[i] = y
    k = i[spostati > 0.004]
    P["scales"][torch.from_numpy(k)] = P["scales"][torch.from_numpy(k)].clamp(max=math.log(0.006))
    P["means"] = torch.from_numpy(m).float()
    print(
        "rientrati oltre 3 mm",
        int((spostati > 0.003).sum()),
        "massimo mm",
        round(float(spostati.max()) * 1000, 1),
    )
    if fo.exists():  # scarpe e caviglie: anche qui niente grumi fuori dalla forma
        i = np.nonzero(
            (np.char.startswith(g, "piede") | (np.char.startswith(g, "gamba") & (m[:, 2] <= 0.17)))
            & dentro
            & (o > 0.02)
        )[0]
        S_ = gaussian_filter(S.astype(np.float32), 1.5) > 0.5
        sp = (
            gaussian_filter(
                (distance_transform_edt(~S_) - distance_transform_edt(S_)).astype(np.float32), 1.0
            )
            * passo
        )
        gp = np.gradient(sp, passo)
        y = m[i].copy()
        for _ in range(12):
            u = ((y - lo) / passo - 0.5).T
            e = map_coordinates(sp, u, order=1)
            h = np.stack([map_coordinates(a, u, order=1) for a in gp], 1)
            h /= np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-6)
            y -= h * np.clip(e - 0.003, 0, None)[:, None] * 0.8
        d_ = np.linalg.norm(y - m[i], axis=1)
        m[i] = y
        k = torch.from_numpy(i[d_ > 0.003])
        P["scales"][k] = P["scales"][k].clamp(max=math.log(0.006))
        P["means"] = torch.from_numpy(m).float()
        print("scarpe rientrate", len(k), "su", len(i))
    # le code dei punti lunghi non devono uscire dalla sagoma: si accorcia solo l'asse che sporge
    i = np.nonzero(corpo & dentro & (o > 0.02) & (m[:, 2] > 0.17))[0]
    a, b, c_, d_ = torch.nn.functional.normalize(P["quats"][torch.from_numpy(i)], dim=-1).numpy().T
    R = np.stack(
        [
            np.stack([1 - 2 * (c_ * c_ + d_ * d_), 2 * (b * c_ - a * d_), 2 * (b * d_ + a * c_)], -1),
            np.stack([2 * (b * c_ + a * d_), 1 - 2 * (b * b + d_ * d_), 2 * (c_ * d_ - a * b)], -1),
            np.stack([2 * (b * d_ - a * c_), 2 * (c_ * d_ + a * b), 1 - 2 * (b * b + c_ * c_)], -1),
        ],
        1,
    )
    s = np.exp(P["scales"].numpy()[i])
    s0 = s.copy()
    fuori = lambda p: map_coordinates(sd, ((p - lo) / passo - 0.5).T, order=1, mode="nearest")
    base = np.maximum(fuori(m[i]), 0)
    for ax in range(3):
        for _ in range(5):
            p = R[:, :, ax] * (2.4 * s[:, ax : ax + 1])
            e = np.maximum(fuori(m[i] + p), fuori(m[i] - p)) - base
            s[:, ax] *= np.where((e > 0.0075) & (s[:, ax] > 0.0045), 0.8, 1.0)
    x_ = P["scales"].clone()
    x_[torch.from_numpy(i)] = torch.from_numpy(np.log(s)).float()
    P["scales"] = x_
    print("accorciati", int((s < s0 * 0.99).any(1).sum()), "su", len(i))
    k = np.nonzero(gambe & dentro & (o <= 0.02) & (m[:, 2] > 0.17))[0]
    k = k[map_coordinates(sd, ((m[k] - lo) / passo - 0.5).T, order=1) > -0.002]
    x[torch.from_numpy(k)] = -12.0
    piano = float(np.median(np.load(PUNTI / "scheletro3d.npz")["X"][:, 17:23, 2])) - 0.035
    k = np.nonzero(m[:, 2] < piano)[0]
    x[torch.from_numpy(k)] = -12.0
    P["scales"][:, :] = torch.where(
        (torch.from_numpy(m[:, 2]) < piano + 0.02)[:, None],
        P["scales"].clamp(max=math.log(0.007)),
        P["scales"],
    )
    print("sotto il pavimento", len(k))
    P["opacities"] = x
    print("volume litri", round(float(B.sum()) * passo**3 * 1000, 1), "schegge tolte", tolti)


def riempi(z, n, v):
    """Dove nessuna camera vede il corpo i colori sono a caso: li copio dai punti visti piu' vicini della stessa parte."""
    from scipy.spatial import cKDTree

    P = z["P"]
    m = P["means"].numpy()
    o = torch.sigmoid(P["opacities"]).numpy()
    g = np.array(n)[v.numpy()]
    st = lambda *a: np.logical_or.reduce([np.char.startswith(g, x) for x in a])
    k0 = z["extra"]["k0"]
    basso = m[:, 2] < np.load(PUNTI / "scheletro3d.npz")["X"][k0, [15, 16], 2].mean() + 0.01
    parti = [
        st("piede") | (st("gamba") & basso),
        st("coscia", "bacino") | (st("gamba") & ~basso),
        st("vita", "petto", "braccio", "avambraccio"),
    ]
    op = np.nonzero(o > 0.25)[0]
    T = cKDTree(m[op])
    no = np.zeros_like(m)
    fuori = np.zeros_like(m)
    A = m[op]
    rado = m[op[np.random.default_rng(0).permutation(len(op))[:40000]]]
    Tr = cKDTree(rado)
    for a in range(0, len(m), 20000):  # normale dai vicini, verso l'esterno
        x = m[a : a + 20000]
        Y = A[T.query(x, k=24, workers=-1)[1]]
        Y = Y - Y.mean(1, keepdims=True)
        no[a : a + 20000] = np.linalg.eigh(np.einsum("nki,nkj->nij", Y, Y))[1][:, :, 0]
        fuori[a : a + 20000] = x - rado[Tr.query(x, k=300, workers=-1)[1]].mean(1)
    no *= np.sign((no * fuori).sum(1, keepdims=True))
    vede = np.full(len(m), -1.0)
    k0 = z["extra"]["k0"]
    for c, (K, R, t) in matrici(DATI / "calibration.json").items():
        M = cv2.imread(str(DATI / f"masks/{c}/{fotogramma(c, k0):06d}.png"), 0)
        u, d = prj((K, R, t), m)
        q = np.floor(u + 0.5).astype(int)
        i = (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < M.shape[1]) & (q[:, 1] < M.shape[0])
        i[i] &= M[q[i, 1], q[i, 0]] > 100
        r = 6
        Z = np.full((M.shape[0] // r + 1, M.shape[1] // r + 1), 99.0)
        s = i & (o > 0.25)
        np.minimum.at(Z, (q[s, 1] // r, q[s, 0] // r), d[s])
        Z = -cv2.dilate(-Z.astype(np.float32), np.ones((3, 3), np.uint8))
        i[i] &= d[i] < Z[q[i, 1] // r, q[i, 0] // r] + 0.05
        w = -R.T @ t - m
        w /= np.linalg.norm(w, axis=1, keepdims=True)
        vede[i] = np.maximum(vede[i], (no[i] * w[i]).sum(1))
    rgb = P["rgb"].numpy().copy()
    amp = P["amp"].numpy().copy()
    tot = 0
    rg = np.random.default_rng(1)
    for p, s in zip(parti, (0.25, 0.3, 0.12)):
        a = np.nonzero(p & (vede > s + 0.1) & (o > 0.25) & (st("piede") if p is parti[0] else True))[0]
        b = np.nonzero(p & (vede < s))[0]
        if len(a) < 200 or not len(b):
            continue
        if (
            p is parti[0]
        ):  # scarpe: a ogni altezza vale il colore piu' comune fra i punti visti bene, cosi' lacci e orli non macchiano il fianco
            b = np.nonzero(p & (vede < 0.35))[0]
            a = np.nonzero(p & (vede > 0.5) & (o > 0.4))[0]

            def comune_(ka):  # gruppo di colore piu' numeroso, tenendo la meta' piu' illuminata
                ka = rg.permutation(ka)[:2500]
                X = np.log(rgb[ka] + 0.04)
                D = np.linalg.norm(X[:, None] - X[None], axis=2) < 0.35
                ka = ka[D[D.sum(1).argmax()]]
                l_ = rgb[ka] @ LU.numpy()
                return ka[l_ >= np.median(l_)]

            for a_ in (a,):  # le due scarpe sono uguali
                sotto = a_[(m[a_, 2] > 0.01) & (m[a_, 2] < 0.06)]
                ls = rgb[sotto] @ LU.numpy()
                sotto = sotto[ls > np.quantile(ls, 0.45)]
                sopra = a_[m[a_, 2] > np.quantile(m[a_, 2], 0.9)]
                if len(sotto) < 50 or len(sopra) < 50:
                    continue
                sotto, sopra = comune_(sotto), comune_(sopra)
                c0, c1 = np.log(rgb[sotto] + 0.04).mean(0), np.log(rgb[sopra] + 0.04).mean(0)
                lat = a_[
                    np.abs(
                        no[a_]
                        @ np.array(
                            [
                                math.cos(math.radians(z["extra"]["az"])),
                                math.sin(math.radians(z["extra"]["az"])),
                                0,
                            ]
                        )
                    )
                    < 0.75
                ]
                X = np.log(rgb[lat] + 0.04)
                scuro = np.linalg.norm(X - c1, axis=1) < np.linalg.norm(X - c0, axis=1)
                hh = np.arange(0.06, m[a_, 2].max(), 0.004)
                orlo = hh[
                    np.argmin(
                        [(scuro & (m[lat, 2] < h)).sum() + (~scuro & (m[lat, 2] >= h)).sum() for h in hh]
                    )
                ]
                z["extra"]["orlo"] = float(orlo)
                print("orlo a cm", round(orlo * 100, 1))
                for kb, ka in ((b[m[b, 2] < orlo], sotto), (b[m[b, 2] >= orlo], sopra)):
                    q = rg.integers(0, len(ka), (len(kb), 5))
                    rgb[kb] = rgb[ka][q].mean(1)
                    amp[kb] = amp[ka][q].mean(1)
                    tot += len(kb)
            continue
        peso = np.array([1, 1, 5.0]) if p is parti[0] else 1.0
        _, j = cKDTree(m[a] * peso).query(
            m[b] * peso, k=40, workers=-1
        )  # sulla scarpa conta l'altezza: copriscarpa sotto, pelle sopra
        q = rg.integers(0, 40, (len(b), 6))
        rgb[b] = np.median(rgb[a][j], 1) if p is parti[0] else rgb[a][np.take_along_axis(j, q, 1)].mean(1)
        amp[b] = amp[a][np.take_along_axis(j, q, 1)].mean(1)
        tot += len(b)
    # pantaloni (non il bacino, li' c'e' l'orlo della camicia): un puntino molto piu' chiaro di quelli intorno prende il loro colore
    i = np.nonzero(parti[1] & ~st("bacino") & (o > 0.05))[0]
    l = rgb @ LU.numpy()
    j = i[cKDTree(m[i]).query(m[i], k=40, workers=-1)[1]]
    md = np.median(l[j], 1)
    k = np.abs(l[i] - md) > 0.35 * md + 0.012
    k |= (
        np.abs(amp[i]).reshape(len(i), -1).max(1)
        > 3 * np.median(np.abs(amp[j]).reshape(len(i), 40, -1).max(2), 1) + 0.02
    )
    nr = np.median(rgb[j[k]], 1)
    na = np.median(amp[j[k]], 1)
    rgb[i[k]] = nr
    amp[i[k]] = na
    print("puntini sui pantaloni", int(k.sum()), "su", len(i))
    P["amp"] = torch.from_numpy(amp).float()
    P["rgb"] = torch.from_numpy(rgb).float()
    print("mai visti, colorati dai vicini", tot)


def ricuci(z, n, v):
    """Gambe e scarpe dove nessuna camera guarda: i punti allenati li' sono messi a caso. Li tolgo e rifaccio la superficie
    dalla forma ricavata dalle riprese, con i colori della parte vista piu' vicina."""
    fo = CORPO / "forma.npz"
    if not fo.exists():
        return v
    from scipy.ndimage import gaussian_filter, map_coordinates, distance_transform_edt, zoom
    from scipy.spatial import cKDTree

    P = z["P"]
    m = P["means"].numpy()
    o = torch.sigmoid(P["opacities"]).numpy()
    g = np.array(n)[v.numpy()]
    k0 = z["extra"]["k0"]
    h = z["extra"]["anche"]
    rg = np.random.default_rng(2)
    F = np.load(fo)
    d = float(F["v"]) / 2
    X = np.load(PUNTI / "scheletro3d.npz")["X"][k0]
    cav = X[[15, 16], 2].mean()
    nz = int((h + 0.12 - F["lo"][2]) / F["v"])
    B = np.pad(F["B"][:, :, :nz].astype(np.float32), 6)
    lo = F["lo"] - 6 * F["v"]
    B = zoom(B, 2, order=1, grid_mode=True, mode="nearest")
    a_, b_ = gaussian_filter(B, (4.5, 4.5, 9)), gaussian_filter(B, 2.5)
    hz = lo[2] + (np.arange(B.shape[2]) + 0.5) * d
    w = np.clip((hz - cav - 0.02) / 0.06, 0, 1)
    C = (a_ * w + b_ * (1 - w)) > 0.5
    y_ = (np.argwhere(C) + 0.5) * d + lo
    giu = y_[:, 2] < cav + 0.05
    np.full(len(y_), 9.0)
    ok = np.zeros(len(y_), bool)
    for c_, al, mi, ta in ((15, 17, 18, 19), (16, 20, 21, 22)):  # caviglia, alluce, mignolo, tallone
        A_, D_ = X[ta, :2], (X[al, :2] + X[mi, :2]) / 2 - X[ta, :2]
        L_ = np.linalg.norm(D_)
        D_ = D_ / L_
        r_ = y_[:, :2] - A_
        t_ = r_ @ D_
        lat = np.abs(r_ @ np.array([-D_[1], D_[0]]))
        largo = np.interp(t_, [-0.03, 0, 0.4 * L_, 0.85 * L_, L_ + 0.04], [0.024, 0.043, 0.048, 0.056, 0.036])
        dentro = (t_ > -0.022) & (t_ < L_ + 0.055) & (lat < largo)
        gam = np.linalg.norm(y_[:, :2] - X[c_, :2] - np.array([0.0, 0.0]), axis=1) < 0.085
        ok |= dentro | (gam & (y_[:, 2] > cav - 0.03) & (t_ > -0.035))
    C[tuple(np.argwhere(C)[giu & ~ok].T)] = False
    print("scarpa ristretta di litri", round((giu & ~ok).sum() * d**3 * 1000, 2))
    # fra pancia e coscia il profilo davanti scende dritto, senza scalino
    y_ = np.argwhere(C)
    av = np.array([math.cos(math.radians(z["extra"]["az"])), math.sin(math.radians(z["extra"]["az"]))])
    p_ = ((y_[:, :2] + 0.5) * d + lo[:2]) @ av
    fz = np.full(C.shape[2], -9.0)
    np.maximum.at(fz, y_[:, 2], p_)
    z0, z1 = h - 0.30, h - 0.02
    e0, e1 = [np.median(fz[np.abs(hz - a) < 0.012]) for a in (z0, z1)]
    taglio = np.interp(hz, [z0, z1], [e0, e1]) + 0.004
    k = (hz[y_[:, 2]] > z0) & (hz[y_[:, 2]] < z1) & (p_ > taglio[y_[:, 2]])
    C[tuple(y_[k].T)] = False
    print("scalino tolto, mm", round(float(np.max((fz - taglio)[(hz > z0) & (hz < z1)])) * 1000, 1))
    C = gaussian_filter(C.astype(np.float32), 1.6) > 0.5
    sd = gaussian_filter((distance_transform_edt(~C) - distance_transform_edt(C)).astype(np.float32), 1.2) * d
    gr = np.gradient(sd, d)
    leggi = lambda A, p: map_coordinates(A, ((p - lo) / d - 0.5).T, order=1, mode="nearest")
    q = (np.argwhere(np.abs(sd) < d) + 0.5) * d + lo
    q = q[(q[:, 2] < h + 0.03)]
    q = np.repeat(q, 2, 0) + rg.uniform(-0.5, 0.5, (2 * len(q), 3)) * d
    for _ in range(6):
        N_ = np.stack([leggi(a, q) for a in gr], 1)
        N_ /= np.maximum(np.linalg.norm(N_, axis=1, keepdims=True), 1e-6)
        q -= N_ * (leggi(sd, q) + 0.001)[:, None]
    t_ = cKDTree(q)
    tieni = np.ones(len(q), bool)  # un punto ogni 2,5 mm circa
    for i, j in enumerate(t_.query_ball_point(q, 0.0021)):
        if tieni[i]:
            tieni[[x for x in j if x > i]] = False
    q, N_ = q[tieni], N_[tieni]
    q = q[(cp := cKDTree(z["nodi"].numpy()).query(q)[1]) >= 0]
    su = (
        np.char.startswith(np.array(n)[cp], ("coscia", "gamba", "piede", "bacino"))
        if 0
        else np.array([x.startswith(("coscia", "gamba", "piede", "bacino", "vita")) for x in np.array(n)[cp]])
    )
    q, N_ = q[su], N_[su]
    vq = np.full(len(q), -1.0)
    tutti = np.concatenate([q, m[o > 0.3]])
    for c, (K, R, t) in matrici(DATI / "calibration.json").items():
        M = cv2.imread(str(DATI / f"masks/{c}/{fotogramma(c, k0):06d}.png"), 0)
        r = 5
        Z = np.full((M.shape[0] // r + 1, M.shape[1] // r + 1), 99.0, np.float32)
        u, e = prj((K, R, t), tutti)
        u = np.floor(u + 0.5).astype(int)
        i = (u[:, 0] >= 0) & (u[:, 1] >= 0) & (u[:, 0] < M.shape[1]) & (u[:, 1] < M.shape[0])
        np.minimum.at(Z, (u[i, 1] // r, u[i, 0] // r), e[i])
        i, u, e = i[: len(q)].copy(), u[: len(q)], e[: len(q)]
        i[i] &= M[u[i, 1], u[i, 0]] > 100
        i[i] &= e[i] < Z[u[i, 1] // r, u[i, 0] // r] + 0.03
        w_ = -R.T @ t - q
        w_ /= np.linalg.norm(w_, axis=1, keepdims=True)
        vq[i] = np.maximum(vq[i], (N_[i] * w_[i]).sum(1))
    Tq = cKDTree(q)
    vq = vq[Tq.query(q, k=60, workers=-1)[1]].mean(1)
    buio = vq < 0.22  # media sui vicini: il confine non deve essere a macchie
    gi = np.array([x.startswith(("coscia", "gamba", "piede", "bacino", "vita")) for x in g]) & (
        m[:, 2] < h + 0.03
    )
    dist, j = Tq.query(m, workers=-1)
    via = gi & (vq[j] < 0.15)
    fonte = np.nonzero(gi & (vq[j] > 0.4) & (o > 0.3) & (dist < 0.015))[0]
    if buio.sum() < 100 or len(fonte) < 500:
        return v
    rgb, amp = P["rgb"].numpy(), P["amp"].numpy()
    l = rgb @ LU.numpy()
    x = P["opacities"].clone()
    x[
        torch.from_numpy(
            np.nonzero(via | (gi & (m[:, 2] < cav + 0.02) & ((o < 0.3) | (leggi(sd, m) > 0.012))))[0]
        )
    ] = -12.0
    P["opacities"] = x
    print("anche a", round(h, 3), "caviglia", round(float(cav), 3))
    # due colori: sotto l'orlo la scarpa, sopra la stoffa. L'orlo sta dove cambia il colore nella parte vista
    bassi = fonte[m[fonte, 2] < cav]
    alti = fonte[(m[fonte, 2] > cav + 0.10)]
    med = lambda i: np.median(np.log(rgb[i] + 0.04), 0)
    sc = fonte[(m[fonte, 2] < cav - 0.035)]
    sc = sc[l[sc] > np.quantile(l[sc], 0.4)] if len(sc) > 100 else bassi
    c0, c1 = med(sc), med(alti)
    vic = fonte[m[fonte, 2] < cav + 0.10]
    L_ = np.log(rgb[vic] + 0.04)
    stoffa = np.linalg.norm(L_ - c1, axis=1) < np.linalg.norm(L_ - c0, axis=1)
    hh = np.arange(cav - 0.05, cav + 0.08, 0.004)
    orlo = hh[
        np.argmin([(stoffa & (m[vic, 2] < a)).mean() + (~stoffa & (m[vic, 2] >= a)).mean() for a in hh])
    ]
    orlo = z["extra"].get("orlo", orlo)
    q = q - N_ * np.where(buio, 0, 0.004)[:, None]
    k = buio | (q[:, 2] > cav)
    q, N_, buio = q[k], N_[k], buio[k]  # davanti la scarpa si vede bene: resta quella vera
    i = np.nonzero(gi & ~via & (o > 0.02) & (m[:, 2] > cav))[0]
    y = m[i].copy()  # i punti allenati che restano: niente frange fuori dalla superficie
    for _ in range(8):
        h_ = np.stack([leggi(a, y) for a in gr], 1)
        h_ /= np.maximum(np.linalg.norm(h_, axis=1, keepdims=True), 1e-6)
        y -= h_ * np.clip(leggi(sd, y) - 0.001, 0, None)[:, None] * 0.8
    a, b, c_, d_ = torch.nn.functional.normalize(P["quats"][torch.from_numpy(i)], dim=-1).numpy().T
    R_ = np.stack(
        [
            np.stack([1 - 2 * (c_ * c_ + d_ * d_), 2 * (b * c_ - a * d_), 2 * (b * d_ + a * c_)], -1),
            np.stack([2 * (b * c_ + a * d_), 1 - 2 * (b * b + d_ * d_), 2 * (c_ * d_ - a * b)], -1),
            np.stack([2 * (b * d_ - a * c_), 2 * (c_ * d_ + a * b), 1 - 2 * (b * b + c_ * c_)], -1),
        ],
        1,
    )
    s_ = np.exp(P["scales"].numpy()[i])
    for ax in range(3):
        for _ in range(9):
            p = R_[:, :, ax] * (2.2 * s_[:, ax : ax + 1])
            s_[:, ax] *= np.where(
                (np.maximum(leggi(sd, y + p), leggi(sd, y - p)) > 0.0035) & (s_[:, ax] > 0.002), 0.8, 1.0
            )
    # sulla scarpa vista non sposto niente, accorcio solo i punti grossi che fanno alone
    kp = np.nonzero(gi & ~via & (o > 0.02) & (m[:, 2] <= cav + 0.03))[0]
    a, b, c_, d_ = torch.nn.functional.normalize(P["quats"][torch.from_numpy(kp)], dim=-1).numpy().T
    Rp = np.stack(
        [
            np.stack([1 - 2 * (c_ * c_ + d_ * d_), 2 * (b * c_ - a * d_), 2 * (b * d_ + a * c_)], -1),
            np.stack([2 * (b * c_ + a * d_), 1 - 2 * (b * b + d_ * d_), 2 * (c_ * d_ - a * b)], -1),
            np.stack([2 * (b * d_ - a * c_), 2 * (c_ * d_ + a * b), 1 - 2 * (b * b + c_ * c_)], -1),
        ],
        1,
    )
    sp_ = np.minimum(np.exp(P["scales"].numpy()[kp]), 0.012)
    for ax in range(3):
        for _ in range(9):
            p = Rp[:, :, ax] * (2.2 * sp_[:, ax : ax + 1])
            sp_[:, ax] *= np.where(
                (np.maximum(leggi(sd, m[kp] + p), leggi(sd, m[kp] - p)) > 0.008) & (sp_[:, ax] > 0.0025),
                0.8,
                1.0,
            )
    mm = P["means"].clone()
    mm[torch.from_numpy(i)] = torch.from_numpy(y).float()
    P["means"] = mm
    ss = P["scales"].clone()
    ss[torch.from_numpy(i)] = torch.from_numpy(np.log(s_)).float()
    ss[torch.from_numpy(kp)] = torch.minimum(ss[torch.from_numpy(kp)], torch.from_numpy(np.log(sp_)).float())
    P["scales"] = ss
    nr, na = np.zeros((len(q), 3), np.float32), np.zeros((len(q),) + amp.shape[1:], np.float32)
    onda = 0.004 * np.sin(q[:, 0] * 90) + 0.004 * np.sin(q[:, 1] * 70 + 1)
    sotto = q[:, 2] < orlo + onda
    for k, src, pz, soglia in (
        (sotto, fonte[m[fonte, 2] < orlo], 2.0, 0.55),
        (~sotto, fonte[m[fonte, 2] >= orlo], 0.6, 0.45),
    ):
        c = c0 if soglia == 0.55 else c1
        src = src[np.linalg.norm(np.log(rgb[src] + 0.04) - c, axis=1) < soglia]
        if len(src) < 200 or not k.any():
            continue
        src = src[l[src] > np.quantile(l[src], 0.5)] if soglia == 0.55 else src
        src = src if len(src) < 60000 else rg.permutation(src)[:60000]
        W = np.array([1, 1, pz])
        j = cKDTree(m[src] * W).query(q[k] * W, k=160, workers=-1)[1]
        p_ = np.take_along_axis(j, rg.integers(0, 160, (len(j), 24)), 1)
        nr[k] = rgb[src][p_].mean(1)
        na[k] = amp[src][p_].mean(1)
    k = q[:, 2] > h - 0.12
    su_ = fonte[m[fonte, 2] > h - 0.16]  # vicino all'orlo della maglia il colore e' quello che c'e' attorno
    if k.any() and len(su_) > 200:
        j = cKDTree(m[su_]).query(q[k], k=40, workers=-1)[1]
        nr[k] = np.median(rgb[su_][j], 1)
        na[k] = np.median(amp[su_][j], 1)
    nr *= (
        1 + 0.10 * N_[:, 2:3] + 0.05 * np.sin(q[:, 2:3] * 160 + 3 * np.sin(q[:, :1] * 45 + q[:, 1:2] * 38))
    )  # un filo di chiaroscuro e di pieghe, senno' pare plastica
    e3 = N_ / np.linalg.norm(N_, axis=1, keepdims=True)
    w = np.sqrt(np.maximum(1 + e3[:, 2], 1e-6) * 2)
    qt = np.stack([w / 2, -e3[:, 1] / w, e3[:, 0] / w, np.zeros(len(w))], 1)
    qt[e3[:, 2] < -0.999] = [0, 1, 0, 0]
    N0 = len(q)
    nuovi = dict(
        means=q,
        scales=np.tile(np.log([0.0026, 0.0026, 0.0007]), (N0, 1)),
        quats=qt,
        opacities=np.full(N0, 3.0),
        rgb=nr,
        amp=na,
    )
    assert set(nuovi) == set(P), set(P)
    z["P"] = {
        k: torch.cat([a, torch.from_numpy(np.asarray(nuovi[k], np.float32)).reshape((N0,) + a.shape[1:])])
        for k, a in P.items()
    }
    print("superficie rifatta", N0, "punti, tolti", int(via.sum()), "orlo", round(float(orlo) * 100, 1), "cm")
    return torch.cat([v, torch.from_numpy(cKDTree(z["nodi"].numpy()).query(q)[1])])


def strappi(z, n, v):
    """Punti che in qualche istante si staccano dai loro vicini: pezzetti che volano intorno alla figura."""
    from scipy.spatial import cKDTree

    c = Q.Corpo(
        z["nodi"].numpy(),
        z["pos"].numpy(),
        z["quat"].numpy(),
        z["vicini"].numpy(),
        z["raggi"].numpy(),
        z["basi"],
    )
    P = z["P"]
    o = torch.sigmoid(P["opacities"]).numpy()
    M = P["means"].numpy()
    i = np.nonzero(o > 0.05)[0]
    j = cKDTree(M[i]).query(M[i], k=13, workers=-1)[1][:, 1:]
    b = np.linalg.norm(M[i] - M[i][j].mean(1), axis=1)
    mx = np.zeros(len(i))
    with torch.no_grad():
        p = c.pesi(P["means"])
        for f in range(0, len(z["pos"]), 8):
            Y = c.stato(P, float(f), p)[0]["means"].numpy()[i]
            mx = np.maximum(mx, np.linalg.norm(Y - Y[j].mean(1), axis=1) - b)
    g = np.array([x.startswith(("mano", "dito")) for x in n])[v.numpy()][i]
    k = i[mx > np.where(g, 0.02, 0.009)]
    P["opacities"][torch.from_numpy(k)] = -12.0
    print("punti volanti tolti", len(k))


def finisci(z):
    n = gruppi(z)
    busto = torch.tensor(
        [not x.startswith(("mano", "dito", "polso", "testa", "collo", "coscia", "gamba", "piede")) for x in n]
    )
    P = z["P"]
    m = P["means"]
    v = torch.cat([torch.cdist(x, z["nodi"]).argmin(1) for x in m.split(50000)])
    b = busto[v]
    rgb = P["rgb"]
    l = (rgb * LU).sum(-1)
    o = torch.sigmoid(P["opacities"])
    t = cromia(rgb)
    i = torch.nonzero(b & (l > 0.08) & (o > 0.3))[:, 0]
    g = torch.Generator().manual_seed(0)
    q = t[i[torch.multinomial((o * l)[i], 4000, generator=g)]]
    c = q[(torch.cdist(q, q) < 0.06).sum(1).argmax()]
    for _ in range(10):
        k = torch.exp(-((q - c) ** 2).sum(-1) / (2 * 0.05**2))
        c = (k[:, None] * q).sum(0) / k.sum()
    una = (
        float(
            (o * l)[b & (l > 0.08) & (o > 0.3) & ((t - c).norm(dim=-1) < 0.25)].sum()
            / (o * l)[b & (l > 0.08) & (o > 0.3)].sum().clamp_min(1e-6)
        )
        > 0.5
    )
    print("maglia di una tinta sola" if una else "maglia a piu' colori: non la tocco")
    colorato = ((t - 0).norm(dim=-1) / 0.18).clamp(0, 1)
    nc = torch.tensor([x == "collo" for x in n])
    dc = torch.cat([torch.cdist(x, z["nodi"][nc]).min(1).values for x in m.split(50000)])
    gola = b & (dc < 0.09) & ((l > 0.27) | ((t[:, 0] > 0.28) & (l > 0.1)))
    # fra collo e colletto decide la maggioranza dei vicini, non il singolo punto
    from scipy.spatial import cKDTree

    zona = torch.nonzero(
        (dc < 0.12)
        & (o > 0.1)
        & (m[:, 2] < z["nodi"][torch.tensor([x == "testa" for x in n])][:, 2].mean() - 0.05)
        & (l > 0.07)
    )[:, 0]
    T = cKDTree(m[zona].numpy())
    ros = ((t[zona, 0] > 0.28).float() * o[zona]).numpy()
    fr = torch.from_numpy(np.asarray(ros[T.query(m[zona].numpy(), k=60, workers=-1)[1]].mean(1), np.float32))
    col = torch.zeros(len(m), dtype=torch.bool)
    col[zona[fr < 0.22]] = True
    pel = torch.zeros(len(m), dtype=torch.bool)
    pel[zona[fr >= 0.22]] = True
    ment = torch.tensor([x == "testa" for x in n])[v]
    col &= ~ment
    av2 = torch.tensor([math.cos(math.radians(z["extra"]["az"])), math.sin(math.radians(z["extra"]["az"]))])
    base = z["nodi"][nc].mean(0)
    col |= b & pel & (m[:, 2] < base[2] - 0.03) & ((m[:, :2] - base[:2]) @ av2 < 0.03)
    gola = (gola | (b & pel)) & ~col
    b = b | col
    print("colletto", int(col.sum()), "gola", int(gola.sum()))
    a_ = math.radians(z["extra"]["az"])
    dietro = (
        (
            (m[:, :2] - torch.tensor(z["extra"]["centro"][:2], dtype=torch.float32))
            @ torch.tensor([math.cos(a_), math.sin(a_)])
            < 0.03
        )
        & (l > 0.09)
        & ~col
    )
    colorato = torch.where(
        dietro, torch.ones_like(colorato), colorato
    )  # dietro non ci sono bottoni: il grigio e' solo luce
    w = (
        (b & ~gola).float() * ((l - 0.035) / 0.03).clamp(0, 1) * colorato * 0.9 * una
    )  # bottoni e maglia nera non hanno tinta: restano come sono
    t2 = t + (c - t) * w[:, None]
    pelle = torch.tensor([x.startswith(("mano", "dito", "testa", "collo")) for x in n])[v] & ~col | gola
    vd = (
        torch.cat(
            [
                torch.cdist(
                    x, torch.tensor(np.load(PUNTI / "viso3d.npz")["S"][z["extra"]["k0"]], dtype=torch.float32)
                )
                .min(1)
                .values
                for x in m.split(20000)
            ]
        )
        < 0.006
    )
    tv = t[vd & (o > 0.3) & (l > 0.12), 0]
    rosa = float(tv.quantile(0.6)) if len(tv) > 100 else 0.27
    caldo = 0.02 + min(rosa, 0.27) * 0.93 * ((l - 0.13) / 0.17).clamp(0, 1)
    liscia = (nc[v] | gola) & ~col
    caldo = torch.where(liscia, 0.02 + min(rosa, 0.27) * 0.93 * ((l - 0.06) / 0.14).clamp(0, 1), caldo)
    w2 = (
        pelle.float() * ((-t[:, 1] - 0.12) / 0.12).clamp(0, 1) * ((l - 0.03) / 0.03).clamp(0, 1) * 0.85
    )  # la pelle non e' mai verde
    t2 = torch.stack(
        [
            t2[:, 0] + (torch.maximum(t2[:, 0], caldo) - t2[:, 0]) * w2,
            t2[:, 1] + (t2[:, 1].clamp_min(-0.5) - t2[:, 1]) * w2,
        ],
        -1,
    )
    w = w + w2
    # dietro la testa e sui pantaloni le camere posteriori lasciano viola e blu che non esistono
    av = torch.tensor(
        [math.cos(math.radians(z["extra"]["az"])), math.sin(math.radians(z["extra"]["az"])), 0.0]
    )
    ts = torch.tensor([x == "testa" for x in n])
    ct = z["nodi"][ts].mean(0)
    dav = (m - ct) @ av
    capelli = ts[v].float() * ((0.045 - dav) / 0.04).clamp(0, 1) * ((0.30 - l) / 0.08).clamp(0, 1)
    fr_ = ts[v] & (dav > 0) & (m[:, 2] > ct[2] + 0.06) & (l > 0.03) & (l < 0.30) & (o > 0.3)
    cc = t[fr_].median(0).values if fr_.sum() > 200 else torch.tensor([0.10, -0.26])
    cc = torch.stack([cc[0].clamp(0.12, 0.30), cc[1].clamp(-0.36, -0.26)])
    print("tinta capelli", torch.exp(cc).tolist())
    t2 = t2 + (cc - t2) * (capelli * 0.95)[:, None]
    # capelli davanti e barba: il telo li fa verdi, qui il rosso non scende mai sotto il verde
    pelo = ts[v].float() * ((0.36 - l) / 0.10).clamp(0, 1) * ((l - 0.02) / 0.03).clamp(0, 1)
    t2 = torch.stack(
        [
            t2[:, 0] + (t2[:, 0].clamp_min(0.11) - t2[:, 0]) * pelo,
            t2[:, 1] + (t2[:, 1].clamp(-0.36, -0.17) - t2[:, 1]) * pelo,
        ],
        -1,
    )
    verde = ((t2[:, 0] < 0.02) & (t2[:, 1] < -0.06) & (l > 0.03)).float()
    t2 = torch.stack([t2[:, 0] + (0.05 - t2[:, 0]) * verde, t2[:, 1]], -1)
    w = w + pelo + verde
    neri = torch.tensor([x.startswith(("coscia", "gamba", "bacino")) for x in n])[v].float() * torch.where(
        (m[:, 2] > 0.13) & (m[:, 2] < z["extra"]["anche"] - 0.05), (0.17 - l) / 0.05, (0.09 - l) / 0.03
    ).clamp(0, 1)
    t2 = t2 + (torch.tensor([0.03, -0.15]) - t2) * (0.92 * neri[:, None])
    w = w + capelli + neri
    blu = (
        torch.tensor([not x.startswith(("mano", "dito", "polso", "testa", "piede")) for x in n])[v].float()
        * ((0.15 - l) / 0.03).clamp(0, 1)
        * ((t2[:, 1] - 0.02) / 0.06).clamp(0, 1)
        * (m[:, 2] > 0.13)
    )
    t2 = t2 + (torch.tensor([0.03, -0.15]) - t2) * blu[:, None]
    w = w + blu
    # il polsino prende il verde del telo: se e' piu' verde della maglia torna della sua tinta
    ps = (
        torch.tensor([x.startswith(("polso", "avambraccio")) for x in n])[v].float()
        * una
        * ((c[1] - 0.03 - t2[:, 1]) / 0.06).clamp(0, 1)
        * ((c[0] + 0.06 - t2[:, 0]) / 0.04).clamp(0, 1)
        * ((l - 0.045) / 0.03).clamp(0, 1)
        * ((0.38 - l) / 0.06).clamp(0, 1)
    )
    t2 = t2 + (c - t2) * (0.92 * ps[:, None])
    w = w + ps
    print("polsini", int((ps > 0.3).sum()))
    r, u = torch.exp(t2[:, 0]), torch.exp(t2[:, 1])
    y = (l + 0.03) / (0.299 * r + 0.587 + 0.114 * u)
    n2 = torch.stack([y * r, y, y * u], -1) - 0.03
    cima = torch.quantile(l[torch.nonzero(b & (o > 0.3) & (l > 0.08))[:, 0]][:200000], 0.97)
    troppo = una & b & ~gola & (colorato > 0.8) & (l > cima)
    n2 = torch.where(troppo[:, None], n2 * (cima / l.clamp_min(1e-3))[:, None], n2)
    P["rgb"] = torch.where((w > 0)[:, None], n2.clamp_min(0), rgb)
    print(
        "tinta camicia",
        torch.exp(c).tolist(),
        "ritoccati",
        int((((t2 - t).norm(dim=-1) > 0.1) & (o > 0.1)).sum()),
        "su",
        len(m),
    )
    pulisci(z, n, v)
    if z["extra"].get("gen"):
        lampi(z, n, v)
        strappi(z, n, v)
        z = ritocco(z)
        orlo_maglia(z, n, v)
        chiazze(z, n, v)
        collo(z, n, v, una)
        scarpe(z, n, v)
        mani(z, n, v)
        return z
    riempi(z, n, v)
    v = ricuci(z, n, v)
    strappi(z, n, v)
    return z


def lampi(z, n, v):
    """Sulla testa restano punti molto piu' chiari di quelli attorno: davanti sono coperti, di spalle si vedono come riflessi."""
    from scipy.spatial import cKDTree

    P = z["P"]
    o = torch.sigmoid(P["opacities"])
    i = torch.nonzero(torch.tensor([x == "testa" for x in n])[v] & (o > 0.03))[:, 0]
    m = P["means"][i].numpy()
    l = (P["rgb"][i] * LU).sum(-1).numpy()
    md = np.median(l[cKDTree(m).query(m, k=48, workers=-1)[1]], 1)
    s = torch.from_numpy(
        np.minimum(1, md * np.interp(md, [0.15, 0.30], [1.8, 1.35]) / np.maximum(l, 1e-3))
    ).float()[:, None]
    P["rgb"][i] *= s
    P["amp"][i] *= s.reshape(-1, *[1] * (P["amp"].dim() - 1))
    print("lampi sulla testa", int((s < 0.95).sum()), "su", len(i))


def collo(z, n, v, una):
    """Il fianco del collo nelle riprese e' in ombra e prende il verde della camicia: la tinta la prendo dalle viste generate, dove si capisce cosa e' pelle."""
    import json
    from scipy.spatial import cKDTree

    V = O / "viste/prior"
    if not (V / "prior.json").exists():
        return
    J = json.loads((V / "prior.json").read_text())
    P = z["P"]
    o = torch.sigmoid(P["opacities"])
    m = P["means"]
    nc = torch.tensor([x == "collo" for x in n])
    ts = torch.tensor([x == "testa" for x in n])
    dc = torch.cat([torch.cdist(x, z["nodi"][nc]).min(1).values for x in m.split(50000)])
    zona = (dc < 0.13) & (o > 0.02) & (m[:, 2] < z["nodi"][ts][:, 2].mean() + 0.02)
    viso = (
        torch.cat(
            [
                torch.cdist(
                    x, torch.tensor(np.load(PUNTI / "viso3d.npz")["S"][z["extra"]["k0"]], dtype=torch.float32)
                )
                .min(1)
                .values
                for x in m.split(20000)
            ]
        )
        < 0.006
    )
    viso &= (o > 0.3) & ((P["rgb"] * LU).sum(-1) > 0.15)
    i = torch.nonzero(zona | viso)[:, 0]
    op = torch.nonzero(o > 0.25)[:, 0].numpy()
    ii = i.numpy()
    C = Q.Corpo(
        z["nodi"].numpy(),
        z["pos"].numpy(),
        z["quat"].numpy(),
        z["vicini"].numpy(),
        z["raggi"].numpy(),
        z["basi"],
    )
    som, pes = np.zeros((len(i), 3)), np.zeros(len(i))
    da, a = z["extra"]["usa"]
    fr = [k for k in map(int, J["frames"]) if da <= k <= a]
    fr = fr[:: max(len(fr) // 12, 1)]
    with torch.no_grad():
        p = C.pesi(m)
        for k in fr:
            Y = C.stato(P, float(k), p)[0]["means"].numpy()
            for nome, q in J["views"].items():
                im = cv2.imread(str(V / f"views/{nome}/{k:06d}.png"), -1) if nome[0] == "g" else None
                if im is None:
                    continue
                cam = tuple(np.array(q[x]) for x in "KRt")
                h, w = im.shape[:2]
                r = 4
                Z = np.full((h // r + 1, w // r + 1), 99.0, np.float32)
                u, d = prj(cam, Y[op])
                u = np.floor(u + 0.5).astype(int)
                s = (u[:, 0] >= 0) & (u[:, 1] >= 0) & (u[:, 0] < w) & (u[:, 1] < h)
                np.minimum.at(Z, (u[s, 1] // r, u[s, 0] // r), d[s])
                u, d = prj(cam, Y[ii])
                u = np.floor(u + 0.5).astype(int)
                s = np.nonzero((u[:, 0] >= 0) & (u[:, 1] >= 0) & (u[:, 0] < w) & (u[:, 1] < h))[0]
                s = s[(d[s] < Z[u[s, 1] // r, u[s, 0] // r] + 0.012) & (im[u[s, 1], u[s, 0], 3] > 240)]
                som[s] += im[u[s, 1], u[s, 0], 2::-1] / 255.0
                pes[s] += 1
    visti = pes >= 6
    tg = cromia(torch.from_numpy(som / np.maximum(pes, 1)[:, None]).float()).numpy()
    lg = (som / np.maximum(pes, 1)[:, None]) @ LU.numpy()
    t = cromia(P["rgb"]).numpy()[ii]
    vi = viso.numpy()[ii] & visti
    zo = zona.numpy()[ii]
    mag = zo & visti & (m[ii, 2].numpy() < float(z["nodi"][nc][:, 2].min()) - 0.03) & (lg > 0.06)
    if vi.sum() < 200 or mag.sum() < 200:
        print("collo: poche viste, lo lascio")
        return
    sul_viso = viso.numpy()[ii]
    vi &= lg > np.quantile(lg[vi], 0.55)
    vi &= tg[:, 0] > np.median(tg[vi, 0]) - 0.1
    lb = (P["rgb"] * LU).sum(-1).numpy()[ii]
    oo = o.numpy()[ii]
    buoni = vi & (oo > 0.5) & (lb > 0.22)  # solo pelle, niente barba
    if buoni.sum() < 100:
        print("collo: viso poco leggibile, lo lascio")
        return
    rif = np.array(
        [np.quantile(t[buoni, 0], 0.7), np.median(t[buoni & (t[:, 0] >= np.quantile(t[buoni, 0], 0.6)), 1])]
    )
    rif = np.clip(rif, [0.23, -0.32], [0.26, -0.28])
    pv, pm = np.median(tg[vi], 0), np.median(tg[mag], 0)
    sulla_testa = ts[v].numpy()[ii]
    meta = pm[0] + np.where(sulla_testa, 0.12, 0.42) * (pv[0] - pm[0])
    stoffa = np.median(t[mag & (oo > 0.5)], 0)
    e = zo & visti & (lg > 0.05)
    T = cKDTree(m[ii[e]].numpy())
    b = np.nonzero(zo)[0]
    j = T.query(m[ii[b]].numpy(), k=40, workers=-1)[1]
    quota = np.mean(tg[e][j][:, :, 0] > meta[b][:, None], 1)
    luce = np.median(lg[e][j], 1)
    x = t[b]
    testa = sulla_testa[b]
    pelle = (
        np.clip((quota - 0.4) / 0.3, 0, 1)
        * np.clip((luce - np.where(testa, 0.15, 0.08)) / 0.06, 0, 1)
        * np.clip((lb[b] - 0.06) / 0.07, 0, 1)
        * ~sul_viso[b]
    )
    tela = (
        np.clip((0.30 - quota) / 0.15, 0, 1)
        * ~testa
        * una  # a piu' colori la maglia non si tocca
        * (luce > 0.07)
        * (luce < 0.32)
        * np.clip((lb[b] - 0.03) / 0.03, 0, 1)
        * np.clip((np.linalg.norm(x - stoffa, axis=1) - 0.10) / 0.08, 0, 1)
        * (lb[b] < 0.4)
    )
    mira = np.stack([np.maximum(x[:, 0], rif[0] * 0.95), np.maximum(x[:, 1], rif[1])], 1)
    nuovo = torch.from_numpy(
        x + (mira - x) * (pelle * 0.9)[:, None] + (stoffa - x) * (tela * 0.9)[:, None]
    ).float()
    f = pelle + tela > 0
    k = torch.from_numpy(ii[b[f]])
    nuovo = nuovo[torch.from_numpy(f)]
    l = (P["rgb"][k] * LU).sum(-1)
    r_, u_ = torch.exp(nuovo[:, 0]), torch.exp(nuovo[:, 1])
    y = (l + 0.03) / (0.299 * r_ + 0.587 + 0.114 * u_)
    P["rgb"][k] = (torch.stack([y * r_, y, y * u_], -1) - 0.03).clamp_min(0)
    print(
        "collo: viso",
        rif.round(3),
        "collo prima",
        np.median(x[pelle > 0.5], 0).round(3),
        "maglia",
        stoffa.round(3),
        "pelle",
        int((pelle > 0.3).sum()),
        "stoffa",
        int((tela > 0.3).sum()),
        "su",
        len(b),
    )


def scarpe(z, n, v):
    """Di lato e dietro le scarpe generate escono a chiazze: se davanti sono di un colore solo, quel colore vale tutto intorno."""
    from scipy.spatial import cKDTree

    P = z["P"]
    m = P["means"].numpy()
    o = torch.sigmoid(P["opacities"]).numpy()
    g = np.array(n)[v.numpy()]
    k0 = z["extra"]["k0"]
    pie = (np.char.startswith(g, "piede") | np.char.startswith(g, "gamba")) & (o > 0.02)
    suolo = np.quantile(m[pie & (o > 0.3), 2], 0.003)
    i = np.nonzero(pie & (m[:, 2] < suolo + 0.12))[0]
    op = i[o[i] > 0.25]
    X = m[i]
    h = X[:, 2] - suolo
    if len(op) < 500:
        return
    A = X[o[i] > 0.25]
    Y = A[cKDTree(A).query(X, k=30, workers=-1)[1]]
    Y = Y - Y.mean(1, keepdims=True)
    no = np.linalg.eigh(np.einsum("nki,nkj->nij", Y, Y))[1][:, :, 0]
    vede = np.zeros(len(i))
    for c, (K, R, t) in matrici(DATI / "calibration.json").items():
        if c not in DAVANTI:
            continue
        M = cv2.imread(str(DATI / f"masks/{c}/{fotogramma(c, k0):06d}.png"), 0)
        r = 5
        Z = np.full((M.shape[0] // r + 1, M.shape[1] // r + 1), 99.0)
        u, d = prj((K, R, t), m[op])
        u = np.floor(u + 0.5).astype(int)
        s = (u[:, 0] >= 0) & (u[:, 1] >= 0) & (u[:, 0] < M.shape[1]) & (u[:, 1] < M.shape[0])
        np.minimum.at(Z, (u[s, 1] // r, u[s, 0] // r), d[s])
        u, d = prj((K, R, t), X)
        u = np.floor(u + 0.5).astype(int)
        s = np.nonzero((u[:, 0] >= 0) & (u[:, 1] >= 0) & (u[:, 0] < M.shape[1]) & (u[:, 1] < M.shape[0]))[0]
        s = s[d[s] < Z[u[s, 1] // r, u[s, 0] // r] + 0.012]
        w = -R.T @ t - X[s]
        w /= np.linalg.norm(w, axis=1, keepdims=True)
        vede[s] = np.maximum(vede[s], np.abs((no[s] * w).sum(1)))
    # la tinta giusta la danno i pixel della camera davanti attorno alle punte dei piedi
    K, R, t = matrici(DATI / "calibration.json")["front"]
    T = z["extra"]["tinta"]["front"].numpy().astype(float)
    S3 = np.load(PUNTI / "scheletro3d.npz")["X"]
    da, a = z["extra"]["usa"]
    px = []
    for k in np.linspace(da, a, 14).astype(int):
        f = fotogramma("front", k)
        I = cv2.imread(str(DATI / f"images/front/{f:06d}.jpg"))
        M = cv2.imread(str(DATI / f"masks/front/{f:06d}.png"), 0)
        u, d = prj((K, R, t), S3[k][[17, 18, 20, 21]])
        D = np.zeros(M.shape, np.uint8)
        for q, e in zip(u, d):
            cv2.circle(D, (int(q[0]), int(q[1])), int(0.05 * K[0, 0] / e), 1, -1)
        px.append(I[(D > 0) & (cv2.erode(M, np.ones((7, 7), np.uint8)) > 200)][:, ::-1] / 255.0)
    px = np.concatenate(px)
    px = px[np.random.default_rng(0).permutation(len(px))[:4000]]
    if len(px) < 1000:
        print("scarpe poco viste, le lascio")
        return
    B = np.clip((px - (T[3] if len(T) > 3 else 0)) @ np.linalg.inv(T[:3]), 0, 1)
    tb = cromia(torch.from_numpy(B).float()).numpy()
    lb = B @ LU.numpy()
    vic = np.linalg.norm(tb[:, None] - tb[None], axis=2) < 0.25
    uguali = vic[vic.sum(1).argmax()]
    c = np.median(tb[uguali], 0)
    lr = np.median(lb[uguali])
    print("scarpe: tinta", c.round(3), "luce", round(float(lr), 3), "quota", round(float(uguali.mean()), 2))
    if uguali.mean() < 0.5 or lr < 0.12:
        print("scarpe a piu' colori o scure, le lascio")
        return
    N = cKDTree(X).query(X, k=40, workers=-1)[1]
    vede = vede[N].mean(1)
    rgb = P["rgb"][torch.from_numpy(i)]
    l = (rgb * LU).sum(-1).numpy()
    t_ = cromia(rgb).numpy()
    fuori = np.clip((np.linalg.norm(t_ - c, axis=1) - 0.18) / 0.2, 0, 1)
    fuori = np.maximum(fuori, fuori[N].mean(1))
    pe = o[i][N]
    lm = (l[N] * pe).sum(1) / pe.sum(1)
    w = (
        np.maximum(np.clip((0.45 - vede) / 0.2, 0, 1), np.clip((0.042 - h) / 0.012, 0, 1))
        * np.clip((0.085 - h) / 0.02, 0, 1)
        * np.clip((lm - 0.035) / 0.03, 0, 1)
        * fuori
    )
    nt = torch.from_numpy(t_ + (c - t_) * w[:, None]).float()
    nl_ = (
        torch.from_numpy(l * (1 + (np.clip(0.85 * lr / np.maximum(lm, 1e-3), 0.8, 3.0) - 1) * w**2))
        .float()
        .clamp(max=1.4 * float(lr) + 0.1)
    )
    r_, u_ = torch.exp(nt[:, 0]), torch.exp(nt[:, 1])
    y = (nl_ + 0.03) / (0.299 * r_ + 0.587 + 0.114 * u_)
    k = torch.from_numpy(w > 0)
    ii = torch.from_numpy(i)[k]
    P["rgb"][ii] = (torch.stack([y * r_, y, y * u_], -1) - 0.03).clamp_min(0)[k]
    P["amp"][ii] *= torch.from_numpy(1 - 0.6 * w).float()[k].reshape(-1, *[1] * (P["amp"].dim() - 1))
    print("scarpe: corretti", int((w > 0.3).sum()), "su", len(i))


def chiazze(z, n, v):
    """In basso la maglia resta spesso coperta dalle mani e il chiaroscuro viene a chiazze: tolgo quelle larghe, le pieghe fini restano."""
    from scipy.spatial import cKDTree

    P = z["P"]
    m = P["means"].numpy()
    o = torch.sigmoid(P["opacities"]).numpy()
    h = z["extra"]["anche"]
    g = np.array(n)[v.numpy()]
    l = (P["rgb"] * LU).sum(-1).numpy()
    tr = np.isin(g, ("bacino", "vita", "petto")) | np.char.startswith(g, "coscia")
    i = np.nonzero(tr & (o > 0.05) & (m[:, 2] > h - 0.14) & (m[:, 2] < h + 0.36))[0]
    su, giu = np.median(l[i][m[i, 2] > h + 0.16]), np.median(l[i][m[i, 2] < h - 0.10])
    if su < giu * 1.6:
        print("chiazze: maglia e pantaloni troppo simili, lascio")
        return
    vic = cKDTree(m[i])
    vm = np.median(l[i][vic.query(m[i], k=60, workers=-1)[1]], 1)
    i, vm = i[vm > math.sqrt(su * giu) * 1.1], vm[vm > math.sqrt(su * giu) * 1.1]
    w = o[i]
    rg = np.random.default_rng(0)
    rado = rg.permutation(len(i))[:40000]
    Tr = cKDTree(m[i][rado])
    j = Tr.query(m[i], k=12, workers=-1)[1]
    stretto = np.exp((np.log(l[i][rado][j] + 0.01) * w[rado][j]).sum(1) / w[rado][j].sum(1))
    j = Tr.query(m[i], k=700, workers=-1)[1]
    largo = np.median(l[i][rado][j], 1)
    r = np.log((stretto + 0.005) / (largo + 0.005))
    j = Tr.query(m[i], k=12, workers=-1)[1]
    r = r[rado][j].mean(1)
    lim = np.clip(r, -0.10, 0.08)
    zona = np.clip((h + 0.32 - m[i, 2]) / 0.08, 0, 1)
    bot = (
        (l[i] > 2.2 * largo)
        & (o[i] > 0.3)
        & (np.abs(cromia(P["rgb"][torch.from_numpy(i)]).numpy()[:, 0]) < 0.08)
    )
    zona *= (
        np.clip((cKDTree(m[i][bot]).query(m[i], workers=-1)[0] - 0.008) / 0.004, 0, 1)
        if bot.sum() > 20
        else 1.0
    )
    f = torch.from_numpy(np.exp((lim - r) * 0.85 * zona)).float()[:, None]
    k = torch.from_numpy(i)
    P["rgb"][k] *= f
    am = np.abs(P["amp"].numpy()[i]).reshape(len(i), -1).max(1)
    md = np.median(am[rado][j], 1)
    q = np.minimum(1, (2.5 * md + 0.02) / np.maximum(am, 1e-6))
    q = 1 - (1 - q) * zona
    P["amp"][k] *= torch.from_numpy(q).float().reshape(-1, *[1] * (P["amp"].dim() - 1))
    print(
        "chiazze: corretti",
        int((np.abs(lim - r) * zona > 0.05).sum()),
        "su",
        len(i),
        "scarto p95",
        np.quantile(np.abs(r), 0.95).round(3),
    )


def mani(z, n, v):
    """Sulle mani in movimento qualche punto prende il giallo della luce di lato o resta troppo chiaro: torna come la pelle attorno."""
    from scipy.spatial import cKDTree

    P = z["P"]
    g = np.array(n)[v.numpy()]
    dita = np.char.startswith(g, "mano") | np.char.startswith(g, "dito")
    i = torch.from_numpy(np.nonzero(dita | np.char.startswith(g, "polso"))[0])
    dita = torch.from_numpy(dita)[i]
    o = torch.sigmoid(P["opacities"][i])
    luce = torch.exp(P["amp"][i].max(1).values.clamp(-1.5, 1.5))  # quanto si schiarisce al massimo nel tempo
    c = P["rgb"][i].clamp_min(0)

    def rifai(t, l):
        r, u = torch.exp(t[:, 0]), torch.exp(t[:, 1])
        y = (l + 0.03) / (0.299 * r + 0.587 + 0.114 * u)
        return (torch.stack([y * r, y, y * u], -1) - 0.03).clamp_min(0)

    t, l = cromia(c), c @ LU
    top = l * luce
    s = dita & (o > 0.3) & (l > 0.12)
    if s.sum() < 500:
        print("mani: troppo pochi punti, lascio")
        return
    pelle = t[s].median(0).values
    basso, chiara = t[s, 1].quantile(0.10), top[s].quantile(0.75)
    verde = ((pelle[0] - 0.12 - t[:, 0]) / 0.10).clamp(0, 1) * (t[:, 1] < pelle[1] + 0.1)
    giallo = ((basso - t[:, 1]) / 0.12).clamp(0, 1).maximum(verde) * ((top - 0.10) / 0.05).clamp(0, 1)
    c2 = rifai(t + (pelle - t) * giallo[:, None] * 0.9, l)
    c2 *= torch.exp(torch.log((chiara / top.clamp_min(1e-4)).clamp_max(1)) * giallo)[:, None]
    c = torch.where(giallo[:, None] > 0, c2, c)
    # confronto con i vicini, solo sulla pelle: orologio e polsini non contano
    t, l = cromia(c), c @ LU
    top = l * luce
    m = P["means"][i].numpy()
    f = np.nonzero(((o > 0.1) & (t[:, 1] < -0.2) & (l > 0.08)).numpy())[0]
    j = f[cKDTree(m[f]).query(m, k=80, workers=-1)[1]]
    vt = torch.from_numpy(np.median(t[:, 0].numpy()[j], 1))
    vl = torch.from_numpy(np.median(top.numpy()[j], 1))
    p = ((-0.12 - t[:, 1]) / 0.08).clamp(0, 1)
    giu = torch.exp(torch.log((1.25 * vl / top.clamp_min(1e-4)).clamp_max(1)) * p)
    su = (vt - 0.02 - t[:, 0]).clamp_min(0) * p * ((top - 0.10) / 0.05).clamp(0, 1)
    P["rgb"][i] = rifai(torch.stack([t[:, 0] + su, t[:, 1]], -1), l) * giu[:, None]
    print("mani: gialli", int((giallo > 0.3).sum()), "troppo chiari", int((giu < 0.9).sum()), "su", len(i))


def orlo_maglia(z, n, v):
    """Di lato nessuna camera vede l'orlo della maglia e il confine viene sfumato: trovo la sua curva attorno al corpo e la rendo netta."""
    from scipy.spatial import cKDTree
    from scipy.ndimage import gaussian_filter1d, median_filter

    P = z["P"]
    m = P["means"].numpy()
    o = torch.sigmoid(P["opacities"]).numpy()
    rgb = P["rgb"].numpy().copy()
    amp = P["amp"].numpy().copy()
    h = z["extra"]["anche"]
    g = np.array(n)[v.numpy()]
    tr = (
        np.char.startswith(g, "coscia")
        | np.isin(g, ("bacino", "vita", "petto"))
        | np.char.startswith(g, "gamba")
    )
    i = np.nonzero(tr & (o > 0.1) & (m[:, 2] > h - 0.16) & (m[:, 2] < h + 0.24))[0]
    c = np.median(m[i][:, :2], 0)
    d = m[i, :2] - c
    th = np.degrees(np.angle(np.exp(1j * (np.arctan2(d[:, 1], d[:, 0]) - math.radians(z["extra"]["az"])))))
    q = m[i, 2]
    l = rgb[i] @ LU.numpy()
    su, giu = np.median(l[q > h + 0.16]), np.median(l[q < h - 0.10])
    if su < giu * 1.6:
        print("orlo della maglia poco leggibile, lo lascio")
        return
    passo = 6
    ang = np.arange(-180, 180, passo)
    hh = np.arange(h - 0.10, h + 0.16, 0.004)
    chiaro = l > math.sqrt(su * giu)
    cur = np.zeros(len(ang))
    for k, a in enumerate(ang):
        s = np.abs((th - a + 180) % 360 - 180) < passo
        cur[k] = (
            hh[np.argmin([(chiaro[s] & (q[s] < x)).sum() + (~chiaro[s] & (q[s] >= x)).sum() for x in hh])]
            if s.sum() > 200
            else np.nan
        )
    cur = np.where(np.isnan(cur), np.nanmedian(cur), cur)
    cur = gaussian_filter1d(median_filter(cur, 5, mode="wrap"), 1.2, mode="wrap")
    y = q - np.interp(th, np.append(ang, 180), np.append(cur, cur[0]))
    y += 0.002 * np.sin(np.radians(th) * 9)
    lato = np.interp(np.abs(th), [30, 45, 118, 135], [0, 1, 1, 0])
    mv = 0
    for fascia, fonte, W in (
        (
            (y > -0.075) & (y < 0) & (l > giu * np.where(y > -0.03, 1.1, 1.5)),
            (y < -0.05) & (l < giu * 1.8),
            1.0,
        ),
        (
            (y >= 0) & (y < 0.06) & (l < su * np.where(y < 0.025, 0.92, 0.72)),
            (y > 0.02) & (y < 0.13) & (l > su * 0.75) & (l < su * 1.35),
            1.0,
        ),
    ):
        b, a = np.nonzero(fascia & (lato > 0))[0], np.nonzero(fonte)[0]
        if len(b) == 0 or len(a) < 300:
            continue
        j = i[a[cKDTree(m[i[a]]).query(m[i[b]], k=24, workers=-1)[1]]]
        w = lato[b][:, None]
        rgb[i[b]] += (np.median(rgb[j], 1) - rgb[i[b]]) * w
        amp[i[b]] += (np.median(amp[j], 1) - amp[i[b]]) * w
        mv += len(b)
    k = (np.abs(y) < 0.09) & (lato > 0.5)
    mx = torch.from_numpy(np.log(np.maximum(0.0022, np.abs(y[k]) * 0.35))).float()[:, None]
    k = torch.from_numpy(i[k])
    P["scales"][k] = torch.minimum(P["scales"][k], mx)
    P["rgb"] = torch.from_numpy(rgb).float()
    P["amp"] = torch.from_numpy(amp).float()
    print("orlo della maglia: altezza da", cur.min().round(3), "a", cur.max().round(3), "punti", mv)


def ritocco(z):
    """Con le viste generate i fianchi sono gia' a posto: restano puntini chiari sui pantaloni e spine sull'orlo della maglia."""
    from scipy.spatial import cKDTree

    P = z["P"]
    m = P["means"].numpy()
    o = torch.sigmoid(P["opacities"]).numpy()
    rgb = P["rgb"].numpy().copy()
    amp = P["amp"].numpy().copy()
    LU_ = np.array([0.299, 0.587, 0.114])
    # pantaloni: quello che e' molto piu' chiaro (o lampeggia piu') di cio' che ha intorno prende il colore dei vicini
    i = np.nonzero((m[:, 2] < z["extra"]["anche"] - 0.08) & (m[:, 2] > 0.13) & (o > 0.02))[0]
    l = rgb @ LU_
    j = i[cKDTree(m[i]).query(m[i], k=48, workers=-1)[1]]
    md = np.median(l[j], 1)
    va = np.abs(amp.reshape(len(m), -1)).max(1)
    k = (np.abs(l[i] - md) > 0.3 * md + 0.01) | (va[i] > 3 * np.median(va[j], 1) + 0.02)
    rgb[i[k]] = np.median(rgb[j[k]], 1)
    amp[i[k]] = np.median(amp[j[k]], 1)
    print("puntini", int(k.sum()), "su", len(i))
    P["rgb"] = torch.from_numpy(rgb).float()
    P["amp"] = torch.from_numpy(amp).float()
    # spine sull'orlo della camicia: guardo solo quella fascia come volume pieno, lo liscio e tolgo cio' che ne esce
    from scipy.ndimage import binary_fill_holes, distance_transform_edt, map_coordinates

    v = 0.003
    h = z["extra"]["anche"]
    fa = (m[:, 2] > h - 0.06) & (m[:, 2] < h + 0.16)
    lo = m[fa & (o > 0.3)].min(0) - 0.08
    dim = np.ceil((m[fa & (o > 0.3)].max(0) + 0.08 - lo) / v).astype(int)
    c = np.floor((m - lo) / v).astype(int)
    q = fa & ((c >= 0) & (c < dim)).all(1)
    B = np.zeros(dim, bool)
    i = q & (o > 0.3)
    B[tuple(c[i].T)] = True
    B = distance_transform_edt(~B) <= 6
    B = np.stack([binary_fill_holes(B[:, :, k]) for k in range(dim[2])], 2)
    D = np.stack([distance_transform_edt(B[:, :, k]) for k in range(dim[2])], 2) - 6
    A = np.stack(
        [
            distance_transform_edt(~(D[:, :, k] > 6)) - 6
            if (D[:, :, k] > 6).sum() * v * v > 0.03
            else np.full(dim[:2], -1.0)
            for k in range(dim[2])
        ],
        2,
    )  # apertura fetta per fetta, raggio 18 mm
    i = np.nonzero(q & (o > 0.02) & (m[:, 2] > h - 0.04) & (m[:, 2] < h + 0.14))[0]
    e = map_coordinates(A, ((m[i] - lo) / v - 0.5).T, order=1) * v
    via = i[(e > 0.004) & (e < 0.03)]
    x = P["opacities"].clone()
    x[torch.from_numpy(via)] = -12.0
    P["opacities"] = x
    # aghi: il centro sta dentro ma la punta esce. Si accorcia solo l'asse che sporge
    vicino = cKDTree(m[i[(e > 0.009) & (e < 0.03) & (o[i] > 0.1)]]).query(m[i])[0] < 0.02
    k_ = (e <= 0.004) & vicino
    i, ce = i[k_], np.maximum(e[k_], 0)  # solo attorno alle spine vere, altrove la stoffa si graffia
    s_ = np.exp(P["scales"].numpy()[i])
    s0 = s_.copy()
    a, b, c_, d_ = torch.nn.functional.normalize(P["quats"][torch.from_numpy(i)], dim=-1).numpy().T
    R = np.stack(
        [
            np.stack([1 - 2 * (c_ * c_ + d_ * d_), 2 * (b * c_ - a * d_), 2 * (b * d_ + a * c_)], -1),
            np.stack([2 * (b * c_ + a * d_), 1 - 2 * (b * b + d_ * d_), 2 * (c_ * d_ - a * b)], -1),
            np.stack([2 * (b * d_ - a * c_), 2 * (c_ * d_ + a * b), 1 - 2 * (b * b + c_ * c_)], -1),
        ],
        1,
    )
    f_ = lambda p: map_coordinates(A, ((p - lo) / v - 0.5).T, order=1, mode="nearest") * v
    t0 = np.zeros((len(i), 3))
    for ax in range(3):
        p = R[:, :, ax] * (2.6 * s_[:, ax : ax + 1])
        t0[:, ax] = np.maximum(f_(m[i] + p), f_(m[i] - p))
    for ax in range(3):
        for _ in range(14):
            p = R[:, :, ax] * (2.6 * s_[:, ax : ax + 1])
            s_[:, ax] *= np.where(
                (np.maximum(f_(m[i] + p), f_(m[i] - p)) - ce > 0.003)
                & (t0[:, ax] > 0.009)
                & (s_[:, ax] > 0.0012),
                0.8,
                1.0,
            )
    t_ = P["scales"].clone()
    t_[torch.from_numpy(i)] = torch.from_numpy(np.log(s_)).float()
    P["scales"] = t_
    print("aghi accorciati", int((s_ < s0 * 0.99).any(1).sum()))
    print(
        "spine",
        len(via),
        "centro",
        m[via].mean(0).round(3) if len(via) else "",
        "sporgenza mm",
        np.percentile(e, [50, 99, 99.9]).round(4) * 1000,
    )
    return z


def bordi(z):
    """Ai due capi della ripresa la persona a volte esce o si avvicina troppo: tolgo i fotogrammi riusciti peggio."""
    f = CORPO / "errore.npy"
    if not f.exists():
        return z
    E = np.load(f).astype(float)
    E[E >= 1] = np.nan
    r = np.nanmean(E / np.nanmedian(E, 1, keepdims=True), 0)
    da, a = z["extra"]["usa"]
    massimo = (a - da + 1) // 20
    for _ in range(massimo):
        da += r[da] > 1.35
    for _ in range(massimo):
        a -= r[a] > 1.35
    z["extra"]["usa"] = [int(da), int(a)]
    print("fotogrammi usati", z["extra"]["usa"])
    return z


if __name__ == "__main__":
    torch.save(
        bordi(finisci(torch.load(CORPO / "corpo.pt", map_location="cpu", weights_only=False))),
        CORPO / "finito.pt",
    )
    print("FINITURA FATTA")
