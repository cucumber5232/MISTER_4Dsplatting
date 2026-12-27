"""Allena il corpo unico sulle riprese della persona.
uso: allena.py <ripresa> [opzione=valore ...]
Due giri: il primo solo con le riprese (uscita=corpo1), il secondo anche con le viste generate (gen=1 da=corpo1)."""

from comune import *
import json, math, sys, time, random, queue, threading
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np, torch, torch.nn.functional as F
import corpo as Q
from mister4d.losses import ssim
from mister4d.rasterizer import render, opencv_to_render_K

D = DATI
A = dict(
    dev="cuda:0",
    passi=30000,
    tetto=1000000,
    viste=3,
    l_sagoma=0.4,
    arap=0.012,
    acc=0.02,
    amp=0.01,
    op=0.001,
    solido=0.02,
    piatto=0.3,
    basi=16,
    copie=14,
    seme=0,
    senza="",
    da="",
    uscita="corpo",
    gen=0,
    l_prior=0.05,
    l_sagoma_prior=0.15,
    basso=3.0,
    solo=0,
    posa=0.5,
    guscio=0.5,
    netto=0.02,
    voxel=0.006,
    vicino=0.01,
    tinta=0.05,
    raggio=0.3,
    filo=0.04,
    urto=0.03,
)
for x in sys.argv[1:]:
    k, v = x.split("=")
    A[k] = type(A[k])(v)
OUT = O / A["uscita"]
A["da"] = str(O / A["da"] / "corpo.pt") if A["da"] else ""
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "scelte.json").write_text(json.dumps(A))
dev = torch.device(A["dev"])
torch.manual_seed(A["seme"])
random.seed(A["seme"])
t0 = time.time()
cv2.setNumThreads(1)
dire = lambda *a: print(f"[{time.time() - t0:7.0f}s]", *a, flush=True)
G0 = {
    "dx": (1.151, 1.156, 0.993),
    "front": (1.177, 1.117, 1.159),
    "insta": (0.621, 0.638, 0.740),
    "phone": (1.040, 1.045, 1.182),
    "sx": (1.144, 1.161, 0.994),
}  # resa di partenza delle camere, poi si aggiusta da sola
# --- riprese vere, ritagliate sulla persona e tenute sulla scheda
cal = json.loads((D / "calibration.json").read_text())["cameras"]
CAM = [c for c in cal if c != A["senza"]]
N = len(list((D / "images" / CAM[0]).glob("*.jpg")))
ex = ThreadPoolExecutor(16)
V = {}
for c in cal:
    M = list(ex.map(lambda k: cv2.imread(str(D / f"masks/{c}/{k:06d}.png"), 0), range(N)))
    u = np.max(M, 0) > 12
    y, x = np.nonzero(u)
    a, b, e, g = max(x.min() - 12, 0), max(y.min() - 12, 0), x.max() + 13, y.max() + 13
    I = list(
        ex.map(lambda k: cv2.imread(str(D / f"images/{c}/{k:06d}.jpg"))[b:g, a:e, ::-1].copy(), range(N))
    )
    m = np.stack([q[b:g, a:e] for q in M])
    K = np.array(cal[c]["K"], float)
    K[0, 2] -= a
    K[1, 2] -= b
    E = np.eye(4)
    E[:3, :3] = cal[c]["R"]
    E[:3, 3] = cal[c]["t"]
    V[c] = dict(
        I=torch.from_numpy(np.stack(I)),
        m=torch.from_numpy(m),
        K=torch.tensor(K, dtype=torch.float32, device=dev),
        E=torch.tensor(E, dtype=torch.float32, device=dev),
    )
    V[c]["I"], V[c]["m"] = V[c]["I"].to(dev), V[c]["m"].to(dev)
    dire(c, tuple(V[c]["I"].shape))
# --- viste generate, prese da un filo a parte
V_ = O / "viste/prior"
GEN = A["gen"] > 0 and (V_ / "prior.json").exists()
J = json.loads((V_ / "prior.json").read_text()) if GEN else dict(frames=[], views={})
A["l_prior"] *= GEN
FP = [int(k) for k in J["frames"]]
PV = {
    v: (
        torch.tensor(q["K"], dtype=torch.float32, device=dev),
        torch.tensor(
            np.block([[np.array(q["R"]), np.array(q["t"])[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]),
            dtype=torch.float32,
            device=dev,
        ),
        q["width"],
        q["height"],
    )
    for v, q in J["views"].items()
}
CODA = queue.Queue(48)
if A["gen"] and not GEN:
    print("mancano le viste generate")
    sys.exit(1)


def fila(s):
    r = random.Random(s)
    while True:
        k, v = r.choice(FP), r.choice(list(PV))
        g = cv2.imread(str(V_ / f"views/{v}/{k:06d}.png"), -1)
        w = cv2.imread(str(V_ / f"views/{v}/{k:06d}_w.png"), 0)
        CODA.put((k, v, g[..., [2, 1, 0, 3]].copy(), w))


if GEN:
    [threading.Thread(target=fila, args=(s,), daemon=True).start() for s in range(4)]
# --- corpo di partenza
X = np.load(PUNTI / "scheletro3d.npz")["X"]
vi = dict(np.load(PUNTI / "viso3d.npz"))
ts = np.load(PUNTI / "testa_scheletro.npz")
d_ = np.linalg.norm(ts["T"] - vi["t"], axis=1)
male = (ts["e"] < 9) & ((vi["visto"] <= 1) | ((vi["visto"] == 2) & (d_ > 0.010)))
peso_t = np.clip(np.convolve(np.pad(male.astype(float), 2, "edge"), np.ones(5) / 5, "valid") * 1.7, 0, 1)
dire("testa ripresa dallo scheletro in", int(male.sum()), "fotogrammi", np.nonzero(male)[0].tolist())
Rn = Q._mezzo(vi["R"], ts["Q"], peso_t[:, None])
tn = vi["t"] * (1 - peso_t[:, None]) + ts["T"] * peso_t[:, None]
vi["S"] = (
    np.einsum("kij,knj->kni", Rn, np.einsum("kij,kni->knj", vi["R"], vi["S"] - vi["t"][:, None]))
    + tn[:, None]
)
vi["R"], vi["t"] = Rn, tn
S0 = np.load(PUNTI / "mani3d.npz")["S"]
M = Q.riempi_mani(S0, X)
k0 = Q.riferimento(X, M, np.isfinite(S0[:, :, 0, 0]).all(1) & (vi["visto"] >= 2))


def partenza():
    """Punti e colori di partenza presi solo dalle riprese: contorni delle camere attorno allo scheletro, superficie del viso, dita."""
    from scipy.ndimage import binary_erosion, gaussian_filter, label

    nm, _, _, (a_, b_, r_), _ = Q.ossa(X, M, vi["R"], vi["t"])
    a_, b_ = a_[k0], b_[k0]
    gros = [i for i, x in enumerate(nm) if not x.startswith(("mano", "dito"))]
    v = 0.008
    tutti_ = np.concatenate([a_, b_])
    lo = tutti_.min(0) - 0.28
    n = np.ceil((tutti_.max(0) + 0.28 - lo) / v).astype(int)
    g = np.stack(np.meshgrid(*[np.arange(i) for i in n], indexing="ij"), -1).reshape(-1, 3) * v + lo
    gt = torch.tensor(g, dtype=torch.float32, device=dev)
    d = torch.full((len(g),), 9.0, device=dev)
    for i in gros:
        a, w_ = (
            torch.tensor(a_[i], dtype=torch.float32, device=dev),
            torch.tensor(b_[i] - a_[i], dtype=torch.float32, device=dev),
        )
        t = (((gt - a) @ w_) / (w_ @ w_).clamp_min(1e-9)).clamp(0, 1)
        d = torch.minimum(d, (gt - a - t[:, None] * w_).norm(dim=-1) / max(float(r_[i]), 0.05))
    ok = d < 2.3

    def vede(c, y):
        j = min(max(int(round(k0 - OFF[c] + OFF["front"])), 0), N - 1)
        K, E = V[c]["K"], V[c]["E"]
        q = y @ E[:3, :3].T + E[:3, 3]
        m = V[c]["m"][j]
        u = (K[0, 0] * q[:, 0] / q[:, 2] + K[0, 2]).round().long()
        r = (K[1, 1] * q[:, 1] / q[:, 2] + K[1, 2]).round().long()
        i = (u >= 0) & (u < m.shape[1]) & (r >= 0) & (r < m.shape[0])
        u, r = u.clamp(0, m.shape[1] - 1), r.clamp(0, m.shape[0] - 1)
        return i, m[r, u], V[c]["I"][j][r, u].float() / 255

    for c in cal:
        i, m, _ = vede(c, gt)
        ok &= ~(i & (m < 110))
    B = ok.cpu().numpy().reshape(n)
    l, _ = label(B)
    B = l == 1 + np.bincount(l.reshape(-1))[1:].argmax()
    sup = np.argwhere(B & ~binary_erosion(B))
    G_ = np.stack(np.gradient(gaussian_filter(B.astype(np.float32), 2.5)), -1)[tuple(sup.T)]
    p_, no = sup * v + lo, -G_ / np.maximum(np.linalg.norm(G_, axis=1, keepdims=True), 1e-9)
    rg = np.random.default_rng(3)
    PP, NN = [], []
    for h_ in (0, 1):
        H = M[k0, h_]
        for f in range(5):
            for z_ in range(3):
                i = 1 + f * 4 + z_
                w_ = H[i + 1] - H[i]
                t = rg.uniform(0, 1, (220, 1))
                dr = rg.normal(size=(220, 3))
                dr -= (dr @ w_)[:, None] * w_ / max(w_ @ w_, 1e-9)
                dr /= np.linalg.norm(dr, axis=1, keepdims=True)
                PP.append(H[i] + t * w_ + dr * 0.009)
                NN.append(dr)
        for t_ in ((0, 1, 5), (1, 2, 5), (0, 5, 9), (0, 9, 13), (0, 13, 17)):
            w_ = rg.dirichlet((1, 1, 1), 900)
            no_ = np.cross(H[t_[1]] - H[t_[0]], H[t_[2]] - H[t_[0]])
            no_ /= max(np.linalg.norm(no_), 1e-9)
            sg = rg.choice([-1.0, 1.0], (900, 1))
            PP.append(w_ @ H[list(t_)] + sg * no_ * 0.011)
            NN.append(sg * no_[None].repeat(900, 0))
    F_ = vi["S"][k0]
    T_ = vi["tri"]
    i = rg.integers(0, len(T_), 30000)
    w_ = rg.dirichlet((1, 1, 1), 30000)
    PF = np.einsum("nk,nki->ni", w_, F_[T_[i]])
    cf = vi["t"][k0]
    av = sum(-V[c]["E"][:3, :3].T.cpu().numpy() @ V[c]["E"][:3, 3].cpu().numpy() for c in DAVANTI) / 3 - cf
    av /= np.linalg.norm(av)
    PM = np.concatenate(PP)
    NM_ = np.concatenate(NN)
    from scipy.spatial import cKDTree

    via = (cKDTree(PM).query(p_)[0] < 0.02) | (cKDTree(PF).query(p_)[0] < 0.03)
    p_, no = (
        np.concatenate([p_[~via], PM, PF]),
        np.concatenate([no[~via], NM_, np.repeat(av[None], len(PF), 0)]),
    )
    y = torch.tensor(p_, dtype=torch.float32, device=dev)
    nt = torch.tensor(no, dtype=torch.float32, device=dev)
    mig = torch.full((len(y),), -9.0, device=dev)
    cl = torch.full((len(y), 3), 0.1, device=dev)
    for c in cal:
        i, m, I_ = vede(c, y)
        o_ = -V[c]["E"][:3, :3].T @ V[c]["E"][:3, 3]
        q = (F.normalize(o_ - y, dim=-1) * nt).sum(-1) + (0.35 if c in DAVANTI else 0.0)
        q = torch.where(i & (m > 230), q, torch.full_like(q, -9.0))
        k_ = q > mig
        mig = torch.where(k_, q, mig)
        cl[k_] = (
            I_ * torch.tensor([x / z for x, z in zip(G0["front"], G0.get(c, (1.1, 1.1, 1.1)))], device=dev)
        )[k_]
    dire("partenza dalle sole riprese: punti", len(p_), "senza colore", int((mig < -8).sum()))
    return p_.astype(float), cl.cpu().numpy().astype(float)


if not GEN:
    p, col = partenza()
else:
    _z = np.load(V_ / "partenza.npz")
    p, col = _z[f"p{k0}"].astype(float), _z[f"c{k0}"] / 255.0
face_n = len(vi["S"][0][::3])
nd, pos, qn, vic, rag, gr, nomi = Q.costruisci(
    X,
    vi["S"],
    vi["R"],
    vi["t"],
    vi["F"],
    M,
    k0,
    p,
    torch.load(A["da"], map_location="cpu", weights_only=False)["nodi"].numpy() if A["da"] else None,
)
C = Q.Corpo(nd, pos, qn, vic, rag, A["basi"]).to(dev)
if A["da"]:
    z = torch.load(A["da"], map_location="cpu", weights_only=False)
    assert z["extra"]["k0"] == k0
    C = Q.Corpo(
        z["nodi"].numpy(),
        z["pos"].numpy(),
        z["quat"].numpy(),
        z["vicini"].numpy(),
        z["raggi"].numpy(),
        A["basi"],
    ).to(dev)
    te = torch.tensor([x == "testa" for x in nomi], device=dev)[torch.as_tensor(gr, device=dev)]
    R0, t0_ = vi["R"][k0], vi["t"][k0]
    g_ = C.nodi[te].cpu().numpy()
    for k in np.nonzero(peso_t > 0.02)[
        0
    ]:  # la partenza sbagliata va raddrizzata anche nel corpo gia' allenato
        Rr = vi["R"][k] @ R0.T
        y = (g_ - t0_) @ Rr.T + vi["t"][k]
        w_ = float(peso_t[k])
        C.pos[k, te] = C.pos[k, te] * (1 - w_) + torch.tensor(y, dtype=torch.float32, device=dev) * w_
        q_ = torch.tensor(Q._q(Rr[None])[0], dtype=torch.float32, device=dev)
        o_ = C.quat[k, te]
        q_ = torch.where((o_ * q_).sum(-1, keepdim=True) < 0, -q_, q_.expand_as(o_))
        C.quat[k, te] = F.normalize(o_ * (1 - w_) + q_ * w_, dim=-1)
DITO = torch.tensor([x.startswith(("mano", "dito")) for x in nomi], device=dev)[
    torch.as_tensor(gr, device=dev)
]
GR = torch.tensor(
    [
        0
        if x.startswith(("mano", "dito", "polso"))
        else 1
        if x in ("testa", "collo")
        else 3
        if x.startswith(("braccio", "avambraccio"))
        else 2
        for x in nomi
    ],
    device=dev,
)[torch.as_tensor(gr, device=dev)]


def DAV_():
    return F.normalize(
        sum(
            F.normalize(
                (-V[c]["E"][:3, :3].T @ V[c]["E"][:3, 3] - C.nodi.mean(0))
                * torch.tensor([1.0, 1, 0], device=dev),
                dim=0,
            )
            for c in V
            if c in DAVANTI
        ),
        dim=0,
    )


def intaglia():
    """Ogni cubetto della posa di riferimento, portato in tanti fotogrammi, deve stare dentro ai contorni almeno meta' delle volte."""
    from scipy.ndimage import distance_transform_edt, label, binary_opening

    v = A["voxel"]
    lo = p.min(0) - 0.08
    n = np.ceil((p.max(0) + 0.08 - lo) / v).astype(int)
    g = torch.stack(torch.meshgrid(*[torch.arange(i, device=dev) for i in n], indexing="ij"), -1).reshape(
        -1, 3
    ).float() * v + torch.tensor(lo, dtype=torch.float32, device=dev)
    d = torch.cat([torch.cdist(x, C.nodi).min(1).values for x in g.split(40000)])
    qui = torch.nonzero(d < 0.16)[:, 0]
    g = g[qui]
    iw = [C.pesi(x) for x in g.split(200000)]
    K_ = list(range(3, N - 3, 5))
    K_ = sorted({min(FP, key=lambda f: abs(f - k)) for k in K_}) if GEN else K_
    GV = [x for x in PV if x[0] == "g"]
    pr = {
        (k, x): ex.submit(
            lambda k=k, x=x: (
                cv2.imread(str(V_ / f"views/{x}/{k:06d}.png"), -1),
                cv2.imread(str(V_ / f"views/{x}/{k:06d}_w.png"), 0),
            )
        )
        for k in K_
        if k in set(FP)
        for x in GV
    }
    fuori = {}
    visti = {}
    # davanti al busto ci sono quasi sempre le braccia: dove passano loro, il contorno non dice niente del busto
    _, _, _, (sa_, sb_, _), _ = Q.ossa(X, M, vi["R"], vi["t"])
    BR = [
        (
            i,
            0.085
            if x.startswith("braccio")
            else 0.075
            if x.startswith("avam")
            else 0.065
            if x.startswith("polso")
            else 0.05
            if x.startswith("mano")
            else 0.025,
        )
        for i, x in enumerate(nomi)
        if x.startswith(("braccio", "avambraccio", "polso", "mano", "dito"))
    ]
    gb = [x.startswith(("braccio", "avambraccio", "polso", "mano", "dito")) for x in nomi]
    nb = torch.tensor(gb, device=dev)[torch.as_tensor(gr, device=dev)]
    busto = ~torch.cat([nb[torch.cdist(x, C.nodi).argmin(1)] for x in g.split(40000)])

    def braccia(k, K, E, H_, W_):
        z = np.zeros((H_, W_), np.uint8)
        K, E = K.cpu().numpy(), E.cpu().numpy()
        f = lambda a: a @ E[:3, :3].T + E[:3, 3]
        for i, r_ in BR:
            if nomi[i].startswith("braccio"):
                a, b_ = sa_[k, i] * 0.45 + sb_[k, i] * 0.55, sb_[k, i]
            else:
                a, b_ = sa_[k, i], sb_[k, i]
            a, b_ = f(a), f(b_)
            q_ = [
                (int(K[0, 0] * c[0] / c[2] + K[0, 2]), int(K[1, 1] * c[1] / c[2] + K[1, 2])) for c in (a, b_)
            ]
            cv2.line(
                z,
                *[tuple(int(np.clip(v_, -5000, 5000)) for v_ in c) for c in q_],
                1,
                max(int(2 * r_ * K[0, 0] / a[2]), 1),
            )
        return torch.from_numpy(z).to(dev) > 0

    def vota(nome, y, K, E, m, w=None, br=None):
        c = y @ E[:3, :3].T + E[:3, 3]
        u = (K[0, 0] * c[:, 0] / c[:, 2] + K[0, 2]).round().long()
        r = (K[1, 1] * c[:, 1] / c[:, 2] + K[1, 2]).round().long()
        H_, W_ = m.shape
        ok = (u >= 0) & (u < W_) & (r >= 0) & (r < H_) & (c[:, 2] > 0.1)
        i = r.clamp(0, H_ - 1) * W_ + u.clamp(0, W_ - 1)
        ok &= (w.reshape(-1)[i] > 90) if w is not None else True
        ok = ok & ~(busto & br.reshape(-1)[i])
        o = ok & (m.reshape(-1)[i] < 110)
        z = torch.zeros(len(y), device=dev)
        fuori[nome] = fuori.get(nome, z) + o
        visti[nome] = visti.get(nome, z) + ok

    with torch.no_grad():
        for k in K_:
            pn, qn_ = C.mossa(torch.tensor([k], device=dev))
            y = torch.cat(
                [
                    (w[..., None] * (Q.ruota(qn_[0][i], x[:, None] - C.nodi[i]) + pn[0][i])).sum(1)
                    for x, (i, w) in zip(g.split(200000), iw)
                ]
            )
            for c in cal:
                j = min(max(int(round(k - OFF[c] + OFF["front"])), 0), N - 1)
                vota(
                    c,
                    y,
                    V[c]["K"],
                    V[c]["E"],
                    V[c]["m"][j],
                    None,
                    braccia(k, V[c]["K"], V[c]["E"], *V[c]["m"][j].shape),
                )
            for x in GV:
                if (k, x) in pr:
                    a_, w_ = pr[k, x].result()
                    vota(
                        x,
                        y,
                        PV[x][0],
                        PV[x][1],
                        torch.from_numpy(a_[..., 3]).to(dev),
                        torch.from_numpy(w_).to(dev),
                        braccia(k, PV[x][0], PV[x][1], *w_.shape),
                    )
        q = {x: torch.where(visti[x] > 2, fuori[x] / visti[x].clamp_min(1), 0.0) for x in fuori}
        via = torch.zeros(len(g), dtype=torch.bool, device=dev)
        for c in cal:
            via |= q[c] > 0.5
        for i in range(len(GV)):
            via |= (q[GV[i]] + q[GV[i - 1]] + q[GV[(i + 1) % len(GV)]]) / 3 > 0.5
    # le mani passano davanti alla pancia: dove stanno loro la pancia non c'e', e nemmeno piu' in fuori
    con = torch.zeros(len(g), device=dev)
    ig = torch.full((int(np.prod(n)),), -1, dtype=torch.long, device=dev)
    ig[qui] = torch.arange(len(qui), device=dev)
    nn_ = torch.tensor(n, device=dev)
    b_ = torch.nonzero(GR == 2)[:, 0]
    lo_t = torch.tensor(lo, dtype=torch.float32, device=dev)
    av = DAV_()
    lat = F.normalize(torch.cross(av, torch.tensor([0.0, 0, 1.0], device=dev), dim=0), dim=0)
    su_ = torch.tensor([0.0, 0, 1.0], device=dev)
    ok_m = np.isfinite(S0[:, :, 0, 0])
    with torch.no_grad():
        for k in range(1, N - 1):
            J_ = [M[k, h_] for h_ in (0, 1) if ok_m[k, h_]]
            if not J_:
                continue
            J_ = np.concatenate(J_)
            J_ = torch.tensor(np.concatenate([J_, (J_[1:] + J_[:-1]) / 2]), dtype=torch.float32, device=dev)
            pn, qn_ = C.mossa(torch.tensor([k], device=dev))
            d_ = torch.cdist(J_, pn[0][b_])
            j_ = b_[d_.argmin(1)]
            y = Q.ruota(qn_[0][j_] * torch.tensor([1.0, -1, -1, -1], device=dev), J_ - pn[0][j_]) + C.nodi[j_]
            y = y[d_.min(1).values < 0.14]
            if not len(y):
                continue
            t_ = torch.arange(-0.012, 0.16, v * 0.8, device=dev)
            r_ = torch.arange(-0.012, 0.0121, v, device=dev)
            q_ = (
                y[:, None, None, None]
                + t_[None, :, None, None, None] * av
                + r_[None, None, :, None, None] * lat
                + r_[None, None, None, :, None] * su_
            )
            w_ = ((q_.reshape(-1, 3) - lo_t) / v).round().long()
            w_ = w_[((w_ >= 0) & (w_ < nn_)).all(1)]
            f_ = torch.unique(w_[:, 0] * nn_[1] * nn_[2] + w_[:, 1] * nn_[2] + w_[:, 2])
            f_ = ig[f_]
            con[f_[f_ >= 0]] += 1
        gg = torch.cat([GR[torch.cdist(x, C.nodi).argmin(1)] for x in g.split(40000)])
        scava = (con >= 3) & (gg == 2) & ~via
        dire("scavati dalle mani litri", round(float(scava.sum()) * v**3 * 1000, 2))
        via |= scava
    B = np.zeros(int(np.prod(n)), bool)
    B[qui[~via].cpu().numpy()] = True
    B = binary_opening(B.reshape(n), np.ones((2, 2, 2)))
    l, m = label(B)
    B = l == 1 + np.bincount(l.reshape(-1))[1:].argmax()
    if not GEN:  # nessuna camera guarda di profilo: lo spessore si ricava fetta per fetta dall'ellisse che tocca i contorni di tutte le camere
        from scipy.optimize import least_squares
        from scipy.ndimage import gaussian_filter1d

        iv = np.argwhere(B)
        tv = torch.tensor(iv * v + lo, dtype=torch.float32, device=dev)
        nv = torch.cat([torch.cdist(x, C.nodi).argmin(1) for x in tv.split(40000)]).cpu().numpy()
        nm = np.array([nomi[a] for a in np.asarray(gr)])[nv]
        xy = iv[:, :2] * v + lo[:2]
        zi = iv[:, 2]
        av2 = DAV_().cpu().numpy()[:2]
        av2 /= np.linalg.norm(av2)
        la2 = np.array([-av2[1], av2[0]])
        ind = np.full(int(np.prod(n)), -1)
        ind[qui.cpu().numpy()] = np.arange(len(qui))
        ii = ind[np.ravel_multi_index(iv.T, n)]
        vs = {c: (visti[c] > 5).cpu().numpy()[ii] for c in cal}
        tieni_ = np.ones(len(iv), bool)
        prima = len(iv)
        segno = {}
        an_, sp_ = (X[k0, 11] + X[k0, 12]) / 2, (X[k0, 5] + X[k0, 6]) / 2
        for parte, chi, rap in (
            ("busto", ("vita", "petto", "bacino"), 0.72),
            ("sx", ("coscia_sx", "gamba_sx"), 1.0),
            ("dx", ("coscia_dx", "gamba_dx"), 1.0),
        ):
            qp = np.isin(nm, chi)
            zz, pr_ = [], []
            for z_ in range(n[2]):
                q_ = np.nonzero(qp & (zi == z_))[0]
                if len(q_) < 40:
                    continue
                p2 = xy[q_]
                H_ = []
                m0 = p2.mean(0)
                h0 = z_ * v + lo[2]
                if (
                    parte != "busto"
                ):  # le gambe si coprono a vicenda: larghezza da davanti, profondita' dall'asse dello scheletro
                    A_, B_, C_ = X[k0, [11, 13, 15] if parte == "sx" else [12, 14, 16]]
                    ax_ = np.array(
                        [np.interp(h0, [C_[2], B_[2], A_[2]], [C_[a], B_[a], A_[a]]) for a in (0, 1)]
                    )
                    L_ = np.percentile(p2 @ la2, [1, 99])
                    a0 = max(np.ptp(L_) / 2, 0.03)
                    zz.append(z_)
                    pr_.append(np.array([L_.mean(), ax_ @ av2 - 0.008, math.log(a0), math.log(a0 * 1.08)]))
                    continue
                su_t = np.clip((h0 - an_[2]) / max(sp_[2] - an_[2], 0.2), -0.3, 1.2)
                rap = np.interp(su_t, [-0.2, 0.1, 0.45, 0.75, 1.1], [0.70, 0.76, 0.90, 0.84, 0.72])
                ax_ = (an_[:2] + (sp_ - an_)[:2] * np.clip(su_t, 0, 1)) @ av2 + np.interp(
                    su_t, [0.1, 0.5, 1.0], [0.0, 0.028, 0.015]
                )
                for c in cal:
                    if vs[c][q_].mean() < 0.5:
                        continue
                    o_ = (-V[c]["E"][:3, :3].T @ V[c]["E"][:3, 3]).cpu().numpy()[:2] - m0
                    o_ /= np.linalg.norm(o_)
                    no_ = np.array([-o_[1], o_[0]])
                    for s_ in (1.0, -1.0):
                        H_.append((*(no_ * s_), np.percentile(p2 @ (no_ * s_), 99.7) + v / 2))
                H_ = np.array(H_)
                if len(H_) < 4:
                    continue
                Nn, h_ = H_[:, :2], H_[:, 2]
                L_ = np.percentile(p2 @ la2, [1, 99])
                a0 = np.ptp(L_) / 2
                L0_ = L_.mean()
                f = lambda t: np.append(
                    (lambda e: np.where(e > 0, e, 0.3 * e))(
                        t[0] * (Nn @ la2)
                        + t[1] * (Nn @ av2)
                        + np.sqrt((np.exp(t[2]) * (Nn @ la2)) ** 2 + (np.exp(t[3]) * (Nn @ av2)) ** 2)
                        - h_
                    ),
                    [
                        0.12 * (t[3] - t[2] - math.log(rap)),
                        1.1 * (t[1] - ax_),
                        0.8 * (math.exp(t[2]) - a0),
                        0.8 * (t[0] - L0_),
                    ],
                )
                r_ = least_squares(
                    f, [L0_, ax_, math.log(a0), math.log(a0 * rap)], loss="soft_l1", f_scale=0.01
                )
                zz.append(z_)
                pr_.append(r_.x)
            if not zz:
                continue
            # dai fianchi alle cosce lo spessore cala con continuita': niente scalino sotto il bacino
            pr_ = np.array(pr_)
            hz = np.array(zz) * v + lo[2]
            if parte == "busto":
                b_f = math.exp(np.interp(an_[2] + 0.02, hz, pr_[:, 3]))
            cala = np.interp(hz, [an_[2] - 0.22, an_[2] + 0.02], [0.103, b_f])
            giu = hz < an_[2] + 0.02
            pr_[giu, 3] = np.log(
                np.minimum(np.exp(pr_[giu, 3]), cala[giu])
                if parte == "busto"
                else np.where(hz[giu] > an_[2] - 0.22, cala[giu], np.exp(pr_[giu, 3]))
            )
            pr_ = gaussian_filter1d(pr_, 3.0, axis=0, mode="nearest")
            segno[parte] = np.c_[np.array(zz) * v + lo[2], pr_]
            T_ = np.stack([np.interp(np.arange(n[2]), zz, pr_[:, a]) for a in range(4)], 1)[zi]
            e_ = (np.abs(xy @ la2 - T_[:, 0]) / (np.exp(T_[:, 2]) + 0.012)) ** 2.4 + (
                np.abs(xy @ av2 - T_[:, 1]) / (np.exp(T_[:, 3]) + 0.012)
            ) ** 2.4
            tieni_ &= ~qp | (e_ <= 1)
        for l_ in ("sx", "dx"):  # i piedi: attorno al segmento tallone-punta
            q_ = (nm == "piede_" + l_) | (
                (nm == "gamba_" + l_) & (iv[:, 2] * v + lo[2] < X[k0, 15 if l_ == "sx" else 16, 2])
            )
            a_, b_ = sa_[k0, nomi.index("piede_" + l_)], sb_[k0, nomi.index("piede_" + l_)]
            b_ = b_ + (b_ - a_) * 0.15
            w_ = b_ - a_
            y_ = iv * v + lo
            t_ = np.clip((y_ - a_) @ w_ / (w_ @ w_), 0, 1)
            tieni_ &= ~q_ | (
                np.linalg.norm((y_ - a_ - t_[:, None] * w_) * [1, 1, 0.85], axis=1) < 0.066 - 0.014 * t_
            )
        y_ = iv * v + lo  # maniche: attorno alle ossa del braccio
        for i, x_ in enumerate(nomi):
            if x_.startswith(("braccio", "avambraccio", "polso", "mano", "dito")):
                q_ = np.nonzero(nm == x_)[0]
                a_, b_ = sa_[k0, i], sb_[k0, i]
                w_ = b_ - a_
                t_ = np.clip((y_[q_] - a_) @ w_ / max(w_ @ w_, 1e-9), 0, 1)
                tieni_[q_] &= np.linalg.norm(y_[q_] - a_ - t_[:, None] * w_, axis=1) < (
                    0.115
                    if x_.startswith("braccio")
                    else 0.092
                    if x_.startswith("avam")
                    else 0.062
                    if x_.startswith("polso")
                    else 0.055
                    if x_.startswith("mano")
                    else 0.024
                )
        tieni_ &= y_[:, 2] > np.median(X[:, 17:23, 2]) - 0.035  # sotto il pavimento non c'e' niente
        B = np.zeros_like(B)
        B[tuple(iv[tieni_].T)] = True
        l, m = label(B)
        B = l == 1 + np.bincount(l.reshape(-1))[1:].argmax()
        dire("spessore ricavato dai contorni, tolti litri", round((prima - B.sum()) * v**3 * 1000, 1))
        np.savez(OUT / "forma.npz", B=B, lo=lo, v=v, **segno)
    if A["solo"]:
        dire("solo forma")
        sys.exit(0)
    dist = distance_transform_edt(~B) * v
    dentro = distance_transform_edt(B) * v
    sup = np.argwhere(B & (dentro < v * 1.6)) * v + lo
    iv = np.argwhere(B)
    tv = torch.tensor(iv * v + lo, dtype=torch.float32, device=dev)
    gv = torch.cat([GR[torch.cdist(x, C.nodi).argmin(1)] for x in tv.split(40000)]).cpu().numpy()
    BT = np.zeros_like(B)
    BT[tuple(iv[gv == 2].T)] = True
    global SEGNO
    SEGNO = torch.tensor(
        (distance_transform_edt(~BT) - distance_transform_edt(BT)) * v, dtype=torch.float32, device=dev
    )
    dire("forma intagliata: volume litri", round(B.sum() * v**3 * 1000, 1), "punti di superficie", len(sup))
    return (
        torch.tensor(dist, dtype=torch.float32, device=dev),
        torch.tensor(lo, dtype=torch.float32, device=dev),
        v,
        sup,
    )


_v = DAV_().cpu().numpy()
AZ0 = math.degrees(math.atan2(_v[1], _v[0]))
CEN = np.median((X[:, 11] + X[:, 12]) / 2, 0)[:2]
_b = np.nonzero(vi["visto"] >= 2)[0]
USA = (
    [int(min(_b[0], 25)), int(max(_b[-1], N - 26))] if len(_b) else [0, N - 1]
)  # all'inizio e alla fine puo' uscire dalle inquadrature
dire("guarda verso", round(AZ0), "gradi, centro", CEN.round(2).tolist(), "fotogrammi buoni", USA)
DIST, LO, VX, SUP = intaglia()


def affonda(pn, qq):
    """Quanto mani e avambracci entrano nel busto, fotogramma per fotogramma."""
    r = 0.0
    for a_ in (1, 2):
        p_, q_ = pn[a_], qq[a_]
        b_ = GR == 2
        m_ = (GR == 0) | (GR == 3)
        m_ = m_ & MOB
        j_ = torch.nonzero(b_)[:, 0][torch.cdist(p_[m_], p_[b_]).argmin(1)]
        qi = q_[j_] * torch.tensor([1.0, -1, -1, -1], device=dev)
        y = Q.ruota(qi, p_[m_] - p_[j_]) + C.nodi[j_]
        g = (y - LO) / VX
        n = torch.tensor(SEGNO.shape, device=dev)
        u_ = g / (n - 1) * 2 - 1
        sd = F.grid_sample(
            SEGNO[None, None], u_[:, [2, 1, 0]][None, None, None], align_corners=True, padding_mode="border"
        )[0, 0, 0, 0]
        r = r + (F.relu(torch.where(GR[m_] == 0, 0.012, 0.0) - sd) / 0.01).clamp(max=6).mean()
    return r


def distanza_fuori(x):
    g = (x - LO) / VX
    n = torch.tensor(DIST.shape, device=dev)
    u = g / (n - 1) * 2 - 1
    return F.grid_sample(
        DIST[None, None], u[:, [2, 1, 0]][None, None, None], align_corners=True, padding_mode="border"
    )[0, 0, 0, 0]


def margine(x):
    with torch.no_grad():
        t = GR[torch.cat([torch.cdist(y, C.nodi).argmin(1) for y in x.split(50000)])]
    global margT, margD
    margT = t
    margD = torch.cat([DITO[torch.cdist(y, C.nodi).argmin(1)] for y in x.split(50000)])
    return torch.where(t == 0, 1.0, torch.where(t == 1, 0.03, 0.008))


with torch.no_grad():
    t_ = torch.tensor(p, dtype=torch.float32, device=dev)
    g_ = GR[torch.cdist(t_, C.nodi).argmin(1)]
    tieni = ((g_ == 0) | (torch.cdist(t_, C.nodi[-face_n:]).min(1).values < 0.015)).cpu().numpy()
    s_ = torch.tensor(SUP, dtype=torch.float32, device=dev)
    gs = torch.cat([GR[torch.cdist(y, C.nodi).argmin(1)] for y in s_.split(50000)])
    vf = torch.cat([torch.cdist(y, C.nodi[-face_n:]).min(1).values for y in s_.split(50000)])
    s_ = s_[(gs != 0) & (vf > 0.015)]
    vic_ = torch.cat([torch.cdist(y, t_).argmin(1) for y in s_.split(20000)]).cpu().numpy()
r0 = np.random.default_rng(1)
s_ = s_.cpu().numpy()
quanti = min(len(s_), 160000)
i_ = r0.choice(len(s_), quanti, replace=False)
p, col, ripeti = (
    np.concatenate([p[tieni], s_[i_]]),
    np.concatenate([col[tieni], col[vic_[i_]]]),
    np.concatenate([np.full(tieni.sum(), A["copie"]), np.ones(quanti, int)]),
)
r = np.random.default_rng(0)
n = A["copie"]
q = np.repeat(p, ripeti, 0)
q += r.normal(0, 0.002, q.shape)
cc = np.repeat(col, ripeti, 0) * 1.0
g0 = np.array(G0["front"])
cc = cc / g0
P = torch.nn.ParameterDict(
    {
        k: torch.nn.Parameter(torch.tensor(v, dtype=torch.float32, device=dev))
        for k, v in dict(
            means=q,
            scales=np.full(q.shape, math.log(0.0035)),
            quats=r.normal(size=(len(q), 4)),
            opacities=np.full(len(q), 0.0),
            rgb=cc,
            amp=np.zeros((len(q), A["basi"])),
        ).items()
    }
)
LR = dict(means=8e-5, scales=5e-3, quats=1e-3, opacities=3e-2, rgb=2e-3, amp=2e-3)
O = {k: torch.optim.Adam([{"params": P[k], "lr": v, "name": k}], eps=1e-15) for k, v in LR.items()}
Og = torch.optim.SparseAdam(C.grosso.parameters(), lr=6e-3)
Of = torch.optim.SparseAdam(C.fine.parameters(), lr=4e-3)
gu = torch.nn.Parameter(
    torch.tensor([G0.get(c, (1.1, 1.1, 1.1)) for c in cal], dtype=torch.float32, device=dev).log()
)
Ou = torch.optim.Adam([gu], lr=2e-4)
ic = {c: i for i, c in enumerate(cal)}
mc = torch.nn.Parameter(torch.zeros(len(cal), 4, 3, device=dev))
Om = torch.optim.Adam([mc], lr=2e-4)


def tinta(c):
    return torch.cat([torch.diag(gu[ic[c]].exp()) + mc[ic[c], :3], mc[ic[c], 3:] * 0.2])


from gsplat import MCMCStrategy

T = A["passi"]
ST = MCMCStrategy(
    cap_max=A["tetto"],
    noise_lr=2e5,
    refine_start_iter=600,
    refine_stop_iter=int(T * 0.7),
    refine_every=100,
    min_opacity=0.01,
)
st = ST.initialize_state()
ST.check_sanity(P, O)
fermi = torch.tensor([x.startswith(("coscia", "gamba", "piede", "bacino")) for x in nomi], device=dev)[
    torch.as_tensor(gr, device=dev)
]
face = torch.zeros(len(nd), device=dev)
face[-len(vi["S"][0][::3]) :] = 1
dire("gaussiani", len(q))


def scena(S, K, E, w, h, gain):
    R = render(
        S["means"],
        S["quats"],
        S["scales"],
        S["opacities"],
        (S["colors"] @ gain[:3] + gain[3] if gain.dim() == 2 else S["colors"] * gain).clamp_min(0),
        E[None],
        opencv_to_render_K(K[None]),
        w,
        h,
        backend="gsplat",
    )
    return R[0][0], R[1][0]


def scala(K, s):
    K = K.clone()
    K[:2, :2] /= s
    K[0, 2] = (K[0, 2] + 0.5) / s - 0.5
    K[1, 2] = (K[1, 2] + 0.5) / s - 0.5
    return K


def giu(x, s):
    return x if s == 1 else F.avg_pool2d(x.permute(2, 0, 1)[None], s)[0].permute(1, 2, 0)


ALONE = dict(dx=0, sx=0, front=0, phone=7, insta=5)


def banda(m, r):
    if r < 2:
        return torch.ones_like(m)
    x = m.permute(2, 0, 1)[None]
    k = 2 * r + 1
    dentro = -F.max_pool2d(-x, k, 1, r)
    return 1 - ((x > 0.05) & (dentro < 0.5)).float()[0].permute(1, 2, 0)


LU = torch.tensor([0.299, 0.587, 0.114], device=dev)


def confronto(a, b, cr=0.35):
    d = a - b
    l = (d * LU).sum(-1, keepdim=True)
    return 0.8 * (l.abs().mean() + cr * (d - l).abs().mean()) + 0.2 * (1 - ssim(a[None], b[None]))


TAV = []
VERSO = F.normalize(
    sum(
        F.normalize(
            (-V[c]["E"][:3, :3].T @ V[c]["E"][:3, 3] - C.nodi.mean(0))
            * torch.tensor([1.0, 1, 0], device=dev),
            dim=0,
        )
        for c in V
        if c in DAVANTI
    ),
    dim=0,
)


def tavolozza():
    """Le poche tinte vere della persona: quelle troppo simili sono lo stesso tessuto visto con luci diverse."""
    with torch.no_grad():
        o = torch.sigmoid(P["opacities"])
        l = (P["rgb"] * LU).sum(-1)
        t = cromia(P["rgb"])
        w = o * (l > 0.04) * (((P["means"] - P["means"].mean(0)) @ VERSO) > 0)
        r = []
        w = w.clone()
        for _ in range(8):
            if w.sum() < 0.004 * o.sum():
                break
            c = t[torch.multinomial(w, 1)[0]]
            q = torch.multinomial(w, min(4000, len(w)))
            d = torch.cdist(t[q], t[q])
            c = t[q[(d < 0.1).sum(1).argmax()]]
            for _ in range(8):
                k = w * torch.exp(-((t - c) ** 2).sum(-1) / (2 * 0.1**2))
                c = (k[:, None] * t).sum(0) / k.sum().clamp_min(1e-6)
            r.append(c)
            w = w * (((t - c) ** 2).sum(-1) > A["raggio"] ** 2)
        return torch.stack(r) if r else t[:1] * 0


def cromia(x):
    x = x + 0.03
    return torch.stack([torch.log(x[:, 0] / x[:, 1]), torch.log(x[:, 2] / x[:, 1])], -1)


def anello(az, r, h, mira, fov, w, hh):
    a = math.radians(az)
    o = np.array([CEN[0] + r * math.cos(a), CEN[1] + r * math.sin(a), h])
    z = np.array([*CEN, mira]) - o
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    E = np.eye(4)
    E[:3, :3] = R
    E[:3, 3] = -R @ o
    f = hh / 2 / math.tan(math.radians(fov) / 2)
    return torch.tensor(
        [[f, 0, (w - 1) / 2], [0, f, (hh - 1) / 2], [0, 0, 1.0]], dtype=torch.float32, device=dev
    ), torch.tensor(E, dtype=torch.float32, device=dev)


def foto(nome):
    righe = []
    with torch.no_grad():
        for f in (k0, 20, 100, 200, 300):
            S, _ = C.stato(P, f)
            r = []
            for az, v in (
                (AZ0, (4.3, 1.25, 0.92, 27)),
                (AZ0 + 96, (4.3, 1.25, 0.92, 27)),
                (AZ0 - 154, (4.3, 1.25, 0.92, 27)),
                (AZ0 + 18, (2.2, 1.55, 1.5, 20)),
                (AZ0 + 71, (2.2, 1.55, 1.5, 20)),
            ):
                K, E = anello(az, *v, 420, 640)
                c, a = scena(S, K, E, 420, 640, tinta("front"))
                r.append(((c + (1 - a) * 0.55).clamp(0, 1) ** 0.7 * 255).byte().cpu().numpy()[..., ::-1])
            righe.append(np.hstack(r))
    cv2.imwrite(str(OUT / nome), np.vstack(righe), [1, 90])


def misura():
    r = {}
    with torch.no_grad():
        for c in cal:
            e = []
            for j in range(7, N, 29):
                f = j + OFF[c] - OFF["front"]
                S, _ = C.stato(P, f)
                m = V[c]["m"][j].float()[..., None] / 255
                g = V[c]["I"][j].float() / 255 * m
                w, a = scena(S, V[c]["K"], V[c]["E"], m.shape[1], m.shape[0], tinta(c))
                e.append(float(((w * m - g) ** 2).sum() / (m.sum() * 3)))
            r[c] = round(-10 * math.log10(np.mean(e)), 2)
    return r


MOB = torch.tensor([x.startswith(("mano", "dito", "polso", "avambraccio")) for x in nomi], device=dev)[
    torch.as_tensor(gr, device=dev)
]
MANI = [i for i, x in enumerate(nomi) if x.startswith(("mano", "dito", "polso"))]
_, _, _, (sm, tm, rm), _ = Q.ossa(X, M, vi["R"], vi["t"])
RID = 8
DM = {}
for c in DAVANTI:  # dove passano le mani, visto da ogni camera davanti
    if c not in V:
        continue
    K_, E_ = V[c]["K"].cpu().numpy(), V[c]["E"].cpu().numpy()
    hh, ww = V[c]["m"].shape[1:]
    z = np.zeros((N, hh // RID + 1, ww // RID + 1), np.uint8)
    for j in range(N):
        k = int(np.clip(round(j + OFF[c] - OFF["front"]), 0, N - 1))
        for i in MANI:
            a_, b_ = [E_[:3, :3] @ y + E_[:3, 3] for y in (sm[k, i], tm[k, i])]
            q_ = [
                (
                    int((K_[0, 0] * y[0] / y[2] + K_[0, 2]) / RID),
                    int((K_[1, 1] * y[1] / y[2] + K_[1, 2]) / RID),
                )
                for y in (a_, b_)
            ]
            cv2.line(
                z[j],
                q_[0],
                q_[1],
                1,
                max(int(2 * (0.055 if nomi[i][0] != "d" else 0.035) * K_[0, 0] / a_[2] / RID), 1),
            )
    DM[c] = torch.from_numpy(z).to(dev) > 0


def coperti(S, c, j):
    if c not in DM or margT is None or len(margT) != len(S["means"]):
        return S
    with torch.no_grad():
        y = S["means"] @ V[c]["E"][:3, :3].T + V[c]["E"][:3, 3]
        K_ = V[c]["K"]
        u = ((K_[0, 0] * y[:, 0] / y[:, 2] + K_[0, 2]) / RID).long()
        w = ((K_[1, 1] * y[:, 1] / y[:, 2] + K_[1, 2]) / RID).long()
        z = DM[c][j]
        ok = (u >= 0) & (w >= 0) & (u < z.shape[1]) & (w < z.shape[0])
        h = (ok & z[w.clamp(0, z.shape[0] - 1), u.clamp(0, z.shape[1] - 1)] & (margT == 2))[:, None]
    return {
        **S,
        "colors": torch.where(h, S["colors"].detach(), S["colors"]),
        "opacities": torch.where(h[:, 0], S["opacities"].detach(), S["opacities"]),
        "means": torch.where(h, S["means"].detach(), S["means"]),
        "scales": torch.where(h, S["scales"].detach(), S["scales"]),
    }


ip = None
ema = {}
ruo = []
ERR = np.ones((len(CAM), N))
mar = []
cv_ = []
margT = None
margD = None
G1 = torch.ones(3, device=dev)
# --- tempo di posa: quando le mani corrono la camera le registra mosse. Mosse le confronto, cosi' il modello sotto resta nitido
with torch.no_grad():
    _p = torch.cat([C.mossa(torch.arange(a, min(a + 60, N), device=dev))[0] for a in range(0, N, 60)])
    CORSA = torch.zeros(N, device=dev)
    CORSA[1:-1] = ((_p[2:] - _p[:-2]).norm(dim=-1) / 2)[:, MOB].quantile(0.8, dim=1)
    del _p
POSA = {c: A["posa"] for c in cal}
PROVE = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
VOTI = {c: torch.zeros(len(PROVE)) for c in cal}
QUANTI = {c: 0 for c in cal}
LONTANO = {c: float((V[c]["E"][:3, :3] @ C.nodi.mean(0) + V[c]["E"][:3, 3])[2]) for c in cal}


def mosso(c, f, s):
    return (
        float(CORSA[int(min(max(round(f), 0), N - 1))]) * float(V[c]["K"][0, 0]) / LONTANO[c] / s
    )  # pixel percorsi in un fotogramma


def esposta(c, f, jj, m, iw, s, posa):
    """Media di tre istanti dentro al tempo di posa."""
    im = al = 0.0
    for d_ in (-1 / 3, 0.0, 1 / 3):
        S_ = coperti(C.stato(P, f + d_ * posa, iw)[0], c, jj)
        a_, b_ = scena(S_, scala(V[c]["K"], s), V[c]["E"], m.shape[1], m.shape[0], tinta(c))
        im, al = im + a_ / 3, al + b_ / 3
    return im, al


def tara_posa(iw):
    """Quanto dura la posa di ogni camera: provo piu' valori sui fotogrammi veloci e tengo quello che somiglia di piu'."""
    with torch.no_grad():
        for c in cal:
            veloci = torch.nonzero(CORSA > CORSA.quantile(0.8))[:, 0].tolist()
            k = random.choice(veloci)
            jj = int(min(max(round(k - OFF[c] + OFF["front"]), 0), N - 1))
            f = jj + OFF[c] - OFF["front"]
            if mosso(c, f, 1) < 4:
                continue
            m = V[c]["m"][jj].float()[..., None] / 255
            g = V[c]["I"][jj].float() / 255 * m
            e = torch.tensor(
                [
                    float(((esposta(c, f, jj, m, iw, 1, q_)[0] - g).abs() * (m > 0.5)).sum() / m.sum())
                    for q_ in PROVE
                ]
            )
            VOTI[c] += e / e.mean()
            QUANTI[c] += 1
            if QUANTI[c] >= 12:
                v_ = VOTI[c].numpy()
                i_ = int(v_.argmin())
                POSA[c] = PROVE[i_]


for step in range(T):
    s = 4 if step < T * 0.08 else 2 if step < T * 0.25 else 1
    u = step / T
    giuL = 0.02 ** max(u, 0)
    O["means"].param_groups[0]["lr"] = LR["means"] * max(0.01, giuL)
    caldo = min(1, step / 300)
    cal_ = max(0.05, 0.1 ** (u * 1.2))
    for o, l in ((Og, 6e-3), (Of, 4e-3 if step > T * 0.08 else 0.0)):
        o.param_groups[0]["lr"] = l * caldo * cal_
    if not ruo:
        ruo = random.sample([(c, j) for c in CAM for j in range(N)], N * len(CAM))
    c0, j = ruo.pop()
    if step > 1500 and step % 2:
        x_ = int(np.searchsorted(np.cumsum(ERR.reshape(-1)), random.random() * ERR.sum()))
        c0, j = CAM[min(x_ // N, len(CAM) - 1)], x_ % N
    f = j + OFF[c0] - OFF["front"]
    f = min(max(f, 0.0), N - 1.0)
    a = min(int(f), N - 2)
    mv = C.mossa(torch.tensor([a - 1, a, a + 1, a + 2], device=dev))
    if ip is None or step % 20 == 0 or len(ip[0]) != len(P["means"]):
        ip = C.pesi(P["means"].detach())
    i, _ = ip
    w_ = torch.exp(-((P["means"][:, None] - C.nodi[i]) ** 2).sum(-1) / (2 * (C.raggi[i] * 0.75) ** 2)) + 1e-9
    S, _ = C.stato(P, f, (i, w_ / w_.sum(1, keepdim=True)), (mv[0][1:3], mv[1][1:3]))
    L = 0
    for c in [c0] + random.sample(
        [x for x in CAM if x != c0], A["viste"] - 1
    ):  # le altre camere allo stesso istante (il resto lo fa l'interpolazione)
        jj = int(round(f - OFF[c] + OFF["front"]))
        jj = min(max(jj, 0), N - 1)
        df = f if c == c0 else jj + OFF[c] - OFF["front"]
        corre = POSA[c] * mosso(c, df, s) > 2.0
        if c == c0:
            SS = S
        elif corre:
            SS = None
        else:
            SS = S if abs(df - f) < 0.02 else C.stato(P, df, (i, w_ / w_.sum(1, keepdim=True)))[0]
        m = V[c]["m"][jj].float()[..., None] / 255
        g = V[c]["I"][jj].float() / 255 * m
        m, g = giu(m, s), giu(g, s)
        bordo = banda(m, max(1, round(ALONE[c] / s)))
        if c in DIETRO:
            y_ = m[..., 0].amax(1) > 0.3
            t_ = int(torch.nonzero(y_)[0]) if y_.any() else 0
            h_ = int(m.shape[0] * 0.17)
            q_ = banda(m, max(2, round(26 / s)))
            bordo[: t_ + h_] = torch.minimum(bordo[: t_ + h_], q_[: t_ + h_])
        lato_ = max(2, round(18 / s))
        bordo = bordo.clone()  # sul taglio dell'inquadratura i pixel non sono buoni
        if m[-1].max() > 0.3:
            bordo[-lato_:] = 0
        if m[:, 0].max() > 0.3:
            bordo[:, :lato_] = 0
        if m[:, -1].max() > 0.3:
            bordo[:, -lato_:] = 0
        if corre:
            im, al = esposta(c, df, jj, m, (i, w_ / w_.sum(1, keepdim=True)), s, POSA[c])
        else:
            SS = coperti(SS, c, jj)
            im, al = scena(SS, scala(V[c]["K"], s), V[c]["E"], m.shape[1], m.shape[0], tinta(c))
        bg = torch.rand(3, device=dev)
        a_, b_ = im + (1 - al) * bg, g + (1 - m) * bg
        if step % 4 == 1:
            ERR[CAM.index(c), jj] = (
                0.7 * ERR[CAM.index(c), jj]
                + 0.3 * float(((a_ - b_).abs().detach() * bordo).sum() / (m.sum() * 3 + 1)) * 20
            )
        L = (
            L
            + (
                confronto(b_ + bordo * (a_ - b_), b_, 0.06 if c in DIETRO else 0.35)
                + A["l_sagoma"] * (bordo * (al - m)).abs().mean()
            )
            / A["viste"]
        )
    if A["l_prior"] > 0:
        k, v, g, w = CODA.get()
        K, E, W, H = PV[v]
        g = torch.from_numpy(g).to(dev).float() / 255
        w = torch.from_numpy(w).to(dev).float()[..., None] / 255
        gm = g[..., 3:]
        if v[0] == "g":
            o_ = E.new_tensor([*CEN.tolist(), float(X[k0, [11, 12], 2].mean()) + 0.15])
            y_ = E[:3, :3] @ o_ + E[:3, 3]
            r_ = int(K[1, 1] * y_[1] / y_[2] + K[1, 2])
            peso_ = torch.ones_like(w)
            peso_[r_:] = A["basso"]
        else:
            peso_ = torch.ones_like(w)
        SS = C.stato(P, k, (i, w_ / w_.sum(1, keepdim=True)))[0]
        im, al = scena(SS, K, E, W, H, tinta("front"))
        bg = torch.rand(3, device=dev)
        a_, b_ = im + (1 - al) * bg, g[..., :3] * gm + (1 - gm) * bg
        mix = b_ + w * (a_ - b_)
        L = (
            L
            + A["l_prior"] * (confronto(mix, b_) + (peso_ - 1).clamp_min(0).mul(w * (a_ - b_).abs()).mean())
            + A["l_sagoma_prior"] * (w * (al - gm)).abs().mean()
        )
    # il corpo si piega ma non si strappa, e si muove senza scatti
    pn, qq = mv
    vv = C.vicini
    e = Q.ruota(qq[1:3, :, None], (C.nodi[vv] - C.nodi[:, None])[None]) - (pn[1:3][:, vv] - pn[1:3, :, None])
    La = ((e**2).sum(-1) / C.raggi[:, None] ** 2).clamp(max=4).mean(-1)
    La = (La * (1 - 0.8 * face)).mean() + 0.3 * (1 - (qq[1:3][:, vv] * qq[1:3, :, None]).sum(-1).abs()).mean()
    acc = ((pn[:2] - 2 * pn[1:3] + pn[2:]) * 100) ** 2
    Lt = (acc.sum(-1) * (1 + 5 * fermi)).mean()
    sc = torch.exp(P["scales"])
    so = sc.sort(-1).values
    Lg = (
        A["op"] * (u < 0.6) * S["opacities"].mean()
        + A["solido"] * max(0.0, (u - 0.5) * 2) * (S["opacities"] * (1 - S["opacities"])).mean()
        + 5 * F.relu(so[:, 2] - 0.012).mean()
        + A["filo"] * F.relu(so[:, 2] / so[:, 1] - 3).mean()
        + A["piatto"] * so[:, 0].mean()
        + A["amp"] * (P["amp"] ** 2).mean()
        + 1e-5 * ((C.fine(torch.tensor([a, a + 1], device=dev)) ** 2).mean())
    )
    if step % 10 == 0 or len(mar) != len(P["means"]):
        mar = margine(P["means"].detach())
    esce = F.relu(distanza_fuori(P["means"]) - mar)
    im_ = torch.nonzero(margT == 0)[:, 0]
    if len(im_):
        dm_ = torch.cdist(P["means"][im_], C.nodi).min(1).values
        esce = esce.index_add(0, im_, F.relu(dm_ - torch.where(margD[im_], 0.012, 0.03)))
    Lg = Lg + A["guscio"] * (esce / 0.01).clamp(max=5).mean()
    if step > T * 0.15:
        K, E = anello(random.uniform(0, 360), 3.6, random.uniform(0.8, 1.7), 0.95, 32, 480, 860)
        _, al = scena(S, K, E, 480, 860, G1)
        Lg = Lg + A["netto"] * 4 * (al * (1 - al)).mean()
    if step % 50 == 0 or len(cv_) != len(P["means"]):
        with torch.no_grad():
            so_ = torch.sigmoid(P["opacities"])
            wi = w_ / w_.sum(1, keepdim=True) * so_[:, None]
            z_ = torch.zeros(len(C.nodi), 3, device=dev).index_add_(
                0, i.reshape(-1), (wi[..., None] * P["rgb"][:, None]).reshape(-1, 3)
            )
            n_ = torch.zeros(len(C.nodi), device=dev).index_add_(0, i.reshape(-1), wi.reshape(-1))
            m_ = z_ / n_[:, None].clamp_min(1e-6)
            cv_ = (wi[..., None] * m_[i]).sum(1) / wi.sum(1, keepdim=True).clamp_min(1e-6)
    Lg = Lg + A["vicino"] * (P["rgb"] - cv_).abs().mean()
    if step >= 1500:
        if step % 1000 == 500 or not len(TAV):
            TAV = tavolozza()
        cr = cromia(P["rgb"])
        q_ = torch.cdist(cr.detach(), TAV)
        j_ = q_.argmin(1)
        with torch.no_grad():
            pelle_ = torch.bincount(
                j_[margD],
                weights=S["opacities"].detach()[margD] * (P["rgb"].detach()[margD] * LU).sum(-1),
                minlength=len(TAV),
            ).argmax()
            j_ = torch.where(margD, pelle_, j_)
        lu_ = ((P["rgb"] * LU).sum(-1).detach() / 0.15).clamp(0.3, 1)
        pt = torch.where(margD, 0.5, torch.where(margT == 0, 0.1, torch.where(margT == 1, 0.5, 1.0)))
        Lg = Lg + A["tinta"] * (pt * lu_ * (cr - TAV[j_]).norm(dim=-1).clamp(max=0.45)).mean()
        if step % 3000 == 500:
            dire("tinte", [[round(float(v_), 2) for v_ in z_] for z_ in TAV.exp()])
    Lg = Lg + A["urto"] * affonda(pn, qq)
    L = L + A["arap"] * La + A["acc"] * Lt + Lg
    L.backward()
    for o in list(O.values()) + [Og, Of, Ou, Om]:
        o.step()
        o.zero_grad(set_to_none=True)
    with torch.no_grad():
        gu -= gu.mean(0, keepdim=True) - torch.tensor(
            [G0.get(c, (1.1, 1.1, 1.1)) for c in cal], device=dev
        ).log().mean(0, keepdim=True)
        mc -= mc.mean(0, keepdim=True)
        mc *= 0.9999
        P["rgb"].clamp_(0, 2)
    if step > T * 0.25 and step % 60 == 30:
        tara_posa((i, (w_ / w_.sum(1, keepdim=True)).detach()))
    if step % 3000 == 2999:
        dire("posa", {c: (POSA[c], (VOTI[c] / max(QUANTI[c], 1)).numpy().round(3).tolist()) for c in cal})
    if step % 100 == 99:
        with torch.no_grad():
            P["opacities"][esce > 0.012] = -6.0
    ST.step_post_backward(P, O, st, step, {}, lr=O["means"].param_groups[0]["lr"])
    if step % 100 == 0 or len(ip[0]) != len(P["means"]):
        ip = None
    for k_, v_ in dict(L=L, arap=La, acc=Lt).items():
        ema[k_] = float(v_) if k_ not in ema else 0.98 * ema[k_] + 0.02 * float(v_)
    if step % 500 == 0:
        dire(
            f"passo {step} scala {s}",
            {k_: round(v_, 5) for k_, v_ in ema.items()},
            "gaussiani",
            len(P["means"]),
            "opachi",
            round(float((torch.sigmoid(P["opacities"]) > 0.5).float().mean()), 2),
            "GB",
            round(torch.cuda.max_memory_allocated(dev) / 1e9, 1),
        )
    if step in (0, 500, 1500) or (step and step % 3000 == 0) or step == T - 1:
        foto(f"passo_{step:05d}.jpg")
        dire("PSNR", misura())
    if (step and step % 6000 == 0) or step == T - 1:
        Q.salva(
            OUT / "corpo.pt",
            C,
            P,
            dict(
                colori={c: gu[ic[c]].exp().tolist() for c in cal},
                k0=k0,
                passo=step,
                tinta={c: tinta(c).detach().cpu() for c in cal},
                off=OFF,
                az=AZ0,
                centro=CEN.tolist(),
                anche=float(X[k0, [11, 12], 2].mean()),
                usa=USA,
                cartella=str(PUNTI),
                gen=int(GEN),
            ),
        )
np.save(OUT / "errore.npy", ERR)
e_ = ERR.mean(0)
dire(
    "fotogrammi peggiori",
    np.argsort(-e_)[:20].tolist(),
    "medio",
    round(float(e_.mean()), 3),
    "massimo",
    round(float(e_.max()), 3),
)
dire("CORPO FATTO")
