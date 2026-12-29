"""Bordi fini e tela unica: tutte le camere alla stessa misura, dai ritagli a risoluzione piena. Riprende da dove era arrivato.
uso: tela.py <ripresa> [processi]"""

import shutil, types
from multiprocessing import Pool
from comune import *
from rifila import rifila

t = types.ModuleType("torch")
t.Tensor = object
sys.modules.setdefault("torch", t)
from mister4d.camera import Rig, Camera

D5, O = PIENO, DATI
W, H = 2056, 2160
VISO = dict(np.load(PUNTI / "viso3d.npz"))
CAL = leggi_cal(D5 / "calibration.json")
PC = matrici(D5 / "calibration.json")
FONDO = {}
S = {c: min(1.0, H / v["height"], 1720 / v["width"]) for c, v in CAL.items()}


def tela(x, s, interp=cv2.INTER_AREA):
    if s != 1:
        x = cv2.resize(x, None, fx=s, fy=s, interpolation=interp)
    x = x[-H:, :W]
    return cv2.copyMakeBorder(
        x, H - x.shape[0], 0, 0, W - x.shape[1], cv2.BORDER_CONSTANT
    )  # il vuoto sta in alto: sotto il bordo della ripresa la persona continua


def tinta(A):
    A = cv2.GaussianBlur(A.astype(np.float32), (0, 0), 2)
    return np.log((A + 8) / (A[..., 1:2] + 8))[..., [0, 2]]


def lente(I, m, c, k):
    """Via lo sfondo che si vede attraverso gli occhiali, dove sporgono oltre il viso."""
    z = VISO
    j = di_front(c, k)
    K, R, t = PC[c]
    pr = lambda X: (
        lambda Y: (
            np.stack([K[0, 0] * Y[:, 0] / Y[:, 2] + K[0, 2], K[1, 1] * Y[:, 1] / Y[:, 2] + K[1, 2]], 1)
            .round()
            .astype(np.int32)
        )
    )(X @ R.T + t)
    F = z["F"]
    yo = (F[33, 1] + F[263, 1]) / 2
    zo = F[168, 2]
    P = (
        np.array(
            [(x, yo + y, zo + q) for x in (-0.07, 0.07) for y in (-0.042, 0.022) for q in (-0.005, 0.035)]
        )
        @ z["R"][j].T
        + z["t"][j]
    )
    box = np.zeros(m.shape, np.uint8)
    cv2.fillConvexPoly(box, cv2.convexHull(pr(P)), 1)
    v = np.zeros(m.shape, np.uint8)
    u = pr(z["S"][j])
    [cv2.fillConvexPoly(v, u[q], 1) for q in z["tri"]]
    v = cv2.dilate(v, np.ones((9, 9), np.uint8))
    r = (box > 0) & (v == 0) & (m > 0)
    if r.sum() < 30:
        return m
    L = I.mean(-1)
    w = np.percentile(L[r], 88)
    if w < 60:
        return m
    # la tempia e il naso chiari non sono sfondo: tolgo solo quello che ha la tinta della parete e non della pelle
    y, x = np.nonzero(r | (v > 0))
    q = (slice(y.min(), y.max() + 1), slice(x.min(), x.max() + 1))
    T = tinta(I[q])
    luce = (v[q] > 0) & (L[q] > 0.6 * w)
    if luce.sum() <= 200:
        return m
    pelle = np.median(T[luce], 0)
    dp = np.linalg.norm(T - pelle, axis=-1)
    dm = np.linalg.norm(T - tinta(togli(FONDO[c])[q]), axis=-1)
    muro = np.zeros(m.shape, np.float32)
    muro[q] = np.clip((dp - dm) / 0.06 + 0.5, 0, 1)
    b = cv2.GaussianBlur(r * muro, (0, 0), 1.5)
    s = np.clip((w * 0.86 - L) / (0.3 * w), 0, 1)
    return (m * (1 - b + b * s)).round().astype(np.uint8)


def fai(a):
    c, k = a
    p = O / f"images/{c}/{k:06d}.jpg"
    if p.exists():
        return
    if c not in FONDO:
        FONDO[c] = cv2.imread(str(next((D5 / "background").glob(f"{c}.*"))))
    I, m = rifila(
        cv2.imread(str(D5 / f"images/{c}/{k:06d}.jpg")),
        cv2.imread(str(D5 / f"masks/{c}/{k:06d}.png"), 0),
        FONDO[c],
        c,
    )
    m = lente(I, m, c, k)
    scrivi(O / f"masks/{c}/{k:06d}.png", tela(m, S[c]))
    scrivi(p, tela(I, S[c]), cv2.IMWRITE_JPEG_QUALITY, 96)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    O.mkdir(parents=True, exist_ok=True)
    rig = Rig.load(D5 / "calibration.json")
    cam = {}
    for c in CAM:
        v = rig.cameras[c]
        K = np.array(v.K, float).copy()
        s = S[c]
        K[0, 0] *= s
        K[1, 1] *= s
        K[0, 2] = (K[0, 2] + 0.5) * s - 0.5
        K[1, 2] = (K[1, 2] + 0.5) * s - 0.5 + H - round(v.height * s)
        cam[c] = Camera(c, W, H, K, np.zeros(5), v.R, v.t, info={})
        g = next((D5 / "background").glob(f"{c}.*"))
        (O / "background" / g.name).exists() or scrivi(O / "background" / g.name, tela(cv2.imread(str(g)), s))
    Rig(cam, volume=rig.volume, undistorted=True, report=rig.report).save(O / "calibration.json")
    shutil.copy(D5 / "meta.json", O)
    pass
    with Pool(n) as P:
        for _ in P.imap_unordered(fai, [(c, k) for k in range(N) for c in CAM], 2):
            pass
    print("TELA FATTA", sum(1 for _ in (O / "images").rglob("*.jpg")))
