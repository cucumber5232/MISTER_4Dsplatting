"""Prepara le scene da generare: le viste che ho, e lo scheletro disegnato da tutte quelle che mancano. uso: viste_scene.py <ripresa> [processi]"""

import shutil
from multiprocessing import Pool
from viste import *

TUTTE = (
    [(c, (*VERE[c], *MISURE[c]), None) for c in VERI]
    + [(c, anello(az), az) for c, az in LATI]
    + [(None, anello(az), az) for az in AZ]
)


def tinta(I, m, T, tutta):
    """Luce dalla ripresa, tinta dal primo corpo: via il verde del telo riflesso sulla stoffa e sui capelli."""
    I = I.astype(np.float32)
    a = T[..., 3:].astype(np.float32) / 255
    G = T[..., :3].astype(np.float32)
    q = np.array([0.114, 0.587, 0.299], np.float32)
    f = lambda x, s: cv2.GaussianBlur(x, (0, 0), s)
    p = f(a, 3)[..., None] if a.ndim == 2 else f(a[..., 0], 3)[..., None]
    cr = f(G * a, 3) / np.maximum(p, 0.02)
    y0 = np.maximum((cr @ q)[..., None], 2)
    y = (I @ q)[..., None]
    ci = f(I * (m[..., None] > 100), 3) / np.maximum(f((m > 100).astype(np.float32), 3)[..., None], 0.02)
    yi = np.maximum((ci @ q)[..., None], 2)
    J = cr / y0 * y if tutta else I * np.clip((cr / y0 + 0.04) / (ci / yi + 0.04), 0.5, 1.6)
    J *= y / np.maximum((J @ q)[..., None], 1)
    w = np.clip(p * 2 - 0.6, 0, 1)
    return (I * (1 - w) + J * w).clip(0, 255).round().astype(np.uint8)


def fai(a):
    v, p, j, k = a
    c, (K, R, t, w, h), az = TUTTE[v]
    S = VIS / f"scene/pezzo_{p}"
    l, n = f"{v:02d}", f"{j:06d}"
    scrivi(
        S / "skeletons" / l / f"{n}.jpg", disegna(XS[k], WS[k], K, R, t, w, h), cv2.IMWRITE_JPEG_QUALITY, 92
    )
    if c and az is None:
        g = fotogramma(c, k)
        I = togli(cv2.imread(str(BASE / f"images/{c}/{g:06d}.jpg")))
        m = cv2.imread(str(BASE / f"masks/{c}/{g:06d}.png"), 0)
        I = tinta(I, m, cv2.imread(str(VIS / f"vere/{c}_tinta/{k:06d}.png"), -1), c in DIETRO)
    elif c:
        g = cv2.imread(str(VIS / f"vere/{c}/{k:06d}.png"), -1)
        I, m = g[..., :3], g[..., 3]
    else:
        return
    scrivi(S / "images" / l / f"{n}.jpg", I, cv2.IMWRITE_JPEG_QUALITY, 97)
    scrivi(S / "fmasks" / l / f"{n}.png", m)


if __name__ == "__main__":
    _, pezzi, _ = piano()
    fr = []
    shutil.rmtree(VIS / "scene", ignore_errors=True)
    for v, (c, (K, R, t, w, h), az) in enumerate(TUTTE):
        M = np.eye(4)
        M[:3, :3] = R.T
        M[:3, 3] = -R.T @ t
        M[:3, 1:3] *= -1
        fr.append(
            dict(
                camera_label=f"{v:02d}",
                nome=c or f"az{az}",
                fl_x=float(K[0, 0]),
                fl_y=float(K[1, 1]),
                cx=float(K[0, 2]),
                cy=float(K[1, 2]),
                w=int(w),
                h=int(h),
                transform_matrix=M.tolist(),
                file_path=f"images/{v:02d}/000000.jpg",
            )
        )
    for p in range(len(pezzi)):
        d = VIS / f"scene/pezzo_{p}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "transforms.json").write_text(json.dumps({"camera_model": "OPENCV", "frames": fr}))
    cv2.setNumThreads(1)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as P:
        P.map(
            fai,
            [(v, p, j, k) for p, q in enumerate(pezzi) for j, k in enumerate(q) for v in range(len(TUTTE))],
            16,
        )
    print("SCENE FATTE", len(pezzi), "pezzi,", len(TUTTE), "viste,", PRIMA, "in ingresso")
