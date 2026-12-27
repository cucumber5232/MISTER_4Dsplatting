"""Dati a risoluzione piena: dal 4K tengo solo il riquadro della persona. Riprende da dove era arrivato.
uso: ritaglia.py <ripresa> [processi]"""

import types
from multiprocessing import Pool
from comune import *

t = types.ModuleType("torch")
t.Tensor = object
sys.modules.setdefault("torch", t)
from mister4d.prepare import Rectifier
from mister4d.camera import Rig, Camera

LAVORO, D3, O = WORK, BASE, PIENO
rig = Rig.load(LAVORO / "calibration.json")
REC = {c: Rectifier(rig.cameras[c], 1, False) for c in CAM}
LARGO = {c: v["width"] for c, v in leggi_cal(BASE / "calibration.json").items()}


def riquadro(a):
    c, k = a
    m = cv2.imread(str(D3 / f"masks/{c}/{k:06d}.png"), 0) > 100
    y, x = np.nonzero(m)
    return c, x.min(), y.min(), x.max(), y.max()


def fai(a):
    c, k, (x0, y0, x1, y1) = a
    p = O / f"images/{c}/{k:06d}.jpg"
    if p.exists():
        return
    s = REC[c].camera.width / LARGO[c]
    M = np.array([[1 / s, 0, 0.5 / s - 0.5 + x0 / s], [0, 1 / s, 0.5 / s - 0.5 + y0 / s]], np.float64)
    m = cv2.warpAffine(
        cv2.imread(str(D3 / f"masks/{c}/{k:06d}.png"), 0),
        M,
        (x1 - x0, y1 - y0),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
    )
    scrivi(O / f"masks/{c}/{k:06d}.png", m)
    scrivi(
        p,
        togli(REC[c](cv2.imread(str(LAVORO / f"take01/frames/{c}/{k:06d}.jpg")))[y0:y1, x0:x1]),
        cv2.IMWRITE_JPEG_QUALITY,
        96,
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    P = Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
    f = O / "riquadri.json"
    O.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        r = P.map(riquadro, [(c, k) for c in CAM for k in range(N)], 16)
        B = {}
        for c in CAM:
            q = np.array([x[1:] for x in r if x[0] == c])
            s = REC[c].camera.width / LARGO[c]
            W, H = REC[c].camera.width, REC[c].camera.height
            a, b, e, g = (
                (q[:, 0].min() - 20) * s,
                (q[:, 1].min() - 20) * s,
                (q[:, 2].max() + 20) * s,
                (q[:, 3].max() + 20) * s,
            )
            a, b, e, g = (
                max(int(a) // 2 * 2, 0),
                max(int(b) // 2 * 2, 0),
                min(int(e) // 2 * 2, W),
                min(int(g) // 2 * 2, H),
            )
            B[c] = [a, b, e, g]
        f.write_text(json.dumps(B))
    B = json.loads(f.read_text())
    print({c: (b[2] - b[0], b[3] - b[1]) for c, b in B.items()}, flush=True)
    cam = {}
    for c in CAM:
        v = REC[c].camera
        K = np.array(v.K, float).copy()
        K[0, 2] -= B[c][0]
        K[1, 2] -= B[c][1]
        cam[c] = Camera(c, B[c][2] - B[c][0], B[c][3] - B[c][1], K, np.zeros(5), v.R, v.t, info={})
        g = next((D3 / "background").glob(f"{c}.*"))
        s = v.width / LARGO[c]
        bg = cv2.resize(cv2.imread(str(g)), (v.width, v.height), interpolation=cv2.INTER_CUBIC)[
            B[c][1] : B[c][3], B[c][0] : B[c][2]
        ]
        scrivi(O / "background" / g.name, bg)
    Rig(cam, volume=rig.volume, undistorted=True, report=rig.report).save(O / "calibration.json")
    m = json.loads((D3 / "meta.json").read_text())
    m["downscale"] = 1.0
    (O / "meta.json").write_text(json.dumps(m))
    L = [(c, k, B[c]) for k in range(N) for c in CAM]
    for i, _ in enumerate(P.imap_unordered(fai, L, 4)):
        pass
    print("RITAGLIO FATTO", sum(1 for _ in (O / "images").rglob("*.jpg")))
