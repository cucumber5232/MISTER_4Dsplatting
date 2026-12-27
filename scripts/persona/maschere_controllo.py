"""Controlla che ogni maschera contenga tutta la persona e rifa' quelle a cui manca un pezzo (testa, mani, gambe).
SAM 2 a volte prende solo la camicia: lo scheletro sa dove sta il resto, quindi gli do un punto per ogni parte.
uso: maschere_controllo.py <ripresa>"""

from comune import *
from mister4d.prior import upright
from mister4d.camera import Rig

PARTI = dict(
    testa=[0, 1, 2, 3, 4],
    busto=[5, 6, 11, 12],
    mano_sx=list(range(91, 112)),
    mano_dx=list(range(112, 133)),
    ginocchia=[13, 14],
    piedi=[15, 16],
)
X = np.load(PUNTI / "scheletro3d.npz")["X"]
PB = matrici(BASE / "calibration.json")
rig = Rig.load(BASE / "calibration.json")


def dentro(c, M):
    """Quanta parte di ogni pezzo sta nella maschera, sui fotogrammi in cui e' inquadrato."""
    r = {}
    for nome, J in PARTI.items():
        v = []
        for k in range(0, N, 5):
            m = M(k)
            h, w = m.shape
            m = cv2.dilate((m > 100).astype(np.uint8), np.ones((9, 9), np.uint8))
            u, z = prj(PB[c], X[di_front(c, k)][J])
            i = (u[:, 0] > 12) & (u[:, 0] < w - 12) & (u[:, 1] > 12) & (u[:, 1] < h - 12)
            if i.all():
                q = u.round().astype(int)
                v.append(m[q[:, 1], q[:, 0]].mean())
        if len(v) >= 5:
            r[nome] = round(float(np.mean(v)), 2)
    return r


def punti(c, k, w, h):
    """Un punto per parte, dalla testa ai piedi, solo quelli ben dentro l'inquadratura."""
    x = X[di_front(c, k)]
    C = [
        x[[0, 1, 2]].mean(0),
        x[[3, 4]].mean(0) + [0, 0, 0.07],
        x[[5, 6]].mean(0) * 0.85 + x[[11, 12]].mean(0) * 0.15,
        x[[5, 6, 11, 12]].mean(0),
        x[[11, 12]].mean(0),
        x[[5, 7]].mean(0),
        x[[6, 8]].mean(0),
        x[[7, 9]].mean(0),
        x[[8, 10]].mean(0),
        x[[91, 96, 100, 104, 108]].mean(0),
        x[[112, 117, 121, 125, 129]].mean(0),
        x[[11, 13]].mean(0),
        x[[12, 14]].mean(0),
        x[[13, 15]].mean(0),
        x[[14, 16]].mean(0),
        x[[15, 17, 18]].mean(0),
        x[[16, 20, 21]].mean(0),
    ]
    u, _ = prj(PB[c], np.array(C))
    return [(float(a), float(b)) for a, b in u if 10 < a < w - 10 and 10 < b < h - 10]


if __name__ == "__main__":
    rifatte = []
    salva = lambda c, k: BASE / f"masks/{c}/{k:06d}.png"
    net = None
    for c in CAM:
        r = dentro(c, lambda k: cv2.imread(str(salva(c, k)), 0))
        print(c, r, flush=True)
        if not r or min(r.values()) >= 0.8:
            continue
        if net is None:
            import torch
            from transformers import Sam2VideoModel, Sam2VideoProcessor
            from mister4d.segment import follow, turned_points

            nome = "facebook/sam2.1-hiera-large"
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            net = (
                Sam2VideoModel.from_pretrained(nome)
                .to(dev, torch.bfloat16 if dev == "cuda" else torch.float32)
                .eval()
            )
            proc = Sam2VideoProcessor.from_pretrained(nome)
        F = [
            cv2.cvtColor(cv2.imread(str(next((BASE / "images" / c).glob(f"{k:06d}.*")))), cv2.COLOR_BGR2RGB)
            for k in range(N)
        ]
        h, w = F[0].shape[:2]
        giri, _ = upright(rig.cameras[c])
        migliore = min(r.values()), None
        for k in (N // 2, N // 4, 3 * N // 4):  # se da un istante non viene, provo da un altro
            m = follow(
                [np.ascontiguousarray(np.rot90(f, giri)) for f in F],
                turned_points(punti(c, k, w, h), giri, w, h),
                k,
                net,
                proc,
                dev,
            )
            m = [np.ascontiguousarray(np.rot90(q, -giri)) for q in m]
            q = dentro(c, lambda j: m[j])
            print("  da", k, q, flush=True)
            if min(q.values()) > migliore[0]:
                migliore = min(q.values()), m
            if migliore[0] >= 0.9:
                break
        if migliore[1] is None:
            print("  non sono riuscito a migliorare", c)
            continue
        [scrivi(salva(c, k), q) for k, q in enumerate(migliore[1])]
        rifatte.append(c)
    (PUNTI / "maschere_rifatte.json").write_text(json.dumps(rifatte))
    print("MASCHERE CONTROLLATE, rifatte:", rifatte or "nessuna")
