"""Rifinisce la taratura con lo scheletro della persona, che vedono anche le camere dietro. Serve solo quando la ripresa ha la sua taratura.
Se le camere si spostano di piu' di un pixel e mezzo bisogna rifare i passi dall'inizio: lascia scritto rifai.txt.
uso: ritara.py <ripresa>"""

from comune import *
from tara import *

N_ = WORK / "taratura/pannello.npz"
FATTO = WORK / "taratura/rifinita.txt"
if __name__ == "__main__":
    if not N_.exists() or FATTO.exists():
        print("niente da rifinire")
        sys.exit(0)
    V = json.loads((WORK / "calibration.json").read_text())["cameras"]
    B = leggi_cal(BASE / "calibration.json")
    Z = dict(np.load(PUNTI / "scheletro2d.npz"))
    G = [0] + list(range(5, 17))
    T = np.arange(12, N - 12, max(1, N // 90))
    corpo = {}
    for c in CAM:  # dai fotogrammi raddrizzati a quelli originali, e sull'orologio di front
        K, Kb, d = np.array(V[c]["K"]), np.array(B[c]["K"]), np.array(V[c]["dist"])
        q = Z[c][:, G].astype(float)
        w = q[..., 2]
        t = np.clip(T - OFF[c] + OFF["front"], 0, N - 1.01)
        i = np.floor(t).astype(int)
        a = (t - i)[:, None, None]
        b = q[i, :, :2] * (1 - a) + q[i + 1, :, :2] * a
        ok = w[i] > 0.5 * np.percentile(w, 95)
        ok &= (
            (b[..., 0] > 15)
            & (b[..., 0] < B[c]["width"] - 15)
            & (b[..., 1] > 15)
            & (b[..., 1] < B[c]["height"] - 15)
        )
        x, y = (b[..., 0] - Kb[0, 2]) / Kb[0, 0], (b[..., 1] - Kb[1, 2]) / Kb[1, 1]
        r = x * x + y * y
        f = 1 + d[0] * r + d[1] * r * r
        corpo[c] = np.stack([K[0, 0] * x * f + K[0, 2], K[1, 1] * y * f + K[1, 2]], -1), ok
    salva(risolvi(N_, corpo), N_, WORK / "calibration.json")
    W = json.loads((WORK / "calibration.json").read_text())["cameras"]
    X = np.array([(a, b, h) for a in (-0.3, 0.3) for b in (-0.3, 0.3) for h in (0.1, 1.0, 1.8)])
    s = {}
    for c in CAM:
        p = [
            cv2.projectPoints(
                X,
                cv2.Rodrigues(np.array(v[c]["R"]))[0],
                np.array(v[c]["t"]),
                np.array(v[c]["K"]),
                np.array(v[c]["dist"]),
            )[0][:, 0]
            for v in (V, W)
        ]
        d = (
            (p[0] > 0).all(1)
            & (p[1] > 0).all(1)
            & (np.maximum(p[0], p[1]) < [V[c]["width"], V[c]["height"]]).all(1)
        )
        s[c] = round(float(np.linalg.norm(p[0] - p[1], axis=1)[d].max()), 1) if d.any() else 99.0
    print("spostamento massimo in pixel", s)
    FATTO.write_text(json.dumps(s))
    if max(s.values()) > 1.5:
        (O / "rifai.txt").write_text("prepara")
    print("TARATURA RIFINITA")
