"""Pezzi comuni delle viste generate: da dove si guarda, quali fotogrammi, scheletro disegnato, sagome."""

import math
from comune import *

VIS = O / "viste"
PRIOR = VIS / "prior"
PEZZO = 60
X3 = np.load(PUNTI / "scheletro3d.npz") if (PUNTI / "scheletro3d.npz").exists() else None
VERE = matrici(BASE / "calibration.json")
MISURE = {c: (v["width"], v["height"]) for c, v in leggi_cal(BASE / "calibration.json").items()}
if X3 is not None:
    XS, WS = X3["X"], X3["W"]
    ANCHE = float(np.nanmedian(XS[:, 11:13, 2]))
    CENTRO = tuple(np.nanmedian((XS[:, 11, :2] + XS[:, 12, :2]) / 2, 0).round(3).tolist())
    NASO = XS[:, 0]
    ALTO = float(np.nanmedian(NASO[:, 2])) + 0.16


def _az(c):
    K, R, t = VERE[c]
    o = -R.T @ t
    return math.degrees(math.atan2(o[1] - CENTRO[1], o[0] - CENTRO[0])) % 360


AZC = {c: _az(c) for c in CAM}
AF = AZC["front"]
delta = lambda a, b: abs((a - b + 180) % 360 - 180)
LATI = [
    (c, int(round(AZC[c] / 15) * 15) % 360) for c in ("dx", "sx") if c in CAM
]  # viste a figura intera accanto alle camere laterali, dal primo corpo
VERI = [c for c in ("front", "phone") if c in CAM]
AZ = list(range(0, 360, 15))
PRIMA = len(VERI) + len(LATI)


def piano():
    """Fotogrammi da generare, a pezzi da 60. Contiene sempre quello di riferimento del corpo."""
    p = json.loads((VIS / "piano.json").read_text())
    return p["fotogrammi"], p["pezzi"], {int(k): tuple(v) for k, v in p["dove"].items()}


def anello(az, r=2.5, h=1.05, mira=0.95, n=1024, fov=50):
    a = math.radians(az)
    o = np.array([CENTRO[0] + r * math.cos(a), CENTRO[1] + r * math.sin(a), h])
    z = np.array([*CENTRO, mira]) - o
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    f = n / 2 / math.tan(math.radians(fov) / 2)
    return np.array([[f, 0, n / 2 - 0.5], [0, f, n / 2 - 0.5], [0, 0, 1]]), R, -R @ o, n, n


_t = json.loads((QUI / "tavolozza.json").read_text())


def _sfuma(c, s):
    return (np.array(c, float) * (np.clip(s, 0.5, 0.9) - 0.5) / 0.4).round().astype(int).tolist()


def disegna(X, W, K, R, t, w, h):
    Y = X @ R.T + t
    z = Y[:, 2]
    u = np.stack([K[0, 0] * Y[:, 0] / z + K[0, 2], K[1, 1] * Y[:, 1] / z + K[1, 2]], 1)
    S = W.copy()
    n = np.cross(X[2] - X[1], X[0] - (X[1] + X[2]) / 2)
    n /= np.linalg.norm(n) + 1e-9
    S[:3] *= 0.5 - 0.5 * float(R[2] @ n)
    S = np.where(z > 0.1, S, 0)
    k = 2048 / max(w, h)
    I = np.zeros((round(h * k), round(w * k), 3), np.uint8)
    q = max(w, h) / 1024 * k
    L = []
    for i, (a, b, c) in enumerate(_t["ossa"]):
        s = min(S[a], S[b])
        if s >= 0.5:
            L.append(((z[a] + z[b]) / 2, a, b, _sfuma(c, s), 2 if i < 25 else 1))
    for _, a, b, c, g in sorted(L, key=lambda x: -x[0]):
        p = [tuple(int(round(v)) for v in u[j] * k) for j in (a, b)]
        e = int(round(2 * q * g))
        cv2.line(I, p[0], p[1], c, e)
        for j, o in zip((a, b), p):
            cv2.circle(I, o, e, _sfuma(_t["punti"][j], S[j]), -1)
    return cv2.resize(I, (w, h), interpolation=cv2.INTER_AREA)[..., ::-1]


def alfa(g):
    """Sagoma di una vista generata su fondo bianco."""
    m = (g.min(2) < 232).astype(np.uint8)
    n, l, s, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return np.zeros(m.shape, np.uint8)
    m = (l == 1 + s[1:, 4].argmax()).astype(np.uint8)
    n, l, s, _ = cv2.connectedComponentsWithStats(1 - m)
    for k in range(1, n):
        if s[k, 4] < 200:
            m[l == k] = 1
    return cv2.GaussianBlur(cv2.erode(m, np.ones((3, 3), np.uint8)) * 255, (0, 0), 1)
