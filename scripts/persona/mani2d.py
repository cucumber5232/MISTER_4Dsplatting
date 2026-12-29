"""Punti delle mani (21 per mano) in ogni camera, cercati attorno alle mani dello scheletro.
Nei gesti veloci un rilevatore solo sbaglia spesso: ne uso due con piu' ritagli, poi sceglie mani3d.py.
uso: mani2d.py <ripresa> [camere]"""

import mediapipe as mp
from comune import *
from rtmlib import RTMPose
from rtmlib.tools.solution.hand import Hand

C6 = matrici(DATI / "calibration.json")
X = np.load(PUNTI / "scheletro3d.npz")["X"]
H = {0: list(range(91, 112)), 1: list(range(112, 133))}  # 0 sinistra, 1 destra
RITAGLI = ((0.22, 0), (0.30, 0), (0.40, 0), (0.30, 1))  # lato in metri, quarti di giro
RIQUADRI = (0.17, 0.23)
VUOTO, LATO = 150, 512

rete = RTMPose(
    Hand.MODE["lightweight"]["pose"], model_input_size=(256, 256), backend="onnxruntime", device="cpu"
)
M = mp.solutions.hands.Hands(
    static_image_mode=True, max_num_hands=1, min_detection_confidence=0.15, model_complexity=1
)


def scheletro(t):
    t = min(max(t, 0), len(X) - 1)
    a = int(min(t, len(X) - 2))
    return X[a] * (1 - t + a) + X[a + 1] * (t - a)


def leggi(c, k):
    I = cv2.imread(str(DATI / f"images/{c}/{k:06d}.jpg"))
    g = cv2.imread(str(DATI / f"masks/{c}/{k:06d}.png"), 0)[..., None] / 255.0
    return np.clip(I * 1.6 * g + VUOTO * (1 - g), 0, 255).astype(np.uint8)


def con_mediapipe(I, m, n, giro):
    s = LATO / n
    A = np.array([[s, 0, (n / 2 - m[0]) * s], [0, s, (n / 2 - m[1]) * s]])
    come = cv2.INTER_AREA if n > LATO else cv2.INTER_CUBIC
    T = np.rot90(cv2.warpAffine(I, A, (LATO, LATO), flags=come, borderValue=(VUOTO,) * 3), giro)
    r = M.process(np.ascontiguousarray(T[..., ::-1]))
    if not r.multi_hand_landmarks:
        return None
    q = np.array([(p.x, p.y) for p in r.multi_hand_landmarks[0].landmark]) * LATO
    if giro:
        q = np.stack([LATO - 1 - q[:, 1], q[:, 0]], 1)
    fiducia = np.full((21, 1), 0.55)  # mediapipe non ne da' una per punto
    return np.concatenate([q / s + m - n / 2, fiducia], 1)


def con_rtmpose(I, o, n):
    q, s = rete(I, bboxes=[[o[0] - n, o[1] - n, o[0] + n, o[1] + n]])
    return np.concatenate([q[0], s[0][:, None]], 1)


for c in sys.argv[1].split(",") if len(sys.argv) > 1 else CAM:
    R = np.full((N, 2, len(RITAGLI) + len(RIQUADRI) + 1, 21, 3), np.nan, np.float32)
    for k in range(N):
        J = scheletro(k + OFF[c] - OFF["front"])
        I = None
        for h in (0, 1):
            u, z = prj(C6[c], J[H[h]])
            f = C6[c][0][0, 0] / z.mean()
            m = (u.min(0) + u.max(0)) / 2
            if I is None:
                I = leggi(c, k)
            if not (-60 < m[0] < I.shape[1] + 60 and -60 < m[1] < I.shape[0] + 60):
                continue
            for i, (lato, giro) in enumerate(RITAGLI):
                q = con_mediapipe(I, m, lato * f, giro)
                if q is not None:
                    R[k, h, i] = q
            for i, lato in enumerate(RIQUADRI):
                q = R[k, h, len(RITAGLI) + i] = con_rtmpose(I, m, lato * f / 2)
            b = q[q[:, 2] > 0.3, :2]
            if len(b) > 8:  # secondo sguardo, centrato su quello che ha appena trovato
                a, b = b.min(0), b.max(0)
                R[k, h, -1] = con_rtmpose(I, (a + b) / 2, max(b - a) * 0.65)
    np.savez(PUNTI / f"mani2d_{c}.npz", R=R)
    print(c, np.isfinite(R[..., 0, 0]).sum(0).tolist(), flush=True)
print("MANI 2D FATTE")
