"""Punti delle mani (21 per mano) nelle tre camere davanti e nelle due dietro, cercati attorno ai polsi dello scheletro.
uso: mani2d.py <ripresa> [camere]"""

import mediapipe as mp
from comune import *

D = DATI
C6 = matrici(D / "calibration.json")
z = np.load(PUNTI / "scheletro3d.npz")
X = z["X"]
H = {0: list(range(91, 112)), 1: list(range(112, 133))}  # 0 sinistra, 1 destra
M = mp.solutions.hands.Hands(
    static_image_mode=True, max_num_hands=1, min_detection_confidence=0.25, model_complexity=1
)
U = {}
for c in sys.argv[1].split(",") if len(sys.argv) > 1 else CAM:
    R = np.full((N, 2, 21, 3), np.nan, np.float32)
    P = np.zeros((N, 2), np.float32)
    for k in range(N):
        j = di_front(c, k)
        I = None
        for h in (0, 1):
            Q = X[j][H[h]]
            u, zz = prj(C6[c], Q)
            f = C6[c][0][0, 0] / zz.mean()
            m = u.mean(0)
            n = int(0.30 * f)
            a, b = (m - n / 2).astype(int)
            if a + n < 40 or b + n < 40 or a > 2016 or b > 2120:
                continue
            if I is None:
                I = cv2.imread(str(D / f"images/{c}/{k:06d}.jpg"))
                g = cv2.imread(str(D / f"masks/{c}/{k:06d}.png"), 0)[..., None] / 255.0
                I = np.clip(I * 1.5 * g + 150 * (1 - g), 0, 255).astype(np.uint8)
                I = cv2.copyMakeBorder(I, 400, 400, 400, 400, cv2.BORDER_CONSTANT, value=(150, 150, 150))
            J = I[max(b + 400, 0) : b + 400 + n, max(a + 400, 0) : a + 400 + n]
            if J.shape[:2] != (n, n):
                continue  # mano quasi tutta fuori dall'inquadratura
            J = cv2.resize(J, (512, 512), interpolation=3)
            r = M.process(J[..., ::-1])
            if r.multi_hand_landmarks:
                q = np.array([(p.x, p.y, p.z) for p in r.multi_hand_landmarks[0].landmark])
                R[k, h] = q * n + [a, b, 0]
                P[k, h] = r.multi_handedness[0].classification[0].score
    np.savez(PUNTI / f"mani2d_{c}.npz", R=R, P=P)
    print(c, np.isfinite(R[:, :, 0, 0]).sum(0), flush=True)
print("MANI 2D FATTE")
