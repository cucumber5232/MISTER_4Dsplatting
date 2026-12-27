"""Punti del corpo, delle mani e del viso (133, COCO-WholeBody) in ogni fotogramma di ogni camera.
uso: scheletro2d.py <ripresa> [rifatte]   con "rifatte" rifa' solo le camere a cui e' cambiata la maschera"""

from comune import *
from rtmlib import RTMPose, Wholebody

dati, uscita = BASE, PUNTI / "scheletro2d.npz"
PUNTI.mkdir(parents=True, exist_ok=True)
m = Wholebody.MODE["performance"]
rete = RTMPose(m["pose"], model_input_size=m["pose_input_size"], backend="onnxruntime", device="cpu")
tutto = {}
SOLO = json.loads((PUNTI / "maschere_rifatte.json").read_text()) if len(sys.argv) > 1 else CAM
if len(sys.argv) > 1:
    tutto = dict(np.load(uscita))
if not SOLO:
    print("niente da rifare")
    sys.exit(0)
for cam in SOLO:
    punti = []
    for f in sorted((dati / "images" / cam).iterdir()):
        img = cv2.imread(str(f))
        ys, xs = np.nonzero(cv2.imread(str(dati / "masks" / cam / (f.stem + ".png")), 0) > 127)
        if len(ys) < 500:
            punti.append(np.zeros((133, 3)))
            continue  # persona non vista
        box = [xs.min() - 15, ys.min() - 15, xs.max() + 15, ys.max() + 15]
        k, s = rete(img, bboxes=[box])
        punti.append(np.concatenate([k[0], s[0][:, None]], 1))
    tutto[cam] = np.array(punti, np.float32)
    print(cam, tutto[cam].shape, "fiducia corpo", tutto[cam][:, :17, 2].mean(0).round(1), flush=True)
np.savez(uscita, **tutto)
print("SCHELETRO FATTO")
