"""Pezzi comuni. La cartella della ripresa si passa come primo argomento a ogni passo: niente valori legati a un video in particolare.

<ripresa>/work/take01/frames/<camera>/000000.jpg   fotogrammi interi
<ripresa>/work/calibration.json                    calibrazione
<ripresa>/persona/                                 tutto quello che si produce qui
"""

import json, os, sys
from pathlib import Path
import cv2, numpy as np

QUI = Path(__file__).resolve().parent
if "MISTER_RIPRESA" not in os.environ and len(sys.argv) > 1:
    os.environ["MISTER_RIPRESA"] = str(Path(sys.argv.pop(1)).resolve())  # i processi figli la ritrovano qui
RIP = Path(os.environ.get("MISTER_RIPRESA", "."))
WORK, O = RIP / "work", RIP / "persona"
BASE, PIENO, DATI, PUNTI = O / "base/data", O / "pieno", O / "data", O / "punti"
DAVANTI, DIETRO = ["front", "dx", "sx"], ["insta", "phone"]


def leggi_cal(p):
    return json.loads(Path(p).read_text())["cameras"]


def matrici(p):
    return {k: (np.array(v["K"]), np.array(v["R"]), np.array(v["t"])) for k, v in leggi_cal(p).items()}


def _tempi():
    p = PUNTI / "tempi.json"
    return json.loads(p.read_text()) if p.exists() else None


CAM = sorted(leggi_cal(WORK / "calibration.json")) if (WORK / "calibration.json").exists() else []
N = min((len(list((WORK / "take01/frames" / c).glob("*.jpg"))) for c in CAM), default=0)
OFF = _tempi() or {c: 0.0 for c in CAM}


def istante(k):
    return k + OFF["front"]  # il fotogramma k segue l'orologio di front


def fotogramma(c, k):
    return int(np.clip(round(istante(k) - OFF[c]), 0, N - 1))


def di_front(c, k):
    return int(np.clip(round(k + OFF[c] - OFF["front"]), 0, N - 1))


def prj(P, X):
    K, R, t = P
    Y = X @ R.T + t
    return np.stack(
        [K[0, 0] * Y[..., 0] / Y[..., 2] + K[0, 2], K[1, 1] * Y[..., 1] / Y[..., 2] + K[1, 2]], -1
    ), Y[..., 2]


def togli(g):
    """Toglie il verde riflesso dal telo."""
    b, v, r = [x.astype(np.float32) for x in cv2.split(g)]
    e = np.maximum(v - np.maximum(r, b), 0)
    return (
        cv2.merge([np.clip(b + 0.15 * e, 0, 255), v - 0.75 * e, np.clip(r + 0.25 * e, 0, 255)])
        .round()
        .astype(np.uint8)
    )


def scrivi(p, g, *a):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.stem + ".tmp" + p.suffix)
    assert cv2.imwrite(str(t), g, list(a))
    t.replace(p)
