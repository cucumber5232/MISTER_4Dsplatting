"""Porta dentro i video: fotogrammi allineati con l'audio, stanza vuota e taratura delle camere.
uso: importa.py <ripresa> [ripresa da cui copiare stanza vuota e taratura]

La ripresa contiene clip (un video per camera), empty e taratura. In taratura.json, se il pannello non e' il solito, si scrivono
squares_x, squares_y, square, marker, dictionary e volendo terra = fotogramma in cui il pannello e' per terra (altrimenti lo trovo da solo).
"""

import shutil
from comune import *
from tara import rileva, risolvi, salva
from mister4d.ingest import ingest_clip

NOMI = {"front", "dx", "sx", "phone", "insta"}
VIDEO = {".mp4", ".mov", ".mkv", ".avi"}


def video(d):
    return sorted(p for p in d.iterdir() if p.suffix.lower() in VIDEO) if d.is_dir() else []


def controlla(v, dove):
    n = {p.stem for p in v}
    if n != NOMI:
        sys.exit(
            f"In {dove} servono 5 video chiamati {', '.join(sorted(NOMI))}: ho trovato {', '.join(sorted(n)) or 'niente'}"
        )


def spostata(a, b):
    """Di quanti pixel si e' spostata una camera fra due riprese, guardando lo sfondo. None se non si capisce."""
    a, b = [cv2.imread(str(x), 0) for x in (a, b)]
    if a.shape != b.shape:
        return 9999.0
    D = cv2.SIFT_create(6000)
    (ka, da), (kb, db) = D.detectAndCompute(a, None), D.detectAndCompute(b, None)
    if da is None or db is None:
        return None
    m = [x for x, y in cv2.BFMatcher().knnMatch(da, db, k=2) if x.distance < 0.7 * y.distance]
    if len(m) < 40:
        return None
    p, q = np.float32([ka[x.queryIdx].pt for x in m]), np.float32([kb[x.trainIdx].pt for x in m])
    H, ok = cv2.findHomography(p, q, cv2.RANSAC, 3.0)
    if H is None or ok.sum() < 30:
        return None
    return float(np.median(np.linalg.norm(p - q, axis=1)[ok[:, 0] > 0]))


def ferme(come):
    """La taratura di un'altra ripresa vale solo se nessuna camera si e' mossa."""
    M = {
        c: spostata(come / f"work/empty/frames/{c}/000000.jpg", WORK / f"take01/frames/{c}/000000.jpg")
        for c in sorted(NOMI)
    }
    print(
        "spostamento delle camere in pixel:",
        {c: v if v is None else round(v, 1) for c, v in M.items()},
        flush=True,
    )
    via = [c for c, v in M.items() if v is not None and v > 6]
    if via:
        sys.exit(
            f"Si sono mosse le camere {', '.join(via)}: serve una taratura nuova (cartelle taratura ed empty)"
        )
    if any(v is None for v in M.values()):
        print("ATTENZIONE: per alcune camere non riesco a controllare se si sono mosse")


def ultima():
    """L'ultima ripresa gia' tarata, quando nella cartella ci sono solo i video della persona."""
    t = [
        p
        for d in {RIP.parent, QUI.parents[1] / "MISTER_4Dsplatting/sessions"}
        for p in d.glob("*/work/calibration.json")
        if p.parents[1] != RIP and (p.parent / "empty/ingest.json").exists() and set(leggi_cal(p)) == NOMI
    ]
    return max(t, key=lambda p: p.stat().st_mtime).parents[1] if t else None


if __name__ == "__main__":
    come = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    clip = RIP / "clip" if (RIP / "clip").is_dir() else RIP
    WORK.mkdir(parents=True, exist_ok=True)
    if not (WORK / "take01/ingest.json").exists():
        v = video(clip)
        controlla(v, clip)
        ingest_clip(v, WORK / "take01", sync="audio")
    if not come and not all(
        video(RIP / x) or (WORK / y).exists()
        for x, y in (("empty", "empty/ingest.json"), ("taratura", "calibration.json"))
    ):
        come = ultima()
    if come and not (WORK / "calibration.json").exists() and not video(RIP / "taratura"):
        print("uso la taratura di", come.name, flush=True)
        ferme(come)
    if not (WORK / "empty/ingest.json").exists():
        v = video(RIP / "empty")
        if v:
            controlla(v, RIP / "empty")
            ingest_clip(v, WORK / "empty")
        elif come:
            shutil.copytree(come / "work/empty", WORK / "empty", dirs_exist_ok=True)
            print("stanza vuota presa da", come.name)
        else:
            sys.exit("Mancano i video della stanza vuota (cartella empty).")
    if not (WORK / "calibration.json").exists():
        v = video(RIP / "taratura")
        if v:
            controlla(v, RIP / "taratura")
            T = WORK / "taratura"
            T.mkdir(exist_ok=True)
            if not (T / "pannello.npz").exists():
                ingest_clip(v, T, sync="audio", at_most=1800, checksums=False)
                rileva(T / "frames", T / "pannello.npz")
                shutil.rmtree(T / "frames")
            salva(risolvi(T / "pannello.npz"), T / "pannello.npz", WORK / "calibration.json")
        elif come:
            shutil.copy(come / "work/calibration.json", WORK)
            print("taratura presa da", come.name)
        else:
            sys.exit("Mancano i video della taratura (cartella taratura).")
    print("IMPORTATO")
