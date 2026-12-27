"""Tutta l'animazione in un solo zip: un .ply standard per fotogramma, piu' il video con la voce.
uso: ply_zip.py <ripresa> <uscita.zip> [video]"""

import sys

USCITA = sys.argv[2]
VIDEO = sys.argv[3] if len(sys.argv) > 3 else ""
sys.argv = sys.argv[:2]
import zipfile
from pathlib import Path

_p = Path(__file__).with_name("ply.py").read_text(encoding="utf-8").split('if __name__ == "__main__":')[0]
exec(_p)
r = CorpoRun(Z, device="cuda:0" if torch.cuda.is_available() else "cpu")
e = r.extra
T = e["tinta"]["front"].numpy()
a = np.radians(e["az"])
f = np.array([np.cos(a), np.sin(a), 0])
u = np.array([0, 0, 1.0])
A = np.stack([np.cross(u, f), -u, -f])
da, a_ = e["usa"]
t = Path(USCITA).with_suffix(".tmp.ply")
with zipfile.ZipFile(USCITA + ".parte", "w", zipfile.ZIP_DEFLATED, allowZip64=True, compresslevel=1) as z:
    if VIDEO:
        z.write(VIDEO, "anteprima_con_audio.mp4", zipfile.ZIP_STORED)
    z.writestr(
        "LEGGIMI.txt",
        f"Animazione 4D: {a_ - da + 1} fotogrammi a 25 al secondo, uno per file (persona_0000.ply e seguenti).\r\nPLY standard per Gaussian Splatting: si aprono in SuperSplat, Unreal, Unity, Blender con i rispettivi plugin.\r\nUnita' in metri, asse Y verso il basso, viso rivolto verso chi guarda.\r\nL'audio e' nel video di anteprima: ogni giro dura quanto l'animazione.\r\n",
    )
    for k in range(da, a_ + 1):
        n = salva(t, r.stato(float(k)), T, A)
        z.write(t, f"ply/persona_{k - da:04d}.ply")
        print(k, n, flush=True) if k % 25 == 0 else None
t.unlink()
Path(USCITA + ".parte").replace(USCITA)
print("ZIP FATTO", round(Path(USCITA).stat().st_size / 1e9, 2), "GB")
