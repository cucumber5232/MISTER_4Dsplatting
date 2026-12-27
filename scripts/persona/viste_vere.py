"""Dal primo corpo: la persona a figura intera vista accanto alle camere laterali, che da sole la tagliano.
Decide anche quali fotogrammi generare. uso: viste_vere.py <ripresa> [pezzi]"""

import torch
from viste import *
from corpo import CorpoRun
from mister4d.rasterizer import render, opencv_to_render_K

dev = "cuda:0"
pezzi = int(sys.argv[1]) if len(sys.argv) > 1 else 2
run = CorpoRun(O / "corpo1/finito.pt", device=dev)
k0, (da, a) = run.extra["k0"], run.extra["usa"]
passo = max(1, int(np.ceil((a - da + 1) / (pezzi * PEZZO))))
F = [k for k in range(k0 % passo, N, passo) if da <= k <= a or k == k0]
if len(F) < PEZZO:
    F = sorted(set(range(max(0, k0 - PEZZO), min(N, k0 + PEZZO)))) if N > PEZZO else list(range(N))
P = [F[i : i + PEZZO] for i in range(0, len(F), PEZZO)]
if len(P) > 1 and len(P[-1]) < 12:
    P[-2] = P[-2] + P.pop()  # un avanzo di pochi fotogrammi non vale un pezzo
if len(P[-1]) > PEZZO:
    P[-1] = P[-1][:PEZZO]
if len(P[-1]) < PEZZO:
    P[-1] = F[-PEZZO:] if len(F) >= PEZZO else (F + F[::-1] * 60)[:PEZZO]
F = sorted({k for q in P for k in q})
assert k0 in F
dove = {}
for i, q in enumerate(P):
    for j, k in enumerate(q):
        dove.setdefault(k, (i, j))
VIS.mkdir(parents=True, exist_ok=True)
(VIS / "piano.json").write_text(json.dumps(dict(fotogrammi=F, pezzi=P, dove=dove, passo=passo)))
print(
    "fotogrammi",
    len(F),
    "uno ogni",
    passo,
    "in",
    len(P),
    "pezzi, camere a gradi",
    {c: round(v) for c, v in AZC.items()},
    "centro",
    CENTRO,
    flush=True,
)
T = run.extra["tinta"]["front"].numpy()
for c, az, cam in [(c, az, anello(az)) for c, az in LATI] + [
    (c + "_tinta", None, (*VERE[c], *MISURE[c])) for c in VERI
]:  # delle camere vere serve solo la tinta pulita
    K, R, t, w, h = cam
    V = np.eye(4)
    V[:3, :3] = R
    V[:3, 3] = t
    q = lambda A: torch.tensor(A, dtype=torch.float32, device=dev)[None]
    for k in F:
        S = run.stato(float(k))
        with torch.no_grad():
            rgb, al, *_ = render(
                S["means"],
                S["quats"],
                S["scales"],
                S["opacities"],
                S["colors"],
                q(V),
                opencv_to_render_K(q(K)),
                w,
                h,
            )
        a_ = al[0].cpu().numpy()
        m = np.clip((a_ - 0.35) / 0.45, 0, 1)
        m = m * m * (3 - 2 * m)
        x = (
            np.clip(rgb[0].cpu().numpy() / np.maximum(a_, 1e-3) @ T[:3] + (T[3] if len(T) > 3 else 0), 0, 1)
            * 255
        )
        scrivi(
            VIS / f"vere/{c}/{k:06d}.png",
            np.dstack([np.where(m > 0, x[..., ::-1], 255), m * 255]).clip(0, 255).round().astype(np.uint8),
        )
    print(c, "fatta", flush=True)
print("VISTE VERE FATTE")
