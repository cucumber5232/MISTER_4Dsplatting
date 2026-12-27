"""Video di presentazione: fondo da studio chiaro, ombra a terra, luce corretta, movimento lento.
uso: presenta.py <ripresa> [prova]"""

import math, subprocess
from comune import *
import torch
from corpo import CorpoRun
from mister4d.rasterizer import render, opencv_to_render_K

run = CorpoRun(O / "corpo/finito.pt", device="cuda:0" if torch.cuda.is_available() else "cpu")
PROVA = len(sys.argv) > 1
USCITA = O / "video.mp4"
AZ0, CEN, (DA, A_) = run.extra["az"] + 6, np.array(run.extra["centro"]), run.extra["usa"]
dev = run.device
TINTA = (
    run.extra["tinta"]["front"].numpy() if "tinta" in run.extra else np.diag(run.camera_colors(0)["front"])
)
W, H, FPS, N = 1920, 1080, json.loads((BASE / "meta.json").read_text()).get("fps", 25), A_ - DA + 1
liscia = lambda x: x * x * x * (x * (6 * x - 15) + 10)


def occhio(s):
    """s = secondi. Prima parte: figura intera, un giro lento. Seconda: mezzo busto, da un lato all'altro."""
    if s < N / FPS:
        u = s / (N / FPS)
        return AZ0 + 360 * liscia(u), 4.3, 1.25, 0.92, 27, DA + s * FPS
    s -= N / FPS
    u = s / (N / FPS)
    return AZ0 + 48 * math.sin(2 * math.pi * u), 2.6, 1.5, 1.38, 24, DA + s * FPS


def camera(az, r, h, mira, fov):
    a = math.radians(az)
    c = CEN
    o = np.array([c[0] + r * math.cos(a), c[1] + r * math.sin(a), h])
    z = np.array([*c, mira]) - o
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    f = H / 2 / math.tan(math.radians(fov) / 2)
    V = np.eye(4)
    V[:3, :3] = R
    V[:3, 3] = -R @ o
    return V, np.array([[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1.0]])


yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)


def fondo(V, K):
    """Fondale chiaro continuo: pavimento e parete si fondono, con la luce al centro."""
    r = np.hypot((xx - W / 2) / W, (yy - H * 0.45) / H * 0.8)
    g = 226 - 62 * np.clip(r / 0.75, 0, 1) ** 1.6
    return np.dstack([g * 1.0, g * 0.995, g * 0.985])


def terra(V, K, X, a):
    """Ombra morbida: i punti vicini al pavimento proiettati a terra."""
    P = X.copy()
    q = np.clip(1 - P[:, 2] / 0.9, 0, 1) * a
    P[:, 2] = 0
    Y = P @ V[:3, :3].T + V[:3, 3]
    k = Y[:, 2] > 0.2
    u = (K[0, 0] * Y[k, 0] / Y[k, 2] + K[0, 2]) / 4
    v = (K[1, 1] * Y[k, 1] / Y[k, 2] + K[1, 2]) / 4
    m = np.zeros((H // 4, W // 4), np.float32)
    i = (u >= 0) & (u < W // 4 - 1) & (v >= 0) & (v < H // 4 - 1)
    np.add.at(m, (v[i].astype(int), u[i].astype(int)), q[k][i])
    s1 = cv2.GaussianBlur(m, (0, 0), 3)
    s2 = cv2.GaussianBlur(m, (0, 0), 16)
    s = 0.5 * np.clip(
        s1 / max(np.percentile(s1[s1 > 0], 97), 1e-6) if (s1 > 0).any() else s1, 0, 1
    ) + 0.22 * np.clip(s2 / max(s2.max(), 1e-6), 0, 1)
    return cv2.resize(s, (W, H), interpolation=cv2.INTER_CUBIC)[..., None]


def sviluppa(c):
    """Come in post-produzione: esposizione su, ombre aperte, bianco neutro, rossi della pelle sotto controllo."""
    x = np.clip(c, 0, 1) ** 2.2
    x = x * np.array([0.95, 0.965, 1.08]) * 1.95
    l = x @ np.array([0.2126, 0.7152, 0.0722])
    r = x[..., 0] / np.maximum(x[..., 1], 1e-3)
    m = np.clip((r - 2.0) / 1.2, 0, 1)[..., None] * np.clip(l / 0.05, 0, 1)[..., None]
    x = x * (1 - 0.45 * m) + l[..., None] * np.array([1.45, 0.92, 0.62]) * 0.45 * m
    x = x * (1 + x / 3.2) / (1 + x * 0.78)
    x = np.clip(x, 0, 1) ** (1 / 2.2)
    x = x + 0.022 * np.sin(2 * np.pi * (x - 0.5))
    y = x.mean(-1, keepdims=True)
    return np.clip(y + (x - y) * 1.03, 0, 1)


def quadro(s):
    az, r, h, mira, fov, f = occhio(s)
    f = min(max(f, 0), run.num_frames - 1)
    V, K = camera(az, r, h, mira, fov)
    T = lambda A: torch.tensor(A, dtype=torch.float32, device=dev)[None]
    S = run.stato(f)
    with torch.no_grad():
        rgb, al, *_ = render(
            S["means"],
            S["quats"],
            S["scales"],
            S["opacities"],
            S["colors"],
            T(V),
            opencv_to_render_K(T(K)),
            W,
            H,
        )
    a = al[0].cpu().numpy()
    c = np.clip(
        rgb[0].cpu().numpy() / np.maximum(a, 1e-3) @ TINTA[:3] + (TINTA[3] if len(TINTA) > 3 else 0), 0, None
    )
    k = a
    o = S["opacities"]
    i = o > 0.3
    X = S["means"][i].cpu().numpy()
    b = fondo(V, K) * (1 - terra(V, K, X, o[i].detach().cpu().numpy()))
    d = sviluppa(c) * 255
    z = cv2.erode((k[..., 0] > 0.97).astype(np.float32), np.ones((5, 5)))[..., None]
    e = d - cv2.GaussianBlur(d, (0, 0), 1.3)
    d = d + 0.55 * np.clip(e, -14, 14) * z
    img = d * k + b * (1 - k)
    return np.clip(img, 0, 255).round().astype(np.uint8)


if PROVA:
    [
        cv2.imwrite(str(O / f"prova_{i}.jpg"), quadro(s)[..., ::-1])
        for i, s in enumerate((0.5, 6.0, 8.2, 16.5))
    ]
else:
    ff = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-preset",
            "slow",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(USCITA),
        ],
        stdin=subprocess.PIPE,
    )
    for j in range(2 * N):
        ff.stdin.write(quadro(j / FPS).tobytes())
    ff.stdin.close()
    ff.wait()
    (O / "video.json").write_text(json.dumps(dict(da=DA, fotogrammi=N, giri=2, fps=FPS)))
    print("VIDEO FATTO", 2 * N)
