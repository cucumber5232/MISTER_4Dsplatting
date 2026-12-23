"""Prior da 4DAnything per i lati della persona che nessuna camera riprende.

Con poche camere tutte davanti il training non ha idea di come sia fatta la schiena e ci mette
quello che vuole. 4DAnything (Chang e altri, 2026) tira fuori una persona completa dal video di
una sola camera. Il retro pero' se lo inventa, quindi lo uso solo come suggerimento: dove una
camera vera vede la persona comandano le riprese.

4DAnything gira solo su Linux e con un ambiente suo, percio' resta un programma esterno: ci si
scambia dei file e basta, qui dentro non c'e' codice loro (vedi docs/4DANYTHING.md).

1. ``export_clips``  prepara fotogrammi, maschere e profondita' di una camera nelle cartelle che
   legge 4DAnything. La profondita' e' quella del nostro visual hull: la loro rete (VGGT-Omega)
   ha una licenza non commerciale.
2. si lancia 4DAnything (``scripts/4danything/esegui.sh``).
3. ``import_clips``  riporta le Gaussiane nel sistema del rig, le allinea alle sagome di tutte le
   camere di training e disegna le viste che mancano. ``train`` le usa come camere "deboli".
"""

from __future__ import annotations

import json
import random
import shutil
import threading
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from .camera import Camera, Rig, look_at
from .dataset import frame_name, read_meta, read_points_ply, write_points_ply
from .hull import _Grid, _load_masks
from .rasterizer import opencv_to_render_K, render, resolve_backend
from .run import SEGMENT_FRAMES, plan_segments

PRIOR_DIR = "prior"
PRIOR_FILE = "prior.json"
_P3D = np.array([-1.0, -1.0, 1.0])  # assi camera PyTorch3D (x a sinistra, y in su) <-> OpenCV
_SH_C0 = 0.28209479177387814


# ---------------------------------------------------------------------------
# 1. File per 4DAnything
# ---------------------------------------------------------------------------


def upright(cam: Camera) -> tuple[int, Camera]:
    """Di quanti quarti di giro (antiorari, come np.rot90) va girata l'immagine per avere la testa in alto."""
    best = max(range(4), key=lambda k: -_turn(cam, k).R[1][2])
    return best, _turn(cam, best)


def _turn(cam: Camera, k: int) -> Camera:
    K, R, t, w, h = cam.K.copy(), cam.R.copy(), cam.t.copy(), cam.width, cam.height
    quarter = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    for _ in range(k % 4):
        K = np.array([[K[1, 1], 0.0, K[1, 2]], [0.0, K[0, 0], w - 1 - K[0, 2]], [0.0, 0.0, 1.0]])
        R, t = quarter @ R, quarter @ t
        w, h = h, w
    return Camera(cam.name, w, h, K, np.zeros(5), R, t)


def _resized(cam: Camera, w: int, h: int) -> Camera:
    sx, sy = w / cam.width, h / cam.height
    K = cam.K.copy()
    K[0, 0] *= sx
    K[1, 1] *= sy
    K[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
    K[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
    return Camera(cam.name, w, h, K, np.zeros(5), cam.R, cam.t)


def subject_only(mask: np.ndarray) -> np.ndarray:
    """Il pezzo connesso piu' grande della maschera (uint8)."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 127).astype(np.uint8))
    if count < 2:
        return np.zeros(mask.shape, bool)
    return labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def pick_source(root: Path, rig: Rig, cams: list[str], ids: list[int]) -> str:
    """Sceglie la camera che vede la persona intera e piu' grande possibile.

    Se la camera taglia le gambe il modello se le inventa, quindi ogni bordo toccato dalla
    persona costa piu' di quanto si guadagna con le dimensioni.
    """
    probes = [ids[i] for i in np.linspace(0, len(ids) - 1, min(len(ids), 7)).round().astype(int)]
    score = {}
    for cam in cams:
        c, values = rig.cameras[cam], []
        for fid in probes:
            m = subject_only(_load_masks(root, [cam], fid)[cam])
            if not m.any():
                values.append(-10.0)
                continue
            edges = [m[0].mean(), m[-1].mean(), m[:, 0].mean(), m[:, -1].mean()]
            values.append(float(np.sqrt(m.mean())) - sum(e > 0.005 for e in edges))
        # dall'alto il corpo si vede schiacciato, meglio una camera in piano
        score[cam] = float(np.mean(values)) - 0.5 * abs(float(c.forward[2]))
    return max(score, key=score.get)


def hull_depth(grid: _Grid, occupied: np.ndarray, cam: Camera, mask: np.ndarray) -> np.ndarray:
    """Profondita' (metri) del primo voxel dell'hull per ogni pixel della maschera, NaN fuori."""
    out = np.full(mask.shape, np.nan, np.float32)
    points = grid.centers(occupied)
    if not len(points) or not mask.any():
        return out
    uv, z = cam.project(points)
    front = z > 0.05
    uv, z = uv[front], z[front]
    size = max(1.0, 1.5 * cam.K[0, 0] * grid.voxel / float(np.median(z)))  # pixel coperti da un voxel
    w, h = int(np.ceil(cam.width / size)), int(np.ceil(cam.height / size))
    u, v = ((uv + 0.5) / size).astype(np.int64).T
    ok = (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (u < w) & (v < h)
    near = np.full(w * h, np.inf)
    np.minimum.at(near, v[ok] * w + u[ok], z[ok])
    near = near.reshape(h, w)
    if not np.isfinite(near).any():
        return out
    nearest = ndimage.distance_transform_edt(~np.isfinite(near), return_distances=False, return_indices=True)
    near = near[tuple(nearest)].astype(np.float32)
    ys, xs = np.nonzero(mask)
    out[ys, xs] = near[np.minimum(((ys + 0.5) / size).astype(int), h - 1),
                       np.minimum(((xs + 0.5) / size).astype(int), w - 1)]
    return out


def clip_frames(num_frames: int, segment_frames: int, overlap: int, at_most: int) -> list[list[int]]:
    """Una clip per ogni spezzone di training, al massimo ``at_most`` frame. Primo e ultimo ci sono sempre."""
    clips = []
    for first, last in plan_segments(num_frames, segment_frames):
        lo, hi = max(first - overlap, 0), min(last + overlap, num_frames)
        n = min(hi - lo, at_most)
        clips.append(sorted(set(np.linspace(lo, hi - 1, n).round().astype(int).tolist())))
    return clips


def export_clips(data_dir: str | Path, camera: str = "auto", exclude: list[str] | None = None,
                 max_frames: int = 32, segment_frames: int = SEGMENT_FRAMES, overlap: int = 2,
                 long_side: int = 854, voxel: float = 0.015, min_views: int = 2, body_radius: float = 0.25, sure_angle: float = 25.0,
                 log=print) -> Path:
    """Scrive ``<data>/prior/clips/<n>/precompute``, cioe' quello che si aspetta infer.py di 4DAnything."""
    root = Path(data_dir)
    meta = read_meta(root)
    rig = Rig.load(root / "calibration.json")
    cams = [c for c in meta["cameras"] if c not in (exclude or [])]
    ids = meta["frame_ids"]
    if not (root / "masks" / cams[0]).is_dir():
        raise FileNotFoundError(f"no masks in {root / 'masks'}: the prior needs the silhouettes of the subject")
    if "bbox_min" not in meta:
        raise RuntimeError(f"run 'mister4d init {root}' first: the box of the subject is not known yet")
    if camera == "auto":
        camera = pick_source(root, rig, cams, ids)
    if camera not in cams:
        raise ValueError(f"the prior must come from a training camera, not from {camera!r} (have {cams})")

    out = root / PRIOR_DIR
    if out.exists():
        old = out.with_name("prior_precedente")  # li' dentro ci sono ore di GPU: tengo una copia
        if old.exists():
            shutil.rmtree(old)
        out.rename(old)
        log(f"[prior] the earlier prior is kept in {old}")
    turns, turned = upright(rig.cameras[camera])
    scale = min(1.0, long_side / max(turned.width, turned.height))
    w, h = (max(2, 2 * round(n * scale / 2)) for n in (turned.width, turned.height))
    cam = _resized(turned, w, h)
    grid = _Grid(rig, cams, np.array(meta["bbox_min"]), np.array(meta["bbox_max"]), voxel, sure_angle)

    clips = clip_frames(len(ids), segment_frames, overlap, max_frames)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    rays = np.stack([(xs - cam.K[0, 2]) / cam.K[0, 0], (ys - cam.K[1, 2]) / cam.K[1, 1], np.ones_like(xs)])
    done: dict[int, tuple] = {}
    for n, frames in enumerate(clips):
        folder = out / "clips" / f"{n:03d}" / "precompute"
        (folder / "frames").mkdir(parents=True)
        (folder / "masks").mkdir()
        points = []
        for i, fi in enumerate(frames):
            if fi not in done:  # le clip vicine hanno in comune i frame ai bordi
                masks = _load_masks(root, cams, ids[fi])
                image = cv2.imread(str(next((root / "images" / camera).glob(f"{frame_name(ids[fi])}.*"))))
                image = cv2.resize(np.rot90(image, turns), (w, h), interpolation=cv2.INTER_AREA)
                mask = np.rot90(subject_only(masks[camera]), turns).astype(np.uint8) * 255
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA) > 127
                if mask.sum() < 100:
                    raise RuntimeError(f"{camera}: no subject in the mask of frame {ids[fi]}")
                depth = hull_depth(grid, grid.near_body(grid.occupancy(masks, min_views), body_radius), cam, mask)
                if not np.isfinite(depth).any():
                    raise RuntimeError(f"empty visual hull at frame {ids[fi]}: check the masks")
                done[fi] = image, mask, depth
            image, mask, depth = done[fi]
            cv2.imwrite(str(folder / "frames" / f"{i:04d}.png"), image)
            cv2.imwrite(str(folder / "masks" / f"{i:04d}.png"), mask.astype(np.uint8) * 255)
            points.append((rays * depth * _P3D[:, None, None]).astype(np.float32))
        done = {f: v for f, v in done.items() if f >= frames[-1] - 2 * overlap}
        K01 = cam.K.copy()
        K01[0] /= w
        K01[1] /= h
        np.savez_compressed(folder / "pointmaps.npz", pointmaps=np.stack(points),
                            intrinsics=np.tile(K01.astype(np.float32), (len(frames), 1, 1)))
        np.savez_compressed(folder / "cameras.npz", image_size=np.array([w, h]),
                            intrinsics=np.tile(cam.K.astype(np.float32), (len(frames), 1, 1)),
                            cam_c2w=np.tile(np.linalg.inv(cam.world_to_cam()).astype(np.float32),
                                            (len(frames), 1, 1)))
        (folder / "precompute.json").write_text(json.dumps(
            {"input": f"{camera}, frames {frames[0]}-{frames[-1]}", "num_frames": len(frames),
             "size": [w, h], "pointmaps": "mister4d visual hull"}, indent=1))
        log(f"[prior] clip {n + 1}/{len(clips)}: frames {frames[0]}-{frames[-1]}, {len(frames)} pictures")
    (out / "clips.json").write_text(json.dumps(
        {"format": "mister4d-prior-clips", "version": 1, "source": camera, "cameras": cams,
         "camera": cam.to_dict(), "clips": clips}, indent=1))
    log(f"[prior] {len(clips)} clips from {camera} ({turns * 90} degrees turned, {w}x{h}) -> {out / 'clips'}")
    return out


# ---------------------------------------------------------------------------
# 2. Lettura dei risultati di 4DAnything
# ---------------------------------------------------------------------------


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def _quat_of(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return np.array([w, x, y, z])


def read_gaussians(path: str | Path) -> dict[str, np.ndarray]:
    """Legge un ``recon/object/<frame>.npz`` e applica le attivazioni (coordinate dell'oggetto)."""
    with np.load(path, allow_pickle=False) as z:
        p = json.loads(str(z["init_params"]))
        raw = {k: z[k].astype(np.float64) for k in ("_xyz", "_features_dc", "_scaling", "_rotation", "_opacity")}
    n = len(raw["_xyz"])
    aabb = np.asarray(p["aabb"], np.float64)
    bias = float(p["scaling_bias"])
    if p["scaling_activation"] == "softplus":
        size = np.logaddexp(0.0, raw["_scaling"] + np.log(np.expm1(bias)))
    else:
        size = np.exp(raw["_scaling"] + np.log(bias))
    quats = raw["_rotation"].reshape(n, 4) + np.array([1.0, 0.0, 0.0, 0.0])
    start = float(p["opacity_bias"])
    logit = raw["_opacity"].reshape(n) + np.log(start / (1.0 - start))
    return {"means": raw["_xyz"] * aabb[3:] + aabb[:3],
            "scales": np.sqrt(size ** 2 + float(p["mininum_kernel_size"]) ** 2),  # scritto proprio cosi' nel file
            "quats": quats / np.linalg.norm(quats, axis=1, keepdims=True),
            "colors": np.clip(0.5 + _SH_C0 * raw["_features_dc"].reshape(n, -1)[:, :3], 0.0, 1.0),
            "opacities": 1.0 / (1.0 + np.exp(-logit))}


def moved(g: dict, A: np.ndarray, b: np.ndarray, s: float) -> dict:
    """Sposta le Gaussiane: x -> s A x + b."""
    return {**g, "means": s * g["means"] @ A.T + b, "scales": g["scales"] * s,
            "quats": _quat_mul(_quat_of(A)[None], g["quats"])}


def object_to_world(layout: dict, cam: Camera) -> tuple[np.ndarray, np.ndarray, float]:
    """Posa di un frame di ``layout.json`` come x_mondo = s A x + b (loro usano vettori riga e PyTorch3D)."""
    from scipy.spatial.transform import Rotation

    w, x, y, z = layout["rotation_wxyz"]
    turn = Rotation.from_quat([x, y, z, w]).as_matrix().T
    A = cam.R.T @ np.diag(_P3D) @ turn
    b = cam.R.T @ (_P3D * np.asarray(layout["translation"], np.float64) - cam.t)
    return A, b, float(np.mean(layout["scale"]))


# ---------------------------------------------------------------------------
# 3. Allineamento al rig
# ---------------------------------------------------------------------------


class _Silhouettes:
    """Mappe di distanza dalle sagome delle camere di training, servono per l'allineamento."""

    def __init__(self, root: Path, rig: Rig, cams: list[str], ids: list[int], frames: list[int],
                 width: int = 320, samples: int = 400, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.cams = [_resized(rig.cameras[c], width, max(1, round(rig.cameras[c].height * width
                                                                   / rig.cameras[c].width))) for c in cams]
        self.R = [torch.tensor(c.R, dtype=torch.float32) for c in self.cams]
        self.t = [torch.tensor(c.t, dtype=torch.float32) for c in self.cams]
        self.away, self.inside = [], []  # [camera][frame]
        for name, c in zip(cams, self.cams):
            away, inside = [], []
            for fi in frames:
                m = subject_only(_load_masks(root, [name], ids[fi])[name]).astype(np.uint8) * 255
                m = cv2.resize(m, (c.width, c.height), interpolation=cv2.INTER_AREA) > 127
                away.append(ndimage.distance_transform_edt(~m) if m.any() else np.zeros(m.shape))
                ys, xs = np.nonzero(m)
                pick = rng.choice(len(xs), samples) if len(xs) else np.zeros(0, int)
                inside.append(np.stack([xs[pick], ys[pick]], -1) if len(xs) else np.full((samples, 2), np.nan))
            self.away.append(torch.tensor(np.stack(away), dtype=torch.float32))
            self.inside.append(torch.tensor(np.stack(inside), dtype=torch.float32))

    def error(self, points: torch.Tensor, reach: float = 0.15) -> torch.Tensor:
        """Distanza media (metri, massimo ``reach``) tra i punti [T, N, 3] e le sagome, nei due versi."""
        total = points.new_zeros(())
        used = 0
        for c, R, t, away, inside in zip(self.cams, self.R, self.t, self.away, self.inside):
            pc = points @ R.T + t
            z = pc[..., 2].clamp(min=0.1)
            uv = torch.stack([pc[..., 0] / z * c.K[0, 0] + c.K[0, 2], pc[..., 1] / z * c.K[1, 1] + c.K[1, 2]], -1)
            metre = z.detach().mean(dim=1) / float(c.K[0, 0])  # metri per pixel, frame per frame
            grid = torch.stack([(2 * uv[..., 0] + 1) / c.width - 1, (2 * uv[..., 1] + 1) / c.height - 1], -1)
            seen = (grid.abs() < 1).all(-1) & (pc[..., 2] > 0.1)
            present = torch.isfinite(inside[:, 0, 0])  # frame in cui la camera vede la persona
            if not bool(present.any()):
                continue
            d = F.grid_sample(away[:, None], grid[:, None], align_corners=False,
                              padding_mode="border")[:, 0, 0] * metre[:, None]
            out = (d.clamp(max=reach) * seen).sum(1) / seen.sum(1).clamp(min=1)
            gap = torch.cdist(torch.nan_to_num(inside), uv).min(dim=2).values * metre[:, None]
            both = out + gap.clamp(max=reach).mean(1)
            total = total + (both * present).sum() / present.sum()
            used += 1
        return total / max(used, 1)


def _rotation(v: torch.Tensor) -> torch.Tensor:
    zero = v.new_zeros(())
    return torch.linalg.matrix_exp(torch.stack([torch.stack([zero, -v[2], v[1]]), torch.stack([v[2], zero, -v[0]]),
                                                torch.stack([-v[1], v[0], zero])]))


def align(points: np.ndarray, target: _Silhouettes, steps: int = 300) -> tuple[np.ndarray, np.ndarray, float, dict]:
    """Trova scala, rotazione e spostamento che portano ``points`` [T, N, 3] sulle maschere.

    4DAnything guarda da una camera sola: di traverso ci prende, in profondita' molto meno. Le
    sagome delle altre camere servono a correggere quello. La similitudine e' una per clip, piu'
    un piccolo spostamento per frame. Restituisce A, b [T, 3], s e l'errore prima/dopo in metri.
    """
    p = torch.tensor(points, dtype=torch.float32)
    middle = p.mean(dim=(0, 1))
    q = p - middle
    log_s = torch.zeros((), requires_grad=True)
    turn = torch.zeros(3, requires_grad=True)
    shift = torch.zeros(3, requires_grad=True)
    each = torch.zeros(len(p), 3, requires_grad=True)
    opt = torch.optim.Adam([{"params": [shift], "lr": 0.01}, {"params": [log_s, turn], "lr": 0.005},
                            {"params": [each], "lr": 0.002}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-4)
    before = float(target.error(p))
    for step in range(steps):
        moving = each - each.mean(0) if step > steps // 3 else each * 0.0
        x = log_s.exp() * q @ _rotation(turn).T + middle + shift + moving[:, None]
        loss = target.error(x) + 0.05 * log_s ** 2 + 0.02 * (turn ** 2).sum() + 0.5 * (moving ** 2).sum(-1).mean()
        if len(p) > 2:  # il corpo non fa scatti: penalizzo i cambi di velocita'
            loss = loss + 5.0 * ((moving[2:] - 2 * moving[1:-1] + moving[:-2]) ** 2).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        s, A = float(log_s.exp()), _rotation(turn).double().numpy()
        moving = (each - each.mean(0)).double().numpy()
        b = middle.double().numpy() + shift.double().numpy() + moving - s * A @ middle.double().numpy()
        after = float(target.error(torch.tensor(s * points @ A.T + b[:, None], dtype=torch.float32)))
    if after > before:  # se e' peggiorato tengo la posa di partenza
        return np.eye(3), np.zeros((len(points), 3)), 1.0, {"before_m": before, "after_m": before}
    return A, b, s, {"before_m": before, "after_m": after}


def virtual_cameras(rig: Rig, train: list[str], lo: np.ndarray, hi: np.ndarray, every: float = 30.0,
                    clearance: float = 25.0, height: int = 720) -> dict[str, Camera]:
    """Punti di vista intorno alla persona, ad almeno ``clearance`` gradi da ogni camera di training."""
    center = (lo + hi) / 2
    real = [rig.cameras[c].center - center for c in train]
    real = [d / np.linalg.norm(d) for d in real]
    size = hi - lo
    across = float(np.linalg.norm(size[:2]))
    distance = max(float(np.median([np.linalg.norm(rig.cameras[c].center - center) for c in train])),
                   1.2 * float(size.max()))
    out = {}
    for level, tilt in (("a", 5.0), ("b", 35.0)):
        step = every if level == "a" else 2 * every
        for az in np.arange(0.0, 360.0, step):
            e, a = np.radians(tilt), np.radians(az)
            d = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
            if min(np.degrees(np.arccos(np.clip(r @ d, -1, 1))) for r in real) < clearance:
                continue
            R, t = look_at(center + distance * d, center)
            tall = size[2] * np.cos(e) + across * np.sin(e)
            near = distance - across / 2
            f = 0.92 * height * near / tall
            width = int(np.clip(2 * round(f * across / near / 0.92 / 2), height // 4, 2 * height))
            f = min(f, 0.92 * width * near / across)
            K = [[f, 0, (width - 1) / 2], [0, f, (height - 1) / 2], [0, 0, 1]]
            name = f"v{level}{int(round(az)):03d}"
            out[name] = Camera(name, width, height, K, np.zeros(5), R, t)
    return out


def _tensors(g: dict, device) -> dict[str, torch.Tensor]:
    return {k: torch.as_tensor(np.ascontiguousarray(v), dtype=torch.float32, device=device) for k, v in g.items()}


def _draw(g: dict, colors: torch.Tensor, cam: Camera, backend: str):
    dev = colors.device
    view = torch.tensor(cam.world_to_cam(), dtype=torch.float32, device=dev)[None]
    K = opencv_to_render_K(torch.tensor(cam.K, dtype=torch.float32, device=dev)[None])
    rgb, alpha, depth, _ = render(g["means"], g["quats"], g["scales"], g["opacities"], colors, view, K,
                                  cam.width, cam.height, backend=backend)
    return rgb[0], alpha[0, ..., 0], depth[0, ..., 0]


def _seen_by_the_rig(g: dict, cams: list[Camera], masks: list[np.ndarray], backend: str,
                     tolerance: float = 0.03) -> tuple[torch.Tensor, list[float]]:
    """Quali Gaussiane (0/1) sono viste da almeno una camera, e la IoU della sagoma camera per camera."""
    seen = torch.zeros_like(g["opacities"])
    scores = []
    for cam, mask in zip(cams, masks):
        _, alpha, depth = _draw(g, g["colors"], cam, backend)
        m = torch.as_tensor(mask, device=alpha.device)
        shape = alpha > 0.5
        union = float((shape | m).sum())
        scores.append(float((shape & m).sum()) / union if union else float("nan"))
        R = torch.tensor(cam.R, dtype=torch.float32, device=alpha.device)
        pc = g["means"] @ R.T + torch.tensor(cam.t, dtype=torch.float32, device=alpha.device)
        z = pc[:, 2].clamp(min=0.05)
        u = (pc[:, 0] / z * cam.K[0, 0] + cam.K[0, 2]).round().long()
        v = (pc[:, 1] / z * cam.K[1, 1] + cam.K[1, 2]).round().long()
        ok = (pc[:, 2] > 0.05) & (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
        u, v = u.clamp(0, cam.width - 1), v.clamp(0, cam.height - 1)
        seen = torch.maximum(seen, (ok & m[v, u] & (z < depth[v, u] + tolerance)).float())
    return seen, scores


@torch.no_grad()
def import_clips(data_dir: str | Path, height: int = 720, min_iou: float = 0.6, points: int = 12_000,
                 seen_weight: float = 0.15, align_steps: int = 300, check_width: int = 480,
                 device: str | None = None, backend: str = "auto", log=print) -> Path:
    """Legge i risultati di 4DAnything e prepara il prior per ``train --prior``."""
    root = Path(data_dir)
    out = root / PRIOR_DIR
    if not (out / "clips.json").exists():
        raise FileNotFoundError(f"no {out / 'clips.json'}: run 'mister4d prior export {root}' first")
    info = json.loads((out / "clips.json").read_text())
    meta, rig = read_meta(root), Rig.load(root / "calibration.json")
    ids, cams = meta["frame_ids"], info["cameras"]
    source = Camera.from_dict(info["source"], info["camera"])
    missing = [f"{n:03d}" for n in range(len(info["clips"]))
               if not (out / "clips" / f"{n:03d}" / "recon" / "meta.json").exists()]
    if missing:
        raise FileNotFoundError(f"4DAnything has not finished clips {', '.join(missing)}: run "
                                "scripts/4danything/esegui.sh (it continues from the first missing one)")
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    backend = resolve_backend(backend, dev)
    lo, hi = np.array(meta["bbox_min"]), np.array(meta["bbox_max"])
    views = virtual_cameras(rig, cams, lo, hi, height=height)
    if not views:
        raise RuntimeError("the training cameras already surround the subject: a prior has nothing to add")
    small = [_resized(rig.cameras[c], check_width, max(1, round(rig.cameras[c].height * check_width
                                                                 / rig.cameras[c].width))) for c in cams]
    shutil.rmtree(out / "views", ignore_errors=True)
    (out / PRIOR_FILE).unlink(missing_ok=True)
    for name in views:
        (out / "views" / name).mkdir(parents=True)

    rng = np.random.default_rng(0)
    clouds: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    quality: dict[int, float] = {}
    by_camera: dict[str, list[float]] = {c: [] for c in cams}
    reports, preview = [], []
    for n, frames in enumerate(info["clips"]):
        recon = out / "clips" / f"{n:03d}" / "recon"
        layout = json.loads((recon / "layout.json").read_text())["layout"]
        files = sorted((recon / "object").glob("*.npz"))
        if len(files) != len(frames) or len(layout) != len(frames):
            raise RuntimeError(f"clip {n:03d}: {len(files)} frames reconstructed out of {len(frames)}")
        poses = [object_to_world(lay, source) for lay in layout]
        solid = pick = None
        tracks, colors = [], None
        for f, (A, b, s) in zip(files, poses):
            g = read_gaussians(f)
            if solid is None:  # in una clip le Gaussiane sono sempre le stesse: le scelgo una volta sola
                solid = np.nonzero(g["opacities"] > 0.3)[0]
                if len(solid) < 100:
                    raise RuntimeError(f"clip {n:03d}: the reconstruction is empty")
                pick = rng.choice(solid, min(points, len(solid)), replace=False)
                colors = g["colors"][pick]
            tracks.append(s * g["means"][pick] @ A.T + b)
        tracks = np.stack(tracks)
        with torch.enable_grad():
            dA, db, ds, fit = align(tracks[:, :1500], _Silhouettes(root, rig, cams, ids, frames), align_steps)
        tracks = ds * tracks @ dA.T + db[:, None]

        ious = []
        for i, (fi, f, (A, b, s)) in enumerate(zip(frames, files, poses)):
            g = moved(moved(read_gaussians(f), A, b, s), dA, db[i], ds)
            faint = g["opacities"] > 0.02
            t = _tensors({k: v[faint] for k, v in g.items()}, dev)
            masks = []
            for c, cam in zip(cams, small):
                m = subject_only(_load_masks(root, [c], ids[fi])[c]).astype(np.uint8) * 255
                masks.append(cv2.resize(m, (cam.width, cam.height), interpolation=cv2.INTER_AREA) > 127)
            seen, scores = _seen_by_the_rig(t, small, masks, backend)
            for c, v in zip(cams, scores):
                by_camera[c].append(v)
            iou = float(np.nanmean(scores))
            ious.append(iou)
            if iou < min_iou or iou <= quality.get(fi, -1.0):  # frame sbagliato, oppure la clip vicina ha fatto meglio
                continue
            quality[fi] = iou
            channels = torch.cat([t["colors"], seen[:, None]], dim=1)
            row = []
            for name, cam in views.items():
                rgb, alpha, _ = _draw(t, channels, cam, backend)
                plain = (rgb / alpha.clamp(min=1e-3)[..., None]).clamp(0, 1)
                trust = 1.0 - (1.0 - seen_weight) * plain[..., 3]
                rgba = torch.cat([plain[..., [2, 1, 0]], alpha[..., None]], -1)
                stem = out / "views" / name / frame_name(ids[fi])
                rgba = (rgba * 255 + 0.5).clamp(0, 255).byte().cpu().numpy()
                cv2.imwrite(f"{stem}.png", rgba)
                cv2.imwrite(f"{stem}_w.png", (trust * 255 + 0.5).clamp(0, 255).byte().cpu().numpy())
                row.append(rgba)
            if i == len(frames) // 2:
                preview.append(row)
        for i, fi in enumerate(frames):  # punti di partenza per tutti i frame, interpolando quelli saltati
            for fj in range(fi, frames[i + 1] if i + 1 < len(frames) else fi + 1):
                part = (fj - fi) / (frames[i + 1] - fi) if i + 1 < len(frames) else 0.0
                good = min(ious[i], ious[i + 1] if part else 1.0)
                if good >= min_iou and fj not in clouds:
                    x = tracks[i] * (1 - part) + (tracks[i + 1] * part if part else 0.0)
                    clouds[fj] = x.astype(np.float32), colors
        reports.append({**fit, "frames": [frames[0], frames[-1]], "scale": ds, "iou": float(np.mean(ious)),
                        "kept": int(sum(v >= min_iou for v in ious))})
        log(f"[prior] clip {n + 1}/{len(info['clips'])}: silhouettes off by {fit['before_m'] * 100:.1f} cm, "
            f"{fit['after_m'] * 100:.1f} cm after the alignment (scale {ds:.3f}); IoU {np.mean(ious):.2f}; "
            f"{reports[-1]['kept']} of {len(frames)} frames kept")

    if not quality:
        raise RuntimeError(f"the reconstruction of 4DAnything does not match the silhouettes in any frame "
                           f"(best IoU below {min_iou}): it is not used. Try another camera with "
                           "'mister4d prior export --camera', or check the masks")
    _merge_points(root, out, clouds, len(ids), log)
    if preview:
        _write_preview(out / "prior_preview.jpg", preview)
    (out / PRIOR_FILE).write_text(json.dumps(
        {"format": "mister4d-prior", "version": 1, "source": info["source"], "cameras": cams,
         "views": {k: v.to_dict() for k, v in views.items()},
         "frames": {str(k): round(v, 4) for k, v in sorted(quality.items())},
         "iou_per_camera": {c: round(float(np.nanmean(v)), 4) for c, v in by_camera.items()},
         "clips": reports}, indent=1))
    log(f"[prior] {len(quality)} frames from {len(views)} points of view no camera covers -> {out}; "
        "look at prior_preview.jpg before training")
    return out


def _merge_points(root: Path, out: Path, clouds: dict, num_frames: int, log) -> None:
    """Punti di partenza: dal prior dove e' affidabile, dal visual hull negli altri frame."""
    xyz, rgb, when = [], [], []
    for fi, (x, c) in sorted(clouds.items()):
        xyz.append(x)
        rgb.append(c.astype(np.float32))
        when.append(np.full(len(x), fi, np.int32))
    hull = root / "init_points.ply"
    if hull.exists() and len(clouds) < num_frames:
        hx, hc, hf = read_points_ply(hull)
        rest = ~np.isin(hf, list(clouds))
        xyz.append(hx[rest]), rgb.append(hc[rest]), when.append(hf[rest])
    write_points_ply(out / "init_points.ply", np.concatenate(xyz), np.concatenate(rgb), np.concatenate(when))
    log(f"[prior] starting points: {len(clouds)} of {num_frames} frames from the prior, the others from the hull")


def _write_preview(path: Path, rows: list[list[np.ndarray]], tall: int = 200) -> None:
    lines = []
    for row in rows:
        cells = []
        for rgba in row:
            a = rgba[..., 3:] / 255.0
            img = (rgba[..., :3] * a + 60 * (1 - a)).astype(np.uint8)
            cells.append(cv2.resize(img, (max(1, round(img.shape[1] * tall / img.shape[0])), tall),
                                    interpolation=cv2.INTER_AREA))
        lines.append(np.concatenate(cells, axis=1))
    cv2.imwrite(str(path), np.concatenate(lines, axis=0))


# ---------------------------------------------------------------------------
# 4. Usato dal trainer
# ---------------------------------------------------------------------------


class PriorViews:
    """Le viste del prior, pescate a caso durante il training."""

    def __init__(self, data_dir: str | Path, train_cameras: list[str], window: tuple[int, int], frame_ids: list[int],
                 seed: int = 0, cache_gb: float = 2.0):
        self.root = Path(data_dir) / PRIOR_DIR
        path = self.root / PRIOR_FILE
        if not path.exists():
            raise FileNotFoundError(f"no {path}: run 'mister4d prior export', 4DAnything and "
                                    "'mister4d prior import' first (docs/4DANYTHING.md)")
        info = json.loads(path.read_text())
        extra = sorted(set(info["cameras"]) - set(train_cameras))
        if extra:  # senno' la camera di verifica avrebbe aiutato a fare il prior e la misura non varrebbe
            raise ValueError(f"the prior was made with {extra}, which are not training cameras now: "
                             f"repeat 'mister4d prior export' with --exclude {' '.join(extra)}")
        self.source = info["source"]
        self.cameras = {k: Camera.from_dict(k, v) for k, v in info["views"].items()}
        self.frame_ids = frame_ids
        self.frames = sorted(int(f) for f in info["frames"] if window[0] <= int(f) < window[1])
        self.trust = {int(f): float(q) for f, q in info["frames"].items()}
        self._rng = random.Random(seed + 7919)
        self._cache: OrderedDict = OrderedDict()
        self._lock = threading.Lock()
        size = sum(c.width * c.height for c in self.cameras.values()) / max(len(self.cameras), 1) * 5
        self._capacity = max(8, int(cache_gb * 1e9 / size))

    def __len__(self) -> int:
        return len(self.frames)

    def sample(self) -> tuple[int, str]:
        return self._rng.choice(self.frames), self._rng.choice(list(self.cameras))

    def load(self, frame: int, view: str) -> tuple[np.ndarray, np.ndarray]:
        """RGBA e fiducia di una vista, uint8."""
        key = (frame, view)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        stem = self.root / "views" / view / frame_name(self.frame_ids[frame])
        rgba = cv2.imread(f"{stem}.png", cv2.IMREAD_UNCHANGED)
        trust = cv2.imread(f"{stem}_w.png", cv2.IMREAD_GRAYSCALE)
        if rgba is None or trust is None:
            raise FileNotFoundError(f"missing picture of the prior: {stem}.png")
        item = cv2.cvtColor(rgba, cv2.COLOR_BGRA2RGBA), trust
        with self._lock:
            self._cache[key] = item
            if len(self._cache) > self._capacity:
                self._cache.popitem(last=False)
        return item

    def tensors(self, frame: int, view: str, device):
        """rgb, alpha, fiducia [1, H, W, .], matrice di vista e intrinseci di una vista."""
        rgba, trust = self.load(frame, view)
        rgba = torch.from_numpy(rgba).to(device).float()[None] / 255.0
        trust = torch.from_numpy(trust).to(device).float()[None, ..., None] / 255.0
        cam = self.cameras[view]
        return (rgba[..., :3], rgba[..., 3:], trust * self.trust[frame],
                torch.tensor(cam.world_to_cam(), dtype=torch.float32, device=device)[None],
                torch.tensor(cam.K, dtype=torch.float32, device=device)[None])
