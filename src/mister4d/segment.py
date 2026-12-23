"""Maschere della persona con SAM 2.1.

Le maschere di ``masks.py`` prendono tutto quello che e' cambiato rispetto al set vuoto: la porta,
una luce, chi sta dietro le camere. SAM 2.1 (Meta, Apache-2.0) invece segue solo la persona, a
partire da qualche punto. I punti li trovo con le camere calibrate: la persona e' l'unica cosa
cambiata nello stesso posto per tutte.

Facoltativo: serve ``pip install transformers`` e la prima volta scarica i pesi.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

from .camera import Rig
from .dataset import frame_name, read_meta
from .masks import foreground_mask
from .prior import upright


def find_subject(rig: Rig, changed: dict[str, np.ndarray], cell: float = 0.05) -> np.ndarray:
    """Il punto nello spazio che sta piu' in mezzo alle zone cambiate, in tutte le camere che lo vedono."""
    vol = rig.volume or {"center": [0, 0, 1.0], "size": [3, 3, 2.0]}
    center, size = np.array(vol["center"], float), np.array(vol["size"], float)
    axes = [np.arange(center[i] - size[i] / 2 + cell / 2, center[i] + size[i] / 2, cell) for i in range(3)]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    seen, total = np.zeros(len(points)), np.zeros(len(points))
    for cam, mask in changed.items():
        c = rig.cameras[cam]
        # chiudo i buchi piccoli (un cavo o un palo davanti al corpo)
        m = cv2.morphologyEx((mask > 127).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        depth_in = ndimage.distance_transform_edt(m)
        uv, z = c.project(points)
        u, v = np.round(uv).astype(np.int64).T
        ok = (z > 0.1) & (u >= 0) & (v >= 0) & (u < c.width) & (v < c.height)
        seen += ok
        metres = depth_in[v[ok], u[ok]] * z[ok] / c.K[0, 0]
        total[ok] += np.minimum(metres / 0.12, 1.0)  # 12 cm dentro la maschera = busto
    need = max(2, int(seen.max()) - 1)
    score = np.where(seen >= need, total / np.maximum(seen, 1), 0.0)
    if score.max() < 0.5:
        raise RuntimeError("the subject was not found by itself: show it with --point CAM=X,Y for every camera")
    best = score >= score.max() - 0.05
    middle = np.median(points[best], axis=0)
    return points[best][np.argmin(np.linalg.norm(points[best] - middle, axis=1))]


def clicks(rig: Rig, cam: str, where: np.ndarray, changed: np.ndarray) -> list[tuple[float, float]]:
    """Punti da dare a SAM 2 in una camera: scendo lungo il corpo, dalla testa ai piedi.

    Con i punti solo sul busto SAM 2 prendeva la maglia e lasciava fuori i pantaloni (TERRA) o
    teneva solo i capelli (BACK), quindi ne serve almeno uno per ogni pezzo della persona.
    """
    c = rig.cameras[cam]
    m = cv2.morphologyEx((changed > 127).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    inside = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    out = []
    for z in [where[2]] + [z for z in np.arange(where[2] - 1.25, where[2] + 0.3, 0.25) if abs(z - where[2]) > 0.12]:
        uv, depth = c.project(np.array([[where[0], where[1], z]]))
        u, v = uv[0]
        if depth[0] < 0.1 or not (0 <= u < c.width - 1 and 0 <= v < c.height - 1):
            continue
        pixel = c.K[0, 0] / depth[0]  # quanti pixel fa un metro a questa distanza
        if z != where[2] and inside[int(round(v)), int(round(u))] < 0.03 * pixel:
            # il punto e' caduto tra le gambe o sul bordo: mi sposto dove la maschera e' piu' piena
            r = max(2, int(0.18 * pixel))
            x0, y0 = max(int(u) - r, 0), max(int(v) - r, 0)
            near = inside[y0:int(v) + r + 1, x0:int(u) + r + 1]
            dy, dx = np.unravel_index(np.argmax(near), near.shape)
            if near[dy, dx] < 0.03 * pixel:  # niente di abbastanza largo qui
                continue
            u, v = x0 + dx, y0 + dy
        out.append((float(u), float(v)))
    # un punto sui capelli: salgo finche' resto sulla persona e mi fermo poco sotto la cima
    top = None
    for z in np.arange(where[2] + 0.2, where[2] + 0.7, 0.02):
        uv, depth = c.project(np.array([[where[0], where[1], z]]))
        u, v = np.round(uv[0]).astype(int)
        if depth[0] < 0.1 or not (0 <= u < c.width and 0 <= v < c.height) or not m[v, u]:
            break
        top = z
    if top is not None:
        uv, _ = c.project(np.array([[where[0], where[1], top - 0.05]]))
        out.append((float(uv[0, 0]), float(uv[0, 1])))
    return out


def turned_points(points: list[tuple[float, float]], turns: int, width: int, height: int) -> list[tuple[float, float]]:
    """Dove finiscono i pixel dopo ``np.rot90(immagine, turns)``."""
    for _ in range(turns % 4):
        points = [(v, width - 1 - u) for u, v in points]
        width, height = height, width
    return points


def follow(frames: list[np.ndarray], points: list[tuple[float, float]], start: int, model, processor,
           device: str) -> list[np.ndarray]:
    """Maschere uint8 di quello che sta sotto ``points`` (nel frame ``start``) per tutti i frame RGB."""
    import torch

    kind = torch.bfloat16 if device == "cuda" else torch.float32
    session = processor.init_video_session(video=frames, inference_device=device, dtype=kind,
                                           inference_state_device="cpu", video_storage_device="cpu")
    processor.add_inputs_to_inference_session(
        inference_session=session, frame_idx=start, obj_ids=[1],
        input_points=[[[list(p) for p in points]]], input_labels=[[[1] * len(points)]])
    h, w = frames[0].shape[:2]
    out: dict[int, np.ndarray] = {}
    with torch.inference_mode():
        model(inference_session=session, frame_idx=start)
        for backwards in (False, True):
            for step in model.propagate_in_video_iterator(inference_session=session, start_frame_idx=start,
                                                          reverse=backwards):
                logits = processor.post_process_masks([step.pred_masks], original_sizes=[[h, w]], binarize=False)[0]
                soft = torch.sigmoid(logits[0, 0].float())
                out[int(step.frame_idx)] = (soft * 255 + 0.5).byte().cpu().numpy()
    return [out.get(i, np.zeros((h, w), np.uint8)) for i in range(len(frames))]


def sam2_masks(data_dir: str | Path, points: dict | None = None, model: str = "facebook/sam2.1-hiera-large",
               device: str | None = None, log=print) -> None:
    try:
        from transformers import Sam2VideoModel, Sam2VideoProcessor
    except ImportError as exc:
        raise RuntimeError("these masks need one more library: pip install \"transformers>=4.56,<5\"") from exc
    import torch

    root = Path(data_dir)
    meta, rig = read_meta(root), Rig.load(root / "calibration.json")
    ids, cams, points = meta["frame_ids"], meta["cameras"], dict(points or {})
    start = len(ids) // 2

    def picture(cam, fid):
        return cv2.imread(str(next((root / "images" / cam).glob(f"{frame_name(fid)}.*"))), cv2.IMREAD_COLOR)

    if any(c not in points for c in cams):
        changed = {}
        for cam in cams:
            plate = next(iter((root / "background").glob(f"{cam}.*")), None)
            if plate is None:
                raise FileNotFoundError(f"no clean plate for {cam}: show the subject with --point {cam}=X,Y")
            changed[cam] = foreground_mask(picture(cam, ids[start]), cv2.imread(str(plate)), feather=0.0)
        where = find_subject(rig, changed)
        log(f"[masks] subject found around {np.round(where, 2).tolist()} m")
        for cam in cams:
            if cam not in points:
                points[cam] = clicks(rig, cam, where, changed[cam])
            if not points[cam]:
                raise RuntimeError(f"{cam} does not frame the middle of the subject: use --point {cam}=X,Y")

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    net = Sam2VideoModel.from_pretrained(model).to(device, torch.bfloat16 if device == "cuda" else torch.float32).eval()
    processor = Sam2VideoProcessor.from_pretrained(model)
    old = root / "masks"
    if old.exists():
        kept = root / "masks_precedenti"
        if not kept.exists():
            old.rename(kept)
            log(f"[masks] the earlier masks are kept in {kept}")
    previews = []
    for cam in cams:
        frames = [cv2.cvtColor(picture(cam, fid), cv2.COLOR_BGR2RGB) for fid in ids]
        # con una camera montata di lato SAM 2 lavora peggio: gli do l'immagine dritta
        turns, _ = upright(rig.cameras[cam])
        h, w = frames[0].shape[:2]
        found = follow([np.ascontiguousarray(np.rot90(f, turns)) for f in frames],
                       turned_points(points[cam], turns, w, h), start, net, processor, device)
        found = [np.ascontiguousarray(np.rot90(m, -turns)) for m in found]
        (root / "masks" / cam).mkdir(parents=True, exist_ok=True)
        cover = []
        for fid, m in zip(ids, found):
            cv2.imwrite(str(root / "masks" / cam / f"{frame_name(fid)}.png"), m)
            cover.append(float((m > 127).mean()))
        row = []
        for i in (0, start, len(ids) - 1):
            tint = frames[i][..., ::-1].copy()
            tint[found[i] <= 127] = (tint[found[i] <= 127] * 0.25).astype(np.uint8)
            row.append(cv2.resize(tint, (360, round(360 * tint.shape[0] / tint.shape[1])), interpolation=cv2.INTER_AREA))
        previews.append(np.concatenate(row, axis=1))
        log(f"[masks] {cam}: subject covers {np.mean(cover):.1%} of the image "
            f"(min {np.min(cover):.1%}, max {np.max(cover):.1%})")
        if np.min(cover) < 0.3 * np.median(cover) or np.max(cover) > 3 * np.median(cover):
            log(f"[masks] WARNING {cam}: the size of the subject jumps: it may have been lost in some frames")
    cv2.imwrite(str(root / "masks_preview.jpg"), np.concatenate(previews, axis=0))
    log(f"[masks] preview written to {root / 'masks_preview.jpg'} (check it before training)")
