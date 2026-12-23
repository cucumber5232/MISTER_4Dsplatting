import json
import shutil

import cv2
import numpy as np
import pytest
import torch
from fake4danything import surface, write_recon

from mister4d.camera import Camera, Rig, look_at
from mister4d.dataset import read_meta, read_points_ply
from mister4d.hull import visual_hull
from mister4d.prior import (PriorViews, _resized, _turn, clip_frames, export_clips, import_clips, upright,
                            virtual_cameras)
from mister4d.trainer import TrainConfig, train

quiet = lambda *_, **__: None  # noqa: E731


@pytest.fixture(scope="module")
def dataset(tiny_dataset, tmp_path_factory):
    """Il dataset piccolo con i punti del visual hull e il prior fatto dalla seconda camera."""
    data = tmp_path_factory.mktemp("prior") / "data"
    shutil.copytree(tiny_dataset, data)
    visual_hull(data, voxel=0.03, exclude=["cam04"], log=quiet)
    export_clips(data, camera="cam02", exclude=["cam04"], voxel=0.03, max_frames=3, log=quiet)
    write_recon(data / "prior")
    import_clips(data, height=96, device="cpu", align_steps=200, check_width=96, points=2000,
                 min_iou=0.45, log=quiet)  # vedi test_import_corrects_scale_and_distance
    return data


def test_a_camera_mounted_on_its_side_is_turned_upright():
    R, t = look_at([2.0, 0.3, 1.2], [0, 0, 1.0])
    level = Camera("a", 64, 48, [[50, 0, 30.0], [0, 52, 22.0], [0, 0, 1]], R=R, t=t)
    points = np.random.default_rng(0).uniform([-0.3, -0.3, 0.6], [0.3, 0.3, 1.4], (20, 3))
    for k in range(4):
        side = _turn(level, k)  # come se fosse montata girata
        turns, back = upright(side)
        assert (turns + k) % 4 == 0 and (back.width, back.height) == (64, 48)
        assert np.allclose(back.project(points)[0], level.project(points)[0])
    image = np.arange(48 * 64).reshape(48, 64)
    uv = np.array([[10.0, 5.0]])
    ray = np.linalg.inv(level.K) @ [10.0, 5.0, 1.0]
    where = (level.R.T @ (ray * 2.0 - level.t))[None]
    u, v = np.round(_turn(level, 1).project(where)[0][0]).astype(int)
    assert np.rot90(image, 1)[v, u] == image[int(uv[0, 1]), int(uv[0, 0])]


def test_clips_follow_the_segments_and_keep_their_ends():
    clips = clip_frames(474, 60, 2, 32)
    assert len(clips) == 8 and all(len(c) == 32 for c in clips)
    assert clips[0][0] == 0 and clips[-1][-1] == 473
    assert all(a[-1] > b[0] for a, b in zip(clips, clips[1:]))
    assert clip_frames(5, 60, 2, 32) == [[0, 1, 2, 3, 4]]


def test_exported_depth_is_metric_and_in_the_convention_of_the_model(dataset):
    info = json.loads((dataset / "prior" / "clips.json").read_text())
    cam = Camera.from_dict("cam02", info["camera"])
    folder = dataset / "prior" / "clips" / "000" / "precompute"
    maps = np.load(folder / "pointmaps.npz")
    assert info["cameras"] == ["cam01", "cam02", "cam03"] and len(info["clips"][0]) == 3
    assert maps["pointmaps"].shape == (3, 3, cam.height, cam.width)
    mask = cv2.imread(str(folder / "masks" / "0001.png"), 0) > 127
    p = maps["pointmaps"][1]
    assert np.array_equal(np.isfinite(p).all(0), mask)
    view = p[:, mask].T * [-1, -1, 1]  # torno a OpenCV
    uv = view @ cam.K.T
    ys, xs = np.nonzero(mask)
    assert np.allclose(uv[:, :2] / uv[:, 2:], np.stack([xs, ys], -1), atol=1e-2)
    truth, _ = surface("mannequin", [info["clips"][0][1]], 20000, 30.0, 5)
    (u, v), z = np.round(cam.project(truth[0])[0]).astype(int).T, cam.project(truth[0])[1]
    front = np.full(mask.shape, np.inf)  # profondita' vera di quello che vede la camera
    np.minimum.at(front, (v.clip(0, cam.height - 1), u.clip(0, cam.width - 1)), z)
    both = np.isfinite(front) & mask
    off = p[2][both] - front[both]  # l'hull non sta mai dentro la persona: viene un po' piu' vicino
    assert both.sum() > 200 and -0.25 < np.median(off) < 0.05
    assert np.allclose(maps["intrinsics"][0] @ [0, 0, 1], [cam.K[0, 2] / cam.width, cam.K[1, 2] / cam.height, 1])


def test_import_corrects_scale_and_distance(dataset):
    info = json.loads((dataset / "prior" / "prior.json").read_text())
    clip = info["clips"][0]
    assert clip["after_m"] < 0.6 * clip["before_m"]
    assert clip["after_m"] < 0.035  # a questa risoluzione un pixel sono 3 cm
    assert abs(clip["scale"] - 1 / 1.08) < 0.05
    # a 96x72 anche la superficie vera fa solo 0.55-0.64: un braccio e' largo due pixel
    assert min(info["iou_per_camera"].values()) > 0.5 and len(info["frames"]) == 3
    # punti di partenza in tutti i frame, anche quelli che il modello non ha visto
    from scipy.spatial import cKDTree
    xyz, _, frames = read_points_ply(dataset / "prior" / "init_points.ply")
    assert set(frames) == set(range(5))
    for f in range(5):
        truth, _ = surface("mannequin", [f], 6000, 30.0, 5)
        assert np.median(cKDTree(truth[0]).query(xyz[frames == f])[0]) < 0.03


def test_pictures_cover_only_what_no_training_camera_sees(dataset):
    rig = Rig.load(dataset / "calibration.json")
    meta = read_meta(dataset)
    train_cams = ["cam01", "cam02", "cam03"]
    lo, hi = np.array(meta["bbox_min"]), np.array(meta["bbox_max"])
    views = virtual_cameras(rig, train_cams, lo, hi)
    middle = (lo + hi) / 2
    corners = np.stack(np.meshgrid(*zip(lo, hi)), -1).reshape(-1, 3)
    assert len(views) >= 6
    for cam in views.values():
        for c in train_cams:
            a, b = cam.center - middle, rig.cameras[c].center - middle
            assert np.degrees(np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b))) > 24.9
        uv, z = cam.project(corners)
        assert (z > 0).all() and (uv > -0.12 * cam.height).all() and (uv[:, 1] < 1.12 * cam.height).all()
    prior = PriorViews(dataset, train_cams, (0, 5), meta["frame_ids"])
    behind = {n: np.mean([prior.load(f, n)[1][prior.load(f, n)[0][..., 3] > 200].mean() for f in prior.frames])
              for n in prior.cameras}
    back = min(prior.cameras, key=lambda n: prior.cameras[n].center[0])  # le camere stanno dal lato +x
    assert behind[back] > 200 and behind[back] >= max(behind.values()) - 30
    assert min(behind.values()) < behind[back] - 30


def test_a_prior_that_does_not_match_or_uses_the_wrong_cameras_is_refused(dataset, tmp_path):
    data = tmp_path / "data"
    shutil.copytree(dataset, data)
    with pytest.raises(ValueError, match="cam03"):  # ha contribuito al prior, non puo' fare da verifica
        PriorViews(data, ["cam01", "cam02", "cam04"], (0, 5), list(range(5)))
    with pytest.raises(ValueError, match="training camera"):
        export_clips(data, camera="cam04", exclude=["cam04"], voxel=0.03, log=quiet)
    write_recon(data / "prior", scale_error=0.3, depth_error=-1.0)
    with pytest.raises(RuntimeError, match="does not match"):
        import_clips(data, height=48, device="cpu", align_steps=5, check_width=64, min_iou=0.8, log=quiet)
    assert not (data / "prior" / "prior.json").exists()
    shutil.rmtree(data / "prior" / "clips" / "000" / "recon")
    with pytest.raises(FileNotFoundError, match="000"):
        import_clips(data, log=quiet)
    with pytest.raises(FileNotFoundError, match="mister4d prior"):
        train(data, tmp_path / "run", TrainConfig(prior=True, holdout=["cam04"], devices="cpu", iterations=2))


@pytest.mark.slow
@pytest.mark.parametrize("devices", ["cpu", "cpu,cpu"])
def test_training_uses_the_prior(dataset, tmp_path, devices):
    run = tmp_path / "run"
    cfg = TrainConfig(prior=True, prior_every=1, iterations=40, views_per_step=3, densify_start=15, densify_every=10,
                      eval_every=20, log_every=20, holdout=["cam04"], devices=devices,
                      learn_time_offsets=True, learn_camera_colors=True)
    train(dataset, run, cfg)
    log = [json.loads(x) for x in (run / "train_log.jsonl").read_text().splitlines()]
    assert np.isfinite(log[-1]["loss"]) and log[-1]["psnr_holdout"] > log[0]["psnr_holdout"]


def test_resizing_keeps_pixel_centres():
    cam = Camera("a", 100, 80, [[90, 0, 49.5], [0, 90, 39.5], [0, 0, 1]])
    half = _resized(cam, 50, 40)
    assert half.K[0, 2] == 24.5 and half.K[1, 2] == 19.5 and half.K[0, 0] == 45
    assert torch.tensor(half.K).isfinite().all()
