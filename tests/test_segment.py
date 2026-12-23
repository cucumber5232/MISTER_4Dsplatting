import cv2
import numpy as np
import pytest

from mister4d.camera import Rig
from mister4d.hull import visual_hull
from mister4d.segment import clicks, find_subject, turned_points


def test_subject_is_found_among_other_changes(tiny_dataset):
    """Anche una porta che si muove cambia l'immagine, ma non nello stesso punto dello spazio."""
    rig = Rig.load(tiny_dataset / "calibration.json")
    truth = {c: cv2.imread(str(tiny_dataset / "masks" / c / "000002.png"), 0) for c in rig.names}
    changed = {c: m.copy() for c, m in truth.items()}
    changed["cam01"][:, :25] = 255
    changed["cam03"][30:, 70:] = 255
    changed["cam04"][:30, :30] = 255
    where = find_subject(rig, changed)
    for cam in rig.names:
        points = clicks(rig, cam, where, changed[cam])
        assert points
        u, v = np.round(points[0]).astype(int)
        assert truth[cam][v, u] > 127


def test_points_follow_the_turned_image():
    image = np.arange(6 * 9).reshape(6, 9)
    for turns in range(4):
        ((u, v),) = turned_points([(7, 2)], turns, 9, 6)
        assert np.rot90(image, turns)[v, u] == image[2, 7]


def test_missing_legs_are_reported(tiny_dataset, tmp_path):
    """Due camere inquadrano solo il busto: chiedendo tre viste le gambe restano fuori."""
    import shutil

    data = tmp_path / "data"
    shutil.copytree(tiny_dataset, data)
    rig = Rig.load(data / "calibration.json")
    for cam in ("cam01", "cam03"):  # zoom sul busto
        c = rig.cameras[cam]
        c.K[:2, :2] *= 2.5
        c.K[1, 2] += 40
        for f in (data / "masks" / cam).iterdir():
            m = cv2.imread(str(f), 0)
            cx, cy = c.K[0, 2], c.K[1, 2] - 40
            A = np.array([[2.5, 0, cx - 2.5 * cx], [0, 2.5, cy + 40 - 2.5 * cy]])
            cv2.imwrite(str(f), cv2.warpAffine(m, A, (c.width, c.height)))
    rig.save(data / "calibration.json")
    told = []
    visual_hull(data, voxel=0.03, log=told.append)
    assert any("--min-views 2" in line for line in told)
    told.clear()
    visual_hull(data, voxel=0.03, min_views=2, log=told.append)
    assert not any("--min-views 2" in line for line in told)


def test_legs_seen_from_the_front_only_stay_under_the_body():
    """Gambe viste solo da camere allineate: il cuneo in profondita' va tagliato, il busto no."""
    from mister4d.hull import _Grid

    rig = Rig({}, {})
    grid = _Grid(rig, [], np.zeros(3), np.array([2.0, 1.0, 2.0]), 0.05)
    pinned = np.zeros(grid.shape, bool)
    pinned[:, :, 20:] = True
    grid.pinned = pinned.reshape(-1)
    full = np.zeros(grid.shape, bool)
    full[18:22, 8:12, 20:] = True
    full[:, 8:12, :20] = True  # le gambe, aperte lungo x
    cut = grid.near_body(full, 0.3)
    assert (cut[:, :, 20:] == full[:, :, 20:]).all()
    xs = grid.axes[0][np.nonzero(cut[:, :, :20])[0]]
    assert xs.min() > 0.65 and xs.max() < 1.35
    assert (grid.near_body(full, 0.0) == full).all()


def test_cameras_on_one_line_do_not_fix_the_depth():
    from mister4d.camera import Camera, look_at
    from mister4d.hull import _Grid

    def cam(name, degrees):
        a = np.radians(degrees)
        R, t = look_at([3 * np.cos(a), 3 * np.sin(a), 1.0], [0, 0, 1.0])
        return Camera(name, 100, 100, [[80, 0, 50], [0, 80, 50], [0, 0, 1]], R=R, t=t)

    rig = Rig({"front": cam("front", 0), "low": cam("low", 5), "back": cam("back", 175), "side": cam("side", 60)})
    lo, hi = np.array([-0.3, -0.3, 0.7]), np.array([0.3, 0.3, 1.3])
    assert not _Grid(rig, ["front", "low", "back"], lo, hi, 0.1).pinned.any()
    assert _Grid(rig, ["front", "low", "back", "side"], lo, hi, 0.1).pinned.all()


def test_sam2_session_with_an_untrained_network():
    """Controlla solo che le chiamate a transformers siano giuste (rete non allenata, guardo le dimensioni)."""
    pytest.importorskip("torchvision")
    transformers = pytest.importorskip("transformers")
    from mister4d.segment import follow

    config = transformers.Sam2VideoConfig()
    try:
        processor = transformers.Sam2VideoProcessor(transformers.Sam2ImageProcessorFast(),
                                                    transformers.Sam2VideoVideoProcessor())
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"another version of transformers: {exc}")
    net = transformers.Sam2VideoModel(config).eval()
    frames = [np.full((72, 96, 3), 40 * i, np.uint8) for i in range(3)]
    masks = follow(frames, [(40.0, 30.0), (41.0, 45.0)], 1, net, processor, "cpu")
    assert len(masks) == 3 and all(m.shape == (72, 96) and m.dtype == np.uint8 for m in masks)
