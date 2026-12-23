"""Finto 4DAnything per i test: scrive gli stessi file partendo dalla superficie della persona sintetica.

Sbaglia apposta come sbaglierebbe chi vede da una camera sola: scala, distanza e un po' di rumore.
"""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from mister4d.camera import Camera

INIT = {"aabb": [-0.5, -0.5, -0.5, 1.0, 1.0, 1.0], "scaling_bias": 0.004, "scaling_activation": "softplus",
        "mininum_kernel_size": 0.0009, "opacity_bias": 0.1}


def surface(kind, frames, n, fps, length, seed=0):
    """Gli stessi ``n`` punti della persona in ogni frame, [T, n, 3], con i colori."""
    if kind == "human":
        from mister4d.human import surface_points

        clouds = [surface_points(f / fps, n, np.random.default_rng(seed)) for f in frames]
    else:
        from mister4d.synth import mannequin, surface_points

        clouds = [surface_points(mannequin(f / max(length - 1, 1)), n, np.random.default_rng(seed)) for f in frames]
    return np.stack([c[0] for c in clouds]).astype(np.float64), clouds[0][1]


def write_recon(prior_dir, kind="mannequin", n=6000, fps=30.0, length=5, size=0.012, scale_error=1.08,
                depth_error=0.10, noise=0.003, seed=0):
    prior_dir = Path(prior_dir)
    info = json.loads((prior_dir / "clips.json").read_text())
    cam = Camera.from_dict("source", info["camera"])
    rng = np.random.default_rng(seed)
    flip = np.array([-1.0, -1.0, 1.0])
    for c, frames in enumerate(info["clips"]):
        out = prior_dir / "clips" / f"{c:03d}" / "recon"
        (out / "object").mkdir(parents=True, exist_ok=True)
        world, rgb = surface(kind, frames, n, fps, length, seed)
        world = world + rng.normal(0, noise, (1, *world.shape[1:]))
        layout = []
        for i, x in enumerate(world):
            view = x @ cam.R.T + cam.t
            middle = view.mean(axis=0)
            wrong = (view - middle) * scale_error + middle * (1.0 + depth_error / middle[2])
            p3d = wrong * flip
            t, s = p3d.mean(axis=0), 1.1 * np.ptp(p3d, axis=0).max()
            R = Rotation.from_euler("xyz", [0.3, 0.8, -0.2]).as_matrix()  # una rotazione qualsiasi, la posa la annulla
            obj = (p3d - t) @ R.T / s  # p3d = s * obj @ R + t
            quat = Rotation.from_matrix(R).as_quat()
            layout.append({"rotation_wxyz": [quat[3], *quat[:3]], "translation": t.tolist(), "scale": [s] * 3})
            soft = np.sqrt((size / s) ** 2 - INIT["mininum_kernel_size"] ** 2)
            raw = np.log(np.expm1(soft)) - np.log(np.expm1(INIT["scaling_bias"]))
            np.savez(out / "object" / f"{i:04d}.npz", init_params=json.dumps(INIT),
                     _xyz=(obj + 0.5).astype(np.float32),
                     _features_dc=((rgb - 0.5) / 0.28209479177387814)[:, None].astype(np.float32),
                     _scaling=np.full((n, 3), raw, np.float32), _rotation=np.zeros((n, 4), np.float32),
                     _opacity=np.full((n, 1), 3.0 - np.log(0.1 / 0.9), np.float32))
        (out / "layout.json").write_text(json.dumps({"frames": [], "layout": layout}))
        (out / "meta.json").write_text("{}")
