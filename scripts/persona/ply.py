"""Il corpo in formato .ply standard, leggibile da SuperSplat, Blender, Unreal, Unity.
uso: ply.py <ripresa> [fotogramma | tutti] [ogni quanti]
Senza niente salva la posa di riferimento. In piedi, di fronte, in metri; colori gia' sviluppati come nel video."""

from comune import *
import torch
from corpo import CorpoRun

Z = O / "corpo/finito.pt"
_s = Path(__file__).with_name("presenta.py").read_text(encoding="utf-8")
exec(_s[_s.index("def sviluppa") : _s.index("def quadro")])  # stessi colori del video


def salva(p, S, tinta, A, soglia=0.02):
    o = S["opacities"].cpu().numpy()
    i = o > soglia
    X, s, o = S["means"][i].cpu().numpy() @ A.T, S["scales"][i].cpu().numpy(), np.clip(o[i], 1e-4, 1 - 1e-4)
    c = sviluppa(
        np.clip(S["colors"][i].cpu().numpy() @ tinta[:3] + (tinta[3] if len(tinta) > 3 else 0), 0, None)
    )
    q = S["quats"][i].cpu().numpy()
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    from scipy.spatial.transform import Rotation as Ro

    q = (Ro.from_matrix(A) * Ro.from_quat(q[:, [1, 2, 3, 0]])).as_quat()[:, [3, 0, 1, 2]]
    campi = [
        "x",
        "y",
        "z",
        "nx",
        "ny",
        "nz",
        "f_dc_0",
        "f_dc_1",
        "f_dc_2",
        "opacity",
        "scale_0",
        "scale_1",
        "scale_2",
        "rot_0",
        "rot_1",
        "rot_2",
        "rot_3",
    ]
    t = np.concatenate(
        [
            X,
            np.zeros_like(X),
            (c - 0.5) / 0.28209479177387814,
            np.log(o / (1 - o))[:, None],
            np.log(np.maximum(s, 1e-6)),
            q,
        ],
        1,
    ).astype("<f4")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(
        (
            "ply\nformat binary_little_endian 1.0\n"
            + f"element vertex {len(t)}\n"
            + "".join(f"property float {x}\n" for x in campi)
            + "end_header\n"
        ).encode()
        + t.tobytes()
    )
    return len(t)


if __name__ == "__main__":
    r = CorpoRun(Z, device="cuda:0" if torch.cuda.is_available() else "cpu")
    e = r.extra
    T = e["tinta"]["front"].numpy()
    a = np.radians(e["az"])
    f = np.array([np.cos(a), np.sin(a), 0])
    u = np.array([0, 0, 1.0])
    A = np.stack([np.cross(u, f), -u, -f])
    K = sys.argv[1:]  # y verso il basso e viso verso chi guarda, come si aspettano i visori
    da, a_ = e["usa"]
    quali = (
        range(da, a_ + 1, int(K[1]) if len(K) > 1 else 1)
        if K and K[0] == "tutti"
        else [int(K[0]) if K else e["k0"]]
    )
    D = O / "ply" if len(quali) > 1 else O
    for k in quali:
        p = D / (f"persona_{k:06d}.ply" if len(quali) > 1 else "persona.ply")
        n = salva(p, r.stato(float(k)), T, A)
    print("PLY FATTO", len(quali), "file,", n, "punti,", round(p.stat().st_size / 1e6, 1), "MB l'uno")
