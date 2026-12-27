"""Viso: punti nelle camere davanti, superficie 3D per ogni fotogramma e posa della testa anche quando il viso non si vede.
uso: viso.py <ripresa>"""

import mediapipe as mp
from scipy.spatial import Delaunay
from scipy.spatial.transform import Rotation as Ro
from comune import *

P5 = matrici(PIENO / "calibration.json")
X = np.load(PUNTI / "scheletro3d.npz")["X"]
DAV = [c for c in DAVANTI if c in CAM]


def cerca(c):
    """478 punti del viso, cercati attorno alla testa dello scheletro."""
    M = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False,
        refine_landmarks=True,
        max_num_faces=1,
        min_detection_confidence=0.3,
        min_tracking_confidence=0.3,
    )
    R = np.full((N, 478, 3), np.nan, np.float32)
    T = X[:, [0, 1, 2, 3, 4]].mean(1)
    for k in range(N):
        I = cv2.imread(str(PIENO / f"images/{c}/{k:06d}.jpg"))
        u, z = prj(P5[c], T[di_front(c, k)][None])
        n = int(0.40 * P5[c][0][0, 0] / z[0])
        l, t = max(int(u[0, 0] - n / 2), 0), max(int(u[0, 1] - n * 0.5), 0)
        J = I[t : t + n, l : l + n]
        if min(J.shape[:2]) < n // 2:
            continue
        s = 960 / n
        r = M.process(
            cv2.cvtColor(
                cv2.LUT(
                    cv2.resize(J, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC),
                    np.clip(np.arange(256) * 1.5, 0, 255).astype(np.uint8),
                ),
                cv2.COLOR_BGR2RGB,
            )
        )
        if r.multi_face_landmarks:
            q = np.array([(p.x, p.y, p.z) for p in r.multi_face_landmarks[0].landmark])
            h, w = J.shape[:2]
            R[k] = q * [w, h, w] + [l, t, 0]
    print(c, "fotogrammi col viso", int(np.isfinite(R[:, 0, 0]).sum()), flush=True)
    return R


def allinea(A, B, w=None):
    """Rotazione e spostamento che portano A su B."""
    a, b = A.mean(0), B.mean(0)
    U, _, V = np.linalg.svd((A - a).T @ (B - b))
    d = np.sign(np.linalg.det(V.T @ U.T))
    R = V.T @ np.diag([1, 1, d]) @ U.T
    return R, b - R @ a


def superficie(Z, P):
    """478 punti per ogni fotogramma, sull'orologio di front."""
    T = np.array([istante(k) for k in range(N)])
    A = np.zeros((N, 478, 3, 3))
    b = np.zeros((N, 478, 3))
    visto = np.zeros(N, int)
    O = {}
    for c in DAV:
        z = Z[c][..., :2].astype(float)
        t = np.clip(T - OFF[c], 0, N - 1)
        i = np.floor(t).astype(int)
        j = np.minimum(i + 1, N - 1)
        a = (t - i)[:, None, None]
        uv = z[i] * (1 - a) + z[j] * a
        ok = np.isfinite(uv[:, 0, 0])
        K, R, tr = P[c]
        d = (
            np.stack(
                [(uv[..., 0] - K[0, 2]) / K[0, 0], (uv[..., 1] - K[1, 2]) / K[1, 1], np.ones(uv.shape[:-1])],
                -1,
            )
            @ R
        )
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        o = -R.T @ tr
        Q = np.eye(3) - d[..., :, None] * d[..., None, :]
        A[ok] += Q[ok]
        b[ok] += (Q @ o)[ok]
        visto += ok
        O[c] = (uv, ok)
    X = np.full((N, 478, 3), np.nan)
    g = visto >= 2
    X[g] = np.linalg.solve(A[g], b[g][..., None])[..., 0]
    tre = np.nonzero(visto == 3)[0]
    F = X[tre[0]].copy()
    for _ in range(6):
        L = []
        [L.append((X[k] - t) @ R) for k in tre for R, t in [allinea(F, X[k])]]
        F = np.median(L, 0)
        F -= F.mean(0)
    # assi della testa: x verso l'orecchio, y in alto, z fuori dal viso
    y = F[10] - F[152]
    x = F[263] - F[33]
    x /= np.linalg.norm(x)
    y -= x * (x @ y)
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    z = z if z @ (F[1] - F.mean(0)) > 0 else -z
    F = F @ np.stack([x, y, z], 1)
    Rq = np.full((N, 3, 3), np.nan)
    tq = np.full((N, 3), np.nan)
    for k in np.nonzero(g)[0]:
        Rq[k], tq[k] = allinea(F, X[k])
    q = Ro.from_matrix(Rq[g]).as_quat()
    q *= np.where((q * q[0]).sum(1, keepdims=True) < 0, -1, 1)
    k0 = np.nonzero(g)[0]
    al = np.arange(N)
    q = np.stack([np.interp(al, k0, q[:, i]) for i in range(4)], 1)
    tq = np.stack([np.interp(al, k0, tq[k0, i]) for i in range(3)], 1)
    G = np.exp(-0.5 * (np.arange(-3, 4) / 1.0) ** 2)
    G /= G.sum()
    liscia = lambda v: np.stack(
        [np.convolve(np.pad(v[:, i], 3, "edge"), G, "valid") for i in range(v.shape[1])], 1
    )
    q = liscia(q)
    tq = liscia(tq)
    Rq = Ro.from_quat(q).as_matrix()
    E = np.zeros((N, 478, 3))
    E[g] = np.einsum("kij,kni->knj", Rq[g], X[g] - tq[g][:, None]) - F
    e = E.reshape(N, -1)
    e = np.stack([np.interp(al, k0, e[k0, i]) for i in range(e.shape[1])], 1)
    E = np.clip(liscia(e).reshape(N, 478, 3), -0.012, 0.012)
    return np.einsum("kij,knj->kni", Rq, F + E) + tq[:, None], Rq, tq, F, E, visto, O


def testa(R, t, visto):
    """Posa della testa dai punti dello scheletro (naso, occhi, orecchie, contorno del viso). e = scarto in mm."""
    J = [0, 1, 2, 3, 4] + list(range(23, 91))
    Y = X[:, J]
    b = np.nonzero(visto == 3)[0]
    G = np.median(np.einsum("kji,knj->kni", R[b], Y[b] - t[b][:, None]), 0)
    Q, T, e = np.zeros((N, 3, 3)), np.zeros((N, 3)), np.zeros(N)
    for k in range(N):
        w = np.arange(len(J))
        for _ in range(4):
            Q[k], T[k] = allinea(G[w], Y[k][w])
            d = np.linalg.norm(G @ Q[k].T + T[k] - Y[k], axis=1)
            w = np.argsort(d)[: int(len(J) * 0.75)]
        e[k] = d[w].mean() * 1000
    return Q, T, e


if __name__ == "__main__":
    f = PUNTI / "viso2d.npz"
    if not f.exists():
        np.savez(f, **{c: cerca(c) for c in DAV})
    S, R, t, F, E, visto, _ = superficie(dict(np.load(f)), P5)
    Q, T, e = testa(R, t, visto)
    np.savez(PUNTI / "testa_scheletro.npz", Q=Q, T=T, e=e)
    d = np.linalg.norm(T - t, axis=1)
    male = (e < 9) & ((visto <= 1) | ((visto == 2) & (d > 0.010)))
    w = np.clip(np.convolve(np.pad(male.astype(float), 2, "edge"), np.ones(5) / 5, "valid") * 1.7, 0, 1)
    qa, qb = Ro.from_matrix(R).as_quat(), Ro.from_matrix(Q).as_quat()
    qb *= np.where((qa * qb).sum(1, keepdims=True) < 0, -1, 1)
    R = Ro.from_quat(qa * (1 - w[:, None]) + qb * w[:, None]).as_matrix()
    t = t * (1 - w[:, None]) + T * w[:, None]
    S = np.einsum("kij,knj->kni", R, F + E) + t[:, None]
    tri = Delaunay(F[:468, :2]).simplices
    L = np.stack(
        [np.linalg.norm(F[tri[:, a]] - F[tri[:, b]], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))]
    ).max(0)
    tri = tri[L < 0.05]
    np.savez(PUNTI / "viso3d.npz", S=S, R=R, t=t, F=F, tri=tri, visto=visto)
    print(
        "camere per fotogramma",
        np.bincount(visto, minlength=4).tolist(),
        "testa dallo scheletro in",
        int(male.sum()),
        "fotogrammi, scarto mm",
        round(float(np.median(e)), 1),
    )
    print("VISO FATTO")
