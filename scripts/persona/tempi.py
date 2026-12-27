"""Sfasamento fra le camere, in frazioni di fotogramma: quello che fa incontrare meglio i punti del corpo visti da ognuna.
uso: tempi.py <scheletro2d.npz> <calibration.json> <uscita.json> [camera di riferimento]"""

import json, sys
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.optimize import least_squares


def raggi(cam, uv):
    K, R, t = [np.array(cam[q]) for q in ("K", "R", "t")]
    d = (
        np.stack(
            [(uv[..., 0] - K[0, 2]) / K[0, 0], (uv[..., 1] - K[1, 2]) / K[1, 1], np.ones(uv.shape[:-1])], -1
        )
        @ R
    )
    return d / np.linalg.norm(d, axis=-1, keepdims=True), -R.T @ t


def stima(K2, cal, rif="front", massimo=4.0):
    C = [c for c in cal if c in K2]
    n = len(K2[C[0]])
    T = np.arange(6, n - 6)
    J = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    # contano gli istanti in cui ci si muove: da fermi ogni sfasamento va bene
    P = {c: K2[c][:, J].astype(float) for c in C}
    W = {}
    for c in C:
        q = P[c]
        s = np.percentile(q[..., 2], 95)
        w, h = cal[c]["width"], cal[c]["height"]
        W[c] = (
            (q[..., 2] > 0.45 * s)
            & (q[..., 0] > 8)
            & (q[..., 0] < w - 8)
            & (q[..., 1] > 8)
            & (q[..., 1] < h - 8)
        )
        from scipy.signal import savgol_filter

        q[..., :2] = savgol_filter(q[..., :2], 7, 2, axis=0)
    lib = [c for c in C if c != rif]

    def residui(x):
        off = dict(zip(lib, x))
        off[rif] = 0.0
        A = np.zeros((len(T), len(J), 3, 3))
        b = np.zeros((len(T), len(J), 3))
        D = {}
        for c in C:
            t = np.clip(T - off[c], 0, n - 1.001)
            i = np.floor(t).astype(int)
            a = (t - i)[:, None, None]
            uv = P[c][i, :, :2] * (1 - a) + P[c][i + 1, :, :2] * a
            ok = W[c][i] & W[c][i + 1]
            d, o = raggi(cal[c], uv)
            Q = (np.eye(3) - d[..., :, None] * d[..., None, :]) * ok[..., None, None]
            A += Q
            b += Q @ o
            D[c] = d, o, ok
        conta = sum(D[c][2].astype(int) for c in C)
        A[conta < 2] = np.eye(3)
        X = np.linalg.solve(A, b[..., None])[..., 0]
        r = []
        for c in C:
            d, o, ok = D[c]
            y = X - o
            e = y - (y * d).sum(-1, keepdims=True) * d
            g = (ok & (conta >= 3))[..., None].astype(float)
            e = e * g
            e = e - uniform_filter1d(e, 31, axis=0) / np.maximum(uniform_filter1d(g, 31, axis=0), 0.05)
            r.append((e * g).reshape(-1))  # tolgo lo scarto lento: e' un errore di posizione, non di tempo
        return np.concatenate(r)

    x = np.zeros(len(lib))  # prima a passi larghi, una camera per volta, poi fino
    for passo in (1.0, 0.5):
        for _ in range(2):
            for k in range(len(lib)):
                pr = [
                    x[k] + d
                    for d in np.arange(
                        -massimo if passo == 1 else -1, (massimo if passo == 1 else 1) + 0.01, passo
                    )
                ]
                costi = []
                for v in pr:
                    y = x.copy()
                    y[k] = v
                    e = residui(y)
                    costi.append((np.minimum(np.abs(e), 0.04)).mean())
                x[k] = pr[int(np.argmin(costi))]
    s = least_squares(residui, x, loss="soft_l1", f_scale=0.01, diff_step=0.02, max_nfev=30)
    return {rif: 0.0, **{c: round(float(v), 3) for c, v in zip(lib, s.x)}}, float(np.sqrt((s.fun**2).mean()))


if __name__ == "__main__":
    off, e = stima(
        dict(np.load(sys.argv[1])), json.load(open(sys.argv[2]))["cameras"], *(sys.argv[4:5] or ["front"])
    )
    json.dump(off, open(sys.argv[3], "w"))
    print("sfasamenti", off, "scarto cm", round(e * 100, 2))
    print("TEMPI FATTI")
