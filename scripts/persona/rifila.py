"""Ritaglio fine dei bordi scuri (capelli, occhiali, stoffa) contro il fondale vuoto, e colore senza alone."""

import cv2, numpy as np

FUORI = dict(front=22, dx=30, sx=34, insta=9, phone=0)
DENTRO = dict(front=12, dx=20, sx=22, insta=8, phone=0)


def rifila(I, m, B, c):
    bl = lambda x, s: cv2.GaussianBlur(x, (0, 0), s)
    E = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * n + 1, 2 * n + 1))
    a = m.astype(np.float32) / 255
    y, x = np.nonzero(m > 20)
    if not len(y):
        return I, m
    p = 60
    s = np.s_[max(y.min() - p, 0) : y.max() + p, max(x.min() - p, 0) : x.max() + p]
    I0, a0 = I[s].astype(np.float32), a[s]
    Bf = B[s].astype(np.float32)
    pieno = (a0 > 0.9).astype(np.uint8)
    ro = FUORI.get(c, 0)
    stretta = np.clip((a0 - 0.45) / 0.5, 0, 1)
    core = cv2.erode(pieno, E(6))
    al = stretta

    def davanti(k):
        k = k.astype(np.float32)
        q = bl(k, 14)[..., None]
        return bl(I0 * k[..., None], 14) / (q + 1e-5), q[..., 0]

    F, q = davanti(core)
    if ro:
        fuori = 1 - cv2.dilate((a0 > 0.1).astype(np.uint8), E(ro))
        w = fuori.astype(np.float32)
        g = bl((I0 - Bf) * w[..., None], 40) / (bl(w, 40)[..., None] + 1e-3)
        Bf = np.clip(Bf + g, 0, 255)

        def quanto(F, q):
            d = Bf - F
            return np.clip(
                (((Bf - I0) * d).sum(-1) / np.maximum((d * d).sum(-1), 1) - 0.12) / 0.7, 0, 1
            ), np.clip((Bf.mean(-1) - F.mean(-1) - 50) / 25, 0, 1) * (q > 1e-3)

        t, buio = quanto(F, q)
        u = buio * ((core == 0) & (fuori == 0))
        al = stretta * (1 - u) + t * u
        den = cv2.erode(pieno, E(DENTRO.get(c, 12)))
        F2, q2 = davanti(den)
        t2, b2 = quanto(F2, q2)
        u2 = (
            np.clip((b2 - 0.5) * 2, 0, 1)
            * ((core > 0) & (den == 0))
            * np.clip((45 - np.abs(I0 - Bf).max(-1)) / 20, 0, 1)
        )
        al = al * (1 - u2) + t2 * u2  # muro visto tra un ciuffo e l'altro
        n, L = cv2.connectedComponents(cv2.dilate((al > 0.25).astype(np.uint8), E(1)))
        v, k = np.unique(L[den > 0], return_counts=True)
        al = al * np.isin(L, v[(v > 0) & (k > 50)])
    z = al[..., None]
    h = np.clip((z - 0.3) / 0.6, 0, 1)
    C = (I0 - (1 - z) * Bf) / np.maximum(z, 0.3) if ro else I0
    C = np.clip(C * h + F * (1 - h), 0, 255)
    C = np.where((z > 0.97) | (q[..., None] < 1e-3), I0, C)
    O = I.copy()
    O[s] = C.round().astype(np.uint8)
    M = np.zeros_like(m)
    M[s] = (al * 255).round().astype(np.uint8)
    return O, M
