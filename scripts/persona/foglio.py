"""Foglio di controllo: figura intera, viso e busto da piu' lati. uso: foglio.py <ripresa>"""

from pathlib import Path

exec(open(Path(__file__).with_name("presenta.py"), encoding="utf-8").read().split("if PROVA:")[0])
righe = []
for W, H, L in (
    (
        560,
        1080,
        "20:180:4.3:1.25:.92:27 42:225:4.3:1.25:.92:27 200:270:4.3:1.25:.92:27 250:90:4.3:1.25:.92:27 300:20:4.3:1.25:.92:27",
    ),
    (
        600,
        700,
        "100:174:1.9:1.62:1.66:12 100:215:1.9:1.62:1.66:12 100:250:1.9:1.62:1.66:12 100:100:1.9:1.62:1.66:12 100:30:1.9:1.62:1.66:12",
    ),
    (
        600,
        700,
        "42:192:2.2:1.3:1.25:17 314:174:2.2:1.3:1.25:17 220:150:2.2:1.3:1.25:17 300:230:2.2:1.3:1.25:17 180:205:2.2:1.3:1.25:17",
    ),
):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    q = []
    for e in L.split():
        f, az, r, h, m, fv = [float(x) for x in e.split(":")]
        f, az = DA + f * (N - 1) / 350, az - 180 + AZ0
        occhio = lambda s: (az, r, h, m, fv, f)
        q.append(quadro(0)[..., ::-1])
    i = np.hstack(q)
    righe.append(cv2.resize(i, (2800, round(i.shape[0] * 2800 / i.shape[1])), interpolation=cv2.INTER_AREA))
cv2.imwrite(str(O / "foglio.jpg"), np.vstack(righe), [1, 93])
print("FOGLIO FATTO")
