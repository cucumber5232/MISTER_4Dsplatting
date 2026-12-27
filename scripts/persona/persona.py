"""Dai video di una persona al video 4D, tutto da solo.
uso: persona.py <ripresa> [--veloce] [--come altra_ripresa] [--da passo] [--fino passo]

<ripresa> e' una cartella con dentro clip (un video per camera: front, dx, sx, phone, insta), empty (stanza vuota) e taratura (il pannello).
Se le camere non si sono mosse bastano i 5 video della persona, anche sciolti nella cartella: stanza vuota e taratura le prende
dall'ultima ripresa (o da quella detta con --come), dopo aver controllato che le camere siano davvero ferme.
--veloce salta le viste generate: ci mette molto meno, ma i fianchi vengono peggio.
Se si ferma a meta' basta rilanciarlo: riparte dal primo passo non finito.
"""

import argparse, os, shutil, subprocess, sys, time
from pathlib import Path
import yaml

QUI = Path(__file__).resolve().parent
CONFIGURAZIONI = QUI.parents[1] / "configs"


def impostazioni():
    c = {}
    for nome in ("persona.yaml", "persona.locale.yaml"):
        f = CONFIGURAZIONI / nome
        if f.exists():
            c.update(yaml.safe_load(f.read_text(encoding="utf-8")) or {})
    return c


C = impostazioni()
a = argparse.ArgumentParser()
a.add_argument("ripresa", type=Path)
a.add_argument("--veloce", action="store_true")
a.add_argument("--come", type=Path)
a.add_argument("--da")
a.add_argument("--fino")
a.add_argument("--scheda", default=str(C["scheda"]))
a.add_argument("--processi", default=str(C["processi"]))
a = a.parse_args()
R = a.ripresa.resolve()
O = R / "persona"
(O / "fatti").mkdir(parents=True, exist_ok=True)
LOG = O / "diario.txt"


def ambiente(chiave):
    f = C.get(chiave)
    return str(CONFIGURAZIONI.parent / f) if f else sys.executable


PY, PYSAM, PYRIL = sys.executable, ambiente("python_sam2"), ambiente("python_rilevatori")
CLI = ["-c", "import sys;from mister4d.cli import main;sys.exit(main())"]
S = lambda f, *x: [str(QUI / f), str(R), *x]
dev = "dev=cuda:" + a.scheda
PASSI = [
    ("importa", PY, S("importa.py", *([str(a.come.resolve())] if a.come else []))),
    (
        "prepara",
        PY,
        CLI
        + [
            "prepare",
            str(R / "work/take01"),
            "--calibration",
            str(R / "work/calibration.json"),
            "--empty",
            str(R / "work/empty"),
            "--out",
            str(O / "base/data"),
            "--downscale",
            "2",
        ],
    ),
    ("maschere", PYSAM, CLI + ["masks", str(O / "base/data"), "--sam2"]),
    ("scheletro2d", PYRIL, S("scheletro2d.py")),
    ("scheletro3d", PY, S("scheletro3d.py")),
    ("ritara", PY, S("ritara.py")),
    ("maschere_controllo", PYSAM, S("maschere_controllo.py")),
    ("scheletro2d_bis", PYRIL, S("scheletro2d.py", "rifatte")),
    ("scheletro3d_bis", PY, S("scheletro3d.py")),
    ("ritaglia", PY, S("ritaglia.py", a.processi)),
    ("viso", PYRIL, S("viso.py")),
    ("tela", PY, S("tela.py", a.processi)),
    ("mani2d", PYRIL, S("mani2d.py")),
    ("mani3d", PY, S("mani3d.py")),
]
if not C["comando_viste"]:
    a.veloce = True
if a.veloce:
    PASSI += [("allena", PY, S("allena.py", dev, f"passi={C['passi']}", f"tetto={C['gaussiane']}"))]
else:
    PASSI += [
        # primo giro solo con le riprese: movimento, forma e tinte
        ("allena1", PY, S("allena.py", dev, f"passi={C['passi_primo_giro']}", "uscita=corpo1")),
        ("finitura1", PY, S("finitura.py", "corpo1")),
        # viste che nessuna camera ha, generate tutto intorno
        ("viste_vere", PY, S("viste_vere.py", str(C["pezzi_viste"]))),
        ("viste_scene", PY, S("viste_scene.py", a.processi)),
        ("viste_genera", PY, S("viste_genera.py", C["comando_viste"], C["wsl"])),
        ("viste_prior", PY, S("viste_prior.py", a.processi)),
        # secondo giro: riprese dove ci sono, viste generate dove mancano
        (
            "allena",
            PY,
            S("allena.py", dev, "gen=1", "da=corpo1", f"passi={C['passi']}", f"tetto={C['gaussiane']}"),
        ),
    ]
PASSI += [
    ("finitura", PY, S("finitura.py")),
    ("foglio", PY, S("foglio.py")),
    ("video", PY, S("presenta.py")),
    ("audio", PY, S("audio.py")),
    ("ply", PY, S("ply.py")),
]
nomi = [p[0] for p in PASSI]
if a.da:
    [(O / "fatti" / x).unlink(missing_ok=True) for x in nomi[nomi.index(a.da) :]]
    for x, d in (
        ("ritaglia", "pieno"),
        ("tela", "data"),
    ):  # questi due passi saltano le immagini gia' fatte: se si riparte da prima vanno rifatte
        if nomi.index(a.da) <= nomi.index(x):
            shutil.rmtree(O / d, ignore_errors=True)


def scrivi(t):
    t = time.strftime("[%d/%m %H:%M:%S] ") + t
    print(t, flush=True)
    LOG.open("a", encoding="utf-8").write(t + "\n")


env = {
    **os.environ,
    "PYTHONUTF8": "1",
    "PYTHONUNBUFFERED": "1",
    "WSL_UTF8": "1",
    "PYTHONPATH": os.pathsep.join(
        [str(QUI), str(CONFIGURAZIONI.parent / "src"), os.environ.get("PYTHONPATH", "")]
    ),
}
while True:
    manca = [x for x in PASSI if not (O / "fatti" / x[0]).exists()]
    if not manca:
        break
    nome, p, cmd = manca[0]
    for prova in (1, 2):
        scrivi(f"{nome}" + (" (secondo tentativo)" if prova == 2 else ""))
        t0 = time.time()
        if prova == 2:
            (O / f"{nome}.txt").replace(O / f"{nome}_primo.txt")
        with open(O / f"{nome}.txt", "w", encoding="utf-8") as f:
            e = subprocess.run([p, *cmd], stdout=f, stderr=subprocess.STDOUT, env=env, cwd=QUI).returncode
        if e == 0:
            break
        time.sleep(15)
    if e:
        scrivi(f"ERRORE in {nome}, codice {e}: vedi {O / (nome + '.txt')}")
        sys.exit(1)
    (O / "fatti" / nome).write_text(str(round(time.time() - t0)))
    scrivi(f"{nome} fatto in {round((time.time() - t0) / 60, 1)} minuti")
    if (O / "rifai.txt").exists():  # la taratura e' cambiata: si riparte dai fotogrammi raddrizzati
        (O / "rifai.txt").unlink()
        [
            (O / "fatti" / x).unlink(missing_ok=True)
            for x in nomi[nomi.index("prepara") : nomi.index("ritara")]
        ]
        scrivi("taratura rifinita: rifaccio i primi passi")
    if nome == a.fino:
        sys.exit(0)
scrivi(
    f"FINITO: {O / ('video_audio.mp4' if (O / 'video_audio.mp4').exists() else 'video.mp4')} e {O / 'persona.ply'}"
)
