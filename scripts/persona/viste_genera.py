"""Genera le viste che mancano, tutto intorno, un pezzo per volta. Gira in WSL sulle schede libere e riprende da dove era arrivato.
uso: viste_genera.py <ripresa> <script> <distribuzione wsl>"""

import subprocess, time
from viste import *

COMANDO, DISTRO = sys.argv[1:3]
WSL = ["wsl", "-d", DISTRO, "-u", "root", "bash"]


def lin(p):
    p = str(p).replace("\\", "/")
    return f"/mnt/{p[0].lower()}{p[2:]}" if p[1:2] == ":" else p


def libere(serve=30000):
    """Schede con abbastanza memoria libera; se sono tutte piene aspetta."""
    while True:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
        ).stdout.split("\n")
        q = [int(a) for a, m in (x.split(",") for x in r if "," in x) if int(m) > serve]
        if q:
            return q
        print("schede occupate, aspetto", flush=True)
        time.sleep(60)


def fatte(p, viste):
    return sum(1 for _ in (VIS / f"generate/pezzo_{p}/images").rglob("*.jpg")) == viste * PEZZO


if __name__ == "__main__":
    _, pezzi, _ = piano()
    viste = PRIMA + len(AZ)
    for p in range(len(pezzi)):
        for prova in (1, 2, 3):
            if fatte(p, viste):
                break
            g = libere()
            t = time.time()
            print(f"pezzo {p + 1} di {len(pezzi)}, tentativo {prova}, schede {g}", flush=True)
            subprocess.run(
                [
                    *WSL,
                    lin(COMANDO),
                    lin(VIS),
                    f"pezzo_{p}",
                    str(viste),
                    str(PRIMA),
                    str(PEZZO),
                    ",".join(map(str, g)),
                ]
            )
            print("minuti", round((time.time() - t) / 60, 1), flush=True)
        if not fatte(p, viste):
            print("pezzo", p, "non riuscito: vedi", VIS / f"pezzo_{p}.txt")
            sys.exit(1)
    print("VISTE GENERATE", len(pezzi) * viste * PEZZO)
