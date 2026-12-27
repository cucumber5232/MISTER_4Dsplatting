"""Rimette la voce sotto al video, presa dalla camera che la sente meglio e allineata al fotogramma.
uso: audio.py <ripresa>"""

import subprocess, wave
from comune import *

ING = json.loads((WORK / "take01/ingest.json").read_text())
FPS = float(ING["fps"])
TRACCE = WORK / "take01/audio"


def traccia(c):
    """L'audio della camera in wav: se non c'e' ancora lo tiro fuori dal video originale."""
    p = TRACCE / f"{c}.wav"
    if not p.exists():
        f = Path(ING["cameras"][c]["file"])
        if not f.exists():
            return None
        TRACCE.mkdir(exist_ok=True)
        if subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(f), "-vn", "-ac", "2", "-ar", "48000", str(p)]
        ).returncode:
            return None
    return p


def distacco(p):
    """Quanti dB sta la voce sopra il rumore di fondo."""
    w = wave.open(str(p))
    x = np.frombuffer(w.readframes(-1), np.int16).astype(float).reshape(-1, w.getnchannels()).mean(1)
    n = w.getframerate() // 25
    e = 10 * np.log10((x[: len(x) // n * n].reshape(-1, n) ** 2).mean(1) + 1e-3)
    return np.percentile(e, 90) - np.percentile(e, 8) if np.abs(x).max() > 100 else -1.0


if __name__ == "__main__":
    muto, uscita = O / "video.mp4", O / "video_audio.mp4"
    info = json.loads((O / "video.json").read_text())
    T = {c: p for c in CAM if (p := traccia(c))}
    if not T:
        print("nessuna camera ha registrato l'audio: il video resta muto")
        sys.exit(0)
    voti = {c: round(float(distacco(p)), 1) for c, p in T.items()}
    c = max(voti, key=voti.get)
    print("voce sopra il fondo, dB:", voti, "-> uso", c)
    # il video segue l'orologio di front; le riprese partono insieme dove e' partita l'ultima camera
    t = (
        info["da"]
        + OFF["front"]
        - OFF[c]
        + max(v["shift_frames"] for v in ING["cameras"].values())
        - ING["cameras"][c]["shift_frames"]
    ) / FPS
    d = info["fotogrammi"] / FPS
    g = max(-t, 0)
    t = max(t, 0)
    giro = f"atrim=start={t:.4f}:duration={d - g:.4f},asetpts=PTS-STARTPTS,adelay={round(g * 1000)}:all=1,highpass=f=70,apad,atrim=duration={d:.4f},afade=t=in:d=0.03,afade=t=out:st={d - 0.06:.4f}:d=0.06"
    f = (
        f"[1:a]asplit={info['giri']}"
        + "".join(f"[a{i}]" for i in range(info["giri"]))
        + ";"
        + "".join(f"[a{i}]{giro}[b{i}];" for i in range(info["giri"]))
        + "".join(f"[b{i}]" for i in range(info["giri"]))
        + f"concat=n={info['giri']}:v=0:a=1,loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000[a]"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(muto),
            "-i",
            str(T[c]),
            "-filter_complex",
            f,
            "-map",
            "0:v",
            "-map",
            "[a]",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(uscita),
        ],
        check=True,
    )
    print("AUDIO FATTO")
