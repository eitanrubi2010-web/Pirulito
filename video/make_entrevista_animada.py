"""Versión animada: las dos caras hablan (boca sincronizada con cada audio), parpadean
y mueven la cabeza. Las preguntas usan tus grabaciones; las respuestas, los audios de Senna.

Uso:  python3 video/make_entrevista_animada.py [--name "TU NOMBRE"] [--preview 5 20]
Salida: video/entrevista_senna_animada.mp4
"""
import argparse
import json
import os
import subprocess
import wave

import numpy as np
from PIL import ImageDraw

import animar
import make_entrevista_voz as voz
import make_video as base
from make_video import FPS, H, W

HERE = base.HERE
AUDIO_DIR = os.path.join(HERE, "assets", "audio")
SR = 44100
LEAD, Q_TAIL, A_TAIL = 0.45, 0.55, 0.9

# texto corregido de tus grabaciones (Whisper confunde nombres propios)
TEXTOS = {
    "yo_intro": "Hoy entrevistamos a Ayrton Senna, tricampeón de Fórmula 1. "
                "Nació en São Paulo en 1960 y murió en Imola en 1994.",
    "yo_suzuka": "En Suzuka, en 1990, usted chocó a Alain Prost en la primera curva "
                 "y así ganó el campeonato. ¿Lo hizo a propósito?",
    "yo_sabado": "El sábado, en Imola, murió Roland Ratzenberger. ¿Pensó no correr el día siguiente?",
    "yo_domingo": "Y al día siguiente usted murió en la curva Tamburello. ¿Qué quedó de todo eso?",
}
INTRO = ("yo_intro", [(0.0, 8.45)])
CONVERSACION = [
    ("Q", "yo_suzuka", [(0.0, 6.0)]),
    ("A", "suzuka90", [(0.0, 23.64)]),
    ("Q", "yo_sabado", [(0.0, 4.2)]),
    ("A", "imola_sabado", [(0.0, 21.0)]),
    ("Q", "yo_domingo", [(0.0, 3.5)]),
    # se saltea la frase repetida "Esa mañana me junté con los pilotos…"
    ("A", "imola_domingo", [(0.0, 11.75), (17.1, 26.36)]),
]
CORRECCIONES = {"dejará": "dejara"}
GAP = 0.3  # silencio entre tramos de un mismo audio


def load_audio(name):
    ext = ".m4a" if name.startswith("yo_") else ".mp3"
    af = "highpass=f=80,afftdn=nf=-25,loudnorm=I=-17:TP=-2" if name.startswith("yo_") else "loudnorm=I=-17:TP=-2"
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", os.path.join(AUDIO_DIR, name + ext), "-af", af,
                          "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def clip_words(words, name, ranges):
    """Palabras con tiempos relativos al clip armado (tramos concatenados)."""
    out, off = [], 0.0
    for c0, c1 in ranges:
        for s, e, w in words[name]:
            if c0 - 0.05 <= s < c1:
                core = w.rstrip(".,?!")
                out.append([s - c0 + off, e - c0 + off, CORRECCIONES.get(core, core) + w[len(core):]])
        off += (c1 - c0) + GAP
    if name in TEXTOS:  # reemplazar por el texto corregido
        toks = TEXTOS[name].split()
        if len(toks) == len(out):
            out = [[s, e, tk] for (s, e, _), tk in zip(out, toks)]
        else:  # repartir proporcionalmente
            t0, t1 = out[0][0], out[-1][1]
            tot = sum(len(t) + 1 for t in toks)
            acc, new = 0, []
            for tk in toks:
                s = t0 + (t1 - t0) * acc / tot
                acc += len(tk) + 1
                new.append([s, t0 + (t1 - t0) * acc / tot, tk])
            out = new
    return out


def build():
    words = json.load(open(os.path.join(AUDIO_DIR, "palabras.json")))
    cache = {}

    def make(name, ranges):
        if name not in cache:
            cache[name] = load_audio(name)
        a = cache[name]
        parts = []
        for i, (c0, c1) in enumerate(ranges):
            if i:
                parts.append(np.zeros(int(GAP * SR), np.float32))
            parts.append(a[int(c0 * SR):int(c1 * SR)])
        pcm = np.concatenate(parts)
        mouth, slow = animar.mouth_track(pcm, SR, FPS)
        return {"pcm": pcm, "mouth": mouth, "slow": slow, "rms": mouth,
                "sents": voz.sentences(clip_words(words, name, ranges)), "clip_s": len(pcm) / SR}

    intro = make(*INTRO)
    intro.update(kind="I", who="Q", start=0.0, dur=0.8 + intro["clip_s"] + 0.8)
    scenes, t = [], intro["dur"]
    for who, name, ranges in CONVERSACION:
        sc = make(name, ranges)
        sc.update(kind=who, who=who, start=t, dur=LEAD + sc["clip_s"] + (A_TAIL if who == "A" else Q_TAIL))
        scenes.append(sc)
        t += sc["dur"]
    return intro, scenes, t + 5.0


def mix_audio(path, all_scenes, total):
    n = int(total * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(7)
    voice, fx = np.zeros(n), np.zeros(n)
    for sc in all_scenes:
        off = 0.8 if sc["kind"] == "I" else LEAD
        j = int((sc["start"] + off) * SR)
        voice[j:j + len(sc["pcm"])] += sc["pcm"][:max(0, n - j)]
        if sc["kind"] != "I":
            i0, wl = int(sc["start"] * SR), int(0.45 * SR)
            w = np.convolve(rng.standard_normal(wl), np.ones(30) / 30, mode="same")
            fx[i0:i0 + wl] += w * np.sin(np.linspace(0, np.pi, wl)) ** 2 * 0.2
    pad = np.zeros(n)
    for i, f in enumerate([110.0, 164.81, 220.0, 261.63, 329.63]):
        pad += np.sin(2 * np.pi * f * t) * (0.6 + 0.4 * np.sin(2 * np.pi * (0.05 + 0.017 * i) * t + i)) / (1 + i * 0.6)
    pad /= np.abs(pad).max()
    speaking = np.convolve((np.abs(voice) > 0.01).astype(float), np.ones(SR // 2) / (SR // 2), mode="same")
    duck = 1 - 0.7 * np.clip(speaking * 3, 0, 1)
    fade = np.minimum(1, t / 1.5) * np.minimum(1, (total - t) / 3)
    mix = voice * 0.95 + fx + pad * 0.12 * duck * fade
    mix /= max(1.0, np.abs(mix).max() / 0.97)
    data = (np.repeat(mix[:, None], 2, axis=1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes(data.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Entrevistador")
    ap.add_argument("--out", default=os.path.join(HERE, "entrevista_senna_animada.mp4"))
    ap.add_argument("--preview", type=float, nargs="*")
    args = ap.parse_args()

    base.draw_footer = voz.footer  # pie de página con aviso de IA
    A = base.load_assets(args.name)
    pup = {"A": animar.Puppet(A["A"]["big"], animar.SENNA_LM, seed=1),
           "Q": animar.Puppet(A["Q"]["big"], animar.ME_LM, seed=2)}
    s = A["A"]["big"].width / 1204
    m = A["Q"]["big"].width / 900
    av_box = {"A": tuple(int(v) for v in ((330 - 125) * s, (150 - 12) * s, (1130 - 125) * s, (950 - 12) * s)),
              "Q": tuple(int(v) for v in ((530 - 330) * m, (300 - 90) * m, (1030 - 330) * m, (800 - 90) * m))}
    intro, scenes, total = build()
    voz.A_LEAD = LEAD

    def frame(t):
        if t < intro["dur"]:
            sc, off = intro, 0.8
        elif t >= scenes[-1]["start"] + scenes[-1]["dur"]:
            sc, off = None, 0
        else:
            sc, off = next(x for x in scenes if x["start"] <= t < x["start"] + x["dur"]), LEAD
        A2 = {k: (dict(v) if isinstance(v, dict) else v) for k, v in A.items()}
        talk = sc["who"] if sc else None
        lvl = 0.0
        for who in ("A", "Q"):
            mo = sp = 0.0
            if who == talk:
                fi = int((t - sc["start"] - off) * FPS)
                if 0 <= fi < len(sc["mouth"]):
                    mo, sp = float(sc["mouth"][fi]), float(sc["slow"][fi])
                lvl = mo
            img = pup[who].render(t, mo, sp)
            A2[who]["big"] = img
            A2[who]["av"] = img.crop(av_box[who]).resize((230, 230))
        if sc is None:
            return voz.outro(A2, t - scenes[-1]["start"] - scenes[-1]["dur"])
        if sc["kind"] == "I":
            img = base.render_intro(A2, t, args.name)
            d = ImageDraw.Draw(img)
            voz.draw_karaoke(d, sc, t - 0.8, 70, 1530, W - 140)
            return img
        return voz.scene_frame(A2, sc, t - sc["start"], lvl)

    if args.preview:
        for p in args.preview:
            frame(p).save(args.out.replace(".mp4", f"_{p:.1f}.png"))
        print("total", round(total, 1), "escenas", [(x["kind"], round(x["start"], 1)) for x in scenes])
        return

    wav = args.out.replace(".mp4", "_audio.wav")
    mix_audio(wav, [intro] + scenes, total)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", wav,
                           "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
                           "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", args.out],
                          stdin=subprocess.PIPE)
    nf = int(total * FPS)
    for fi in range(nf):
        ff.stdin.write(frame(fi / FPS).tobytes())
        if fi % 300 == 0:
            print(f"frame {fi}/{nf}", flush=True)
    ff.stdin.close()
    ff.wait()
    os.remove(wav)
    print(f"Listo: {args.out} ({total:.1f}s)")


if __name__ == "__main__":
    main()
