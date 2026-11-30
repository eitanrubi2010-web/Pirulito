"""Entrevista con voz: preguntas en pantalla + respuestas de Senna con los audios
de ElevenLabs (assets/audio) y subtítulos sincronizados palabra por palabra.

Uso:  python3 video/make_entrevista_voz.py [--name "TU NOMBRE"]
Salida: video/entrevista_senna_voz.mp4
"""
import argparse
import json
import os
import subprocess
import wave

import numpy as np
from PIL import Image, ImageDraw

import make_video as base
from make_video import (BG, FPS, GREEN, GREY, H, W, WHITE, YELLOW, F_BLACK, F_BOLD,
                        F_REG, F_SEMI, circle_mask, ease, font, wrap)

HERE = base.HERE
AUDIO_DIR = os.path.join(HERE, "assets", "audio")
SR = 44100

# Pregunta (texto en pantalla) -> respuesta (audio, desde, hasta en segundos)
CONVERSACION = [
    ("Suzuka, 1990. Chocaste a Prost en la primera curva. ¿Fue a propósito?",
     ("suzuka90", 0.0, 23.64)),
    ("Imola, 1994. El sábado muere Roland Ratzenberger. ¿Qué hiciste?",
     ("imola_sabado", 0.0, 7.55)),
    ("¿Y por qué no te bajaste del auto?",
     ("imola_sabado", 7.6, 21.0)),
    ("Domingo 1 de mayo. Curva Tamburello. ¿Qué pasó?",
     ("imola_domingo", 0.0, 11.75)),
    ("¿Qué cambió después de vos?",
     ("imola_domingo", 17.1, 26.36)),
]
CORRECCIONES = {"dejará": "dejara"}

INTRO_S, OUTRO_S = 3.5, 5.0
TYPE_CPS = 26
A_LEAD, A_TAIL = 0.45, 0.9
FOOTER = "Recreación ficticia · voz de Senna generada con IA · basada en hechos reales"


# ---------------------------------------------------------------- datos
def load_audio(name):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", os.path.join(AUDIO_DIR, name + ".mp3"),
                          "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def sentences(words):
    out, cur = [], []
    for w in words:
        cur.append(w)
        if w[2].endswith((".", "?", "!")):
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def build(name):
    words_all = json.load(open(os.path.join(AUDIO_DIR, "palabras.json")))
    audios = {k: load_audio(k) for k in {a[0] for _, a in CONVERSACION}}
    scenes, t = [], INTRO_S
    for q, (clip, c0, c1) in CONVERSACION:
        dur = 0.4 + len(q) / TYPE_CPS + 1.1 + len(q) / 30
        scenes.append({"kind": "Q", "text": q, "start": t, "dur": dur})
        t += dur
        ws = [[s - c0, e - c0, CORRECCIONES.get(w, w)] for s, e, w in words_all[clip] if c0 - 0.05 <= s < c1]
        for w in ws:
            w[2] = CORRECCIONES.get(w[2].rstrip(".,"), w[2].rstrip(".,")) + w[2][len(w[2].rstrip(".,")):]
        pcm = audios[clip][int(c0 * SR):int(c1 * SR)]
        # envolvente RMS por cuadro para animar el "habla"
        hop = SR // FPS
        rms = np.array([np.sqrt(np.mean(pcm[i:i + hop] ** 2) + 1e-9) for i in range(0, len(pcm), hop)])
        rms = np.clip(rms / (np.percentile(rms, 95) + 1e-9), 0, 1)
        clip_s = len(pcm) / SR
        scenes.append({"kind": "A", "start": t, "dur": A_LEAD + clip_s + A_TAIL, "pcm": pcm,
                       "rms": rms, "sents": sentences(ws), "clip_s": clip_s})
        t += A_LEAD + clip_s + A_TAIL
    return scenes, t + OUTRO_S


# ---------------------------------------------------------------- dibujo
def header(d):
    d.text((W // 2, 80), "ENTREVISTA IMAGINARIA", font=font(F_BLACK, 40), fill=WHITE, anchor="mm")
    d.rectangle((W // 2 - 90, 114, W // 2 - 1, 119), fill=GREEN)
    d.rectangle((W // 2, 114, W // 2 + 89, 119), fill=YELLOW)


def footer(d):
    d.text((W // 2, H - 70), FOOTER, font=font(F_REG, 24), fill=GREY, anchor="mm")


def ai_badge(d, x, y):
    f = font(F_SEMI, 24)
    txt = "VOZ GENERADA CON IA"
    tw = d.textlength(txt, font=f)
    d.rounded_rectangle((x, y, x + tw + 32, y + 42), 21, fill=(0, 0, 0))
    d.text((x + 16, y + 21), txt, font=f, fill=YELLOW, anchor="lm")


def scene_frame(A, sc, lt, level):
    img = A["bg"].copy()
    d = ImageDraw.Draw(img)
    header(d)
    PW, PH = A["PW"], A["PH"]
    px, py = (W - PW) // 2, 160
    who = sc["kind"]
    other = "A" if who == "Q" else "Q"
    col = A[who]["color"]

    fr = base.portrait_frame(A, who, lt, sc["dur"])
    grad = A.setdefault("_grad", Image.linear_gradient("L").resize((PW, PH)).point(
        lambda v: int(210 * max(0, (v / 255 - 0.6) / 0.4) ** 1.5)))
    fr = Image.composite(Image.new("RGB", (PW, PH)), fr, grad)
    fd = ImageDraw.Draw(fr)
    fd.rectangle((48, PH - 120, 56, PH - 52), fill=col)
    lf = font(F_BLACK, 50)
    fd.text((76, PH - 86), A[who]["label"], font=lf, fill=WHITE, anchor="lm")
    if who == "A" or level > 0:
        # barras de audio que siguen la voz
        bx = 76 + fd.textlength(A[who]["label"], font=lf) + 30
        for i, k in enumerate((0.55, 1.0, 0.75, 0.9, 0.5)):
            h = 8 + int(52 * level * k * (0.75 + 0.25 * np.sin(lt * 17 + i * 1.9)))
            fd.rounded_rectangle((bx + i * 16, PH - 86 - h // 2, bx + i * 16 + 9, PH - 86 + h // 2), 4, fill=col)
    if who == "A":
        ai_badge(fd, 40, 36)

    a = ease(lt / 0.35)
    if a < 1:
        fr = Image.blend(img.crop((px, py, px + PW, py + PH)), fr, a)
    img.paste(fr, (px, py), A["mask_main"])
    bw = 5 + int(7 * level)
    d.rounded_rectangle((px - bw, py - bw, px + PW + bw - 1, py + PH + bw - 1), 44 + bw, outline=col, width=bw)

    av = A[other]["av"]
    ax, ay = px + PW - 258, py + 28
    d.ellipse((ax - 6, ay - 6, ax + 236, ay + 236), fill=BG)
    img.paste(Image.blend(av, Image.new("RGB", av.size, BG), 0.25), (ax, ay), A["mask_av"])

    ty = py + PH + 66
    d.text((px + 8, ty), "PREGUNTA" if who == "Q" else "SENNA", font=font(F_SEMI, 30), fill=col, anchor="lm")
    if "sents" not in sc:
        fnt = font(F_BOLD, 56)
        n = int(max(0.0, lt - 0.4) * TYPE_CPS)
        y, rem = ty + 50, n
        for ln in wrap(d, sc["text"], fnt, PW - 16):
            d.text((px + 8, y), ln[:max(0, rem)], font=fnt, fill=WHITE)
            rem -= len(ln) + 1
            y += int(56 * 1.28)
    else:
        draw_karaoke(d, sc, lt - A_LEAD, px + 8, ty + 50, PW - 16)
    footer(d)
    return img


def draw_karaoke(d, sc, at, x, y, max_w):
    sents = sc["sents"]
    idx = 0
    for i, s in enumerate(sents):
        if s[0][0] <= at + 0.05:
            idx = i
    words = sents[idx]
    fnt = font(F_SEMI, 52)
    sp = d.textlength(" ", font=fnt)
    cx, cy = x, y
    for s, e, w in words:
        tw = d.textlength(w, font=fnt)
        if cx + tw > x + max_w:
            cx, cy = x, cy + int(52 * 1.3)
        if at >= e:
            c = WHITE
        elif at >= s - 0.03:
            c = YELLOW
        else:
            c = (90, 90, 96)
        d.text((cx, cy), w, font=fnt, fill=c)
        cx += tw + sp


def outro(A, t):
    img = A["bg"].copy()
    d = ImageDraw.Draw(img)
    k = ease(t / 0.9)
    mix = lambda c: tuple(int(v * k + b * (1 - k)) for v, b in zip(c, BG))
    D = 400
    s = A["A"]["big"]
    s = s.resize((int(s.width * D / 900), int(s.height * D / 900)))
    s = s.crop(((s.width - D) // 2, int(s.height * 0.08), (s.width - D) // 2 + D, int(s.height * 0.08) + D))
    img.paste(Image.blend(Image.new("RGB", s.size, BG), s, k), ((W - D) // 2, 470), circle_mask(D))
    d.ellipse(((W - D) // 2 - 8, 462, (W + D) // 2 + 8, 470 + D + 8), outline=mix(YELLOW), width=6)
    d.text((W // 2, 1010), "Obrigado, Ayrton.", font=font(F_BLACK, 92), fill=mix(YELLOW), anchor="mm")
    d.text((W // 2, 1100), "1960 – 1994", font=font(F_REG, 38), fill=mix(WHITE), anchor="mm")
    lines = ["Esta entrevista es una recreación ficticia.",
             "La voz de Senna fue generada con inteligencia",
             "artificial. Contenido no oficial, sin afiliación",
             "con su familia ni con el Instituto Ayrton Senna."]
    for i, ln in enumerate(lines):
        d.text((W // 2, 1230 + i * 50), ln, font=font(F_SEMI if i == 0 else F_REG, 34), fill=mix(WHITE), anchor="mm")
    return img


# ---------------------------------------------------------------- audio
def mix_audio(path, scenes, total):
    n = int(total * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(7)
    voice = np.zeros(n)
    fx = np.zeros(n)
    for sc in scenes:
        i0 = int(sc["start"] * SR)
        wl = int(0.45 * SR)
        w = np.convolve(rng.standard_normal(wl), np.ones(30) / 30, mode="same")
        fx[i0:i0 + wl] += w * np.sin(np.linspace(0, np.pi, wl)) ** 2 * 0.22
        if sc["kind"] == "A":
            j = int((sc["start"] + A_LEAD) * SR)
            voice[j:j + len(sc["pcm"])] += sc["pcm"][:max(0, n - j)]
        else:
            cl = int(0.018 * SR)
            env = np.exp(-np.linspace(0, 9, cl))
            for c, ch in enumerate(sc["text"]):
                if ch == " ":
                    continue
                k = int((sc["start"] + 0.4 + c / TYPE_CPS) * SR)
                fx[k:k + cl] += np.convolve(rng.standard_normal(cl), np.ones(4) / 4, mode="same") * env * 0.03
    # pad ambiente con "ducking" cuando habla Senna
    pad = np.zeros(n)
    for i, f in enumerate([110.0, 164.81, 220.0, 261.63, 329.63]):
        lfo = 0.6 + 0.4 * np.sin(2 * np.pi * (0.05 + 0.017 * i) * t + i)
        pad += np.sin(2 * np.pi * f * t) * lfo / (1 + i * 0.6)
    pad /= np.abs(pad).max()
    speaking = np.convolve((np.abs(voice) > 0.01).astype(float), np.ones(SR // 2) / (SR // 2), mode="same")
    duck = 1 - 0.65 * np.clip(speaking * 3, 0, 1)
    fade = np.minimum(1, t / 2) * np.minimum(1, (total - t) / 3)
    mix = voice * 0.95 + fx + pad * 0.13 * duck * fade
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
    ap.add_argument("--out", default=os.path.join(HERE, "entrevista_senna_voz.mp4"))
    ap.add_argument("--preview", type=float, nargs="*", help="solo guarda PNGs en esos segundos")
    args = ap.parse_args()

    A = base.load_assets(args.name)
    scenes, total = build(args.name)

    def frame(t):
        if t < INTRO_S:
            return base.render_intro(A, t, args.name)
        if t >= scenes[-1]["start"] + scenes[-1]["dur"]:
            return outro(A, t - scenes[-1]["start"] - scenes[-1]["dur"])
        sc = next(s for s in scenes if s["start"] <= t < s["start"] + s["dur"])
        lt = t - sc["start"]
        lvl = 0.0
        if sc["kind"] == "A":
            fi = int((lt - A_LEAD) * FPS)
            if 0 <= fi < len(sc["rms"]):
                lvl = float(sc["rms"][fi])
        return scene_frame(A, sc, lt, lvl)

    if args.preview:
        for p in args.preview:
            frame(p).save(args.out.replace(".mp4", f"_{p:.1f}.png"))
        print("total", total)
        return

    wav = args.out.replace(".mp4", "_audio.wav")
    mix_audio(wav, scenes, total)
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
