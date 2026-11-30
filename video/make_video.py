"""Genera el video vertical (1080x1920) de la entrevista imaginaria con Ayrton Senna.

Uso:  python3 video/make_video.py [--name "TU NOMBRE"] [--out video/entrevista_senna.mp4]

Las respuestas de Senna son traducciones/paráfrasis de declaraciones reales suyas
(ver SCRIPT más abajo, cada una tiene su fuente).
"""
import argparse
import math
import os
import subprocess
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
W, H, FPS = 1080, 1920, 30

FONT_DIR = "/usr/share/fonts/opentype/inter"
F_BLACK = os.path.join(FONT_DIR, "InterDisplay-Black.otf")
F_BOLD = os.path.join(FONT_DIR, "InterDisplay-Bold.otf")
F_SEMI = os.path.join(FONT_DIR, "Inter-SemiBold.otf")
F_REG = os.path.join(FONT_DIR, "Inter-Regular.otf")
F_ITAL = os.path.join(FONT_DIR, "Inter-Italic.otf")

BG = (12, 12, 14)
YELLOW = (245, 196, 0)
GREEN = (0, 150, 70)
WHITE = (245, 245, 245)
GREY = (150, 150, 155)

# (quién habla, texto)  — "Q" = entrevistador, "A" = Senna
SCRIPT = [
    ("Q", "Ayrton, ¿qué se siente ir al límite?"),
    # Fuente: Senna sobre los límites, entrevistas de 1990 ("you think you have a limit...")
    ("A", "Uno cree que tiene un límite. Vas, lo tocás… y en ese momento pasa algo: de repente podés ir un poquito más allá."),
    ("Q", "¿Qué pasó en la clasificación de Mónaco 88?"),
    # Fuente: su relato de la pole de Mónaco 1988 (1,4 s más rápido que Prost)
    ("A", "De pronto me di cuenta de que ya no manejaba de forma consciente. Era puro instinto. Como estar en otra dimensión."),
    ("Q", "Te criticaban por ser demasiado agresivo."),
    # Fuente: entrevista con Jackie Stewart, 1990
    ("A", "Si ya no vas por un hueco que existe, dejás de ser un piloto de carreras."),
    ("Q", "¿Y qué te importaba fuera de la pista?"),
    # Fuente: frase atribuida a Senna; origen del Instituto Ayrton Senna
    ("A", "Los ricos no pueden vivir en una isla rodeada de pobreza. Todos respiramos el mismo aire. Hay que darle una oportunidad a todos."),
    ("Q", "Estoy arrancando mi emprendimiento. ¿Un consejo?"),
    # Fuente: su célebre frase "Seja quem você for..." (TV brasileña)
    ("A", "Seas quien seas, estés donde estés: tené mucha fuerza, mucha determinación, y hacé todo con amor y con fe. Un día llegás. De alguna manera, llegás."),
]

INTRO_S = 3.5
OUTRO_S = 4.5
TYPE_CPS = 28          # caracteres por segundo del tipeo
XFADE_S = 0.35


def font(path, size):
    return ImageFont.truetype(path, size)


def cover_crop(img, box, size):
    """Recorta box (l,t,r,b) y escala a size."""
    return img.crop(box).resize(size, Image.LANCZOS)


def rounded_mask(size, radius):
    m = Image.new("L", size, 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, size[0] - 1, size[1] - 1), radius, fill=255)
    return m


def circle_mask(d):
    m = Image.new("L", (d, d), 0)
    ImageDraw.Draw(m).ellipse((0, 0, d - 1, d - 1), fill=255)
    return m


def wrap(draw, text, fnt, max_w):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=fnt) <= max_w:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def ease(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- assets
def load_assets(name):
    senna = Image.open(os.path.join(HERE, "assets", "senna.jpg")).convert("RGB")
    me = Image.open(os.path.join(HERE, "assets", "entrevistador.jpg")).convert("RGB")

    PW, PH = 960, 1080  # cuadro principal
    # retratos "grandes" (un poco más grandes que el cuadro para el zoom lento)
    big = (int(PW * 1.08), int(PH * 1.08))
    senna_big = cover_crop(senna, (125, 12, 1329, 1367), big)
    me_big = cover_crop(me, (330, 90, 1230, 1103), big)

    # avatares chicos circulares
    senna_av = cover_crop(senna, (330, 150, 1130, 950), (230, 230))
    me_av = cover_crop(me, (530, 300, 1030, 800), (230, 230))

    # fondo: retrato de Senna muy desenfocado y oscuro
    bg = cover_crop(senna, (300, 0, 1154, 1380), (W, H)).filter(ImageFilter.GaussianBlur(60))
    bg = Image.blend(bg, Image.new("RGB", (W, H), BG), 0.82)

    return {
        "PW": PW, "PH": PH,
        "Q": {"big": me_big, "av": me_av, "label": name.upper(), "color": WHITE},
        "A": {"big": senna_big, "av": senna_av, "label": "AYRTON SENNA", "color": YELLOW},
        "bg": bg,
        "mask_main": rounded_mask((PW, PH), 44),
        "mask_av": circle_mask(230),
    }


# ---------------------------------------------------------------- timeline
def build_timeline():
    segs, t = [], INTRO_S
    for who, text in SCRIPT:
        type_s = len(text) / TYPE_CPS
        hold_s = 1.4 + len(text) / 22.0  # tiempo de lectura
        dur = 0.4 + type_s + hold_s
        segs.append({"who": who, "text": text, "start": t, "dur": dur, "type_s": type_s})
        t += dur
    return segs, t + OUTRO_S


# ---------------------------------------------------------------- dibujo
def draw_header(img, d):
    d.text((W // 2, 92), "ENTREVISTA IMAGINARIA", font=font(F_BLACK, 40), fill=WHITE, anchor="mm")
    # franja verde-amarilla tipo casco
    d.rectangle((W // 2 - 90, 128, W // 2 - 1, 134), fill=GREEN)
    d.rectangle((W // 2, 128, W // 2 + 89, 134), fill=YELLOW)


def draw_footer(d):
    d.text((W // 2, H - 70), "Recreación no oficial · respuestas basadas en declaraciones reales de Senna",
           font=font(F_REG, 24), fill=GREY, anchor="mm")


def portrait_frame(A, who, local_t, dur):
    """Retrato principal con zoom lento (Ken Burns)."""
    big = A[who]["big"]
    PW, PH = A["PW"], A["PH"]
    z = 1.0 + 0.07 * (local_t / max(dur, 0.01))  # 1.00 -> 1.07
    cw, ch = int(big.width / z), int(big.height / z)
    # el recorte nunca es más chico que el cuadro final
    cw, ch = max(cw, PW), max(ch, PH)
    l = (big.width - cw) // 2
    tp = (big.height - ch) // 2
    return big.crop((l, tp, l + cw, tp + ch)).resize((PW, PH), Image.BILINEAR)


def render_dialogue(A, seg, local_t, alpha_in):
    img = A["bg"].copy()
    d = ImageDraw.Draw(img)
    draw_header(img, d)

    PW, PH = A["PW"], A["PH"]
    px, py = (W - PW) // 2, 180
    who = seg["who"]
    other = "A" if who == "Q" else "Q"

    frame = portrait_frame(A, who, local_t, seg["dur"])
    # gradiente inferior para el nombre
    grad = Image.new("L", (1, PH))
    for y in range(PH):
        grad.putpixel((0, y), int(200 * max(0, (y - PH * 0.6) / (PH * 0.4)) ** 1.5))
    grad = grad.resize((PW, PH))
    frame = Image.composite(Image.new("RGB", (PW, PH), (0, 0, 0)), frame, grad)
    fd = ImageDraw.Draw(frame)
    col = A[who]["color"]
    fd.rectangle((48, PH - 120, 56, PH - 52), fill=col)
    fd.text((76, PH - 86), A[who]["label"], font=font(F_BLACK, 50), fill=WHITE, anchor="lm")

    if alpha_in < 1.0:
        under = img.crop((px, py, px + PW, py + PH))
        frame = Image.blend(under, frame, alpha_in)
    img.paste(frame, (px, py), A["mask_main"])

    # borde del cuadro con el color del que habla
    d.rounded_rectangle((px - 4, py - 4, px + PW + 3, py + PH + 3), 48, outline=col, width=5)

    # avatar del que escucha
    av = A[other]["av"]
    ax, ay = px + PW - 230 - 28, py + 28
    d.ellipse((ax - 6, ay - 6, ax + 236, ay + 236), fill=BG)
    img.paste(Image.blend(av, Image.new("RGB", av.size, BG), 0.25), (ax, ay), A["mask_av"])

    # ---- texto con tipeo
    ty = py + PH + 70
    tag = "PREGUNTA" if who == "Q" else "SENNA"
    d.text((px + 8, ty), tag, font=font(F_SEMI, 30), fill=col, anchor="lm")

    is_q = who == "Q"
    fnt = font(F_BOLD if is_q else F_SEMI, 54 if is_q else 50)
    text = seg["text"] if is_q else f"“{seg['text']}”"
    n = int(max(0.0, local_t - 0.4) * TYPE_CPS)
    lines = wrap(d, text, fnt, PW - 16)
    y, remaining = ty + 50, n
    for ln in lines:
        shown = ln[:max(0, remaining)]
        remaining -= len(ln) + 1
        d.text((px + 8, y), shown, font=fnt, fill=WHITE)
        y += int(fnt.size * 1.28)

    draw_footer(d)
    return img


def render_intro(A, t, name):
    img = A["bg"].copy()
    d = ImageDraw.Draw(img)
    k = ease(t / 0.8)
    # dos avatares grandes
    D = 330
    m = circle_mask(D)
    s_av = A["A"]["big"].resize((int(A["A"]["big"].width * D / 900), int(A["A"]["big"].height * D / 900)))
    s_av = s_av.crop(((s_av.width - D) // 2, int(s_av.height * 0.08), (s_av.width - D) // 2 + D, int(s_av.height * 0.08) + D))
    q_av = A["Q"]["big"].resize((int(A["Q"]["big"].width * D / 900), int(A["Q"]["big"].height * D / 900)))
    q_av = q_av.crop(((q_av.width - D) // 2, int(q_av.height * 0.12), (q_av.width - D) // 2 + D, int(q_av.height * 0.12) + D))
    off = int((1 - k) * 300)
    cy = 640
    lx, rx = W // 2 - D - 70 - off, W // 2 + 70 + off
    d.ellipse((lx - 8, cy - 8, lx + D + 8, cy + D + 8), outline=WHITE, width=6)
    d.ellipse((rx - 8, cy - 8, rx + D + 8, cy + D + 8), outline=YELLOW, width=6)
    img.paste(q_av, (lx, cy), m)
    img.paste(s_av, (rx, cy), m)
    d.text((W // 2, cy + D // 2), "×", font=font(F_BLACK, 90), fill=WHITE, anchor="mm")

    k2 = ease((t - 0.5) / 0.8)
    if k2 > 0:
        c = tuple(int(v * k2 + b * (1 - k2)) for v, b in zip(WHITE, BG))
        cyel = tuple(int(v * k2 + b * (1 - k2)) for v, b in zip(YELLOW, BG))
        d.text((W // 2, 1180), "ENTREVISTA IMAGINARIA", font=font(F_SEMI, 40), fill=c, anchor="mm")
        d.text((W // 2, 1270), "AYRTON SENNA", font=font(F_BLACK, 110), fill=cyel, anchor="mm")
        d.text((W // 2, 1370), "1960 – 1994", font=font(F_REG, 38), fill=c, anchor="mm")
        d.rectangle((W // 2 - 90, 1420, W // 2 - 1, 1426), fill=GREEN)
        d.rectangle((W // 2, 1420, W // 2 + 89, 1426), fill=YELLOW)
    draw_footer(d)
    return img


def render_outro(A, t):
    img = A["bg"].copy()
    d = ImageDraw.Draw(img)
    k = ease(t / 0.9)
    c = tuple(int(v * k + b * (1 - k)) for v, b in zip(WHITE, BG))
    cy = tuple(int(v * k + b * (1 - k)) for v, b in zip(YELLOW, BG))
    D = 420
    s = A["A"]["big"]
    s = s.resize((int(s.width * D / 900), int(s.height * D / 900)))
    s = s.crop(((s.width - D) // 2, int(s.height * 0.08), (s.width - D) // 2 + D, int(s.height * 0.08) + D))
    s = Image.blend(Image.new("RGB", s.size, BG), s, k)
    img.paste(s, ((W - D) // 2, 520), circle_mask(D))
    d.ellipse(((W - D) // 2 - 8, 512, (W + D) // 2 + 8, 520 + D + 8), outline=cy, width=6)
    d.text((W // 2, 1100), "Obrigado, Ayrton.", font=font(F_BLACK, 92), fill=cy, anchor="mm")
    d.text((W // 2, 1250), "Esta entrevista es una recreación ficticia.", font=font(F_SEMI, 36), fill=c, anchor="mm")
    d.text((W // 2, 1305), "Las respuestas están basadas en declaraciones", font=font(F_REG, 34), fill=c, anchor="mm")
    d.text((W // 2, 1352), "reales de Ayrton Senna. Sin afiliación con su", font=font(F_REG, 34), fill=c, anchor="mm")
    d.text((W // 2, 1399), "familia ni con el Instituto Ayrton Senna.", font=font(F_REG, 34), fill=c, anchor="mm")
    return img


# ---------------------------------------------------------------- audio
def make_audio(path, total_s, segs):
    sr = 44100
    n = int(total_s * sr)
    t = np.arange(n) / sr
    # pad ambiente suave (La menor con 9na) + leve modulación
    freqs = [110.0, 164.81, 220.0, 261.63, 329.63, 493.88]
    pad = np.zeros(n)
    for i, f in enumerate(freqs):
        lfo = 0.6 + 0.4 * np.sin(2 * np.pi * (0.05 + 0.017 * i) * t + i)
        pad += np.sin(2 * np.pi * f * t + 0.3 * np.sin(2 * np.pi * 0.2 * t)) * lfo / (1 + i * 0.6)
    pad /= np.max(np.abs(pad))
    env = np.minimum(1, t / 2.0) * np.minimum(1, (total_s - t) / 2.5)
    audio = pad * env * 0.16

    # "tecleo" suave mientras aparece el texto
    rng = np.random.default_rng(7)
    click_len = int(0.018 * sr)
    click_env = np.exp(-np.linspace(0, 9, click_len))
    for s in segs:
        start = s["start"] + 0.4
        for c in range(len(s["text"])):
            if s["text"][c] == " ":
                continue
            i0 = int((start + c / TYPE_CPS) * sr)
            if i0 + click_len >= n:
                break
            noise = rng.standard_normal(click_len)
            noise = np.convolve(noise, np.ones(4) / 4, mode="same")
            audio[i0:i0 + click_len] += noise * click_env * 0.035
        # "whoosh" en cada cambio de plano
        i0 = int(s["start"] * sr)
        wl = int(0.45 * sr)
        if i0 + wl < n:
            w = rng.standard_normal(wl)
            w = np.convolve(w, np.ones(30) / 30, mode="same")
            audio[i0:i0 + wl] += w * np.sin(np.linspace(0, np.pi, wl)) ** 2 * 0.25

    audio = np.clip(audio, -1, 1)
    data = (np.stack([audio, audio], axis=1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(data.tobytes())


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Entrevistador")
    ap.add_argument("--out", default=os.path.join(HERE, "entrevista_senna.mp4"))
    args = ap.parse_args()

    A = load_assets(args.name)
    segs, total = build_timeline()
    nframes = int(total * FPS)
    wav = args.out.replace(".mp4", "_audio.wav")
    make_audio(wav, total, segs)

    ff = subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", wav,
        "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart",
        args.out,
    ], stdin=subprocess.PIPE)

    for fi in range(nframes):
        t = fi / FPS
        if t < INTRO_S:
            img = render_intro(A, t, args.name)
        elif t >= segs[-1]["start"] + segs[-1]["dur"]:
            img = render_outro(A, t - (segs[-1]["start"] + segs[-1]["dur"]))
        else:
            seg = next(s for s in segs if s["start"] <= t < s["start"] + s["dur"])
            lt = t - seg["start"]
            img = render_dialogue(A, seg, lt, ease(lt / XFADE_S))
        ff.stdin.write(img.tobytes())
        if fi % 300 == 0:
            print(f"frame {fi}/{nframes}", flush=True)

    ff.stdin.close()
    ff.wait()
    os.remove(wav)
    print(f"Listo: {args.out} ({total:.1f}s)")


if __name__ == "__main__":
    main()
