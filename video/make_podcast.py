"""Versión "set de podcast" 16:9: los dos sentados a la mesa, cuerpo entero, con las caras
animadas, la cámara que se acerca suave a quien habla y subtítulos sincronizados.

Uso:  python3 video/make_podcast.py [--name "TU NOMBRE"] [--preview 5 20]
Salida: video/entrevista_senna_podcast.mp4
"""
import argparse
import math
import os
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw

import animar_escena as ae
import make_entrevista_animada as ma
from make_video import BG, F_BLACK, F_REG, F_SEMI, GREEN, WHITE, YELLOW, font

HERE = os.path.dirname(os.path.abspath(__file__))
W, H, FPS = 1920, 1080, 30
GREY = (120, 120, 126)
OUTRO_S = 5.0

# cámara: (centro x, centro y, zoom) sobre la imagen 2000x1116
CAM = {"wide": (1000, 560, 1.0), "Q": (940, 565, 1.07), "A": (1060, 565, 1.07), "outro": (1250, 530, 1.18)}


def ease(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def static_overlay():
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    g = np.zeros((H, W, 4), np.uint8)
    yy = np.arange(H)[:, None]
    g[..., 3] = np.clip((yy - 700) / 380, 0, 1) ** 1.3 * 215
    g[..., 3] = np.maximum(g[..., 3], (np.clip((140 - yy) / 140, 0, 1) * 150).astype(np.uint8))
    ov = Image.alpha_composite(ov, Image.fromarray(g, "RGBA"))
    d = ImageDraw.Draw(ov)
    d.text((56, 52), "ENTREVISTA IMAGINARIA", font=font(F_BLACK, 30), fill=WHITE, anchor="lm")
    d.rectangle((56, 76, 125, 80), fill=GREEN)
    d.rectangle((126, 76, 195, 80), fill=YELLOW)
    f = font(F_SEMI, 22)
    txt = "VOZ DE SENNA GENERADA CON IA"
    tw = d.textlength(txt, font=f)
    d.rounded_rectangle((W - 56 - tw - 32, 34, W - 56, 72), 19, fill=(0, 0, 0, 200))
    d.text((W - 56 - tw - 16, 53), txt, font=f, fill=YELLOW, anchor="lm")
    d.text((W - 56, H - 26), "Recreación ficticia · basada en hechos reales", font=font(F_REG, 20),
           fill=(170, 170, 175, 255), anchor="rm")
    return ov


def karaoke(d, sc, at, cy, max_w=1500):
    sents = sc["sents"]
    idx = 0
    for i, s in enumerate(sents):
        if s[0][0] <= at + 0.05:
            idx = i
    words = sents[idx]
    fnt = font(F_SEMI, 46)
    sp = d.textlength(" ", font=fnt)
    lines, cur, cw = [], [], 0
    for wd in words:
        tw = d.textlength(wd[2], font=fnt)
        if cur and cw + sp + tw > max_w:
            lines.append((cur, cw))
            cur, cw = [], 0
        cw += (sp if cur else 0) + tw
        cur.append((wd, tw))
    lines.append((cur, cw))
    y = cy - (len(lines) - 1) * 30
    for ln, lw in lines:
        x = (W - lw) / 2
        for (s, e, w), tw in ln:
            c = WHITE if at >= e else (YELLOW if at >= s - 0.03 else (165, 165, 170))
            d.text((x + 2, y + 2), w, font=fnt, fill=(0, 0, 0, 160), anchor="lm")
            d.text((x, y), w, font=fnt, fill=c, anchor="lm")
            x += tw + sp
        y += 60


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Entrevistador")
    ap.add_argument("--out", default=os.path.join(HERE, "entrevista_senna_podcast.mp4"))
    ap.add_argument("--preview", type=float, nargs="*")
    args = ap.parse_args()

    img = np.asarray(Image.open(os.path.join(HERE, "assets", "set_podcast.jpg")).convert("RGB"))
    esc = ae.Escena(img)
    SH, SW = img.shape[:2]
    intro, scenes, _ = ma.build()
    end_talk = scenes[-1]["start"] + scenes[-1]["dur"]
    total = end_talk + OUTRO_S
    ov_static = static_overlay()
    labels = {"Q": (args.name.upper(), WHITE), "A": ("AYRTON SENNA", YELLOW)}

    def scene_at(t):
        if t < intro["dur"]:
            return intro, 0.8
        for x in scenes:
            if x["start"] <= t < x["start"] + x["dur"]:
                return x, ma.LEAD
        return None, 0

    def cam_target(t):
        sc, _ = scene_at(t)
        if sc is None:
            return CAM["outro"]
        if sc["kind"] == "I":
            return CAM["wide"]
        return CAM[sc["who"]]

    # trayectoria de cámara suavizada (precalculada)
    nf = int(total * FPS)
    cams, cur = [], np.array(CAM["wide"], float)
    for fi in range(nf):
        tgt = np.array(cam_target(fi / FPS), float)
        cur += (tgt - cur) * 0.035
        cams.append(cur.copy())

    def frame(fi):
        t = fi / FPS
        sc, off = scene_at(t)
        estado = {}
        if sc is not None:
            k = int((t - sc["start"] - off) * FPS)
            if 0 <= k < len(sc["mouth"]):
                estado[sc["who"]] = (float(sc["mouth"][k]), float(sc["slow"][k]))
        scene = esc.render(t, estado)

        cx, cy, z = cams[fi]
        cx += 6 * math.sin(t * 0.21)
        cy += 4 * math.sin(t * 0.17)
        cw = (SH * W / H) / z
        ch = SH / z
        x0 = min(max(cx - cw / 2, 0), SW - cw)
        y0 = min(max(cy - ch / 2, 0), SH - ch)
        s = W / cw
        M = np.array([[s, 0, -x0 * s], [0, s, -y0 * s]], np.float32)
        fr = cv2.warpAffine(scene, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        im = Image.fromarray(fr).convert("RGBA")

        if sc is None:  # cierre
            k = ease((t - end_talk) / 1.2)
            im = Image.alpha_composite(im, Image.new("RGBA", (W, H), (*BG, int(170 * k))))
            d = ImageDraw.Draw(im)
            col = lambda c: (*c, int(255 * k))
            d.text((W // 2, 400), "Obrigado, Ayrton.", font=font(F_BLACK, 110), fill=col(YELLOW), anchor="mm")
            d.text((W // 2, 490), "1960 – 1994", font=font(F_REG, 40), fill=col(WHITE), anchor="mm")
            for i, ln in enumerate(["Esta entrevista es una recreación ficticia. La voz de Senna fue generada con",
                                    "inteligencia artificial. Contenido no oficial, sin afiliación con su familia",
                                    "ni con el Instituto Ayrton Senna."]):
                d.text((W // 2, 610 + i * 48), ln, font=font(F_SEMI if i == 0 else F_REG, 34), fill=col(WHITE),
                       anchor="mm")
            return im.convert("RGB")

        im = Image.alpha_composite(im, ov_static)
        d = ImageDraw.Draw(im)
        if sc["kind"] == "I":
            k = ease((t - 0.3) / 0.9)
            d.text((985, 170), "AYRTON SENNA", font=font(F_BLACK, 78), fill=(*YELLOW, int(255 * k)), anchor="mm")
            d.text((985, 232), "1960 – 1994", font=font(F_REG, 34), fill=(*WHITE, int(255 * k)), anchor="mm")
        # nombre de quien habla
        name, col = labels[sc["who"]]
        lt = t - sc["start"]
        a = int(255 * ease(lt / 0.4))
        f = font(F_BLACK, 30)
        tw = d.textlength(name, font=f)
        d.rectangle(((W - tw) / 2 - 22, 862, (W - tw) / 2 - 16, 892), fill=(*col, a))
        d.text(((W - tw) / 2 + 2, 877), name, font=f, fill=(*WHITE, a), anchor="lm")
        karaoke(d, sc, t - sc["start"] - off, 950)
        return im.convert("RGB")

    if args.preview:
        for p in args.preview:
            frame(int(p * FPS)).save(args.out.replace(".mp4", f"_{p:.1f}.png"))
        print("total", round(total, 1))
        return

    wav = args.out.replace(".mp4", "_audio.wav")
    ma.mix_audio(wav, [intro] + scenes, total)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", wav,
                           "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
                           "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", args.out],
                          stdin=subprocess.PIPE)
    for fi in range(nf):
        ff.stdin.write(frame(fi).tobytes())
        if fi % 300 == 0:
            print(f"frame {fi}/{nf}", flush=True)
    ff.stdin.close()
    ff.wait()
    os.remove(wav)
    print(f"Listo: {args.out} ({total:.1f}s)")


if __name__ == "__main__":
    main()
