"""Animación de retratos tipo "marioneta digital": boca sincronizada con el audio,
parpadeo y movimiento de cabeza. Trabaja sobre la imagen "big" de make_video.load_assets.
"""
import math

import cv2
import numpy as np
from PIL import Image

# Puntos de la cara en coordenadas de la imagen ORIGINAL
#   eyes: (centro x, centro y, ancho, alto)   mouth: (centro x, línea entre labios y, ancho)
SENNA_LM = {"eyes": [(604, 626, 122, 40), (840, 626, 122, 40)], "mouth": (725, 905, 214), "chin": 1078, "open": 0.19,
            "box": (125, 12, 1329, 1367)}
ME_LM = {"eyes": [(715, 522, 72, 30), (853, 526, 62, 28)], "mouth": (785, 662, 108), "chin": 775, "open": 0.22,
         "box": (330, 90, 1230, 1103)}


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


class Puppet:
    def __init__(self, big_img, lm, seed=0):
        self.base = np.ascontiguousarray(np.asarray(big_img.convert("RGB")))
        h, w = self.base.shape[:2]
        l, t, r, b = lm["box"]
        s = w / (r - l)
        tb = lambda x, y: ((x - l) * s, (y - t) * s)

        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        self.xs, self.ys = xs, ys

        # --- mandíbula
        cx, my = tb(lm["mouth"][0], lm["mouth"][1])
        mw = lm["mouth"][2] * s
        chin = tb(0, lm["chin"])[1]
        self.cx, self.my, self.mw, self.chin = cx, my, mw, chin
        self.max_open = lm.get("open", 0.17) * mw
        wx = np.exp(-0.5 * ((xs - cx) / (0.6 * mw)) ** 2)
        # la transición es nítida entre los labios y suave hacia las mejillas (sin "costura")
        rw = 5 + 1.1 * mw * smoothstep((np.abs(xs - cx) - 0.38 * mw) / (0.35 * mw))
        ry = smoothstep((ys - (my - rw * 0.5)) / rw) * (1 - smoothstep((ys - chin) / (0.45 * (chin - my))))
        self.jaw_w = (wx * ry).astype(np.float32)

        # --- ojos: párpado dibujado con la piel de arriba del ojo
        self.eyes = []
        for ex, ey, ew, eh in lm["eyes"]:
            ex, ey = tb(ex, ey)
            ew, eh = ew * s, eh * s
            x0, x1 = int(ex - ew * 0.75), int(ex + ew * 0.75)
            y0, y1 = int(ey - eh * 1.1), int(ey + eh * 0.9)
            top, bot = ey - eh * 0.6, ey + eh * 0.55
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            # piel del párpado: tono claro del anillo alrededor del ojo
            r2 = ((xx - ex) / (ew * 0.6)) ** 2 + ((yy - ey) / (eh * 0.85)) ** 2
            ring = self.base[y0:y1, x0:x1][(r2 > 1.3) & (r2 < 3.0)].astype(np.float32)
            lum = ring.mean(axis=1)
            skin = np.median(ring[lum >= np.percentile(lum, 80)], axis=0)
            shade = 1 - 0.10 * smoothstep((yy - ey) / (eh * 0.6)) - 0.05 * smoothstep((ey - yy) / eh)
            lid = skin[None, None, :] * shade[..., None]
            ell = (((xx - ex) / (ew * 0.6)) ** 2 + ((yy - ey) / (eh * 0.85)) ** 2) <= 1
            ell = cv2.GaussianBlur(ell.astype(np.float32), (0, 0), max(1.0, eh * 0.15))
            self.eyes.append({"roi": (x0, y0, x1, y1), "lid": lid, "ell": ell, "yy": yy,
                              "top": top, "bot": bot, "ex": ex, "ew": ew, "eh": eh})

        self.pivot = (cx, chin + 0.3 * (chin - my))
        rng = np.random.default_rng(seed)
        t, self.blinks = 0.8 + rng.uniform(0, 1.5), []
        while t < 600:
            self.blinks.append(t)
            t += rng.uniform(2.2, 5.0)
        self.phase = rng.uniform(0, 10)

    def blink_amount(self, t):
        for bt in self.blinks:
            if bt <= t < bt + 0.17:
                return math.sin(math.pi * (t - bt) / 0.17)
            if bt > t:
                break
        return 0.0

    def render(self, t, mouth=0.0, speaking=0.0):
        """mouth: 0..1 apertura; speaking: 0..1 energía lenta (más gesto al hablar)."""
        b = self.blink_amount(t)
        dy = mouth * self.max_open
        map_y = self.ys - dy * self.jaw_w
        out = cv2.remap(self.base, self.xs, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        # interior de la boca
        if dy > 1.2:
            cx, my, mw = self.cx, self.my, self.mw
            ax, ay = mw * 0.4 * (0.85 + 0.15 * mouth), dy * 0.5
            x0, x1 = int(cx - ax - 8), int(cx + ax + 8)
            y0, y1 = int(my - 6), int(my + dy + 8)
            roi = out[y0:y1, x0:x1].astype(np.float32)
            m = np.zeros(roi.shape[:2], np.float32)
            cv2.ellipse(m, (int(cx - x0), int(my + ay - y0)), (int(ax), max(1, int(ay))), 0, 0, 360, 1.0, -1)
            m = cv2.GaussianBlur(m, (0, 0), max(1.0, ay * 0.25))[..., None] * 0.92
            col = np.array([48, 18, 20], np.float32)
            # leve brillo de dientes arriba cuando abre mucho
            if dy > 10:
                tm = np.zeros(roi.shape[:2], np.float32)
                cv2.ellipse(tm, (int(cx - x0), int(my - y0 + 2)), (int(ax * 0.7), max(1, int(ay * 0.35))),
                            0, 0, 180, 1.0, -1)
                tm = cv2.GaussianBlur(tm, (0, 0), 2)[..., None] * 0.45 * min(1, (dy - 10) / 10)
            else:
                tm = 0
            roi = roi * (1 - m) + col * m
            roi = roi * (1 - tm) + np.array([215, 205, 195], np.float32) * tm
            out[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)

        # parpadeo: el párpado baja desde arriba del ojo
        if b > 0.02:
            for e in self.eyes:
                x0, y0, x1, y1 = e["roi"]
                edge = e["top"] + b * (e["bot"] - e["top"] + 2)
                m = e["ell"] * smoothstep((edge - e["yy"]) / 3.0)
                roi = out[y0:y1, x0:x1].astype(np.float32)
                roi = roi * (1 - m[..., None]) + e["lid"] * m[..., None]
                out[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)
                if b > 0.5:
                    ov = out.copy()
                    cv2.ellipse(ov, (int(e["ex"]), int(edge - e["eh"] * 0.35)), (int(e["ew"] * 0.45), int(e["eh"] * 0.35)),
                                0, 15, 165, (40, 28, 25), 2, cv2.LINE_AA)
                    a = (b - 0.5) / 0.5 * 0.7
                    out = cv2.addWeighted(ov, a, out, 1 - a, 0)

        # movimiento de cabeza (respiración, balanceo, asentir al hablar)
        p = self.phase
        rot = 0.9 * math.sin(0.7 * t + p) + 0.5 * math.sin(1.9 * t + 2 * p) + speaking * 1.2 * math.sin(3.1 * t + p)
        tx = 5 * math.sin(0.45 * t + p) + speaking * 4 * math.sin(2.3 * t)
        ty = 3 * math.sin(1.3 * t + p) + speaking * (6 * math.sin(4.2 * t + p) + 4 * mouth)
        sc = 1 + 0.006 * math.sin(1.1 * t + p)
        M = cv2.getRotationMatrix2D(self.pivot, rot, sc)
        M[0, 2] += tx
        M[1, 2] += ty
        out = cv2.warpAffine(out, M, (out.shape[1], out.shape[0]), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT)
        return Image.fromarray(out)


def mouth_track(pcm, sr, fps):
    """Apertura de boca por cuadro a partir del volumen del audio."""
    hop = sr // fps
    n = int(math.ceil(len(pcm) / hop))
    rms = np.array([np.sqrt(np.mean(pcm[max(0, i * hop - hop // 2):i * hop + hop + hop // 2] ** 2) + 1e-12)
                    for i in range(n)])
    ref = np.percentile(rms[rms > rms.max() * 0.05], 90) if np.any(rms > 0) else 1
    x = np.clip((rms / ref - 0.2) / 0.75, 0, 1) ** 1.15
    out, v = np.zeros(n), 0.0
    for i, xi in enumerate(x):
        v += (xi - v) * (0.7 if xi > v else 0.5)
        out[i] = v
    # energía lenta para gestos de cabeza
    slow = np.convolve(out, np.ones(int(fps * 0.8)) / int(fps * 0.8), mode="same")
    return out, np.clip(slow * 1.8, 0, 1)
