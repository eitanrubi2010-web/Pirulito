"""Animación de dos personas de perfil dentro de una misma imagen (set de podcast):
mandíbula que rota desde la bisagra (cerca de la oreja), parpadeo, movimiento de
cabeza y respiración, todo con deformaciones locales para no mover el fondo.
"""
import math

import cv2
import numpy as np

# Coordenadas en assets/set_podcast.jpg (2000x1116). dir: +1 mira a la derecha, -1 a la izquierda
CARAS = {
    "Q": {"dir": +1, "hinge": (368, 402), "m_back": (460, 419), "m_front": (490, 416),
          "jaw": (372, 447), "chin": (481, 465), "eye": (450, 345, 26, 10),
          "head": (400, 330, 140, 178), "pivot": (395, 495), "torso": (385, 720, 250, 300)},
    "A": {"dir": -1, "hinge": (1676, 405), "m_back": (1583, 427), "m_front": (1550, 424),
          "jaw": (1648, 458), "chin": (1558, 473), "eye": (1588, 353, 24, 9),
          "head": (1638, 345, 140, 165), "pivot": (1640, 505), "torso": (1690, 790, 290, 330)},
}


def ss(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def side_dist(px, py, a, b):
    """Distancia con signo de (px,py) a la recta a->b (positivo = lado "abajo" en imagen)."""
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    n = math.hypot(dx, dy)
    d = ((px - ax) * dy - (py - ay) * dx) / n
    return d if dx < 0 else -d  # orientar para que "abajo" sea positivo


def soft_ellipse(xs, ys, cx, cy, rx, ry, feather):
    r = np.sqrt(((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2)
    return 1 - ss((r - 1) * min(rx, ry) / feather + 0.5)


class Cara:
    def __init__(self, img, c, seed):
        self.c = c
        H, W = img.shape[:2]
        s = c["dir"]
        hx, hy = c["hinge"]
        fx, fy = c["m_front"]
        bx_, by_ = c["m_back"]
        # --- región de mandíbula (ROI)
        xs_ = [hx, fx, c["chin"][0], c["jaw"][0]]
        ys_ = [hy, fy, c["chin"][1], c["jaw"][1]]
        x0, x1 = int(min(xs_) - 25), int(max(xs_) + 25)
        y0, y1 = int(min(ys_) - 30), int(max(ys_) + 35)
        self.roi = (x0, y0, x1, y1)
        ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        self.rxs, self.rys = xs, ys
        mid = ((bx_ + fx) / 2, (by_ + fy) / 2)
        below = np.vectorize(lambda px, py: side_dist(px, py, c["hinge"], mid))(xs, ys)
        along = np.abs(xs - fx)
        rw = 1.5 + 0.18 * along
        w = ss(below / rw + 0.5)
        under_jaw = np.vectorize(lambda px, py: side_dist(px, py, c["jaw"], c["chin"]))(xs, ys)
        w *= 1 - ss(under_jaw / 18 + 0.2)
        w *= 1 - ss((s * (xs - fx) - 5) / 10)
        w *= ss(s * (xs - hx) / 18)
        self.jaw_w = w.astype(np.float32)
        self.theta_max = s * 9.0 / math.hypot(fx - hx, fy - hy)
        # puntos de la línea de la boca (para dibujar el interior)
        self.mouth_line = np.array([(bx_ + (fx - bx_) * t, by_ + (fy - by_) * t - 0.6 * math.sin(math.pi * t))
                                    for t in np.linspace(0, 1, 8)], np.float32)

        # --- párpado
        ex, ey, ew, eh = c["eye"]
        ex0, ex1, ey0, ey1 = int(ex - ew), int(ex + ew), int(ey - eh * 1.6), int(ey + eh * 1.4)
        yy, xx = np.mgrid[ey0:ey1, ex0:ex1].astype(np.float32)
        r2 = ((xx - ex) / (ew * 0.48)) ** 2 + ((yy - ey) / (eh * 0.62)) ** 2
        ring = img[ey0:ey1, ex0:ex1][(r2 > 1.5) & (r2 < 3.5)].astype(np.float32)
        lum = ring.mean(axis=1)
        skin = np.median(ring[(lum >= np.percentile(lum, 35)) & (lum <= np.percentile(lum, 75))], axis=0)
        self.eye = {"roi": (ex0, ey0, ex1, ey1), "yy": yy, "skin": skin,
                    "ell": cv2.GaussianBlur((r2 <= 1).astype(np.float32), (0, 0), 1.6),
                    "top": ey - eh * 0.6, "bot": ey + eh * 0.55}

        # --- máscaras para cabeza y torso (ROI)
        def mask(cx, cy, rx, ry, feather):
            bx0, by0 = int(max(0, cx - rx - feather)), int(max(0, cy - ry - feather))
            bx1, by1 = int(min(W, cx + rx + feather)), int(min(H, cy + ry + feather))
            yy2, xx2 = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
            return (bx0, by0, bx1, by1), soft_ellipse(xx2, yy2, cx, cy, rx, ry, feather).astype(np.float32), xx2, yy2

        self.head = mask(*c["head"], 35)
        self.torso = mask(*c["torso"], 60)

        rng = np.random.default_rng(seed)
        t, self.blinks = 0.6 + rng.uniform(0, 1.5), []
        while t < 600:
            self.blinks.append(t)
            t += rng.uniform(2.3, 5.2)
        self.phase = rng.uniform(0, 10)

    def blink(self, t):
        for bt in self.blinks:
            if bt <= t < bt + 0.17:
                return math.sin(math.pi * (t - bt) / 0.17)
            if bt > t:
                break
        return 0.0

    # paso 1: boca y ojos (sobre la imagen sin mover)
    def paso_cara(self, out, t, mouth):
        c = self.c
        if mouth > 0.01:
            th = self.theta_max * mouth
            hx, hy = c["hinge"]
            x0, y0, x1, y1 = self.roi
            dx, dy = self.rxs - hx, self.rys - hy
            cs, sn = math.cos(th), math.sin(th)
            ddx = (dx * cs - dy * sn) - dx
            ddy = (dx * sn + dy * cs) - dy
            mx = self.rxs - ddx * self.jaw_w
            my = self.rys - ddy * self.jaw_w
            src = out[y0 - 40:y1 + 40, x0 - 40:x1 + 40]
            warped = cv2.remap(src, mx - (x0 - 40), my - (y0 - 40), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            # interior de la boca: entre la línea original y la línea rotada
            up = self.mouth_line
            d = up - np.array([hx, hy], np.float32)
            rot = np.stack([d[:, 0] * cs - d[:, 1] * sn, d[:, 0] * sn + d[:, 1] * cs], 1) - d
            # el labio inferior se mueve según el peso real de la mandíbula en ese punto
            wv = np.array([self.jaw_w[min(y1 - y0 - 1, int(py + 3 - y0)), min(x1 - x0 - 1, int(px - x0))]
                           for px, py in up], np.float32)[:, None]
            low = up + rot * wv
            poly = np.concatenate([up, low[::-1]]) - np.array([x0, y0], np.float32)
            m = np.zeros(warped.shape[:2], np.float32)
            cv2.fillPoly(m, [np.round(poly * 4).astype(np.int32)], 1.0, lineType=cv2.LINE_AA, shift=2)
            m = cv2.GaussianBlur(m, (0, 0), 1.1)[..., None] * 0.9
            warped = (warped * (1 - m) + np.array([45, 20, 20], np.float32) * m).astype(np.uint8)
            out[y0:y1, x0:x1] = warped
        b = self.blink(t)
        if b > 0.02:
            e = self.eye
            x0, y0, x1, y1 = e["roi"]
            edge = e["top"] + b * (e["bot"] - e["top"] + 1)
            m = (e["ell"] * ss((edge - e["yy"]) / 1.5))[..., None]
            roi = out[y0:y1, x0:x1].astype(np.float32)
            shade = 1 - 0.08 * ss((e["yy"] - c["eye"][1]) / 5)[..., None]
            roi = roi * (1 - m) + e["skin"] * shade * m
            out[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)

    # paso 2: desplazamiento de cabeza/torso (se suma al mapa global)
    def desplazamiento(self, mapx, mapy, t, mouth, speaking):
        p = self.phase
        rot = math.radians(1.1 * math.sin(0.7 * t + p) + 0.5 * math.sin(1.7 * t + 2 * p)
                           + speaking * 1.6 * math.sin(3.0 * t + p))
        tx = 2.5 * math.sin(0.5 * t + p) + speaking * 2.5 * math.sin(2.2 * t)
        ty = 1.5 * math.sin(1.2 * t + p) + speaking * (3.0 * math.sin(4.0 * t + p) + 2.0 * mouth)
        (x0, y0, x1, y1), m, xx, yy = self.head
        px, py = self.c["pivot"]
        cs, sn = math.cos(rot), math.sin(rot)
        dx, dy = xx - px, yy - py
        ddx = (dx * cs - dy * sn) - dx + tx
        ddy = (dx * sn + dy * cs) - dy + ty
        mapx[y0:y1, x0:x1] -= ddx * m
        mapy[y0:y1, x0:x1] -= ddy * m
        # respiración del torso
        (x0, y0, x1, y1), m, xx, yy = self.torso
        br = 1.8 * math.sin(2 * math.pi * t / 4.2 + p) + speaking * 1.0 * math.sin(2.6 * t)
        mapy[y0:y1, x0:x1] -= br * m
        mapx[y0:y1, x0:x1] -= 0.6 * tx * m


class Escena:
    def __init__(self, img_rgb):
        self.base = np.ascontiguousarray(img_rgb)
        H, W = self.base.shape[:2]
        ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
        self.xs, self.ys = xs, ys
        self.caras = {k: Cara(self.base, c, seed=i + 3) for i, (k, c) in enumerate(CARAS.items())}

    def render(self, t, estado):
        """estado: {who: (mouth, speaking)}"""
        out = self.base.copy()
        for k, cara in self.caras.items():
            cara.paso_cara(out, t, estado.get(k, (0, 0))[0])
        mapx, mapy = self.xs.copy(), self.ys.copy()
        for k, cara in self.caras.items():
            mo, sp = estado.get(k, (0, 0))
            cara.desplazamiento(mapx, mapy, t, mo, sp)
        return cv2.remap(out, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
