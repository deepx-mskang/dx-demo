"""Balloon Pop — drawing. Everything the game holds, drawn onto the camera frame.

The playfield is x in [0, 16/9], y in [0, 1]; one playfield unit is the frame
height in pixels (`S`). Text goes through `TextCache`: Pretendard rendered once
per (text, size, colour) by Pillow and alpha-blended, because cv2.putText has no
real font and Pillow every frame would cost more than the whole game.
"""
import math
import os
from collections import OrderedDict

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:          # the HUD falls back to cv2's Hershey font
    Image = None

# BGR
PALETTE = {
    "red": (60, 60, 235), "orange": (40, 150, 255), "yellow": (40, 220, 255), "green": (90, 200, 70),
    "blue": (230, 120, 40), "purple": (200, 70, 160), "pink": (180, 110, 255), "cyan": (220, 210, 40),
    "gold": (40, 195, 255), "black": (40, 40, 40), "white": (245, 245, 245),
}
BRAND_BLUE = (196, 81, 10)          # DEEPX primary, RGB 10 81 196
ELECTRIC = (255, 75, 43)            # the bright end of the brand gradient
FONT_DIRS = (
    os.path.expanduser("~/dx-launcher/assets/fonts"),
    "/usr/share/fonts/opentype/pretendard", "/usr/share/fonts/truetype/pretendard",
)


def _font_path(weight="ExtraBold"):
    for d in FONT_DIRS:
        p = os.path.join(d, f"Pretendard-{weight}.otf")
        if os.path.isfile(p):
            return p
    return None


def shade(c, f):
    return tuple(int(max(0, min(255, v * f))) for v in c)


def lighten(c, f):
    return tuple(int(v + (255 - v) * f) for v in c)


_SOLID = {}


def _solid(shape, color):
    """A cached image of one colour (allocating a full frame every call cost ~8 ms)."""
    key = (shape, color)
    if key not in _SOLID:
        if len(_SOLID) > 32:
            _SOLID.clear()
        _SOLID[key] = np.full(shape, color, np.uint8)
    return _SOLID[key]


def blend_rect(img, x0, y0, x1, y1, color, alpha):
    h, w = img.shape[:2]
    x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(w, int(x1)), min(h, int(y1))
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    cv2.addWeighted(roi, 1 - alpha, _solid(roi.shape, tuple(color)), alpha, 0, dst=roi)


class TextCache:
    def __init__(self, cap=400):
        self.cap = cap
        self.items = OrderedDict()
        self.fonts = {}
        # No Pillow -> no font path, so every caller takes its cv2 fallback (the kiosk's
        # home button checks only `path`).
        self.path = _font_path() if Image is not None else None

    def _font(self, size):
        if size not in self.fonts:
            self.fonts[size] = ImageFont.truetype(self.path, size)
        return self.fonts[size]

    def sprite(self, text, size, color, stroke=0):
        key = (text, size, color, stroke)
        if key in self.items:
            self.items.move_to_end(key)
            return self.items[key]
        font = self._font(size)
        x0, y0, x1, y1 = font.getbbox(text, stroke_width=stroke)
        im = Image.new("RGBA", (x1 - x0 + 4, y1 - y0 + 4), (0, 0, 0, 0))
        ImageDraw.Draw(im).text((2 - x0, 2 - y0), text, font=font, fill=color[::-1] + (255,),
                                stroke_width=stroke, stroke_fill=(10, 14, 40, 255))
        arr = np.asarray(im)
        spr = (arr[:, :, 2::-1].astype(np.float32), arr[:, :, 3:4].astype(np.float32) / 255.0)
        self.items[key] = spr
        if len(self.items) > self.cap:
            self.items.popitem(last=False)
        return spr

    def draw(self, img, text, x, y, size, color=(255, 255, 255), anchor="lt", stroke=0, alpha=1.0):
        """anchor: two letters, horizontal l/c/r + vertical t/m/b."""
        if self.path is None or Image is None:
            scale = size / 30
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, 2)
            ox = {"l": 0, "c": -tw // 2, "r": -tw}[anchor[0]]
            oy = {"t": th, "m": th // 2, "b": 0}[anchor[1]]
            cv2.putText(img, text, (int(x + ox), int(y + oy)), cv2.FONT_HERSHEY_DUPLEX, scale, color, 2, cv2.LINE_AA)
            return
        rgb, a = self.sprite(text, size, color, stroke)
        sh, sw = a.shape[:2]
        x = int(x - {"l": 0, "c": sw / 2, "r": sw}[anchor[0]])
        y = int(y - {"t": 0, "m": sh / 2, "b": sh}[anchor[1]])
        h, w = img.shape[:2]
        ix0, iy0, ix1, iy1 = max(0, x), max(0, y), min(w, x + sw), min(h, y + sh)
        if ix1 <= ix0 or iy1 <= iy0:
            return
        roi = img[iy0:iy1, ix0:ix1].astype(np.float32)
        sa = a[iy0 - y:iy1 - y, ix0 - x:ix1 - x] * alpha
        sr = rgb[iy0 - y:iy1 - y, ix0 - x:ix1 - x]
        img[iy0:iy1, ix0:ix1] = (roi * (1 - sa) + sr * sa).astype(np.uint8)


class Renderer:
    def __init__(self, width, height):
        self.W, self.H = width, height
        self.S = height                     # pixels per playfield unit
        self.text = TextCache()
        self.u = height / 720.0             # UI scale vs a 720p frame

    def px(self, x, y):
        return int(x * self.S), int(y * self.S)

    # ── things ─────────────────────────────────────────────────────────
    def balloon(self, img, b, t):
        x, y = b.pos(t)
        cx, cy = self.px(x, y)
        r = max(4, int(b.r * self.S))
        ry = int(r * 1.18)
        base = PALETTE.get(b.color, (200, 200, 200))
        # string and knot
        pts = [(cx + int(4 * math.sin(t * 6 + i)), cy + ry + i * r // 5) for i in range(8)]
        cv2.polylines(img, [np.array(pts, np.int32)], False, (210, 210, 210), 1, cv2.LINE_AA)
        cv2.fillConvexPoly(img, np.array([(cx, cy + ry - 2), (cx - r // 6, cy + ry + r // 5),
                                          (cx + r // 6, cy + ry + r // 5)], np.int32), shade(base, 0.8), cv2.LINE_AA)
        if b.kind == "bomb":
            cv2.circle(img, (cx, cy), r, (35, 35, 35), -1, cv2.LINE_AA)
            cv2.circle(img, (cx - r // 3, cy - r // 3), max(2, r // 4), (110, 110, 110), -1, cv2.LINE_AA)
            fx, fy = cx + r // 2, cy - r - r // 3
            cv2.line(img, (cx + r // 4, cy - r + 2), (fx, fy), (90, 160, 200), 2, cv2.LINE_AA)
            spark = (40, 200, 255) if int(t * 10) % 2 else (40, 90, 255)
            cv2.circle(img, (fx, fy), max(3, r // 4), spark, -1, cv2.LINE_AA)
            self.text.draw(img, "!", cx, cy, max(14, int(r * 1.1)), (60, 60, 255), "cm")
            return
        cv2.ellipse(img, (cx, cy), (r, ry), 0, 0, 360, base, -1, cv2.LINE_AA)
        cv2.ellipse(img, (cx, cy), (r, ry), 0, 0, 360, shade(base, 0.6), 2, cv2.LINE_AA)
        cv2.ellipse(img, (cx - r // 3, cy - ry // 3), (max(2, r // 4), max(3, ry // 3)), -25, 0, 360,
                    lighten(base, 0.65), -1, cv2.LINE_AA)
        if b.kind == "gold":
            self._star(img, cx, cy + r // 8, int(r * 0.55), (255, 255, 255))
        elif b.kind == "clock":
            cv2.ellipse(img, (cx, cy), (r, ry), 0, 0, 360, BRAND_BLUE, 3, cv2.LINE_AA)
            cv2.circle(img, (cx, cy), int(r * 0.55), BRAND_BLUE, 2, cv2.LINE_AA)
            cv2.line(img, (cx, cy), (cx, cy - int(r * 0.4)), BRAND_BLUE, 2, cv2.LINE_AA)
            cv2.line(img, (cx, cy), (cx + int(r * 0.3), cy), BRAND_BLUE, 2, cv2.LINE_AA)
            self.text.draw(img, "+3s", cx, cy + ry + 4, max(12, r // 2), BRAND_BLUE, "ct", stroke=2)

    def _star(self, img, cx, cy, r, color):
        pts = []
        for i in range(10):
            a = -math.pi / 2 + i * math.pi / 5
            rr = r if i % 2 == 0 else r * 0.45
            pts.append((cx + int(rr * math.cos(a)), cy + int(rr * math.sin(a))))
        cv2.fillPoly(img, [np.array(pts, np.int32)], color, cv2.LINE_AA)

    def boss(self, img, boss, t, hands):
        cx, cy = self.px(boss.x, boss.y)
        r = int(boss.r * self.S * (0.75 + 0.25 * boss.hp / boss.max_hp))
        ry = int(r * 1.12)
        body = {1: (200, 60, 170), 2: (60, 60, 230), 3: (40, 40, 40)}.get(boss.stage, (200, 60, 170))
        if boss.hit_flash > 0:
            body = lighten(body, 0.6)
        # aura
        cv2.ellipse(img, (cx, cy), (r + 10, ry + 10), 0, 0, 360, ELECTRIC, 3, cv2.LINE_AA)
        cv2.ellipse(img, (cx, cy), (r, ry), 0, 0, 360, body, -1, cv2.LINE_AA)
        cv2.ellipse(img, (cx, cy), (r, ry), 0, 0, 360, shade(body, 0.55), 3, cv2.LINE_AA)
        cv2.ellipse(img, (cx - r // 3, cy - ry // 2), (r // 5, ry // 4), -25, 0, 360, lighten(body, 0.6), -1, cv2.LINE_AA)
        # crown
        cw, ch = int(r * 0.9), int(r * 0.45)
        top = cy - ry - ch // 3
        crown = [(cx - cw // 2, top + ch), (cx - cw // 2, top + ch // 4), (cx - cw // 4, top + ch * 2 // 3),
                 (cx, top), (cx + cw // 4, top + ch * 2 // 3), (cx + cw // 2, top + ch // 4), (cx + cw // 2, top + ch)]
        cv2.fillPoly(img, [np.array(crown, np.int32)], (40, 200, 255), cv2.LINE_AA)
        # eyes follow the nearest hand
        look = (0.0, 0.0)
        if hands:
            hx, hy = min(hands, key=lambda h: (h[0] - boss.x) ** 2 + (h[1] - boss.y) ** 2)
            d = math.hypot(hx - boss.x, hy - boss.y) or 1
            look = ((hx - boss.x) / d, (hy - boss.y) / d)
        for side in (-1, 1):
            ex, ey = cx + side * r // 3, cy - r // 6
            cv2.ellipse(img, (ex, ey), (r // 6, r // 5), 0, 0, 360, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, (ex + int(look[0] * r / 14), ey + int(look[1] * r / 12)), r // 11, (20, 20, 20), -1, cv2.LINE_AA)
            # angry brows: low on the inside, high on the outside
            cv2.line(img, (ex - side * r // 6, ey - r // 6), (ex + side * r // 6, ey - r // 3), (20, 20, 20), max(2, r // 16), cv2.LINE_AA)
        cv2.ellipse(img, (cx, cy + r // 3), (r // 4, r // 9), 0, 180, 360, (20, 20, 20), max(2, r // 22), cv2.LINE_AA)

    def pops(self, img, pops, t):
        for p in pops:
            f = (t - p.t) / 0.9
            cx, cy = self.px(p.x, p.y)
            col = PALETTE.get(p.color, (255, 255, 255))
            n = 16 if p.big else 10
            spread = (0.22 if p.big else 0.09) * self.S * min(1.0, f * 2.2)
            for i in range(n):
                a = i * math.tau / n + p.t * 7
                q = (cx + int(spread * math.cos(a)), cy + int(spread * math.sin(a)))
                cv2.circle(img, q, max(2, int((1 - f) * (7 if p.big else 5) * self.u)), lighten(col, 0.2), -1, cv2.LINE_AA)
            label = f"+{p.points}" if p.points > 0 else str(p.points)
            colr = (80, 255, 120) if p.points > 0 else (60, 60, 255)
            self.text.draw(img, label, cx, cy - int(f * 60 * self.u), int((44 if p.big else 30) * self.u),
                           colr, "cm", stroke=3, alpha=max(0.0, 1 - f))

    def hands(self, img, hands, t):
        for i, (x, y) in enumerate(hands):
            cx, cy = self.px(x, y)
            r = int((14 + 3 * math.sin(t * 8 + i)) * self.u)
            cv2.circle(img, (cx, cy), r + int(8 * self.u), ELECTRIC, 2, cv2.LINE_AA)
            cv2.circle(img, (cx, cy), r, (255, 230, 120), -1, cv2.LINE_AA)
            cv2.circle(img, (cx, cy), max(2, r // 2), (255, 255, 255), -1, cv2.LINE_AA)

    # ── screen layers ──────────────────────────────────────────────────
    def hud(self, img, g, fps, quit_hint=True):
        u, W = self.u, self.W
        blend_rect(img, 0, 0, W, int(64 * u), (40, 14, 6), 0.65)
        self.text.draw(img, f"STAGE {max(1, g.stage)}/3", int(20 * u), int(32 * u), int(30 * u), (255, 255, 255), "lm")
        self.text.draw(img, f"SCORE {g.score:,}", W // 2, int(32 * u), int(36 * u), (40, 220, 255), "cm")
        if g.phase in ("PLAY", "BOSS"):
            total = g.spec.seconds if g.phase == "PLAY" else g.spec.boss_seconds
            f = max(0.0, min(1.0, g.time_left / total))
            x0, x1, y0 = W - int(300 * u), W - int(24 * u), int(22 * u)
            cv2.rectangle(img, (x0, y0), (x1, y0 + int(20 * u)), (90, 60, 40), -1)
            cv2.rectangle(img, (x0, y0), (x0 + int((x1 - x0) * f), y0 + int(20 * u)),
                          (60, 60, 235) if f < 0.25 else (255, 160, 60), -1)
            self.text.draw(img, f"{max(0, math.ceil(g.time_left))}s", x0 - int(10 * u), int(32 * u), int(26 * u),
                           (255, 255, 255), "rm")
        if g.combo >= 2:     # below the boss bar while a boss is up
            cy = int((178 if g.boss is not None else 88) * u)
            self.text.draw(img, f"COMBO x{g.combo}", W // 2, cy, int(34 * u), (80, 255, 120), "cm", stroke=3)
        if g.boss is not None:
            bw = int(560 * u)
            x0, y0 = W // 2 - bw // 2, int(120 * u)
            cv2.rectangle(img, (x0 - 2, y0 - 2), (x0 + bw + 2, y0 + int(18 * u) + 2), (30, 20, 20), -1)
            cv2.rectangle(img, (x0, y0), (x0 + int(bw * g.boss.hp / g.boss.max_hp), y0 + int(18 * u)), (80, 40, 230), -1)
            self.text.draw(img, f"BOSS  {g.boss.hp}/{g.boss.max_hp}", W // 2, y0 - int(6 * u), int(24 * u),
                           (255, 255, 255), "cb", stroke=2)
        footer = f"Built by an AI agent  ·  yolo26n-pose on DEEPX DX-M1 NPU  ·  {fps:.0f} fps"
        blend_rect(img, 0, self.H - int(40 * u), W, self.H, (40, 14, 6), 0.55)
        self.text.draw(img, footer, int(20 * u), self.H - int(20 * u), int(20 * u), (230, 230, 230), "lm")
        if quit_hint:     # in the kiosk the Back-to-start button sits here instead
            self.text.draw(img, "Q / ESC  quit", W - int(20 * u), self.H - int(20 * u), int(20 * u), (180, 180, 180), "rm")

    def _hazard_band(self, img, y0, h, t):
        """A strip of warning tape in the brand blue, scrolling sideways."""
        W = self.W
        y0, y1 = max(0, y0), min(self.H, y0 + h)
        if y1 <= y0:
            return
        blend_rect(img, 0, y0, W, y1, (40, 12, 4), 0.7)
        band = img[y0:y1]
        hh = y1 - y0
        step = hh * 2                          # one blue slant + one gap
        off = int(t * 6 * hh) % step
        for x in range(-step + off, W + hh, step):
            poly = np.array([(x, hh), (x + hh, 0), (x + 2 * hh, 0), (x + hh, hh)], np.int32)
            cv2.fillConvexPoly(band, poly, ELECTRIC, cv2.LINE_AA)
        cv2.line(img, (0, y0), (W, y0), (255, 255, 255), max(1, hh // 12), cv2.LINE_AA)
        cv2.line(img, (0, y1 - 1), (W, y1 - 1), (255, 255, 255), max(1, hh // 12), cv2.LINE_AA)

    def boss_warning(self, img, g, since):
        """The BOSS_WARN screen: tape bands, a red edge pulse and a blinking BOSS!."""
        u, W, H = self.u, self.W, self.H
        # red pulse round the screen edge (4 strips, not a full-frame tint)
        a = 0.25 + 0.30 * (0.5 + 0.5 * math.sin(since * math.tau * 3))
        e = int(26 * u)
        for x0, y0, x1, y1 in ((0, 0, W, e), (0, H - e, W, H), (0, e, e, H - e), (W - e, e, W, H - e)):
            blend_rect(img, x0, y0, x1, y1, (40, 40, 230), a)
        cy = H // 2
        blend_rect(img, 0, cy - int(150 * u), W, cy + int(150 * u), (40, 12, 4), 0.55)
        bh = int(34 * u)
        self._hazard_band(img, cy - int(150 * u) - bh, bh, since)
        self._hazard_band(img, cy + int(150 * u), bh, since)
        self.text.draw(img, "WARNING", W // 2, cy - int(105 * u), int(34 * u), (40, 220, 255), "cm", stroke=3)
        hot = int(since * 6) % 2 == 0
        self.text.draw(img, "BOSS!", W // 2, cy - int(15 * u), int(130 * u),
                       (60, 60, 255) if hot else (255, 255, 255), "cm", stroke=7)
        sub = {1: "Hit it again and again to pop it!",
               2: "Hit it again and again  ·  it calls minion balloons!",
               3: "Final boss  ·  it teleports and calls bombs!"}.get(g.stage, "Hit it again and again!")
        self.text.draw(img, f"BOSS HP {g.spec.boss_hp}", W // 2, cy + int(78 * u), int(34 * u), (80, 255, 120), "cm", stroke=3)
        self.text.draw(img, sub, W // 2, cy + int(122 * u), int(30 * u), (255, 255, 255), "cm", stroke=2)

    def overlay(self, img, g):
        u, W, H = self.u, self.W, self.H
        since = g.t - g.phase_t
        if g.phase == "READY":
            blend_rect(img, 0, 0, W, H, (40, 12, 4), 0.45)
            self.text.draw(img, "BALLOON POP", W // 2, H // 2 - int(90 * u), int(110 * u), (40, 220, 255), "cm", stroke=6)
            self.text.draw(img, "Raise your hand to start!", W // 2, H // 2 + int(20 * u), int(46 * u),
                           (255, 255, 255), "cm", stroke=3)
            self.text.draw(img, "Pop balloons with your hands  ·  avoid the bombs  ·  beat 3 bosses",
                           W // 2, H // 2 + int(80 * u), int(28 * u), (230, 230, 230), "cm", stroke=2)
            if g.ready_hold > 0:
                f = min(1.0, g.ready_hold / 0.8)
                cv2.ellipse(img, (W // 2, H // 2 + int(160 * u)), (int(34 * u), int(34 * u)), -90, 0, int(360 * f),
                            (80, 255, 120), int(8 * u), cv2.LINE_AA)
        elif g.phase == "STAGE_INTRO":
            blend_rect(img, 0, H // 2 - int(110 * u), W, H // 2 + int(110 * u), (40, 12, 4), 0.55)
            self.text.draw(img, f"STAGE {g.stage}", W // 2, H // 2 - int(30 * u), int(100 * u), (255, 255, 255), "cm", stroke=6)
            sub = {1: "Warm up!", 2: "Faster  ·  bombs appear!", 3: "Final stage  ·  the boss can teleport!"}[g.stage]
            self.text.draw(img, sub, W // 2, H // 2 + int(55 * u), int(38 * u), (40, 220, 255), "cm", stroke=3)
            n = max(1, 3 - int(since / (2.5 / 3)))
            self.text.draw(img, str(n), W // 2, H // 2 + int(160 * u), int(60 * u), (80, 255, 120), "cm", stroke=4)
        elif g.phase == "BOSS_WARN":
            self.boss_warning(img, g, since)
        elif g.phase == "STAGE_CLEAR":
            blend_rect(img, 0, H // 2 - int(100 * u), W, H // 2 + int(100 * u), (40, 12, 4), 0.55)
            good = g.message == "BOSS DEFEATED"
            self.text.draw(img, "BOSS DEFEATED!" if good else "BOSS ESCAPED", W // 2, H // 2 - int(20 * u), int(84 * u),
                           (80, 255, 120) if good else (60, 160, 255), "cm", stroke=6)
            nxt = "Next stage is harder..." if g.stage < 3 else "Let's see your score!"
            self.text.draw(img, nxt, W // 2, H // 2 + int(60 * u), int(36 * u), (255, 255, 255), "cm", stroke=3)
        elif g.phase == "RESULT":
            blend_rect(img, 0, 0, W, H, (40, 12, 4), 0.6)
            self.text.draw(img, "FINAL SCORE", W // 2, H // 2 - int(170 * u), int(48 * u), (255, 255, 255), "cm", stroke=3)
            self.text.draw(img, f"{g.score:,}", W // 2, H // 2 - int(80 * u), int(120 * u), (40, 220, 255), "cm", stroke=6)
            self.text.draw(img, f"RANK  {g.rank()}", W // 2, H // 2 + int(30 * u), int(64 * u), (80, 255, 120), "cm", stroke=4)
            stats = f"Balloons {g.popped}   ·   Bosses {g.boss_defeated}/3   ·   Best combo x{g.best_combo}   ·   Bombs {g.bombs_hit}"
            self.text.draw(img, stats, W // 2, H // 2 + int(110 * u), int(30 * u), (255, 255, 255), "cm", stroke=2)
            self.text.draw(img, "Raise your hand to play again in a moment", W // 2, H // 2 + int(170 * u), int(26 * u),
                           (200, 200, 200), "cm", stroke=2)
