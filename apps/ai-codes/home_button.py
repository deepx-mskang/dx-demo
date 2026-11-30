"""The "Back to start" button drawn inside a running demo app.

The kiosk server starts each app with AI_CODES_HOME_FLAG set to a file path. The
button (a click / touch on it, or the H key) writes that file and asks the app to
quit; the server sees the file once the app has exited and the page goes back to
its start screen instead of the prompt it came from. Without the variable (an app
run on its own) there is no button.
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "apps", "balloon"))
try:
    from render import TextCache
except Exception:          # the label falls back to cv2's own font
    TextCache = None

LABELS = {"ko": "처음으로", "ja": "最初に戻る", "zh": "返回首页", "zh-tw": "回到首頁", "en": "Back to start"}
FILL = (255, 75, 43)       # BGR of the brand's electric blue (RGB 43 75 255)


class HomeButton:
    def __init__(self, flag_path=None, lang=None):
        self.flag = flag_path if flag_path is not None else os.environ.get("AI_CODES_HOME_FLAG")
        lang = (lang or os.environ.get("AI_CODES_LANG") or "en").replace("_", "-").lower()
        # zh / zh-tw (Simplified / Taiwan Traditional), else the language without its region
        self.label = LABELS.get(lang) or LABELS.get(lang.split("-")[0], LABELS["en"])
        self.rect = None
        self.pressed = False
        self.text = TextCache() if TextCache is not None else None

    @property
    def enabled(self):
        return bool(self.flag)

    def press(self):
        if self.pressed or not self.enabled:
            return
        self.pressed = True
        try:
            with open(self.flag, "w") as f:
                f.write("home\n")
        except OSError:
            pass

    def key(self, k):
        """Feed a cv2.waitKey() result; H / h presses the button."""
        if k in (ord("h"), ord("H")):
            self.press()

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and self.rect:
            x0, y0, x1, y1 = self.rect
            if x0 <= x <= x1 and y0 <= y <= y1:
                self.press()

    def attach(self, window):
        if self.enabled:
            cv2.setMouseCallback(window, self.on_mouse)

    def draw(self, img, right_margin=0.07, bottom_margin=0.03):
        """Bottom right of `img` (clear of the apps' own right-edge gauges)."""
        if not self.enabled:
            return
        h, w = img.shape[:2]
        bh = max(28, int(h * 0.062))
        size = int(bh * 0.42)
        if self.text is not None and self.text.path:
            tw = self.text.sprite(self.label, size, (255, 255, 255))[1].shape[1]
        else:
            tw = cv2.getTextSize(self.label, cv2.FONT_HERSHEY_DUPLEX, size / 30, 2)[0][0]
        icon = int(bh * 0.42)
        bw = int(tw + icon + bh * 0.95)
        x1 = int(w * (1 - right_margin))
        y1 = int(h * (1 - bottom_margin))
        x0, y0 = x1 - bw, y1 - bh
        self.rect = (x0, y0, x1, y1)
        r = bh // 2
        overlay = img[y0:y1, x0:x1].copy()
        cv2.rectangle(overlay, (r, 0), (bw - r, bh), FILL, -1)
        cv2.circle(overlay, (r, r), r, FILL, -1, cv2.LINE_AA)
        cv2.circle(overlay, (bw - r, r), r, FILL, -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.88, img[y0:y1, x0:x1], 0.12, 0, dst=img[y0:y1, x0:x1])
        # a white outline so it reads on any camera picture
        cv2.ellipse(img, (x0 + r, y0 + r), (r, r), 0, 90, 270, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.ellipse(img, (x1 - r, y0 + r), (r, r), 0, -90, 90, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.line(img, (x0 + r, y0), (x1 - r, y0), (255, 255, 255), 2, cv2.LINE_AA)
        cv2.line(img, (x0 + r, y1 - 1), (x1 - r, y1 - 1), (255, 255, 255), 2, cv2.LINE_AA)
        # house icon
        cx, cy = x0 + int(bh * 0.55), y0 + bh // 2
        s = icon // 2
        roof = np.array([(cx - s, cy - 1), (cx, cy - s - 2), (cx + s, cy - 1)], np.int32)
        cv2.polylines(img, [roof], False, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.rectangle(img, (cx - int(s * 0.7), cy - 1), (cx + int(s * 0.7), cy + s), (255, 255, 255), 3, cv2.LINE_AA)
        tx = cx + s + int(bh * 0.25)
        if self.text is not None and self.text.path:
            self.text.draw(img, self.label, tx, cy, size, (255, 255, 255), "lm")
        else:
            cv2.putText(img, self.label, (tx, cy + size // 3), cv2.FONT_HERSHEY_DUPLEX, size / 30,
                        (255, 255, 255), 2, cv2.LINE_AA)
