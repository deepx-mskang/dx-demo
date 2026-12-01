#!/usr/bin/env python3
"""Run an agent-built showcase app full screen, without touching its code.

The squat and stretching apps are exactly what dx-agent-dev generated: they open a
quarter-screen "Output" window. At a booth the game has to fill the screen, so this
wrapper patches OpenCV before the app imports it, then runs the app's own script:

- every window it creates fills the screen, and its resize / move calls are ignored;
- frames are scaled to the screen here (cv2.resize is multi-threaded; left to it,
  HighGUI's GTK window rescales every frame on one core);
- the camera opens at 1280x720 MJPG and keeps the driver's buffering (see _Capture);
- a "Back to start" button is drawn on every frame (home_button.py): a click or
  the H key quits the app the way its own ESC does, and the kiosk page goes home.

    kiosk_run.py <app dir> <script.py> [app args...]
"""
import os
import runpy
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "apps", "balloon"))   # screen.py, render.py (fonts)
sys.path.insert(0, HERE)                                     # home_button.py
from screen import make_fullscreen, screen_size  # noqa: E402
from home_button import HomeButton               # noqa: E402

_orig_named = cv2.namedWindow
_orig_show = cv2.imshow
_orig_resize = cv2.resizeWindow
_orig_move = cv2.moveWindow
_orig_wait = cv2.waitKey
_orig_prop = cv2.getWindowProperty
_SCREEN = screen_size()
_made = set()
HOME = HomeButton()


def _fullscreen(name):
    if name in _made:
        return
    _made.add(name)
    make_fullscreen(name, create=_orig_named, resize=_orig_resize, move=_orig_move)
    HOME.attach(name)


def named_window(name, flags=None):
    _fullscreen(name)


def imshow(name, img):
    _fullscreen(name)
    if img is not None:
        if (img.shape[1], img.shape[0]) != _SCREEN:
            h, w = img.shape[:2]
            s = min(_SCREEN[0] / w, _SCREEN[1] / h)
            img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_LINEAR)
        else:
            img = img.copy()          # never draw on the app's own frame
        HOME.draw(img)
    _orig_show(name, img)


def wait_key(delay=0):
    k = _orig_wait(delay)
    HOME.key(k & 0xFF if k >= 0 else k)
    # the button was pressed: answer as if ESC had been hit, so the app quits by its
    # own path (closing the camera, the NPU and its output files)
    return 27 if HOME.pressed else k


def get_window_property(name, prop):
    # The apps quit when the window reports "not visible" (their close-button check).
    # A frameless full-screen window has no close button, and with no window manager
    # GTK reports 0 at once, which ended the game after its first frame; Q / ESC,
    # the Back-to-start button and the launcher's Stop still end it.
    if prop == cv2.WND_PROP_VISIBLE and name in _made:
        return 1.0
    return _orig_prop(name, prop)


CAMERA_SIZE = (int(os.environ.get("AI_CODES_CAM_W", 1280)), int(os.environ.get("AI_CODES_CAM_H", 720)))


class _Capture(cv2.VideoCapture):
    """Camera fixes for the booth, without touching the apps:
    - open the camera at 1280x720 MJPG: the apps leave it at the driver default,
      which on the booth's QHD camera is 2560x1440 — every frame is then drawn and
      shown at four times the pixels (~8 fps);
    - ignore the 1-frame buffer request, which halves a UVC camera to 15 fps."""

    def __init__(self, *args, **kwargs):
        cam = args and (isinstance(args[0], int) or (isinstance(args[0], str) and args[0].isdigit()))
        if cam and len(args) == 1 and not kwargs:
            # V4L2 directly: the default (GStreamer) pipeline cannot be re-sized after opening
            args = (int(args[0]), cv2.CAP_V4L2)
        super().__init__(*args, **kwargs)
        if cam and self.isOpened():
            super().set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            super().set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_SIZE[0])
            super().set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_SIZE[1])
            super().set(cv2.CAP_PROP_FPS, 30)

    def set(self, prop, value):
        if prop == cv2.CAP_PROP_BUFFERSIZE:
            return True
        return super().set(prop, value)


cv2.namedWindow = named_window
cv2.imshow = imshow
cv2.waitKey = wait_key
cv2.getWindowProperty = get_window_property
cv2.resizeWindow = lambda *a, **k: None
cv2.moveWindow = lambda *a, **k: None
cv2.VideoCapture = _Capture

if len(sys.argv) < 3:
    sys.exit(__doc__)
app_dir, script = os.path.abspath(sys.argv[1]), sys.argv[2]
os.chdir(app_dir)
sys.path.insert(0, app_dir)
sys.argv = [script] + sys.argv[3:]
runpy.run_path(os.path.join(app_dir, script), run_name="__main__")
