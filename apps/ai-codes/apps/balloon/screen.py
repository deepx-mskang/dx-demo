"""Full-screen OpenCV windows that fill the screen with or without a window manager."""
import os
import re
import subprocess

import cv2


def screen_size(default=(1920, 1080)):
    """The X screen's size in pixels (xdpyinfo), or `default`."""
    if not os.environ.get("DISPLAY"):
        return default
    try:
        out = subprocess.run(["xdpyinfo"], capture_output=True, text=True, timeout=3).stdout
        m = re.search(r"dimensions:\s+(\d+)x(\d+)", out)
        if m:
            return int(m.group(1)), int(m.group(2))
    except (OSError, subprocess.SubprocessError):
        pass
    return default


def make_fullscreen(name, create=cv2.namedWindow, resize=cv2.resizeWindow, move=cv2.moveWindow):
    """Ask for full screen (what a window manager honours) and also size the window
    to the screen at (0, 0) (what works when there is no window manager at all)."""
    create(name, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
    w, h = screen_size()
    resize(name, w, h)
    move(name, 0, 0)
    cv2.setWindowProperty(name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)


def fullscreen_frame(frame, size):
    """Scale the rendered frame to the display, preserving its aspect ratio."""
    width, height = size
    src_height, src_width = frame.shape[:2]
    if (src_width, src_height) == size:
        return frame

    scale = min(width / src_width, height / src_height)
    scaled_width = min(width, round(src_width * scale))
    scaled_height = min(height, round(src_height * scale))
    resized = cv2.resize(frame, (scaled_width, scaled_height), interpolation=cv2.INTER_LINEAR)
    horizontal = width - scaled_width
    vertical = height - scaled_height
    if not horizontal and not vertical:
        return resized
    return cv2.copyMakeBorder(
        resized, vertical // 2, vertical - vertical // 2,
        horizontal // 2, horizontal - horizontal // 2, cv2.BORDER_CONSTANT,
    )
