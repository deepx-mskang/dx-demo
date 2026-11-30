"""Close the AI Studio kiosk on Escape while its X11 window has focus."""
import ctypes
import os
import re
import signal
import subprocess
import sys
import time


def properties(*args):
    return subprocess.run(
        ["xprop", *args], capture_output=True, text=True, check=False,
    ).stdout


def kiosk_windows(browser_pid):
    for window in re.findall(r"0x[0-9a-f]+", properties("-root", "_NET_CLIENT_LIST")):
        text = properties("-id", window, "_NET_WM_PID")
        if text.rpartition("=")[2].strip() == str(browser_pid):
            yield int(window, 16)


def watch(browser_pid):
    x11 = ctypes.CDLL("libX11.so.6")
    x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
    x11.XOpenDisplay.restype = ctypes.c_void_p
    x11.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    x11.XKeysymToKeycode.restype = ctypes.c_ubyte
    x11.XGrabKey.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_uint, ctypes.c_ulong,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    x11.XSync.argtypes = [ctypes.c_void_p, ctypes.c_int]
    x11.XPending.argtypes = [ctypes.c_void_p]
    x11.XNextEvent.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
    error_handler_type = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
    x11.XSetErrorHandler.argtypes = [error_handler_type]

    @error_handler_type
    def ignore_window_race(_display, _error):
        # Chrome can close a window between xprop finding it and XGrabKey.
        return 0

    display = x11.XOpenDisplay(None)
    if not display:
        return
    x11.XSetErrorHandler(ignore_window_race)
    escape = x11.XKeysymToKeycode(display, 0xFF1B)
    if not escape:
        x11.XCloseDisplay(display)
        return
    any_modifier = 1 << 15
    grab_mode_async = 1
    key_press = 2
    event = (ctypes.c_long * 24)()  # XEvent storage
    registered = set()
    try:
        while True:
            os.kill(browser_pid, 0)
            current = set(kiosk_windows(browser_pid))
            for window in current - registered:
                x11.XGrabKey(display, escape, any_modifier, window, 0,
                             grab_mode_async, grab_mode_async)
            registered = current
            x11.XSync(display, 0)
            while x11.XPending(display):
                x11.XNextEvent(display, event)
                if ctypes.cast(event, ctypes.POINTER(ctypes.c_int))[0] == key_press:
                    os.killpg(browser_pid, signal.SIGTERM)
                    return
            time.sleep(0.15)
    except ProcessLookupError:
        pass
    finally:
        x11.XCloseDisplay(display)


if __name__ == "__main__":
    watch(int(sys.argv[1]))
