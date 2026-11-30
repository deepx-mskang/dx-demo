#!/usr/bin/env python3
"""AI Codes. DEEPX Runs. — the kiosk page's server (Python standard library only).

  GET  /                 the page (static/index.html)
  GET  /static/*, /media/*, /fonts/*
  GET  /api/demos        the catalog (demos.json) and the display language
  GET  /api/status       which demo app is running, if any
  POST /api/run          {"id": "<demo id>"}: start that demo's app (camera, full screen)
  POST /api/stop         stop the running demo app
  POST /quit             end everything (the page sends it on Q / ESC)

Only one demo app runs at a time; it opens its own full-screen window over the
kiosk browser, and when it exits (Q / ESC in the game) the page is back.
"""
import argparse
import json
import mimetypes
import os
import signal
import subprocess
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def _resolve_font_dir():
    for candidate in (
        os.path.join(REPO_ROOT, "launcher", "assets", "fonts"),
        os.path.expanduser("~/dx-launcher/assets/fonts"),
    ):
        if os.path.isdir(candidate):
            return candidate
    return os.path.join(REPO_ROOT, "launcher", "assets", "fonts")


def _resolve_default_model():
    candidates = (
        os.path.join(REPO_ROOT, "workspace", "models", "yolo", "yolo26-n-pose_640x640.dxnn"),
        os.path.join(REPO_ROOT, "workspace", "models", "common", "yolo26n-pose.dxnn"),
        os.path.join(REPO_ROOT, "workspace", "models", "common", "yolo26s-pose.dxnn"),
        os.path.expanduser("~/dx-demos/workspace/models/yolo/yolo26-n-pose_640x640.dxnn"),
    )
    for c in candidates:
        if os.path.isfile(c):
            return c
    return candidates[0]


FONT_DIR = _resolve_font_dir()
DEFAULT_MODEL = _resolve_default_model()
LOG_DIR = os.environ.get("AI_CODES_LOG_DIR", os.path.expanduser("~/logs/ai-codes"))


def resolve_language(cli):
    """CLI, then the launcher's DX_LAUNCHER_LANGUAGE, then its config file, then en.
    Chinese: the launcher passes "zh" for both; DX_LAUNCHER_LOCALE "zh-TW" means Taiwan
    Traditional, which the apps get as "zh-TW"."""
    if (os.environ.get("DX_LAUNCHER_LOCALE") or "").lower() == "zh-tw" and (cli or "zh").lower().startswith("zh"):
        return "zh-TW"
    for v in (cli, os.environ.get("DX_LAUNCHER_LANGUAGE")):
        if v:
            return v.split("_")[0].lower()
    try:
        with open(os.path.expanduser("~/.config/DEEPX/dx-launcher.conf")) as f:
            for line in f:
                if line.strip().startswith("language="):
                    v = line.split("=", 1)[1].strip()
                    return "zh-TW" if v.lower() == "zh-tw" else v.split("_")[0].lower() or "en"
    except OSError:
        pass
    return "en"


class Apps:
    """The one demo app process at a time."""

    def __init__(self, catalog, python, model, camera, lang="en"):
        self.catalog = {d["id"]: d for d in catalog["demos"]}
        self.lang = lang
        # the in-game "Back to start" button: the app writes this file and quits
        self.home_flag = os.path.join(LOG_DIR, "home.flag")
        self.vars = {"python": python, "model": model, "camera": str(camera)}
        self.proc = None
        self.current = None
        self.started = 0.0
        self.last_exit = None
        self.lock = threading.Lock()

    def status(self):
        with self.lock:
            if self.proc is not None and self.proc.poll() is not None:
                self.last_exit = {"id": self.current, "code": self.proc.returncode,
                                  "seconds": round(time.time() - self.started, 1),
                                  "home": os.path.exists(self.home_flag)}
                self.proc, self.current = None, None
            return {"running": self.current, "since": self.started if self.current else None,
                    "last_exit": self.last_exit}

    def run(self, demo_id):
        demo = self.catalog.get(demo_id)
        if demo is None:
            return HTTPStatus.NOT_FOUND, {"error": f"unknown demo {demo_id}"}
        self.status()
        with self.lock:
            if self.proc is not None:
                return HTTPStatus.CONFLICT, {"error": f"{self.current} is already running"}
            cmd = [a.format(**self.vars) for a in demo["run"]]
            os.makedirs(LOG_DIR, exist_ok=True)
            log = open(os.path.join(LOG_DIR, f"{demo_id}.log"), "ab")
            log.write(f"\n=== {time.ctime()} {' '.join(cmd)}\n".encode())
            log.flush()
            try:
                os.remove(self.home_flag)
            except OSError:
                pass
            env = dict(os.environ, AI_CODES_HOME_FLAG=self.home_flag, AI_CODES_LANG=self.lang)
            self.proc = subprocess.Popen(cmd, cwd=HERE, stdout=log, stderr=subprocess.STDOUT,
                                         start_new_session=True, env=env)
            self.current, self.started, self.last_exit = demo_id, time.time(), None
            return HTTPStatus.OK, {"running": demo_id}

    def stop(self):
        with self.lock:
            p = self.proc
        if p is None:
            return
        try:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(timeout=5)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        self.status()


def make_handler(catalog, apps, lang):
    public = {"lang": lang, "demos": [{k: v for k, v in d.items() if k != "run"} for d in catalog["demos"]]}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _file(self, path):
            if not os.path.isfile(path):
                return self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            size = os.path.getsize(path)
            ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
            start, end = 0, size - 1
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):     # <video> seeks and loops with ranges
                a, _, b = rng[6:].partition("-")
                start = int(a) if a else max(0, size - int(b))
                end = int(b) if a and b else size - 1
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            # the page and its media are edited in place (videos get swapped): never serve a stale copy
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            with open(path, "rb") as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = f.read(min(1 << 16, left))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        return
                    left -= len(chunk)

        def _safe(self, base, rel):
            p = os.path.realpath(os.path.join(base, rel))
            return p if p.startswith(os.path.realpath(base) + os.sep) else None

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                return self._file(os.path.join(HERE, "static", "index.html"))
            if path == "/api/demos":
                return self._json(HTTPStatus.OK, public)
            if path == "/api/status":
                return self._json(HTTPStatus.OK, apps.status())
            for prefix, base in (("/static/", os.path.join(HERE, "static")), ("/media/", os.path.join(HERE, "media")),
                                 ("/fonts/", FONT_DIR)):
                if path.startswith(prefix):
                    p = self._safe(base, path[len(prefix):])
                    return self._file(p) if p else self._json(HTTPStatus.FORBIDDEN, {})
            return self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}") if n else {}
            if self.path == "/api/run":
                code, obj = apps.run(str(body.get("id", "")))
                return self._json(code, obj)
            if self.path == "/api/stop":
                apps.stop()
                return self._json(HTTPStatus.OK, apps.status())
            if self.path == "/quit":
                if self.client_address[0] not in ("127.0.0.1", "::1"):
                    return self._json(HTTPStatus.FORBIDDEN, {})
                self._json(HTTPStatus.OK, {"bye": True})
                threading.Thread(target=lambda: (apps.stop(), os.kill(os.getpid(), signal.SIGTERM)),
                                 daemon=True).start()
                return
            return self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8771)
    ap.add_argument("--camera", default=os.environ.get("AI_CODES_CAMERA", "0"))
    ap.add_argument("--model", default=os.environ.get("AI_CODES_MODEL", DEFAULT_MODEL))
    ap.add_argument("--language")
    args, _ = ap.parse_known_args()

    with open(os.path.join(HERE, "demos.json")) as f:
        catalog = json.load(f)
    python = os.path.join(HERE, ".venv", "bin", "python")
    lang = resolve_language(args.language)
    apps = Apps(catalog, python if os.path.isfile(python) else sys.executable, args.model, args.camera, lang)

    def bye(*_):
        apps.stop()
        sys.exit(0)
    signal.signal(signal.SIGTERM, bye)
    signal.signal(signal.SIGINT, bye)

    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(catalog, apps, lang))
    srv.daemon_threads = True
    print(f"[ai-codes] http://127.0.0.1:{args.port}/  lang={lang}  model={args.model}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
