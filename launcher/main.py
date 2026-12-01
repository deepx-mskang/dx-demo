#!/usr/bin/env python3
"""
DEEPX AI Demo Launcher (PySide6 / Qt 6 QML).

Uses the Qt Quick UI in qml/ together with config/demos.json so demos, layout,
titles, descriptions, and thumbnails can be updated without touching code.
Supports all dx-demo capabilities including C++/Python backend selection
(DX_BACKEND), 5 languages, URL cards, ready-file signaling, and NPU-safe
process lifecycle management.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.parse
import uuid
import webbrowser
from pathlib import Path
from typing import Any

from PySide6.QtCore import (
    QFileSystemWatcher,
    QObject,
    QPoint,
    QPointF,
    QRect,
    QRectF,
    QSettings,
    QSize,
    Qt,
    QTimer,
    QUrl,
    Property,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QColor,
    QFontDatabase,
    QGuiApplication,
    QIcon,
    QImage,
    QImageReader,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QRadialGradient,
    QWindow,
)
from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtQuick import QQuickImageProvider, QQuickWindow, QSGRendererInterface

_ROOT = Path(__file__).resolve().parent

LANGUAGES = ("en", "ko", "ja", "zh", "zh-TW")
BACKENDS = ("cpp", "python")
CATEGORIES = ("vision", "genai", "tool", "hybrid")
READY_TYPES = ("file", "port", "timeout")

POLL_MS = 500
STOP_TERM_MS = 8000
STOP_KILL_MS = 18000
STOP_GIVE_UP_MS = 30000
WAIT_GIVE_UP_MS = 40000
PARTITION_TRIES = 10
PARTITION_GAP_MS = 2000
REVERT_TRIES = 45
REVERT_GAP_MS = 2000
REVERT_SLOW_MS = 30000

_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_MIC_RE = re.compile(
    r"^card\s+(\d+):\s+(\S+)\s+\[([^\]]*)\],\s*device\s+(\d+):",
    re.MULTILINE,
)


def _log_info(msg: str) -> None:
    print(f"[launcher] {msg}", file=sys.stderr, flush=True)


def _log_warn(msg: str) -> None:
    print(f"[launcher] WARNING: {msg}", file=sys.stderr, flush=True)


def _is_url(target: str) -> bool:
    return target.startswith(("http://", "https://"))


def _app_language(language: str) -> str:
    """Apps expect en/ko/ja/zh; zh-TW is sent as zh (DX_LAUNCHER_LOCALE carries zh-TW)."""
    return language.split("-", 1)[0]


def _log_dir() -> Path:
    return Path.home() / "logs" / "launcher"


def _ready_dir() -> Path:
    return Path.home() / ".cache" / "dx-launcher" / "ready"


def _thumbs_dir(root: Path) -> Path:
    return root / ".cache" / "thumbs"


def _expand_home(path: str) -> str:
    if path == "~":
        return str(Path.home())
    if path.startswith("~/"):
        return str(Path.home()) + path[1:]
    return path


def _proc_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    stat_path = Path(f"/proc/{pid}/stat")
    try:
        data = stat_path.read_bytes()
    except OSError:
        return False
    close = data.rfind(b")")
    return close > 0 and close + 2 < len(data) and data[close + 2 : close + 3] != b"Z"


def _listening_ports() -> set[int]:
    ports: set[int] = set()
    for path in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(path, "r", encoding="ascii", errors="ignore") as f:
                next(f, None)
                for line in f:
                    cols = line.split()
                    if len(cols) < 4 or cols[3] != "0A":
                        continue
                    local = cols[1]
                    idx = local.rfind(":")
                    if idx >= 0:
                        try:
                            ports.add(int(local[idx + 1 :], 16))
                        except ValueError:
                            pass
        except OSError:
            continue
    return ports


def _tail_log(path: Path, lines: int = 8) -> str:
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    filtered = [
        line
        for line in raw.splitlines()
        if line.strip() and '" 200' not in line and not line.startswith("INFO:")
    ]
    return "\n".join(filtered[-lines:])


def _append_log(path: Path, line: str, truncate: bool = False) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        mode = "w" if truncate else "a"
        ts = datetime.datetime.now().isoformat(timespec="seconds")
        with open(path, mode, encoding="utf-8") as f:
            f.write(f"=== {ts} launcher: {line}\n")
    except OSError:
        pass


def _open_url(url: str) -> bool:
    try:
        if webbrowser.open(url, new=2):
            return True
    except Exception as exc:
        _log_warn(f"webbrowser failed for {url}: {exc}")
    try:
        subprocess.Popen(
            ["xdg-open", url],
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return True
    except OSError as exc:
        _log_warn(f"failed to open {url}: {exc}")
        return False


@dataclasses.dataclass
class NpuInfo:
    ok: bool = False
    exclusive: bool = False
    vision_mb: int = 0
    llm_mb: int = 0


def _read_npu() -> NpuInfo:
    info = NpuInfo()
    p = Path("/sys/class/dxrt/dxrt0/partition")
    try:
        raw = p.read_text(encoding="ascii", errors="ignore")
    except OSError:
        return info
    have_exclusive = False
    for line in raw.splitlines():
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.split("#", 1)[0].strip()
        try:
            num = int(val, 16) if val.startswith("0x") else int(val, 10)
        except ValueError:
            continue
        if key == "exclusive":
            info.exclusive = num != 0
            have_exclusive = True
        elif key == "dxrt_size":
            info.vision_mb = num // (1024 * 1024)
        elif key == "dxllm_size":
            info.llm_mb = num // (1024 * 1024)
    info.ok = have_exclusive
    return info


def _npu_matches(info: NpuInfo, preset: str) -> bool:
    if not info.ok or not preset:
        return True
    if preset == "exclusive":
        return info.exclusive
    if preset == "4gb-split":
        return (not info.exclusive) and info.vision_mb == 512 and info.llm_mb == 3500
    return not info.exclusive


def _npu_text(info: NpuInfo) -> str:
    if not info.ok:
        return ""
    if info.exclusive:
        return "exclusive"
    return f"split {info.vision_mb} / {info.llm_mb} MB"


def _is_text_field(val: Any) -> bool:
    if isinstance(val, str):
        return bool(val)
    if isinstance(val, dict) and val:
        return all(isinstance(v, str) for v in val.values())
    return False


def _load_fonts(root: Path) -> None:
    fonts_dir = root / "assets" / "fonts"
    if not fonts_dir.is_dir():
        return
    for ext in ("*.otf", "*.ttf"):
        for font_file in sorted(fonts_dir.glob(ext)):
            if QFontDatabase.addApplicationFont(str(font_file)) < 0:
                _log_warn(f"cannot load font {font_file}")
    cjk = fonts_dir / "NotoSansCJK-Regular.ttc"
    if "Noto Sans CJK JP" not in QFontDatabase.families() and cjk.is_file():
        QFontDatabase.addApplicationFont(str(cjk))
    if "Pretendard" not in QFontDatabase.families():
        _log_warn(f"Pretendard is missing from {fonts_dir} - using system default font")


class AppSettings(QObject):
    languageChanged = Signal()
    backendChanged = Signal()
    fullscreenChanged = Signal()
    micsChanged = Signal()
    micChanged = Signal()

    def __init__(self, launcher_root: Path, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._root = launcher_root.resolve()
        s = self._store()
        lang = str(s.value("language", "en"))
        self._language = lang if lang in LANGUAGES else "en"
        backend = str(s.value("backend", "cpp"))
        self._backend = backend if backend in BACKENDS else "cpp"
        fs = s.value("fullscreen", False)
        self._fullscreen = fs if isinstance(fs, bool) else str(fs).lower() == "true"
        s.remove("mic")
        self._mics: list[dict[str, Any]] = []
        self._mic = ""
        self._mic_choice = ""
        self.refreshMics()

    @staticmethod
    def _store() -> QSettings:
        return QSettings("DEEPX", "dx-launcher")

    @Property(str, notify=languageChanged)
    def language(self) -> str:
        return self._language

    @language.setter
    def language(self, value: str) -> None:
        self.set_language(value)

    def set_language(self, value: str) -> None:
        if value == self._language or value not in LANGUAGES:
            return
        self._language = value
        self._store().setValue("language", value)
        self.languageChanged.emit()

    @Property(str, notify=backendChanged)
    def backend(self) -> str:
        return self._backend

    @backend.setter
    def backend(self, value: str) -> None:
        self.set_backend(value)

    def set_backend(self, value: str) -> None:
        if value == self._backend or value not in BACKENDS:
            return
        self._backend = value
        self._store().setValue("backend", value)
        self.backendChanged.emit()

    @Property(bool, notify=fullscreenChanged)
    def fullscreen(self) -> bool:
        return self._fullscreen

    def set_fullscreen(self, value: bool) -> None:
        if value == self._fullscreen:
            return
        self._fullscreen = value
        self._store().setValue("fullscreen", value)
        self.fullscreenChanged.emit()

    @Property("QVariantList", notify=micsChanged)
    def mics(self) -> list[dict[str, Any]]:
        return self._mics

    @Property(str, notify=micChanged)
    def mic(self) -> str:
        return self._mic

    @mic.setter
    def mic(self, value: str) -> None:
        self._mic_choice = value
        self.refreshMics()

    @Slot()
    def refreshMics(self) -> None:
        listing = ""
        if shutil.which("arecord"):
            try:
                proc = subprocess.run(
                    ["arecord", "-l"],
                    capture_output=True,
                    text=True,
                    timeout=3,
                    check=False,
                )
                listing = proc.stdout or ""
            except Exception:
                listing = ""

        mics: list[dict[str, Any]] = []
        first_usb = ""
        first = ""
        for m in _MIC_RE.finditer(listing):
            card_num, card_id, name, dev_num = m.groups()
            alsa_id = f"plughw:CARD={card_id},DEV={dev_num}"
            is_usb = Path(f"/proc/asound/card{card_num}/usbid").exists()
            mics.append({"id": alsa_id, "name": name.strip(), "usb": is_usb})
            if not first:
                first = alsa_id
            if is_usb and not first_usb:
                first_usb = alsa_id

        choice_present = any(m["id"] == self._mic_choice for m in mics)
        chosen = self._mic_choice if choice_present else (first_usb or first)
        if mics != self._mics:
            self._mics = mics
            self.micsChanged.emit()
        if chosen != self._mic:
            self._mic = chosen
            self.micChanged.emit()

    @Property(str, constant=True)
    def assetsUrl(self) -> str:
        return QUrl.fromLocalFile(str(self._root / "assets") + "/").toString()

    @Property(str, constant=True)
    def resUrl(self) -> str:
        return QUrl.fromLocalFile(str(self._root / "res") + "/").toString()

    @Property(str, constant=True)
    def chipImagePath(self) -> str:
        return str(self._root / "res" / "dx-m1.jpg")


class DemoRegistry(QObject):
    loaded = Signal()

    def __init__(
        self,
        launcher_root: Path,
        config_arg: str = "",
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._root = launcher_root.resolve()
        self._config_arg = config_arg
        self._columns = 4
        self._rows = 3
        self._cards: list[dict[str, Any]] = []
        self._warnings: list[str] = []
        self._error = ""
        self._config_path = ""
        self._vars: dict[str, str] = {}
        self._partition_script = ""
        self._default_partition = "exclusive"
        self._memory_cli = ""
        self._stop_all_script = ""
        self.reload()

    @Property(int, notify=loaded)
    def columns(self) -> int:
        return self._columns

    @Property(int, notify=loaded)
    def rows(self) -> int:
        return self._rows

    @Property("QVariantList", notify=loaded)
    def cards(self) -> list[dict[str, Any]]:
        return self._cards

    @Property(str, notify=loaded)
    def error(self) -> str:
        return self._error

    @Property(list, notify=loaded)
    def warnings(self) -> list[str]:
        return self._warnings

    @Property(str, constant=True)
    def placeholderImage(self) -> str:
        return str(self._root / "assets" / "coming-soon.png")

    @property
    def partition_script(self) -> str:
        return self._partition_script

    @property
    def default_partition(self) -> str:
        return self._default_partition

    @property
    def memory_cli(self) -> str:
        return self._memory_cli

    @property
    def stop_all_script(self) -> str:
        return self._stop_all_script

    def _warn(self, message: str) -> None:
        self._warnings.append(message)
        _log_warn(message)

    def _find_config(self) -> tuple[str, list[str]]:
        explicit: list[str] = []
        if self._config_arg:
            explicit.append(str(Path(_expand_home(self._config_arg)).resolve()))
        env_cfg = os.environ.get("DX_LAUNCHER_CONFIG", "").strip()
        if env_cfg:
            explicit.append(str(Path(_expand_home(env_cfg)).resolve()))
        if explicit:
            first = explicit[0]
            return (first if Path(first).is_file() else ""), [first]

        candidates = [
            str(Path.home() / ".config" / "DEEPX" / "dx-demo" / "demos.json"),
            str(self._root / "config" / "demos.json"),
        ]
        for c in candidates:
            if Path(c).is_file():
                return c, candidates
        return "", candidates

    def _resolve(self, raw_path: str) -> str:
        if not raw_path:
            return ""
        if _is_url(raw_path):
            return raw_path

        def _subst(match: re.Match[str]) -> str:
            name = match.group(1)
            if name in self._vars:
                return self._vars[name]
            _log_warn(f"unknown variable ${{{name}}} in {raw_path}")
            return match.group(0)

        out = _VAR_RE.sub(_subst, raw_path)
        out = _expand_home(out)
        p = Path(out)
        if not p.is_absolute():
            p = self._root / p
        return os.path.normpath(str(p))

    @Slot()
    def reload(self) -> None:
        self._cards = []
        self._warnings = []
        self._error = ""
        self._vars = {}
        self._columns = 4
        self._rows = 3
        self._partition_script = ""
        self._default_partition = "exclusive"
        self._memory_cli = ""
        self._stop_all_script = ""

        config_path, tried = self._find_config()
        self._config_path = config_path
        root_obj: dict[str, Any] = {}

        if not config_path:
            self._error = "demos.json not found. Looked for:\n" + "\n".join(tried)
        else:
            try:
                raw_text = Path(config_path).read_text(encoding="utf-8")
                parsed = json.loads(raw_text)
                if not isinstance(parsed, dict):
                    self._error = f"{config_path}: the file must hold one JSON object"
                else:
                    root_obj = parsed
            except json.JSONDecodeError as exc:
                self._error = f"{config_path}, line {exc.lineno}, column {exc.colno}: {exc.msg}"
            except OSError as exc:
                self._error = f"{config_path}: {exc}"

        grid = root_obj.get("grid")
        if isinstance(grid, dict):
            self._columns = max(1, min(8, int(grid.get("columns", 4))))
            self._rows = max(1, min(8, int(grid.get("rows", 3))))
        slot_count = self._columns * self._rows

        self._vars["LAUNCHER"] = str(self._root)
        roots = root_obj.get("roots")
        if isinstance(roots, dict):
            for key, val in roots.items():
                if not isinstance(val, str):
                    continue
                env_val = os.environ.get(key, "").strip()
                resolved_val = _expand_home(env_val if env_val else val)
                rp = Path(resolved_val)
                if not rp.is_absolute():
                    rp = self._root / rp
                self._vars[key] = os.path.normpath(str(rp))

        npu = root_obj.get("npu")
        if isinstance(npu, dict):
            self._partition_script = self._resolve(str(npu.get("partitionScript", "") or ""))
            self._default_partition = str(npu.get("default", "exclusive") or "exclusive")
            self._memory_cli = self._resolve(str(npu.get("memoryCli", "") or ""))
            if self._partition_script and not Path(self._partition_script).is_file():
                self._warn(
                    f"npu.partitionScript not found: {self._partition_script}; "
                    "the NPU partition is left as it is"
                )
                self._partition_script = ""

        self._stop_all_script = self._resolve(str(root_obj.get("stopAll", "") or ""))

        by_slot: list[dict[str, Any] | None] = [None] * slot_count
        seen_ids: set[str] = set()
        items = root_obj.get("items")
        if isinstance(items, list):
            for idx, item in enumerate(items):
                if not isinstance(item, dict):
                    continue
                item_id = str(item.get("id", "") or "")
                where = f'item "{item_id}"' if item_id else f"item {idx + 1}"
                try:
                    slot = int(item.get("slot", 0))
                except (TypeError, ValueError):
                    slot = 0

                if not item_id:
                    self._warn(f"{where}: no id, skipped")
                    continue
                if item_id in seen_ids:
                    self._warn(f"{where}: the id is used twice, skipped")
                    continue
                if slot < 1 or slot > slot_count:
                    self._warn(f"{where}: slot must be 1 to {slot_count}, skipped")
                    continue
                if by_slot[slot - 1] is not None:
                    taken = by_slot[slot - 1]["id"]  # type: ignore[index]
                    self._warn(f'{where}: slot {slot} is taken by "{taken}", skipped')
                    continue
                if not _is_text_field(item.get("title")):
                    self._warn(f"{where}: no title, skipped")
                    continue

                category = str(item.get("category", "") or "")
                if category not in CATEGORIES:
                    self._warn(
                        f'{where}: category "{category}" is not vision, genai, hybrid or tool; '
                        "shown as vision"
                    )
                    category = "vision"

                raw_actions = item.get("actions")
                if not isinstance(raw_actions, list):
                    raw_actions = []

                actions: list[dict[str, Any]] = []
                action_ids: set[str] = set()
                any_installed = False

                for k, act in enumerate(raw_actions):
                    if not isinstance(act, dict):
                        continue
                    aid = str(act.get("id", "") or f"action{k + 1}")
                    if aid in action_ids:
                        self._warn(f'{where}: action "{aid}" is used twice, skipped')
                        continue
                    run_target = self._resolve(str(act.get("run", "") or ""))
                    if not run_target:
                        self._warn(f'{where}: action "{aid}" has no run, skipped')
                        continue
                    kind = str(act.get("kind", "launch") or "launch")
                    if kind != "command":
                        kind = "launch"

                    is_url = _is_url(run_target)
                    ready: dict[str, Any] = {}
                    if kind != "command" and not is_url:
                        raw_ready = act.get("ready")
                        r_dict = raw_ready if isinstance(raw_ready, dict) else {}
                        r_type = str(r_dict.get("type", "timeout") or "timeout")
                        if r_type not in READY_TYPES:
                            self._warn(
                                f'{where}: action "{aid}" ready type "{r_type}" is unknown; using timeout'
                            )
                            r_type = "timeout"
                        r_port = int(r_dict.get("port", 0) or 0)
                        r_timeout = int(r_dict.get("timeoutMs", 5000) or 5000)
                        if r_type == "port" and r_port <= 0:
                            self._warn(f'{where}: action "{aid}" waits for a port but names none')
                        ready = {"type": r_type, "port": r_port, "timeoutMs": r_timeout}

                    raw_args = act.get("args")
                    args = [str(v) for v in raw_args] if isinstance(raw_args, list) else []
                    installed = is_url or Path(run_target).is_file()
                    if installed and kind != "command":
                        any_installed = True

                    action_ids.add(aid)
                    act_entry: dict[str, Any] = {
                        "id": aid,
                        "label": act.get("label", ""),
                        "run": run_target,
                        "isUrl": is_url,
                        "args": args,
                        "kind": kind,
                        "passLanguage": bool(act.get("passLanguage", True)),
                        "partition": str(act.get("partition", "") or ""),
                        "ready": ready,
                        "installed": installed,
                    }
                    if isinstance(act.get("progress"), dict):
                        act_entry["progress"] = act["progress"]
                    actions.append(act_entry)

                upcoming = len(raw_actions) == 0
                if not actions and not upcoming:
                    self._warn(f"{where}: no usable action, skipped")
                    continue

                image_path = self._resolve(str(item.get("image", "") or ""))
                if image_path and not Path(image_path).is_file():
                    self._warn(f"{where}: image not found: {image_path}")

                raw_stop_args = item.get("stopArgs")
                stop_args = [str(v) for v in raw_stop_args] if isinstance(raw_stop_args, list) else []
                raw_avoid = item.get("avoid")
                avoid = [str(v) for v in raw_avoid] if isinstance(raw_avoid, list) else []

                seen_ids.add(item_id)
                by_slot[slot - 1] = {
                    "slot": slot,
                    "empty": False,
                    "id": item_id,
                    "category": category,
                    "image": QUrl.fromLocalFile(image_path).toString() if image_path else "",
                    "imagePath": image_path,
                    "title": item.get("title", ""),
                    "desc": item.get("desc", ""),
                    "stop": self._resolve(str(item.get("stop", "") or "")),
                    "stopArgs": stop_args,
                    "npu": bool(item.get("npu", True)),
                    "avoid": avoid,
                    "installed": any_installed,
                    "upcoming": upcoming,
                    "actions": actions,
                }

        for i in range(slot_count):
            entry = by_slot[i]
            if entry is None:
                self._cards.append({"slot": i + 1, "empty": True})
            else:
                self._cards.append(entry)

        if self._error:
            _log_warn(self._error)
        else:
            _log_info(f"demos: {len(seen_ids)} from {self._config_path}")
        self.loaded.emit()

    def item(self, item_id: str) -> dict[str, Any]:
        for card in self._cards:
            if not card.get("empty") and card.get("id") == item_id:
                return card
        return {}

    def action(self, item_id: str, action_id: str) -> dict[str, Any]:
        for act in self.item(item_id).get("actions", []):
            if act.get("id") == action_id:
                return act
        return {}


class ImageProvider(QQuickImageProvider):
    """Paints background glow, rounded center-cropped thumbnails, and antialiased gradients."""

    def __init__(self, thumbs_dir: Path, bake: bool = False) -> None:
        super().__init__(QQuickImageProvider.ImageType.Image)
        self._thumbs_dir = thumbs_dir
        self._bake = bake
        self._thumbs_made = 0

    @property
    def thumbs_made(self) -> int:
        return self._thumbs_made

    def requestImage(self, id: str, size: QSize, requestedSize: QSize) -> QImage:  # noqa: N802
        want = (
            requestedSize
            if requestedSize.isValid() and not requestedSize.isEmpty()
            else QSize(1800, 1000)
        )
        out = QImage()
        if id == "background":
            out = self._background(want)
        elif id.startswith("thumb/"):
            rest = id[6:]
            slash = rest.find("/")
            if slash > 0:
                try:
                    radius = int(rest[:slash])
                except ValueError:
                    radius = 0
                path = urllib.parse.unquote(rest[slash + 1 :])
                out = self._thumb(path, radius, want)
        elif id.startswith("grad/"):
            parts = id[5:].split("/")
            if len(parts) == 4:
                try:
                    radius = int(parts[0])
                    c_from = QColor("#" + parts[1])
                    c_to = QColor("#" + parts[2])
                    to_at = int(parts[3])
                    out = self._gradient(radius, c_from, c_to, to_at, want)
                except ValueError:
                    pass
        if size is not None:
            size.setWidth(out.width())
            size.setHeight(out.height())
        return out

    @staticmethod
    def _background(size: QSize) -> QImage:
        img = QImage(size, QImage.Format.Format_RGB32)
        img.fill(QColor(0x01, 0x01, 0x04))
        painter = QPainter(img)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = float(size.width())
        h = float(size.height())
        s = min(w / 1800.0, h / 1000.0)

        def draw_glow(
            cx: float,
            cy: float,
            rx: float,
            ry: float,
            stops: list[tuple[float, QColor]],
        ) -> None:
            if rx <= 0 or ry <= 0:
                return
            grad = QRadialGradient(QPointF(0.0, 0.0), 1.0)
            for pos, color in stops:
                grad.setColorAt(pos, color)
            painter.save()
            painter.translate(cx, cy)
            painter.scale(rx, ry)
            painter.fillRect(QRectF(-cx / rx, -cy / ry, w / rx, h / ry), grad)
            painter.restore()

        draw_glow(
            w * 0.82,
            -h * 0.08,
            1150.0 * s,
            720.0 * s,
            [
                (0.0, QColor(0x25, 0x46, 0xFA, 0x47)),
                (0.6, QColor(0x25, 0x46, 0xFA, 0x00)),
            ],
        )
        draw_glow(
            w * 0.50,
            h * 1.12,
            1500.0 * s,
            330.0 * s,
            [
                (0.0, QColor(0x25, 0x46, 0xFA, 0x3D)),
                (0.55, QColor(0x13, 0x32, 0xA5, 0x14)),
                (1.0, QColor(0x13, 0x32, 0xA5, 0x00)),
            ],
        )
        painter.end()
        return img

    def _baked_path(self, path: str, size: QSize) -> Path:
        abs_path = os.path.abspath(path)
        key = hashlib.md5(abs_path.encode("utf-8")).hexdigest()[:10]
        name = os.path.basename(abs_path)
        return self._thumbs_dir / f"{key}-{name}@{size.width()}x{size.height()}.png"

    def _thumb(self, path: str, radius: int, size: QSize) -> QImage:
        out = QImage(size, QImage.Format.Format_ARGB32_Premultiplied)
        out.fill(Qt.GlobalColor.transparent)

        pic = QImage()
        src_file = Path(path)
        baked = self._baked_path(path, size)
        if not self._bake and baked.is_file() and src_file.is_file():
            try:
                if baked.stat().st_mtime >= src_file.stat().st_mtime:
                    cached = QImage(str(baked))
                    if cached.size() == size:
                        pic = cached
            except OSError:
                pass

        if pic.isNull():
            reader = QImageReader(path)
            src = reader.size()
            if src.isValid() and not src.isEmpty():
                k = max(size.width() / src.width(), size.height() / src.height())
                scaled = QSize(
                    max(size.width(), round(src.width() * k)),
                    max(size.height(), round(src.height() * k)),
                )
                reader.setScaledSize(scaled)
                reader.setScaledClipRect(
                    QRect(
                        (scaled.width() - size.width()) // 2,
                        (scaled.height() - size.height()) // 2,
                        size.width(),
                        size.height(),
                    )
                )
                pic = reader.read()
                if not pic.isNull():
                    try:
                        self._thumbs_dir.mkdir(parents=True, exist_ok=True)
                        tmp = baked.with_suffix(".png.tmp")
                        if pic.save(str(tmp), "PNG"):
                            tmp.replace(baked)
                            self._thumbs_made += 1
                    except OSError:
                        pass
            else:
                # Fallback for formats where reader.size() is unavailable
                loaded = reader.read()
                if not loaded.isNull():
                    scaled_img = loaded.scaled(
                        size,
                        Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                    x = max(0, (scaled_img.width() - size.width()) // 2)
                    y = max(0, (scaled_img.height() - size.height()) // 2)
                    pic = scaled_img.copy(x, y, size.width(), size.height())

        if pic.isNull():
            _log_warn(f"cannot read image {path}")
            return out

        painter = QPainter(out)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(0.0, 0.0, float(size.width()), float(size.height())), float(radius), float(radius))
        painter.setClipPath(clip)
        painter.drawImage(QRect(QPoint(0, 0), size), pic)
        painter.end()
        return out

    @staticmethod
    def _gradient(radius: int, c_from: QColor, c_to: QColor, to_at: int, size: QSize) -> QImage:
        img = QImage(size, QImage.Format.Format_ARGB32_Premultiplied)
        img.fill(Qt.GlobalColor.transparent)
        painter = QPainter(img)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = size.height() / 2.0 if radius < 0 else float(radius)
        grad = QLinearGradient(0.0, 0.0, float(size.width()), 0.0)
        grad.setColorAt(0.0, c_from)
        clamped = max(0, min(100, to_at))
        grad.setColorAt(clamped / 100.0, c_to)
        if clamped < 100:
            grad.setColorAt(1.0, c_to)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(grad)
        painter.drawRoundedRect(QRectF(0.0, 0.0, float(size.width()), float(size.height())), r, r)
        painter.end()
        return img


@dataclasses.dataclass
class RunState:
    item_id: str
    action_id: str
    label: str
    phase: str = "starting"
    ready_type: str = "timeout"
    port: int = 0
    timeout_ms: int = 5000
    log_path: Path = dataclasses.field(default_factory=Path)
    script: str = ""
    args: list[str] = dataclasses.field(default_factory=list)
    partition: str = "exclusive"
    npu: bool = True
    pid: int = 0
    ready_file: str = ""
    ready_mtime_ns: int = 0
    ready_triggered: bool = False
    started_at: float = 0.0
    waiting_at: float = 0.0
    stopping_at: float = 0.0
    stopped_from: str = ""
    signals_sent: int = 0
    partition_tries: int = 0


class Launcher(QObject):
    statesChanged = Signal()
    errorChanged = Signal()
    npuChanged = Signal()
    launched = Signal(str, str, str, "QVariantMap")

    def __init__(
        self,
        registry: DemoRegistry,
        settings: AppSettings,
        reconcile_npu: bool = True,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._registry = registry
        self._settings = settings
        self._runs: dict[str, RunState] = {}
        self._current_id = ""
        self._error_id = ""
        self._error_label = ""
        self._error_log = ""
        self._error_kind = ""
        self._npu_mode = ""

        self._timer = QTimer(self)
        self._timer.setInterval(POLL_MS)
        self._timer.timeout.connect(self._poll)

        self._watcher = QFileSystemWatcher(self)
        self._watcher.fileChanged.connect(self._on_ready_file_changed)

        self._part_proc: subprocess.Popen[bytes] | None = None
        self._part_preset = ""
        self._part_item = ""
        self._queued_preset = ""
        self._queued_item = ""
        self._revert_left = 0
        self._revert_slow = False

        self._part_timer = QTimer(self)
        self._part_timer.setInterval(250)
        self._part_timer.timeout.connect(self._check_partition_proc)

        self._revert_timer = QTimer(self)
        self._revert_timer.setSingleShot(True)
        self._revert_timer.timeout.connect(self._revert_tick)

        self._refresh_npu()
        if reconcile_npu and self._registry.partition_script:
            QTimer.singleShot(1500, lambda: self._schedule_revert(3))

    def cleanup(self) -> None:
        for run in self._runs.values():
            self._drop_ready_file(run)
        if self._part_proc is not None and self._part_proc.poll() is None:
            try:
                self._part_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass

    @Property("QVariantMap", notify=statesChanged)
    def states(self) -> dict[str, dict[str, str]]:
        return {
            item_id: {
                "phase": run.phase,
                "action": run.action_id,
                "label": run.label,
            }
            for item_id, run in self._runs.items()
        }

    @Property(str, notify=statesChanged)
    def currentId(self) -> str:
        return self._current_id

    @Property(list, notify=statesChanged)
    def busyCategories(self) -> list[str]:
        out: list[str] = []
        for item_id in self._runs:
            cat = str(self._registry.item(item_id).get("category", ""))
            if cat and cat not in out:
                out.append(cat)
        return out

    @Property(str, notify=errorChanged)
    def errorId(self) -> str:
        return self._error_id

    @Property(str, notify=errorChanged)
    def errorLabel(self) -> str:
        return self._error_label

    @Property(str, notify=errorChanged)
    def errorLog(self) -> str:
        return self._error_log

    @Property(str, notify=errorChanged)
    def errorKind(self) -> str:
        return self._error_kind

    @Property(str, notify=npuChanged)
    def npuMode(self) -> str:
        return self._npu_mode

    def _start_detached(
        self,
        script: str,
        args: list[str],
        log_path: Path,
        truncate_log: bool,
        ready_file: str,
    ) -> int:
        _append_log(log_path, f"bash {script} {' '.join(args)}".rstrip(), truncate=truncate_log)
        env = os.environ.copy()
        env.pop("DX_LAUNCHER_ROOT", None)
        env["DX_LAUNCHER_LANGUAGE"] = _app_language(self._settings.language)
        env["DX_LAUNCHER_LOCALE"] = self._settings.language
        env["DX_BACKEND"] = self._settings.backend
        if self._settings.mic:
            env["DX_LAUNCHER_MIC"] = self._settings.mic
        if ready_file:
            env["DX_LAUNCHER_READY_FILE"] = ready_file
        if "DISPLAY" not in env or not env["DISPLAY"]:
            env["DISPLAY"] = ":0"

        log_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(log_path, "ab") as log_fh:
                proc = subprocess.Popen(
                    ["/bin/bash", script, *args],
                    cwd=str(Path(script).resolve().parent),
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            return proc.pid
        except OSError as exc:
            _log_warn(f"failed to run {script}: {exc}")
            return 0

    def _avoids(self, a: str, b: str) -> bool:
        avoid = self._registry.item(a).get("avoid", [])
        cat_b = self._registry.item(b).get("category", "")
        return bool(avoid) and cat_b in avoid

    def _clash(self, a: str, b: str) -> bool:
        npu_a = bool(self._registry.item(a).get("npu", True))
        npu_b = bool(self._registry.item(b).get("npu", True))
        return (npu_a and npu_b) or self._avoids(a, b) or self._avoids(b, a)

    def _others_on_npu(self, item_id: str) -> bool:
        return any(other_id != item_id and self._clash(item_id, other_id) for other_id in self._runs)

    @Slot(str, str, str, result=bool)
    def launch(self, item_id: str, action_id: str, label: str) -> bool:
        item = self._registry.item(item_id)
        action = self._registry.action(item_id, action_id)
        if not action:
            return False

        run_target = str(action.get("run", ""))
        if _is_url(run_target):
            ok = _open_url(run_target)
            _log_info(f"{'opened' if ok else 'failed to open'} {item_id} {run_target}")
            return ok

        if not Path(run_target).is_file():
            _log_warn(f"script not found: {run_target}")
            return False

        args = list(action.get("args", []))
        if action.get("passLanguage", True):
            args.extend(["--language", _app_language(self._settings.language)])

        log_path = _log_dir() / f"{item_id}-{action_id}.log"

        if action.get("kind") == "command":
            pid = self._start_detached(run_target, args, log_path, True, "")
            _log_info(f"{'ran' if pid else 'failed to run'} {item_id} {action_id} pid {pid}")
            return pid > 0

        if item_id in self._runs:
            return False
        self.clearError()

        ready = action.get("ready") or {}
        wanted_partition = str(action.get("partition", "") or "")
        run = RunState(
            item_id=item_id,
            action_id=action_id,
            label=label,
            ready_type=str(ready.get("type", "timeout")),
            port=int(ready.get("port", 0) or 0),
            timeout_ms=int(ready.get("timeoutMs", 5000) or 5000),
            log_path=log_path,
            script=run_target,
            args=args,
            partition=wanted_partition or self._registry.default_partition,
            npu=bool(item.get("npu", True)),
        )
        _append_log(log_path, f"{item_id} {action_id} (DX_BACKEND={self._settings.backend})", truncate=True)

        self._runs[item_id] = run
        self._current_id = item_id

        for other_id in list(self._runs.keys()):
            if other_id != item_id and self._avoids(item_id, other_id):
                _log_info(f"{item_id} not started: {other_id} is running")
                self._runs.pop(item_id, None)
                self._current_id = next(iter(self._runs), "")
                self.statesChanged.emit()
                return False

        if self._others_on_npu(item_id):
            run.phase = "waiting"
            run.waiting_at = time.monotonic()
            self._revert_timer.stop()
            for other_id in list(self._runs.keys()):
                other = self._runs.get(other_id)
                if (
                    other_id != item_id
                    and other is not None
                    and self._clash(item_id, other_id)
                    and other.phase != "stopping"
                ):
                    _log_info(f"{item_id} waits for {other_id} to end")
                    self.stop(other_id)
            self._timer.start()
            self.statesChanged.emit()
            if "progress" in action:
                self.launched.emit(item_id, action_id, label, action["progress"])
            return True

        started = self._proceed(item_id)
        if item_id in self._runs and "progress" in action:
            self.launched.emit(item_id, action_id, label, action["progress"])
        return started

    def _proceed(self, item_id: str) -> bool:
        run = self._runs.get(item_id)
        if run is None:
            return False
        if (
            run.npu
            and self._registry.partition_script
            and not _npu_matches(_read_npu(), run.partition)
        ):
            run.phase = "preparing"
            self._revert_timer.stop()
            _log_info(f"{item_id} needs NPU partition {run.partition} - applying it first")
            self._apply_partition(run.partition, item_id)
            self.statesChanged.emit()
            return True
        if not self._start_run(run):
            self._runs.pop(item_id, None)
            self._current_id = next(iter(self._runs), "")
            self.statesChanged.emit()
            return False
        self.statesChanged.emit()
        return True

    def _start_run(self, run: RunState) -> bool:
        rdir = _ready_dir()
        rdir.mkdir(parents=True, exist_ok=True)
        rf = rdir / f"{uuid.uuid4().hex}.ready"
        rf.write_text("", encoding="utf-8")
        run.ready_file = str(rf)
        try:
            run.ready_mtime_ns = rf.stat().st_mtime_ns
        except OSError:
            run.ready_mtime_ns = 0
        run.ready_triggered = False
        if run.ready_type == "file":
            self._watcher.addPath(run.ready_file)

        pid = self._start_detached(run.script, run.args, run.log_path, False, run.ready_file)
        if pid <= 0:
            self._drop_ready_file(run)
            return False
        run.pid = pid
        run.phase = "starting"
        run.started_at = time.monotonic()
        _log_info(f"started {run.item_id} {run.action_id} pid {run.pid} waiting for {run.ready_type}")
        self._timer.start()
        return True

    @Slot(str, result=bool)
    def stop(self, item_id: str) -> bool:
        run = self._runs.get(item_id)
        if run is None or run.phase == "stopping":
            return False
        if run.phase in ("waiting", "preparing"):
            _log_info(f"{item_id} cancelled before it started")
            self._drop_ready_file(run)
            self._runs.pop(item_id, None)
            if self._current_id not in self._runs:
                self._current_id = next(iter(self._runs), "")
            self.statesChanged.emit()
            self._schedule_revert(REVERT_TRIES)
            return True

        item = self._registry.item(item_id)
        stop_script = str(item.get("stop", "") or "")
        stop_args = list(item.get("stopArgs", []))
        ran = False
        if stop_script and Path(stop_script).is_file():
            ran = self._start_detached(stop_script, stop_args, run.log_path, False, "") > 0
        if run.phase == "starting" or not ran:
            self._signal_session(run.pid, signal.SIGTERM)
            run.signals_sent = 1

        _log_info(f"stopping {item_id} {'with ' + stop_script if ran else 'with SIGTERM'}")
        run.stopped_from = run.phase
        run.phase = "stopping"
        run.stopping_at = time.monotonic()
        self._timer.start()
        self.statesChanged.emit()
        return True

    @Slot()
    def stopAll(self) -> None:
        for item_id in list(self._runs.keys()):
            run = self._runs.get(item_id)
            if run is not None and run.npu:
                self.stop(item_id)
        stop_all = self._registry.stop_all_script
        if stop_all and Path(stop_all).is_file():
            pid = self._start_detached(stop_all, [], _log_dir() / "stop-all.log", True, "")
            _log_info(f"Stop All: {'ran' if pid else 'failed to run'} {stop_all}")
        self.clearError()

    @Slot()
    def clearError(self) -> None:
        if not self._error_id:
            return
        self._error_id = ""
        self._error_label = ""
        self._error_log = ""
        self._error_kind = ""
        self.errorChanged.emit()

    @staticmethod
    def _signal_session(pid: int, sig: int) -> None:
        if pid <= 0:
            return
        try:
            os.killpg(pid, sig)
        except OSError:
            try:
                os.kill(pid, sig)
            except OSError:
                pass

    def _drop_ready_file(self, run: RunState) -> None:
        if not run.ready_file:
            return
        try:
            self._watcher.removePath(run.ready_file)
        except Exception:
            pass
        try:
            Path(run.ready_file).unlink(missing_ok=True)
        except OSError:
            pass
        run.ready_file = ""

    def _on_ready_file_changed(self, path: str) -> None:
        for run in self._runs.values():
            if run.ready_file == path:
                run.ready_triggered = True
        self._poll()

    def _fail(self, run: RunState) -> None:
        self._error_id = run.item_id
        self._error_label = run.label
        self._error_log = _tail_log(run.log_path, 8)
        self._error_kind = ""
        _log_warn(f"{run.item_id} {run.action_id} ended before it was ready; log: {run.log_path}")
        self.errorChanged.emit()

    def _fail_busy(self, item_id: str) -> None:
        run = self._runs.pop(item_id, None)
        if run is None:
            return
        self._error_id = item_id
        self._error_label = run.label
        self._error_log = _tail_log(run.log_path, 8)
        self._error_kind = "npuBusy"
        _log_warn(f"{item_id} gave up: NPU stayed busy; log: {run.log_path}")
        self._drop_ready_file(run)
        if self._current_id not in self._runs:
            self._current_id = next(iter(self._runs), "")
        self.errorChanged.emit()
        self.statesChanged.emit()
        self._schedule_revert(REVERT_TRIES)

    def _poll(self) -> None:
        changed = False
        ended = False
        ports: set[int] | None = None
        now = time.monotonic()
        to_give_up: list[str] = []
        to_proceed: list[str] = []

        for item_id in list(self._runs.keys()):
            run = self._runs.get(item_id)
            if run is None:
                continue
            if run.phase == "preparing":
                continue
            if run.phase == "waiting":
                if (now - run.waiting_at) * 1000.0 > WAIT_GIVE_UP_MS:
                    to_give_up.append(item_id)
                continue

            if not _proc_alive(run.pid):
                if run.phase == "starting" and run.ready_type != "timeout":
                    self._fail(run)
                _log_info(f"{run.item_id} ended")
                self._drop_ready_file(run)
                self._runs.pop(item_id, None)
                changed = True
                ended = True
                continue

            if run.phase == "starting":
                elapsed_ms = (now - run.started_at) * 1000.0
                is_ready = elapsed_ms >= run.timeout_ms
                if not is_ready and run.ready_type == "file" and run.ready_file:
                    if run.ready_triggered:
                        is_ready = True
                    else:
                        try:
                            st = Path(run.ready_file).stat()
                            if st.st_size > 0 or st.st_mtime_ns > run.ready_mtime_ns:
                                is_ready = True
                        except OSError:
                            pass
                if not is_ready and run.ready_type == "port":
                    if ports is None:
                        ports = _listening_ports()
                    is_ready = run.port in ports
                if is_ready:
                    _log_info(f"{run.item_id} running after {int(elapsed_ms)} ms")
                    run.phase = "running"
                    self._drop_ready_file(run)
                    changed = True
            elif run.phase == "stopping":
                elapsed_ms = (now - run.stopping_at) * 1000.0
                if run.signals_sent < 1 and elapsed_ms > STOP_TERM_MS:
                    _log_warn(f"{run.item_id} still running after Stop: SIGTERM")
                    self._signal_session(run.pid, signal.SIGTERM)
                    run.signals_sent = 1
                elif run.signals_sent < 2 and elapsed_ms > STOP_KILL_MS:
                    _log_warn(f"{run.item_id} still running after SIGTERM: SIGKILL")
                    self._signal_session(run.pid, signal.SIGKILL)
                    run.signals_sent = 2
                elif elapsed_ms > STOP_GIVE_UP_MS:
                    _log_warn(f"{run.item_id} still running after Stop")
                    run.phase = run.stopped_from or "running"
                    run.signals_sent = 0
                    changed = True

        for item_id, run in list(self._runs.items()):
            if run.phase == "waiting" and not self._others_on_npu(item_id) and item_id not in to_give_up:
                to_proceed.append(item_id)

        for item_id in to_give_up:
            self._fail_busy(item_id)
        for item_id in to_proceed:
            _log_info(f"{item_id} - NPU is free, starting")
            self._proceed(item_id)
            changed = True

        if self._current_id not in self._runs:
            prev = self._current_id
            self._current_id = next(iter(self._runs), "")
            changed = changed or (prev != self._current_id)

        follow = any(run.phase != "preparing" for run in self._runs.values())
        if not follow:
            self._timer.stop()
        if changed:
            self.statesChanged.emit()
        if ended:
            self._schedule_revert(REVERT_TRIES)

    # ---- optional NPU partition management ----

    def _refresh_npu(self) -> None:
        mode = _npu_text(_read_npu())
        if mode != self._npu_mode:
            self._npu_mode = mode
            self.npuChanged.emit()

    def _apply_partition(self, preset: str, item_id: str) -> None:
        if self._part_proc is not None:
            self._queued_preset = preset
            self._queued_item = item_id
            return
        script = self._registry.partition_script
        run = self._runs.get(item_id) if item_id else None
        log_path = run.log_path if run is not None else (_log_dir() / "npu-partition.log")
        _append_log(log_path, f"bash {script} --preset {preset}")
        self._part_preset = preset
        self._part_item = item_id
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "ab") as log_fh:
                self._part_proc = subprocess.Popen(
                    ["/bin/bash", script, "--preset", preset],
                    stdin=subprocess.DEVNULL,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                )
            self._part_timer.start()
        except OSError:
            self._partition_done(False)

    def _check_partition_proc(self) -> None:
        if self._part_proc is None:
            self._part_timer.stop()
            return
        rc = self._part_proc.poll()
        if rc is None:
            return
        self._part_timer.stop()
        self._part_proc = None
        self._partition_done(rc == 0)

    def _partition_done(self, ok: bool) -> None:
        preset = self._part_preset
        item_id = self._part_item
        self._refresh_npu()
        applied = ok and _npu_matches(_read_npu(), preset)
        _log_info(f"NPU partition {preset} {'applied' if applied else 'NOT applied'} -> {self._npu_mode}")

        if item_id:
            run = self._runs.get(item_id)
            if run is not None and run.phase == "preparing":
                if not applied and run.partition_tries + 1 < PARTITION_TRIES:
                    run.partition_tries += 1
                    _log_info(f"{item_id} - NPU still busy, retrying ({run.partition_tries})")
                    QTimer.singleShot(
                        PARTITION_GAP_MS,
                        lambda iid=item_id: self._retry_partition(iid),
                    )
                elif not applied:
                    self._fail_busy(item_id)
                elif not self._start_run(run):
                    self._fail(run)
                    self._runs.pop(item_id, None)
                    if self._current_id not in self._runs:
                        self._current_id = next(iter(self._runs), "")
                self.statesChanged.emit()
        elif not applied:
            if self._revert_left > 0:
                self._revert_timer.start(REVERT_GAP_MS)
            else:
                if not self._revert_slow:
                    _log_warn(
                        f"NPU is in use; partition reverts to {preset} once free "
                        f"(retrying every {REVERT_SLOW_MS // 1000}s)"
                    )
                self._revert_slow = True
                self._revert_left = 1
                self._revert_timer.start(REVERT_SLOW_MS)
        else:
            self._revert_slow = False

        if self._queued_preset or self._queued_item:
            qp, qi = self._queued_preset, self._queued_item
            self._queued_preset = ""
            self._queued_item = ""
            if not qi:
                self._revert_timer.start(0)
            else:
                self._apply_partition(qp, qi)

    def _retry_partition(self, item_id: str) -> None:
        run = self._runs.get(item_id)
        if run is not None and run.phase == "preparing":
            self._apply_partition(run.partition, item_id)

    def _schedule_revert(self, tries: int) -> None:
        if not self._registry.partition_script:
            return
        self._revert_left = tries
        self._revert_timer.start(REVERT_GAP_MS)

    def _revert_tick(self) -> None:
        if any(run.npu for run in self._runs.values()) or self._revert_left <= 0:
            return
        self._refresh_npu()
        preset = self._registry.default_partition
        if _npu_matches(_read_npu(), preset):
            self._revert_slow = False
            return
        if self._part_proc is not None:
            self._revert_timer.start(REVERT_GAP_MS)
            return
        self._revert_left -= 1
        self._apply_partition(preset, "")


class LoadMonitor(QObject):
    """Monitors optional GenAI/DX-LLM NPU model load progress for LoadingPanel.qml."""

    loadingChanged = Signal()

    def __init__(
        self,
        launcher: Launcher,
        memory_cli: str = "",
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._launcher = launcher
        self._cli = memory_cli if (memory_cli and os.access(memory_cli, os.X_OK)) else ""
        self._loading: dict[str, Any] = {"active": False}
        self._active = False
        self._item_id = ""
        self._label = ""
        self._model = ""
        self._expect_mb = 0.0
        self._launcher.statesChanged.connect(self._on_states_changed)
        self._launcher.launched.connect(self._begin)

    @Property("QVariantMap", notify=loadingChanged)
    def loading(self) -> dict[str, Any]:
        return self._loading

    def _begin(self, item_id: str, _action_id: str, label: str, progress: dict[str, Any]) -> None:
        self._item_id = item_id
        self._label = label
        self._model = str(progress.get("model", "") or "")
        self._expect_mb = float(progress.get("expectMB", 0) or 0)
        self._active = True
        self._on_states_changed()

    def _on_states_changed(self) -> None:
        if not self._active:
            return
        run = self._launcher.states.get(self._item_id, {})
        phase = str(run.get("phase", ""))
        if not phase or phase in ("stopping", "running"):
            self._active = False
            self._set_loading({"active": False})
            return
        stage = "boot" if phase == "starting" else "prepare"
        self._set_loading(
            {
                "active": True,
                "itemId": self._item_id,
                "label": self._label,
                "model": self._model,
                "stage": stage,
                "fraction": -1.0,
                "loadedMB": 0.0,
                "expectMB": self._expect_mb,
                "etaSec": -1.0,
            }
        )

    def _set_loading(self, data: dict[str, Any]) -> None:
        if data != self._loading:
            self._loading = data
            self.loadingChanged.emit()


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DEEPX AI Demo Launcher")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fullscreen", action="store_true", help="Start in full screen.")
    mode.add_argument("--windowed", action="store_true", help="Start in a window.")
    parser.add_argument(
        "--language",
        choices=LANGUAGES,
        help="Start in this language (en, ko, ja, zh, zh-TW).",
    )
    parser.add_argument(
        "--backend",
        choices=BACKENDS,
        help="Default demo backend (cpp or python).",
    )
    parser.add_argument(
        "--config",
        default="",
        metavar="demos.json",
        help="Path to the demo configuration JSON file.",
    )
    parser.add_argument(
        "--bake-thumbs",
        default="",
        metavar="WxH,WxH",
        help="Pre-render thumbnails for given window sizes, then quit.",
    )
    return parser.parse_args(argv)


def _bake_thumbs(win: QQuickWindow, provider: ImageProvider, sizes: list[QSize], idx: int = 0) -> None:
    if idx >= len(sizes):
        _log_info(f"baked {provider.thumbs_made} thumbnails")
        QGuiApplication.quit()
        return
    win.resize(sizes[idx])
    win.show()
    state = {"last": -1, "ticks": 0}
    timer = QTimer(win)
    timer.setInterval(500)

    def _tick() -> None:
        made = provider.thumbs_made
        state["ticks"] += 1
        if (made == state["last"] and made > 0) or state["ticks"] > 20:
            timer.stop()
            timer.deleteLater()
            _bake_thumbs(win, provider, sizes, idx + 1)
        state["last"] = made

    timer.timeout.connect(_tick)
    timer.start()


def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else argv
    args = _parse_args(raw_argv)

    bake = bool(args.bake_thumbs)
    if bake and not os.environ.get("QT_QPA_PLATFORM"):
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
    if not os.environ.get("QT_QUICK_BACKEND"):
        QQuickWindow.setGraphicsApi(QSGRendererInterface.GraphicsApi.Software)

    qt_app = QGuiApplication([sys.argv[0]])
    qt_app.setApplicationName("DEEPX Demo Launcher")
    qt_app.setOrganizationName("DEEPX")

    root = Path(os.environ.get("DX_LAUNCHER_ROOT", str(_ROOT))).resolve()
    chip_icon = root / "res" / "dx-m1.jpg"
    if chip_icon.is_file():
        qt_app.setWindowIcon(QIcon(str(chip_icon)))

    _load_fonts(root)

    settings = AppSettings(root)
    if args.language:
        settings.set_language(args.language)
    if args.backend:
        settings.set_backend(args.backend)

    demos = DemoRegistry(root, args.config)
    launcher = Launcher(demos, settings, reconcile_npu=not bake)
    load_monitor = LoadMonitor(launcher, demos.memory_cli)

    start_fullscreen = (
        True
        if args.fullscreen
        else (False if args.windowed else settings.fullscreen)
    )

    thumbs_path = _thumbs_dir(root)
    bake_sizes: list[QSize] = []
    if bake:
        for wh in args.bake_thumbs.split(","):
            parts = wh.strip().lower().split("x")
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                w, h = int(parts[0]), int(parts[1])
                if w > 0 and h > 0:
                    bake_sizes.append(QSize(w, h))
        shutil.rmtree(thumbs_path, ignore_errors=True)
        thumbs_path.mkdir(parents=True, exist_ok=True)

    engine = QQmlApplicationEngine()
    provider = ImageProvider(thumbs_path, bake=bake)
    engine.addImageProvider("deepx", provider)
    ctx = engine.rootContext()
    ctx.setContextProperty("app", settings)
    ctx.setContextProperty("demos", demos)
    ctx.setContextProperty("launcher", launcher)
    ctx.setContextProperty("loadMonitor", load_monitor)

    qml_main = root / "qml" / "Main.qml"
    engine.load(QUrl.fromLocalFile(str(qml_main)))
    if not engine.rootObjects():
        _log_warn(f"failed to load QML UI from {qml_main}")
        return 0 if bake else 1

    win = engine.rootObjects()[0]
    if not isinstance(win, QQuickWindow):
        _log_warn("root QML object is not a QQuickWindow")
        return 1

    qt_app.aboutToQuit.connect(launcher.cleanup)

    if bake:
        _bake_thumbs(win, provider, bake_sizes)
        try:
            return qt_app.exec()
        finally:
            del win
            del engine

    def fit() -> None:
        if win.visibility() in (QWindow.Visibility.FullScreen, QWindow.Visibility.Hidden):
            return
        screen = win.screen()
        if screen is None:
            return
        area = screen.availableGeometry()
        frame = win.frameMargins()
        room = area.size().shrunkBy(frame)
        target = win.size().boundedTo(room)
        if target != win.size():
            win.resize(target)
        outer = target.grownBy(frame)
        win.setFramePosition(
            QPoint(
                area.x() + max(0, (area.width() - outer.width()) // 2),
                area.y() + max(0, (area.height() - outer.height()) // 2),
            )
        )

    if start_fullscreen:
        win.showFullScreen()
    else:
        screen = win.screen()
        if screen is not None:
            win.resize(win.size().boundedTo(screen.availableGeometry().size()))
        fit()
        win.show()
        QTimer.singleShot(300, fit)

    last_vis = {"v": win.visibility()}

    def _on_visibility(vis: QWindow.Visibility) -> None:
        if vis == QWindow.Visibility.FullScreen:
            settings.set_fullscreen(True)
        elif vis in (QWindow.Visibility.Windowed, QWindow.Visibility.Maximized):
            settings.set_fullscreen(False)
        if last_vis["v"] == QWindow.Visibility.FullScreen and vis == QWindow.Visibility.Windowed:
            QTimer.singleShot(150, fit)
        if vis not in (QWindow.Visibility.Hidden, QWindow.Visibility.Minimized):
            last_vis["v"] = vis

    win.visibilityChanged.connect(_on_visibility)
    if win.screen() is not None:
        win.screen().availableGeometryChanged.connect(lambda _geom: fit())
    win.screenChanged.connect(lambda scr: (scr.availableGeometryChanged.connect(lambda _g: fit()), fit()) if scr else None)

    try:
        return qt_app.exec()
    finally:
        del win
        del engine


if __name__ == "__main__":
    sys.exit(main())
