#!/usr/bin/env python3
"""
DEEPX docTR Wide-Screen OCR Demo — Python Backend (DXNN + PyQt5).

Implements the same 2-stage docTR detection + multi-width CRNN recognition pipeline
as apps/paddle-ocr/cpp/docTR-wide using dx_engine and config/models.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    import dx_engine
except ImportError as exc:
    raise RuntimeError(f"dx_engine is required for docTR-wide Python backend: {exc}") from exc

from PyQt5.QtCore import Qt, QTimer, QRectF
from PyQt5.QtGui import QColor, QFont, QFontDatabase, QFontMetricsF, QImage, QPainter, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLayout,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

# Palette & base layout matching apps/paddle-ocr/cpp/docTR-wide/main.cpp
K_BG = "#1e1e1e"
K_PANEL = "#252526"
K_CARD = "#2d2d30"
K_ACCENT = "#2949FF"
K_ACCENT_DARK = "#1332A5"
K_HIGHLIGHT = "#00D7F4"
K_TEXT = "#cccccc"
K_TEXT_DIM = "#858585"
K_BORDER = "#3c3c3c"
BASE_W = 1920.0
BASE_H = 1080.0

DET_SIZE = 1024
REC_HEIGHT = 32
WIDE_CRITICAL_RATIO = 16.0
WIDE_TARGET_RATIO = 14.0
WIDE_OVERLAP = 0.25

FRENCH_VOCAB = (
    "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~°£€¥¢฿"
    "àâéèêëîïôùûüçÀÂÉÈÊËÎÏÔÙÛÜÇ"
)


def notify_launcher_ready() -> None:
    ready_path = os.environ.get("DX_LAUNCHER_READY_FILE", "").strip()
    if not ready_path:
        return
    try:
        p = Path(ready_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("ready\n", encoding="utf-8")
    except OSError:
        pass


def order_points(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = pts[:, 1] - pts[:, 0]
    return np.array(
        [
            pts[np.argmin(s)],
            pts[np.argmin(d)],
            pts[np.argmax(s)],
            pts[np.argmax(d)],
        ],
        dtype=np.float32,
    )


def merge_strings(left: str, right: str, overlap_ratio: float) -> str:
    if len(left) <= 1 or len(right) <= 1:
        return left + right
    ac = left[:-1]
    bc = right[1:]
    maximum = min(len(ac), len(bc))
    expected = int(round(len(right) * overlap_ratio)) - 3
    best_len = 0
    best_cost = 10**9
    for length in range(1, maximum + 1):
        suffix = ac[-length:]
        prefix = bc[:length]
        dist = sum(1 for a, b in zip(suffix, prefix) if a != b)
        cost = dist + abs(length - 1 - expected)
        if cost < best_cost:
            best_cost = cost
            best_len = length
    return ac + bc[best_len:]


class DocTRPipeline:
    def __init__(self, model_dir: Path, config_path: Path, pipeline_id: int = 10) -> None:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        key = f"pipeline_{pipeline_id}"
        if key not in cfg["pipelines"]:
            raise RuntimeError(f"Unknown pipeline ID: {key}")
        self.det_name, self.rec_name = cfg["pipelines"][key]
        self.fast_detector = "fast" in self.det_name
        self.bin_threshold = 0.1 if self.fast_detector else 0.3
        self.box_threshold = 0.1
        self.unclip_ratio = 1.0 if self.fast_detector else 1.5
        self.vocab = list(FRENCH_VOCAB)
        self.blank_index = len(self.vocab)

        det_opt = dx_engine.InferenceOption()
        det_opt.devices = [0]
        det_opt.use_ort = True
        det_opt.buffer_count = 2

        rec_opt = dx_engine.InferenceOption()
        rec_opt.devices = [0]
        rec_opt.use_ort = True
        rec_opt.buffer_count = 4

        det_path = model_dir / cfg["detection_models"][self.det_name]
        if not det_path.is_file():
            raise RuntimeError(f"Missing docTR detector model: {det_path}")
        self.detector = dx_engine.InferenceEngine(str(det_path), det_opt)
        print(f"[MODEL] det {self.det_name} -> {det_path}")

        rec_root = model_dir / cfg["recognition_root"]
        self.widths: list[int] = sorted(int(w) for w in cfg["recognition_widths"])
        self.recognizers: dict[int, Any] = {}
        for w in self.widths:
            stem = f"{self.rec_name}_b1_32x{w}"
            rpath = rec_root / stem / f"{stem}.dxnn"
            if not rpath.is_file():
                raise RuntimeError(f"Missing docTR recognizer model: {rpath}")
            self.recognizers[w] = dx_engine.InferenceEngine(str(rpath), rec_opt)
            print(f"[MODEL] rec {self.rec_name} 32x{w} -> {rpath}")

    def _preprocess_det(self, bgr: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        orig_h, orig_w = bgr.shape[:2]
        scale = min(DET_SIZE / float(orig_w), DET_SIZE / float(orig_h))
        rw = max(1, int(orig_w * scale))
        rh = max(1, int(orig_h * scale))
        resized = bgr if (orig_w == DET_SIZE and orig_h == DET_SIZE) else cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_LINEAR)
        padded = np.zeros((DET_SIZE, DET_SIZE, 3), dtype=np.uint8)
        padded[:rh, :rw] = resized
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        return np.ascontiguousarray(rgb[None], dtype=np.uint8), (orig_w, orig_h, rw, rh)

    def _decode_det(self, logits: np.ndarray, meta: tuple[int, int, int, int]) -> list[tuple[np.ndarray, float]]:
        orig_w, orig_h, rw, rh = meta
        mat = np.asarray(logits, dtype=np.float32).reshape(DET_SIZE, DET_SIZE)
        if self.fast_detector:
            mat = cv2.dilate(mat, np.ones((3, 3), dtype=np.uint8))
        prob = 1.0 / (1.0 + np.exp(-np.clip(mat, -40.0, 40.0)))
        bitmap = (prob >= self.bin_threshold).astype(np.uint8) * 255
        bitmap = cv2.morphologyEx(bitmap, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
        contours, _ = cv2.findContours(bitmap, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = contours[:1000]

        dets: list[tuple[np.ndarray, float]] = []
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw < 2 or bh < 2:
                continue
            local = cnt - np.array([[[x, y]]], dtype=cnt.dtype)
            mask = np.zeros((bh, bw), dtype=np.uint8)
            cv2.fillPoly(mask, [local], 1)
            score = float(cv2.mean(prob[y : y + bh, x : x + bw], mask=mask)[0])
            if score < self.box_threshold:
                continue

            (_, (mw, mh), _) = cv2.minAreaRect(cnt)
            area = (mw + 1.0) * (mh + 1.0)
            perim = 2.0 * (mw + mh) + 2.0
            if area <= 0.0 or perim <= 0.0:
                continue
            radius = max(1, int(math.ceil(area * self.unclip_ratio / perim)))
            rx1 = max(0, x - radius - 2)
            ry1 = max(0, y - radius - 2)
            rx2 = min(DET_SIZE, x + bw + radius + 2)
            ry2 = min(DET_SIZE, y + bh + radius + 2)
            if rx2 <= rx1 or ry2 <= ry1:
                continue
            rmask = np.zeros((ry2 - ry1, rx2 - rx1), dtype=np.uint8)
            cv2.fillPoly(rmask, [cnt - np.array([[[rx1, ry1]]], dtype=cnt.dtype)], 255)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
            rmask = cv2.dilate(rmask, kernel)
            ecnts, _ = cv2.findContours(rmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not ecnts:
                continue
            largest = max(ecnts, key=lambda c: abs(cv2.contourArea(c)))
            abs_pts = largest + np.array([[[rx1, ry1]]], dtype=largest.dtype)
            box = cv2.boxPoints(cv2.minAreaRect(abs_pts))
            poly = order_points(box)
            if np.linalg.norm(poly[2] - poly[0]) < 2.0:
                continue

            poly[:, 0] = np.clip(poly[:, 0], 0.0, float(rw - 1)) * (orig_w / float(rw))
            poly[:, 1] = np.clip(poly[:, 1], 0.0, float(rh - 1)) * (orig_h / float(rh))
            poly[:, 0] = np.clip(poly[:, 0], 0.0, float(orig_w - 1))
            poly[:, 1] = np.clip(poly[:, 1], 0.0, float(orig_h - 1))
            if abs(cv2.contourArea(poly)) >= 1.0:
                dets.append((poly, score))

        dets.sort(key=lambda item: (round(min(item[0][0, 1], item[0][1, 1]) / 10.0), item[0][0, 0]))
        return dets

    @staticmethod
    def _perspective_crop(bgr: np.ndarray, poly: np.ndarray) -> np.ndarray:
        pts = order_points(poly)
        w = max(1, int(round(max(np.linalg.norm(pts[1] - pts[0]), np.linalg.norm(pts[2] - pts[3])))))
        h = max(1, int(round(max(np.linalg.norm(pts[3] - pts[0]), np.linalg.norm(pts[2] - pts[1])))))
        dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        crop = cv2.warpPerspective(
            bgr, cv2.getPerspectiveTransform(pts, dst), (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
        if crop.shape[0] > crop.shape[1] * 2:
            crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return crop

    @staticmethod
    def _split_wide(crop: np.ndarray) -> list[tuple[np.ndarray, float]]:
        h, w = crop.shape[:2]
        if w / float(max(1, h)) <= WIDE_CRITICAL_RATIO:
            return [(crop, 0.0)]
        split_w = max(1, int(math.ceil(h * WIDE_TARGET_RATIO)))
        overlap = int(math.floor(split_w * WIDE_OVERLAP))
        step = max(1, split_w - overlap)
        starts = list(range(0, max(1, w - split_w + 1), step))
        if not starts or starts[-1] + split_w < w:
            starts.append(max(0, w - split_w))
        parts: list[tuple[np.ndarray, float]] = []
        for idx, st in enumerate(starts):
            ov = ((starts[idx - 1] + split_w - st) / float(split_w)) if idx > 0 else 0.0
            parts.append((crop[:, st : st + split_w].copy(), ov))
        return parts

    def _preprocess_rec(self, crop: np.ndarray) -> tuple[int, np.ndarray]:
        h, w = crop.shape[:2]
        norm_w = max(1, int(math.ceil(w * REC_HEIGHT / float(max(1, h)))))
        target_w = next((cw for cw in self.widths if cw >= norm_w), self.widths[-1])
        scale = min(REC_HEIGHT / float(h), target_w / float(w))
        rw = max(1, min(target_w, int(round(w * scale))))
        rh = max(1, min(REC_HEIGHT, int(round(h * scale))))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        resized = cv2.resize(crop, (rw, rh), interpolation=interp)
        padded = np.zeros((REC_HEIGHT, target_w, 3), dtype=np.uint8)
        padded[:rh, :rw] = resized
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        return target_w, np.ascontiguousarray(rgb[None], dtype=np.uint8)

    def _decode_ctc(self, out: np.ndarray) -> tuple[str, float]:
        arr = np.asarray(out, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        best = np.argmax(arr, axis=1)
        max_logits = np.max(arr, axis=1, keepdims=True)
        probs = np.exp(arr - max_logits)
        top_probs = 1.0 / np.sum(probs, axis=1)
        seq_conf = float(np.min(top_probs)) if len(top_probs) else 0.0
        chars: list[str] = []
        prev = -1
        for idx in best:
            i = int(idx)
            if i != prev and i != self.blank_index and 0 <= i < self.blank_index:
                chars.append(self.vocab[i])
            prev = i
        return "".join(chars), seq_conf

    def run(self, bgr: np.ndarray) -> tuple[list[tuple[np.ndarray, str, float]], float]:
        t0 = time.perf_counter()
        det_in, meta = self._preprocess_det(bgr)
        det_job = self.detector.run_async(det_in)
        det_out = self.detector.wait(det_job)[0]
        dets = self._decode_det(det_out, meta)

        # Submit recognition crops asynchronously in small batches matching buffer_count
        pending: list[tuple[int, int, float, int, int]] = []
        decoded: list[list[tuple[str, float, float]]] = []
        for item_idx, (poly, _det_score) in enumerate(dets):
            crop = self._perspective_crop(bgr, poly)
            parts = self._split_wide(crop)
            decoded.append([("", 0.0, 0.0)] * len(parts))
            for part_idx, (part_img, ov) in enumerate(parts):
                tw, rec_in = self._preprocess_rec(part_img)
                job_id = self.recognizers[tw].run_async(rec_in)
                pending.append((item_idx, part_idx, ov, tw, job_id))
                if len(pending) >= 4:
                    pi, pp, pov, ptw, pjob = pending.pop(0)
                    rec_out = self.recognizers[ptw].wait(pjob)[0]
                    txt, conf = self._decode_ctc(rec_out)
                    decoded[pi][pp] = (txt, conf, pov)

        for pi, pp, pov, ptw, pjob in pending:
            rec_out = self.recognizers[ptw].wait(pjob)[0]
            txt, conf = self._decode_ctc(rec_out)
            decoded[pi][pp] = (txt, conf, pov)

        items: list[tuple[np.ndarray, str, float]] = []
        for item_idx, (poly, _det_score) in enumerate(dets):
            parts_dec = decoded[item_idx]
            merged_text = ""
            confs: list[float] = []
            for p_idx, (txt, conf, ov) in enumerate(parts_dec):
                merged_text = txt if p_idx == 0 else merge_strings(merged_text, txt, ov)
                confs.append(conf)
            if merged_text.strip():
                items.append((poly, merged_text, sum(confs) / max(1, len(confs))))
        return items, (time.perf_counter() - t0) * 1000.0

    def dispose(self) -> None:
        try:
            self.detector.dispose()
        except Exception:
            pass
        for eng in self.recognizers.values():
            try:
                eng.dispose()
            except Exception:
                pass


def center_square_crop(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    side = min(h, w)
    x0 = (w - side) // 2
    y0 = (h - side) // 2
    return frame[y0:y0 + side, x0:x0 + side].copy()


def apply_unsharp_mask(frame: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(frame, (0, 0), sigmaX=1.2)
    return cv2.addWeighted(frame, 1.45, blurred, -0.45, 0)


def render_left_overlay(
    bgr: np.ndarray,
    items: list[tuple[np.ndarray, str, float]],
    out_side: int,
) -> QImage:
    if out_side <= 0:
        out_side = bgr.shape[0]
    display = cv2.resize(bgr, (out_side, out_side), interpolation=cv2.INTER_AREA if out_side < bgr.shape[0] else cv2.INTER_LINEAR)
    sx = out_side / max(1.0, float(bgr.shape[1]))
    sy = out_side / max(1.0, float(bgr.shape[0]))
    polys = []
    for poly, text, _ in items:
        if not text:
            continue
        pts = poly.copy().astype(np.float32)
        pts[:, 0] *= sx
        pts[:, 1] *= sy
        polys.append(np.round(pts).astype(np.int32).reshape((-1, 1, 2)))
    if polys:
        overlay = display.copy()
        cv2.fillPoly(overlay, polys, (255, 73, 41))   # BGR #2949FF
        cv2.addWeighted(display, 0.86, overlay, 0.14, 0.0, display)
        stroke = max(1, int(round(out_side / 512.0)))
        cv2.polylines(display, polys, True, (244, 215, 0), stroke, cv2.LINE_AA)  # BGR #00D7F4
    rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    return QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()


def render_right_text_canvas(
    src_shape: tuple[int, int],
    items: list[tuple[np.ndarray, str, float]],
    out_side: int,
    font_family: str,
) -> QImage:
    out_side = max(64, out_side)
    src_h, src_w = src_shape
    canvas = QImage(out_side, out_side, QImage.Format_RGB888)
    canvas.fill(Qt.white)
    painter = QPainter(canvas)
    painter.setRenderHint(QPainter.TextAntialiasing, True)
    painter.setPen(Qt.black)
    sx = out_side / max(1.0, float(src_w))
    sy = out_side / max(1.0, float(src_h))
    font = QFont(font_family)
    for poly, text, _ in items:
        if not text:
            continue
        x1 = float(np.min(poly[:, 0])) * sx
        y1 = float(np.min(poly[:, 1])) * sy
        x2 = float(np.max(poly[:, 0])) * sx
        y2 = float(np.max(poly[:, 1])) * sy
        bw = max(4.0, x2 - x1)
        bh = max(8.0, y2 - y1)
        px = max(8, int(round(bh * 0.78)))
        font.setPixelSize(px)
        fm = QFontMetricsF(font)
        tw = max(1.0, fm.horizontalAdvance(text))
        if tw > bw * 1.05:
            px = max(7, int(round(px * (bw / tw))))
            font.setPixelSize(px)
        painter.setFont(font)
        painter.drawText(QRectF(x1, y1, bw + 4.0, bh + 4.0), Qt.AlignLeft | Qt.AlignVCenter, text)
    painter.end()
    return canvas


class CameraWorker(threading.Thread):
    """Captures camera/video frames continuously at full FPS (matching C++ CameraThread)."""

    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__(daemon=True)
        self.args = args
        self.stop_event = threading.Event()
        self.paused = threading.Event()
        self.sharpness_enabled = bool(args.enable_sharpness)

        self._frame_lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._latest_frame_id = 0
        self._ocr_event = threading.Event()

        self._focus_lock = threading.Lock()
        self._pending_focus: int | None = None
        self.focus_ready = False
        self.focus_supported = False
        self.initial_focus = 0

    def set_focus(self, value: int) -> None:
        with self._focus_lock:
            self._pending_focus = int(np.clip(value, 0, 100))

    def get_latest_frame(self, last_seen_id: int) -> tuple[int, np.ndarray | None]:
        with self._frame_lock:
            if self._latest_frame is None or self._latest_frame_id == last_seen_id:
                return last_seen_id, None
            return self._latest_frame_id, self._latest_frame

    def wait_next_ocr_frame(self, last_seen_id: int, timeout: float = 0.05) -> tuple[int, np.ndarray | None]:
        self._ocr_event.wait(timeout=timeout)
        self._ocr_event.clear()
        return self.get_latest_frame(last_seen_id)

    def run(self) -> None:
        if self.args.video:
            cap = cv2.VideoCapture(self.args.video)
            is_camera = False
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            cap = cv2.VideoCapture(self.args.camera, cv2.CAP_V4L2)
            if not cap.isOpened():
                cap = cv2.VideoCapture(self.args.camera)
            is_camera = True
            if self.args.resolution and "x" in self.args.resolution.lower():
                w_s, h_s = self.args.resolution.lower().split("x", 1)
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(w_s))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(h_s))
            if self.args.fps > 0:
                cap.set(cv2.CAP_PROP_FPS, self.args.fps)
            try:
                cap.set(cv2.CAP_PROP_AUTOFOCUS, 0.0)
                raw_focus = cap.get(cv2.CAP_PROP_FOCUS)
                ui_focus = int(raw_focus / 10.0) if raw_focus is not None else -1
                self.focus_supported = ui_focus >= 0
                self.initial_focus = int(np.clip(ui_focus, 0, 100)) if self.focus_supported else 0
            except Exception:
                self.focus_supported = False
                self.initial_focus = 0
            self.focus_ready = True

        if not cap.isOpened():
            src = self.args.video if self.args.video else f"camera {self.args.camera}"
            print(f"[doctr-py] Failed to open {src}", file=sys.stderr)
            return

        try:
            while not self.stop_event.is_set():
                if is_camera:
                    with self._focus_lock:
                        pf = self._pending_focus
                        self._pending_focus = None
                    if pf is not None:
                        try:
                            cap.set(cv2.CAP_PROP_FOCUS, float(pf) * 10.0)
                        except Exception:
                            pass

                if self.paused.is_set():
                    time.sleep(0.01)
                    continue

                ret, raw = cap.read()
                if not ret or raw is None:
                    if not is_camera:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    time.sleep(0.005)
                    continue

                frame = center_square_crop(raw)
                if self.sharpness_enabled:
                    frame = apply_unsharp_mask(frame)

                with self._frame_lock:
                    self._latest_frame = frame
                    self._latest_frame_id += 1
                self._ocr_event.set()

                if not is_camera:
                    time.sleep(0.08)
        finally:
            if is_camera:
                try:
                    cap.set(cv2.CAP_PROP_AUTOFOCUS, 1.0)
                except Exception:
                    pass
            cap.release()


class OcrWorker(threading.Thread):
    """Runs docTR NPU OCR asynchronously on the latest frame (matching C++ OcrProcessThread)."""

    def __init__(self, pipeline: DocTRPipeline, camera_worker: CameraWorker) -> None:
        super().__init__(daemon=True)
        self.pipeline = pipeline
        self.camera_worker = camera_worker
        self.stop_event = threading.Event()
        self.paused = threading.Event()

        self._res_lock = threading.Lock()
        self._res_id = 0
        self._res_shape: tuple[int, int] = (1024, 1024)
        self._res_items: list[tuple[np.ndarray, str, float]] = []
        self._res_e2e_ms = 0.0

    def get_latest_result(self, last_seen_id: int) -> tuple[int, tuple[int, int], list[tuple[np.ndarray, str, float]], float] | None:
        with self._res_lock:
            if self._res_id == last_seen_id:
                return None
            return self._res_id, self._res_shape, self._res_items, self._res_e2e_ms

    def run(self) -> None:
        last_frame_id = 0
        ready_sent = False
        while not self.stop_event.is_set():
            if self.paused.is_set():
                time.sleep(0.02)
                continue
            fid, frame = self.camera_worker.wait_next_ocr_frame(last_frame_id, timeout=0.05)
            if frame is None:
                continue
            last_frame_id = fid
            items, e2e_ms = self.pipeline.run(frame)
            if not ready_sent:
                ready_sent = True
                notify_launcher_ready()
            with self._res_lock:
                self._res_shape = frame.shape[:2]
                self._res_items = items
                self._res_e2e_ms = e2e_ms
                self._res_id += 1


def _load_ocr_font_family(here: Path) -> str:
    for cand in (
        here.parent.parent / "cpp" / "docTR-wide" / "assets" / "NotoSansJP-VariableFont_wght.ttf",
        here.parent / "engine" / "fonts" / "NotoSansJP-VariableFont_wght.ttf",
    ):
        if cand.is_file():
            fid = QFontDatabase.addApplicationFont(str(cand))
            if fid >= 0:
                fams = QFontDatabase.applicationFontFamilies(fid)
                if fams:
                    return fams[0]
    return "Sans Serif"


def _load_deepx_logo(here: Path, height: int) -> QPixmap:
    repo_root = here.parent.parent.parent.parent
    for cand in (
        repo_root / "assets" / "brand" / "deepx_logo_white.png",
        repo_root / "launcher" / "assets" / "deepx-logo-white.png",
        repo_root / "launcher" / "assets" / "logo.png",
    ):
        if cand.is_file():
            pm = QPixmap(str(cand))
            if not pm.isNull():
                return pm.scaledToHeight(height, Qt.SmoothTransformation)
    return QPixmap()


class DocTRWindow(QWidget):
    """Matches apps/paddle-ocr/cpp/docTR-wide/main.cpp UI (1824x1072 scaled block)."""

    def __init__(self, args: argparse.Namespace, pipeline: DocTRPipeline) -> None:
        super().__init__()
        self._args = args
        self._pipeline = pipeline
        self._here = Path(__file__).resolve().parent
        self._font_family = _load_ocr_font_family(self._here)
        self._ui_scale = 1.0
        self._last_frame: np.ndarray | None = None
        self._last_frame_id = 0
        self._last_ocr_id = 0
        self._last_items: list[tuple[np.ndarray, str, float]] = []
        self._focus_initialized = False

        self.setWindowTitle("DX-M1 Live OCR Demo")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(f"background-color: {K_BG}; color: {K_TEXT};")

        self._camera_worker = CameraWorker(args)
        self._ocr_worker = OcrWorker(pipeline, self._camera_worker)

        self._init_ui()
        self._apply_ui_scale(1.0)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh)
        self._timer.start(16)
        self._camera_worker.start()
        self._ocr_worker.start()

    def _init_ui(self) -> None:
        root_layout = QGridLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)
        root_layout.setSizeConstraint(QLayout.SetNoConstraint)

        self._content = QWidget()
        self._content.setStyleSheet("background: transparent; border: none;")
        outer = QVBoxLayout(self._content)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Title bar
        self._title_bar = QFrame()
        self._title_layout = QHBoxLayout(self._title_bar)
        self._title_layout.setSpacing(0)
        self._title_layout.addStretch(1)

        self._logo_label = QLabel()
        self._logo_label.setStyleSheet("background: transparent; border: none;")
        self._title_layout.addWidget(self._logo_label, 0, Qt.AlignVCenter)

        self._title_label = QLabel("DX-M1 Live OCR Demo")
        self._title_label.setStyleSheet("color: #f4f4f5; background: transparent; border: none;")
        self._title_layout.addWidget(self._title_label, 0, Qt.AlignVCenter)

        self._title_info = QLabel()
        self._title_info.setTextFormat(Qt.RichText)
        self._title_info.setStyleSheet("background: transparent; border: none;")
        self._title_layout.addWidget(self._title_info, 0, Qt.AlignVCenter)
        self._title_layout.addStretch(1)
        outer.addWidget(self._title_bar)

        # Body: Left 1024x1024 + Right 800x1024 (800x800 OCR canvas + 800x224 controls)
        self._body = QWidget()
        self._body.setStyleSheet("background: transparent; border: none;")
        body_lay = QHBoxLayout(self._body)
        body_lay.setContentsMargins(0, 0, 0, 0)
        body_lay.setSpacing(0)

        self._left_label = QLabel("Waiting for camera" if not self._args.video else "Waiting for video")
        self._left_label.setAlignment(Qt.AlignCenter)
        body_lay.addWidget(self._left_label)

        self._right_pane = QWidget()
        self._right_pane.setStyleSheet("background: transparent; border: none;")
        right_col = QVBoxLayout(self._right_pane)
        right_col.setContentsMargins(0, 0, 0, 0)
        right_col.setSpacing(0)

        self._right_label = QLabel("Waiting for OCR")
        self._right_label.setAlignment(Qt.AlignCenter)
        right_col.addWidget(self._right_label)

        # Controls panel
        self._controls_panel = QFrame()
        self._controls_layout = QVBoxLayout(self._controls_panel)

        # Row 1: Sharpness + Pause + E2E FPS metric card
        self._perf_row = QWidget()
        self._perf_row.setStyleSheet("background: transparent; border: none;")
        self._perf_layout = QHBoxLayout(self._perf_row)
        self._perf_layout.setContentsMargins(0, 0, 0, 0)

        self._sharp_cb = QCheckBox("Sharpness")
        self._sharp_cb.setChecked(bool(self._args.enable_sharpness))
        self._sharp_cb.toggled.connect(self._on_sharpness_toggled)
        self._perf_layout.addWidget(self._sharp_cb, 1)

        self._pause_btn = QPushButton("Pause")
        self._pause_btn.setFocusPolicy(Qt.NoFocus)
        self._pause_btn.clicked.connect(self._on_pause_clicked)
        self._perf_layout.addWidget(self._pause_btn)

        self._metric_frame = QFrame()
        self._metric_layout = QHBoxLayout(self._metric_frame)
        self._metric_name = QLabel("E2E FPS")
        self._metric_layout.addWidget(self._metric_name)
        self._metric_layout.addStretch(1)
        self._e2e_value = QLabel("--")
        self._e2e_value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self._metric_layout.addWidget(self._e2e_value)
        self._perf_layout.addWidget(self._metric_frame, 1)

        self._controls_layout.addWidget(self._perf_row)

        # Row 2: AF Control slider
        self._focus_row = QWidget()
        self._focus_row.setStyleSheet("background: transparent; border: none;")
        self._focus_layout = QHBoxLayout(self._focus_row)
        self._focus_layout.setContentsMargins(0, 0, 0, 0)
        self._focus_label = QLabel("AF Control")
        self._focus_slider = QSlider(Qt.Horizontal)
        self._focus_slider.setRange(0, 100)
        self._focus_slider.setEnabled(False)
        self._focus_slider.valueChanged.connect(self._camera_worker.set_focus)
        self._focus_layout.addWidget(self._focus_label)
        self._focus_layout.addWidget(self._focus_slider, 1)
        self._controls_layout.addWidget(self._focus_row)

        # Row 3: Exit button
        action_row = QHBoxLayout()
        action_row.setContentsMargins(0, 0, 0, 0)
        action_row.addStretch(1)
        self._exit_btn = QPushButton("Exit")
        self._exit_btn.setFocusPolicy(Qt.NoFocus)
        self._exit_btn.clicked.connect(self.close)
        action_row.addWidget(self._exit_btn)
        self._controls_layout.addLayout(action_row)

        right_col.addWidget(self._controls_panel)
        body_lay.addWidget(self._right_pane)
        outer.addWidget(self._body)
        root_layout.addWidget(self._content, 0, 0, Qt.AlignCenter)

    def _px(self, base: int, scale: float) -> int:
        return 0 if base == 0 else max(1, int(round(base * scale)))

    def _apply_ui_scale(self, scale: float) -> None:
        self._ui_scale = scale
        px = lambda b: self._px(b, scale)

        left_side = px(1024)
        right_w = px(800)
        title_h = px(48)
        content_w = left_side + right_w
        body_h = left_side

        self._content.setFixedSize(content_w, title_h + body_h)
        self._title_bar.setFixedSize(content_w, title_h)
        self._title_bar.setStyleSheet(
            f"QFrame {{ background-color: {K_PANEL}; border: {px(1)}px solid {K_BORDER}; }}"
        )
        self._title_layout.setContentsMargins(px(24), 0, px(24), 0)

        logo_h = max(16, px(18))
        logo_pm = _load_deepx_logo(self._here, logo_h)
        if not logo_pm.isNull():
            self._logo_label.setPixmap(logo_pm)
        else:
            self._logo_label.setText("DEEPX")
            self._logo_label.setStyleSheet(
                f"color: #ffffff; font-size: {px(20)}px; font-weight: 900; background: transparent; border: none;"
            )

        tf = QFont("Sans", max(10, px(15)), QFont.Bold)
        tf.setPixelSize(px(20))
        self._title_label.setFont(tf)
        self._title_label.setContentsMargins(max(px(12), (logo_h + 1) // 2), 0, 0, 0)
        self._title_info.setText(
            f"<span style='color:{K_TEXT_DIM}; font-size:{px(19)}px;'>&nbsp;&nbsp;|&nbsp;&nbsp;docTR:&nbsp;</span>"
            f"<span style='color:{K_HIGHLIGHT}; font-size:{px(19)}px; font-weight:600;'>{self._pipeline.det_name}</span>"
            f"<span style='color:{K_TEXT_DIM}; font-size:{px(17)}px;'> (DET)&nbsp;&nbsp;+&nbsp;&nbsp;</span>"
            f"<span style='color:{K_HIGHLIGHT}; font-size:{px(19)}px; font-weight:600;'>{self._pipeline.rec_name}</span>"
            f"<span style='color:{K_TEXT_DIM}; font-size:{px(17)}px;'> (RET)</span>"
        )

        self._body.setFixedSize(content_w, body_h)
        img_css = (
            f"border: {px(2)}px solid {K_BORDER}; background-color: {K_PANEL}; "
            f"color: {K_TEXT_DIM}; font-size: {px(20)}px;"
        )
        self._left_label.setFixedSize(left_side, left_side)
        self._left_label.setStyleSheet(img_css)

        self._right_pane.setFixedSize(right_w, body_h)
        self._right_label.setFixedSize(right_w, right_w)
        self._right_label.setStyleSheet(img_css)

        self._controls_panel.setFixedSize(right_w, body_h - right_w)
        self._controls_panel.setStyleSheet(
            f"QFrame {{ background-color: {K_PANEL}; border: {px(1)}px solid {K_BORDER}; }}"
        )
        self._controls_layout.setContentsMargins(px(18), px(14), px(18), px(14))
        self._controls_layout.setSpacing(px(10))

        self._perf_row.setFixedHeight(px(72))
        self._perf_layout.setSpacing(px(16))
        self._sharp_cb.setStyleSheet(
            f"QCheckBox {{ color: {K_TEXT_DIM}; font-size: {px(20)}px; font-weight: 600; "
            f"border: none; background: transparent; spacing: {px(12)}px; }}"
            f"QCheckBox::indicator {{ width: {px(24)}px; height: {px(24)}px; }}"
            f"QCheckBox::indicator:unchecked {{ border: {px(2)}px solid {K_BORDER}; background: {K_CARD}; border-radius: {px(5)}px; }}"
            f"QCheckBox::indicator:checked {{ border: {px(2)}px solid {K_ACCENT}; background: {K_ACCENT}; border-radius: {px(5)}px; }}"
        )
        self._pause_btn.setFixedSize(px(152), px(72))
        self._pause_btn.setStyleSheet(
            f"QPushButton {{ color: #f4f4f5; background-color: {K_CARD}; border: {px(1)}px solid {K_BORDER}; "
            f"border-radius: {px(8)}px; font-size: {px(20)}px; font-weight: 600; }}"
            f"QPushButton:hover {{ background-color: #36363a; border-color: {K_ACCENT}; }}"
            f"QPushButton:pressed {{ background-color: {K_ACCENT_DARK}; }}"
        )
        self._metric_frame.setFixedHeight(px(72))
        self._metric_frame.setStyleSheet(
            f"QFrame {{ background-color: {K_CARD}; border: {px(1)}px solid {K_BORDER}; border-radius: {px(8)}px; }}"
        )
        self._metric_layout.setContentsMargins(px(18), px(8), px(18), px(8))
        self._metric_layout.setSpacing(px(18))
        self._metric_name.setStyleSheet(
            f"font-size: {px(18)}px; font-weight: bold; color: {K_TEXT_DIM}; border: none; background: transparent;"
        )
        self._e2e_value.setStyleSheet(
            f"font-size: {px(32)}px; font-weight: bold; color: {K_ACCENT}; border: none; background: transparent;"
        )

        self._focus_row.setFixedHeight(px(48))
        self._focus_layout.setSpacing(px(16))
        self._focus_label.setFixedWidth(px(126))
        self._focus_label.setStyleSheet(
            f"color: {K_TEXT_DIM}; font-size: {px(18)}px; font-weight: 600; border: none; background: transparent;"
        )
        groove_h = px(8)
        handle_sz = max(groove_h, px(22))
        self._focus_slider.setStyleSheet(
            f"QSlider::groove:horizontal {{ height: {groove_h}px; background: {K_BORDER}; border-radius: {groove_h // 2}px; }}"
            f"QSlider::handle:horizontal {{ background: {K_ACCENT}; width: {handle_sz}px; margin: -{(handle_sz - groove_h) // 2}px 0; border-radius: {handle_sz // 2}px; }}"
            f"QSlider::sub-page:horizontal {{ background: {K_ACCENT_DARK}; border-radius: {groove_h // 2}px; }}"
        )

        self._exit_btn.setFixedSize(px(180), px(44))
        self._exit_btn.setStyleSheet(
            f"QPushButton {{ color: #f4f4f5; background-color: {K_CARD}; border: {px(1)}px solid {K_BORDER}; "
            f"border-radius: {px(8)}px; font-size: {px(18)}px; font-weight: 600; }}"
            f"QPushButton:hover {{ background-color: #36363a; border-color: {K_ACCENT}; }}"
            f"QPushButton:pressed {{ background-color: {K_ACCENT_DARK}; }}"
        )

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        scale = float(np.clip(min(self.width() / BASE_W, self.height() / BASE_H), 0.25, 4.0))
        if abs(scale - self._ui_scale) > 0.01:
            self._apply_ui_scale(scale)

    def _on_sharpness_toggled(self, checked: bool) -> None:
        self._camera_worker.sharpness_enabled = checked

    def _on_pause_clicked(self) -> None:
        if self._camera_worker.paused.is_set():
            self._camera_worker.paused.clear()
            self._ocr_worker.paused.clear()
            self._pause_btn.setText("Pause")
        else:
            self._camera_worker.paused.set()
            self._ocr_worker.paused.set()
            self._pause_btn.setText("Resume")

    def _refresh(self) -> None:
        if not self._focus_initialized and self._camera_worker.focus_ready:
            self._focus_initialized = True
            self._focus_slider.blockSignals(True)
            self._focus_slider.setValue(self._camera_worker.initial_focus)
            self._focus_slider.blockSignals(False)
            self._focus_slider.setEnabled(self._camera_worker.focus_supported and not bool(self._args.video))

        ocr_res = self._ocr_worker.get_latest_result(self._last_ocr_id)
        if ocr_res is not None:
            self._last_ocr_id, src_shape, items, e2e_ms = ocr_res
            self._last_items = items
            right_side = max(64, self._right_label.contentsRect().width())
            right_img = render_right_text_canvas(src_shape, items, right_side, self._font_family)
            self._right_label.setPixmap(QPixmap.fromImage(right_img))
            self._e2e_value.setText(f"{1000.0 / max(1e-6, e2e_ms):.2f}" if e2e_ms > 0.0 else "--")

        fid, frame = self._camera_worker.get_latest_frame(self._last_frame_id)
        if frame is not None:
            self._last_frame_id = fid
            self._last_frame = frame
            left_side = max(64, self._left_label.contentsRect().width())
            left_img = render_left_overlay(frame, self._last_items, left_side)
            self._left_label.setPixmap(QPixmap.fromImage(left_img))
        elif ocr_res is not None and self._last_frame is not None:
            left_side = max(64, self._left_label.contentsRect().width())
            left_img = render_left_overlay(self._last_frame, self._last_items, left_side)
            self._left_label.setPixmap(QPixmap.fromImage(left_img))

    def keyPressEvent(self, event) -> None:  # type: ignore[override]
        if event.key() in (Qt.Key_Escape, Qt.Key_Q):
            self.close()
            return
        if event.key() == Qt.Key_Space:
            self._on_pause_clicked()
            return
        if event.key() == Qt.Key_F:
            if self.isFullScreen():
                self.showNormal()
            else:
                self.showFullScreen()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self.hide()
        self._timer.stop()
        self._camera_worker.stop_event.set()
        self._ocr_worker.stop_event.set()
        self._camera_worker.join(timeout=1.5)
        self._ocr_worker.join(timeout=1.5)
        self._pipeline.dispose()
        super().closeEvent(event)


def _app_stylesheet() -> str:
    return (
        f"QWidget {{ background-color: {K_BG}; color: {K_TEXT}; }}\n"
        f"QLabel {{ color: {K_TEXT}; }}\n"
    )


def main() -> int:
    here = Path(__file__).resolve().parent
    default_cfg = here.parent.parent / "cpp" / "docTR-wide" / "config" / "models.json"

    parser = argparse.ArgumentParser(description="DEEPX docTR Wide-Screen OCR (Python DXNN)")
    parser.add_argument("-m_dir", "--model-dir", required=True)
    parser.add_argument("--config", default=str(default_cfg))
    parser.add_argument("-p", "--pipeline", "--pipeline-id", dest="pipeline", type=int, default=10)
    parser.add_argument("-v", "--video", default="")
    parser.add_argument("-c", "--camera", type=int, default=0)
    parser.add_argument("-r", "--resolution", default="1920x1080")
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--enable-sharpness", action="store_true")
    parser.add_argument("--windowed", action="store_true")
    args = parser.parse_args()

    pipeline = DocTRPipeline(Path(args.model_dir), Path(args.config), args.pipeline)
    app = QApplication(sys.argv)
    app.setStyleSheet(_app_stylesheet())
    win = DocTRWindow(args, pipeline)
    if args.windowed:
        win.resize(1600, 900)
        win.show()
    else:
        win.showFullScreen()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
