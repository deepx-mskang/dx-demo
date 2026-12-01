#!/usr/bin/env python3
"""
Autoware Dual-Model Road Scene Perception (EgoLanes + AutoSpeed) — Python Backend.

Runs EgoLanes (lane segmentation) and AutoSpeed (object detection: In Path / Cut In/Out)
simultaneously on the DEEPX DX-M1 NPU via dx_engine, with a PyQt5 fullscreen display.
"""

from __future__ import annotations

import argparse
from collections import deque
import os
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

try:
    import dx_engine
except ImportError as exc:
    raise RuntimeError(f"dx_engine is required for Autoware Python backend: {exc}") from exc

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import QApplication, QLabel, QMainWindow, QPushButton, QSizePolicy, QVBoxLayout, QWidget

WINDOW_TITLE = "AUTOWARE - EgoLanes + AutoSpeed (Python)"
PAD_VALUE = 114
AUTO_SPEED_CLASSES = 4
AUTO_FILL_ALPHA = 0.14

LANE_COLORS_BGR = (
    (255, 153, 0),    # Ego-left / blue-cyan
    (255, 56, 255),   # Ego-right / magenta
    (87, 255, 87),    # Adjacent / green
)

AUTO_COLORS_BGR = (
    (128, 128, 128),  # Background / other
    (0, 0, 255),      # In Path (red)
    (0, 255, 255),    # Cut In/Out (yellow)
    (255, 255, 0),    # Adjacent (cyan)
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


def inspect_input(engine: "dx_engine.InferenceEngine", name: str) -> tuple[int, int, bool, np.dtype]:
    infos = engine.get_input_tensors_info()
    if not infos:
        raise RuntimeError(f"{name} has no input tensor")
    info = infos[0]
    shape = list(info["shape"])
    dtype = np.dtype(info["dtype"])
    if len(shape) != 4 or shape[0] != 1:
        raise RuntimeError(f"{name} expects batch-1 rank-4 input, got {shape}")
    if shape[3] == 3:
        nhwc = True
        h, w = int(shape[1]), int(shape[2])
    elif shape[1] == 3:
        nhwc = False
        h, w = int(shape[2]), int(shape[3])
    else:
        raise RuntimeError(f"{name} RGB axis not found in {shape}")
    return w, h, nhwc, dtype


def pack_rgb(rgb: np.ndarray, nhwc: bool, dtype: np.dtype) -> np.ndarray:
    if dtype == np.uint8:
        arr = rgb if nhwc else np.transpose(rgb, (2, 0, 1))
        return np.ascontiguousarray(arr[None], dtype=np.uint8)
    arr = rgb.astype(np.float32) * (1.0 / 255.0)
    if not nhwc:
        arr = np.transpose(arr, (2, 0, 1))
    return np.ascontiguousarray(arr[None], dtype=np.float32)


def prepare_egolanes(frame: np.ndarray, w: int, h: int, nhwc: bool, dtype: np.dtype) -> np.ndarray:
    resized = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return pack_rgb(rgb, nhwc, dtype)


def prepare_autospeed(
    frame: np.ndarray, w: int, h: int, nhwc: bool, dtype: np.dtype
) -> tuple[np.ndarray, tuple[int, int, float, int, int]]:
    orig_h, orig_w = frame.shape[:2]
    scale = min(w / float(orig_w), h / float(orig_h))
    rw = max(1, int(orig_w * scale))
    rh = max(1, int(orig_h * scale))
    pad_x = (w - rw) // 2
    pad_y = (h - rh) // 2
    resized = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((h, w, 3), PAD_VALUE, dtype=np.uint8)
    canvas[pad_y : pad_y + rh, pad_x : pad_x + rw] = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return pack_rgb(canvas, nhwc, dtype), (orig_w, orig_h, scale, pad_x, pad_y)


def render_egolanes(frame: np.ndarray, lane_out: np.ndarray, threshold: float) -> np.ndarray:
    arr = np.asarray(lane_out, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[0] != 1:
        return frame.copy()
    if 1 <= arr.shape[1] <= 4:
        # [1, C, H, W]
        c, h, w = arr.shape[1], arr.shape[2], arr.shape[3]
        small = np.zeros((h, w, 3), dtype=np.uint8)
        for ch in range(min(3, c)):
            small[arr[0, ch] > threshold] = LANE_COLORS_BGR[ch]
    else:
        # [1, H, W, C]
        h, w, c = arr.shape[1], arr.shape[2], arr.shape[3]
        small = np.zeros((h, w, 3), dtype=np.uint8)
        for ch in range(min(3, c)):
            small[arr[0, :, :, ch] > threshold] = LANE_COLORS_BGR[ch]
    overlay = cv2.resize(small, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
    return cv2.addWeighted(frame, 1.0, overlay, 0.55, 0.0)


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> list[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_thresh]
    return keep


def decode_autospeed(
    auto_out: np.ndarray,
    ctx: tuple[int, int, float, int, int],
    score_thresh: float,
    iou_thresh: float,
) -> list[tuple[int, int, int, int, float, int]]:
    arr = np.asarray(auto_out, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        return []
    if arr.shape[0] == 4 + AUTO_SPEED_CLASSES or arr.shape[0] < arr.shape[1]:
        arr = arr.T  # [N, C]
    if arr.shape[1] < 4 + AUTO_SPEED_CLASSES:
        return []

    logits = np.clip(arr[:, 4 : 4 + AUTO_SPEED_CLASSES], -60.0, 60.0)
    probs = 1.0 / (1.0 + np.exp(-logits))
    cls_ids = np.argmax(probs, axis=1)
    best_scores = probs[np.arange(len(probs)), cls_ids]

    mask = best_scores > score_thresh
    if not np.any(mask):
        return []

    sel = arr[mask]
    scores = best_scores[mask]
    classes = cls_ids[mask]
    cx, cy, bw, bh = sel[:, 0], sel[:, 1], sel[:, 2], sel[:, 3]
    boxes = np.stack([cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5], axis=1)

    keep = nms_boxes(boxes, scores, iou_thresh)
    orig_w, orig_h, scale, pad_x, pad_y = ctx
    results: list[tuple[int, int, int, int, float, int]] = []
    for idx in keep:
        x1 = int(np.clip(np.floor((boxes[idx, 0] - pad_x) / scale), 0, orig_w))
        y1 = int(np.clip(np.floor((boxes[idx, 1] - pad_y) / scale), 0, orig_h))
        x2 = int(np.clip(np.ceil((boxes[idx, 2] - pad_x) / scale), 0, orig_w))
        y2 = int(np.clip(np.ceil((boxes[idx, 3] - pad_y) / scale), 0, orig_h))
        if x2 > x1 and y2 > y1:
            results.append((x1, y1, x2, y2, float(scores[idx]), int(classes[idx])))
    return results


def draw_autospeed(frame: np.ndarray, detections: list[tuple[int, int, int, int, float, int]]) -> None:
    if not detections:
        return
    for x1, y1, x2, y2, _score, cls_id in detections:
        color = AUTO_COLORS_BGR[cls_id] if 0 <= cls_id < 4 else AUTO_COLORS_BGR[0]
        roi = frame[y1:y2, x1:x2]
        if roi.size > 0:
            tint = np.empty_like(roi)
            tint[:] = color
            cv2.addWeighted(roi, 1.0 - AUTO_FILL_ALPHA, tint, AUTO_FILL_ALPHA, 0.0, roi)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1, cv2.LINE_8)

    for target_cls in (2, 1):
        label = "In Path" if target_cls == 1 else "Cut In/Out"
        color = AUTO_COLORS_BGR[target_cls]
        text_color = (255, 255, 255) if target_cls == 1 else (20, 20, 20)
        for x1, y1, x2, y2, _score, cls_id in detections:
            if cls_id != target_cls:
                continue
            scale = float(np.clip(min((x2 - x1) / 220.0, (y2 - y1) / 100.0) * 0.65, 0.35, 0.75))
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            bx = max(0, min(x1, frame.shape[1] - (tw + 8)))
            by = max(0, y1 - (th + 6))
            cv2.rectangle(frame, (bx, by), (bx + tw + 8, by + th + 6), color, -1)
            cv2.putText(frame, label, (bx + 4, by + th + 2), cv2.FONT_HERSHEY_SIMPLEX, scale, text_color, 1, cv2.LINE_AA)


def draw_hud(frame: np.ndarray, fps: float, det_count: int) -> None:
    h, w = frame.shape[:2]
    title = "DEEPX | AUTOWARE - EgoLanes + AutoSpeed (Python)"
    (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
    px = max(12, (w - tw - 32) // 2)
    panel = frame[12 : 12 + th + 22, px : min(w - 10, px + tw + 32)]
    if panel.size > 0:
        overlay = np.full_like(panel, (25, 20, 16))
        cv2.addWeighted(panel, 0.34, overlay, 0.66, 0.0, panel)
        cv2.rectangle(frame, (px, 12), (min(w - 10, px + tw + 32), 12 + th + 22), (122, 104, 85), 1)
        cv2.rectangle(frame, (px, 12 + th + 19), (min(w - 10, px + tw + 32), 12 + th + 22), (255, 73, 41), -1)
        cv2.putText(frame, title, (px + 16, 12 + th + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245, 247, 252), 2, cv2.LINE_AA)

    stat_text = f"FPS: {fps:.1f}  |  Objects: {det_count}"
    (sw, sh), _ = cv2.getTextSize(stat_text, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
    cv2.rectangle(frame, (16, 16), (16 + sw + 24, 16 + sh + 20), (20, 24, 30), -1)
    cv2.rectangle(frame, (16, 16), (16 + sw + 24, 16 + sh + 20), (85, 104, 122), 1)
    cv2.putText(frame, stat_text, (28, 16 + sh + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (160, 245, 120), 2, cv2.LINE_AA)


class AutowareWorker(threading.Thread):
    def __init__(self, args: argparse.Namespace, out_queue: "queue.Queue[np.ndarray]") -> None:
        super().__init__(daemon=True)
        self.args = args
        self.out_queue = out_queue
        self.stop_event = threading.Event()

        opt = dx_engine.InferenceOption()
        opt.devices = [args.device]
        opt.buffer_count = max(2, args.buffer_count)

        self.ego_engine = dx_engine.InferenceEngine(args.egolanes_model, opt)
        self.auto_engine = dx_engine.InferenceEngine(args.autospeed_model, opt)
        self.ego_in = inspect_input(self.ego_engine, "EgoLanes")
        self.auto_in = inspect_input(self.auto_engine, "AutoSpeed")
        print(f"EgoLanes: {args.egolanes_model} input={self.ego_in[:2]}")
        print(f"AutoSpeed: {args.autospeed_model} input={self.auto_in[:2]}")

    def _submit_frame(
        self, cap: cv2.VideoCapture
    ) -> tuple[np.ndarray, int, int, tuple[int, int, float, int, int]] | None:
        ret, frame = cap.read()
        if not ret or frame is None:
            if self.args.loop:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = cap.read()
            if not ret or frame is None:
                return None
        ego_inp = prepare_egolanes(frame, *self.ego_in)
        auto_inp, ctx = prepare_autospeed(frame, *self.auto_in)
        ego_job = self.ego_engine.run_async(ego_inp)
        auto_job = self.auto_engine.run_async(auto_inp)
        return frame, ego_job, auto_job, ctx

    def run(self) -> None:
        cap = cv2.VideoCapture(self.args.video)
        if not cap.isOpened():
            print(f"[autoware-py] Failed to open video: {self.args.video}", file=sys.stderr)
            return
        fps_smooth = 0.0
        t_prev = time.perf_counter()
        frame_idx = 0
        inflight: deque[tuple[np.ndarray, int, int, tuple[int, int, float, int, int]]] = deque()
        max_inflight = max(1, min(self.args.queue_size, self.args.buffer_count))
        eof = False
        try:
            while not self.stop_event.is_set():
                while not eof and len(inflight) < max_inflight:
                    if self.args.max_frames > 0 and (frame_idx + len(inflight)) >= self.args.max_frames:
                        eof = True
                        break
                    submitted = self._submit_frame(cap)
                    if submitted is None:
                        eof = True
                        break
                    inflight.append(submitted)

                if not inflight:
                    break

                frame, ego_job, auto_job, ctx = inflight.popleft()
                ego_out = self.ego_engine.wait(ego_job)[0]
                auto_out = self.auto_engine.wait(auto_job)[0]

                rendered = render_egolanes(frame, ego_out, self.args.lane_thres)
                dets = decode_autospeed(auto_out, ctx, self.args.score_thres, self.args.iou_thres)
                draw_autospeed(rendered, dets)

                now = time.perf_counter()
                dt = max(1e-6, now - t_prev)
                t_prev = now
                inst = 1.0 / dt
                fps_smooth = inst if fps_smooth <= 0.0 else (fps_smooth * 0.85 + inst * 0.15)
                draw_hud(rendered, fps_smooth, len(dets))

                frame_idx += 1
                if frame_idx == 1:
                    notify_launcher_ready()
                if self.args.log_interval > 0 and frame_idx % self.args.log_interval == 0:
                    print(
                        f"frame {frame_idx}: FPS={fps_smooth:.2f} det={len(dets)} inflight={len(inflight)}/{max_inflight}",
                        flush=True,
                    )

                if self.out_queue.full():
                    try:
                        self.out_queue.get_nowait()
                    except queue.Empty:
                        pass
                self.out_queue.put(rendered)
        finally:
            while inflight:
                _, ej, aj, _ = inflight.popleft()
                try:
                    self.ego_engine.wait(ej)
                except Exception:
                    pass
                try:
                    self.auto_engine.wait(aj)
                except Exception:
                    pass
            cap.release()
            for eng in (self.ego_engine, self.auto_engine):
                try:
                    eng.dispose()
                except Exception:
                    pass


class AutowareWindow(QMainWindow):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__()
        self.setWindowTitle(WINDOW_TITLE)
        self.setStyleSheet("background-color: #05080d;")
        self._out_queue: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=2)
        self._worker = AutowareWorker(args, self._out_queue)

        central = QWidget(self)
        self.setCentralWidget(central)
        lay = QVBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        self._label = QLabel()
        self._label.setAlignment(Qt.AlignCenter)
        self._label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self._label.setMinimumSize(1, 1)
        lay.addWidget(self._label)

        self._exit_btn: QPushButton | None = None
        if args.exit_btn:
            self._exit_btn = QPushButton("X", self)
            self._exit_btn.setFixedSize(36, 36)
            self._exit_btn.setCursor(Qt.PointingHandCursor)
            self._exit_btn.setStyleSheet(
                "QPushButton { background-color: rgba(48,45,45,230); color: #ddd; "
                "border: 1px solid #444; border-radius: 6px; font-weight: bold; }"
                "QPushButton:hover { background-color: #c62828; color: #fff; }"
            )
            self._exit_btn.clicked.connect(self.close)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh)
        self._timer.start(16)
        self._worker.start()

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        if self._exit_btn is not None:
            self._exit_btn.move(max(0, self.width() - 48), 12)

    def _refresh(self) -> None:
        try:
            frame = self._out_queue.get_nowait()
        except queue.Empty:
            if not self._worker.is_alive():
                self.close()
            return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
        target = self._label.contentsRect().size()
        if target.width() > 0 and target.height() > 0:
            pix = QPixmap.fromImage(qimg).scaled(
                target, Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            self._label.setPixmap(pix)

    def keyPressEvent(self, event) -> None:  # type: ignore[override]
        if event.key() in (Qt.Key_Escape, Qt.Key_Q):
            self.close()
            return
        if event.key() == Qt.Key_F:
            if self.isFullScreen():
                self.showNormal()
            else:
                self.showFullScreen()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._timer.stop()
        self._worker.stop_event.set()
        self._worker.join(timeout=2.0)
        super().closeEvent(event)


def main() -> int:
    parser = argparse.ArgumentParser(description="Autoware EgoLanes + AutoSpeed (Python DXNN)")
    parser.add_argument("--egolanes-model", required=True)
    parser.add_argument("--autospeed-model", required=True)
    parser.add_argument("-v", "--video", required=True)
    parser.add_argument("--lane-thres", type=float, default=0.0)
    parser.add_argument("--score-thres", type=float, default=0.6)
    parser.add_argument("--iou-thres", type=float, default=0.45)
    parser.add_argument("-q", "--queue-size", type=int, default=4)
    parser.add_argument("--buffer-count", type=int, default=6)
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--log-interval", type=int, default=30)
    parser.add_argument("--exit-btn", action="store_true", dest="exit_btn")
    parser.add_argument("--windowed", action="store_true")
    args = parser.parse_args()

    app = QApplication(sys.argv)
    win = AutowareWindow(args)
    if args.windowed:
        win.resize(1280, 720)
        win.show()
    else:
        win.showFullScreen()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
