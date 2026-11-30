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

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QFont, QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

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


class DocTRWorker(threading.Thread):
    def __init__(self, args: argparse.Namespace, pipeline: DocTRPipeline, out_queue: "queue.Queue[tuple[np.ndarray, list[str], float, float]]") -> None:
        super().__init__(daemon=True)
        self.args = args
        self.pipeline = pipeline
        self.out_queue = out_queue
        self.stop_event = threading.Event()

    def run(self) -> None:
        if self.args.video:
            cap = cv2.VideoCapture(self.args.video)
            is_camera = False
        else:
            cap = cv2.VideoCapture(self.args.camera)
            is_camera = True
            if self.args.resolution and "x" in self.args.resolution.lower():
                w_s, h_s = self.args.resolution.lower().split("x", 1)
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(w_s))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(h_s))
            if self.args.fps > 0:
                cap.set(cv2.CAP_PROP_FPS, self.args.fps)

        if not cap.isOpened():
            src = self.args.video if self.args.video else f"camera {self.args.camera}"
            print(f"[doctr-py] Failed to open {src}", file=sys.stderr)
            return

        fps_smooth = 0.0
        t_prev = time.perf_counter()
        frames = 0
        try:
            while not self.stop_event.is_set():
                ret, frame = cap.read()
                if not ret or frame is None:
                    if not is_camera:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    time.sleep(0.01)
                    continue

                items, e2e_ms = self.pipeline.run(frame)
                vis = frame.copy()
                lines: list[str] = []
                for poly, text, conf in items:
                    pts = np.round(poly).astype(np.int32).reshape((-1, 1, 2))
                    cv2.polylines(vis, [pts], True, (0, 255, 0), 2, cv2.LINE_AA)
                    ax = int(max(0, np.min(pts[:, 0, 0])))
                    ay = int(max(20, np.min(pts[:, 0, 1]) - 5))
                    ascii_txt = "".join(c if 32 <= ord(c) < 127 else "?" for c in text)
                    cv2.putText(vis, ascii_txt, (ax, ay), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 1, cv2.LINE_AA)
                    lines.append(f"{text}  ({conf:.2f})")

                now = time.perf_counter()
                dt = max(1e-6, now - t_prev)
                t_prev = now
                inst = 1.0 / dt
                fps_smooth = inst if fps_smooth <= 0.0 else (fps_smooth * 0.8 + inst * 0.2)

                frames += 1
                if frames == 1:
                    notify_launcher_ready()
                if self.out_queue.full():
                    try:
                        self.out_queue.get_nowait()
                    except queue.Empty:
                        pass
                self.out_queue.put((vis, lines, fps_smooth, e2e_ms))
        finally:
            cap.release()


class DocTRWindow(QMainWindow):
    def __init__(self, args: argparse.Namespace, pipeline: DocTRPipeline) -> None:
        super().__init__()
        self.setWindowTitle(f"DEEPX docTR OCR (Python - {pipeline.det_name} + {pipeline.rec_name})")
        self.setStyleSheet("background-color: #0b101b; color: #eef2f8;")
        self._queue: "queue.Queue[tuple[np.ndarray, list[str], float, float]]" = queue.Queue(maxsize=2)
        self._worker = DocTRWorker(args, pipeline, self._queue)

        central = QWidget(self)
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(14)

        self._img_label = QLabel("Starting docTR OCR (Python)...")
        self._img_label.setAlignment(Qt.AlignCenter)
        self._img_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self._img_label.setMinimumSize(1, 1)
        self._img_label.setStyleSheet("background-color: #05080f; border: 1px solid #1f2b3f; border-radius: 8px;")
        root.addWidget(self._img_label, stretch=3)

        side = QVBoxLayout()
        header_row = QHBoxLayout()
        title = QLabel(f"DEEPX docTR (Python)\n{pipeline.det_name} + {pipeline.rec_name}")
        title.setFont(QFont("Sans", 12, QFont.Bold))
        title.setStyleSheet("color: #67e8f9;")
        header_row.addWidget(title, stretch=1)

        exit_btn = QPushButton("X")
        exit_btn.setFixedSize(34, 34)
        exit_btn.setCursor(Qt.PointingHandCursor)
        exit_btn.setStyleSheet(
            "QPushButton { background-color: #243044; color: #fff; border: 1px solid #415573; "
            "border-radius: 6px; font-weight: bold; }"
            "QPushButton:hover { background-color: #c62828; }"
        )
        exit_btn.clicked.connect(self.close)
        header_row.addWidget(exit_btn)
        side.addLayout(header_row)

        self._stat = QLabel("FPS: --  |  E2E: -- ms  |  Items: 0")
        self._stat.setStyleSheet("color: #80facf; font-weight: bold; padding: 4px 0;")
        side.addWidget(self._stat)

        self._text_box = QPlainTextEdit()
        self._text_box.setReadOnly(True)
        self._text_box.setFont(QFont("Monospace", 11))
        self._text_box.setStyleSheet(
            "background-color: #0f1726; color: #e5e7eb; border: 1px solid #1f2b3f; "
            "border-radius: 8px; padding: 8px;"
        )
        side.addWidget(self._text_box, stretch=1)
        root.addLayout(side, stretch=1)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh)
        self._timer.start(30)
        self._worker.start()

    def _refresh(self) -> None:
        try:
            vis, lines, fps, e2e_ms = self._queue.get_nowait()
        except queue.Empty:
            return
        rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
        target = self._img_label.contentsRect().size()
        if target.width() > 0 and target.height() > 0:
            pix = QPixmap.fromImage(qimg).scaled(
                target, Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            self._img_label.setPixmap(pix)
        self._stat.setText(f"FPS: {fps:.1f}  |  E2E: {e2e_ms:.0f} ms  |  Items: {len(lines)}")
        self._text_box.setPlainText("\n".join(lines) if lines else "(No text detected)")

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
        self._worker.pipeline.dispose()
        super().closeEvent(event)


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
    win = DocTRWindow(args, pipeline)
    if args.windowed:
        win.resize(1600, 900)
        win.show()
    else:
        win.showFullScreen()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
