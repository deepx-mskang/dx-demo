"""yolo26n-pose on the DEEPX NPU (DX-RT Python binding `dx_engine`).

The compiled model takes [1, 640, 640, 3] uint8 RGB (letterboxed, pad 114) and
returns [1, 300, 57] after its built-in NMS: x1, y1, x2, y2, score, class_id,
then 17 COCO keypoints as (x, y, conf).

`PoseWorker` feeds the newest camera frame to the NPU asynchronously, so the
game loop renders at the camera rate and always reads the latest people.
"""
import threading
import time
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np
from dx_engine import InferenceEngine


@dataclass
class Person:
    box: np.ndarray        # x1, y1, x2, y2 in frame pixels
    score: float
    kpts: np.ndarray       # (17, 3): x, y, conf in frame pixels


class PoseEstimator:
    def __init__(self, model_path: str, score_thr: float = 0.35, input_size: int = 640):
        self.ie = InferenceEngine(model_path)
        self.size = input_size
        self.score_thr = score_thr

    def _letterbox(self, frame):
        h, w = frame.shape[:2]
        s = min(self.size / w, self.size / h)
        nw, nh = int(round(w * s)), int(round(h * s))
        px, py = (self.size - nw) // 2, (self.size - nh) // 2
        img = np.full((self.size, self.size, 3), 114, np.uint8)
        img[py:py + nh, px:px + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB), s, px, py

    def infer(self, frame) -> List[Person]:
        img, s, px, py = self._letterbox(frame)
        out = np.asarray(self.ie.run([img[None]])[0]).reshape(-1, 57)
        out = out[out[:, 4] >= self.score_thr]
        h, w = frame.shape[:2]
        people = []
        for row in out:
            box = np.clip((row[0:4] - [px, py, px, py]) / s, 0, [w, h, w, h])
            k = row[6:].reshape(17, 3).copy()
            k[:, 0] = np.clip((k[:, 0] - px) / s, 0, w)
            k[:, 1] = np.clip((k[:, 1] - py) / s, 0, h)
            people.append(Person(box=box.astype(np.float32), score=float(row[4]), kpts=k))
        return people


class PoseWorker:
    """Keeps the NPU busy with the newest frame, through DX-RT's async API.

    `submit()` letterboxes the frame and hands it to `run_async`, which returns at
    once; DX-RT calls back on its own thread when the result is ready. A blocking
    `run()` would hold Python's GIL for the whole inference and stall the game loop
    with it. At most `max_inflight` frames are queued: when the NPU is busy a new
    frame is simply skipped, so results never lag behind the camera.
    """

    def __init__(self, estimator: PoseEstimator, max_inflight: int = 2):
        self.est = estimator
        self.max_inflight = max_inflight
        self._lock = threading.Lock()
        self._inflight = {}
        self._seq = 0
        self._last_done = -1
        self._people: List[Person] = []
        self.fps = 0.0
        self.latency_ms = 0.0
        self._n, self._t0 = 0, time.perf_counter()
        self.est.ie.register_callback(self._done)

    def submit(self, frame: np.ndarray) -> bool:
        with self._lock:
            if len(self._inflight) >= self.max_inflight:
                return False
            seq = self._seq
            self._seq += 1
        img, s, px, py = self.est._letterbox(frame)
        h, w = frame.shape[:2]
        with self._lock:
            self._inflight[seq] = (s, px, py, w, h, time.perf_counter())
        self.est.ie.run_async([img[None]], seq)
        return True

    def _done(self, outputs, user_arg):
        seq = int(user_arg)
        out = np.array(outputs[0], copy=True).reshape(-1, 57)
        with self._lock:
            meta = self._inflight.pop(seq, None)
        if meta is None:
            return 0
        s, px, py, w, h, t = meta
        out = out[out[:, 4] >= self.est.score_thr]
        people = []
        for row in out:
            box = np.clip((row[0:4] - [px, py, px, py]) / s, 0, [w, h, w, h])
            k = row[6:].reshape(17, 3).copy()
            k[:, 0] = np.clip((k[:, 0] - px) / s, 0, w)
            k[:, 1] = np.clip((k[:, 1] - py) / s, 0, h)
            people.append(Person(box=box.astype(np.float32), score=float(row[4]), kpts=k))
        with self._lock:
            if seq > self._last_done:          # never let an older frame overwrite a newer one
                self._last_done = seq
                self._people = people
            self.latency_ms = (time.perf_counter() - t) * 1000
            self._n += 1
            now = time.perf_counter()
            if now - self._t0 >= 1.0:
                self.fps = self._n / (now - self._t0)
                self._n, self._t0 = 0, now
        return 0

    def people(self) -> List[Person]:
        return self._people

    def close(self) -> None:
        deadline = time.perf_counter() + 2.0
        while self._inflight and time.perf_counter() < deadline:
            time.sleep(0.01)
