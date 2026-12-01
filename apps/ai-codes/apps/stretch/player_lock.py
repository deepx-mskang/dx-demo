# Copyright (C) 2018- DEEPX Ltd. All rights reserved.
"""
PlayerLock — one player at a crowded booth.

Several people are in front of the camera and passers-by keep crossing it, so
the game follows ONE person:

  - with nobody locked, it picks the person nearest the horizontal center of the
    frame who is inside the center play zone and near the camera (box height at
    least ``min_height`` of the frame); everyone else is ignored;
  - once locked, it follows that same person frame to frame (box overlap / center
    distance / similar height), even if someone else is briefly bigger or more
    central. The size rule is only for picking: the box shrinks in a squat.
    A match may not move sideways faster than ``max_speed`` box heights per
    second: a player stays roughly in place, while a passer-by crossing in front
    (and briefly covering the player) walks on, and must not carry the lock away;
  - the lock is released after ``release_s`` without a match, and a new player
    can be picked. The game is reset when a *different* person is picked, or when
    nobody has been playing for ``reset_s`` (the same player stepping back in
    within that time keeps the score).

Pure Python: boxes are (x1, y1, x2, y2) in pixels, time is passed in.
"""

from typing import List, Optional, Sequence, Tuple

Box = Tuple[float, float, float, float]


def _iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _cx(b: Box) -> float:
    return (b[0] + b[2]) * 0.5


def _cy(b: Box) -> float:
    return (b[1] + b[3]) * 0.5


def _h(b: Box) -> float:
    return max(1e-6, b[3] - b[1])


class PlayerLock:
    def __init__(self, min_height: float = 0.30, zone_width: float = 0.50,
                 match_iou: float = 0.30, match_center: float = 0.35,
                 match_height: Tuple[float, float] = (0.5, 2.0), max_speed: float = 1.0,
                 release_s: float = 1.5, reset_s: float = 3.0):
        self.min_height = float(min_height)      # fraction of the frame height
        self.zone_width = float(zone_width)      # play zone width, fraction of the frame
        self.match_iou = float(match_iou)
        self.match_center = float(match_center)  # fraction of the player's box height
        self.match_height = (float(match_height[0]), float(match_height[1]))
        self.max_speed = float(max_speed)        # box heights per second, sideways
        self.release_s = float(release_s)
        self.reset_s = float(reset_s)
        self.box: Optional[Box] = None           # the locked player's last box
        self.last_seen: Optional[float] = None
        self._gone_box: Optional[Box] = None     # last box of a player whose lock lapsed
        self._idle_since: Optional[float] = None # nobody playing since (None = playing)
        self._reset_done = True

    @property
    def locked(self) -> bool:
        return self.box is not None

    def zone(self, frame_w: float) -> Tuple[float, float]:
        half = frame_w * self.zone_width * 0.5
        return frame_w * 0.5 - half, frame_w * 0.5 + half

    # ---- matching ------------------------------------------------------------

    def _same_person(self, ref: Box, b: Box, dt: Optional[float] = None) -> float:
        """A match score (higher is better), or -1 when `b` is not `ref`'s person.
        With `dt` (seconds since `ref` was seen) the sideways speed is limited too."""
        ratio = _h(b) / _h(ref)
        if not (self.match_height[0] <= ratio <= self.match_height[1]):
            return -1.0
        if dt is not None and abs(_cx(b) - _cx(ref)) > self.max_speed * _h(ref) * max(dt, 1 / 30):
            return -1.0
        iou = _iou(ref, b)
        dist = ((_cx(b) - _cx(ref)) ** 2 + (_cy(b) - _cy(ref)) ** 2) ** 0.5 / _h(ref)
        if iou < self.match_iou and dist > self.match_center:
            return -1.0
        return iou + (1.0 - min(dist, 1.0))

    def _pick(self, boxes: Sequence[Box], frame_w: float, frame_h: float) -> Optional[int]:
        z0, z1 = self.zone(frame_w)
        best, best_key = None, None
        for i, b in enumerate(boxes):
            if _h(b) < self.min_height * frame_h or not (z0 <= _cx(b) <= z1):
                continue
            key = (abs(_cx(b) - frame_w * 0.5), -_h(b))
            if best_key is None or key < best_key:
                best, best_key = i, key
        return best

    # ---- per frame -----------------------------------------------------------

    def update(self, boxes: Sequence[Box], frame_w: float, frame_h: float,
               now: float) -> Tuple[Optional[int], bool]:
        """Feed one frame's person boxes.

        Returns ``(index, reset)``: the index in `boxes` of the player (or None)
        and whether the game should start over now.
        """
        boxes = [tuple(map(float, b[:4])) for b in boxes]
        reset = False

        if self.box is not None:
            dt = now - self.last_seen
            scores = [self._same_person(self.box, b, dt) for b in boxes]
            i = max(range(len(boxes)), key=scores.__getitem__) if boxes else None
            if i is not None and scores[i] >= 0:
                self.box, self.last_seen = boxes[i], now
                return i, False
            if now - self.last_seen < self.release_s:
                return None, False            # hold the lock through a short dropout
            self._gone_box, self.box = self.box, None
            self._idle_since = self.last_seen

        i = self._pick(boxes, frame_w, frame_h)
        if i is not None:
            returning = (self._gone_box is not None and self._idle_since is not None
                         and now - self._idle_since < self.reset_s
                         and self._same_person(self._gone_box, boxes[i]) >= 0)
            if not returning and not self._reset_done:
                reset = True
            self.box, self.last_seen = boxes[i], now
            self._gone_box, self._idle_since, self._reset_done = None, None, False
            return i, reset

        if self._idle_since is None:
            self._idle_since = now
        if not self._reset_done and now - self._idle_since >= self.reset_s:
            self._reset_done, self._gone_box = True, None
            reset = True
        return None, reset
