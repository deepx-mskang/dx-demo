# Copyright (C) 2018- DEEPX Ltd. All rights reserved.
"""Unit tests for PlayerLock: one player at a crowded booth (no NPU / OpenCV needed)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from player_lock import PlayerLock

W, H = 1280, 720


def person(cx, h=400, w=None, bottom=700):
    """A standing person's box centered at x=cx, `h` pixels tall."""
    w = w or h * 0.4
    return (cx - w / 2, bottom - h, cx + w / 2, bottom)


def run(lock, frames, t0=0.0, dt=1 / 30):
    """Feed frames (lists of boxes); return [(index, reset), ...]."""
    return [lock.update(b, W, H, t0 + k * dt) for k, b in enumerate(frames)]


def test_picks_the_center_person_among_several():
    lock = PlayerLock()
    i, reset = lock.update([person(200), person(700), person(1100)], W, H, 0.0)
    assert i == 1 and not reset


def test_ignores_people_far_from_camera_or_outside_the_zone():
    lock = PlayerLock()
    small_center = person(640, h=150)        # far behind, though central
    side = person(1200, h=500)               # near, but at the edge
    assert lock.update([small_center, side], W, H, 0.0) == (None, False)


def test_bigger_passerby_does_not_steal_the_lock():
    lock = PlayerLock()
    player = person(600)
    lock.update([player], W, H, 0.0)
    # a passer-by walks in front, bigger and closer to the center, for a second
    out = run(lock, [[person(640, h=560, bottom=715), player]] * 30, t0=1 / 30)
    assert all(i == 1 and not r for i, r in out)


def test_squatting_player_stays_locked_while_the_box_shrinks():
    lock = PlayerLock()
    frames = [[person(640, h=400 - k * 6, bottom=700)] for k in range(30)]   # 400 -> 226 px
    out = run(lock, frames)
    assert all(i == 0 for i, _ in out)       # below min_height at the bottom, still locked


def test_short_dropout_keeps_the_lock_and_the_score():
    lock = PlayerLock()
    lock.update([person(640)], W, H, 0.0)
    assert lock.update([], W, H, 1.0) == (None, False)            # lost for 1 s
    assert lock.update([person(1000)], W, H, 1.1) == (None, False)  # someone else: ignored
    assert lock.update([person(650)], W, H, 1.2) == (0, False)    # the player is back


def test_new_player_after_the_lock_lapses_resets_the_game():
    lock = PlayerLock()
    lock.update([person(640)], W, H, 0.0)
    assert lock.update([], W, H, 1.0)[0] is None
    # 1.6 s later a different person stands in the zone (far from the old box)
    i, reset = lock.update([person(420, h=300)], W, H, 1.6)
    assert i == 0 and reset


def test_same_player_stepping_back_in_keeps_the_score():
    lock = PlayerLock()
    lock.update([person(640)], W, H, 0.0)
    i, reset = lock.update([person(645)], W, H, 2.0)   # lock lapsed (1.5 s), back at 2 s
    assert i == 0 and not reset


def test_nobody_for_three_seconds_resets_once():
    lock = PlayerLock()
    lock.update([person(640)], W, H, 0.0)
    resets = [lock.update([], W, H, t)[1] for t in (1.0, 2.0, 2.9, 3.1, 4.0, 6.0)]
    assert resets == [False, False, False, True, False, False]
    # the next visitor starts on the already-reset game
    assert lock.update([person(640)], W, H, 7.0) == (0, False)


def test_first_player_of_the_session_does_not_reset():
    lock = PlayerLock()
    assert lock.update([], W, H, 0.0) == (None, False)
    assert lock.update([], W, H, 5.0) == (None, False)
    assert lock.update([person(640)], W, H, 6.0) == (0, False)


def test_passerby_covering_the_player_does_not_carry_the_lock_away():
    lock = PlayerLock()
    player = person(640)
    lock.update([player], W, H, 0.0)
    dt = 1 / 30
    # a passer-by walks across at ~2.5 box heights per second; while it overlaps the
    # player, the detector only sees the passer-by
    frames = []
    for k in range(40):
        cx = 300 + k * 33
        walker = person(cx, h=440, bottom=710)
        frames.append([walker] if abs(cx - 640) < 120 else [walker, player])
    out = run(lock, frames, t0=dt)
    picked = ["player" if i is not None and boxes[i] == player else
              ("walker" if i is not None else "-") for (i, _), boxes in zip(out, frames)]
    # while the walker stands exactly where the player was, one frame can match it
    # (a box alone cannot tell them apart), but the walker never keeps the lock
    assert "walker,walker" not in ",".join(picked)
    assert lock.box == player and picked[-1] == "player"
    assert not any(r for _, r in out)


def test_slow_drift_of_the_player_is_followed():
    lock = PlayerLock()
    frames = [[person(560 + k * 4)] for k in range(60)]   # ~0.3 box heights per second
    assert all(i == 0 for i, _ in run(lock, frames))


# ---- the game uses the lock ------------------------------------------------------

class _P:
    """A detection with a box and (empty) keypoints, like PoseResult."""
    def __init__(self, box):
        self.box, self.keypoints = list(box), []


def _game(t):
    import numpy as np  # noqa: F401  (stretch_coach needs cv2 / numpy)
    from stretch_coach import StretchCoachVisualizer
    g = StretchCoachVisualizer({})
    g.clock = lambda: t[0]
    return g


def test_game_follows_the_center_player_not_the_biggest():
    import numpy as np
    t = [0.0]
    g = _game(t)
    side_big, center = _P(person(1100, h=600, bottom=715)), _P(person(640))
    assert g.pick_main_person([side_big, center], W, H) is center
    out = g.visualize(np.zeros((H, W, 3), np.uint8), [side_big, center])
    assert out.shape == (H, W, 3)


def test_game_starts_over_for_a_new_player():
    import numpy as np
    t = [0.0]
    g = _game(t)
    frame = np.zeros((H, W, 3), np.uint8)
    g.visualize(frame, [_P(person(640))])
    g.stage_idx, g.hold = 2, 5.0                  # the first player got to stage 3
    t[0] = 1.0; g.visualize(frame, [])            # steps out
    t[0] = 1.8; g.visualize(frame, [_P(person(400, h=300))])   # someone else steps in
    assert (g.stage_idx, g.hold, g.cleared) == (0, 0.0, False)


def test_same_player_back_within_three_seconds_keeps_the_stage():
    import numpy as np
    t = [0.0]
    g = _game(t)
    frame = np.zeros((H, W, 3), np.uint8)
    g.visualize(frame, [_P(person(640))])
    g.stage_idx = 1
    t[0] = 2.0; g.visualize(frame, [_P(person(648))])
    assert g.stage_idx == 1
