#!/usr/bin/env python3
"""The neck stretch is held on one side, then on the other (no NPU needed)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from stretch_coach import StretchCoachVisualizer, neck_stretch_side, STAGES  # noqa: E402
from test_recognizers import CFG, standing, neck_stretch, R_ELB, R_WRI, L_ELB, L_WRI  # noqa: E402

W, H = 400, 600
NECK = [k for k, *_ in STAGES].index("neck")


def neck_left():
    k = standing()
    k[L_ELB] = (150, 90, 0.9)
    k[L_WRI] = (185, 55, 0.9)
    return k


class _P:
    def __init__(self, kps):
        self.box, self.keypoints = [140, 10, 260, 560], kps


def game_at_neck():
    t = [0.0]
    g = StretchCoachVisualizer(dict(CFG))
    g.clock = lambda: t[0]
    g.stage_idx = NECK
    return g, t


def play(g, t, kps, frames):
    frame = np.zeros((H, W, 3), np.uint8)
    for _ in range(frames):
        t[0] += 1 / 30
        g.visualize(frame, [_P(kps)])


def test_the_recognizer_tells_the_two_hands_apart():
    assert neck_stretch_side(neck_stretch(), CFG) == "r"
    assert neck_stretch_side(neck_left(), CFG) == "l"
    assert neck_stretch_side(standing(), CFG) is None


def test_one_side_is_not_enough():
    g, t = game_at_neck()
    play(g, t, neck_stretch(), 120)          # right hand only, for 4 s
    assert g.stage_idx == NECK and not g.cleared
    assert g.neck_done == "r"
    assert g._stage_text()[0].endswith("2/2")


def test_both_sides_clear_the_game():
    g, t = game_at_neck()
    play(g, t, neck_stretch(), 60)
    play(g, t, standing(), 10)
    play(g, t, neck_left(), 60)
    assert g.cleared


def test_either_hand_can_go_first():
    g, t = game_at_neck()
    play(g, t, neck_left(), 60)
    assert g.neck_done == "l"
    play(g, t, neck_left(), 60)              # the same hand again does not count
    assert not g.cleared
    play(g, t, neck_stretch(), 60)
    assert g.cleared


def test_a_new_player_starts_with_both_sides_to_do():
    g, t = game_at_neck()
    play(g, t, neck_stretch(), 60)
    assert g.neck_done == "r"
    g.reset()
    assert g.neck_done is None and g.stage_idx == 0
