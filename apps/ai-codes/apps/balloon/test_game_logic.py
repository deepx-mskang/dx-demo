"""Unit tests for the Balloon Pop rules (no NPU, no camera).  Run: python -m pytest -q"""
import math

import numpy as np

import game_logic as G


def run(game, seconds, hands=(), raised=False, dt=1 / 30):
    for _ in range(int(seconds / dt)):
        game.update(dt, list(hands), raised)


def started(seed=1):
    g = G.Game(seed=seed)
    run(g, 1.0, raised=True)
    assert g.phase == "STAGE_INTRO" and g.stage == 1
    run(g, G.INTRO_S + 0.1)
    assert g.phase == "PLAY"
    return g


def test_a_raised_hand_starts_the_game_and_a_lowered_one_does_not():
    g = G.Game(seed=0)
    run(g, 3.0, raised=False)
    assert g.phase == "READY"
    run(g, 1.0, raised=True)
    assert g.phase == "STAGE_INTRO"


def test_balloons_spawn_below_and_rise():
    g = started()
    run(g, 3.0)
    assert g.balloons, "no balloons after 3 s of play"
    ys = [b.y for b in g.balloons]
    assert min(ys) < 1.0, "nothing rose into view"


def test_touching_a_balloon_pops_it_and_scores():
    g = started()
    run(g, 3.0)
    b = next(b for b in g.balloons if b.kind != "bomb")
    x, y = b.pos(g.t)
    before = g.score
    g.update(1 / 30, [(x, y - b.vy / 30)])
    assert b not in g.balloons and g.score > before and g.popped == 1


def test_a_bomb_costs_points_and_breaks_the_combo():
    g = started()
    g.score, g.combo = 100, 3
    g.balloons = [G.Balloon(0.5, 0.5, 0.06, "bomb", "black", 0.0, 0.0, 0.0, g.t)]
    g.update(1 / 30, [(0.5, 0.5)])
    assert g.score == 100 + G.POINTS["bomb"] and g.combo == 0 and g.bombs_hit == 1


def test_quick_pops_build_a_combo_multiplier():
    g = started()
    pts = []
    for i in range(5):
        x = 0.2 + 0.25 * i
        g.balloons = [G.Balloon(x, 0.5, 0.05, "normal", "red", 0.0, 0.0, 0.0, g.t)]
        before = g.score
        g.update(0.2, [(x, 0.5)])
        pts.append(g.score - before)
    assert pts[0] == 10 and pts[-1] > pts[0] and g.best_combo == 5


def test_a_clock_balloon_adds_time():
    g = started()
    left = g.time_left
    g.balloons = [G.Balloon(1.0, 0.5, 0.05, "clock", "white", 0.0, 0.0, 0.0, g.t)]
    g.update(1 / 30, [(1.0, 0.5)])
    assert g.time_left > left + G.CLOCK_BONUS_S - 0.1


def test_the_boss_arrives_after_the_warning_and_falls_after_its_hp():
    g = started()
    run(g, G.STAGES[0].seconds + G.BOSS_WARN_S + 0.2)
    assert g.phase == "BOSS" and g.boss.hp == G.STAGES[0].boss_hp
    for _ in range(G.STAGES[0].boss_hp):
        boss = g.boss
        g.update(G.BOSS_HIT_COOLDOWN_S + 0.01, [(boss.x, boss.y)])
        if g.boss is None:
            break
    assert g.phase == "STAGE_CLEAR" and g.boss_defeated == 1


def test_one_hand_resting_on_the_boss_is_rate_limited():
    g = started()
    run(g, G.STAGES[0].seconds + G.BOSS_WARN_S + 0.2)
    hp = g.boss.hp
    for _ in range(5):                       # 5 frames well inside the cooldown
        g.update(1 / 60, [(g.boss.x, g.boss.y)])
    assert g.boss.hp == hp - 1


def test_an_unbeaten_boss_flies_away_and_the_game_goes_on():
    g = started()
    run(g, G.STAGES[0].seconds + G.BOSS_WARN_S + G.STAGES[0].boss_seconds + 0.5)
    assert g.phase in ("STAGE_CLEAR", "STAGE_INTRO") and g.boss_defeated == 0


def test_three_stages_then_result_then_ready_again():
    g = started()
    total = sum(s.seconds + s.boss_seconds for s in G.STAGES) + 3 * (G.CLEAR_S + G.INTRO_S + G.BOSS_WARN_S) + 2
    run(g, total)
    assert g.phase == "RESULT" and g.stage == 3
    run(g, G.RESULT_S + 0.5)
    assert g.phase == "READY" and g.score == 0


def test_each_stage_is_harder_than_the_last():
    a, b, c = G.STAGES
    assert a.spawn_every > b.spawn_every > c.spawn_every
    assert a.rise_speed < b.rise_speed < c.rise_speed
    assert a.radius > b.radius > c.radius
    assert a.bomb_p <= b.bomb_p <= c.bomb_p
    assert a.boss_hp < b.boss_hp < c.boss_hp


def test_two_seeds_make_two_different_games():
    g1, g2 = started(seed=1), started(seed=2)
    run(g1, 4.0)
    run(g2, 4.0)
    assert [round(b.x, 3) for b in g1.balloons] != [round(b.x, 3) for b in g2.balloons]


def test_the_fingertip_is_past_the_wrist_along_the_forearm():
    k = np.zeros((17, 3), np.float32)
    k[G.L_ELB] = (100, 200, 0.9)
    k[G.L_WRI] = (100, 100, 0.9)       # forearm pointing straight up
    k[G.R_WRI] = (300, 300, 0.9)       # no confident right elbow -> the wrist itself
    pts = G.hand_points(k)
    assert len(pts) == 2
    assert math.isclose(pts[0][1], 100 - 0.35 * 100) and pts[1] == (300, 300)


def test_a_wrist_above_the_shoulder_counts_as_raised():
    k = np.zeros((17, 3), np.float32)
    k[G.L_SHO] = (100, 200, 0.9)
    k[G.L_WRI] = (100, 120, 0.9)
    assert G.hands_raised(k)
    k[G.L_WRI] = (100, 260, 0.9)
    assert not G.hands_raised(k)


def test_a_warning_comes_before_every_boss():
    g = started()
    while g.phase == "PLAY":
        g.update(1 / 30, [])
    assert g.phase == "BOSS_WARN" and g.boss is None
    t0 = g.t
    while g.phase == "BOSS_WARN":
        g.update(1 / 30, [])
    assert abs((g.t - t0) - G.BOSS_WARN_S) < 0.05
    assert g.phase == "BOSS" and g.boss is not None
    # the boss gets its full time: the warning did not eat into it
    assert g.time_left > G.STAGES[0].boss_seconds - 0.2


def test_the_warning_stops_new_balloons_but_old_ones_can_still_be_popped():
    g = started()
    run(g, G.STAGES[0].seconds + 0.05)
    assert g.phase == "BOSS_WARN"
    n = len(g.balloons)
    g.next_spawn = g.t                       # a spawn would be due now
    run(g, 0.3)
    assert len(g.balloons) <= n              # none added (some may float away)
    if g.balloons:
        b = g.balloons[0]
        score = g.score
        g.update(1 / 30, [b.pos(g.t)])
        assert g.score > score


def test_the_warning_is_in_every_stage():
    g = started()
    seen = set()
    for _ in range(int((sum(s.seconds + s.boss_seconds for s in G.STAGES) + 30) * 30)):
        g.update(1 / 30, [], False)
        if g.phase == "BOSS_WARN":
            seen.add(g.stage)
        if g.phase == "RESULT":
            break
    assert seen == {1, 2, 3}
