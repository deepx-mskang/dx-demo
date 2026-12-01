"""Balloon Pop — game rules, with no camera, NPU or drawing in it.

Everything here works in a normalized playfield: x in [0, ASPECT] and y in [0, 1]
(y grows DOWN, like the image), so the rules do not depend on the camera size.
The app converts hand points into this space, calls ``Game.update(dt, hands)``
once per frame, and draws whatever the game holds.

Flow:  READY -> (STAGE_INTRO -> PLAY -> BOSS_WARN -> BOSS -> STAGE_CLEAR) x 3 -> RESULT -> READY
- READY:   waits until someone raises a hand above the shoulders (or `start()`).
- PLAY:    balloons float up from the bottom; touching one with a hand pops it.
- BOSS_WARN: a short warning before the boss: no new balloons, the boss clock
             has not started, balloons still up can be popped.
- BOSS:    a big balloon with hit points; each touch costs it one HP.
- Each stage is harder: more balloons, faster, smaller, more bombs, a tougher boss.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

ASPECT = 16 / 9

# COCO-17 keypoint indices used to place a "fingertip" past each wrist
L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI = 5, 6, 7, 8, 9, 10

# ----------------------------------------------------------------------------
# tuning: one entry per stage (index 0 = stage 1)
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class StageSpec:
    seconds: float          # balloon wave length before the boss
    spawn_every: float      # mean seconds between balloons
    rise_speed: float       # playfield heights per second
    radius: float           # balloon radius, in playfield heights
    bomb_p: float           # chance a spawn is a bomb
    gold_p: float           # chance a spawn is gold (big points)
    clock_p: float          # chance a spawn is a clock (+time)
    sway: float             # side-to-side drift amplitude
    boss_hp: int
    boss_seconds: float     # how long the boss stays before it flies away
    boss_speed: float


STAGES: Tuple[StageSpec, ...] = (
    StageSpec(20, 0.85, 0.20, 0.060, 0.00, 0.04, 0.03, 0.03, 8, 12, 0.35),
    StageSpec(20, 0.60, 0.27, 0.052, 0.08, 0.05, 0.03, 0.05, 14, 12, 0.50),
    StageSpec(20, 0.42, 0.35, 0.045, 0.15, 0.06, 0.03, 0.07, 20, 14, 0.65),
)

POINTS = {"normal": 10, "small": 20, "gold": 50, "clock": 10, "bomb": -30}
CLOCK_BONUS_S = 3.0
COMBO_WINDOW_S = 1.2
BOSS_HIT_COOLDOWN_S = 0.30        # per hand, so one hand resting on the boss is one hit
BOSS_BONUS = 200                  # x stage number
HAND_RADIUS = 0.045               # the touch circle around a fingertip
INTRO_S, CLEAR_S, RESULT_S = 2.5, 3.0, 9.0
BOSS_WARN_S = 1.6                 # the "BOSS!" warning before each boss
COLORS = ("red", "orange", "yellow", "green", "blue", "purple", "pink", "cyan")


@dataclass
class Balloon:
    x: float
    y: float
    r: float
    kind: str                     # normal | small | gold | bomb | clock
    color: str
    vy: float                     # rise speed (playfield/s, positive = up)
    sway: float
    phase: float
    born: float
    popped: bool = False

    def pos(self, t: float) -> Tuple[float, float]:
        return self.x + self.sway * math.sin(2.2 * (t - self.born) + self.phase), self.y


@dataclass
class Boss:
    hp: int
    max_hp: int
    r: float
    speed: float
    born: float
    stage: int
    x: float = ASPECT / 2
    y: float = 0.42
    hit_flash: float = 0.0
    seed: float = 0.0
    last_hit: Dict[int, float] = field(default_factory=dict)
    jump_at: float = 0.0

    def move(self, t: float, rng: random.Random) -> None:
        # a Lissajous loop around the middle of the screen, faster each stage
        a = (t - self.born) * self.speed * 2.0 + self.seed
        cx, cy = ASPECT / 2, 0.42
        self.x = cx + 0.55 * math.sin(a * 1.0)
        self.y = cy + 0.18 * math.sin(a * 1.7 + 0.8)
        # stage 3: the boss also blinks to a random spot now and then
        if self.stage >= 3 and t >= self.jump_at:
            self.seed += rng.uniform(1.5, 4.5)
            self.jump_at = t + rng.uniform(2.0, 3.5)


@dataclass
class Pop:
    """A burst to draw where something popped (the renderer animates it)."""
    x: float
    y: float
    color: str
    t: float
    points: int
    big: bool = False


def hand_points(kpts, conf_thr: float = 0.3, reach: float = 0.35) -> List[Tuple[float, float]]:
    """Fingertip estimates for one person, in the same pixels as `kpts`.

    yolo26n-pose has no finger keypoints, so the tip is extrapolated along the
    forearm: wrist + reach * (wrist - elbow). Without a confident elbow the wrist
    itself is used. Returns 0-2 points."""
    out = []
    for elb, wri in ((L_ELB, L_WRI), (R_ELB, R_WRI)):
        wx, wy, wc = kpts[wri]
        if wc < conf_thr:
            continue
        ex, ey, ec = kpts[elb]
        if ec >= conf_thr:
            out.append((wx + reach * (wx - ex), wy + reach * (wy - ey)))
        else:
            out.append((wx, wy))
    return out


def hands_raised(kpts, conf_thr: float = 0.3) -> bool:
    """True when either wrist is above its shoulder (the 'start' gesture)."""
    for sho, wri in ((L_SHO, L_WRI), (R_SHO, R_WRI)):
        if kpts[wri][2] >= conf_thr and kpts[sho][2] >= conf_thr and kpts[wri][1] < kpts[sho][1]:
            return True
    return False


class Game:
    def __init__(self, seed: Optional[int] = None, stages: Sequence[StageSpec] = STAGES):
        self.rng = random.Random(seed)
        self.stages = tuple(stages)
        self.t = 0.0
        self.reset()

    # ── state ──────────────────────────────────────────────────────────
    def reset(self) -> None:
        self.phase = "READY"
        self.phase_t = self.t
        self.stage = 0                # 1-based once started
        self.score = 0
        self.best_combo = 0
        self.combo = 0
        self.last_pop_t = -99.0
        self.time_left = 0.0
        self.balloons: List[Balloon] = []
        self.pops: List[Pop] = []
        self.boss: Optional[Boss] = None
        self.boss_defeated = 0
        self.next_spawn = 0.0
        self.popped = 0
        self.bombs_hit = 0
        self.shake = 0.0
        self.message = ""
        self.ready_hold = 0.0

    @property
    def spec(self) -> StageSpec:
        return self.stages[max(0, self.stage - 1)]

    def start(self) -> None:
        self.score = 0
        self.best_combo = 0
        self.boss_defeated = 0
        self.popped = 0
        self.bombs_hit = 0
        self._enter_stage(1)

    def _set_phase(self, phase: str) -> None:
        self.phase = phase
        self.phase_t = self.t

    def _enter_stage(self, n: int) -> None:
        self.stage = n
        self.balloons.clear()
        self.boss = None
        self.combo = 0
        self.time_left = self.spec.seconds
        self.next_spawn = self.t + INTRO_S + 0.2
        self._set_phase("STAGE_INTRO")

    # ── spawning ───────────────────────────────────────────────────────
    def _spawn(self) -> None:
        s, rng = self.spec, self.rng
        roll = rng.random()
        if roll < s.bomb_p:
            kind = "bomb"
        elif roll < s.bomb_p + s.gold_p:
            kind = "gold"
        elif roll < s.bomb_p + s.gold_p + s.clock_p:
            kind = "clock"
        elif rng.random() < 0.25 + 0.1 * self.stage:
            kind = "small"
        else:
            kind = "normal"
        r = s.radius * (0.7 if kind == "small" else 1.0) * rng.uniform(0.9, 1.15)
        speed = s.rise_speed * rng.uniform(0.8, 1.3) * (1.35 if kind == "small" else 1.0)
        color = {"gold": "gold", "bomb": "black", "clock": "white"}.get(kind, rng.choice(COLORS))
        margin = r + 0.05
        self.balloons.append(Balloon(
            x=rng.uniform(margin, ASPECT - margin), y=1.0 + r * 1.6, r=r, kind=kind, color=color,
            vy=speed, sway=s.sway * rng.uniform(0.5, 1.5), phase=rng.uniform(0, math.tau), born=self.t))

    def _spawn_boss(self) -> None:
        s = self.spec
        self.boss = Boss(hp=s.boss_hp, max_hp=s.boss_hp, r=0.16 - 0.015 * (self.stage - 1),
                         speed=s.boss_speed, born=self.t, stage=self.stage,
                         seed=self.rng.uniform(0, math.tau), jump_at=self.t + 2.5)
        self.time_left = s.boss_seconds
        self._set_phase("BOSS")

    # ── scoring ────────────────────────────────────────────────────────
    def _score(self, base: int, x: float, y: float, color: str, big: bool = False) -> int:
        if base > 0:
            self.combo = self.combo + 1 if self.t - self.last_pop_t <= COMBO_WINDOW_S else 1
            self.last_pop_t = self.t
            self.best_combo = max(self.best_combo, self.combo)
            mult = 1 + min(self.combo - 1, 4) // 2      # x1, x1, x2, x2, x3 ...
            pts = base * mult
        else:
            self.combo = 0
            pts = base
        self.score = max(0, self.score + pts)
        self.pops.append(Pop(x, y, color, self.t, pts, big))
        return pts

    # ── the frame ──────────────────────────────────────────────────────
    def update(self, dt: float, hands: Sequence[Tuple[float, float]],
               people_raised: bool = False) -> None:
        """Advance by dt seconds. `hands`: fingertip points in playfield units."""
        self.t += dt
        self.shake = max(0.0, self.shake - dt)
        self.pops = [p for p in self.pops if self.t - p.t < 0.9]
        since = self.t - self.phase_t

        if self.phase == "READY":
            # hold a hand up for a moment to start (no buttons at a booth)
            self.ready_hold = self.ready_hold + dt if people_raised else 0.0
            if self.ready_hold >= 0.8:
                self.start()
            return
        if self.phase == "STAGE_INTRO":
            if since >= INTRO_S:
                self._set_phase("PLAY")
            return
        if self.phase == "STAGE_CLEAR":
            if since >= CLEAR_S:
                if self.stage < len(self.stages):
                    self._enter_stage(self.stage + 1)
                else:
                    self._set_phase("RESULT")
            return
        if self.phase == "RESULT":
            if since >= RESULT_S:
                self.reset()
            return

        # PLAY / BOSS_WARN / BOSS
        if self.phase != "BOSS_WARN":
            self.time_left -= dt
        if self.phase == "PLAY":
            while self.t >= self.next_spawn:
                self._spawn()
                self.next_spawn += self.rng.expovariate(1.0 / self.spec.spawn_every)
            if self.time_left <= 0:
                self.time_left = 0.0
                self._set_phase("BOSS_WARN")
        elif self.phase == "BOSS_WARN":
            if since >= BOSS_WARN_S:
                self._spawn_boss()
        elif self.phase == "BOSS":
            # the boss calls minions in stage 2+, and bombs in stage 3
            if self.stage >= 2 and self.t >= self.next_spawn:
                self._spawn()
                self.next_spawn = self.t + self.spec.spawn_every * (2.2 if self.stage == 2 else 1.6)
            self.boss.move(self.t, self.rng)
            self.boss.hit_flash = max(0.0, self.boss.hit_flash - dt)
            if self.time_left <= 0:
                self.message = "BOSS ESCAPED"
                self.boss = None
                self._set_phase("STAGE_CLEAR")

        # balloons rise
        for b in self.balloons:
            b.y -= b.vy * dt
        self.balloons = [b for b in self.balloons if not b.popped and b.y > -b.r * 2]

        # touches
        for i, (hx, hy) in enumerate(hands):
            for b in self.balloons:
                if b.popped:
                    continue
                bx, by = b.pos(self.t)
                if math.hypot(hx - bx, hy - by) <= b.r + HAND_RADIUS:
                    b.popped = True
                    if b.kind == "bomb":
                        self.bombs_hit += 1
                        self.shake = 0.45
                        self._score(POINTS["bomb"], bx, by, "black", big=True)
                    else:
                        self.popped += 1
                        if b.kind == "clock":
                            self.time_left += CLOCK_BONUS_S
                        self._score(POINTS[b.kind], bx, by, b.color)
            boss = self.boss
            if boss and math.hypot(hx - boss.x, hy - boss.y) <= boss.r + HAND_RADIUS:
                if self.t - boss.last_hit.get(i, -9) >= BOSS_HIT_COOLDOWN_S:
                    boss.last_hit[i] = self.t
                    boss.hp -= 1
                    boss.hit_flash = 0.18
                    self._score(15, hx, hy, "red")
                    if boss.hp <= 0:
                        self.boss_defeated += 1
                        self._score(BOSS_BONUS * self.stage, boss.x, boss.y, "purple", big=True)
                        self.message = "BOSS DEFEATED"
                        self.boss = None
                        self.shake = 0.3
                        self._set_phase("STAGE_CLEAR")
                        break
        self.balloons = [b for b in self.balloons if not b.popped]
        if self.t - self.last_pop_t > COMBO_WINDOW_S:
            self.combo = 0

    # ── for the HUD ────────────────────────────────────────────────────
    def rank(self) -> str:
        s = self.score
        return "S" if s >= 2400 else "A" if s >= 1600 else "B" if s >= 900 else "C"
