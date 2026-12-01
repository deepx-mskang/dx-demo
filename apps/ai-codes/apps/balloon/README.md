# Balloon Pop — a 3-stage boss-fight party game on the DEEPX NPU

Pop the balloons floating up the screen with your hands (yolo26n-pose on DX-M1;
each fingertip is extrapolated past the wrist along the forearm). Everyone in front
of the camera plays together with one score. Bombs cost points, gold balloons pay
more, clock balloons add 3 s, and every stage ends with a boss balloon that takes
many hits (announced by a short BOSS! warning screen); each stage is faster, busier
and has a tougher boss.

```bash
./run.sh                                   # camera 0, full screen — Q / ESC quits
./run.sh --windowed --seed 7
./run.sh --video clip.mp4 --no-display --frames 900 --autostart --save out.mp4
../../.venv/bin/python -m pytest -q        # rules: test_game_logic.py
```

| File | Role |
|---|---|
| `game_logic.py` | the rules only (no camera, NPU or drawing): stages, spawning, scoring, boss |
| `pose_npu.py` | yolo26n-pose through `dx_engine` (async `run_async` + callback) |
| `render.py` | drawing: balloons, boss, bursts, HUD, phase screens (Pretendard via Pillow, cached) |
| `screen.py` | full-screen window that fills the screen with or without a window manager |
| `balloon_pop.py` | the app: camera → NPU → rules → drawing → window |
| `config.json` | detection thresholds and the fingertip reach |

Tuning: `game_logic.STAGES` (wave seconds, spawn interval, rise speed, radius, bomb/gold/clock odds, sway, boss HP / time / speed).
The prompt this game answers and how to rebuild it with dx-agent-dev: `../../Howto.md`.
