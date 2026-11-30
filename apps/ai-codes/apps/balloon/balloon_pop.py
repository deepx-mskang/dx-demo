#!/usr/bin/env python3
"""Balloon Pop — a 3-stage, boss-fight party game driven by yolo26n-pose on the DEEPX NPU.

Pop the balloons that float up the screen by touching them with your hands. Bombs
cost points, gold balloons are worth more, clock balloons add time, and every stage
ends with a boss balloon that takes many hits. Each stage is faster and busier, and
everyone in front of the camera plays at once (one shared score).

    python balloon_pop.py --camera 0                 # live, full screen (Q / ESC quits)
    python balloon_pop.py --video clip.mp4 --windowed
    python balloon_pop.py --video clip.mp4 --no-display --frames 600 --save out.mp4   # headless check
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import game_logic as G           # noqa: E402
from pose_npu import PoseEstimator, PoseWorker   # noqa: E402
from render import Renderer, blend_rect           # noqa: E402
from screen import fullscreen_frame, make_fullscreen, screen_size                # noqa: E402

try:   # the kiosk's "Back to start" button (only shown when the kiosk started us)
    sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
    from home_button import HomeButton            # noqa: E402
except ImportError:
    HomeButton = None

DEFAULT_MODELS = (
    os.path.join(HERE, "yolo26n-pose.dxnn"),
    os.path.expanduser("~/dx-demos/workspace/models/yolo/yolo26-n-pose_640x640.dxnn"),
    os.path.expanduser("~/dx-all-suite/workspace/res/models/models-2_5_0/yolo26-n-pose_640x640.dxnn"),
)
WINDOW = "Balloon Pop"


def find_model(arg):
    if arg:
        return arg
    for p in DEFAULT_MODELS:
        if os.path.isfile(p):
            return p
    sys.exit("yolo26n-pose .dxnn not found; pass --model /path/to/yolo26n-pose.dxnn")


def open_source(args):
    if args.video:
        cap = cv2.VideoCapture(args.video)
    else:
        cap = cv2.VideoCapture(int(args.camera), cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_FPS, 30)
        # (no CAP_PROP_BUFFERSIZE=1: on V4L2 it halves the camera to 15 fps)
    if not cap.isOpened():
        sys.exit(f"cannot open {'video ' + args.video if args.video else 'camera ' + str(args.camera)}")
    return cap


def fit(frame, w, h):
    """Crop to 16:9 and resize to the render size."""
    fh, fw = frame.shape[:2]
    if fw / fh > w / h:
        nw = int(fh * w / h)
        frame = frame[:, (fw - nw) // 2:(fw - nw) // 2 + nw]
    else:
        nh = int(fw * h / w)
        frame = frame[(fh - nh) // 2:(fh - nh) // 2 + nh]
    if frame.shape[1] != w:
        frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
    return frame


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--camera", default="0", help="camera index (default 0)")
    src.add_argument("--video", help="video file instead of the camera (loops)")
    ap.add_argument("--model", help="yolo26n-pose .dxnn (auto-detected if omitted)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--windowed", action="store_true", help="a normal window instead of full screen")
    ap.add_argument("--no-display", action="store_true", help="headless (use with --frames / --save)")
    ap.add_argument("--frames", type=int, default=0, help="stop after N frames (0 = run until Q/ESC)")
    ap.add_argument("--save", help="write the rendered game to this .mp4")
    ap.add_argument("--seed", type=int, default=None, help="fixed random seed (default: random)")
    ap.add_argument("--no-mirror", action="store_true", help="do not mirror the camera image")
    ap.add_argument("--autostart", action="store_true", help="start at once instead of waiting for a raised hand")
    ap.add_argument("--config", default=os.path.join(HERE, "config.json"))
    args = ap.parse_args()

    cfg = {}
    if os.path.isfile(args.config):
        with open(args.config) as f:
            cfg = json.load(f)
    score_thr = float(cfg.get("score_threshold", 0.35))
    kp_thr = float(cfg.get("keypoint_confidence", 0.3))
    reach = float(cfg.get("fingertip_reach", 0.35))

    W, H = args.width, args.height
    worker = PoseWorker(PoseEstimator(find_model(args.model), score_thr=score_thr))
    cap = open_source(args)
    mirror = not args.no_mirror and not args.video
    game = G.Game(seed=args.seed)
    if args.autostart:
        game.start()
    rend = Renderer(W, H)
    writer = None
    if args.save:
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))

    display_size = None
    if not args.no_display:
        if args.windowed:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
            cv2.resizeWindow(WINDOW, W, H)
        else:
            display_size = screen_size()
            make_fullscreen(WINDOW)
    home = HomeButton() if HomeButton is not None else None
    if home is not None and home.enabled and not args.no_display:
        home.attach(WINDOW)

    rng = np.random.default_rng()
    last = t_start = time.perf_counter()
    frames, fps, fps_n, fps_t = 0, 0.0, 0, last
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if args.video:                 # loop the clip
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                print("camera read failed", file=sys.stderr)
                break
            frame = fit(frame, W, H)
            if mirror:
                frame = cv2.flip(frame, 1)
            worker.submit(frame)
            now = time.perf_counter()
            dt = min(0.1, now - last) if not args.no_display else 1 / 30
            last = now

            people = worker.people()
            hands, raised = [], False
            for p in people:
                hands += [(x / H, y / H) for x, y in G.hand_points(p.kpts, kp_thr, reach)]
                raised = raised or G.hands_raised(p.kpts, kp_thr)
            game.update(dt, hands, raised)

            # draw: the camera, a brand-blue tint so the balloons stand out, the game
            img = frame
            blend_rect(img, 0, 0, W, H, (60, 20, 6), 0.28)
            for b in game.balloons:
                rend.balloon(img, b, game.t)
            if game.boss is not None:
                rend.boss(img, game.boss, game.t, hands)
            rend.pops(img, game.pops, game.t)
            rend.hands(img, hands, game.t)
            rend.hud(img, game, worker.fps, quit_hint=not (home and home.enabled))
            rend.overlay(img, game)
            if game.shake > 0:
                dx, dy = (rng.integers(-12, 13, 2) * game.shake).astype(int)
                img = np.roll(img, (int(dy), int(dx)), axis=(0, 1))

            if writer is not None:
                saved = img
                if home is not None and not args.no_display and home.enabled:
                    saved = img.copy()
                    home.draw(saved, right_margin=0.015, bottom_margin=0.07)
                writer.write(saved)
            if not args.no_display:
                display = fullscreen_frame(img, display_size) if display_size else img
                if home is not None:
                    home.draw(display, right_margin=0.015, bottom_margin=0.07)
                cv2.imshow(WINDOW, display)
                key = cv2.waitKey(1) & 0xFF
                if home is not None:
                    home.key(key)
                if key in (ord("q"), ord("Q"), 27) or (home is not None and home.pressed):
                    break
                if key == ord(" ") and game.phase == "READY":
                    game.start()
                # (no close-button check: the window is full screen with no frame, and
                # without a window manager GTK reports it as not visible at all)

            frames += 1
            fps_n += 1
            if now - fps_t >= 1:
                fps, fps_n, fps_t = fps_n / (now - fps_t), 0, now
            if args.frames and frames >= args.frames:
                break
    finally:
        worker.close()
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
    elapsed = max(1e-6, time.perf_counter() - t_start)
    print(f"[BALLOON POP] frames {frames}  {frames / elapsed:.1f} fps  score {game.score}  popped {game.popped}  "
          f"bosses {game.boss_defeated}  npu {worker.fps:.1f} fps  phase {game.phase}")


if __name__ == "__main__":
    main()
