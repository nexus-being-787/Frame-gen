#!/usr/bin/env python3
"""Build deterministic lossless 60 fps synthetic camera-turn clips (Phase 1).

Generates 3 clips exercising camera-turn stutter failure modes:
  1. turn_yaw_fast      : fast horizontal yaw turn + perspective parallax + directional motion blur
  2. turn_roll_parallax : combined camera roll/rotation + near/mid/far parallax layers + motion blur
  3. turn_whip_hud      : rapid whip-pan camera turn with static HUD + strong motion blur (false scene-cut stress)

Each clip has 13 lossless PNG frames at 60 fps (frame_0000.png .. frame_0012.png):
  - Even frames (0, 2, 4, 6, 8, 10, 12) -> 30 fps real inputs fed to fg_headless_runner
  - Odd frames  (1, 3, 5, 7, 9, 11)     -> 60 fps ground-truth midpoints for turn_judder & quality scoring
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


def _apply_directional_blur(img: np.ndarray, vx: float, vy: float, taps: int = 5) -> np.ndarray:
    """Simple directional camera motion blur along (vx, vy) in pixels."""
    mag = math.hypot(vx, vy)
    if mag < 1.0:
        return img
    acc = np.zeros_like(img, dtype=np.float32)
    h, w = img.shape[:2]
    for k in range(taps):
        t = (k / (taps - 1) - 0.5) * 0.45  # shutter angle ~162 deg
        M = np.array([[1.0, 0.0, t * vx], [0.0, 1.0, t * vy]], dtype=np.float32)
        shifted = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        acc += shifted.astype(np.float32)
    return np.clip(acc / float(taps), 0, 255).astype(np.uint8)


def _render_world(w: int, h: int, pan_x: float, pan_y: float, roll_deg: float, rng: np.random.Generator) -> np.ndarray:
    """Render 3 parallax depth layers (far sky/buildings, mid props, near pillars) with camera pan+roll."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)

    # Far layer (0.5x parallax)
    fx = (x - 0.5 * pan_x) % w
    fy = (y - 0.5 * pan_y) % h
    far = np.zeros((h, w, 3), dtype=np.float32)
    far[:, :, 0] = 55.0 + 35.0 * np.sin(fx * 0.05) + 20.0 * np.cos(fy * 0.04)
    far[:, :, 1] = 75.0 + 35.0 * np.cos(fx * 0.04 + fy * 0.03)
    far[:, :, 2] = 95.0 + 30.0 * np.sin((fx + fy) * 0.045)
    # Distant building grid
    grid = (((fx // 48) % 2) * ((fy // 36) % 2)) * 40.0
    far += grid[:, :, None]
    out = np.clip(far, 0, 255).astype(np.uint8)

    # Mid layer (1.0x parallax): textured crates/signs
    for bi in range(4):
        bx = int((bi * 180 + pan_x) % (w + 100)) - 50
        by = int(110 + (bi % 2) * 75 + pan_y * 0.8) % (h - 70)
        cv2.rectangle(out, (bx, by), (bx + 68, by + 58), (45 + bi * 35, 165 - bi * 20, 210 - bi * 30), -1)
        cv2.rectangle(out, (bx + 8, by + 8), (bx + 60, by + 50), (235, 235, 240), 2)

    # Near layer (1.6x parallax): foreground columns creating strong parallax occlusion
    for ni in range(2):
        nx = int((ni * 340 + 1.6 * pan_x) % (w + 80)) - 40
        cv2.rectangle(out, (nx, 20), (nx + 36, h - 20), (30, 40, 190), -1)
        cv2.rectangle(out, (nx + 10, 20), (nx + 26, h - 20), (220, 230, 245), -1)

    if abs(roll_deg) > 1e-3:
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), roll_deg, 1.0)
        out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    noisy = np.clip(out.astype(np.float32) + rng.normal(0.0, 2.5, out.shape), 0, 255).astype(np.uint8)
    return noisy


def _make_yaw_fast(clip_dir: Path, w: int, h: int, n_frames: int) -> dict:
    clip_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(701)
    frames = []
    vx = 20.0  # 20 px/60Hz frame = 40 px per 30fps step (fast mouse/stick turn)
    for fi in range(n_frames):
        im = _render_world(w, h, pan_x=fi * vx, pan_y=0.0, roll_deg=0.0, rng=rng)
        im = _apply_directional_blur(im, vx, 0.0)
        p = clip_dir / f"frame_{fi:04d}.png"
        cv2.imwrite(str(p), im)
        frames.append(p.name)
    return {
        "clip_id": "turn_yaw_fast",
        "game": "synthetic_camera_turn",
        "split": "val",
        "base_fps": 30.0,
        "tags": ["camera-turn", "fast-pan"],
        "hud_rects": [],
        "frames_dir": clip_dir.name,
        "frames": frames,
        "license": "CC0-synthetic",
    }


def _make_roll_parallax(clip_dir: Path, w: int, h: int, n_frames: int) -> dict:
    clip_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(702)
    frames = []
    vx, vy, droll = 14.0, 4.0, 1.8
    for fi in range(n_frames):
        im = _render_world(w, h, pan_x=fi * vx, pan_y=fi * vy, roll_deg=(fi - n_frames * 0.5) * droll, rng=rng)
        im = _apply_directional_blur(im, vx, vy)
        p = clip_dir / f"frame_{fi:04d}.png"
        cv2.imwrite(str(p), im)
        frames.append(p.name)
    return {
        "clip_id": "turn_roll_parallax",
        "game": "synthetic_camera_turn",
        "split": "val",
        "base_fps": 30.0,
        "tags": ["camera-turn", "rotation-parallax"],
        "hud_rects": [],
        "frames_dir": clip_dir.name,
        "frames": frames,
        "license": "CC0-synthetic",
    }


def _make_whip_hud(clip_dir: Path, w: int, h: int, n_frames: int) -> dict:
    clip_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(703)
    frames = []
    hud_rects = [[0.02, 0.03, 0.24, 0.14]]
    vx = 28.0  # 56 px per 30fps step: whip-pan that stresses false scene-cut detection!
    for fi in range(n_frames):
        im = _render_world(w, h, pan_x=fi * vx, pan_y=math.sin(fi * 0.5) * 6.0, roll_deg=0.6 * fi, rng=rng)
        im = _apply_directional_blur(im, vx, 0.0, taps=7)
        # Overlay crisp static HUD
        x0, y0 = int(0.02 * w), int(0.03 * h)
        x1, y1 = int(0.26 * w), int(0.17 * h)
        cv2.rectangle(im, (x0, y0), (x1, y1), (16, 16, 20), -1)
        cv2.rectangle(im, (x0, y0), (x1, y1), (220, 220, 230), 2)
        cv2.putText(im, "AMMO 30", (x0 + 8, y0 + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (245, 245, 245), 2)
        p = clip_dir / f"frame_{fi:04d}.png"
        cv2.imwrite(str(p), im)
        frames.append(p.name)
    return {
        "clip_id": "turn_whip_hud",
        "game": "synthetic_camera_turn",
        "split": "val",
        "base_fps": 30.0,
        "tags": ["camera-turn", "HUD"],
        "hud_rects": hud_rects,
        "frames_dir": clip_dir.name,
        "frames": frames,
        "license": "CC0-synthetic",
    }


def build_camera_turn_dataset(out_dir: Path, w: int = 640, h: int = 360, n_frames: int = 13) -> Path:
    if n_frames < 5 or n_frames % 2 == 0:
        raise ValueError("n_frames must be an odd integer >= 5")
    out_dir.mkdir(parents=True, exist_ok=True)
    clips = [
        _make_yaw_fast(out_dir / "turn_yaw_fast", w, h, n_frames),
        _make_roll_parallax(out_dir / "turn_roll_parallax", w, h, n_frames),
        _make_whip_hud(out_dir / "turn_whip_hud", w, h, n_frames),
    ]
    manifest = {
        "dataset": "fg_lab_camera_turn_smoke",
        "fps_source": 60.0,
        "fps_input": 30.0,
        "width": w,
        "height": h,
        "clips": clips,
    }
    mpath = out_dir / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n")
    return mpath


def main() -> int:
    ap = argparse.ArgumentParser(description="Build synthetic 60 fps camera-turn clips (rotation + parallax + motion blur)")
    ap.add_argument("--out-dir", default="fg_lab/camera_turn_smoke")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--frames", type=int, default=13)
    args = ap.parse_args()
    mpath = build_camera_turn_dataset(Path(args.out_dir), args.width, args.height, args.frames)
    print(f"[OK] Built camera-turn dataset manifest: {mpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
