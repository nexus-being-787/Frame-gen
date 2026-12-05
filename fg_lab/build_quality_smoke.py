#!/usr/bin/env python3
"""Build a deterministic lossless 60 fps smoke dataset for Quality Milestone Step 1.

Generates 4 clips covering the required scenario tags:
  - night-vision : dark low-luma green-tinted scene with sensor grain + moving silhouette
  - fast-pan     : high-speed horizontal camera pan with foreground occluder pole
  - HUD          : crisp static HUD (minimap, speedometer, text) over moving scene
  - particles    : bright transient sparks/smoke over textured background motion

Each clip has 9 frames at 60 fps (frame_0000.png .. frame_0008.png):
  - Even frames (0, 2, 4, 6, 8) -> 30 fps real input frames fed to fg_headless_runner
  - Odd frames  (1, 3, 5, 7)    -> 60 fps ground-truth midpoints for reference evaluation
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def _make_night_vision(clip_dir: Path, w: int, h: int, n_frames: int) -> dict:
    clip_dir.mkdir(parents=True, exist_ok=True)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    rng = np.random.default_rng(101)
    frames = []
    for fi in range(n_frames):
        pan = fi * 5.0
        xs = (x - pan) % w
        base = 22.0 + 14.0 * np.sin(xs * 0.04) + 10.0 * np.cos(y * 0.03)
        img = np.zeros((h, w, 3), dtype=np.float32)
        img[:, :, 0] = base * 0.35  # B
        img[:, :, 1] = base * 1.45  # G (night-vision phosphor tint)
        img[:, :, 2] = base * 0.30  # R
        # Moving dark silhouette
        cx = int(140 + fi * 18)
        cv2.rectangle(img, (cx, 110), (cx + 64, 290), (6.0, 20.0, 6.0), -1)
        # Independent per-frame sensor grain (sigma ~ 7.5)
        img += rng.normal(0.0, 7.5, size=(h, w, 3)).astype(np.float32)
        out = np.clip(img, 0, 255).astype(np.uint8)
        p = clip_dir / f"frame_{fi:04d}.png"
        cv2.imwrite(str(p), out)
        frames.append(p.name)
    return {
        "clip_id": "smoke_night_vision",
        "game": "synthetic_smoke",
        "split": "val",
        "base_fps": 30.0,
        "tags": ["night-vision"],
        "hud_rects": [],
        "frames_dir": clip_dir.name,
        "frames": frames,
        "license": "CC0-synthetic",
    }


def _make_fast_pan(clip_dir: Path, w: int, h: int, n_frames: int) -> dict:
    clip_dir.mkdir(parents=True, exist_ok=True)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    rng = np.random.default_rng(202)
    frames = []
    for fi in range(n_frames):
        # Fast 16 px/frame (32 px per 30 fps step) horizontal background pan
        pan = fi * 16.0
        xs = (x - pan) % w
        img = np.zeros((h, w, 3), dtype=np.float32)
        img[:, :, 0] = 60.0 + 45.0 * np.sin(xs * 0.08) + 20.0 * np.cos(y * 0.05)
        img[:, :, 1] = 85.0 + 40.0 * np.cos(xs * 0.05 + y * 0.04)
        img[:, :, 2] = 110.0 + 35.0 * np.sin((xs + y) * 0.06)
        # High-contrast vertical stripes on background
        stripe = ((xs // 40) % 2) * 35.0
        img += stripe[:, :, None]
        img += rng.normal(0.0, 2.5, size=(h, w, 3)).astype(np.float32)
        out = np.clip(img, 0, 255).astype(np.uint8)
        # Foreground pole moving at different parallax (creates strong disocclusion halos)
        px = int(200 + fi * 22) % (w - 60)
        cv2.rectangle(out, (px, 30), (px + 44, h - 30), (25, 30, 210), -1)
        cv2.rectangle(out, (px + 12, 30), (px + 32, h - 30), (235, 240, 250), -1)
        p = clip_dir / f"frame_{fi:04d}.png"
        cv2.imwrite(str(p), out)
        frames.append(p.name)
    return {
        "clip_id": "smoke_fast_pan",
        "game": "synthetic_smoke",
        "split": "val",
        "base_fps": 30.0,
        "tags": ["fast-pan"],
        "hud_rects": [],
        "frames_dir": clip_dir.name,
        "frames": frames,
        "license": "CC0-synthetic",
    }


def _make_hud_scene(clip_dir: Path, w: int, h: int, n_frames: int) -> dict:
    clip_dir.mkdir(parents=True, exist_ok=True)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    rng = np.random.default_rng(303)
    frames = []
    # Normalized [x, y, w, h] rects for top-left telemetry + bottom-right speedo
    hud_rects = [
        [0.02, 0.03, 0.24, 0.14],
        [0.74, 0.72, 0.23, 0.24],
    ]
    for fi in range(n_frames):
        pan = fi * 10.0
        xs = (x - pan) % w
        img = np.zeros((h, w, 3), dtype=np.float32)
        img[:, :, 0] = 55.0 + 35.0 * np.sin(xs * 0.06) + 25.0 * np.cos(y * 0.04)
        img[:, :, 1] = 75.0 + 35.0 * np.cos(xs * 0.04 + y * 0.05)
        img[:, :, 2] = 90.0 + 30.0 * np.sin((xs - y) * 0.05)
        img += rng.normal(0.0, 3.0, size=(h, w, 3)).astype(np.float32)
        out = np.clip(img, 0, 255).astype(np.uint8)

        # Moving vehicle passing behind HUD corners
        cx = int(80 + fi * 20)
        cv2.rectangle(out, (cx, 150), (cx + 120, 270), (220, 180, 40), -1)

        # Crisp static HUD elements
        x0, y0 = int(0.02 * w), int(0.03 * h)
        x1, y1 = int(0.26 * w), int(0.17 * h)
        cv2.rectangle(out, (x0, y0), (x1, y1), (18, 18, 22), -1)
        cv2.rectangle(out, (x0, y0), (x1, y1), (220, 220, 230), 2)
        cv2.putText(out, "FPS 60", (x0 + 10, y0 + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (245, 245, 245), 2)

        sx0, sy0 = int(0.74 * w), int(0.72 * h)
        sx1, sy1 = int(0.97 * w), int(0.96 * h)
        cv2.rectangle(out, (sx0, sy0), (sx1, sy1), (16, 20, 26), -1)
        cv2.circle(out, ((sx0 + sx1) // 2, (sy0 + sy1) // 2), 34, (40, 200, 255), 3)
        cv2.putText(out, "128", (sx0 + 44, sy0 + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        p = clip_dir / f"frame_{fi:04d}.png"
        cv2.imwrite(str(p), out)
        frames.append(p.name)
    return {
        "clip_id": "smoke_hud",
        "game": "synthetic_smoke",
        "split": "val",
        "base_fps": 30.0,
        "tags": ["HUD"],
        "hud_rects": hud_rects,
        "frames_dir": clip_dir.name,
        "frames": frames,
        "license": "CC0-synthetic",
    }


def _make_particles_scene(clip_dir: Path, w: int, h: int, n_frames: int) -> dict:
    clip_dir.mkdir(parents=True, exist_ok=True)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    rng = np.random.default_rng(404)
    # 45 deterministic sparks with velocities
    sparks_x = rng.uniform(80, w - 80, size=45)
    sparks_y = rng.uniform(60, h - 60, size=45)
    sparks_vx = rng.uniform(-14.0, 14.0, size=45)
    sparks_vy = rng.uniform(-10.0, 6.0, size=45)
    frames = []
    for fi in range(n_frames):
        pan = fi * 6.0
        xs = (x - pan) % w
        img = np.zeros((h, w, 3), dtype=np.float32)
        img[:, :, 0] = 35.0 + 25.0 * np.sin(xs * 0.05) + 15.0 * np.cos(y * 0.05)
        img[:, :, 1] = 42.0 + 25.0 * np.cos(xs * 0.04 + y * 0.03)
        img[:, :, 2] = 58.0 + 25.0 * np.sin((xs + y) * 0.04)
        img += rng.normal(0.0, 3.5, size=(h, w, 3)).astype(np.float32)
        out = np.clip(img, 0, 255).astype(np.uint8)
        for si in range(len(sparks_x)):
            px = int((sparks_x[si] + fi * sparks_vx[si]) % w)
            py = int((sparks_y[si] + fi * sparks_vy[si]) % h)
            # Flickering bright fire/spark particles
            bright = 210 if ((si + fi) % 3 != 0) else 255
            cv2.circle(out, (px, py), 4 + (si % 3), (40, bright - 40, bright), -1)
        p = clip_dir / f"frame_{fi:04d}.png"
        cv2.imwrite(str(p), out)
        frames.append(p.name)
    return {
        "clip_id": "smoke_particles",
        "game": "synthetic_smoke",
        "split": "val",
        "base_fps": 30.0,
        "tags": ["particles"],
        "hud_rects": [],
        "frames_dir": clip_dir.name,
        "frames": frames,
        "license": "CC0-synthetic",
    }


def build_smoke_dataset(out_dir: Path, w: int = 640, h: int = 360, n_frames: int = 9) -> Path:
    if n_frames < 5 or n_frames % 2 == 0:
        raise ValueError("n_frames must be an odd integer >= 5 (even=real 30fps, odd=60fps GT)")
    out_dir.mkdir(parents=True, exist_ok=True)
    clips = [
        _make_night_vision(out_dir / "smoke_night_vision", w, h, n_frames),
        _make_fast_pan(out_dir / "smoke_fast_pan", w, h, n_frames),
        _make_hud_scene(out_dir / "smoke_hud", w, h, n_frames),
        _make_particles_scene(out_dir / "smoke_particles", w, h, n_frames),
    ]
    manifest = {
        "dataset": "fg_lab_quality_smoke",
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
    ap = argparse.ArgumentParser(description="Build synthetic lossless 60 fps smoke dataset for Step 1 symptom metrics")
    ap.add_argument("--out-dir", default="fg_lab/quality_smoke")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--frames", type=int, default=9, help="Odd number >= 5 (even=real 30fps, odd=60fps GT)")
    args = ap.parse_args()
    mpath = build_smoke_dataset(Path(args.out_dir), args.width, args.height, args.frames)
    print(f"[OK] Built quality smoke dataset manifest: {mpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
