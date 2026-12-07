#!/usr/bin/env python3
"""FG-Lab Phase A: Determinism & Golden-Image Regression Test for fg_headless_runner.

1. Generates a deterministic synthetic 640x360 lossless PNG pair (prev.png, curr.png) with translation + occluder.
2. Runs fg_headless_runner TWICE and asserts exact bit-identical determinism (max_abs_diff == 0).
3. With --init-golden: saves golden_ref.png + golden_sha256.txt.
4. Otherwise: compares current output against golden_ref.png within epsilon (default: max_abs_diff <= 1).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np


def make_synthetic_pair(out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = 640, 360
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)

    def render(shift_x: int) -> np.ndarray:
        img = np.zeros((h, w, 3), dtype=np.uint8)
        # Smooth textured background moving right by shift_x
        xs = (x - shift_x) % w
        img[..., 0] = np.clip(40 + 35 * np.sin(xs * 0.05) + 25 * np.cos(y * 0.04), 0, 255).astype(np.uint8)
        img[..., 1] = np.clip(60 + 40 * np.cos(xs * 0.03 + y * 0.02), 0, 255).astype(np.uint8)
        img[..., 2] = np.clip(80 + 30 * np.sin((xs + y) * 0.04), 0, 255).astype(np.uint8)
        # High-contrast moving box
        bx = 160 + shift_x * 2
        cv2.rectangle(img, (bx, 110), (bx + 90, 220), (30, 220, 240), -1)
        # Static foreground occluding pillar
        cv2.rectangle(img, (300, 70), (345, 290), (200, 60, 80), -1)
        # Static top-left HUD text box
        cv2.rectangle(img, (16, 16), (120, 48), (15, 15, 15), -1)
        cv2.putText(img, "HUD 60", (24, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2)
        return img

    p0 = out_dir / "synth_prev.png"
    p1 = out_dir / "synth_curr.png"
    cv2.imwrite(str(p0), render(0))
    cv2.imwrite(str(p1), render(12))
    return p0, p1


def run_runner(runner_bin: str, prev_p: Path, curr_p: Path, out_p: Path, alpha: float = 0.5) -> dict:
    cmd = [runner_bin, "--prev", str(prev_p), "--curr", str(curr_p), "--out", str(out_p), "--alpha", str(alpha)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stderr, file=sys.stderr)
        raise RuntimeError(f"fg_headless_runner exited with code {res.returncode}")
    return json.loads(res.stdout.strip().splitlines()[-1])


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="FG-Lab Phase A determinism & golden regression test")
    ap.add_argument("--runner", default="build-alderlake/src/fg_headless_runner", help="Path to compiled fg_headless_runner")
    ap.add_argument("--work-dir", default="fg_lab/golden_data")
    ap.add_argument("--init-golden", action="store_true", help="Create/overwrite golden_ref.png")
    ap.add_argument("--max-abs-diff", type=int, default=1, help="Max allowed per-channel pixel diff vs golden (default: 1)")
    args = ap.parse_args()

    wdir = Path(args.work_dir)
    prev_p, curr_p = make_synthetic_pair(wdir)
    out1 = wdir / "run1.png"
    out2 = wdir / "run2.png"

    rep1 = run_runner(args.runner, prev_p, curr_p, out1)
    rep2 = run_runner(args.runner, prev_p, curr_p, out2)

    img1 = cv2.imread(str(out1), cv2.IMREAD_UNCHANGED)
    img2 = cv2.imread(str(out2), cv2.IMREAD_UNCHANGED)
    det_diff = int(np.max(np.abs(img1.astype(np.int32) - img2.astype(np.int32))))
    print(f"[DETERMINISM] max_abs_diff={det_diff} | run1_ms={rep1['pass_ms']} | run2_ms={rep2['pass_ms']}")
    if det_diff != 0:
        print("FAIL: output is non-deterministic across identical runs!", file=sys.stderr)
        return 1

    dev_slug = "".join(c if c.isalnum() else "_" for c in rep1["device"]).strip("_")
    dev_dir = wdir / dev_slug
    dev_dir.mkdir(parents=True, exist_ok=True)
    golden_p = dev_dir / "golden_ref.png"
    if args.init_golden:
        golden_p.write_bytes(out1.read_bytes())
        (dev_dir / "golden_sha256.txt").write_text(sha256_file(golden_p) + "\n")
        print(f"[GOLDEN INIT] Saved {golden_p} (device={rep1['device']}, sha256={sha256_file(golden_p)[:16]}...)")
        return 0
    if not golden_p.exists():
        print(f"FAIL: Golden reference missing at {golden_p}. Run with --init-golden first.", file=sys.stderr)
        return 2

    gimg = cv2.imread(str(golden_p), cv2.IMREAD_UNCHANGED)
    gdiff = int(np.max(np.abs(img1.astype(np.int32) - gimg.astype(np.int32))))
    mean_diff = float(np.mean(np.abs(img1.astype(np.float32) - gimg.astype(np.float32))))
    print(f"[GOLDEN CHECK] max_abs_diff={gdiff} (limit={args.max_abs_diff}) | mean_abs_diff={mean_diff:.5f}")
    if gdiff > args.max_abs_diff:
        print("FAIL: Golden regression exceeded epsilon!", file=sys.stderr)
        return 1

    print("[PASS] Determinism (0 diff) and golden regression passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
