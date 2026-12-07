#!/usr/bin/env python3
"""FG-Lab Phase A Fix #5: Equivalence Test (Headless Runner vs. Real Gamescope --frame-gen-dump).

Verifies that fg_headless_runner reproduces Gamescope's real dumped synthetic frame
within epsilon on the exact same (prev.png, curr.png) pair.

Usage:
  python3 fg_lab/test_equivalence.py \
    --runner build-alderlake/src/fg_headless_runner \
    --dump-dir /tmp/gamescope_dump_0000 \
    --max-abs-diff 2 --min-psnr 48.0
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 100.0 if mse < 1e-10 else 10.0 * math.log10((255.0 * 255.0) / mse)


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify headless runner equivalence against real Gamescope dump")
    ap.add_argument("--runner", default="build-alderlake/src/fg_headless_runner")
    ap.add_argument("--dump-dir", required=True, help="Directory containing prev.png, curr.png, synthetic.png, meta.json")
    ap.add_argument("--max-abs-diff", type=int, default=2)
    ap.add_argument("--min-psnr", type=float, default=48.0)
    args = ap.parse_args()

    ddir = Path(args.dump_dir)
    prev_p, curr_p, synth_p = ddir / "prev.png", ddir / "curr.png", ddir / "synthetic.png"
    for req in (prev_p, curr_p, synth_p):
        if not req.exists():
            print(f"FAIL: Missing required dump file: {req}", file=sys.stderr)
            return 2

    meta = {}
    if (ddir / "meta.json").exists():
        meta = json.loads((ddir / "meta.json").read_text())

    out_p = ddir / "headless_equiv_out.png"
    cmd = [
        args.runner,
        "--prev", str(prev_p),
        "--curr", str(curr_p),
        "--out", str(out_p),
        "--alpha", str(meta.get("alpha", 0.5)),
        "--flow-div", str(meta.get("flow_div", 4)),
        "--scene-cut", str(meta.get("scene_cut", 0.18)),
        "--flow-scale", str(meta.get("flow_scale", 1.0)),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stderr, file=sys.stderr)
        return 1

    img_gs = cv2.imread(str(synth_p), cv2.IMREAD_COLOR)
    img_hl = cv2.imread(str(out_p), cv2.IMREAD_COLOR)
    if img_gs.shape != img_hl.shape:
        print(f"FAIL: Shape mismatch gamescope={img_gs.shape} vs headless={img_hl.shape}", file=sys.stderr)
        return 1

    max_diff = int(np.max(np.abs(img_gs.astype(np.int32) - img_hl.astype(np.int32))))
    p_val = psnr(img_gs, img_hl)
    print(f"[EQUIVALENCE] max_abs_diff={max_diff} (limit={args.max_abs_diff}) | PSNR={p_val:.2f} dB (min={args.min_psnr:.1f} dB)")
    if max_diff > args.max_abs_diff or p_val < args.min_psnr:
        print("FAIL: Headless output diverged from Gamescope dump!", file=sys.stderr)
        return 1

    print("[PASS] Headless runner matches Gamescope dump within tolerance.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
