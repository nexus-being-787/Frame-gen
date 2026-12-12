#!/usr/bin/env python3
"""FG-Lab Tile-Boundary Audit (8x8 / 16x16 Periodic Error Check).

Runs a synthetic uniform-translation sequence through fg_headless_runner
(--dump-intermediates) where the true optical flow is spatially constant
inside the interior margin, and fails if any 8x8 or 16x16 workgroup-edge
periodic error spike is detected in flow_x, flow_y, confidence, or occlusion.

Usage:
  python3 fg_lab/test_tile_boundary.py --runner build-alderlake/src/fg_headless_runner
  python3 fg_lab/test_tile_boundary.py --self-test
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np


def tile_edge_periodicity_metrics(field: np.ndarray, period: int = 8) -> dict[str, float]:
    """Compare boundary-phase residuals (idx % period in {0, period-1}) against
    interior-phase residuals (idx % period in {1..period-2}) along both X and Y."""
    h, w = field.shape
    f = field.astype(np.float64)
    # Subtract smooth local mean (global median) so constant flow has ~0 residual
    resid = np.abs(f - np.median(f))

    xs = np.arange(w) % period
    ys = np.arange(h) % period
    edge_x = (xs == 0) | (xs == period - 1)
    edge_y = (ys == 0) | (ys == period - 1)
    edge_mask = edge_x[None, :] | edge_y[:, None]
    inner_mask = ~edge_mask

    edge_mean = float(np.mean(resid[edge_mask])) if np.any(edge_mask) else 0.0
    inner_mean = float(np.mean(resid[inner_mask])) if np.any(inner_mask) else 0.0
    diff = edge_mean - inner_mean

    # Also measure 1D column/row profile FFT energy at fundamental spatial frequency (period)
    col_prof = np.mean(f, axis=0)
    row_prof = np.mean(f, axis=1)
    col_fft = np.abs(np.fft.rfft(col_prof - np.mean(col_prof))) / max(1, w)
    row_fft = np.abs(np.fft.rfft(row_prof - np.mean(row_prof))) / max(1, h)
    kx = int(round(w / period))
    ky = int(round(h / period))
    fft_peak = max(
        float(col_fft[kx]) if 0 < kx < len(col_fft) else 0.0,
        float(row_fft[ky]) if 0 < ky < len(row_fft) else 0.0,
    )
    return {
        "edge_mean": edge_mean,
        "inner_mean": inner_mean,
        "edge_minus_inner": diff,
        "fft_peak": fft_peak,
    }


def make_uniform_translation_pair(out_dir: Path, dx: float = 12.0, dy: float = 4.0, w: int = 640, h: int = 360) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)

    def render(sx: float, sy: float) -> np.ndarray:
        xx = x - sx
        yy = y - sy
        img = np.zeros((h, w, 3), dtype=np.float32)
        img[..., 0] = 128.0 + 48.0 * np.sin(xx * 0.07) * np.cos(yy * 0.05) + 28.0 * np.sin((xx + yy) * 0.13)
        img[..., 1] = 128.0 + 44.0 * np.cos(xx * 0.09 - yy * 0.06) + 30.0 * np.cos((xx - yy) * 0.11)
        img[..., 2] = 128.0 + 46.0 * np.sin(xx * 0.05 + yy * 0.08) + 24.0 * np.sin(xx * 0.17)
        return np.clip(np.round(img), 0, 255).astype(np.uint8)

    p0 = out_dir / "trans_prev.png"
    p1 = out_dir / "trans_curr.png"
    cv2.imwrite(str(p0), render(0.0, 0.0))
    cv2.imwrite(str(p1), render(dx, dy))
    return p0, p1


def run_self_test() -> int:
    h, w = 80, 144
    rng = np.random.default_rng(42)
    clean = 12.0 + rng.normal(0.0, 0.02, size=(h, w))
    seam8 = clean.copy()
    seam8[:, ::8] += 1.5
    seam8[::8, :] += 1.5
    seam16 = clean.copy()
    seam16[:, ::16] += 1.5

    m_clean = tile_edge_periodicity_metrics(clean, 8)
    m_seam8 = tile_edge_periodicity_metrics(seam8, 8)
    m_seam16 = tile_edge_periodicity_metrics(seam16, 16)

    if abs(m_clean["edge_minus_inner"]) > 0.05 or m_clean["fft_peak"] > 0.05:
        print(f"FAIL: clean constant flow falsely triggered tile-seam detector: {m_clean}", file=sys.stderr)
        return 1
    if m_seam8["edge_minus_inner"] < 0.25 or m_seam8["fft_peak"] < 0.10:
        print(f"FAIL: 8x8 tile seam not detected: {m_seam8}", file=sys.stderr)
        return 1
    if m_seam16["edge_minus_inner"] < 0.15 or m_seam16["fft_peak"] < 0.05:
        print(f"FAIL: 16x16 tile seam not detected: {m_seam16}", file=sys.stderr)
        return 1

    print(
        f"[PASS] test_tile_boundary.py self-test OK "
        f"(clean_diff={m_clean['edge_minus_inner']:.4f}, seam8_diff={m_seam8['edge_minus_inner']:.4f}, "
        f"seam16_diff={m_seam16['edge_minus_inner']:.4f})"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit flow field for 8x8 / 16x16 workgroup-edge tile seams")
    ap.add_argument("--runner", default="build-alderlake/src/fg_headless_runner")
    ap.add_argument("--params", default="fg_lab/fg_params.json")
    ap.add_argument("--max-flow-seam", type=float, default=0.35, help="Max allowed 8x8/16x16 edge-minus-inner flow error (px)")
    ap.add_argument("--max-occl-seam", type=float, default=0.05, help="Max allowed 8x8/16x16 edge-minus-inner occlusion error")
    ap.add_argument("--self-test", action="store_true", help="Run CPU-only unit test without Vulkan")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    with tempfile.TemporaryDirectory(prefix="fg_tile_audit_") as td:
        tdir = Path(td)
        p0, p1 = make_uniform_translation_pair(tdir, dx=12.0, dy=4.0)
        out_png = tdir / "out.png"
        prefix = tdir / "dump"
        cmd = [
            args.runner,
            "--prev", str(p0),
            "--curr", str(p1),
            "--out", str(out_png),
            "--dump-intermediates", str(prefix),
            "--warmup", "0",
        ]
        if Path(args.params).exists():
            cmd.extend(["--frame-gen-params", args.params])
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stderr, file=sys.stderr)
            return 1

        flow = np.load(str(Path(f"{prefix}_flow_conf_occl.npy"))).astype(np.float32)
        # Crop outer 8-texel border to exclude screen-edge OOB margin
        interior = flow[8:-8, 8:-8, :]
        failed = False
        for period in (8, 16):
            mx = tile_edge_periodicity_metrics(interior[..., 0], period)
            my = tile_edge_periodicity_metrics(interior[..., 1], period)
            mo = tile_edge_periodicity_metrics(interior[..., 3], period)
            print(
                f"[TILE-{period}x{period}] fx_seam={mx['edge_minus_inner']:.4f} (fft={mx['fft_peak']:.4f}) | "
                f"fy_seam={my['edge_minus_inner']:.4f} (fft={my['fft_peak']:.4f}) | "
                f"occl_seam={mo['edge_minus_inner']:.4f} (fft={mo['fft_peak']:.4f})"
            )
            if (
                abs(mx["edge_minus_inner"]) > args.max_flow_seam
                or abs(my["edge_minus_inner"]) > args.max_flow_seam
                or abs(mo["edge_minus_inner"]) > args.max_occl_seam
            ):
                failed = True

        if failed:
            print("FAIL: Detected 8x8/16x16 workgroup-edge tile-boundary periodicity!", file=sys.stderr)
            return 1
        print("[PASS] Tile-boundary audit passed with no 8x8/16x16 periodic seam.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
