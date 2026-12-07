#!/usr/bin/env python3
"""Unit tests for Camera-Turn Phase 1 (turn_judder metric, camera-turn clips, and skipped-vblank threshold)."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from build_camera_turn_clips import build_camera_turn_dataset
from eval_symptoms import evaluate_manifest, write_outputs
from symptom_metrics import turn_judder


def _pan_frame(w: int, h: int, shift_x: float) -> np.ndarray:
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    tx = 2.0 * np.pi * (x - shift_x) / w
    ty = 2.0 * np.pi * y / h
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :, 0] = 80 + 55 * np.sin(10.0 * tx) * np.cos(8.0 * ty)
    img[:, :, 1] = 100 + 55 * np.cos(8.0 * tx + 6.0 * ty)
    img[:, :, 2] = 120 + 50 * np.sin(12.0 * tx - 6.0 * ty)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_turn_judder_smooth_vs_duplicate() -> None:
    # 60 fps pan at 8 px/frame -> even frames = 0, 16, 32, 48; odd GT = 8, 24, 40
    all_f = [_pan_frame(320, 180, i * 8.0) for i in range(7)]
    real = all_f[0::2]
    gt = all_f[1::2]
    dup = [real[i + 1].copy() for i in range(len(gt))]

    j_gt = turn_judder(real, gt, gt)
    j_dup = turn_judder(real, dup, gt)
    assert j_gt["turn_judder_px"] < 0.01 and j_gt["turn_step_alternation"] < 0.10, j_gt
    assert j_dup["turn_judder_px"] > 5.0 and j_dup["turn_step_alternation"] > 0.85, j_dup
    print(
        f"[PASS] turn_judder: smooth(px={j_gt['turn_judder_px']:.3f}, alt={j_gt['turn_step_alternation']:.3f}) "
        f"vs dup(px={j_dup['turn_judder_px']:.2f}, alt={j_dup['turn_step_alternation']:.3f})"
    )


def test_camera_turn_smoke_pipeline() -> None:
    with tempfile.TemporaryDirectory(prefix="fg_ct_unit_") as td:
        tdir = Path(td)
        mpath = build_camera_turn_dataset(tdir / "ct", w=320, h=180, n_frames=7)
        rep = evaluate_manifest(mpath, runner="unused", methods=["duplicate", "blend"], params_path=None, runner_args=[], label="ct_unit")
        out_dir = tdir / "out"
        write_outputs(rep, out_dir)
        assert "camera-turn" in rep["methods"]["duplicate"]["per_tag"]
        assert rep["methods"]["duplicate"]["per_tag"]["camera-turn"]["turn_step_alternation"] > 0.70
        assert (out_dir / "symptoms_report.md").exists()
    print("[PASS] camera-turn smoke dataset + eval_symptoms.py turn_judder reporting")


def test_skipped_vblank_threshold() -> None:
    with tempfile.TemporaryDirectory(prefix="fg_sk_unit_") as td:
        jp = Path(td) / "stats.json"
        jp.write_text(json.dumps({
            "force_vsync": True,
            "backend": "drm",
            "elapsed_sec": 600.0,
            "frametime_source": "actual_present_timestamp",
            "total_flips": 1000,
            "flips_off_vblank": 0,
            "flips_async_submitted": 0,
            "synthetic_skipped": 3,
            "synthetic_duplicated": 1,
            "hardware_reality": {
                "drm_seq_delta_ne_1": 15,
                "drm_seq_delta_0": 0,
                "drm_seq_delta_gt_1": 15,
                "wl_feedback_no_vsync": 0,
                "present_skipped_vblanks": 15,
                "skipped_vblanks": 15,
                "skipped_vblank_pct": 1.5,
            },
            "flow_diagnostics": {
                "samples": 500,
                "scene_cut_triggers": 2,
                "mean_fallback_frac": 0.12,
                "mean_conf": 0.78,
                "flow_mag_p50": 4.2,
                "flow_mag_p95": 18.5,
                "flow_mag_p99": 27.1,
            },
            "present_frametime_ms": {"samples": 999, "mean": 16.7, "stdev": 0.4, "p99": 17.5, "pct_off_target_gt_2ms": 0.2},
        }))

        r_fail = subprocess.run(
            ["python3", "-B", "fg_lab/analyze_track_a_tearing.py", "--stats-json", str(jp), "--max-skipped-vblank-pct", "1.0", "--assert-zero-off-vblank"],
            capture_output=True, text=True,
        )
        assert r_fail.returncode != 0 and "skipped_vblank_pct=1.500%" in r_fail.stderr and "[PASS]" not in r_fail.stdout, (r_fail.returncode, r_fail.stderr)

        r_ok = subprocess.run(
            ["python3", "-B", "fg_lab/analyze_track_a_tearing.py", "--stats-json", str(jp), "--max-skipped-vblank-pct", "2.0", "--assert-zero-off-vblank"],
            capture_output=True, text=True,
        )
        assert r_ok.returncode == 0 and "[PASS]" in r_ok.stdout and "[FLOW DIAGNOSTICS]" in r_ok.stdout, (r_ok.returncode, r_ok.stdout, r_ok.stderr)
    print("[PASS] analyze_track_a_tearing.py skipped-vblank threshold + flow_diagnostics display")


def main() -> int:
    test_turn_judder_smooth_vs_duplicate()
    test_camera_turn_smoke_pipeline()
    test_skipped_vblank_threshold()
    print("[ALL PASS] Camera-Turn Phase 1 unit suite complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
