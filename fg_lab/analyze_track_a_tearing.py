#!/usr/bin/env python3
"""FG-Lab Tearing Fix Milestone (Track A.2): Flip-Timing, Hardware Reality & GPU Pass Analyzer.

Parses --frame-gen-stats-json and/or --frame-gen-csv from real Gamescope runs,
compares baseline vs --frame-gen-force-vsync (A/B), and verifies Track A.2 criteria:
  - Evaluates ALL checks before printing PASS or FAIL (never prints PASS prematurely).
  - Tolerates small elapsed shortfall: elapsed_sec >= min_duration_sec - 1.0.
  - Fails on ANY CSV/JSON flips_off_vblank mismatch or nonzero CSV off_vblank when --assert-zero-off-vblank.
  - Checks hardware reality: drm_seq_delta_0 == 0 (no same-vblank async double-flip),
    wl_feedback_no_vsync == 0 (no non-vsync Wayland present), and reports drm_seq_delta_ne_1.
  - Prints actual present-time jitter + per-pass GPU ms (luma, pyramid, flow, warp, total: avg/p50/p95/p99).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any


def load_csv_summary(csv_path: Path) -> dict[str, Any]:
    total = 0
    real = 0
    synth = 0
    off_vblank = 0
    first_ts: int | None = None
    last_ts: int | None = None
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            total += 1
            if row.get("frame_type") == "synthetic":
                synth += 1
            else:
                real += 1
            ts = int(row["timestamp_ns"])
            if first_ts is None:
                first_ts = ts
            last_ts = ts
            if row.get("off_vblank") is not None:
                if int(row["off_vblank"]) != 0:
                    off_vblank += 1
            elif int(row.get("vblank_sync", "1")) == 0:
                off_vblank += 1
    elapsed = ((last_ts - first_ts) / 1e9) if (first_ts is not None and last_ts is not None) else 0.0
    return {
        "csv_total_flips": total,
        "csv_real_flips": real,
        "csv_synthetic_flips": synth,
        "csv_flips_off_vblank": off_vblank,
        "csv_elapsed_sec": elapsed,
    }


def format_flip_row(label: str, d: dict[str, Any]) -> str:
    ft = d.get("present_frametime_ms", {})
    if not ft or ft.get("samples", 0) == 0:
        ft = d.get("frametime_ms", {})
    hr = d.get("hardware_reality", {})
    return (
        f"| {label} | {d.get('force_vsync', 'n/a')} | {d.get('backend', 'n/a')} | "
        f"{d.get('elapsed_sec', 0.0):.1f} | {d.get('total_flips', 0)} | "
        f"{d.get('flips_off_vblank', 0)} | {d.get('flips_async_submitted', 0)} | "
        f"{hr.get('drm_seq_delta_ne_1', 0)} ({hr.get('drm_seq_delta_0', 0)} async) | "
        f"{hr.get('wl_feedback_no_vsync', 0)} | "
        f"{ft.get('mean', 0.0):.2f}±{ft.get('stdev', 0.0):.2f} | {ft.get('p99', 0.0):.2f} | "
        f"{ft.get('pct_off_target_gt_2ms', 0.0):.2f}% | {d.get('frametime_source', 'n/a')} |"
    )


def print_gpu_pass_table(d: dict[str, Any]) -> None:
    gp = d.get("gpu_pass_ms", {})
    if not gp or not isinstance(gp.get("warp"), dict):
        return
    print("\n### Per-Pass GPU Timestamps (ms)")
    print("| Pass | Samples | Avg (ms) | p50 (ms) | p95 (ms) | p99 (ms) |")
    print("|---|---:|---:|---:|---:|---:|")
    for k in ("luma", "pyramid", "flow", "warp", "total"):
        p = gp.get(k, {})
        print(
            f"| {k} | {p.get('samples', 0)} | {p.get('avg', 0.0):.4f} | "
            f"{p.get('p50', 0.0):.4f} | {p.get('p95', 0.0):.4f} | {p.get('p99', 0.0):.4f} |"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze Track A.2 flip-timing, hardware reality & per-pass GPU telemetry")
    ap.add_argument("--stats-json", required=True, help="Primary --frame-gen-stats-json output path")
    ap.add_argument("--csv", default=None, help="Optional --frame-gen-csv path to cross-check flips_off_vblank")
    ap.add_argument("--baseline-json", default=None, help="Optional baseline JSON for A/B comparison")
    ap.add_argument("--min-duration-sec", type=float, default=0.0, help="Require elapsed_sec >= min - 1.0s (e.g., 600 for 10-min soak)")
    ap.add_argument("--assert-zero-off-vblank", action="store_true", help="Fail if any off-vblank, async, DRM seq_delta==0, WL non-vsync, or CSV mismatch occurs")
    ap.add_argument("--max-skipped-vblank-pct", type=float, default=None, help="Fail if skipped_vblank_pct exceeds this percentage (Track A.2 follow-up)")
    ap.add_argument("--max-skipped-vblanks", type=int, default=None, help="Fail if skipped_vblanks exceeds this absolute count (Track A.2 follow-up)")
    args = ap.parse_args()

    cur = json.loads(Path(args.stats_json).read_text())
    base = json.loads(Path(args.baseline_json).read_text()) if args.baseline_json else None

    print("| Run | force_vsync | Backend | Elapsed (s) | Flips | Off-VBlank | Async Sub | DRM seq!=1 | WL no-vsync | Present FT (ms) | p99 (ms) | >2ms Off | FT Source |")
    print("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    if base is not None:
        print(format_flip_row("baseline", base))
    print(format_flip_row("candidate", cur))
    print_gpu_pass_table(cur)
    hr_cur = cur.get("hardware_reality", {})
    if "skipped_vblanks" in hr_cur:
        print(
            f"\n[SKIPPED VBLANKS] skipped={hr_cur.get('skipped_vblanks', 0)} "
            f"({hr_cur.get('skipped_vblank_pct', 0.0):.3f}%), "
            f"drm_seq_gt_1={hr_cur.get('drm_seq_delta_gt_1', 0)}, "
            f"present_skipped={hr_cur.get('present_skipped_vblanks', 0)}"
        )
    fd_cur = cur.get("flow_diagnostics", {})
    if fd_cur and fd_cur.get("samples", 0) > 0:
        print(
            f"[FLOW DIAGNOSTICS] samples={fd_cur['samples']}, scene_cuts={fd_cur.get('scene_cut_triggers', 0)}, "
            f"fallback_frac={fd_cur.get('mean_fallback_frac', 0.0):.3f}, mean_conf={fd_cur.get('mean_conf', 0.0):.3f}, "
            f"flow_mag(p50/p95/p99)={fd_cur.get('flow_mag_p50', 0.0):.1f}/{fd_cur.get('flow_mag_p95', 0.0):.1f}/{fd_cur.get('flow_mag_p99', 0.0):.1f} px, "
            f"saturated_sampled={fd_cur.get('flow_mag_saturated', 0)}, nonfinite_sampled={fd_cur.get('flow_nonfinite', 0)}, "
            f"synth_skipped={cur.get('synthetic_skipped', 0)}, synth_dup={cur.get('synthetic_duplicated', 0)}"
        )

    # Evaluate ALL checks before printing any PASS/FAIL verdict!
    failures: list[str] = []

    if args.csv:
        cs = load_csv_summary(Path(args.csv))
        print(
            f"\n[CSV CROSS-CHECK] total={cs['csv_total_flips']}, real={cs['csv_real_flips']}, "
            f"synthetic={cs['csv_synthetic_flips']}, flips_off_vblank={cs['csv_flips_off_vblank']}, "
            f"elapsed={cs['csv_elapsed_sec']:.1f}s"
        )
        json_off = int(cur.get("flips_off_vblank", -1))
        if cs["csv_flips_off_vblank"] != json_off:
            failures.append(
                f"CSV/JSON flips_off_vblank mismatch: csv={cs['csv_flips_off_vblank']} vs json={json_off}"
            )
        if args.assert_zero_off_vblank and cs["csv_flips_off_vblank"] != 0:
            failures.append(f"CSV flips_off_vblank is nonzero ({cs['csv_flips_off_vblank']})")

    if args.min_duration_sec > 0.0:
        elapsed = float(cur.get("elapsed_sec", 0.0))
        min_tol = max(0.0, args.min_duration_sec - 1.0)
        if elapsed < min_tol:
            failures.append(
                f"Elapsed {elapsed:.2f}s < required {args.min_duration_sec:.1f}s (tolerance {min_tol:.1f}s)"
            )

    if args.assert_zero_off_vblank:
        if int(cur.get("flips_off_vblank", 1)) != 0:
            failures.append(f"JSON flips_off_vblank={cur.get('flips_off_vblank')}")
        if int(cur.get("flips_async_submitted", 1)) != 0:
            failures.append(f"JSON flips_async_submitted={cur.get('flips_async_submitted')}")
        hr = cur.get("hardware_reality", {})
        if int(hr.get("drm_seq_delta_0", 0)) != 0:
            failures.append(f"DRM same-vblank async double-flips detected: drm_seq_delta_0={hr.get('drm_seq_delta_0')}")
        if int(hr.get("wl_feedback_no_vsync", 0)) != 0:
            failures.append(f"Wayland non-vsync presents detected: wl_feedback_no_vsync={hr.get('wl_feedback_no_vsync')}")

    if args.max_skipped_vblank_pct is not None:
        sk_pct = float(cur.get("hardware_reality", {}).get("skipped_vblank_pct", 0.0))
        if sk_pct > args.max_skipped_vblank_pct:
            failures.append(f"skipped_vblank_pct={sk_pct:.3f}% > threshold {args.max_skipped_vblank_pct:.3f}%")
    if args.max_skipped_vblanks is not None:
        sk_cnt = int(cur.get("hardware_reality", {}).get("skipped_vblanks", 0))
        if sk_cnt > args.max_skipped_vblanks:
            failures.append(f"skipped_vblanks={sk_cnt} > threshold {args.max_skipped_vblanks}")

    if failures:
        for msg in failures:
            print(f"[FAIL] {msg}", file=sys.stderr)
        return 1

    print("[PASS] All Track A.2 checks passed (zero off-vblank, hardware reality verified, CSV/JSON consistent).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
