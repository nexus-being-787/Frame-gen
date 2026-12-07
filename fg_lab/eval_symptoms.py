#!/usr/bin/env python3
"""FG-Lab Quality Milestone (Step 1): Symptom Evaluation Harness & Per-Tag Report Generator.

Runs fg_headless_runner in sequence mode over every clip in a manifest.json (with optional
--params and pass-through --runner-args for Step 2 A/B flag comparisons), computes all Step 1
symptom metrics, and emits:
  - symptoms_report.json
  - symptoms_report.csv
  - symptoms_report.md (per-tag and overall table, zero hand-typed numbers)

Supports --compare <baseline_report.json> to emit A/B deltas and regression flags.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from symptom_metrics import evaluate_sequence_symptoms


SUMMARY_COLS = [
    "sharpness_ratio",
    "grain_ratio",
    "ghost_energy",
    "halo_error",
    "pulse_sharpness_rel",
    "pulse_noise_rel",
    "pulse_brightness_luma",
    "nyquist_sharpness_power",
    "hud_mae",
    "hud_jitter_p95",
    "psnr_db",
    "ssim",
    "turn_judder_px",
    "turn_step_alternation",
    "scene_cut_rate",
    "fallback_frac",
    "mean_conf",
    "flow_mag_p95",
    "gpu_total_ms_measured",
    "added_latency_low_lat_ms_estimate",
]


def _fmt(val: Any, nd: int = 3) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "n/a"
    return f"{float(val):.{nd}f}"


def _mean_dict(rows: list[dict[str, Any]], keys: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in keys:
        vals = [
            float(r[k])
            for r in rows
            if k in r and r[k] is not None and not math.isnan(float(r[k]))
        ]
        out[k] = float(np.mean(vals)) if vals else float("nan")
    return out


def _run_method_on_clip(
    method: str,
    runner: str,
    real_paths: list[Path],
    real_imgs: list[np.ndarray],
    params_path: str | None,
    runner_args: list[str],
    work_dir: Path,
) -> tuple[list[np.ndarray], list[np.ndarray | None], float, str, dict[str, float]]:
    n_pairs = len(real_paths) - 1
    if method == "duplicate":
        return [real_imgs[i + 1].copy() for i in range(n_pairs)], [None] * n_pairs, 0.0, "CPU-baseline", {}
    if method == "blend":
        gens = [
            np.clip(
                0.5 * real_imgs[i].astype(np.float32) + 0.5 * real_imgs[i + 1].astype(np.float32),
                0,
                255,
            ).astype(np.uint8)
            for i in range(n_pairs)
        ]
        return gens, [None] * n_pairs, 0.0, "CPU-baseline", {}

    out_dir = work_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    dump_prefix = work_dir / "dump"
    cmd = [
        runner,
        "--frames",
        *[str(p) for p in real_paths],
        "--out-dir",
        str(out_dir),
        "--dump-intermediates",
        str(dump_prefix),
        "--warmup",
        "1",
    ]
    if params_path:
        cmd += ["--frame-gen-params", params_path]
    cmd += runner_args

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Runner failed ({res.returncode}): {' '.join(cmd)}\n{res.stderr}")

    gens: list[np.ndarray] = []
    occls: list[np.ndarray | None] = []
    gpu_ms_list: list[float] = []
    flow_stat_rows: list[dict[str, Any]] = []
    device_name = "unknown"

    for idx in range(n_pairs):
        gp = out_dir / f"out_{idx:04d}.png"
        jp = out_dir / f"out_{idx:04d}.json"
        np_p = work_dir / f"dump_{idx:04d}_flow_conf_occl.npy"
        if not np_p.exists() and n_pairs == 1:
            np_p = work_dir / "dump_flow_conf_occl.npy"
        im = cv2.imread(str(gp), cv2.IMREAD_UNCHANGED)
        if im is None:
            raise RuntimeError(f"Missing runner output PNG: {gp}")
        gens.append(im[:, :, :3])
        occls.append(np.load(str(np_p)) if np_p.exists() else None)
        if jp.exists():
            meta = json.loads(jp.read_text())
            device_name = meta.get("device", device_name)
            gpu_ms_list.append(float(meta.get("pass_ms", {}).get("total", 0.0)))
            if "flow_stats" in meta:
                flow_stat_rows.append(meta["flow_stats"])

    gpu_avg = float(np.mean(gpu_ms_list)) if gpu_ms_list else 0.0
    fdiag: dict[str, float] = {}
    if flow_stat_rows:
        fdiag = {
            "scene_cut_rate": float(np.mean([1.0 if r.get("scene_cut") else 0.0 for r in flow_stat_rows])),
            "fallback_frac": float(np.mean([float(r.get("fallback_frac", 0.0)) for r in flow_stat_rows])),
            "mean_conf": float(np.mean([float(r.get("mean_conf", 0.0)) for r in flow_stat_rows])),
            "flow_mag_p95": float(np.mean([float(r.get("flow_mag_p95", 0.0)) for r in flow_stat_rows])),
        }
    return gens, occls, gpu_avg, device_name, fdiag


def evaluate_manifest(
    manifest_path: Path,
    runner: str,
    methods: list[str],
    params_path: str | None,
    runner_args: list[str],
    label: str,
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text())
    base_dir = manifest_path.parent
    report: dict[str, Any] = {
        "label": label,
        "manifest": str(manifest_path),
        "params": params_path,
        "runner_args": runner_args,
        "methods": {},
    }

    with tempfile.TemporaryDirectory(prefix="fg_sym_") as td:
        troot = Path(td)
        for method in methods:
            clip_rows: list[dict[str, Any]] = []
            tag_buckets: dict[str, list[dict[str, Any]]] = {}
            device_name = "unknown"

            for clip in manifest["clips"]:
                cid = clip["clip_id"]
                fdir = base_dir / clip["frames_dir"]
                all_paths = [fdir / fn for fn in clip["frames"]]
                # Even indices = 30 fps real frames; odd indices = 60 fps ground-truth midpoints
                real_paths = all_paths[0::2]
                gt_paths = all_paths[1::2]
                if len(gt_paths) != len(real_paths) - 1:
                    gt_paths = []

                real_imgs = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in real_paths]
                gt_imgs = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in gt_paths] if gt_paths else None
                if any(im is None for im in real_imgs):
                    raise RuntimeError(f"Failed to read input frames for clip {cid}")

                gens, occls, gpu_ms, dev, fdiag = _run_method_on_clip(
                    method,
                    runner,
                    real_paths,
                    real_imgs,
                    params_path,
                    runner_args,
                    troot / f"{method}_{cid}",
                )
                device_name = dev

                res = evaluate_sequence_symptoms(
                    real_frames=real_imgs,
                    gen_frames=gens,
                    gt_frames=gt_imgs,
                    flow_occl_arrays=occls,
                    hud_rects=clip.get("hud_rects", []),
                    base_fps=float(clip.get("base_fps", 30.0)),
                    gpu_total_ms=gpu_ms,
                )
                row = {
                    "clip_id": cid,
                    "tags": clip.get("tags", []),
                    "device": dev,
                    **res["summary"],
                    **fdiag,
                }
                clip_rows.append(row)
                for tag in clip.get("tags", ["untagged"]):
                    tag_buckets.setdefault(tag, []).append(row)

            per_tag = {tag: _mean_dict(rows, SUMMARY_COLS) for tag, rows in sorted(tag_buckets.items())}
            overall = _mean_dict(clip_rows, SUMMARY_COLS)
            report["methods"][method] = {
                "device": device_name,
                "overall": overall,
                "per_tag": per_tag,
                "clips": clip_rows,
            }

    return report


def write_outputs(report: dict[str, Any], out_dir: Path, compare_path: Path | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "symptoms_report.json"
    csv_path = out_dir / "symptoms_report.csv"
    md_path = out_dir / "symptoms_report.md"

    json_path.write_text(json.dumps(report, indent=2) + "\n")

    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "scope", "tag_or_clip", *SUMMARY_COLS])
        for method, mdata in report["methods"].items():
            for tag, vals in mdata["per_tag"].items():
                writer.writerow([method, "tag", tag, *[vals.get(c, "") for c in SUMMARY_COLS]])
            writer.writerow([method, "overall", "ALL", *[mdata["overall"].get(c, "") for c in SUMMARY_COLS]])

    lines: list[str] = [
        f"# FG-Lab Quality Symptom Report (`{report['label']}`)",
        "",
        f"- **Manifest:** `{report['manifest']}`",
        f"- **Params:** `{report['params'] or 'built-in defaults'}`",
        f"- **Runner args:** `{' '.join(report['runner_args']) or '(none)'}`",
        "- **Latency note:** `Est. Lat (ms)` is an analytical 30->60 hold-back **ESTIMATE** (`0.5 * T_real + measured_gpu_ms`).",
        "",
    ]

    for method, mdata in report["methods"].items():
        lines.append(f"## Method: `{method}` (Device: `{mdata['device']}`)")
        lines.append("")
        lines.append(
            "| Tag | Sharp Ratio | Grain Ratio | Ghost Err | Halo Err | Turn Judder (px) | Step Alt | Fallback | Mean Conf | Flow p95 | HUD MAE | PSNR (dB) | GPU ms |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for tag, v in list(mdata["per_tag"].items()) + [("OVERALL", mdata["overall"])]:
            lines.append(
                f"| {tag} | {_fmt(v['sharpness_ratio'])} | {_fmt(v['grain_ratio'])} | {_fmt(v['ghost_energy'], 2)} | "
                f"{_fmt(v['halo_error'], 2)} | {_fmt(v['turn_judder_px'], 2)} | {_fmt(v['turn_step_alternation'])} | "
                f"{_fmt(v['fallback_frac'])} | {_fmt(v['mean_conf'])} | {_fmt(v['flow_mag_p95'], 1)} | "
                f"{_fmt(v['hud_mae'], 2)} | {_fmt(v['psnr_db'], 2)} | {_fmt(v['gpu_total_ms_measured'], 3)} |"
            )
        lines.append("")

    if compare_path and compare_path.exists():
        base = json.loads(compare_path.read_text())
        if "framegen" in base.get("methods", {}) and "framegen" in report.get("methods", {}):
            bm = base["methods"]["framegen"]["per_tag"]
            cm = report["methods"]["framegen"]["per_tag"]
            lines.append(f"## A/B Delta vs `{base.get('label', compare_path.name)}` (`framegen`)")
            lines.append("")
            lines.append("| Tag | dSharpErr | dGrainErr | dGhost | dHalo | dPulseSharp | dHudMAE | dPSNR (dB) | dGPU (ms) |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for tag in sorted(set(bm.keys()) & set(cm.keys())):
                bv, cv_ = bm[tag], cm[tag]
                # Distance from ideal 1.0 (negative delta = improvement)
                d_sh = abs(cv_["sharpness_ratio"] - 1.0) - abs(bv["sharpness_ratio"] - 1.0)
                d_gr = abs(cv_["grain_ratio"] - 1.0) - abs(bv["grain_ratio"] - 1.0)
                d_gh = cv_["ghost_energy"] - bv["ghost_energy"]
                d_ha = cv_["halo_error"] - bv["halo_error"]
                d_ps = cv_["pulse_sharpness_rel"] - bv["pulse_sharpness_rel"]
                d_hd = (
                    float("nan")
                    if (math.isnan(cv_["hud_mae"]) or math.isnan(bv["hud_mae"]))
                    else cv_["hud_mae"] - bv["hud_mae"]
                )
                d_pn = cv_["psnr_db"] - bv["psnr_db"]
                d_ms = cv_["gpu_total_ms_measured"] - bv["gpu_total_ms_measured"]
                lines.append(
                    f"| {tag} | {d_sh:+.3f} | {d_gr:+.3f} | {d_gh:+.2f} | {d_ha:+.2f} | {d_ps:+.3f} | "
                    f"{_fmt(d_hd, 2)} | {d_pn:+.2f} | {d_ms:+.3f} |"
                )
            lines.append("")

    md_path.write_text("\n".join(lines) + "\n")
    print(f"[OK] Wrote {json_path}, {csv_path}, and {md_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description="FG-Lab Quality Milestone Step 1 symptom evaluation harness")
    ap.add_argument("--manifest", default="fg_lab/quality_smoke/manifest.json")
    ap.add_argument("--runner", default="build-alderlake/src/fg_headless_runner")
    ap.add_argument("--params", default=None, help="Optional fg_params.json path")
    ap.add_argument("--runner-args", default="", help="Extra flags passed verbatim to fg_headless_runner (for Step 2 A/B)")
    ap.add_argument("--methods", default="framegen,duplicate,blend", help="Comma-separated: framegen,duplicate,blend")
    ap.add_argument("--out-dir", default="fg_lab/quality_reports/baseline")
    ap.add_argument("--label", default="baseline")
    ap.add_argument("--compare", default=None, help="Optional baseline symptoms_report.json for A/B delta table")
    args = ap.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    extra = shlex.split(args.runner_args) if args.runner_args else []
    rep = evaluate_manifest(Path(args.manifest), args.runner, methods, args.params, extra, args.label)
    write_outputs(rep, Path(args.out_dir), Path(args.compare) if args.compare else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
