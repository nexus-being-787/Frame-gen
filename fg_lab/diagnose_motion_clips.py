#!/usr/bin/env python3
"""FG-Lab Motion-Artifact Milestone — Step B: Real-Clip Dark-Scene Diagnosis.

Runs fg_headless_runner (--dump-intermediates) on captured real-game clips
(PNG directories, MP4/MKV videos, or eval_symptoms manifest.json) and reports:
  - mean_luma (quantifies dark scenes)
  - fallback_frac (fraction of pixels with conf < 0.25)
  - mean_conf
  - flow_mag_p50 / p95 / p99 (px)
  - sym_resid_mean / p95 (symmetric photometric residual in [0, 1] Rec.709 luma)
  - confident_wrong_frac (conf >= 0.60 AND sym_resid >= 0.08)
  - confident_wrong_severity (mean of conf * sym_resid on confident-wrong pixels)
  - mean_conf_x_resid (global mean of conf * sym_resid)

Usage:
  python3 fg_lab/diagnose_motion_clips.py --clips-dir /path/to/dark_clips \
    --runner build-alderlake/src/fg_headless_runner \
    --params fg_lab/fg_params.json \
    --out-dir /tmp/motion_diag_out

  python3 fg_lab/diagnose_motion_clips.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np


def rec709_luma_bgr(bgr: np.ndarray) -> np.ndarray:
    f = bgr.astype(np.float32) / 255.0
    return 0.0722 * f[..., 0] + 0.7152 * f[..., 1] + 0.2126 * f[..., 2]


def compute_confident_wrong_metrics(
    prev_bgr: np.ndarray,
    curr_bgr: np.ndarray,
    flow_rgba: np.ndarray,
    alpha: float = 0.5,
    conf_thresh: float = 0.60,
    resid_thresh: float = 0.08,
    fallback_conf_thresh: float = 0.25,
) -> dict[str, float]:
    """Compute fallback_frac, mean_conf, flow p50/p95/p99, symmetric photometric
    residual, and the confident-wrong measure on a (prev, curr, flow) tuple."""
    h, w = prev_bgr.shape[:2]
    flow_f32 = flow_rgba.astype(np.float32)
    if flow_f32.shape[0] != h or flow_f32.shape[1] != w:
        flow_full = cv2.resize(flow_f32, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        flow_full = flow_f32

    fx = np.nan_to_num(flow_full[..., 0], nan=0.0, posinf=0.0, neginf=0.0)
    fy = np.nan_to_num(flow_full[..., 1], nan=0.0, posinf=0.0, neginf=0.0)
    conf = np.clip(np.nan_to_num(flow_full[..., 2], nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    map_prev_x = np.clip(xx - alpha * fx, 0.0, w - 1.0)
    map_prev_y = np.clip(yy - alpha * fy, 0.0, h - 1.0)
    map_curr_x = np.clip(xx + (1.0 - alpha) * fx, 0.0, w - 1.0)
    map_curr_y = np.clip(yy + (1.0 - alpha) * fy, 0.0, h - 1.0)

    prev_l = rec709_luma_bgr(prev_bgr)
    curr_l = rec709_luma_bgr(curr_bgr)
    warped_prev_l = cv2.remap(prev_l, map_prev_x, map_prev_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    warped_curr_l = cv2.remap(curr_l, map_curr_x, map_curr_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    sym_resid = np.abs(warped_prev_l - warped_curr_l)
    mag = np.hypot(fx, fy)

    cw_mask = (conf >= conf_thresh) & (sym_resid >= resid_thresh)
    cw_frac = float(np.mean(cw_mask))
    cw_prod = conf * sym_resid
    cw_severity = float(np.mean(cw_prod[cw_mask])) if np.any(cw_mask) else 0.0

    return {
        "mean_luma": float(0.5 * (np.mean(prev_l) + np.mean(curr_l))),
        "fallback_frac": float(np.mean(conf < fallback_conf_thresh)),
        "mean_conf": float(np.mean(conf)),
        "flow_mag_p50": float(np.percentile(mag, 50)),
        "flow_mag_p95": float(np.percentile(mag, 95)),
        "flow_mag_p99": float(np.percentile(mag, 99)),
        "sym_resid_mean": float(np.mean(sym_resid)),
        "sym_resid_p95": float(np.percentile(sym_resid, 95)),
        "confident_wrong_frac": cw_frac,
        "confident_wrong_severity": cw_severity,
        "mean_conf_x_resid": float(np.mean(cw_prod)),
    }


def build_dark_smoke_clip(out_dir: Path, n_frames: int = 8, w: int = 640, h: int = 360) -> list[Path]:
    """Generate a synthetic dark-scene camera-pan clip (mean luma ~0.08, high sensor noise,
    moving dim geometry + bright specular points) for dark-scene diagnostic testing."""
    out_dir.mkdir(parents=True, exist_ok=True)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    rng = np.random.default_rng(777)
    paths: list[Path] = []
    for fi in range(n_frames):
        pan_x = fi * 24.0
        xs = (x - pan_x) % w
        # Dark ambient world (~12-28 / 255) with low-contrast pillars & high dark noise
        base = np.zeros((h, w, 3), dtype=np.float32)
        pillars = 14.0 + 10.0 * np.sin(xs * 0.045) + 6.0 * np.cos(y * 0.06)
        base[..., 0] = pillars * 1.15
        base[..., 1] = pillars * 0.95
        base[..., 2] = pillars * 0.85
        # Dim architectural vertical bars + a few bright point lights (challenging in dark turns)
        for bx in (80, 240, 420, 560):
            cx = int((bx + pan_x) % w)
            x0, x1 = max(0, cx - 12), min(w, cx + 12)
            base[60:300, x0:x1, :] += np.array([18.0, 22.0, 26.0], dtype=np.float32)
        base += rng.normal(0.0, 4.2, size=(h, w, 3))
        img = np.clip(np.round(base), 0, 255).astype(np.uint8)
        for lx, ly in ((150, 120), (380, 150), (520, 110)):
            cx = int((lx + pan_x) % w)
            cv2.circle(img, (cx, ly), 6, (210, 230, 255), -1)
        p = out_dir / f"frame_{fi:04d}.png"
        cv2.imwrite(str(p), img)
        paths.append(p)
    return paths


def extract_video_frames(video_path: Path, dst_dir: Path, max_frames: int) -> list[Path]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video clip: {video_path}")
    paths: list[Path] = []
    idx = 0
    while idx < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        p = dst_dir / f"frame_{idx:04d}.png"
        cv2.imwrite(str(p), frame)
        paths.append(p)
        idx += 1
    cap.release()
    return paths


def discover_clips(clips_dir: Path, max_frames: int, tmp_root: Path) -> list[tuple[str, list[Path]]]:
    clips: list[tuple[str, list[Path]]] = []
    pngs = sorted(clips_dir.glob("*.png"))
    if len(pngs) >= 2:
        clips.append((clips_dir.name, pngs[:max_frames]))
        return clips

    for item in sorted(clips_dir.iterdir()):
        if item.is_dir():
            sub_pngs = sorted(item.glob("*.png"))
            if len(sub_pngs) >= 2:
                clips.append((item.name, sub_pngs[:max_frames]))
        elif item.suffix.lower() in (".mkv", ".mp4", ".webm", ".avi"):
            frames = extract_video_frames(item, tmp_root / item.stem, max_frames)
            if len(frames) >= 2:
                clips.append((item.stem, frames))
    return clips


def run_clip_diagnosis(
    clip_name: str,
    frames: list[Path],
    runner: str,
    params_path: str | None,
    alpha: float,
    flow_div: int,
    conf_thresh: float,
    resid_thresh: float,
    work_dir: Path,
) -> dict:
    out_dir = work_dir / f"out_{clip_name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    dump_prefix = work_dir / f"dump_{clip_name}" / "p"
    dump_prefix.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        runner,
        "--frames", *[str(p) for p in frames],
        "--out-dir", str(out_dir),
        "--dump-intermediates", str(dump_prefix),
        "--alpha", str(alpha),
        "--flow-div", str(flow_div),
        "--warmup", "0",
    ]
    if params_path:
        cmd.extend(["--frame-gen-params", params_path])

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Runner failed on clip '{clip_name}': {res.stderr.strip()}")

    runner_lines = [json.loads(ln) for ln in res.stdout.splitlines() if ln.strip().startswith("{")]
    pair_metrics: list[dict] = []

    for pair_idx in range(len(frames) - 1):
        npy_path = (
            Path(f"{dump_prefix}_{pair_idx:04d}_flow_conf_occl.npy")
            if len(frames) > 2
            else Path(f"{dump_prefix}_flow_conf_occl.npy")
        )
        if not npy_path.exists():
            raise FileNotFoundError(f"Missing dumped flow intermediate: {npy_path}")
        prev_bgr = cv2.imread(str(frames[pair_idx]), cv2.IMREAD_COLOR)
        curr_bgr = cv2.imread(str(frames[pair_idx + 1]), cv2.IMREAD_COLOR)
        flow_rgba = np.load(str(npy_path))
        m = compute_confident_wrong_metrics(
            prev_bgr, curr_bgr, flow_rgba,
            alpha=alpha, conf_thresh=conf_thresh, resid_thresh=resid_thresh,
        )
        if pair_idx < len(runner_lines):
            fs = runner_lines[pair_idx].get("flow_stats", {})
            m["shader_scene_cut"] = 1.0 if fs.get("scene_cut") else 0.0
            m["shader_fallback_frac"] = float(fs.get("fallback_frac", m["fallback_frac"]))
            m["shader_mean_conf"] = float(fs.get("mean_conf", m["mean_conf"]))
            m["shader_flow_p95"] = float(fs.get("flow_mag_p95", m["flow_mag_p95"]))
            m["shader_flow_p99"] = float(fs.get("flow_mag_p99", m["flow_mag_p99"]))
        m["pair_idx"] = pair_idx
        pair_metrics.append(m)

    keys = [
        "mean_luma", "fallback_frac", "mean_conf",
        "flow_mag_p50", "flow_mag_p95", "flow_mag_p99",
        "sym_resid_mean", "sym_resid_p95",
        "confident_wrong_frac", "confident_wrong_severity", "mean_conf_x_resid",
        "shader_scene_cut",
    ]
    summary = {"clip": clip_name, "num_frames": len(frames), "num_pairs": len(pair_metrics)}
    for k in keys:
        vals = [pm[k] for pm in pair_metrics if k in pm]
        summary[k] = float(np.mean(vals)) if vals else 0.0
    summary["pairs"] = pair_metrics
    return summary


def write_reports(summaries: list[dict], out_dir: Path, conf_thresh: float, resid_thresh: float) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "motion_diag_report.json").write_text(json.dumps({
        "conf_thresh": conf_thresh,
        "resid_thresh": resid_thresh,
        "clips": summaries,
    }, indent=2))

    cols = [
        "clip", "num_pairs", "mean_luma", "fallback_frac", "mean_conf",
        "flow_mag_p50", "flow_mag_p95", "flow_mag_p99",
        "sym_resid_mean", "sym_resid_p95",
        "confident_wrong_frac", "confident_wrong_severity", "mean_conf_x_resid", "shader_scene_cut",
    ]
    with (out_dir / "motion_diag_report.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for s in summaries:
            w.writerow({c: s.get(c, "") for c in cols})

    lines = [
        "# Motion-Artifact Dark-Scene Diagnostic Report",
        "",
        f"- **Confident-Wrong Definition:** `conf >= {conf_thresh:.2f}` AND `sym_resid >= {resid_thresh:.3f}` (Rec.709 `[0,1]` luma)",
        "",
        "| Clip | Pairs | Mean Luma | Fallback Frac | Mean Conf | Flow p95 | Flow p99 | Sym Resid | Conf-Wrong Frac | Conf-Wrong Sev | Scene-Cut Frac |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        lines.append(
            f"| `{s['clip']}` | {s['num_pairs']} | {s['mean_luma']:.3f} | "
            f"{s['fallback_frac']:.4f} | {s['mean_conf']:.4f} | "
            f"{s['flow_mag_p95']:.2f} | {s['flow_mag_p99']:.2f} | "
            f"{s['sym_resid_mean']:.4f} | {s['confident_wrong_frac']:.4f} | "
            f"{s['confident_wrong_severity']:.4f} | {s.get('shader_scene_cut', 0.0):.3f} |"
        )
    (out_dir / "motion_diag_report.md").write_text("\n".join(lines) + "\n")


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="fg_diag_self_") as td:
        tdir = Path(td)
        # 1. Dark smoke clip generator check
        frames = build_dark_smoke_clip(tdir / "dark_smoke", n_frames=4, w=160, h=96)
        im0 = cv2.imread(str(frames[0]), cv2.IMREAD_COLOR)
        im1 = cv2.imread(str(frames[1]), cv2.IMREAD_COLOR)
        l0 = float(np.mean(rec709_luma_bgr(im0)))
        if not (0.02 < l0 < 0.20):
            print(f"FAIL: dark smoke clip luma out of expected dark range: {l0:.4f}", file=sys.stderr)
            return 1

        # 2. Construct a clean translated dark textured pair (shift +12 px in X)
        h, w = 96, 160
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        p_img = np.zeros((h, w, 3), dtype=np.uint8)
        c_img = np.zeros((h, w, 3), dtype=np.uint8)
        for ch, scale in enumerate((45.0, 55.0, 65.0)):
            p_img[..., ch] = np.clip(25.0 + scale * (0.5 + 0.5 * np.sin(xx * 0.25) * np.cos(yy * 0.2)), 0, 255).astype(np.uint8)
            c_img[..., ch] = np.clip(25.0 + scale * (0.5 + 0.5 * np.sin((xx - 12.0) * 0.25) * np.cos(yy * 0.2)), 0, 255).astype(np.uint8)

        # Case A: True flow (+12, 0), high conf (0.95) -> confident_wrong_frac should be ~0
        flow_true = np.zeros((h // 4, w // 4, 4), dtype=np.float16)
        flow_true[..., 0] = 12.0
        flow_true[..., 2] = 0.95
        m_true = compute_confident_wrong_metrics(p_img, c_img, flow_true)

        # Case B: Wrong flow (0, 0), high conf (0.95) -> confident-wrong MUST spike
        flow_cw = np.zeros((h // 4, w // 4, 4), dtype=np.float16)
        flow_cw[..., 2] = 0.95
        m_cw = compute_confident_wrong_metrics(p_img, c_img, flow_cw)

        # Case C: Wrong flow (0, 0), low conf (0.10) -> fallback_frac == 1.0, confident_wrong_frac == 0.0
        flow_fb = np.zeros((h // 4, w // 4, 4), dtype=np.float16)
        flow_fb[..., 2] = 0.10
        m_fb = compute_confident_wrong_metrics(p_img, c_img, flow_fb)

        if m_true["confident_wrong_frac"] > 0.05:
            print(f"FAIL: true flow flagged as confident-wrong: {m_true}", file=sys.stderr)
            return 1
        if m_cw["confident_wrong_frac"] < 0.20 or m_cw["confident_wrong_severity"] <= 0.05:
            print(f"FAIL: confident-wrong flow not caught: {m_cw}", file=sys.stderr)
            return 1
        if m_fb["confident_wrong_frac"] != 0.0 or m_fb["fallback_frac"] < 0.99:
            print(f"FAIL: low-conf fallback not classified properly: {m_fb}", file=sys.stderr)
            return 1

        write_reports([{"clip": "unit_cw", "num_pairs": 1, **m_cw}], tdir / "rep", 0.60, 0.08)
        if not (tdir / "rep" / "motion_diag_report.md").exists():
            print("FAIL: report markdown not written", file=sys.stderr)
            return 1

    print(
        f"[PASS] diagnose_motion_clips.py self-test OK "
        f"(dark_luma={l0:.3f}, true_cw={m_true['confident_wrong_frac']:.4f}, "
        f"wrong_hi_conf_cw={m_cw['confident_wrong_frac']:.4f}/sev={m_cw['confident_wrong_severity']:.4f}, "
        f"wrong_lo_conf_fb={m_fb['fallback_frac']:.2f})"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Diagnose dark-scene camera-motion clips & confident-wrong flow")
    ap.add_argument("--clips-dir", default="", help="Directory of PNG frames, clip subdirs, or .mp4/.mkv videos")
    ap.add_argument("--build-dark-smoke", default="", help="Generate a dark-scene camera-pan smoke clip into this dir and exit")
    ap.add_argument("--runner", default="build-alderlake/src/fg_headless_runner")
    ap.add_argument("--params", default="fg_lab/fg_params.json")
    ap.add_argument("--out-dir", default="fg_lab/motion_diag_out")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--flow-div", type=int, default=4)
    ap.add_argument("--max-frames", type=int, default=60, help="Max frames per clip to analyze (default: 60)")
    ap.add_argument("--conf-thresh", type=float, default=0.60, help="High-confidence threshold for confident-wrong")
    ap.add_argument("--resid-thresh", type=float, default=0.08, help="High symmetric residual threshold (Rec.709 [0,1])")
    ap.add_argument("--self-test", action="store_true", help="Run CPU-only unit test without Vulkan")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    if args.build_dark_smoke:
        paths = build_dark_smoke_clip(Path(args.build_dark_smoke))
        print(f"[OK] Built dark-scene camera-pan smoke clip ({len(paths)} frames) in {args.build_dark_smoke}")
        return 0

    if not args.clips_dir:
        print("FAIL: --clips-dir is required (or pass --self-test / --build-dark-smoke)", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="fg_motion_diag_") as td:
        tdir = Path(td)
        clips = discover_clips(Path(args.clips_dir), args.max_frames, tdir / "extracted")
        if not clips:
            print(f"FAIL: No PNG sequences or video clips found in {args.clips_dir}", file=sys.stderr)
            return 2

        summaries = []
        for name, frames in clips:
            s = run_clip_diagnosis(
                name, frames, args.runner, args.params if Path(args.params).exists() else None,
                args.alpha, args.flow_div, args.conf_thresh, args.resid_thresh, tdir / "work",
            )
            summaries.append(s)
            print(
                f"[DIAG] {name}: pairs={s['num_pairs']} luma={s['mean_luma']:.3f} "
                f"fb={s['fallback_frac']:.4f} conf={s['mean_conf']:.4f} "
                f"p95={s['flow_mag_p95']:.2f} p99={s['flow_mag_p99']:.2f} "
                f"sym_resid={s['sym_resid_mean']:.4f} cw_frac={s['confident_wrong_frac']:.4f} "
                f"cw_sev={s['confident_wrong_severity']:.4f}"
            )

        out_dir = Path(args.out_dir)
        write_reports(summaries, out_dir, args.conf_thresh, args.resid_thresh)
        print(f"[OK] Wrote diagnostic reports to {out_dir}/motion_diag_report.{{json,csv,md}}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
