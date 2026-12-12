#!/usr/bin/env python3
"""FG-Lab Phase B Pre-Fixes + Patch-ups Verification Suite:
1. --frame-gen-print-config: verifies all 40 fields + per-field provenance (default / preset / file / CLI).
2. Partial JSON + --frame-gen-preset quality: verifies omitted keys preserve preset values (sharpness == 0.40, source == "preset").
3. --debug-param-echo: GPU shader echoes all 40 u_p floats bit-exactly (IEEE-754) into pixels (0..39, 0); asserts exact equality with JSON (both default and 40-field custom JSON).
4. Strict JSON rejection asserting SPECIFIC stderr messages (unknown, duplicate, NaN, lo>=hi, out-of-bounds).
5. Built-in defaults vs fg_params.json parity (0 diff) + Phase A golden check (<= 1 LSB).
6. Precedence check (defaults < params file < explicit CLI flags).
7. 40-field perturbation sweep + 5 directional monotonicity tests.
8. --rebaseline executes ONLY after the entire suite passes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

PARAM_ORDER = [
    "census_eps_min", "census_eps_max", "census_noise_gain", "pyramid_census_eps",
    "census_cost_weight", "luma_cost_weight", "zero_flow_prior", "temporal_flow_prior",
    "neighbor_smooth_weight", "dis_grad_reg", "lk_clamp", "temporal_gate",
    "temporal_blend", "occl_err_lo", "occl_err_hi", "occl_div_weight",
    "div_lo", "div_hi", "conf_err_lo", "conf_err_hi",
    "scene_cut_thresh", "flow_scale", "sharpness", "ycocg_gamma",
    "photo_conf_lo", "photo_conf_hi", "occl_blend_weight", "occl_safe_occl_thresh",
    "occl_safe_err_thresh", "fallback_warp_err", "particle_static_lo", "particle_static_hi",
    "particle_warp_lo", "particle_warp_hi", "particle_weight", "best4_early_out_sq",
    "hud_static_lo", "hud_static_hi", "hud_edge_lo", "hud_edge_hi",
    "ui_protect_strength",
]


def make_rich_sequence(out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = 640, 360
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    rng = np.random.default_rng(1234)
    paths = []

    # Static textured lower-right panel (disjoint from the moving box, red bar,
    # white circle at (480,180), and HUD) so optical flow locks to ~0 with high
    # confidence across fi=0,1,2. On fi==2 a sudden chromatic particle-pop blob
    # appears inside it whose staticDelta sweeps [0.22, 0.41] (inside the
    # particle_static_lo..hi transition) while Rec.709 warpErr stays in
    # [0.084, 0.098] (above particle_warp_lo=0.08, below fallback_warp_err=0.10
    # and photo_conf_hi=0.11) so particle_static_lo/hi have a real effect.
    px0, py0, px1, py1 = 456, 232, 628, 352
    sub_y, sub_x = np.mgrid[py0:py1, px0:px1].astype(np.float32)
    tex = 5.0 * np.sin(sub_x * 0.45) * np.cos(sub_y * 0.45)
    static_panel_bgr = np.zeros((py1 - py0, px1 - px0, 3), dtype=np.float32)
    static_panel_bgr[..., 0] = 198.0 + tex  # B
    static_panel_bgr[..., 1] = 82.0 + tex   # G
    static_panel_bgr[..., 2] = 52.0 + tex   # R
    static_panel_u8 = np.clip(np.round(static_panel_bgr), 0, 255).astype(np.uint8)

    for fi in range(3):
        shift = fi * 10
        img = np.zeros((h, w, 3), dtype=np.float32)
        xs = (x - shift) % w
        img[..., 0] = 45 + 35 * np.sin(xs * 0.06) + 25 * np.cos(y * 0.05)
        img[..., 1] = 65 + 40 * np.cos(xs * 0.04 + y * 0.03)
        img[..., 2] = 85 + 30 * np.sin((xs + y) * 0.05)
        img += rng.normal(0.0, 4.5, size=(h, w, 3))
        out = np.clip(img, 0, 255).astype(np.uint8)
        bx = 120 + fi * 28
        cv2.rectangle(out, (bx, 95), (bx + 95, 225), (30, 225, 245), -1)
        cv2.rectangle(out, (295, 65), (345, 295), (210, 55, 75), -1)
        if fi == 2:
            cv2.circle(out, (480, 180), 28, (250, 245, 210), -1)
        out[py0:py1, px0:px1] = static_panel_u8
        if fi == 2:
            bx0, by0, bx1, by1 = 472, 246, 612, 338
            gy, gx = np.mgrid[0:(by1 - by0), 0:(bx1 - bx0)].astype(np.float32)
            u = gx / max(1, (bx1 - bx0 - 1))
            v = gy / max(1, (by1 - by0 - 1))
            dB = -(0.18 + 0.19 * u)
            dL = 0.045 + 0.053 * v
            dG = (dL - 0.0722 * dB) / 0.7152
            patch = static_panel_bgr[by0 - py0:by1 - py0, bx0 - px0:bx1 - px0].copy()
            patch[..., 0] = np.clip(patch[..., 0] + dB * 255.0, 0, 255)
            patch[..., 1] = np.clip(patch[..., 1] + dG * 255.0, 0, 255)
            out[by0:by1, bx0:bx1] = np.round(patch).astype(np.uint8)
        cv2.rectangle(out, (16, 16), (135, 50), (12, 12, 12), -1)
        cv2.putText(out, "HUD 60", (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (245, 245, 245), 2)
        p = out_dir / f"rich_{fi}.png"
        cv2.imwrite(str(p), out)
        paths.append(p)
    return paths


def verify_particle_pop_scene() -> int:
    """CPU analytical self-check confirming the particle-pop patch exercises
    particle_static_lo and particle_static_hi inside cs_framegen.comp's active window."""
    def luma_rgb(rgb: np.ndarray) -> np.ndarray:
        return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]

    def smoothstep(e0: float, e1: float, val: np.ndarray) -> np.ndarray:
        t = np.clip((val - e0) / (e1 - e0), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    with tempfile.TemporaryDirectory(prefix="fg_particle_check_") as td:
        paths = make_rich_sequence(Path(td))
        im0 = cv2.imread(str(paths[0]), cv2.IMREAD_COLOR)
        im1 = cv2.imread(str(paths[1]), cv2.IMREAD_COLOR)
        im2 = cv2.imread(str(paths[2]), cv2.IMREAD_COLOR)

        # Panel must be 100% static between fi=0 and fi=1
        if not np.array_equal(im0[232:352, 456:628], im1[232:352, 456:628]):
            print("FAIL: particle-pop background panel is not static between frame 0 and frame 1", file=sys.stderr)
            return 1

        prev_rgb = im1[246:338, 472:612, ::-1].astype(np.float32) / 255.0
        curr_rgb = im2[246:338, 472:612, ::-1].astype(np.float32) / 255.0
        static_delta = np.linalg.norm(curr_rgb - prev_rgb, axis=-1)
        warp_err = np.abs(luma_rgb(curr_rgb) - luma_rgb(prev_rgb))

        active_default = (static_delta > 0.20) & (static_delta < 0.42) & (warp_err > 0.08) & (warp_err < 0.10)
        active_guard = (static_delta > 0.20) & (static_delta < 0.42) & (warp_err > 0.04) & (warp_err < 0.10)
        active_px = int(active_guard.sum())
        if int(active_default.sum()) < 500 or active_px < 5000:
            print(f"FAIL: particle-pop active pixel count too low (default={int(active_default.sum())}, guard={active_px})", file=sys.stderr)
            return 1

        def sim(p_lo: float, p_hi: float, pw_lo: float = 0.005, conf: float = 0.85) -> np.ndarray:
            motion_comp = curr_rgb
            fallback = np.where(warp_err[..., None] > 0.10, curr_rgb, 0.5 * (prev_rgb + curr_rgb))
            pp = smoothstep(p_lo, p_hi, static_delta) * smoothstep(pw_lo, 0.22, warp_err)
            pc = 1.0 - smoothstep(0.025, 0.11, warp_err)
            tc = conf * pc * (1.0 - pp * 0.90)
            out = fallback * (1.0 - tc[..., None]) + motion_comp * tc[..., None]
            return np.round(np.clip(out * 255.0, 0, 255)).astype(np.int32)

        ref_g = sim(0.20, 0.42, pw_lo=0.005)
        diff_lo_g = np.max(np.abs(sim(0.01, 0.42, pw_lo=0.005) - ref_g), axis=-1)
        diff_hi_g = np.max(np.abs(sim(0.20, 0.95, pw_lo=0.005) - ref_g), axis=-1)
        changed_lo_g = int((diff_lo_g > 0).sum())
        changed_hi_g = int((diff_hi_g > 0).sum())
        if changed_lo_g == 0 or changed_hi_g == 0:
            print(f"FAIL: analytical response zero under guard baseline (lo={changed_lo_g}, hi={changed_hi_g})", file=sys.stderr)
            return 1
        print(
            f"[OK] Particle-pop scene check: active_px(default)={int(active_default.sum())}, "
            f"active_px(pw_lo=0.005)={active_px}, "
            f"staticDelta=[{static_delta.min():.3f}, {static_delta.max():.3f}], "
            f"warpErr=[{warp_err.min():.4f}, {warp_err.max():.4f}], "
            f"sim(pw_lo=0.005): lo={changed_lo_g} px (max {int(diff_lo_g.max())} LSB), "
            f"hi={changed_hi_g} px (max {int(diff_hi_g.max())} LSB)"
        )
        return 0


def run_cmd(cmd: list[str], expect_ok: bool = True) -> subprocess.CompletedProcess:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if expect_ok and res.returncode != 0:
        print(res.stderr, file=sys.stderr)
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}")
    return res


def laplacian_energy(bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float(np.mean(np.abs(cv2.Laplacian(gray, cv2.CV_32F))))


def verify_param_echo(runner: str, prev_p: Path, curr_p: Path, json_path: Path, expected: dict, out_png: Path) -> None:
    run_cmd([
        runner, "--prev", str(prev_p), "--curr", str(curr_p),
        "--out", str(out_png), "--frame-gen-params", str(json_path),
        "--debug-param-echo", "--warmup", "0",
    ])
    im = cv2.imread(str(out_png), cv2.IMREAD_UNCHANGED)
    if im is None or im.shape[2] != 4 or im.shape[1] < len(PARAM_ORDER):
        raise RuntimeError(f"Param echo image invalid shape: {None if im is None else im.shape}")
    mismatches = []
    for idx, key in enumerate(PARAM_ORDER):
        b, g, r, a = [int(v) for v in im[0, idx]]  # OpenCV loads RGBA PNG as BGRA
        got_bits = struct.unpack("<I", bytes([r, g, b, a]))[0]
        got_val = struct.unpack("<f", bytes([r, g, b, a]))[0]
        exp_val = float(expected[key])
        exp_bits = struct.unpack("<I", struct.pack("<f", exp_val))[0]
        if got_bits != exp_bits:
            mismatches.append((key, exp_val, got_val, hex(exp_bits), hex(got_bits)))
    if mismatches:
        raise RuntimeError(f"--debug-param-echo mismatch on {len(mismatches)}/40 fields: {mismatches[:5]}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase B Pre-Fixes + Patch-ups full verification suite")
    ap.add_argument("--runner", default="build-alderlake/src/fg_headless_runner")
    ap.add_argument("--gamescope", default="build-alderlake/src/gamescope")
    ap.add_argument("--params", default="fg_lab/fg_params.json")
    ap.add_argument("--work-dir", default="fg_lab/golden_data")
    ap.add_argument("--rebaseline", action="store_true", help="Re-baseline golden ONLY after full suite passes")
    ap.add_argument("--check-particle-scene", action="store_true", help="Run CPU analytical check on the particle-pop sweep scene and exit")
    args = ap.parse_args()

    if args.check_particle_scene:
        return verify_particle_pop_scene()

    wdir = Path(args.work_dir)
    prev_p, curr_p = wdir / "synth_prev.png", wdir / "synth_curr.png"
    if not prev_p.exists() or not curr_p.exists():
        print("FAIL: Run Phase A test_golden.py first to generate synth_prev.png / synth_curr.png", file=sys.stderr)
        return 2

    base_params = json.loads(Path(args.params).read_text())

    with tempfile.TemporaryDirectory(prefix="fg_phase_b_pf_") as td:
        tdir = Path(td)

        # 1. Production Gamescope --frame-gen-print-config + preset + partial JSON + CLI provenance checks
        if Path(args.gamescope).exists():
            # 1a. Preset only
            r_pre = run_cmd([args.gamescope, "--frame-gen-preset", "quality", "--frame-gen-print-config"])
            cfg = json.loads(r_pre.stdout.strip().splitlines()[-1])
            params_out = cfg.get("params", {})
            if len(params_out) != len(PARAM_ORDER) or set(params_out.keys()) != set(PARAM_ORDER):
                print(f"FAIL: --frame-gen-print-config expected 41 keys, got {len(params_out)}", file=sys.stderr)
                return 1
            if (
                abs(params_out["sharpness"]["value"] - 0.40) > 1e-5
                or params_out["sharpness"]["source"] != "preset"
                or cfg["flow_div"]["value"] != 2
                or cfg["flow_div"]["source"] != "preset"
                or params_out["ycocg_gamma"]["source"] != "default"
            ):
                print(f"FAIL: Preset provenance check failed: {cfg['flow_div']} sharpness={params_out['sharpness']} gamma={params_out['ycocg_gamma']}", file=sys.stderr)
                return 1
            print("[OK] --frame-gen-print-config prints all 40 fields + sources (preset/default verified)")

            # 1b. Pre-Fix #1: Partial JSON + --frame-gen-preset quality MUST keep sharpness == 0.40 (source "preset")
            partial_p = tdir / "partial.json"
            partial_p.write_text(json.dumps({"ycocg_gamma": 1.15, "occl_blend_weight": 0.72}))
            r_part = run_cmd([
                args.gamescope,
                "--frame-gen-preset", "quality",
                "--frame-gen-params", str(partial_p),
                "--frame-gen-print-config",
            ])
            cfg_part = json.loads(r_part.stdout.strip().splitlines()[-1])
            pp = cfg_part["params"]
            if (
                abs(pp["sharpness"]["value"] - 0.40) > 1e-5
                or pp["sharpness"]["source"] != "preset"
                or abs(pp["ycocg_gamma"]["value"] - 1.15) > 1e-5
                or pp["ycocg_gamma"]["source"] != "file"
                or abs(pp["occl_blend_weight"]["value"] - 0.72) > 1e-5
                or pp["occl_blend_weight"]["source"] != "file"
                or pp["census_eps_min"]["source"] != "default"
            ):
                print(f"FAIL: Partial JSON + preset quality failed: sharpness={pp['sharpness']} gamma={pp['ycocg_gamma']}", file=sys.stderr)
                return 1
            print("[OK] Partial JSON + --frame-gen-preset quality kept sharpness=0.40 (source='preset') and loaded file keys (source='file')")

            # 1c. Explicit CLI overrides preset & file and reports source == "CLI"
            r_cli = run_cmd([
                args.gamescope,
                "--frame-gen-preset", "quality",
                "--frame-gen-params", str(partial_p),
                "--frame-gen-sharpness", "0.55",
                "--frame-gen-flow-div", "4",
                "--frame-gen-print-config",
            ])
            cfg_cli = json.loads(r_cli.stdout.strip().splitlines()[-1])
            cp = cfg_cli["params"]
            if (
                abs(cp["sharpness"]["value"] - 0.55) > 1e-5
                or cp["sharpness"]["source"] != "CLI"
                or cfg_cli["flow_div"]["value"] != 4
                or cfg_cli["flow_div"]["source"] != "CLI"
                or cp["ycocg_gamma"]["source"] != "file"
            ):
                print(f"FAIL: CLI provenance override failed: flow_div={cfg_cli['flow_div']} sharpness={cp['sharpness']}", file=sys.stderr)
                return 1
            print("[OK] Full provenance chain verified: default < preset < file < CLI")
        else:
            print(f"FAIL: {args.gamescope} not found (required for Pre-Fixes #1 and #3)", file=sys.stderr)
            return 2

        # 2. Pre-Fix #2: --debug-param-echo bit-exact IEEE-754 round-trip for ALL 40 fields
        verify_param_echo(args.runner, prev_p, curr_p, Path(args.params), base_params, tdir / "echo_default.png")
        custom_40 = {
            "census_eps_min": 0.011, "census_eps_max": 0.041, "census_noise_gain": 0.63, "pyramid_census_eps": 0.019,
            "census_cost_weight": 0.145, "luma_cost_weight": 0.62, "zero_flow_prior": 0.0023, "temporal_flow_prior": 0.0019,
            "neighbor_smooth_weight": 0.021, "dis_grad_reg": 0.0055, "lk_clamp": 0.52, "temporal_gate": 2.45,
            "temporal_blend": 0.27, "occl_err_lo": 0.12, "occl_err_hi": 0.49, "occl_div_weight": 0.61,
            "div_lo": 1.35, "div_hi": 5.25, "conf_err_lo": 0.07, "conf_err_hi": 0.44,
            "scene_cut_thresh": 0.21, "flow_scale": 1.15, "sharpness": 0.37, "ycocg_gamma": 1.05,
            "photo_conf_lo": 0.029, "photo_conf_hi": 0.13, "occl_blend_weight": 0.74, "occl_safe_occl_thresh": 0.48,
            "occl_safe_err_thresh": 0.09, "fallback_warp_err": 0.12, "particle_static_lo": 0.18, "particle_static_hi": 0.46,
            "particle_warp_lo": 0.07, "particle_warp_hi": 0.25, "particle_weight": 0.83, "best4_early_out_sq": 1.75,
            "hud_static_lo": 0.009, "hud_static_hi": 0.031, "hud_edge_lo": 0.09, "hud_edge_hi": 0.26,
        }
        custom_p = tdir / "custom_40.json"
        custom_p.write_text(json.dumps(custom_40))
        verify_param_echo(args.runner, prev_p, curr_p, custom_p, custom_40, tdir / "echo_custom.png")
        print("[OK] --debug-param-echo passed bit-exact IEEE-754 equality on 40/40 fields (default + custom JSON)")

        # 3. Strict JSON rejection tests WITH specific stderr message assertions
        bad_cases = [
            ("unknown_key", '{"unknown_knob": 1.0}', "Unknown key"),
            ("duplicate_key", '{"flow_scale": 1.0, "flow_scale": 1.2}', "Duplicate key"),
            ("nan_value", '{"flow_scale": NaN}', "Expected finite JSON number"),
            ("inverted_smoothstep", '{"occl_err_lo": 0.5, "occl_err_hi": 0.2}', "Invalid smoothstep range"),
            ("out_of_bounds", '{"ycocg_gamma": 99.0}', "Out of bounds"),
        ]
        for name, raw, expected_err in bad_cases:
            bp = tdir / f"bad_{name}.json"
            bp.write_text(raw)
            res = run_cmd([args.runner, "--prev", str(prev_p), "--curr", str(curr_p), "--out", str(tdir / "x.png"), "--frame-gen-params", str(bp)], expect_ok=False)
            if res.returncode == 0 or expected_err not in res.stderr:
                print(f"FAIL: Strict case '{name}' expected rc!=0 and '{expected_err}' in stderr, got rc={res.returncode}, stderr={res.stderr.strip()!r}", file=sys.stderr)
                return 1
        print("[OK] Strict JSON rejection passed with specific stderr matches (5/5 cases)")

        # 4. Built-in defaults vs fg_params.json parity (0 diff) + Phase A golden check (<= 1 LSB)
        out_def, out_json = tdir / "def.png", tdir / "json.png"
        run_cmd([args.runner, "--prev", str(prev_p), "--curr", str(curr_p), "--out", str(out_def)])
        r_json = run_cmd([args.runner, "--prev", str(prev_p), "--curr", str(curr_p), "--out", str(out_json), "--frame-gen-params", args.params])
        rep = json.loads(r_json.stdout.strip().splitlines()[-1])

        im_def = cv2.imread(str(out_def), cv2.IMREAD_UNCHANGED)
        im_json = cv2.imread(str(out_json), cv2.IMREAD_UNCHANGED)
        p_diff = int(np.max(np.abs(im_def.astype(np.int32) - im_json.astype(np.int32))))
        print(f"[PARITY] defaults vs fg_params.json: max_abs_diff={p_diff}")
        if p_diff != 0:
            return 1

        dev_slug = "".join(c if c.isalnum() else "_" for c in rep["device"]).strip("_")
        golden_p = wdir / dev_slug / "golden_ref.png"
        if not golden_p.exists():
            print(f"FAIL: Missing Phase A golden at {golden_p}", file=sys.stderr)
            return 2
        im_gold = cv2.imread(str(golden_p), cv2.IMREAD_UNCHANGED)
        g_diff = int(np.max(np.abs(im_json.astype(np.int32) - im_gold.astype(np.int32))))
        print(f"[GOLDEN] max_abs_diff={g_diff} (limit=1)")
        if g_diff > 1:
            return 1

        # 5. Runner precedence check: params file < explicit CLI flag
        mod_sc_p = tdir / "sc_low.json"
        mod_sc_p.write_text(json.dumps(dict(base_params, scene_cut_thresh=0.001)))
        out_cli = tdir / "cli_override.png"
        run_cmd([args.runner, "--prev", str(prev_p), "--curr", str(curr_p), "--out", str(out_cli), "--frame-gen-params", str(mod_sc_p), "--scene-cut", "0.18"])
        cli_diff = int(np.max(np.abs(cv2.imread(str(out_cli), cv2.IMREAD_UNCHANGED).astype(np.int32) - im_json.astype(np.int32))))
        if cli_diff != 0:
            print(f"FAIL: Precedence check failed (diff={cli_diff})", file=sys.stderr)
            return 1
        print("[OK] Precedence check passed (params < explicit CLI)")

        # 6. Per-field 40-parameter perturbation sweep on rich 3-frame sequence
        rich = make_rich_sequence(tdir / "rich")
        seq_base = tdir / "seq_base"
        seq_base.mkdir()
        run_cmd([args.runner, "--frames", *[str(p) for p in rich], "--out-dir", str(seq_base), "--frame-gen-params", args.params, "--warmup", "0"])
        ref1 = cv2.imread(str(seq_base / "out_0001.png"), cv2.IMREAD_UNCHANGED)
        curr_rich = cv2.imread(str(rich[2]), cv2.IMREAD_COLOR)

        def run_seq_with(overrides: dict) -> np.ndarray:
            mp = dict(base_params)
            mp.update(overrides)
            jp = tdir / f"run_{abs(hash(tuple(sorted(overrides.items()))))}.json"
            jp.write_text(json.dumps(mp))
            sd = tdir / f"sd_{jp.stem}"
            sd.mkdir(exist_ok=True)
            run_cmd([args.runner, "--frames", *[str(p) for p in rich], "--out-dir", str(sd), "--frame-gen-params", str(jp), "--warmup", "0"])
            return cv2.imread(str(sd / "out_0001.png"), cv2.IMREAD_UNCHANGED)

        perturbations = {
            "census_eps_min": 0.001, "census_eps_max": 0.25, "census_noise_gain": 4.0, "pyramid_census_eps": 0.20,
            "census_cost_weight": 2.0, "luma_cost_weight": 4.0, "zero_flow_prior": 0.25, "temporal_flow_prior": 0.25,
            "neighbor_smooth_weight": 0.5, "dis_grad_reg": 0.5, "lk_clamp": 0.05, "temporal_gate": 0.05,
            "temporal_blend": 0.85, "occl_err_lo": 0.01, "occl_err_hi": 0.95, "occl_div_weight": 2.5,
            "div_lo": 0.1, "div_hi": 12.0, "conf_err_lo": 0.01, "conf_err_hi": 0.95,
            "scene_cut_thresh": 0.001, "flow_scale": 2.5, "sharpness": 0.8, "ycocg_gamma": 0.1,
            "photo_conf_lo": 0.001, "photo_conf_hi": 0.80, "occl_blend_weight": 0.0, "occl_safe_occl_thresh": 0.05,
            "occl_safe_err_thresh": 0.005, "fallback_warp_err": 0.005, "particle_static_lo": 0.01, "particle_static_hi": 0.95,
            "particle_warp_lo": 0.005, "particle_warp_hi": 0.90, "particle_weight": 0.0, "best4_early_out_sq": 100.0,
            "hud_static_lo": 0.001, "hud_static_hi": 0.50, "hud_edge_lo": 0.005, "hud_edge_hi": 0.90,
        }
        # Shared baseline override for particle_static_lo/hi so the particle-pop
        # guard is strongly engaged on both reference and perturbed runs (isolating
        # strictly the single-field effect without loosening the zero-effect rule).
        sweep_baseline_overrides = {
            "particle_static_lo": {"particle_warp_lo": 0.005},
            "particle_static_hi": {"particle_warp_lo": 0.005},
        }
        ref_cache: dict[tuple, np.ndarray] = {(): ref1}
        zero_effect = []
        particle_diffs: dict[str, int] = {}
        for k, v in perturbations.items():
            base_ov = sweep_baseline_overrides.get(k, {})
            cache_key = tuple(sorted(base_ov.items()))
            if cache_key not in ref_cache:
                ref_cache[cache_key] = run_seq_with(base_ov)
            ref_im = ref_cache[cache_key]
            ov = dict(base_ov)
            ov[k] = v
            if k == "census_eps_min" and v > base_params["census_eps_max"]:
                ov["census_eps_max"] = v + 0.05
            im = run_seq_with(ov)
            diff = int(np.max(np.abs(im.astype(np.int32) - ref_im.astype(np.int32))))
            if k in sweep_baseline_overrides:
                particle_diffs[k] = diff
            if diff == 0:
                zero_effect.append(k)
        print(
            f"[PER-FIELD SWEEP] Tested {len(perturbations)}/40 fields | "
            f"zero_effect={zero_effect} | particle_guard_diffs={particle_diffs}"
        )
        if zero_effect:
            return 1

        # 7. 5 Directional Monotonicity Tests
        # D1: Run with sharpness=0.0 to isolate scene-cut fallback from RCAS-lite sharpening;
        # require MAE <= 0.5 levels AND < 25% of the sharpness=0 baseline error vs curr_rich.
        im_base_ns = run_seq_with({"sharpness": 0.0})
        d1_base_err = float(np.mean(np.abs(im_base_ns[:, :, :3].astype(np.float32) - curr_rich.astype(np.float32))))
        im_sc = run_seq_with({"scene_cut_thresh": 0.001, "sharpness": 0.0})
        d1_err = float(np.mean(np.abs(im_sc[:, :, :3].astype(np.float32) - curr_rich.astype(np.float32))))
        assert d1_err <= 0.5, f"D1 failed: scene_cut=0.001 (sharpness=0) err={d1_err:.4f} > 0.5 levels"
        assert d1_base_err > 0.0 and d1_err < 0.25 * d1_base_err, (
            f"D1 failed: scene_cut=0.001 err={d1_err:.4f} is not < 25% of baseline err={d1_base_err:.4f}"
        )

        im_sh = run_seq_with({"sharpness": 0.8})
        e_base, e_sharp = laplacian_energy(ref1), laplacian_energy(im_sh)
        assert e_sharp > e_base, f"D2 failed: sharpness=0.8 energy ({e_sharp}) <= base ({e_base})"

        im_g_hi = run_seq_with({"ycocg_gamma": 2.5})
        im_g_lo = run_seq_with({"ycocg_gamma": 0.15})
        d_hi = float(np.mean(np.abs(im_g_hi[:, :, :3].astype(np.float32) - curr_rich.astype(np.float32))))
        d_lo = float(np.mean(np.abs(im_g_lo[:, :, :3].astype(np.float32) - curr_rich.astype(np.float32))))
        assert d_lo <= d_hi, f"D3 failed: tighter ycocg_gamma did not pull closer to curr ({d_lo} > {d_hi})"

        im_fb_hi = run_seq_with({"fallback_warp_err": 0.50})
        im_fb_lo = run_seq_with({"fallback_warp_err": 0.002})
        fb_hi = float(np.mean(np.abs(im_fb_hi[:, :, :3].astype(np.float32) - curr_rich.astype(np.float32))))
        fb_lo = float(np.mean(np.abs(im_fb_lo[:, :, :3].astype(np.float32) - curr_rich.astype(np.float32))))
        assert fb_lo <= fb_hi, f"D4 failed: lower fallback_warp_err did not increase curr fallback ({fb_lo} > {fb_hi})"

        im_h_lo = run_seq_with({"hud_static_lo": 0.002, "hud_static_hi": 0.010})
        im_h_hi = run_seq_with({"hud_static_lo": 0.002, "hud_static_hi": 0.400})
        hud_err_lo = float(np.mean(np.abs(im_h_lo[16:50, 16:135, :3].astype(np.float32) - curr_rich[16:50, 16:135].astype(np.float32))))
        hud_err_hi = float(np.mean(np.abs(im_h_hi[16:50, 16:135, :3].astype(np.float32) - curr_rich[16:50, 16:135].astype(np.float32))))
        assert hud_err_hi <= hud_err_lo + 1e-4, f"D5 failed: higher hud_static_hi increased HUD error ({hud_err_hi} > {hud_err_lo})"

        print(f"[DIRECTIONAL] 5/5 passed (D1_sc={d1_err:.4f}/base={d1_base_err:.2f}, D2_lap={e_base:.2f}->{e_sharp:.2f}, D3_ycocg={d_hi:.2f}->{d_lo:.2f}, D4_fb={fb_hi:.2f}->{fb_lo:.2f}, D5_hud={hud_err_lo:.3f}->{hud_err_hi:.3f})")

        # 8. Rebaseline ONLY AFTER the entire suite passes
        if args.rebaseline:
            golden_p.write_bytes(out_json.read_bytes())
            sha = hashlib.sha256(golden_p.read_bytes()).hexdigest()
            (wdir / dev_slug / "golden_sha256.txt").write_text(sha + "\n")
            print(f"[REBASELINE] Updated {golden_p} AFTER full suite passed (sha256={sha[:16]}...)")

        print("[PASS] Phase B Pre-Fixes + Patch-ups complete.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
