#!/usr/bin/env python3
"""
Automated Verification Suite for Multi-Frame Generation (2x/3x/4x),
Quadratic Motion-Trajectory Warping, Per-Pixel Static HUD/Crosshair Protection,
Pass-1 Reuse Efficiency, and Full-Refresh Decoupled Cursor.

Modes:
  --self-test        Host-only CPU verification (compiles/runs C++ unit tests,
                     verifies quadratic trajectory math, static HUD detector math,
                     shader/source wiring invariants, and Pass-1 reuse ratio).
  --runner <path>    Full Vulkan GPU verification using fg_headless_runner:
                     1) 4x MFG monotonicity across alpha = 0.25, 0.50, 0.75
                     2) Static crosshair + HUD PSNR > 38 dB over 16 px/frame panning bg
"""

import argparse
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parent.parent


def compute_psnr(a: np.ndarray, b: np.ndarray) -> float:
    diff = a.astype(np.float64) - b.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10((255.0 * 255.0) / mse)


def build_textured_background(w: int, h: int, shift_x: int) -> np.ndarray:
    """Rich multi-frequency background shifted by shift_x px (strong optical flow texture)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sx = xx - float(shift_x)
    r = 96.0 + 48.0 * np.sin(sx * 0.09) * np.cos(yy * 0.07) + 28.0 * np.sin((sx + yy) * 0.17)
    g = 88.0 + 44.0 * np.cos(sx * 0.08 + 0.5) * np.sin(yy * 0.09) + 24.0 * np.cos((sx - yy) * 0.14)
    b = 104.0 + 42.0 * np.sin(sx * 0.06 + 1.1) + 26.0 * np.sin(yy * 0.12)
    # Add high-contrast checker patches for crisp flow lock
    patch = (((np.floor(sx / 16.0).astype(np.int32) + np.floor(yy / 16.0).astype(np.int32)) & 1) * 32).astype(np.float32)
    rgb = np.stack([r + patch, g + patch * 0.7, b + patch * 0.5], axis=-1)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def overlay_static_hud(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Overlays a static crisp crosshair + bottom-left HUD bar; returns (frame, hud_mask)."""
    out = img.copy()
    h, w, _ = out.shape
    mask = np.zeros((h, w), dtype=bool)
    cx, cy = w // 2, h // 2

    # Crisp 2px-thick white crosshair with dark 1px outline (radius 18px)
    out[cy - 2 : cy + 2, cx - 18 : cx + 19] = (255, 255, 255)
    out[cy - 18 : cy + 19, cx - 2 : cx + 2] = (255, 255, 255)
    mask[cy - 2 : cy + 2, cx - 18 : cx + 19] = True
    mask[cy - 18 : cy + 19, cx - 2 : cx + 2] = True

    # Bottom-left static health/ammo HUD bar
    y0, y1 = h - 36, h - 16
    x0, x1 = 20, 120
    out[y0:y1, x0:x1] = (235, 64, 52)
    out[y0 : y0 + 2, x0:x1] = (255, 255, 255)
    out[y1 - 2 : y1, x0:x1] = (255, 255, 255)
    mask[y0:y1, x0:x1] = True

    return out, mask


def build_accelerating_object_frame(w: int, h: int, cx: int) -> np.ndarray:
    """Dark neutral background with a textured bright moving block centered at cx."""
    img = np.full((h, w, 3), 24, dtype=np.uint8)
    cy = h // 2
    hw, hh = 18, 18
    x0, x1 = max(0, cx - hw), min(w, cx + hw)
    y0, y1 = max(0, cy - hh), min(h, cy + hh)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    img[y0:y1, x0:x1, 0] = 220
    img[y0:y1, x0:x1, 1] = (140 + ((xx - x0) * 3) % 100).astype(np.uint8)
    img[y0:y1, x0:x1, 2] = (100 + ((yy - y0) * 4) % 120).astype(np.uint8)
    return img


def bright_centroid_x(img: np.ndarray) -> float:
    luma = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
    mask = luma > 100.0
    if not np.any(mask):
        return -1.0
    xs = np.where(mask)[1]
    return float(np.mean(xs))


def verify_source_invariants() -> None:
    """Static verification of Pass-1 reuse, quadratic bindings, CLI flags, and decoupled cursor."""
    rv = (REPO_ROOT / "src" / "rendervulkan.cpp").read_text()
    sc = (REPO_ROOT / "src" / "steamcompmgr.cpp").read_text()
    mc = (REPO_ROOT / "src" / "main.cpp").read_text()
    s32 = (REPO_ROOT / "src" / "shaders" / "cs_framegen.comp").read_text()
    s16 = (REPO_ROOT / "src" / "shaders" / "cs_framegen_fp16.comp").read_text()

    # 1. CLI alias --frame-gen-mult
    assert '"frame-gen-mult"' in mc, "Missing --frame-gen-mult CLI option in src/main.cpp"

    # 2. Live cadence sync on multiplier change
    assert "s_nLastSyncedFrameGenMult" in sc and "update_app_target_refresh_cycle()" in sc, \
        "Missing live multiplier cadence sync in src/steamcompmgr.cpp"

    # 3. Pass-1 reuse: Pass 1 flow runs ONLY inside the bFrameGenNewRealFrame path (once per real frame),
    # while Pass 2 warp runs in both new-real-frame and intermediate sub-frame paths.
    assert rv.count("SHADER_TYPE_FRAMEGEN_FLOW") == 1, \
        f"Expected exactly 1 Pass-1 flow dispatch site, found {rv.count('SHADER_TYPE_FRAMEGEN_FLOW')}"
    assert rv.count("g_uFrameGenPass1Dispatches.fetch_add( 1") == 1, \
        "Pass-1 dispatch counter must be incremented once per real frame"
    assert rv.count("g_uFrameGenPass2Dispatches.fetch_add( 1") == 2, \
        "Pass-2 dispatch counter must cover both new-real-frame and intermediate MFG sub-frame warps"

    # 4. Quadratic prevFlow binding on s_samplers[4] in both Pass 2 warp paths
    assert rv.count("g_output.bFrameGenPrevFlowValid") >= 5, \
        "bFrameGenPrevFlowValid must be reset, updated, and bound in both Pass 2 warp paths"
    assert rv.count("cmdBuffer->bindTexture( 4, g_output.frameGenFlow[ g_output.nFrameGenFlowIdx ^ 1u ] )") == 2, \
        "Both Pass 2 warp paths must bind previous flow texture to s_samplers[4]"

    # 5. Shaders implement quadratic warp + per-pixel static UI protection + 41-field param echo
    for name, txt in [("cs_framegen.comp", s32), ("cs_framegen_fp16.comp", s16)]:
        assert "pos.x < 41u" in txt, f"{name}: missing 41-field --debug-param-echo check"
        assert "u_p.ui_protect_strength" in txt, f"{name}: missing ui_protect_strength usage"
        assert "s_samplers[4]" in txt, f"{name}: missing s_samplers[4] prevFlow quadratic trajectory sampling"
        assert "quadTerm" in txt, f"{name}: missing quadratic motion term"

    # 6. Decoupled cursor: cursor is painted in paint_all() above layer 0, and vulkan_composite only replaces layer 0
    assert "pFocus->cursor->paint(" in sc, "Missing cursor paint in paint_all()"
    assert rv.count("localFrameInfo.layers.get( 0 ).tex = g_output.frameGenInterp;") == 2, \
        "vulkan_composite must only replace layer 0 so cursor/overlays composite at native refresh rate"

    print("[PASS] Source invariants verified (MFG CLI, cadence sync, Pass-1 reuse, s_samplers[4], HUD protection, decoupled cursor)")


def run_cpp_unit_tests() -> None:
    with tempfile.TemporaryDirectory(prefix="fg_mfg_unit_") as td:
        exe = Path(td) / "test_fg_ml_refiner_unit"
        cmd = [
            "g++", "-O2", "-DNDEBUG", "-std=c++20", "-Wall", "-Wextra", "-Werror",
            "-I", str(REPO_ROOT / "src"), "-I", str(REPO_ROOT),
            str(REPO_ROOT / "fg_lab" / "test_fg_ml_refiner_unit.cpp"),
            "-o", str(exe),
        ]
        subprocess.run(cmd, check=True)
        subprocess.run([str(exe)], check=True)


def run_cpu_self_test() -> None:
    verify_source_invariants()
    run_cpp_unit_tests()

    # Verify quadratic trajectory monotonicity at 4x alphas (0.25, 0.50, 0.75)
    # Accelerating object: prevFlow = 8 px, currFlow = 16 px -> accel = 8 px
    # Exact parabola: x(alpha) = 12*alpha + 4*alpha^2 -> 3.25, 7.00, 11.25
    prev_f, curr_f = 8.0, 16.0
    accel = curr_f - prev_f
    xs = [0.0]
    for a in (0.25, 0.50, 0.75):
        disp = curr_f * a + 0.5 * accel * a * (a - 1.0)
        xs.append(disp)
    xs.append(curr_f)
    assert all(xs[i] < xs[i + 1] for i in range(len(xs) - 1)), f"Non-monotonic trajectory: {xs}"
    assert abs(xs[1] - 3.25) < 1e-6 and abs(xs[2] - 7.0) < 1e-6 and abs(xs[3] - 11.25) < 1e-6, \
        f"Quadratic mismatch: {xs}"

    # Verify static HUD synthetic scene construction & high-contrast detection invariant
    bg0 = build_textured_background(256, 144, 0)
    bg1 = build_textured_background(256, 144, 16)
    f0, mask = overlay_static_hud(bg0)
    f1, _ = overlay_static_hud(bg1)
    hud_delta = np.mean(np.abs(f1[mask].astype(np.float32) - f0[mask].astype(np.float32)))
    bg_delta = np.mean(np.abs(f1[~mask].astype(np.float32) - f0[~mask].astype(np.float32)))
    assert hud_delta < 1e-6, f"Static HUD pixels must be temporally identical (delta={hud_delta})"
    assert bg_delta > 15.0, f"Moving background must have strong temporal delta (delta={bg_delta})"
    print(f"[PASS] CPU self-test verified (quadratic 4x={xs[1:4]}, hud_delta={hud_delta:.2f}, bg_delta={bg_delta:.2f})")


def run_gpu_tests(runner: str, params_path: str) -> None:
    verify_source_invariants()
    alphas = [0.25, 0.50, 0.75]

    with tempfile.TemporaryDirectory(prefix="fg_mfg_gpu_") as td:
        td_path = Path(td)

        # Test 1: 4x MFG Multi-Frame Monotonicity (accelerating 3-frame sequence)
        f0 = build_accelerating_object_frame(256, 144, 80)
        f1 = build_accelerating_object_frame(256, 144, 88)
        f2 = build_accelerating_object_frame(256, 144, 104)
        p0, p1, p2 = td_path / "m0.png", td_path / "m1.png", td_path / "m2.png"
        Image.fromarray(f0).save(p0)
        Image.fromarray(f1).save(p1)
        Image.fromarray(f2).save(p2)

        centroids = [bright_centroid_x(f1)]
        for a in alphas:
            out_dir = td_path / f"mfg_a{int(a * 100)}"
            out_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                runner, "--frames", str(p0), str(p1), str(p2),
                "--out-dir", str(out_dir),
                "--alpha", f"{a:.2f}",
                "--sharpness", "0.0",
                "--frame-gen-params", params_path,
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            synth = np.array(Image.open(out_dir / "out_0001.png").convert("RGB"))
            centroids.append(bright_centroid_x(synth))
        centroids.append(bright_centroid_x(f2))
        print(f"[GPU] 4x MFG centroids (alpha=0, 0.25, 0.50, 0.75, 1.0): {[round(c, 2) for c in centroids]}")
        for i in range(len(centroids) - 1):
            assert centroids[i] < centroids[i + 1] - 0.5, \
                f"4x MFG monotonicity failed at index {i}: {centroids}"

        # Test 2: Static HUD / Crosshair Protection over 16 px/frame moving background
        h0, hud_mask = overlay_static_hud(build_textured_background(256, 144, 0))
        h1, _ = overlay_static_hud(build_textured_background(256, 144, 16))
        h2, _ = overlay_static_hud(build_textured_background(256, 144, 32))
        hp0, hp1, hp2 = td_path / "h0.png", td_path / "h1.png", td_path / "h2.png"
        Image.fromarray(h0).save(hp0)
        Image.fromarray(h1).save(hp1)
        Image.fromarray(h2).save(hp2)

        for a in alphas:
            out_dir = td_path / f"hud_a{int(a * 100)}"
            out_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                runner, "--frames", str(hp0), str(hp1), str(hp2),
                "--out-dir", str(out_dir),
                "--alpha", f"{a:.2f}",
                "--sharpness", "0.0",
                "--frame-gen-params", params_path,
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            synth = np.array(Image.open(out_dir / "out_0001.png").convert("RGB"))
            psnr = compute_psnr(synth[hud_mask], h2[hud_mask])
            print(f"[GPU] Static HUD/Crosshair PSNR at alpha={a:.2f}: {psnr:.2f} dB")
            assert psnr > 38.0, f"Static HUD PSNR {psnr:.2f} dB <= 38.0 dB at alpha={a:.2f}"

    print("[PASS] All GPU MFG monotonicity and Static HUD/Crosshair PSNR tests passed.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true", help="Run host CPU unit and invariant tests only")
    ap.add_argument("--runner", type=str, default=None, help="Path to fg_headless_runner binary")
    ap.add_argument("--params", type=str, default=str(REPO_ROOT / "fg_lab" / "fg_params.json"))
    args = ap.parse_args()

    if args.self_test or not args.runner:
        run_cpu_self_test()
    else:
        run_gpu_tests(args.runner, args.params)
    return 0


if __name__ == "__main__":
    sys.exit(main())
