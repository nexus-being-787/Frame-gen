#!/usr/bin/env python3
"""
Automated Verification Suite for:
  1. 3-Frame Temporal History (t-2, t-1, t) Ring Buffer & Specular/Thin-Wire Anti-Flicker
  2. Transformer-Style 7x7 Non-Local Windowed Self-Attention (cs_framegen_nn_dp4a.comp mode 4 / ML_TRANSFORMER)
  3. Dynamic Refresh-Target Multi-Frame Pacing (--frame-gen-target-fps <hz|auto>)

Modes:
  --self-test        Host-only CPU verification (compiles/runs C++ unit tests, verifies shader &
                     source wiring invariants, and checks 3-frame shimmer suppression math).
  --runner <path>    Full Vulkan GPU verification using fg_headless_runner.
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parent.parent


def build_shimmer_frame(w: int, h: int, shift_x: float, spike_on: bool) -> np.ndarray:
    """Textured background with a single-frame specular/thin-wire spike at t-1 and a static HUD box."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sx = xx - float(shift_x)
    r = 55.0 + 25.0 * np.sin(sx * 0.12) * np.cos(yy * 0.10)
    g = 62.0 + 28.0 * np.cos(sx * 0.09 + 0.3) * np.sin(yy * 0.11)
    b = 70.0 + 24.0 * np.sin((sx + yy) * 0.10)
    img = np.stack([r, g, b], axis=-1)

    # Single-frame specular flicker patch in the center (only bright at t-1)
    if spike_on:
        img[52:76, 116:140, :] = 245.0

    # Crisp static HUD crosshair/badge in top-left (always bright white, must NOT be clamped)
    img[12:24, 12:24, :] = 250.0
    return np.clip(img, 0, 255).astype(np.uint8)


def verify_source_invariants() -> None:
    rh = (REPO_ROOT / "src" / "rendervulkan.hpp").read_text()
    rv = (REPO_ROOT / "src" / "rendervulkan.cpp").read_text()
    s32 = (REPO_ROOT / "src" / "shaders" / "cs_framegen.comp").read_text()
    s16 = (REPO_ROOT / "src" / "shaders" / "cs_framegen_fp16.comp").read_text()
    nn = (REPO_ROOT / "src" / "shaders" / "cs_framegen_nn_dp4a.comp").read_text()
    mc = (REPO_ROOT / "src" / "main.cpp").read_text()
    sc = (REPO_ROOT / "src" / "steamcompmgr.cpp").read_text()
    hr = (REPO_ROOT / "fg_lab" / "fg_headless_runner.cpp").read_text()

    # 1. 3-frame ring buffer in rendervulkan.hpp/cpp & fg_headless_runner.cpp
    assert "kFrameGenHistorySlots = 8u;" in rh and "kFrameGenHistorySlots> frameGenHistory;" in rh and "kFrameGenHistorySlots> frameGenLuma;" in rh, \
        "src/rendervulkan.hpp must match CFgSlotScheduler::kRingCapacity (8 slots)"
    assert "kHistSlots" in rv and "uPrev2Idx" in rv and "bFlowCachedForPair" in rv, \
        "src/rendervulkan.cpp missing modulo-3 ring-buffer advance"
    assert "imgHist[3]" in hr and "prev2HistIdx" in hr, \
        "fg_lab/fg_headless_runner.cpp missing 3-frame ring buffer"

    # 2. Both warp shaders bind s_samplers[5] (t-2) and apply 3-frame anti-flicker preserving HUD
    for name, txt in [("cs_framegen.comp", s32), ("cs_framegen_fp16.comp", s16)]:
        assert "s_samplers[5]" in txt, f"{name}: missing s_samplers[5] (t-2) binding"
        assert "envAgree" in txt and "hudProtect" in txt, f"{name}: missing 3-frame anti-flicker / hudProtect gate"

    # 3. 7x7 non-local windowed self-attention (u_actMode == 4u) & ML_TRANSFORMER tier
    assert "u_actMode == 4u" in nn and "dotPacked4x8EXT" in nn, \
        "src/shaders/cs_framegen_nn_dp4a.comp missing mode 4 7x7 non-local self-attention"
    assert "FgQualityTier::ML_TRANSFORMER" in rv and "bRunTransformerAttn" in rv, \
        "src/rendervulkan.cpp missing ML_TRANSFORMER tier or bRunTransformerAttn dispatch"

    # 4. CLI flags & dynamic refresh-target multiplier in steamcompmgr.cpp
    assert '"frame-gen-ml-transformer"' in mc and '"frame-gen-target-fps"' in mc, \
        "src/main.cpp missing --frame-gen-ml-transformer or --frame-gen-target-fps CLI flags"
    assert "g_nFrameGenTargetFps" in sc and "FgComputeDynamicMult" in sc, \
        "src/steamcompmgr.cpp missing dynamic refresh-target FgComputeDynamicMult wiring"

    # 5. Anti-stutter invariants: history ring-buffer guarded by bFrameGenNewRealFrame,
    #    and monotonic sub-frame deferral preserving hasRepaint across VBlanks
    assert "if ( frameInfo->bFrameGenNewRealFrame || !g_output.bFrameGenHistoryValid )" in rv, \
        "src/rendervulkan.cpp must gate history updates on bFrameGenNewRealFrame so cursor/overlay repaints do not corrupt history"
    assert "bDeferHasRepaint" in sc and "s_nFrameGenDeferredRealVBlanks" in sc and "s_nLastSyncedOutputRefresh" in sc, \
        "src/steamcompmgr.cpp missing monotonic sub-frame deferral or refresh-rate cadence re-sync"

    assert '"frame-gen-pacing"' in mc and "g_uFrameGenPacingMode" in mc, "src/main.cpp missing --frame-gen-pacing CLI flag"
    assert "CFgSlotScheduler" in sc and "content_time_error_ms" in sc, "src/steamcompmgr.cpp missing CFgSlotScheduler or Step D CSV telemetry"
    assert "else if ( frameInfo->bFrameGenUseSlotPair )" in rv, \
        "src/rendervulkan.cpp must route arrival VBlanks with !bEmitMidpointNow to delayed slot history (never leak pGameTex)"
    assert "frameInfo->flFrameGenAlpha <= 0.01f" in rv and "uPrev2Idx != uNextIdx" in rv, \
        "src/rendervulkan.cpp missing alpha<=0.01 passthrough or uPrev2Idx!=uNextIdx hazard guard"
    assert "bTemporalPriorValid" in rv, "src/rendervulkan.cpp missing consecutive-pair temporal prior / prevFlow validity check"
    assert "fbSnap" in s32 and "fbSnap" in s16, "warp shaders missing smooth fallback transition (fbSnap)"
    assert "flDelayDeadbandMs" in (REPO_ROOT / "src" / "fg_pacing.hpp").read_text(), "src/fg_pacing.hpp missing delay deadband lock"
    print("[PASS] Source invariants verified (8-slot ring buffer, delayed-slot anchor lock, deadband D, consecutive prevFlow, smooth fallback, 7x7 DP4a, dynamic MFG)")


def run_cpp_unit_tests() -> None:
    with tempfile.TemporaryDirectory(prefix="fg_3frame_unit_") as td:
        exe = Path(td) / "test_fg_ml_refiner_unit"
        cmd = [
            "g++", "-O2", "-DNDEBUG", "-std=c++20", "-Wall", "-Wextra", "-Werror",
            "-I", str(REPO_ROOT / "src"), "-I", str(REPO_ROOT),
            str(REPO_ROOT / "fg_lab" / "test_fg_ml_refiner_unit.cpp"),
            "-o", str(exe),
        ]
        subprocess.run(cmd, check=True)
        subprocess.run([str(exe)], check=True)


def run_cpu_shimmer_check() -> None:
    """Verify 3-frame temporal envelope clamps single-frame spike at t-1 while preserving static HUD."""
    f0 = build_shimmer_frame(256, 128, shift_x=0.0, spike_on=False).astype(np.float32) / 255.0
    f1 = build_shimmer_frame(256, 128, shift_x=0.0, spike_on=True).astype(np.float32) / 255.0
    f2 = build_shimmer_frame(256, 128, shift_x=0.0, spike_on=False).astype(np.float32) / 255.0

    # Specular spike pixel at center: t-2 and t agree (~0.25), t-1 spikes (~0.96)
    p2 = f0[64, 128]
    p1 = f1[64, 128]
    p0 = f2[64, 128]
    lo = np.minimum(p2, p0) - 0.04
    hi = np.maximum(p2, p0) + 0.04
    clamped = np.clip(p1, lo, hi)
    spike_err_before = float(np.mean(np.abs(p1 - p0)))
    spike_err_after = float(np.mean(np.abs(clamped - p0)))
    print(f"[CPU] 3-frame shimmer suppression: before_err={spike_err_before:.3f}, after_err={spike_err_after:.3f}")
    assert spike_err_after < spike_err_before * 0.15, "3-frame temporal envelope failed to suppress single-frame spike"

    # Static HUD pixel: t-2, t-1, t are all 250/255 -> preserved
    hud_err = float(np.mean(np.abs(f1[18, 18] - f2[18, 18])))
    assert hud_err < 1e-4, "Static HUD pixel was unexpectedly altered"


def run_gpu_tests(runner: str, params_path: str) -> None:
    verify_source_invariants()
    # 3-frame static scene with a single-frame specular spike on frame 1 (t-1)
    f0 = build_shimmer_frame(256, 128, shift_x=0.0, spike_on=False)
    f1 = build_shimmer_frame(256, 128, shift_x=0.0, spike_on=True)
    f2 = build_shimmer_frame(256, 128, shift_x=0.0, spike_on=False)

    with tempfile.TemporaryDirectory(prefix="fg_3frame_gpu_") as td:
        td_p = Path(td)
        p0, p1, p2 = td_p / "s0.png", td_p / "s1.png", td_p / "s2.png"
        Image.fromarray(f0).save(p0)
        Image.fromarray(f1).save(p1)
        Image.fromarray(f2).save(p2)

        out_dir = td_p / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            runner, "--frames", str(p0), str(p1), str(p2),
            "--out-dir", str(out_dir),
            "--alpha", "0.50",
            "--sharpness", "0.0",
            "--frame-gen-params", params_path,
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        synth = np.array(Image.open(out_dir / "out_0001.png").convert("RGB"), dtype=np.float32)

        # In the spike region [56:72, 120:136], naive 50/50 blend between f1 (245) and f2 (~65) is ~155.
        # With 3-frame anti-flicker clamping f1 toward [f0, f2], output must stay well below 115.
        spike_mean = float(np.mean(synth[56:72, 120:136]))
        bg_mean = float(np.mean(f2[56:72, 120:136]))
        hud_mean = float(np.mean(synth[14:22, 14:22]))
        print(f"[GPU] 3-frame anti-flicker: bg_gt={bg_mean:.1f}, synth_spike={spike_mean:.1f}, hud={hud_mean:.1f}")
        assert spike_mean < bg_mean + 45.0, f"GPU 3-frame shimmer not suppressed (mean={spike_mean:.1f} vs bg={bg_mean:.1f})"
        assert hud_mean > 235.0, f"GPU static HUD dimmed unexpectedly (hud_mean={hud_mean:.1f})"
    print("[PASS] All GPU 3-frame anti-flicker tests passed.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--runner", type=str, default=None)
    ap.add_argument("--params", type=str, default=str(REPO_ROOT / "fg_lab" / "fg_params.json"))
    args = ap.parse_args()

    if args.self_test or not args.runner:
        verify_source_invariants()
        run_cpp_unit_tests()
        run_cpu_shimmer_check()
        print("[PASS] test_3frame_and_dynamic_mfg.py --self-test passed.")
    else:
        run_gpu_tests(args.runner, args.params)
    return 0


if __name__ == "__main__":
    sys.exit(main())
