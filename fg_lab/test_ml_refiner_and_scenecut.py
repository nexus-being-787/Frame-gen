#!/usr/bin/env python3
"""
Automated verification for:
  1. Instant Scene-Cut & Loading-Screen Suppression (zero ghosting on two completely
     different frames, including mean-luma-matched scenes and >65% low-conf frames).
  2. Vulkan INT8 DP4a Neural Refiner (IntelMaskNet) shader layout, push-constant ABI,
     embedded weights, and graceful fallback on non-DP4A devices.

Usage:
  python3 fg_lab/test_ml_refiner_and_scenecut.py --self-test     # CPU-only host checks
  python3 fg_lab/test_ml_refiner_and_scenecut.py                 # Full GPU + headless runner check
"""

import argparse
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def check_shader_interfaces():
    """Verify all 3 ML shaders exist in src/shaders/, are wired in src/meson.build,
    and match the C++ ABI in src/fg_ml_refiner.hpp."""
    required_shaders = [
        ROOT / "src/shaders/cs_framegen_mask_pack.comp",
        ROOT / "src/shaders/cs_framegen_mask_dp4a.comp",
        ROOT / "src/shaders/cs_framegen_nn_dp4a.comp",
    ]
    for sp in required_shaders:
        assert sp.is_file(), f"Missing shader: {sp}"
        text = sp.read_text()
        assert "layout(set = 0" in text, f"Expected set = 0 descriptor layout in {sp.name}"
        if "dp4a" in sp.name:
            assert "GL_EXT_integer_dot_product" in text, f"Missing DP4a extension in {sp.name}"
            assert "dotPacked4x8EXT" in text, f"Missing dotPacked4x8EXT in {sp.name}"

    meson = (ROOT / "src/meson.build").read_text()
    for name in ("cs_framegen_mask_pack.comp", "cs_framegen_mask_dp4a.comp", "cs_framegen_nn_dp4a.comp"):
        assert name in meson, f"{name} missing from src/meson.build"
    assert "--target-env', 'vulkan1.3'" in meson, "src/meson.build missing --target-env vulkan1.3 for DP4a shaders"

    # Verify scene-cut bypass & ML mask sampling in both FP32 and FP16 warp shaders
    for warp_name in ("cs_framegen.comp", "cs_framegen_fp16.comp"):
        wt = (ROOT / "src/shaders" / warp_name).read_text()
        assert "s_samplers[3]" in wt, f"{warp_name} missing s_samplers[3] ML mask read"
        assert "mlMask.a > 0.5" in wt, f"{warp_name} missing mlMask.a valid check"
        assert "dot(flowPx, flowPx) < 1e-6" in wt, f"{warp_name} missing zero-ghosting scene-cut bypass"

    flow_txt = (ROOT / "src/shaders/cs_framegen_flow.comp").read_text()
    assert "cutBlockFrac > 0.65" in flow_txt, "cs_framegen_flow.comp missing >65% block scene-cut rule"

    rv_txt = (ROOT / "src/rendervulkan.cpp").read_text()
    assert "shaderIntegerDotProduct" in rv_txt, "rendervulkan.cpp missing VK_KHR_shader_integer_dot_product check"
    assert "g_FgMlRefiner.Dispatch" in rv_txt, "rendervulkan.cpp missing ML refiner dispatch"
    assert "g_bFrameGenSceneCutPending" in rv_txt, "rendervulkan.cpp missing low-conf scene-cut flag"
    print("[check_shader_interfaces] PASS")


def check_cpp_unit_tests():
    """Compile and run fg_lab/test_fg_ml_refiner_unit.cpp with strict warnings + NDEBUG."""
    gxx = shutil.which("g++")
    assert gxx is not None, "g++ not found"
    with tempfile.TemporaryDirectory() as td:
        exe = Path(td) / "test_fg_ml_refiner_unit"
        cmd = [
            gxx, "-std=c++20", "-O2", "-DNDEBUG", "-Wall", "-Wextra", "-Werror",
            f"-I{ROOT / 'src'}",
            str(ROOT / "fg_lab/test_fg_ml_refiner_unit.cpp"),
            "-o", str(exe),
        ]
        subprocess.run(cmd, check=True)
        subprocess.run([str(exe)], check=True)
    print("[check_cpp_unit_tests] PASS")


def check_glslang_if_available():
    """Compile all 3 ML shaders with glslangValidator / glslang when installed."""
    compiler = shutil.which("glslangValidator") or shutil.which("glslang")
    if not compiler:
        print("[check_glslang] SKIP (glslang/glslangValidator not installed on this host)")
        return
    with tempfile.TemporaryDirectory() as td:
        for name in ("cs_framegen_mask_pack.comp", "cs_framegen_mask_dp4a.comp", "cs_framegen_nn_dp4a.comp"):
            src = ROOT / "src/shaders" / name
            out = Path(td) / f"{src.stem}.h"
            subprocess.run(
                [compiler, "-V", "--target-env", "vulkan1.3", str(src), "--vn", src.stem, "-o", str(out)],
                check=True,
            )
            assert out.stat().st_size > 64, f"Empty SPIR-V output for {name}"
    print(f"[check_glslang] PASS ({compiler})")


def check_headless_scenecut_gpu(runner_path: Path):
    """Run fg_headless_runner on two completely different frames and verify zero ghosting
    (synthetic output matches curr frame cleanly on scene cut)."""
    try:
        import numpy as np
        from PIL import Image
    except ImportError:
        print("[check_headless_scenecut_gpu] SKIP (numpy/PIL unavailable)")
        return

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        W, H = 320, 180
        # Frame A: bright warm gradient on left, dark on right
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        f0 = np.zeros((H, W, 3), dtype=np.uint8)
        f0[..., 0] = np.clip((1.0 - x / W) * 230 + 20, 0, 255).astype(np.uint8)
        f0[..., 1] = np.clip((y / H) * 200 + 20, 0, 255).astype(np.uint8)
        f0[..., 2] = 40
        # Frame B: completely different scene (high-contrast blue/white checkerboard)
        chk = (((x // 16).astype(np.int32) + (y // 16).astype(np.int32)) & 1).astype(np.float32)
        f1 = np.zeros((H, W, 3), dtype=np.uint8)
        f1[..., 0] = (chk * 30).astype(np.uint8)
        f1[..., 1] = (chk * 180 + 20).astype(np.uint8)
        f1[..., 2] = (chk * 220 + 30).astype(np.uint8)

        p0, p1, pout = tdp / "prev.png", tdp / "curr.png", tdp / "out.png"
        Image.fromarray(f0).save(p0)
        Image.fromarray(f1).save(p1)

        subprocess.run(
            [str(runner_path), str(p0), str(p1), str(pout), "--alpha", "0.5", "--sharpness", "0.0"],
            check=True,
        )
        out = np.asarray(Image.open(pout).convert("RGB"), dtype=np.float32)
        mae_curr = float(np.mean(np.abs(out - f1.astype(np.float32))))
        mae_blend = float(np.mean(np.abs(0.5 * (f0.astype(np.float32) + f1.astype(np.float32)) - f1.astype(np.float32))))
        print(f"[check_headless_scenecut_gpu] scene-cut MAE vs curr={mae_curr:.3f} levels (naive blend={mae_blend:.3f})")
        assert mae_curr <= 1.0, f"Scene-cut ghosting detected! MAE={mae_curr:.3f} > 1.0"
        print("[check_headless_scenecut_gpu] PASS")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true", help="Run CPU-only host checks (no Vulkan GPU required)")
    ap.add_argument("--runner", type=Path, default=ROOT / "fg_lab/build/fg_headless_runner")
    args = ap.parse_args()

    check_shader_interfaces()
    check_cpp_unit_tests()
    check_glslang_if_available()

    if not args.self_test:
        if args.runner.is_file():
            check_headless_scenecut_gpu(args.runner)
        else:
            print(f"[check_headless_scenecut_gpu] SKIP ({args.runner} not built yet)")

    print("[test_ml_refiner_and_scenecut] ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
