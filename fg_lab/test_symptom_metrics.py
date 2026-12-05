#!/usr/bin/env python3
"""Unit tests for FG-Lab Quality Milestone Step 1 (symptom_metrics.py + smoke pipeline).

Verifies every symptom metric against analytically known synthetic signals on CPU:
  1. Sharpness ratio (blur vs identity)
  2. Grain/noise match (denoised vs matching Gaussian grain)
  3. Ghost energy (50/50 blend trail vs clean midpoint GT, both GT-backed & ref-free)
  4. Halo error (occlusion ring overshoot vs clean GT, both GPU occl .npy & DIS fallback)
  5. Temporal pulsing (30 Hz sharp/blur & bright/dark alternation -> Nyquist power > 0.8)
  6. HUD stability (locked HUD == 0 vs shifted HUD > 10)
  7. Latency estimate formula (analytical 30->60 model + GPU ms)
  8. End-to-end smoke dataset builder + eval_symptoms.py CPU baselines (duplicate, blend)
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import cv2
import numpy as np

from build_quality_smoke import build_smoke_dataset
from eval_symptoms import evaluate_manifest, write_outputs
from symptom_metrics import (
    estimate_noise_sigma,
    ghost_energy,
    grain_match,
    halo_error,
    hud_stability,
    latency_estimate_ms,
    sharpness_ratio,
    temporal_pulsing,
)


def _base_textured(w: int = 256, h: int = 160, shift: int = 0) -> np.ndarray:
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    tx = 2.0 * np.pi * (x - shift) / w
    ty = 2.0 * np.pi * y / h
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :, 0] = 90 + 50 * np.sin(18.0 * tx) * np.cos(12.0 * ty)
    img[:, :, 1] = 100 + 55 * np.cos(16.0 * tx + 10.0 * ty)
    img[:, :, 2] = 110 + 45 * np.sin(20.0 * tx - 14.0 * ty)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_sharpness_ratio() -> None:
    a = _base_textured(shift=0)
    b = _base_textured(shift=4)
    blur = cv2.GaussianBlur(b, (7, 7), 1.8)
    r_same = sharpness_ratio(a, b, b)
    r_blur = sharpness_ratio(a, b, blur)
    assert abs(r_same["sharpness_ratio"] - 1.0) < 0.05, r_same
    assert r_blur["sharpness_ratio"] < 0.50, r_blur
    print(f"[PASS] sharpness_ratio: identical={r_same['sharpness_ratio']:.3f}, blurred={r_blur['sharpness_ratio']:.3f}")


def test_grain_match() -> None:
    rng = np.random.default_rng(7)
    base = np.full((160, 256, 3), 120.0, dtype=np.float32)
    # Add a single vertical edge so flat-region masking is exercised
    base[:, 128:, :] = 160.0
    p = np.clip(base + rng.normal(0.0, 8.0, base.shape), 0, 255).astype(np.uint8)
    c = np.clip(base + rng.normal(0.0, 8.0, base.shape), 0, 255).astype(np.uint8)
    g_match = np.clip(base + rng.normal(0.0, 8.0, base.shape), 0, 255).astype(np.uint8)
    g_clean = base.astype(np.uint8)

    sig = estimate_noise_sigma(p)
    exp_sig = 8.0 * math.sqrt(0.2126**2 + 0.7152**2 + 0.0722**2)  # ~5.997 in Rec.709 luma
    assert abs(sig - exp_sig) < 0.6, f"Expected luma sigma ~ {exp_sig:.2f}, got {sig:.2f}"
    gm_ok = grain_match(p, c, g_match)
    gm_lo = grain_match(p, c, g_clean)
    assert 0.85 < gm_ok["grain_ratio"] < 1.15, gm_ok
    assert gm_lo["grain_ratio"] < 0.20, gm_lo
    print(f"[PASS] grain_match: sigma={sig:.2f}, match_ratio={gm_ok['grain_ratio']:.3f}, clean_ratio={gm_lo['grain_ratio']:.3f}")


def test_ghost_energy() -> None:
    def make_box(cx: int) -> np.ndarray:
        im = np.full((160, 256, 3), 40, dtype=np.uint8)
        cv2.rectangle(im, (cx, 40), (cx + 48, 120), (235, 235, 235), -1)
        return im

    prev = make_box(60)
    gt = make_box(76)
    curr = make_box(92)
    blend_ghost = ((prev.astype(np.float32) + curr.astype(np.float32)) * 0.5).astype(np.uint8)

    g_clean = ghost_energy(prev, curr, gt, gt)
    g_bad = ghost_energy(prev, curr, blend_ghost, gt)
    g_noref = ghost_energy(prev, curr, blend_ghost, None)
    assert g_clean["ghost_energy"] < 1e-4, g_clean
    assert g_bad["ghost_energy"] > 30.0, g_bad
    assert g_noref["ghost_energy"] > 30.0, g_noref
    print(f"[PASS] ghost_energy: clean={g_clean['ghost_energy']:.2f}, ghost_gt={g_bad['ghost_energy']:.2f}, ghost_noref={g_noref['ghost_energy']:.2f}")


def test_halo_error() -> None:
    def make_scene(px: int) -> np.ndarray:
        im = _base_textured(shift=0)
        cv2.rectangle(im, (px, 20), (px + 40, 140), (30, 30, 230), -1)
        return im

    prev = make_scene(80)
    gt = make_scene(96)
    curr = make_scene(112)
    haloed = gt.copy()
    # Paint bright magenta halo along disocclusion edge
    cv2.rectangle(haloed, (78, 20), (96, 140), (255, 0, 255), -1)

    occl_arr = np.zeros((40, 64, 4), dtype=np.float16)
    occl_arr[5:35, 19:25, 3] = np.float16(0.95)

    h_clean_gpu = halo_error(prev, curr, gt, gt, occl_arr)
    h_bad_gpu = halo_error(prev, curr, haloed, gt, occl_arr)
    h_bad_dis = halo_error(prev, curr, haloed, gt, None)
    assert h_clean_gpu["halo_error"] < 1e-4 and h_clean_gpu["halo_mask_source"] == "gpu_occl"
    assert h_bad_gpu["halo_error"] > 40.0, h_bad_gpu
    assert h_bad_dis["halo_error"] > 15.0 and h_bad_dis["halo_mask_source"] == "dis_fb", h_bad_dis
    print(f"[PASS] halo_error: clean={h_clean_gpu['halo_error']:.2f}, gpu_mask={h_bad_gpu['halo_error']:.2f}, dis_mask={h_bad_dis['halo_error']:.2f}")


def test_temporal_pulsing() -> None:
    rng = np.random.default_rng(19)
    real = [
        np.clip(_base_textured(shift=i * 2).astype(np.float32) + rng.normal(0, 5.0, (160, 256, 3)), 0, 255).astype(np.uint8)
        for i in range(5)
    ]
    # Steady sequence (copy of real) vs 30 Hz pulsing sequence (blurred, denoised, and +14 luma brighter)
    gen_steady = [r.copy() for r in real[:-1]]
    gen_pulse = [
        np.clip(cv2.GaussianBlur(r, (7, 7), 1.8).astype(np.float32) + 14.0, 0, 255).astype(np.uint8)
        for r in real[:-1]
    ]
    p_steady = temporal_pulsing(real, gen_steady)
    p_bad = temporal_pulsing(real, gen_pulse)
    assert p_steady["pulse_sharpness_rel"] < 0.05, p_steady
    assert p_bad["pulse_sharpness_rel"] > 0.50 and p_bad["nyquist_sharpness_power"] > 0.85, p_bad
    assert p_bad["pulse_noise_rel"] > 0.40 and p_bad["nyquist_noise_power"] > 0.85, p_bad
    assert p_bad["pulse_brightness_luma"] > 10.0 and p_bad["nyquist_brightness_power"] > 0.85, p_bad
    print(
        f"[PASS] temporal_pulsing: sharp_pulse={p_bad['pulse_sharpness_rel']:.3f} (nyq={p_bad['nyquist_sharpness_power']:.2f}), "
        f"bright_pulse={p_bad['pulse_brightness_luma']:.2f} (nyq={p_bad['nyquist_brightness_power']:.2f})"
    )


def test_hud_and_latency() -> None:
    curr = _base_textured()
    cv2.rectangle(curr, (10, 10), (90, 40), (15, 15, 15), -1)
    cv2.putText(curr, "HUD", (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (250, 250, 250), 2)
    shifted = np.roll(curr, 5, axis=1)
    rects = [[10 / 256, 10 / 160, 80 / 256, 30 / 160]]
    h_ok = hud_stability(curr, curr, rects)
    h_bad = hud_stability(curr, shifted, rects)
    assert h_ok["hud_mae"] == 0.0 and h_ok["hud_jitter_p95"] == 0.0, h_ok
    assert h_bad["hud_mae"] > 15.0 and h_bad["hud_jitter_p95"] > 50.0, h_bad

    lat = latency_estimate_ms(30.0, 2.0)
    assert abs(lat["added_latency_low_lat_ms_estimate"] - (1000.0 / 60.0 + 2.0)) < 1e-3, lat
    assert "ESTIMATE" in lat["latency_note"]
    print(f"[PASS] hud_stability & latency_estimate_ms: hud_bad_mae={h_bad['hud_mae']:.2f}, lat_est={lat['added_latency_low_lat_ms_estimate']:.2f} ms")


def test_smoke_pipeline_cpu_baselines() -> None:
    with tempfile.TemporaryDirectory(prefix="fg_sym_unit_") as td:
        tdir = Path(td)
        mpath = build_smoke_dataset(tdir / "smoke", w=320, h=180, n_frames=5)
        rep = evaluate_manifest(mpath, runner="unused", methods=["duplicate", "blend"], params_path=None, runner_args=[], label="unit_cpu")
        out_dir = tdir / "out"
        write_outputs(rep, out_dir)
        assert (out_dir / "symptoms_report.json").exists()
        assert (out_dir / "symptoms_report.csv").exists()
        assert (out_dir / "symptoms_report.md").exists()
        tags = set(rep["methods"]["blend"]["per_tag"].keys())
        assert tags == {"night-vision", "fast-pan", "HUD", "particles"}, tags
        # Blend must visibly hurt sharpness_ratio and ghost_energy vs duplicate
        assert rep["methods"]["blend"]["overall"]["sharpness_ratio"] < 0.85
        assert rep["methods"]["blend"]["overall"]["ghost_energy"] > 5.0
        # HUD tag must have finite hud_mae
        assert not math.isnan(rep["methods"]["blend"]["per_tag"]["HUD"]["hud_mae"])
    print("[PASS] smoke dataset + eval_symptoms.py CPU baselines + report export (4/4 tags)")


def main() -> int:
    test_sharpness_ratio()
    test_grain_match()
    test_ghost_energy()
    test_halo_error()
    test_temporal_pulsing()
    test_hud_and_latency()
    test_smoke_pipeline_cpu_baselines()
    print("[ALL PASS] Step 1 symptom metrics unit suite complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
