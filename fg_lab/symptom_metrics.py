#!/usr/bin/env python3
"""FG-Lab Quality Milestone (Step 1): Perceptual Symptom Metrics for 30->60 Frame Generation.

Measures the concrete perceptual failure modes of 30->60 Hz optical-flow frame generation:
  1. Sharpness ratio       : Laplacian variance of generated frame vs neighboring real frames.
  2. Grain / noise match   : Flat-region Immerkaer (1996) noise sigma ratio (gen vs real).
  3. Ghost energy          : Trail error behind moving edges.
  4. Halo error            : Edge-band error around occlusion boundaries (GPU occl .npy or DIS fwd/bwd fallback).
  5. Temporal pulsing      : 30 Hz Nyquist alternation in sharpness, noise, and brightness across [R0, G0, R1, G1, ...].
  6. HUD stability         : MAE and 95th-percentile pixel jitter inside static HUD rectangles.
  7. Latency estimate      : Analytical 30->60 hold-back model + measured GPU compute ms (explicitly labeled ESTIMATE).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import cv2
import numpy as np


_IMMERKAER_KERNEL = np.array(
    [[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]], dtype=np.float32
)


def to_rgb_f32(img: np.ndarray) -> np.ndarray:
    """Convert BGR/BGRA uint8 or float image to RGB float32 in [0, 255]."""
    if img.ndim == 2:
        rgb = np.stack([img, img, img], axis=-1)
    elif img.shape[2] >= 3:
        rgb = img[:, :, :3][:, :, ::-1]  # BGR(A) -> RGB
    else:
        raise ValueError(f"Unsupported image shape: {img.shape}")
    return rgb.astype(np.float32)


def rgb_to_luma(rgb_f32: np.ndarray) -> np.ndarray:
    """Rec.709 luma in [0, 255]."""
    return (
        0.2126 * rgb_f32[:, :, 0]
        + 0.7152 * rgb_f32[:, :, 1]
        + 0.0722 * rgb_f32[:, :, 2]
    ).astype(np.float32)


def psnr_db(pred_bgr: np.ndarray, gt_bgr: np.ndarray) -> float:
    a = to_rgb_f32(pred_bgr)
    b = to_rgb_f32(gt_bgr)
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * math.log10((255.0 * 255.0) / mse))


def ssim_luma(pred_bgr: np.ndarray, gt_bgr: np.ndarray) -> float:
    y1 = rgb_to_luma(to_rgb_f32(pred_bgr))
    y2 = rgb_to_luma(to_rgb_f32(gt_bgr))
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu1 = cv2.GaussianBlur(y1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(y2, (11, 11), 1.5)
    s1_sq = cv2.GaussianBlur(y1 * y1, (11, 11), 1.5) - mu1 * mu1
    s2_sq = cv2.GaussianBlur(y2 * y2, (11, 11), 1.5) - mu2 * mu2
    s12 = cv2.GaussianBlur(y1 * y2, (11, 11), 1.5) - mu1 * mu2
    num = (2.0 * mu1 * mu2 + c1) * (2.0 * s12 + c2)
    den = (mu1 * mu1 + mu2 * mu2 + c1) * (s1_sq + s2_sq + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def laplacian_variance(bgr: np.ndarray) -> float:
    """Sharpness metric: variance of 3x3 Laplacian on Rec.709 luma."""
    y = rgb_to_luma(to_rgb_f32(bgr))
    lap = cv2.Laplacian(y, cv2.CV_32F, ksize=3)
    return float(np.var(lap))


def sharpness_ratio(
    prev_bgr: np.ndarray,
    curr_bgr: np.ndarray,
    gen_bgr: np.ndarray,
    gt_bgr: np.ndarray | None = None,
) -> dict[str, float]:
    """Ratio of generated Laplacian variance to neighboring real frames (1.0 = exact match)."""
    s_prev = laplacian_variance(prev_bgr)
    s_curr = laplacian_variance(curr_bgr)
    s_gen = laplacian_variance(gen_bgr)
    s_real = 0.5 * (s_prev + s_curr)
    ratio = s_gen / max(s_real, 1e-6)
    out = {
        "sharpness_real": s_real,
        "sharpness_gen": s_gen,
        "sharpness_ratio": float(ratio),
    }
    if gt_bgr is not None:
        s_gt = laplacian_variance(gt_bgr)
        out["sharpness_gt"] = s_gt
        out["sharpness_ratio_vs_gt"] = float(s_gen / max(s_gt, 1e-6))
    return out


def estimate_noise_sigma(bgr: np.ndarray) -> float:
    """Immerkaer (1996) noise std-dev estimator in [0, 255] restricted to low-gradient regions."""
    y = rgb_to_luma(to_rgb_f32(bgr))
    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    # Exclude top 50% gradient pixels so structural edges do not bias grain estimate
    thresh = float(np.percentile(grad, 50.0))
    flat_mask = grad <= max(thresh, 1e-3)
    resp = np.abs(cv2.filter2D(y, cv2.CV_32F, _IMMERKAER_KERNEL))
    # Remove 1px border to avoid reflection artifacts
    flat_inner = flat_mask[1:-1, 1:-1]
    resp_inner = resp[1:-1, 1:-1]
    vals = resp_inner[flat_inner] if np.any(flat_inner) else resp_inner
    sigma = math.sqrt(math.pi / 2.0) * (1.0 / 6.0) * float(np.mean(vals))
    return float(sigma)


def grain_match(
    prev_bgr: np.ndarray, curr_bgr: np.ndarray, gen_bgr: np.ndarray
) -> dict[str, float]:
    """Compare grain/noise level of generated frame against neighboring real frames (1.0 = exact match)."""
    n_prev = estimate_noise_sigma(prev_bgr)
    n_curr = estimate_noise_sigma(curr_bgr)
    n_gen = estimate_noise_sigma(gen_bgr)
    n_real = 0.5 * (n_prev + n_curr)
    return {
        "noise_sigma_real": n_real,
        "noise_sigma_gen": n_gen,
        "grain_ratio": float(n_gen / max(n_real, 1e-4)),
        "grain_abs_diff": float(abs(n_gen - n_real)),
    }


def _moving_edge_band(prev_y: np.ndarray, curr_y: np.ndarray) -> np.ndarray:
    """Binary mask of the trail band around moving edges."""
    temp_diff = np.abs(curr_y - prev_y)
    moving = temp_diff > 15.0  # ~0.06 in [0, 1]

    def edge_mag(y: np.ndarray) -> np.ndarray:
        gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
        return np.hypot(gx, gy)

    edges = np.maximum(edge_mag(prev_y), edge_mag(curr_y))
    edge_thresh = max(35.0, float(np.percentile(edges, 80.0)))
    strong_edges = (edges >= edge_thresh).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    edge_band = cv2.dilate(strong_edges, kernel) > 0
    return moving & edge_band


def ghost_energy(
    prev_bgr: np.ndarray,
    curr_bgr: np.ndarray,
    gen_bgr: np.ndarray,
    gt_bgr: np.ndarray | None = None,
) -> dict[str, float]:
    """Trail error behind moving edges (in [0, 255] MAE units; lower is better)."""
    prev_rgb = to_rgb_f32(prev_bgr)
    curr_rgb = to_rgb_f32(curr_bgr)
    gen_rgb = to_rgb_f32(gen_bgr)
    band = _moving_edge_band(rgb_to_luma(prev_rgb), rgb_to_luma(curr_rgb))
    band_frac = float(np.mean(band))

    if not np.any(band):
        return {"ghost_energy": 0.0, "ghost_band_frac": 0.0}

    if gt_bgr is not None:
        gt_rgb = to_rgb_f32(gt_bgr)
        err = np.mean(np.abs(gen_rgb - gt_rgb), axis=-1)
        return {
            "ghost_energy": float(np.mean(err[band])),
            "ghost_band_frac": band_frac,
        }

    # Reference-free fallback: detect unphysical mid-blend ghosting where gen sits strictly between
    # prev and curr across a moving edge instead of committing to either foreground or background.
    lo = np.minimum(prev_rgb, curr_rgb)
    hi = np.maximum(prev_rgb, curr_rgb)
    span = np.maximum(hi - lo, 1e-3)
    pos = np.clip((gen_rgb - lo) / span, 0.0, 1.0)
    # 0 at endpoints (sharp foreground/background), peaks at 0.5 (double-exposure blend ghost)
    mid_ghost = (1.0 - 2.0 * np.abs(pos - 0.5)) * span
    ghost_map = np.mean(mid_ghost, axis=-1)
    return {
        "ghost_energy": float(np.mean(ghost_map[band])),
        "ghost_band_frac": band_frac,
    }


def _occlusion_band_from_dis(prev_y: np.ndarray, curr_y: np.ndarray) -> np.ndarray:
    """Compute occlusion boundary band via forward-backward OpenCV DIS optical flow."""
    p8 = np.clip(prev_y, 0, 255).astype(np.uint8)
    c8 = np.clip(curr_y, 0, 255).astype(np.uint8)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    fwd = dis.calc(p8, c8, None)
    bwd = dis.calc(c8, p8, None)

    h, w = prev_y.shape
    grid_y, grid_x = np.mgrid[0:h, 0:w].astype(np.float32)
    wx = np.clip(grid_x + fwd[:, :, 0], 0.0, w - 1.0)
    wy = np.clip(grid_y + fwd[:, :, 1], 0.0, h - 1.0)
    bwd_warped = cv2.remap(bwd, wx, wy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    fb_err = np.hypot(fwd[:, :, 0] + bwd_warped[:, :, 0], fwd[:, :, 1] + bwd_warped[:, :, 1])
    occl = (fb_err > 1.5).astype(np.uint8)
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k_ero = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    band = (cv2.dilate(occl, k_dil) > 0) & ~(cv2.erode(occl, k_ero) > 0)
    return band | (occl > 0)


def halo_error(
    prev_bgr: np.ndarray,
    curr_bgr: np.ndarray,
    gen_bgr: np.ndarray,
    gt_bgr: np.ndarray | None = None,
    flow_conf_occl: np.ndarray | None = None,
) -> dict[str, float]:
    """Edge-band error around occlusion boundaries (in [0, 255] MAE units; lower is better)."""
    prev_rgb = to_rgb_f32(prev_bgr)
    curr_rgb = to_rgb_f32(curr_bgr)
    gen_rgb = to_rgb_f32(gen_bgr)
    h, w = gen_rgb.shape[:2]

    if flow_conf_occl is not None and flow_conf_occl.ndim == 3 and flow_conf_occl.shape[2] >= 4:
        occl_small = flow_conf_occl[:, :, 3].astype(np.float32)
        occl_full = cv2.resize(occl_small, (w, h), interpolation=cv2.INTER_LINEAR)
        occl_mask = (occl_full > 0.25).astype(np.uint8)
        k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        band = cv2.dilate(occl_mask, k_dil) > 0
        source = "gpu_occl"
    else:
        band = _occlusion_band_from_dis(rgb_to_luma(prev_rgb), rgb_to_luma(curr_rgb))
        source = "dis_fb"

    band_frac = float(np.mean(band))
    if not np.any(band):
        return {"halo_error": 0.0, "halo_band_frac": 0.0, "halo_mask_source": source}

    if gt_bgr is not None:
        gt_rgb = to_rgb_f32(gt_bgr)
        err = np.mean(np.abs(gen_rgb - gt_rgb), axis=-1)
        return {
            "halo_error": float(np.mean(err[band])),
            "halo_band_frac": band_frac,
            "halo_mask_source": source,
        }

    # Reference-free fallback: overshoot outside local 3x3 [min, max] envelope of prev & curr
    k3 = np.ones((3, 3), dtype=np.uint8)
    lo = np.minimum(cv2.erode(prev_rgb, k3), cv2.erode(curr_rgb, k3))
    hi = np.maximum(cv2.dilate(prev_rgb, k3), cv2.dilate(curr_rgb, k3))
    overshoot = np.maximum(0.0, lo - gen_rgb) + np.maximum(0.0, gen_rgb - hi)
    return {
        "halo_error": float(np.mean(np.mean(overshoot, axis=-1)[band])),
        "halo_band_frac": band_frac,
        "halo_mask_source": source,
    }


def _nyquist_power_ratio(series: Sequence[float]) -> float:
    """Fraction of AC signal energy concentrated at the 30 Hz alternating Nyquist frequency (-1)^k."""
    arr = np.asarray(series, dtype=np.float64)
    if arr.size < 3:
        return 0.0
    ac = arr - np.mean(arr)
    total_energy = float(np.sum(ac * ac))
    if total_energy <= 1e-12:
        return 0.0
    alt = np.where((np.arange(arr.size) % 2) == 0, 1.0, -1.0)
    alt = alt - np.mean(alt)
    alt_norm = float(np.sum(alt * alt))
    if alt_norm <= 1e-12:
        return 0.0
    proj = float(np.dot(ac, alt)) ** 2 / alt_norm
    return float(np.clip(proj / total_energy, 0.0, 1.0))


def temporal_pulsing(
    real_frames: Sequence[np.ndarray], gen_frames: Sequence[np.ndarray]
) -> dict[str, float]:
    """Measure 30 Hz alternation in sharpness, noise, and brightness across [R0, G0, R1, G1, ..., Rn]."""
    if len(real_frames) != len(gen_frames) + 1 or len(gen_frames) == 0:
        raise ValueError(
            f"Expected len(real_frames) == len(gen_frames) + 1 (got {len(real_frames)} real, {len(gen_frames)} gen)"
        )

    r_sharp = [laplacian_variance(f) for f in real_frames]
    g_sharp = [laplacian_variance(f) for f in gen_frames]
    r_noise = [estimate_noise_sigma(f) for f in real_frames]
    g_noise = [estimate_noise_sigma(f) for f in gen_frames]
    r_luma = [float(np.mean(rgb_to_luma(to_rgb_f32(f)))) for f in real_frames]
    g_luma = [float(np.mean(rgb_to_luma(to_rgb_f32(f)))) for f in gen_frames]

    # Interleaved 60 Hz display stream: R0, G0, R1, G1, ..., Rn
    def interleave(rs: list[float], gs: list[float]) -> list[float]:
        seq: list[float] = []
        for i, g in enumerate(gs):
            seq.append(rs[i])
            seq.append(g)
        seq.append(rs[-1])
        return seq

    sharp_seq = interleave(r_sharp, g_sharp)
    noise_seq = interleave(r_noise, g_noise)
    luma_seq = interleave(r_luma, g_luma)

    pulse_sharp = float(
        np.mean(
            [
                abs(g_sharp[i] - 0.5 * (r_sharp[i] + r_sharp[i + 1]))
                / max(0.5 * (r_sharp[i] + r_sharp[i + 1]), 1e-6)
                for i in range(len(gen_frames))
            ]
        )
    )
    pulse_noise = float(
        np.mean(
            [
                abs(g_noise[i] - 0.5 * (r_noise[i] + r_noise[i + 1]))
                / max(0.5 * (r_noise[i] + r_noise[i + 1]), 1e-4)
                for i in range(len(gen_frames))
            ]
        )
    )
    pulse_bright = float(
        np.mean(
            [
                abs(g_luma[i] - 0.5 * (r_luma[i] + r_luma[i + 1]))
                for i in range(len(gen_frames))
            ]
        )
    )

    return {
        "pulse_sharpness_rel": pulse_sharp,
        "pulse_noise_rel": pulse_noise,
        "pulse_brightness_luma": pulse_bright,
        "nyquist_sharpness_power": _nyquist_power_ratio(sharp_seq),
        "nyquist_noise_power": _nyquist_power_ratio(noise_seq),
        "nyquist_brightness_power": _nyquist_power_ratio(luma_seq),
    }


def hud_stability(
    curr_bgr: np.ndarray,
    gen_bgr: np.ndarray,
    hud_rects: Sequence[Sequence[float]],
    gt_bgr: np.ndarray | None = None,
) -> dict[str, float]:
    """Evaluate static HUD MAE and 95th-percentile pixel jitter inside normalized [x,y,w,h] rects."""
    if not hud_rects:
        return {"hud_mae": float("nan"), "hud_jitter_p95": float("nan")}

    ref_rgb = to_rgb_f32(gt_bgr if gt_bgr is not None else curr_bgr)
    gen_rgb = to_rgb_f32(gen_bgr)
    h, w = gen_rgb.shape[:2]

    diffs = []
    for rect in hud_rects:
        rx, ry, rw, rh = [float(v) for v in rect]
        if rx <= 1.0 and ry <= 1.0 and rw <= 1.0 and rh <= 1.0:
            x0, y0 = int(round(rx * w)), int(round(ry * h))
            x1, y1 = int(round((rx + rw) * w)), int(round((ry + rh) * h))
        else:
            x0, y0, x1, y1 = int(round(rx)), int(round(ry)), int(round(rx + rw)), int(round(ry + rh))
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        if x1 > x0 and y1 > y0:
            d = np.mean(np.abs(gen_rgb[y0:y1, x0:x1] - ref_rgb[y0:y1, x0:x1]), axis=-1)
            diffs.append(d.reshape(-1))

    if not diffs:
        return {"hud_mae": float("nan"), "hud_jitter_p95": float("nan")}

    all_d = np.concatenate(diffs)
    return {
        "hud_mae": float(np.mean(all_d)),
        "hud_jitter_p95": float(np.percentile(all_d, 95.0)),
    }


def latency_estimate_ms(base_fps: float, gpu_total_ms: float) -> dict[str, Any]:
    """Analytical 30->60 added latency model (clearly tagged ESTIMATE; gpu_total_ms is measured)."""
    frame_period_ms = 1000.0 / max(base_fps, 1.0)
    return {
        "base_fps": float(base_fps),
        "gpu_total_ms_measured": float(gpu_total_ms),
        "added_latency_low_lat_ms_estimate": float(0.5 * frame_period_ms + gpu_total_ms),
        "added_latency_buffered_ms_estimate": float(1.0 * frame_period_ms + gpu_total_ms),
        "latency_note": "ESTIMATE (analytical hold-back model + measured GPU compute ms)",
    }



def _median_dis_step(a_bgr: np.ndarray, b_bgr: np.ndarray) -> tuple[float, float]:
    """Fast median optical-flow displacement (dx, dy) in pixels between two consecutive frames."""
    ya = np.clip(rgb_to_luma(to_rgb_f32(a_bgr)), 0, 255).astype(np.uint8)
    yb = np.clip(rgb_to_luma(to_rgb_f32(b_bgr)), 0, 255).astype(np.uint8)
    h, w = ya.shape
    scale = 1.0
    if w > 320:
        scale = w / 320.0
        ya = cv2.resize(ya, (320, max(16, int(round(h / scale)))), interpolation=cv2.INTER_AREA)
        yb = cv2.resize(yb, (320, max(16, int(round(h / scale)))), interpolation=cv2.INTER_AREA)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    flow = dis.calc(ya, yb, None)
    dx = float(np.median(flow[:, :, 0])) * scale
    dy = float(np.median(flow[:, :, 1])) * scale
    return (dx, dy)


def turn_judder(
    real_frames: Sequence[np.ndarray],
    gen_frames: Sequence[np.ndarray],
    gt_frames: Sequence[np.ndarray] | None = None,
) -> dict[str, float]:
    """Measure smoothness of generated camera-turn motion vs ground truth (lower is smoother).

    Constructs the 60 Hz display stream [R0, G0, R1, G1, ..., Rn] and computes:
      - turn_step_alternation: 0..1 reference-free judder (0 = even 50/50 motion split; 1 = duplicate/skip stutter).
      - turn_judder_px       : mean |v_disp - v_gt| in px/frame across all 60 Hz steps (when gt_frames given).
      - turn_judder_ratio    : turn_judder_px / (mean |v_gt| + eps).
    """
    n = len(gen_frames)
    if len(real_frames) != n + 1 or n == 0:
        raise ValueError("turn_judder expects len(real_frames) == len(gen_frames) + 1")

    disp_stream: list[np.ndarray] = []
    for i in range(n):
        disp_stream.append(real_frames[i])
        disp_stream.append(gen_frames[i])
    disp_stream.append(real_frames[-1])

    v_disp = [_median_dis_step(disp_stream[k], disp_stream[k + 1]) for k in range(len(disp_stream) - 1)]

    # Reference-free 30 Hz step-size alternation across each (R_i -> G_i, G_i -> R_{i+1}) pair
    alts = []
    for i in range(n):
        m1 = math.hypot(*v_disp[2 * i])
        m2 = math.hypot(*v_disp[2 * i + 1])
        denom = m1 + m2
        if denom > 0.25:
            alts.append(abs(m1 - m2) / denom)
    step_alt = float(np.mean(alts)) if alts else 0.0

    out: dict[str, float] = {
        "turn_step_alternation": step_alt,
        "turn_judder_px": float("nan"),
        "turn_judder_ratio": float("nan"),
    }

    if gt_frames is not None and len(gt_frames) == n:
        gt_stream: list[np.ndarray] = []
        for i in range(n):
            gt_stream.append(real_frames[i])
            gt_stream.append(gt_frames[i])
        gt_stream.append(real_frames[-1])
        v_gt = [_median_dis_step(gt_stream[k], gt_stream[k + 1]) for k in range(len(gt_stream) - 1)]
        errs = [math.hypot(vd[0] - vg[0], vd[1] - vg[1]) for vd, vg in zip(v_disp, v_gt)]
        gt_mags = [math.hypot(vg[0], vg[1]) for vg in v_gt]
        j_px = float(np.mean(errs))
        mean_gt = float(np.mean(gt_mags))
        out["turn_judder_px"] = j_px
        out["turn_judder_ratio"] = float(j_px / max(mean_gt, 1e-3))

    return out


def evaluate_sequence_symptoms(
    real_frames: Sequence[np.ndarray],
    gen_frames: Sequence[np.ndarray],
    gt_frames: Sequence[np.ndarray] | None = None,
    flow_occl_arrays: Sequence[np.ndarray | None] | None = None,
    hud_rects: Sequence[Sequence[float]] = (),
    base_fps: float = 30.0,
    gpu_total_ms: float = 0.0,
) -> dict[str, Any]:
    """Compute all Step 1 symptom metrics for a single sequence."""
    n = len(gen_frames)
    if len(real_frames) != n + 1:
        raise ValueError(f"Expected {n + 1} real frames for {n} generated frames, got {len(real_frames)}")

    per_frame: list[dict[str, Any]] = []
    for i in range(n):
        gt = gt_frames[i] if (gt_frames is not None and i < len(gt_frames)) else None
        fco = flow_occl_arrays[i] if (flow_occl_arrays is not None and i < len(flow_occl_arrays)) else None
        row: dict[str, Any] = {"pair_idx": i}
        row.update(sharpness_ratio(real_frames[i], real_frames[i + 1], gen_frames[i], gt))
        row.update(grain_match(real_frames[i], real_frames[i + 1], gen_frames[i]))
        row.update(ghost_energy(real_frames[i], real_frames[i + 1], gen_frames[i], gt))
        row.update(halo_error(real_frames[i], real_frames[i + 1], gen_frames[i], gt, fco))
        row.update(hud_stability(real_frames[i + 1], gen_frames[i], hud_rects, gt))
        if gt is not None:
            row["psnr_db"] = psnr_db(gen_frames[i], gt)
            row["ssim"] = ssim_luma(gen_frames[i], gt)
        per_frame.append(row)

    def mean_key(k: str) -> float:
        vals = [float(r[k]) for r in per_frame if k in r and not math.isnan(float(r[k]))]
        return float(np.mean(vals)) if vals else float("nan")

    summary: dict[str, Any] = {
        "num_pairs": n,
        "sharpness_ratio": mean_key("sharpness_ratio"),
        "grain_ratio": mean_key("grain_ratio"),
        "grain_abs_diff": mean_key("grain_abs_diff"),
        "ghost_energy": mean_key("ghost_energy"),
        "halo_error": mean_key("halo_error"),
        "hud_mae": mean_key("hud_mae"),
        "hud_jitter_p95": mean_key("hud_jitter_p95"),
        "psnr_db": mean_key("psnr_db"),
        "ssim": mean_key("ssim"),
    }
    summary.update(temporal_pulsing(real_frames, gen_frames))
    summary.update(turn_judder(real_frames, gen_frames, gt_frames))
    summary.update(latency_estimate_ms(base_fps, gpu_total_ms))
    return {"summary": summary, "per_frame": per_frame}
