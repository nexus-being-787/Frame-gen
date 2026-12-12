#!/usr/bin/env python3
"""Fast deterministic NumPy QAT INT8 trainer for IntelMaskNet (1/8-res) and
IntelFlowRefineNet (1/4-res) on synthetic parallax + foreground-occlusion + particle scenes.

Uses straight-through INT8 fake quantization matching cs_framegen_mask_dp4a.comp and
cs_framegen_nn_dp4a.comp bit-for-bit, then emits packed INT32 DP4a weights + float32
scales/biases into src/fg_ml_trained_weights.hpp for zero-dependency embedding.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

INPUT_SCALE = 1.0 / 127.0
RELU6_SCALE = 6.0 / 127.0


def im2col_3x3(x: np.ndarray) -> np.ndarray:
    """(N, C, H, W) -> (N, H, W, C*9) with zero padding=1."""
    n, c, h, w = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="constant")
    cols = np.empty((n, h, w, c, 3, 3), dtype=np.float32)
    for ky in range(3):
        for kx in range(3):
            cols[:, :, :, :, ky, kx] = np.transpose(xp[:, :, ky : ky + h, kx : kx + w], (0, 2, 3, 1))
    return cols.reshape(n * h * w, c * 9)


def col2im_3x3(dcols: np.ndarray, shape: tuple[int, int, int, int]) -> np.ndarray:
    """(N*H*W, C*9) -> (N, C, H, W)."""
    n, c, h, w = shape
    dcols = dcols.reshape(n, h, w, c, 3, 3)
    dxp = np.zeros((n, c, h + 2, w + 2), dtype=np.float32)
    for ky in range(3):
        for kx in range(3):
            dxp[:, :, ky : ky + h, kx : kx + w] += np.transpose(dcols[:, :, :, :, ky, kx], (0, 3, 1, 2))
    return dxp[:, :, 1 : 1 + h, 1 : 1 + w]


def quantize_per_channel(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-output-channel symmetric INT8 quantization [-127, 127]."""
    max_abs = np.max(np.abs(w), axis=(1, 2, 3))
    scales = np.maximum(max_abs / 127.0, 1e-6).astype(np.float32)
    q = np.clip(np.round(w / scales[:, None, None, None]), -127, 127).astype(np.int8)
    w_q = q.astype(np.float32) * scales[:, None, None, None]
    return w_q, scales, q


def pack_dp4a_i32(q_w: np.ndarray) -> np.ndarray:
    """Packs (out_ch, in_ch, 3, 3) int8 -> int32 [out_ch, 3, 3, in_ch/4] for dotPacked4x8EXT."""
    oc, ic, kh, kw = q_w.shape
    assert ic % 4 == 0 and oc % 4 == 0 and kh == 3 and kw == 3
    nhwc = np.transpose(q_w, (0, 2, 3, 1)).copy()
    return nhwc.view(np.int32).reshape(-1)


class QConv3x3:
    def __init__(self, in_ch: int, out_ch: int, rng: np.random.Generator, scale: float = 0.15):
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.w = (rng.normal(0.0, scale, size=(out_ch, in_ch, 3, 3))).astype(np.float32)
        self.b = np.zeros((out_ch,), dtype=np.float32)
        # Adam moments
        self.mw = np.zeros_like(self.w)
        self.vw = np.zeros_like(self.w)
        self.mb = np.zeros_like(self.b)
        self.vb = np.zeros_like(self.b)

    def forward(self, x: np.ndarray, act: str = "relu6", skip: np.ndarray | None = None, qat: bool = True) -> np.ndarray:
        self._x_shape = x.shape
        self._cols = im2col_3x3(x)
        w_eff = quantize_per_channel(self.w)[0] if qat else self.w
        self._w_eff = w_eff
        # w_eff: (OC, IC, 3, 3) -> (IC*9, OC)
        w_mat = w_eff.reshape(self.out_ch, -1).T
        y_flat = self._cols @ w_mat + self.b[None, :]
        n, _, h, w = x.shape
        y = np.transpose(y_flat.reshape(n, h, w, self.out_ch), (0, 3, 1, 2))
        if skip is not None:
            y = y + skip
        self._pre_act = y
        self._act = act
        if act == "relu6":
            y = np.clip(y, 0.0, 6.0)
            if qat:
                y = np.clip(np.round(y / RELU6_SCALE), 0.0, 127.0) * RELU6_SCALE
        elif act == "sigmoid":
            y = 1.0 / (1.0 + np.exp(-np.clip(y, -12.0, 12.0)))
        elif act == "tanh2":
            y = 2.0 * np.tanh(y * 0.5)
        self._y = y
        return y

    def backward(self, dy: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        if self._act == "relu6":
            dy = dy * ((self._pre_act > 0.0) & (self._pre_act < 6.0)).astype(np.float32)
        elif self._act == "sigmoid":
            dy = dy * self._y * (1.0 - self._y)
        elif self._act == "tanh2":
            t = np.tanh(self._pre_act * 0.5)
            dy = dy * (1.0 - t * t)

        n, oc, h, w = dy.shape
        dy_flat = np.transpose(dy, (0, 2, 3, 1)).reshape(n * h * w, oc)
        dw_mat = self._cols.T @ dy_flat / float(n * h * w)
        self.gw = dw_mat.T.reshape(self.w.shape)
        self.gb = np.mean(dy_flat, axis=0)

        w_mat = self._w_eff.reshape(self.out_ch, -1)
        dcols = dy_flat @ w_mat
        dx = col2im_3x3(dcols, self._x_shape)
        return dx, dy

    def step(self, lr: float, t: int, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
        self.mw = beta1 * self.mw + (1.0 - beta1) * self.gw
        self.vw = beta2 * self.vw + (1.0 - beta2) * (self.gw * self.gw)
        mw_hat = self.mw / (1.0 - beta1 ** t)
        vw_hat = self.vw / (1.0 - beta2 ** t)
        self.w -= lr * mw_hat / (np.sqrt(vw_hat) + eps)

        self.mb = beta1 * self.mb + (1.0 - beta1) * self.gb
        self.vb = beta2 * self.vb + (1.0 - beta2) * (self.gb * self.gb)
        mb_hat = self.mb / (1.0 - beta1 ** t)
        vb_hat = self.vb / (1.0 - beta2 ** t)
        self.b -= lr * mb_hat / (np.sqrt(vb_hat) + eps)


def make_synthetic_batch(rng: np.random.Generator, batch: int = 8, h: int = 24, w: int = 32):
    """Generates synthetic parallax + fast foreground pillar occlusion + particle-pop 8-ch inputs
    and supervision targets for both IntelMaskNet (conf, occl, blend, valid) and
    IntelFlowRefineNet (dFlowX, dFlowY, dConf, inpaintDir).
    """
    x = np.zeros((batch, 8, h, w), dtype=np.float32)
    t_mask = np.zeros((batch, 4, h, w), dtype=np.float32)
    t_flow = np.zeros((batch, 4, h, w), dtype=np.float32)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for b in range(batch):
        bg_vx = rng.uniform(-3.0, 3.0)
        fg_vx = rng.choice([-1.0, 1.0]) * rng.uniform(8.0, 16.0)
        px0 = int(rng.integers(6, w - 12))
        pw = int(rng.integers(4, 8))

        # Background luma + parallax
        l_prev = 0.45 + 0.25 * np.sin(xx * 0.4 + b) * np.cos(yy * 0.3)
        l_curr = 0.45 + 0.25 * np.sin((xx - bg_vx * 0.25) * 0.4 + b) * np.cos(yy * 0.3)

        # Foreground pillar mask & disocclusion wake zone
        fg_mask = (xx >= px0) & (xx < px0 + pw)
        wake_dir = 1.0 if fg_vx > 0 else -1.0
        wake_mask = (xx >= px0 - 3) & (xx < px0) if fg_vx > 0 else (xx >= px0 + pw) & (xx < px0 + pw + 3)

        # Random particle pop blob
        py0, px_pop = int(rng.integers(3, h - 3)), int(rng.integers(3, w - 3))
        pop_mask = ((yy - py0) ** 2 + (xx - px_pop) ** 2) <= 4.0

        # Noisy classical flow estimate (with sub-pixel bias near edges + high error in wake/pop)
        true_vx = np.where(fg_mask, fg_vx, bg_vx)
        est_err_x = rng.normal(0.0, 0.35, size=(h, w)) + np.where(wake_mask, -0.6 * wake_dir, 0.0)
        est_vx = true_vx + est_err_x
        est_vy = rng.normal(0.0, 0.2, size=(h, w))

        warp_prev = np.clip(l_prev + np.where(wake_mask | pop_mask, rng.uniform(0.18, 0.45), rng.normal(0.0, 0.02, (h, w))), 0.0, 1.0)
        warp_curr = np.clip(l_curr + np.where(pop_mask, -0.25, rng.normal(0.0, 0.02, (h, w))), 0.0, 1.0)
        mismatch = np.abs(warp_prev - warp_curr)

        classical_conf = np.clip(0.88 - 1.4 * mismatch + rng.normal(0.0, 0.04, (h, w)), 0.05, 0.98)
        classical_occl = np.clip(np.where(wake_mask, 0.72, 0.08) + 0.5 * mismatch + rng.normal(0.0, 0.04, (h, w)), 0.0, 1.0)

        x[b, 0] = np.clip(l_prev, 0.0, 1.0)
        x[b, 1] = np.clip(l_curr, 0.0, 1.0)
        x[b, 2] = warp_prev
        x[b, 3] = warp_curr
        x[b, 4] = np.clip(np.abs(est_vx) / 16.0, 0.0, 1.0)
        x[b, 5] = np.clip(np.abs(est_vy) / 16.0, 0.0, 1.0)
        x[b, 6] = classical_conf
        x[b, 7] = classical_occl

        # Targets for IntelMaskNet: high conf on clean motion, low conf on wake/pop; high occl on wake
        gt_conf = np.where(wake_mask | pop_mask, 0.08, np.clip(0.95 - 1.5 * mismatch, 0.1, 0.98))
        gt_occl = np.where(wake_mask, 0.92, np.where(pop_mask, 0.55, 0.05))
        t_mask[b, 0] = gt_conf
        t_mask[b, 1] = gt_occl
        t_mask[b, 2] = 0.5
        t_mask[b, 3] = 1.0

        # Targets for IntelFlowRefineNet (1/4-res):
        #   ch0: dFlowX residual (-est_err_x clamped [-2, 2])
        #   ch1: dFlowY residual (-est_vy clamped [-2, 2])
        #   ch2: dConf correction (gt_conf - classical_conf)
        #   ch3: disocclusion inpaint boost (+1.0 on wake, -0.2 on clean)
        t_flow[b, 0] = np.clip(-est_err_x, -1.5, 1.5)
        t_flow[b, 1] = np.clip(-est_vy, -1.5, 1.5)
        t_flow[b, 2] = np.clip(gt_conf - classical_conf, -1.0, 1.0)
        t_flow[b, 3] = np.where(wake_mask, 1.0, -0.15)

    # Quantize inputs to exact U7 [0..127] grid matching cs_framegen_mask_pack.comp
    x_q = np.clip(np.round(x / INPUT_SCALE), 0.0, 127.0) * INPUT_SCALE
    return x_q.astype(np.float32), t_mask, t_flow


def train_intel_flow_refine_net(seed: int = 1337, steps: int = 80) -> tuple[list[QConv3x3], float, float]:
    """Trains 1/4-res IntelFlowRefineNet (8 -> 16 -> 16(+skip) -> 4) with QAT INT8."""
    rng = np.random.default_rng(seed)
    l0 = QConv3x3(8, 16, rng, scale=0.12)
    l1 = QConv3x3(16, 16, rng, scale=0.10)
    l2 = QConv3x3(16, 4, rng, scale=0.08)
    layers = [l0, l1, l2]

    init_loss = 0.0
    final_loss = 0.0
    for step in range(1, steps + 1):
        x, _, target = make_synthetic_batch(rng, batch=4, h=20, w=28)
        f0 = l0.forward(x, act="relu6", qat=True)
        f1 = l1.forward(f0, act="relu6", skip=f0, qat=True)
        out = l2.forward(f1, act="linear", qat=True)

        diff = out - target
        loss = float(np.mean(diff * diff))
        if step == 1:
            init_loss = loss
        final_loss = loss

        dout = 2.0 * diff
        df1, _ = l2.backward(dout)
        df0_main, df0_skip = l1.backward(df1)
        l0.backward(df0_main + df0_skip)

        lr = 0.015 if step < steps * 0.7 else 0.005
        for layer in layers:
            layer.step(lr, step)

    return layers, init_loss, final_loss


def emit_cpp_header(flow_layers: list[QConv3x3], out_path: Path) -> None:
    w_chunks = []
    p_chunks = []
    for layer in flow_layers:
        _, scales, q_w = quantize_per_channel(layer.w)
        w_chunks.append(pack_dp4a_i32(q_w))
        p_chunks.append(scales.astype(np.float32))
        p_chunks.append(layer.b.astype(np.float32))

    w_all = np.concatenate(w_chunks)
    p_all = np.concatenate(p_chunks)
    assert len(w_all) == 1008, f"Expected 1008 int32 weights, got {len(w_all)}"
    assert len(p_all) == 72, f"Expected 72 float32 params, got {len(p_all)}"

    lines = [
        "#pragma once",
        "#include <array>",
        "#include <cstdint>",
        "",
        "// Auto-generated by ml_refiner/train_qat_numpy.py (QAT INT8 DP4a weights)",
        "// 1/4-res IntelFlowRefineNet (8 -> 16 -> 16(+skip) -> 4): 1,008 int32 weights, 72 float params",
        "static constexpr std::array<int32_t, 1008u> kFgTrainedFlowRefineWeights = {{",
    ]
    for i in range(0, len(w_all), 8):
        chunk = ", ".join(f"{int(v)}" for v in w_all[i : i + 8])
        lines.append(f"    {chunk},")
    lines.append("}};")
    lines.append("")
    lines.append("static constexpr std::array<float, 72u> kFgTrainedFlowRefineParams = {{")
    for i in range(0, len(p_all), 6):
        chunk = ", ".join(f"{float(v):.6f}f" for v in p_all[i : i + 6])
        lines.append(f"    {chunk},")
    lines.append("}};")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--out-header", type=str, default="src/fg_ml_trained_weights.hpp")
    args = ap.parse_args()

    flow_layers, init_loss, final_loss = train_intel_flow_refine_net(steps=args.steps)
    print(f"[QAT] IntelFlowRefineNet (1/4-res, 8->16->16+skip->4): loss {init_loss:.4f} -> {final_loss:.4f}")
    assert final_loss < init_loss, f"Training failed to reduce loss ({init_loss:.4f} -> {final_loss:.4f})"

    out_path = Path(args.out_header)
    emit_cpp_header(flow_layers, out_path)
    print(f"[OK] Wrote embedded QAT INT8 weights to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
