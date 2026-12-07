# FG-Lab Phase A (Fixes 1–6) — VERIFY.md

## Sampler State Table (Mirrored from `src/rendervulkan.cpp`)
| Pass | Shader | Bound Slots | Sampler Mode | Notes |
| :--- | :--- | :--- | :--- | :--- |
| 1A | `cs_framegen_luma.comp` | `s_samplers[0]` (history) | `LINEAR` | Raw UNORM bytes (`srgbView`) |
| 1A-Pyr | `cs_framegen_pyramid.comp` | `s_samplers[0]` (`luma`/`luma8`) | `LINEAR` | `RG8_UNORM` 2× downsample |
| 1B | `cs_framegen_flow.comp` | `s_samplers[0..6]` (`luma`, `prevFlow`, `luma8`, `luma16`) | `LINEAR` | Bilinear `textureLod` for luma; exact `texelFetch` for Census bits |
| 2 | `cs_framegen[_fp16].comp` | `s_samplers[0..2]` (`prev`, `curr`, `flowOut`) | `LINEAR` | Bilinear color; exact `texelFetch` for Best-of-4 flow corners |

## Exact Verification Commands (Run on Intel i5-12450H Arch Linux)

### 1. Apply Unified Patch & Build
```bash
cd gamescope-master
unzip -o ../fg-lab-phase-a-fixes.zip
ninja -C build-alderlake src/fg_headless_runner
```
**Pass criteria:** Exit code `0`, zero compiler warnings/errors.

### 2. Verify Missing-Golden Failure & Per-Device Golden Determinism
```bash
# Must FAIL with exit code 2 when golden is missing
python3 fg_lab/test_golden.py --runner build-alderlake/src/fg_headless_runner
echo "Expected exit code 2, got: $?"

# Initialize per-device golden, then verify 0-diff determinism & golden match
python3 fg_lab/test_golden.py --runner build-alderlake/src/fg_headless_runner --init-golden
python3 fg_lab/test_golden.py --runner build-alderlake/src/fg_headless_runner
```
**Pass criteria:** Missing golden exits `2`; second run prints `[DETERMINISM] max_abs_diff=0` and `[PASS]`.

### 3. Verify Sequence Mode (`has_prev_flow=true` on pair 1) + `--dump-intermediates` Float16 `.npy`
```bash
mkdir -p /tmp/fg_seq_out
./build-alderlake/src/fg_headless_runner \
  --frames fg_lab/golden_data/synth_prev.png fg_lab/golden_data/synth_curr.png fg_lab/golden_data/synth_prev.png \
  --out-dir /tmp/fg_seq_out \
  --dump-intermediates /tmp/fg_seq_out/inter
python3 -c "import numpy as np; a=np.load('/tmp/fg_seq_out/inter_0001_flow_conf_occl.npy'); print(a.shape, a.dtype, np.isfinite(a).all())"
```
**Pass criteria:** Pair 0 prints `"has_prev_flow":false`, pair 1 prints `"has_prev_flow":true`; `.npy` has `dtype=float16`, shape `(fH, fW, 4)`, `True` for `isfinite`.

### 4. Verify Vulkan Sync Validation (Zero Hazards)
```bash
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation VK_LAYER_VALIDATE_SYNC=1 \
  ./build-alderlake/src/fg_headless_runner \
  --prev fg_lab/golden_data/synth_prev.png \
  --curr fg_lab/golden_data/synth_curr.png \
  --out /tmp/fg_sync_out.png
```
**Pass criteria:** Exit code `0`, zero `SYNC-HAZARD` or `VUID` errors on stderr.
