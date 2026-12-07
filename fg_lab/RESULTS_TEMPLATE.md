# FG-Lab Phase A — RESULTS_TEMPLATE.md
Fill in from your real Intel i5-12450H Arch Linux run before we proceed to Phase B.

- **GPU Device Name (from runner JSON):** `<paste device string>`
- **Mesa / Vulkan Version:** `<paste vulkaninfo --summary driver line>`
- **FP16 Active (`"fp16"`):** `<true / false>`

## 1. Golden & Determinism Test
- Missing-golden exit code (expected `2`): `<result>`
- Determinism `max_abs_diff` (expected `0`): `<result>`
- Golden check `max_abs_diff` / `mean_abs_diff`: `<result>`
- Golden file path created: `fg_lab/golden_data/<device_slug>/golden_ref.png`

## 2. Measured Per-Pass Timestamps (from runner JSON, no estimates)
| Pair | Resolution | `has_prev_flow` | `luma_pyr` (ms) | `flow` (ms) | `warp` (ms) | `total` (ms) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Pair 0 | `640x360` | `false` | `<ms>` | `<ms>` | `<ms>` | `<ms>` |
| Pair 1 | `640x360` | `true` | `<ms>` | `<ms>` | `<ms>` | `<ms>` |
| Real 720p pair (if tested) | `1280x720` | `false` | `<ms>` | `<ms>` | `<ms>` | `<ms>` |

## 3. Intermediates `.npy` & Validation Layers
- `.npy` shape / dtype / `isfinite`: `<paste python output>`
- Vulkan sync validation (`VK_LAYER_VALIDATE_SYNC=1`) hazards count (expected `0`): `<result>`
- Notes / any warnings or errors: `<paste>`
