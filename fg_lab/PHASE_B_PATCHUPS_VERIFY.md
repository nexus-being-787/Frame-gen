# FG-Lab Phase B Patch-ups — VERIFY.md

## What Phase B Patch-ups Fix
1. **`src/main.cpp` preset regression fixed:** Only overwrites `g_flFrameGenSceneCut`/`FlowScale`/`Sharpness` from `g_fgParams` when `--frame-gen-params` or the explicit CLI flag was provided; otherwise preserves `--frame-gen-preset` (e.g., `quality` -> `sharpness = 0.40`, `flow_div = 2`). Added `--frame-gen-print-config` to inspect resolved config headlessly.
2. **Strict JSON bounds & specific stderr assertions (`src/fg_params.hpp`, `fg_lab/fg_param_bounds.json`, `fg_lab/test_params_parity.py`):** Added `k_FgParamBounds[40]` enforced in `ValidateFgParams()` + matching `fg_param_bounds.json` for Phase D, and asserted exact error substrings (`Unknown key`, `Duplicate key`, `Expected finite JSON number`, `Invalid smoothstep range`, `Out of bounds`).
3. **Production push-data `static_assert` (`src/rendervulkan.cpp`):** Enforces `sizeof(FrameGenLumaPushData_t) <= 256`, `sizeof(FrameGenFlowPushData_t) <= 256`, and `sizeof(FrameGenPushData_t) <= 256` at compile time.
4. **5 Directional tests + safe `--rebaseline` (`fg_lab/test_params_parity.py`):** Verifies monotonic behavior for `scene_cut_thresh`, `sharpness`, `ycocg_gamma`, `fallback_warp_err`, and `hud_static_hi`, and runs `--rebaseline` ONLY after the entire suite passes.

## Exact Verification Commands (Intel i5-12450H Arch Linux)

### 1. Apply Unified Diff & Rebuild
```bash
cd gamescope-master
git apply --check fg_lab/phase_b_patchups.patch
git apply fg_lab/phase_b_patchups.patch
ninja -C build-alderlake src/gamescope src/fg_headless_runner
```
**Pass criteria:** `git apply --check` exits `0`; both binaries compile cleanly with `static_assert` checks passing.

### 2. Run Full Suite (Including Preset Regression, Specific Stderr, 40-Field Sweep, 5 Directional Tests, Post-Pass Rebaseline)
```bash
python3 fg_lab/test_params_parity.py \
  --runner build-alderlake/src/fg_headless_runner \
  --gamescope build-alderlake/src/gamescope \
  --params fg_lab/fg_params.json \
  --rebaseline
```
**Pass criteria:**
- `[OK] Preset regression passed: --frame-gen-preset quality -> sharpness=0.40, flow_div=2`
- `[OK] Strict JSON rejection passed with specific stderr matches (5/5 cases)`
- `[PARITY] defaults vs fg_params.json: max_abs_diff=0`
- `[GOLDEN] max_abs_diff<=1`
- `[PER-FIELD SWEEP] Tested 40/40 fields | zero_effect=[]`
- `[DIRECTIONAL] 5/5 passed (...)`
- `[REBASELINE] Updated ... AFTER full suite passed`
- `[PASS] Phase B Patch-ups complete.`
