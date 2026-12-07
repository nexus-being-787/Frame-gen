# FG-Lab Phase B (Params as Data) — VERIFY.md

## What Phase B Changes
- Adds `src/shaders/fg_params_block.h` (GLSL `scalar` layout `FgParams_t`, 28 floats) and `src/fg_params.hpp` (C++ `FgTunableParams_t` with `static_assert(sizeof == 112)` + zero-dependency JSON loader).
- Replaces all hardcoded tunable constants in `cs_framegen_luma.comp`, `cs_framegen_pyramid.comp`, `cs_framegen_flow.comp`, `cs_framegen.comp`, and `cs_framegen_fp16.comp` with `u_p.<field>`.
- Adds `--frame-gen-params <path>` to both production Gamescope (`src/main.cpp`, `src/rendervulkan.cpp`) and `fg_lab/fg_headless_runner.cpp`.
- Ships `fg_lab/fg_params.json` (exact current defaults) and `fg_lab/test_params_parity.py`.

## Exact Verification Commands (Intel i5-12450H Arch Linux)

### 1. Verify Unified Diff Applies Cleanly & Rebuild Both Binaries
```bash
cd gamescope-master
git apply --check fg_lab/phase_b.patch
git apply fg_lab/phase_b.patch
ninja -C build-alderlake src/gamescope src/fg_headless_runner
```
**Pass criteria:** `git apply --check` exits `0`; both `gamescope` and `fg_headless_runner` compile cleanly (including all 5 SPIR-V shaders).

### 2. Run Phase B Bit-Exact Parity, Golden, & Sensitivity Test
```bash
python3 fg_lab/test_params_parity.py --runner build-alderlake/src/fg_headless_runner --params fg_lab/fg_params.json
```
**Pass criteria:**
- `[PARITY] default vs fg_params.json: max_abs_diff=0`
- `[GOLDEN] Phase B fg_params.json vs Phase A golden: max_abs_diff=0`
- `[SENSITIVITY] modified params diff: max_abs_diff=<N> > 0`
- `[PASS] Phase B params-as-data verified`

### 3. Verify Production Gamescope CLI Flag
```bash
./build-alderlake/src/gamescope --help | grep frame-gen-params
```
**Pass criteria:** Prints `--frame-gen-params` option description.
