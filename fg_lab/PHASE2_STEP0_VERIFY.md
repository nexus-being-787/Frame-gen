# Phase 2 — Step 0 Verification (`2D Stratified Jittered Flow Sampling`)

## Scope
Replaces 1D linear-stride sampling (`i += max(1, nPixels / 8192)`) in `ComputeFgFlowStatsFromRgba16f` with **2D stratified jittered grid sampling**:
- `src/fg_telemetry.hpp`:
  - Added deterministic integer hash `FgHash2D(cx, cy, seed)` (zero heap allocations, zero integer division in inner loop).
  - Updated `ComputeFgFlowStatsFromRgba16f(pRgba16f, width, height, ..., uFrameSeed)`:
    - If `width * height <= 8192`: evaluates every pixel exactly (`step = 1`).
    - Otherwise: partitions the 2D flow grid into `step x step` cells (`step = ceil(sqrt(nPixels / 8192))`) and picks one deterministically jittered pixel `(x0 + jx, y0 + jy)` per cell.
- `src/rendervulkan.cpp`: passes `(s.w, s.h)` and monotonically incrementing `g_FgFlowReadback.uSampleSeed++` in `FgFlowReadbackDrain()`.
- `fg_lab/fg_headless_runner.cpp`: passes `(fW, fH)` and `uint32_t(fi - 1)` as the frame seed.
- `fg_lab/test_flow_hist_unit.cpp`: keeps the 100–300 px log-histogram + saturation + non-finite checks and adds a `256x256` periodic vertical-stripe (`x % 8 == 3` at `200 px`, background `4 px`) anti-aliasing test across 8 frame seeds (which linear `stride = 8` misses with 0 hits).

**GLSL shaders:** None modified in Step 0 (CPU-only readback/telemetry path). All existing FrameGen shaders are still compile-checked by `fg_lab/verify_all.sh` using the exact `src/meson.build` flags (`glslang` / `glslangValidator -V <shader> --vn <basename> -o <out.h>`).

---

## 1. Apply Patch (Dependency Order)
From your `gamescope-master` working tree (with Step 2/3 fixes already committed as your current `HEAD`):

```bash
git apply --check fg_lab/phase2_step0_jittered_sampling.patch
git apply fg_lab/phase2_step0_jittered_sampling.patch
```

---

## 2. Run Unit Test & Micro-Benchmark
```bash
g++ -O2 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -pthread -I. \
    fg_lab/test_flow_hist_unit.cpp -o /tmp/test_flow_hist_unit
/tmp/test_flow_hist_unit
```

Expected:
- Zero compiler warnings/errors.
- `[PASS] Log-spaced 0..512+ px histogram: p50~120, p95~240, p99~300, saturated_sampled=10, nonfinite_sampled=5`
- `[PASS] 2D jittered anti-aliasing (256x256, x%8==3 stripes @ 200 px, 8 seeds): min_p95~200, sampled=7396`
- `[BENCH] 320x200 RGBA16F 2D jittered (500 calls, sampled=7169): avg/p50/p99 us`

---

## 3. Full One-Command Verification
```bash
./fg_lab/verify_all.sh --base HEAD
```
*(If no equivalence dump exists in your working tree yet, run `./fg_lab/verify_all.sh --base HEAD --allow-skip` or generate one first.)*

---

## Pass Criteria
- `git apply --check` exits 0 cleanly.
- `test_flow_hist_unit` exits 0 with both `[PASS]` lines.
- `verify_all.sh` rebuilds `gamescope` and `fg_headless_runner` cleanly, passes all GLSL compile checks (meson flags), passes all CPU + GPU tests, and exits 0.
- Paste your measured outputs into `fg_lab/PHASE2_STEP0_RESULTS_TEMPLATE.md` before proceeding to **Phase 2 — Step 1 (Global-Motion Estimation)**.
