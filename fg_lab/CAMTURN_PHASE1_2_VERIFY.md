# Camera-Turn Robustness — Phase 1.2 Verification Guide

All commands run from the `gamescope-master` repository root after applying `fg_lab/camturn_phase1_2.patch` on top of `fg_lab/camturn_phase1_1.patch`.

> Note: Phase 1.2 modifies C++ only (no GLSL shaders changed).

## 1. Apply patch & run the 100–300 px / >512 px log-histogram unit test
```bash
git apply --check fg_lab/camturn_phase1_2.patch
git apply fg_lab/camturn_phase1_2.patch
g++ -O2 -std=c++20 -Wall -Wextra -Werror -pthread -I. fg_lab/test_flow_hist_unit.cpp -o /tmp/test_flow_hist_unit
/tmp/test_flow_hist_unit
```
**Pass criteria:**
- `git apply --check` exits `0`.
- `/tmp/test_flow_hist_unit` exits `0` and reports `p50~120`, `p95~240`, `p99~300`, `saturated=10` (within 5%), plus measured per-call µs on `320×200` RGBA16F.

## 2. Rebuild `gamescope` & `fg_headless_runner`
```bash
ninja -C build-alderlake src/gamescope src/fg_headless_runner
```
**Pass criteria:**
- Compiles cleanly with zero errors.

## 3. Audit note: `m_auxTarget` binding in `CVulkanCmdBuffer::dispatch()`
- `SHADER_TYPE_FRAMEGEN_FLOW` has a single dispatch site in `src/rendervulkan.cpp` (`frameGenFlow[uDstFlowIdx]` is `DRM_FORMAT_ABGR16161616F`, so `!m_target->isYcbcr()` is always true).
- `CVulkanCmdBuffer::dispatch()` now:
  1. Calls `prepareDestImage(m_auxTarget)` before `insertBarrier()`.
  2. Binds `m_auxTarget->linearView() ? m_auxTarget->linearView() : m_auxTarget->srgbView()` to `targetDescriptors[1]` (binding 2 / `dst_chroma`).
  3. Calls `if (m_auxTarget) markDirty(m_auxTarget);` after `CmdDispatch` so subsequent readback/barrier tracking sees the write.
- `fg_headless_runner.cpp` emits `"flow_mag_saturated"` in `flow_stats` JSON alongside `flow_mag_p50/p95/p99`.
