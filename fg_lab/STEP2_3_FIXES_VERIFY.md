# Step 2 Fixes + Step 3 Small Fixes — Verification Guide

All commands run from the `gamescope-master` repository root after applying `fg_lab/step2_3_fixes.patch`.

## 1. Apply patch & rebuild
```bash
git apply --check fg_lab/step2_3_fixes.patch
git apply fg_lab/step2_3_fixes.patch
chmod +x fg_lab/verify_all.sh fg_lab/live_capture.sh
ninja -C build-alderlake src/gamescope src/fg_headless_runner
```
**Pass criteria:**
- `git apply --check` exits `0` cleanly.
- `ninja` compiles cleanly (picks up `flow_nonfinite` and `flow_sampled_pixels` in `src/fg_telemetry.hpp` and `fg_headless_runner.cpp`).

## 2. Run one-command verification (`fg_lab/verify_all.sh`)
```bash
# Strict mode (fails if ANY check is skipped):
./fg_lab/verify_all.sh --base <your_local_baseline_rev>

# Or if running without a --frame-gen-dump directory yet:
./fg_lab/verify_all.sh --base <your_local_baseline_rev> --allow-skip
```
**Pass criteria:**
- Uses `glslang` / `glslangValidator` with exact `src/meson.build` flags (`-V --vn <name> -o <out.h>`).
- Compiles and runs BOTH C++ unit tests under `-O2 -DNDEBUG` (`CHECK` macro stays active, verifying `flow_nonfinite == 5` and `flow_mag_saturated == 10` on sampled pixels).
- Reports `PASS (0 skipped)` (or `PASS (N skipped)` with `--allow-skip`), and exits non-zero if any skip occurs without `--allow-skip`.

## 3. Run live capture (`fg_lab/live_capture.sh`)
```bash
./fg_lab/live_capture.sh "<your_game_command>" 2
```
**Pass criteria:**
- Defaults to `1280x720 -> 1920x1080@60Hz, -F fsr, --framerate-limit 30`.
- Prints resolved `--frame-gen-print-config` before launching and appends resolved config + tearing/reality + `saturated_sampled` / `nonfinite_sampled` flow diagnostics + per-pass GPU bench table to `fg_lab/RESULTS.md`.
