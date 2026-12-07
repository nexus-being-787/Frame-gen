# Tearing Fix Milestone — Track A.2 Verification Guide

All commands run from the `gamescope-master` repository root after applying `fg_lab/tearing_track_a2.patch` on top of `fg_lab/tearing_track_a.patch`.

> Note: Track A.2 modifies C++ and Python only (no GLSL shaders changed). Note that `WaylandBackend.cpp` only adds 1 line inside `Wayland_PresentationFeedback_Presented()` (well away from input/scancode handling).

## 1. Apply patch & rebuild `gamescope`
```bash
git apply --check fg_lab/tearing_track_a2.patch
git apply fg_lab/tearing_track_a2.patch
ninja -C build-alderlake src/gamescope
```
**Pass criteria:**
- `git apply --check` exits `0` with no conflicts.
- `ninja` compiles cleanly with zero errors.

## 2. Optional GLSL sanity check (confirms existing shaders still compile cleanly)
```bash
glslangValidator -V src/shaders/cs_framegen_luma.comp -o /tmp/luma.spv
glslangValidator -V src/shaders/cs_framegen_pyramid.comp -o /tmp/pyr.spv
glslangValidator -V src/shaders/cs_framegen_flow.comp -o /tmp/flow.spv
glslangValidator -V src/shaders/cs_framegen.comp -o /tmp/warp.spv
glslangValidator -V src/shaders/cs_framegen_fp16.comp -o /tmp/warp16.spv
```

## 3. Run live game test with `--frame-gen-force-vsync`, `--frame-gen-stats-json`, and `--frame-gen-csv`
Run for `>= 600` seconds (or a 60-second smoke test first without `--min-duration-sec 600`):
```bash
./build-alderlake/src/gamescope -w 1280 -h 800 -W 1920 -H 1200 -r 60 \
  --frame-gen opticalflow --frame-gen-multiplier 2 \
  --frame-gen-force-vsync --frame-gen-stats \
  --frame-gen-stats-json /tmp/fg_a2_vsync.json \
  --frame-gen-csv /tmp/fg_a2_vsync.csv \
  -- <your_game_command>
```

## 4. Analyze hardware reality, actual present-time jitter & per-pass GPU p50/p95/p99
```bash
python3 fg_lab/analyze_track_a_tearing.py \
  --stats-json /tmp/fg_a2_vsync.json \
  --csv /tmp/fg_a2_vsync.csv \
  --min-duration-sec 600 \
  --assert-zero-off-vblank
```
**Pass criteria:**
- `FT Source` is `actual_present_timestamp` (not `cpu_submit_fallback`).
- `Off-VBlank == 0`, `Async Sub == 0`, `DRM seq!=1` shows `0 async` (`drm_seq_delta_0 == 0`), `WL no-vsync == 0`.
- CSV cross-check matches JSON `flips_off_vblank == 0` identically.
- Per-pass GPU table shows non-zero measured `avg / p50 / p95 / p99` ms for `luma`, `pyramid`, `flow`, `warp`, and `total`.
- Exits `0` with `[PASS] All Track A.2 checks passed`.
