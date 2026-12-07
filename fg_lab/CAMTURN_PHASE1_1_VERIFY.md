# Camera-Turn Robustness — Phase 1.1 Fixes Verification Guide

All commands run from the `gamescope-master` repository root after applying `fg_lab/camturn_phase1_1.patch` on top of `fg_lab/camturn_phase1_diagnose.patch`.

## 1. Apply patch & GLSL compile-check (`glslangValidator`)
```bash
git apply --check fg_lab/camturn_phase1_1.patch
git apply fg_lab/camturn_phase1_1.patch
glslangValidator -V src/shaders/cs_framegen_flow.comp -o /tmp/cs_framegen_flow.spv
```
**Pass criteria:**
- `git apply --check` exits `0`.
- `glslangValidator` exits `0` with zero errors on `src/shaders/cs_framegen_flow.comp`.

## 2. Rebuild `gamescope` & `fg_headless_runner`
```bash
ninja -C build-alderlake src/gamescope src/fg_headless_runner
```
**Pass criteria:**
- Compiles cleanly with zero errors.

## 3. Verify real shader scene-cut export + `stats_cpu_us` via `fg_headless_runner`
```bash
# Normal pair (expect scene_cut: false, scene_cut_from_shader: true, scene_cut_diff < 0.18)
./build-alderlake/src/fg_headless_runner \
  --prev fg_lab/camera_turn_smoke/turn_yaw_fast/frame_0000.png \
  --curr fg_lab/camera_turn_smoke/turn_yaw_fast/frame_0002.png \
  --out /tmp/p11_normal.png --warmup 0

# Forced scene-cut threshold (expect scene_cut: true, scene_cut_from_shader: true)
./build-alderlake/src/fg_headless_runner \
  --prev fg_lab/camera_turn_smoke/turn_yaw_fast/frame_0000.png \
  --curr fg_lab/camera_turn_smoke/turn_yaw_fast/frame_0002.png \
  --scene-cut 0.001 \
  --out /tmp/p11_cut.png --warmup 0
```
**Pass criteria:**
- Both JSON lines report `"scene_cut_from_shader":true`, finite `"scene_cut_diff"`, and `"stats_cpu_us"`.
- `--scene-cut 0.001` flips `"scene_cut"` to `true`.

## 4. Verify `HOST_CACHED` readback & per-call CPU cost on live game
```bash
./build-alderlake/src/gamescope -w 1280 -h 800 -W 1920 -H 1200 -r 60 \
  --frame-gen opticalflow --frame-gen-multiplier 2 \
  --frame-gen-force-vsync --frame-gen-stats \
  --frame-gen-stats-json /tmp/fg_p11_live.json \
  --frame-gen-csv /tmp/fg_p11_live.csv \
  -- <your_game_command>

python3 -m json.tool /tmp/fg_p11_live.json | grep -A 14 '"flow_diagnostics"'
```
**Pass criteria:**
- `"scene_cut_from_shader": true`
- `"readback_host_cached": true` (on Intel Xe-LP / Mesa ANV)
- `"stats_cpu_us_avg"` and `"stats_cpu_us_p99"` reported (O(N) 256-bin histogram, zero heap allocation).
- CSV header contains `scene_cut,scene_cut_diff,...`.
