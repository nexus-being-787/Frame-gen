# Camera-Turn Robustness — Phase 1 (Diagnosis) Verification Guide

All commands run from the `gamescope-master` repository root after applying `fg_lab/camturn_phase1_diagnose.patch` on top of `fg_lab/tearing_track_a2.patch`.

> Note: Phase 1 modifies C++ and Python only (no GLSL shaders changed).

## 1. Apply patch, rebuild & run CPU unit tests
```bash
git apply --check fg_lab/camturn_phase1_diagnose.patch
git apply fg_lab/camturn_phase1_diagnose.patch
ninja -C build-alderlake src/gamescope src/fg_headless_runner
python3 fg_lab/test_camera_turn_metrics.py
```
**Pass criteria:**
- `git apply --check` exits `0`.
- `ninja` compiles `gamescope` and `fg_headless_runner` cleanly.
- `test_camera_turn_metrics.py` prints `[ALL PASS] Camera-Turn Phase 1 unit suite complete.`

## 2. Build synthetic camera-turn clips & measure Phase 1 baseline (with `turn_judder` + `flow_stats`)
```bash
python3 fg_lab/build_camera_turn_clips.py --out-dir fg_lab/camera_turn_smoke

python3 fg_lab/eval_symptoms.py \
  --manifest fg_lab/camera_turn_smoke/manifest.json \
  --runner build-alderlake/src/fg_headless_runner \
  --params fg_lab/fg_params.json \
  --methods framegen,duplicate,blend \
  --out-dir fg_lab/quality_reports/camturn_phase1_baseline \
  --label camturn_phase1_baseline

cat fg_lab/quality_reports/camturn_phase1_baseline/symptoms_report.md
```
**Pass criteria:**
- `symptoms_report.md` populates `Turn Judder (px)`, `Step Alt`, `Fallback`, `Mean Conf`, and `Flow p95` for `camera-turn`, `fast-pan`, `rotation-parallax`, `HUD`, and `OVERALL`.

## 3. Live game diagnostic run (e.g., Black Ops 1 / NFS / RDR 2 with fast camera turns)
```bash
./build-alderlake/src/gamescope -w 1280 -h 800 -W 1920 -H 1200 -r 60 \
  --frame-gen opticalflow --frame-gen-multiplier 2 \
  --frame-gen-force-vsync --frame-gen-stats \
  --frame-gen-stats-json /tmp/fg_camturn_p1.json \
  --frame-gen-csv /tmp/fg_camturn_p1.csv \
  -- <your_game_command>

python3 fg_lab/analyze_track_a_tearing.py \
  --stats-json /tmp/fg_camturn_p1.json \
  --csv /tmp/fg_camturn_p1.csv \
  --max-skipped-vblank-pct 1.0 \
  --assert-zero-off-vblank
```
**Pass criteria:**
- Prints `[SKIPPED VBLANKS]` and `[FLOW DIAGNOSTICS]` (`scene_cuts`, `fallback_frac`, `mean_conf`, `flow_mag(p50/p95/p99)`, `synth_skipped`, `synth_dup`).
- `/tmp/fg_camturn_p1.csv` contains the extended columns (`scene_cut,fallback_frac,mean_conf,flow_mag_p50,flow_mag_p95,flow_mag_p99,synth_skipped,synth_duplicated`).
