# Consolidated Patch Series — Base Commit & File Tree

## Base Commit
- **Base commit hash (local repo root):** `1fa1ba684bd1d29e33ee53076aaed4c73f2c5cd3` (`FG-Lab Phase A baseline`)
- **Upstream Gamescope note:** This sandbox repository was initialized from your local `gamescope-master` working tree (which already contained FrameGen v1–v13 + Phase A) without upstream `ValveSoftware/gamescope` `.git` history, and outbound network access is disabled in this VM. Therefore, `1fa1ba684bd1d29e33ee53076aaed4c73f2c5cd3` is the exact clean base commit this series applies against. If you want a diff against a specific upstream `ValveSoftware/gamescope` SHA on your local machine, check out that upstream SHA, apply your FrameGen v1–v13 + Phase A commit first, and then `git am fg_lab/patch_series/*.patch`.

## Patch Series (`fg_lab/patch_series/`, `git am`-ready, in dependency order)
- `0001-FG-Lab-Phase-B-Params-as-data-shared-scalar-block.patch`
- `0002-FG-Lab-Phase-B-Fixes-Strict-JSON-loader-40-params-pr.patch`
- `0003-FG-Lab-Phase-B-Patch-ups-Preset-regression-bounds-di.patch`
- `0004-FG-Lab-Phase-B-Pre-Fixes-Provenance-partial-JSON-see.patch`
- `0005-FG-Lab-Quality-Milestone-Step-1-Perceptual-symptom-m.patch`
- `0006-FG-Lab-Tearing-Fix-Track-A-frame-gen-force-vsync-off.patch`
- `0007-FG-Lab-Tearing-Fix-Track-A.2-DRM-Wayland-reality-per.patch`
- `0008-FG-Lab-Camera-Turn-Phase-1-Flow-diagnostics-turn_jud.patch`
- `0009-FG-Lab-Camera-Turn-Phase-1.1-Real-shader-scene-cut-H.patch`
- `0010-FG-Lab-Camera-Turn-Phase-1.2-Log-spaced-0.512-px-his.patch`
- `0011-Docs-Add-README_FRAMEGEN.md-and-link-from-README.md.patch`

## Single Tree Listing of Every Added (37) & Modified (14) File

```text
M  README.md
A  README_FRAMEGEN.md
A  fg_lab/CAMTURN_PHASE1_1_RESULTS_TEMPLATE.md
A  fg_lab/CAMTURN_PHASE1_1_VERIFY.md
A  fg_lab/CAMTURN_PHASE1_2_RESULTS_TEMPLATE.md
A  fg_lab/CAMTURN_PHASE1_2_VERIFY.md
A  fg_lab/CAMTURN_PHASE1_RESULTS_TEMPLATE.md
A  fg_lab/CAMTURN_PHASE1_VERIFY.md
A  fg_lab/PHASE_B_FIXES_RESULTS_TEMPLATE.md
A  fg_lab/PHASE_B_FIXES_VERIFY.md
A  fg_lab/PHASE_B_PATCHUPS_RESULTS_TEMPLATE.md
A  fg_lab/PHASE_B_PATCHUPS_VERIFY.md
A  fg_lab/PHASE_B_RESULTS_TEMPLATE.md
A  fg_lab/PHASE_B_VERIFY.md
A  fg_lab/PREFIXES_RESULTS_TEMPLATE.md
A  fg_lab/PREFIXES_VERIFY.md
A  fg_lab/QUALITY_STEP1_RESULTS_TEMPLATE.md
A  fg_lab/QUALITY_STEP1_VERIFY.md
A  fg_lab/REAL_GAME_CAPTURE_PROTOCOL.md
A  fg_lab/TEARING_TRACK_A2_RESULTS_TEMPLATE.md
A  fg_lab/TEARING_TRACK_A2_VERIFY.md
A  fg_lab/TEARING_TRACK_A_RESULTS_TEMPLATE.md
A  fg_lab/TEARING_TRACK_A_SESSION_REQUIREMENTS.md
A  fg_lab/TEARING_TRACK_A_VERIFY.md
A  fg_lab/analyze_track_a_tearing.py
A  fg_lab/build_camera_turn_clips.py
A  fg_lab/build_quality_smoke.py
A  fg_lab/eval_symptoms.py
M  fg_lab/fg_headless_runner.cpp
A  fg_lab/fg_param_bounds.json
A  fg_lab/fg_params.json
A  fg_lab/symptom_metrics.py
A  fg_lab/test_camera_turn_metrics.py
A  fg_lab/test_flow_hist_unit.cpp
A  fg_lab/test_params_parity.py
A  fg_lab/test_symptom_metrics.py
M  src/Backends/DRMBackend.cpp
M  src/Backends/WaylandBackend.cpp
A  src/fg_params.hpp
A  src/fg_telemetry.hpp
M  src/main.cpp
M  src/main.hpp
M  src/rendervulkan.cpp
M  src/rendervulkan.hpp
M  src/shaders/cs_framegen.comp
M  src/shaders/cs_framegen_flow.comp
M  src/shaders/cs_framegen_fp16.comp
M  src/shaders/cs_framegen_luma.comp
M  src/shaders/cs_framegen_pyramid.comp
A  src/shaders/fg_params_block.h
M  src/steamcompmgr.cpp
```
