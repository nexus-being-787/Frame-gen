# Consolidation Step 2 — One-Command Verification Guide

All commands run from the `gamescope-master` repository root after applying `fg_lab/consolidation_step2_verify_all.patch`.

## 1. Apply patch & set executable permissions
```bash
git apply --check fg_lab/consolidation_step2_verify_all.patch
git apply fg_lab/consolidation_step2_verify_all.patch
chmod +x fg_lab/verify_all.sh fg_lab/live_capture.sh
```
**Pass criteria:**
- `git apply --check` exits `0`.

## 2. Run one-command verification (`fg_lab/verify_all.sh`)
```bash
# First run (if golden does not exist yet on this GPU):
./fg_lab/verify_all.sh --init-golden

# Standard regression run:
./fg_lab/verify_all.sh
```
**Pass criteria:**
- Exits `0` and writes `fg_lab/RESULTS.md` with machine info (CPU, GPU, Mesa, kernel, session), a PASS/SKIP summary table, and raw logs for:
  - Sequential dependency-ordered patch series check (or SKIP if squashed tree)
  - `glslangValidator -V` on all 5 FrameGen shaders
  - `ninja` build of `src/gamescope` and `src/fg_headless_runner`
  - Resolved config (`--frame-gen-print-config`) + sharpness regression test (default `0.35`, `quality=0.40`, `performance=0.25`, `balanced=0.35`, partial-JSON + `quality=0.40`, CLI `0.55`)
  - Golden regression, params parity + `--debug-param-echo`, sequence smoke eval, equivalence (or explicit SKIP if no dump)
  - All 4 CPU unit tests (`symptom_metrics`, `camera_turn_metrics`, `flow_hist_unit`, `params_loader_unit`)

## 3. Run live game capture (`fg_lab/live_capture.sh`)
```bash
./fg_lab/live_capture.sh "<your_game_command>" 2
```
**Pass criteria:**
- Captures `stats.json` and `pacing.csv` under `fg_lab/live_captures/<timestamp>/`, runs `analyze_track_a_tearing.py`, and appends the tearing/reality, flow-diagnostics, and per-pass GPU bench tables to `fg_lab/RESULTS.md`.
