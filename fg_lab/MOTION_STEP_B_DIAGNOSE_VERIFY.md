# Motion-Artifact Milestone — Step B Verification (Dark-Scene Diagnosis & Confident-Wrong Metric)

## What Changed
- **`fg_lab/diagnose_motion_clips.py`**:
  - Runs `fg_headless_runner --dump-intermediates` on real captured clips (PNG directories, clip subdirs, or `.mp4`/`.mkv` videos) or generated dark-scene smoke clips.
  - Reports per-clip and per-pair:
    - `mean_luma` (Rec.709 `[0, 1]`, verifies dark-scene exposure),
    - `fallback_frac` (`conf < 0.25`), `mean_conf`, `flow_mag_p50 / p95 / p99`,
    - `sym_resid_mean / p95` (`|luma(prev(x - alpha*flow)) - luma(curr(x + (1-alpha)*flow))|`),
    - **`confident_wrong_frac`** (`conf >= 0.60` AND `sym_resid >= 0.08`) and **`confident_wrong_severity`** (`mean(conf * sym_resid)` over confident-wrong pixels), plus `mean_conf_x_resid`.
  - Exports `motion_diag_report.json`, `motion_diag_report.csv`, and `motion_diag_report.md`.
- **`fg_lab/verify_all.sh`**: Added `cpu_unit_motion_diagnose` (`python3 -B fg_lab/diagnose_motion_clips.py --self-test`).

## 1. GLSL Compile-Check (Exact `src/meson.build` Flags)
No GLSL shaders are modified in Step B. To verify all framegen shaders with `src/meson.build` flags:
```bash
for s in src/shaders/cs_framegen*.comp; do
  base="$(basename "$s")"
  glslangValidator -V "$s" --vn "$base" -o "/tmp/${base}.h"
done
```

## 2. Run on Dark-Scene Smoke Clip (Immediate Baseline)
```bash
python3 -B fg_lab/diagnose_motion_clips.py --build-dark-smoke /tmp/fg_dark_smoke
python3 -B fg_lab/diagnose_motion_clips.py \
  --clips-dir /tmp/fg_dark_smoke \
  --runner build-alderlake/src/fg_headless_runner \
  --params fg_lab/fg_params.json \
  --out-dir /tmp/fg_dark_smoke_diag
cat /tmp/fg_dark_smoke_diag/motion_diag_report.md
```

## 3. Capture & Diagnose Real Dark-Scene Camera-Motion Clips
Capture a 10–15 s dark-scene camera pan/turn clip at 30 fps capped (720p -> 1080p FSR, per `fg_lab/REAL_GAME_CAPTURE_PROTOCOL.md`, e.g., into `/tmp/real_dark_clips/dark_turn_01.mkv` or PNG sequence), then run:
```bash
python3 -B fg_lab/diagnose_motion_clips.py \
  --clips-dir /tmp/real_dark_clips \
  --runner build-alderlake/src/fg_headless_runner \
  --params fg_lab/fg_params.json \
  --max-frames 90 \
  --out-dir /tmp/real_dark_diag
cat /tmp/real_dark_diag/motion_diag_report.md
```

## 4. Keep `verify_all.sh` Green
```bash
./fg_lab/verify_all.sh --allow-skip
```
Paste your real outputs into `fg_lab/MOTION_STEP_B_DIAGNOSE_RESULTS_TEMPLATE.md` before proceeding to **Step C (Tile-boundary audit)**.
