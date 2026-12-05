# Quality Milestone — Step 1 (Symptom Metrics) Verification Guide

All commands run from the `gamescope-master` repository root after applying `fg_lab/quality_step1_metrics.patch` on top of `phase_b_prefixes.patch`. No C++ rebuild is required for Step 1 (uses the existing `fg_headless_runner`).

## 1. Apply patch & run CPU unit tests
```bash
git apply --check fg_lab/quality_step1_metrics.patch
git apply fg_lab/quality_step1_metrics.patch
python3 fg_lab/test_symptom_metrics.py
```
**Pass criteria:**
- `git apply --check` exits `0` with no errors.
- `test_symptom_metrics.py` prints `[ALL PASS] Step 1 symptom metrics unit suite complete.` (all 7 tests pass: sharpness ratio, grain match, ghost energy, halo error, temporal pulsing, HUD stability + latency model, and smoke pipeline).

## 2. Build the 4-tag lossless 60 fps smoke dataset
```bash
python3 fg_lab/build_quality_smoke.py --out-dir fg_lab/quality_smoke
```
**Pass criteria:**
- Creates `fg_lab/quality_smoke/manifest.json` with 4 lossless 9-frame 60 fps clips covering `night-vision`, `fast-pan`, `HUD`, and `particles`.

## 3. Measure baseline FrameGen symptoms on Intel Xe-LP (with duplicate & blend baselines)
```bash
python3 fg_lab/eval_symptoms.py \
  --manifest fg_lab/quality_smoke/manifest.json \
  --runner build-alderlake/src/fg_headless_runner \
  --params fg_lab/fg_params.json \
  --methods framegen,duplicate,blend \
  --out-dir fg_lab/quality_reports/baseline \
  --label baseline
```
**Pass criteria:**
- Exits `0` and writes:
  - `fg_lab/quality_reports/baseline/symptoms_report.json`
  - `fg_lab/quality_reports/baseline/symptoms_report.csv`
  - `fg_lab/quality_reports/baseline/symptoms_report.md`
- `symptoms_report.md` contains non-NaN numbers for `night-vision`, `fast-pan`, `HUD`, `particles`, and `OVERALL` (with `HUD MAE` / `HUD p95` populated on the `HUD` tag and `GPU ms` measured from Vulkan timestamps).

## 4. Optional: Inspect the generated Markdown table
```bash
cat fg_lab/quality_reports/baseline/symptoms_report.md
```
Copy the `framegen` table into `fg_lab/QUALITY_STEP1_RESULTS_TEMPLATE.md` so we have the exact real-hardware baseline before implementing Step 2 flags (`a`–`f`).
