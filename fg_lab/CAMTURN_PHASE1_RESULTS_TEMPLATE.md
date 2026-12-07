# Camera-Turn Robustness — Phase 1 Real Hardware Results

- **Date:** `<YYYY-MM-DD>`
- **GPU / Driver:** `<e.g., Intel UHD Graphics (ADL-P GT2) / Mesa ANV ...>`
- **Game tested live:** `<e.g., Black Ops 1 / NFS Most Wanted / RDR 2>`
- **Patch:** `fg_lab/camturn_phase1_diagnose.patch`

## 1. Patch, Build & Unit Tests
- `git apply --check fg_lab/camturn_phase1_diagnose.patch`: `<PASS / FAIL>`
- `ninja -C build-alderlake src/gamescope src/fg_headless_runner`: `<PASS / FAIL>`
- `python3 fg_lab/test_camera_turn_metrics.py`: `<PASS / FAIL>`

## 2. Camera-Turn Synthetic Baseline (`fg_lab/quality_reports/camturn_phase1_baseline/symptoms_report.md`)
Paste the generated Markdown report verbatim:
```markdown
<paste symptoms_report.md>
```

## 3. Live Game Diagnostics (`analyze_track_a_tearing.py`)
Paste stdout (including `[SKIPPED VBLANKS]` and `[FLOW DIAGNOSTICS]`):
```text
<paste output>
```

## 4. Ready for Phase 2?
- [ ] Baseline `camturn_phase1_baseline/symptoms_report.json` saved for Phase 2 A/B `--compare`
- [ ] Proceed to **Phase 2** (global-motion estimation, scene-cut vs fast-motion discrimination, global-motion fallback, dynamic search/prior, temporal flow stabilization)
