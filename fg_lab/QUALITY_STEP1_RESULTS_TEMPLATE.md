# Quality Milestone — Step 1 Real Hardware Baseline Results

- **Date:** `<YYYY-MM-DD>`
- **GPU / Driver:** `<e.g., Intel UHD Graphics (ADL-P GT2) / Mesa ANV ...>`
- **Patch:** `fg_lab/quality_step1_metrics.patch`

## 1. Patch & Unit Tests
- `git apply --check fg_lab/quality_step1_metrics.patch`: `<PASS / FAIL>`
- `python3 fg_lab/test_symptom_metrics.py`: `<PASS / FAIL>`
- `python3 fg_lab/build_quality_smoke.py`: `<PASS / FAIL>`

## 2. Baseline Symptom Report (`fg_lab/quality_reports/baseline/symptoms_report.md`)
Paste the generated Markdown report (from `eval_symptoms.py`) verbatim below:
```markdown
<paste contents of fg_lab/quality_reports/baseline/symptoms_report.md>
```

## 3. Notes / Real Game Clips (Optional)
If you also ran `eval_symptoms.py` on a real 60 fps game capture manifest, paste its table or note which symptom stood out most visually:
```text
<optional notes>
```

## 4. Ready for Step 2?
- [ ] Baseline `symptoms_report.json` saved for Step 2 `--compare` A/B scoring
- [ ] Proceed to Step 2a (Adaptive sharpness behind a flag)
