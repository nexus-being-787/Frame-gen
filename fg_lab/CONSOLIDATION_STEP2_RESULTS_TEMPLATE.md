# Consolidation Step 2 — Real Hardware Results

- **Date:** `<YYYY-MM-DD>`
- **Patch:** `fg_lab/consolidation_step2_verify_all.patch`

## 1. Patch & One-Command Run (`./fg_lab/verify_all.sh`)
- `git apply --check fg_lab/consolidation_step2_verify_all.patch`: `<PASS / FAIL>`
- `./fg_lab/verify_all.sh` exit code: `<0 / non-zero>`

## 2. Generated `fg_lab/RESULTS.md` Summary Table
Paste the top header + Summary table from `fg_lab/RESULTS.md` (plus the sharpness-regression output):
```markdown
<paste summary from fg_lab/RESULTS.md>
```

## 3. Live Capture (`./fg_lab/live_capture.sh`)
- Exit code: `<0 / non-zero>`
- Appended cleanly to `fg_lab/RESULTS.md`: `<YES / NO>`

## 4. Ready for Step 3?
- [ ] Proceed to **Step 3** (non-finite flow counter + `flow_mag_saturated` sampled-pixel doc) and then **Phase 2**
