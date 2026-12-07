# Camera-Turn Robustness — Phase 1.2 Real Hardware Results

- **Date:** `<YYYY-MM-DD>`
- **Patch:** `fg_lab/camturn_phase1_2.patch`

## 1. Patch, Unit Test & Build
- `git apply --check fg_lab/camturn_phase1_2.patch`: `<PASS / FAIL>`
- `/tmp/test_flow_hist_unit` output:
```text
<paste output>
```
- `ninja -C build-alderlake src/gamescope src/fg_headless_runner`: `<PASS / FAIL>`

## 2. Ready for Phase 2?
- [ ] Log-spaced 0..512+ px histogram unit test passed
- [ ] Proceed to **Phase 2** (global-motion estimation, compensated scene-cut discrimination, global-motion fallback, dynamic search/prior, temporal flow stabilization)
