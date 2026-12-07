# FG-Lab Phase B Fixes — RESULTS_TEMPLATE.md
Fill in from your real Intel i5-12450H Arch Linux run before we proceed to Phase C.

- **`git apply --check fg_lab/phase_b_fixes.patch` exit code (expected `0`):** `<result>`
- **`ninja -C build-alderlake src/gamescope src/fg_headless_runner` exit code (expected `0`):** `<result>`

## `test_params_parity.py --rebaseline` Results
- Strict JSON rejection (`unknown`, `duplicate`, `NaN`, `lo>=hi`): `<PASS / FAIL>`
- `[PARITY] max_abs_diff` (expected `0`): `<result>`
- `[GOLDEN] max_abs_diff` vs Phase A golden (expected `<= 1`): `<result>`
- `[PRECEDENCE] max_abs_diff` (expected `0`): `<result>`
- `[PER-FIELD SWEEP]` active / zero_effect count (expected `40/40`, `[]`): `<paste line>`
- Notes / any unexpected zero-effect fields: `<paste>`
