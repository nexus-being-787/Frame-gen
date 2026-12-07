# FG-Lab Phase B — RESULTS_TEMPLATE.md
Fill in from your real Intel i5-12450H Arch Linux run before we proceed to Phase C.

- **`git apply --check fg_lab/phase_b.patch` exit code (expected `0`):** `<result>`
- **`ninja -C build-alderlake src/gamescope src/fg_headless_runner` exit code (expected `0`):** `<result>`

## `test_params_parity.py` Output
- `[PARITY] max_abs_diff` (expected `0`): `<result>`
- `[GOLDEN] Phase B vs Phase A golden max_abs_diff` (expected `0`): `<result>`
- `[SENSITIVITY] modified params max_abs_diff` (expected `> 0`): `<result>`
- Measured `total_ms` with `fg_params.json`: `<ms>`
- Any warnings or issues: `<paste>`
