# FG-Lab Phase B Patch-ups — RESULTS_TEMPLATE.md
Fill in from your real Intel i5-12450H Arch Linux run before we proceed to Phase C.

- **`git apply --check fg_lab/phase_b_patchups.patch` exit code (expected `0`):** `<result>`
- **`ninja -C build-alderlake src/gamescope src/fg_headless_runner` exit code (expected `0`):** `<result>`
- **Preset regression (`--frame-gen-preset quality`):** `<paste line>`
- **Strict JSON rejection (5/5 stderr matches):** `<PASS / FAIL>`
- **`[PARITY]` / `[GOLDEN]` `max_abs_diff`:** `<result>`
- **`[PER-FIELD SWEEP]` active / zero_effect:** `<paste line>`
- **`[DIRECTIONAL]` 5/5 output line:** `<paste line>`
- **`[REBASELINE]` confirmed after pass:** `<YES / NO>`
