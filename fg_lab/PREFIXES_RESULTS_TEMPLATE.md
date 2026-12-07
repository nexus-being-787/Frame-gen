# FG-Lab Pre-Fixes (1–4) Real Hardware Results

- **Date:** `<YYYY-MM-DD>`
- **GPU / Driver:** `<e.g., Intel UHD Graphics (ADL-P GT2) / Mesa ANV ...>`
- **Commit / Patch:** `phase_b_prefixes.patch` on top of `phase_b_patchups.patch`

## 1. Patch & Build
- `git apply --check fg_lab/phase_b_prefixes.patch`: `<PASS / FAIL>`
- `ninja -C build-alderlake src/gamescope src/fg_headless_runner`: `<PASS / FAIL>`

## 2. Test Suite Output (`python3 fg_lab/test_params_parity.py`)
Paste exact stdout/stderr here:
```text
<paste output>
```

## 3. Summary Checklist
- [ ] Pre-Fix #1: Partial JSON + `--frame-gen-preset quality` preserves `sharpness == 0.40` (`source: "preset"`)
- [ ] Pre-Fix #2: `--debug-param-echo` bit-exact IEEE-754 match on 40/40 fields (default + custom JSON)
- [ ] Pre-Fix #3: `--frame-gen-print-config` prints all 40 fields + `default`/`preset`/`file`/`CLI` sources
- [ ] Pre-Fix #4: `src/rendervulkan.cpp` & `fg_headless_runner.cpp` UBO `static_assert`s compile cleanly
- [ ] Ready to proceed to **Phase E** (`--frame-gen-stats-json`, `--frame-gen-dump`, upgraded equivalence + order test + automated benchmark table)
