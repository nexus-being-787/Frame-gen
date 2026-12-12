# Motion-Artifact Milestone — Step A Verification (D1 Scene-Cut Test Fix)

## Summary of Change
- **Root cause:** In `fg_lab/test_params_parity.py`, D1 previously ran `scene_cut_thresh=0.001` with default `sharpness=0.25` and asserted `d1_err < 1e-3`. Because RCAS-lite sharpening in `src/shaders/cs_framegen.comp` runs after scene-cut fallback, `currColor` was still sharpened, causing a false failure even when scene-cut fallback engaged properly.
- **Fix (`fg_lab/test_params_parity.py`)**:
  - Runs both the baseline (`sharpness=0.0`) and scene-cut (`scene_cut_thresh=0.001, sharpness=0.0`) through `run_seq_with(...)`.
  - Asserts **both**:
    1. `d1_err <= 0.5` (8-bit levels tolerance), and
    2. `d1_base_err > 0.0 and d1_err < 0.25 * d1_base_err` (scene-cut error must be `< 25%` of baseline error).
  - Prints `D1_sc=<err>/base=<base_err>` in `[DIRECTIONAL]`.

## 1. Apply Patch
Applies cleanly on `0e3cc25` (Step A contingency), `aa34fa2` (Step A), or `5854400` (Step B):
```bash
git apply --check motion_step_a_d1_fix.patch
git apply motion_step_a_d1_fix.patch
```

## 2. GLSL Compile-Check (Exact `src/meson.build` Flags)
No GLSL shaders are modified in Step A. To confirm all framegen shaders compile cleanly with `src/meson.build` flags:
```bash
for s in src/shaders/cs_framegen*.comp; do
  base="$(basename "$s")"
  glslangValidator -V "$s" --vn "$base" -o "/tmp/${base}.h"
done
```

## 3. Run `test_params_parity.py` & `verify_all.sh` on Hardware
```bash
python3 -B fg_lab/test_params_parity.py \
  --runner build-alderlake/src/fg_headless_runner \
  --gamescope build-alderlake/src/gamescope \
  --params fg_lab/fg_params.json

./fg_lab/verify_all.sh --allow-skip
```
Expected:
- `[PER-FIELD SWEEP] Tested 40/40 fields | zero_effect=[] | ...`
- `[DIRECTIONAL] 5/5 passed (D1_sc=.../base=..., ...)`
- `verify_all.sh` exits `0` (`PASS (1 skipped)` if no dump exists yet, or `PASS (0 skipped)` with `FG_DUMP_DIR`).

Fill in `fg_lab/MOTION_STEP_A_D1_RESULTS_TEMPLATE.md` before proceeding to **Step B (real-clip dark-scene diagnosis + confident-wrong metric)**.
