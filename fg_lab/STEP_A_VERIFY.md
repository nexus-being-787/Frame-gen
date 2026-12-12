# Step A Verification — Sweep False Failure (Particle-Pop Scene)

## Summary of Change
- **Root cause:** In `fg_lab/test_params_parity.py`, `make_rich_sequence()` previously popped a bright white circle `(250, 245, 210)` at `(480, 180)` on frame 2. Over the dark scrolling background, that produced `warpErr ≈ 0.70 >> photo_conf_hi (0.11)` (forcing `photoConf = 0.0`, which multiplied `particlePop` by zero) and `staticDelta ≈ 1.21 >> particle_static_hi (0.42)`. As a result, perturbing `particle_static_lo` (`0.20 -> 0.01`) or `particle_static_hi` (`0.42 -> 0.95`) had zero pixel effect.
- **Fix:** Added a static textured lower-right panel (`x=456..628, y=232..352`, identical on frames `0, 1, 2` so optical flow locks to `~0` with high confidence) and a sudden chromatic particle-pop blob (`x=472..612, y=246..338`) on frame 2 whose RGB shift `(-B, +G)` keeps:
  - `staticDelta = ||curr - prev||_2 ∈ [0.22, 0.41]` (strictly inside `[particle_static_lo=0.20, particle_static_hi=0.42]`), and
  - Rec.709 `warpErr = |luma(curr) - luma(prev)| ∈ [0.081, 0.101]` (straddling `(particle_warp_lo=0.08, min(fallback_warp_err=0.10, photo_conf_hi=0.11))`).
- **Rule preserved:** The strict `if zero_effect: return 1` check in `fg_lab/test_params_parity.py` is unchanged — all 40/40 fields must produce a non-zero effect.
- **Added checks:** `--check-particle-scene` CPU self-check in `fg_lab/test_params_parity.py`, wired into `fg_lab/verify_all.sh` as `cpu_unit_particle_pop_scene`.

## Prerequisite
Your repo `HEAD` should have **Phase 2 Step 0** (`c8109e7`) committed cleanly.

## 1. Apply and Verify Patch
```bash
git apply --check fg_lab/step_a_particle_sweep.patch
git apply fg_lab/step_a_particle_sweep.patch
```
(Or on a clean branch: `git am -3 fg_lab/step_a_particle_sweep.patch` if using mailbox format.)

## 2. GLSL Compile-Check (Exact `src/meson.build` Flags)
No GLSL shaders are modified in Step A. To confirm all framegen shaders still compile cleanly with `src/meson.build` flags (`-V <in> --vn <basename> -o <out>`):
```bash
for s in src/shaders/cs_framegen*.comp; do
  base="$(basename "$s")"
  glslangValidator -V "$s" --vn "$base" -o "/tmp/${base}.h"
done
```

## 3. CPU Particle-Pop Scene Self-Check
```bash
python3 -B fg_lab/test_params_parity.py --check-particle-scene
```
Expected: `[OK] Particle-pop scene check: active_px=...` with non-zero `sim_changed_px` for both `lo=0.01` and `hi=0.95`.

## 4. Full 40-Field Sweep + Directional Tests (On Hardware GPU)
```bash
python3 -B fg_lab/test_params_parity.py \
  --runner build-alderlake/src/fg_headless_runner \
  --gamescope build-alderlake/src/gamescope \
  --params fg_lab/fg_params.json
```
Expected:
- `[PER-FIELD SWEEP] Tested 40/40 fields | zero_effect=[]`
- `[DIRECTIONAL] 5/5 passed (...)`
- `[PASS] Phase B Pre-Fixes + Patch-ups complete.`

## 5. One-Command Verification (`verify_all.sh`)
```bash
./fg_lab/verify_all.sh --allow-skip
```
(`--allow-skip` is only for `equivalence_test`, which requires `--frame-gen-dump` from Step B.)

Fill in `fg_lab/STEP_A_RESULTS_TEMPLATE.md` with your real outputs before proceeding to Step B.
