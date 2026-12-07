# FG-Lab Phase B Fixes — VERIFY.md

## Parameter Precedence Rule (Identical in Production Gamescope & `fg_headless_runner`)
**`built-in defaults < --frame-gen-params <file.json> < explicit CLI flags (--scene-cut, --flow-scale, --sharpness)`**
- Built-in defaults initialize `FgTunableParams_t`.
- If `--frame-gen-params` is provided, the strict JSON loader overrides any keys present in the file (rejecting unknown keys, duplicate keys, NaN/Inf, or inverted `lo >= hi` smoothstep pairs).
- Explicit CLI flags (`--frame-gen-scene-cut`/`--scene-cut`, `--frame-gen-flow-scale`/`--flow-scale`, `--frame-gen-sharpness`/`--sharpness`) ALWAYS win over the JSON file, regardless of argument order.

## Exact Verification Commands (Intel i5-12450H Arch Linux)

### 1. Apply Unified Diff & Rebuild
```bash
cd gamescope-master
git apply --check fg_lab/phase_b_fixes.patch
git apply fg_lab/phase_b_fixes.patch
ninja -C build-alderlake src/gamescope src/fg_headless_runner
```
**Pass criteria:** `git apply --check` exits `0`; both targets compile with zero errors.

### 2. Run Full Strict-JSON, Precedence, Golden Parity (`<= 1 LSB`), & 40-Field Perturbation Suite
```bash
python3 fg_lab/test_params_parity.py --runner build-alderlake/src/fg_headless_runner --params fg_lab/fg_params.json --rebaseline
```
**Pass criteria:**
- `[OK] Strict JSON rejection passed (unknown key, duplicate key, NaN, lo>=hi)`
- `[PARITY] built-in defaults vs fg_params.json: max_abs_diff=0`
- `[GOLDEN] Phase B Fixes vs Phase A golden: max_abs_diff<=1`
- `[PRECEDENCE] params(0.001) + --scene-cut 0.18 vs default: max_abs_diff=0`
- `[PER-FIELD SWEEP] Tested 40/40 fields | active=40 | zero_effect=[]`
- `[PASS] All Phase B Fixes verified`
