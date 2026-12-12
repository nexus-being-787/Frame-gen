# Step A Hardware Results — Sweep False Failure (Particle-Pop Scene)

- **Date:** `<YYYY-MM-DD>`
- **Git HEAD (after applying Step A):** `<short hash>`
- **GPU / Mesa / Kernel:** `<paste from fg_lab/RESULTS.md>`

## 1. Patch Apply Check
- `git apply --check fg_lab/step_a_particle_sweep.patch`: `<PASS / FAIL>`

## 2. CPU Self-Check (`--check-particle-scene`)
```text
<paste output of: python3 -B fg_lab/test_params_parity.py --check-particle-scene>
```

## 3. Full 40-Field Sweep (`test_params_parity.py`)
```text
<paste [PER-FIELD SWEEP], [DIRECTIONAL], and [PASS/FAIL] lines>
```

## 4. `verify_all.sh --allow-skip` Summary
```text
<paste Summary table and Overall verdict from fg_lab/RESULTS.md>
```

## Notes / Anomalies
- `<none, or describe any unexpected output>`
