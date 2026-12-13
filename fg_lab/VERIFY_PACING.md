# FG-Lab Pacing Milestone — VERIFY_PACING.md

Verification protocol for the time-based VBlank slot scheduler (`--frame-gen-pacing slots|legacy`, default `legacy`).

## Step A — CPU Pacing Simulator & Legacy Baseline Tests

### 1. Run Step A CPU Unit Tests
```bash
python3 -B fg_lab/test_pacing_sim.py
```
**Pass criteria:**
- Exit code `0`.
- Exact metric unit test passes (repeats, big jumps, backward jumps, step-error std).
- Legacy scheduler on `steady_33_3ms`: `0` repeats, `0` big jumps, `0` backward jumps, `content_step_error_std_ms < 0.5 ms`.
- Legacy scheduler reproduces repeats and jumps on jittery bases (`uniform_30_46ms` repeat rate `>= 10%`, `normal_sigma_5` step std `>= 3.0 ms`, `hitch_spikes` big jumps `>= 5`, `camera_turn_bursts` repeat rate `>= 12%` and big jumps `>= 4`).

### 2. Run Full Simulator Table (Legacy Default vs `--no-adaptive`)
```bash
python3 -B fg_lab/sim_pacing.py --refresh-hz 60 --frames 300 --seed 42
python3 -B fg_lab/sim_pacing.py --refresh-hz 60 --frames 300 --seed 42 --no-adaptive
```
**Pass criteria:** Prints deterministic Markdown metrics table for all 5 scenarios (`steady_33_3ms`, `uniform_30_46ms`, `normal_sigma_5`, `hitch_spikes`, `camera_turn_bursts`).

### 3. Full Suite Regression Check (`verify_all.sh`)
```bash
bash -n fg_lab/verify_all.sh
# On Arch Intel GPU host:
./fg_lab/verify_all.sh --build-dir build-alderlake --allow-skip
```
**Pass criteria:** `cpu_unit_pacing_sim` and all existing checks stay green.

## Step B — Header-Only Slot Scheduler (`src/fg_pacing.hpp`) & Simulator A/B

### 1. Compile & Run `fg_pacing.hpp` C++20 Unit Tests
```bash
g++ -O2 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -Isrc fg_lab/test_fg_pacing_unit.cpp -o /tmp/test_fg_pacing_unit
/tmp/test_fg_pacing_unit
```
**Pass criteria:** Exit code `0`, zero compiler warnings/errors, all PLL, rate-limited `D`, scene-cut hard-cut, late-frame (`HOLD` / `EXTRAPOLATE_LIMITED`), and hitch recovery checks pass.

### 2. Run Legacy vs Slots 5-Scenario A/B Benchmark
```bash
python3 -B fg_lab/sim_pacing.py --refresh-hz 60 --frames 300 --seed 42 --scheduler both
python3 -B fg_lab/test_pacing_sim.py
```
**Pass criteria:** `slots(hold)` achieves `0` backward jumps, `0` big jumps, and large reductions in repeat rate and step-error std on all 4 jittery scenarios at the stated display latency cost.

## Steps C–E — Live Integration, Telemetry & Real-Run Protocol

### 1. Build & Full Verification on Arch Intel Host
```bash
./build_arch_intel.sh
./fg_lab/verify_all.sh --build-dir build-alderlake --allow-skip
```

### 2. Real-Run A/B Protocol (NFS Turns & Sleeping Dogs Dark Scene)
Capture 30–60 s runs comparing `--frame-gen-pacing legacy` vs `--frame-gen-pacing slots` (with `--frame-gen-no-adaptive --frame-gen-scene-cut 0.30` and ML flags off for clean pacing isolation):
```bash
# Legacy baseline
gamescope -W 1280 -H 720 -r 60 --frame-gen opticalflow --frame-gen-pacing legacy --frame-gen-no-adaptive --frame-gen-scene-cut 0.30 \
  --frame-gen-csv /tmp/fg_legacy.csv --frame-gen-stats-json /tmp/fg_legacy.json -- %command%

# Time-based VBlank slot scheduler
gamescope -W 1280 -H 720 -r 60 --frame-gen opticalflow --frame-gen-pacing slots --frame-gen-no-adaptive --frame-gen-scene-cut 0.30 \
  --frame-gen-csv /tmp/fg_slots.csv --frame-gen-stats-json /tmp/fg_slots.json -- %command%
```
Inspect `slot_pacing` (`step_err_std_ms`, `repeat_count`, `repeat_rate`, `mean_delay_d_ms`) in `/tmp/fg_slots.json` vs `/tmp/fg_legacy.json`, and run the CSV triage snippet on `/tmp/fg_legacy.csv` and `/tmp/fg_slots.csv`.
