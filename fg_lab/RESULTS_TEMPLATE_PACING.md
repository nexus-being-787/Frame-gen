# FG-Lab Pacing Milestone — RESULTS_TEMPLATE_PACING.md

Record measured simulator and hardware run numbers here (no estimates).

## Step A — CPU Simulator Baseline (`legacy`)
- **Command:** `python3 -B fg_lab/sim_pacing.py --refresh-hz 60 --frames 300 --seed 42`
- **Git HEAD:** `<paste git rev-parse --short HEAD>`

| Scenario | Scheduler | VBlanks | Step Err Std (ms) | Repeats (%) | Big Jumps (%) | Backward | Mean Lat (ms) | P95 Lat (ms) | Max Step (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `steady_33_3ms` | `legacy` | `<N>` | `<ms>` | `<n (%)>` | `<n (%)>` | `<n>` | `<ms>` | `<ms>` | `<ms>` |
| `uniform_30_46ms` | `legacy` | `<N>` | `<ms>` | `<n (%)>` | `<n (%)>` | `<n>` | `<ms>` | `<ms>` | `<ms>` |
| `normal_sigma_5` | `legacy` | `<N>` | `<ms>` | `<n (%)>` | `<n (%)>` | `<n>` | `<ms>` | `<ms>` | `<ms>` |
| `hitch_spikes` | `legacy` | `<N>` | `<ms>` | `<n (%)>` | `<n (%)>` | `<n>` | `<ms>` | `<ms>` | `<ms>` |
| `camera_turn_bursts` | `legacy` | `<N>` | `<ms>` | `<n (%)>` | `<n (%)>` | `<n>` | `<ms>` | `<ms>` | `<ms>` |

## Step A Unit Test & `verify_all.sh`
- `python3 -B fg_lab/test_pacing_sim.py`: `<PASS / FAIL>`
- `bash -n fg_lab/verify_all.sh`: `<PASS / FAIL>`

## Step B — `legacy` vs `slots` Simulator A/B (`src/fg_pacing.hpp`)
- **Command:** `python3 -B fg_lab/sim_pacing.py --refresh-hz 60 --frames 300 --seed 42 --scheduler both`
- **C++ Unit Test (`test_fg_pacing_unit.cpp`):** `<PASS / FAIL>`

| Scenario | Legacy Step Std (ms) | Slots Step Std (ms) | Legacy Repeats | Slots Repeats | Legacy Big Jumps | Slots Big Jumps | Mean Latency Delta (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `steady_33_3ms` | `<ms>` | `<ms>` | `<n>` | `<n>` | `<n>` | `<n>` | `<+ms>` |
| `uniform_30_46ms` | `<ms>` | `<ms>` | `<n>` | `<n>` | `<n>` | `<n>` | `<+ms>` |
| `normal_sigma_5` | `<ms>` | `<ms>` | `<n>` | `<n>` | `<n>` | `<n>` | `<+ms>` |
| `hitch_spikes` | `<ms>` | `<ms>` | `<n>` | `<n>` | `<n>` | `<n>` | `<+ms>` |
| `camera_turn_bursts` | `<ms>` | `<ms>` | `<n>` | `<n>` | `<n>` | `<n>` | `<+ms>` |
