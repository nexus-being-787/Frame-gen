# Tearing Fix Milestone — Track A Verification Guide

All commands run from the `gamescope-master` repository root after applying `fg_lab/tearing_track_a.patch`.

## 1. Apply patch & rebuild `gamescope`
```bash
git apply --check fg_lab/tearing_track_a.patch
git apply fg_lab/tearing_track_a.patch
ninja -C build-alderlake src/gamescope
```
**Pass criteria:**
- `git apply --check` exits `0` cleanly.
- `ninja` compiles `src/main.cpp`, `src/rendervulkan.cpp`, `src/steamcompmgr.cpp`, and `src/Backends/DRMBackend.cpp` cleanly with zero errors.
- Note: Does **not** touch `WaylandBackend.cpp` or `SDLBackend.cpp` (preserves your local KDE `Ctrl+Alt` scancode patch).

## 2. Verify CLI flags are registered
```bash
./build-alderlake/src/gamescope --help | grep -E "frame-gen-(force-vsync|stats-json)"
```
**Pass criteria:**
- Both `--frame-gen-force-vsync` and `--frame-gen-stats-json` appear in `--help`.

## 3. A/B Test (Short 60-second stress run with `--immediate-flips` / VRR)
Run your game (e.g., 30 fps capped) for ~60 seconds **without** `--frame-gen-force-vsync`, then **with** `--frame-gen-force-vsync`:

**Run A (Baseline — flag OFF):**
```bash
./build-alderlake/src/gamescope -w 1280 -h 800 -W 1920 -H 1200 -r 60 \
  --frame-gen opticalflow --frame-gen-multiplier 2 \
  --immediate-flips \
  --frame-gen-stats \
  --frame-gen-stats-json /tmp/fg_track_a_base.json \
  --frame-gen-csv /tmp/fg_track_a_base.csv \
  -- <your_game_command>
```

**Run B (Candidate — `--frame-gen-force-vsync` ON):**
```bash
./build-alderlake/src/gamescope -w 1280 -h 800 -W 1920 -H 1200 -r 60 \
  --frame-gen opticalflow --frame-gen-multiplier 2 \
  --immediate-flips --frame-gen-force-vsync \
  --frame-gen-stats \
  --frame-gen-stats-json /tmp/fg_track_a_vsync.json \
  --frame-gen-csv /tmp/fg_track_a_vsync.csv \
  -- <your_game_command>
```

**Compare A vs B:**
```bash
python3 fg_lab/analyze_track_a_tearing.py \
  --baseline-json /tmp/fg_track_a_base.json \
  --stats-json /tmp/fg_track_a_vsync.json \
  --csv /tmp/fg_track_a_vsync.csv \
  --assert-zero-off-vblank
```
**Pass criteria:**
- `candidate` reports `force_vsync: true`, `flips_off_vblank: 0`, and `flips_async_submitted: 0`.
- `[CSV CROSS-CHECK]` matches `flips_off_vblank == 0`.
- Exits `0` with `[PASS] Track A zero off-vblank & zero async-submitted flips verified.`

## 4. 10-Minute Soak Run (Track A DONE Criterion)
Ensure your session matches `fg_lab/TEARING_TRACK_A_SESSION_REQUIREMENTS.md` (KDE Plasma "Allow tearing in fullscreen windows" **unchecked**, or TTY DRM with `--adaptive-sync` off), then run for `>= 600` seconds:
```bash
./build-alderlake/src/gamescope -w 1280 -h 800 -W 1920 -H 1200 -r 60 \
  --frame-gen opticalflow --frame-gen-multiplier 2 \
  --frame-gen-force-vsync --frame-gen-stats \
  --frame-gen-stats-json /tmp/fg_track_a_10min.json \
  --frame-gen-csv /tmp/fg_track_a_10min.csv \
  -- <your_game_command>

python3 fg_lab/analyze_track_a_tearing.py \
  --stats-json /tmp/fg_track_a_10min.json \
  --csv /tmp/fg_track_a_10min.csv \
  --min-duration-sec 600 \
  --assert-zero-off-vblank
```
**Pass criteria:**
- `elapsed_sec >= 600.0`, `flips_off_vblank == 0`, `flips_async_submitted == 0`, and zero visible horizontal tear lines on screen.
