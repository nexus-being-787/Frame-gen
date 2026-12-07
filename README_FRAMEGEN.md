# Gamescope Vulkan Compute Frame Generation + FG-Lab

A custom Gamescope fork implementing a **pre-FSR, game-resolution Vulkan compute optical-flow frame generation pipeline** (`30 → 60 fps` and `2x–4x` MFG) alongside **FG-Lab**, a headless Vulkan measurement, regression, and perceptual-quality evaluation suite.

Tuned and verified on **Intel Core i5-12450H (Alder Lake-H GT2 / Xe-LP, 48 EUs, Mesa ANV)** on **Arch Linux (KDE Plasma Wayland & TTY DRM)**.

---

## Architecture

### 1. Pre-FSR Vulkan Compute Pipeline
Frame generation runs at **game resolution before upscaling** (so Gamescope's native FSR/NIS/SGSR + RCAS and overlays operate identically on both real and synthetic frames):

1. **Pass 1A (`src/shaders/cs_framegen_luma.comp`)** — 1/4-res `RG8_UNORM` smoothed luma + adaptive 8-bit Census transform.
2. **Pass 1A-Pyr (`src/shaders/cs_framegen_pyramid.comp`)** — 1/8-res and 1/16-res `RG8_UNORM` Gaussian/Census pyramid.
3. **Pass 1B (`src/shaders/cs_framegen_flow.comp`)** — 3-level coarse-to-fine symmetric intermediate optical flow, temporal warm-start, 3×3 symmetric Lucas–Kanade sub-pixel refinement, divergence-based occlusion mask, and frame-level global scene-cut detection (exported via 1×1 `RGBA16F` metadata texture at `binding = 2` / `dst_chroma`).
4. **Pass 2 (`src/shaders/cs_framegen.comp` & `src/shaders/cs_framegen_fp16.comp`)** — Best-of-4 flow upsampling with early-out, directional background-flow disocclusion inpainting, YCoCg variance clipping, particle/flicker guard, static HUD lock (`--frame-gen-mask`), and motion-adaptive RCAS-lite sharpening. Native FP16 (`cs_framegen_fp16.comp`) is auto-selected when the Vulkan device supports `shaderFloat16`.

### 2. Pacing, VSync & Telemetry
- **Decoupled GPU submission**: `prepCmd` (history copy + luma + pyramid + flow) submits immediately and chains onto the compositor command buffer via Gamescope's Vulkan timeline semaphore.
- **Strictly monotonic presentation**: Real and synthetic frames present in monotonic content-time order (`0.5 → 1.0 → 1.5 → 2.0`) with MangoApp commit-ID updates so overlays report the true output frame rate.
- **Zero-tearing enforcement (`--frame-gen-force-vsync`)**: Forces vblank-aligned `FlipType::Normal`, disables tearing present-time predictions, clamps `Present(..., async=false)`, and suppresses `DRM_MODE_PAGE_FLIP_ASYNC`.
- **Hardware-reality telemetry (`--frame-gen-stats-json`, `--frame-gen-csv`)**: Records kernel DRM page-flip sequence deltas (`drm_seq_delta_0`, `drm_seq_delta_gt_1`), Wayland `wp_presentation` vsync flags (`wl_feedback_no_vsync`), actual present-time jitter, per-pass GPU `avg/p50/p95/p99` ms (`luma`, `pyramid`, `flow`, `warp`, `total`), real shader scene-cut flags/diffs, and O(N) log-spaced `0..512+ px` flow-magnitude percentiles over `HOST_CACHED` async readback.
- **Params-as-data (`--frame-gen-params`)**: All 40 tunable shader constants live in one scalar-layout block (`src/fg_params.hpp` ↔ `src/shaders/fg_params_block.h`, 160 bytes) with strict JSON validation, per-field bounds, provenance tracking (`default` / `preset` / `file` / `CLI`), and GPU bit-exact `--debug-param-echo`.

---

## Building (Arch Linux)

### Dependencies
```bash
sudo pacman -S meson ninja cmake pkgconf glslang vulkan-headers vulkan-icd-loader \
  wayland wayland-protocols libdrm libx11 libxcb libxcomposite libxdamage libxfixes \
  libxmu libxrender libxres libxtst libxxf86vm sdl2 pipewire libcap libdisplay-info \
  libei libliftoff luajit seatd xorg-xwayland hwdata stb python python-numpy python-opencv
```

### Configure & Compile
```bash
meson setup build-alderlake --buildtype=release
ninja -C build-alderlake src/gamescope src/fg_headless_runner
```

### Optional GLSL Validation
```bash
for s in cs_framegen_luma cs_framegen_pyramid cs_framegen_flow cs_framegen cs_framegen_fp16; do
  glslangValidator -V "src/shaders/${s}.comp" -o "/tmp/${s}.spv"
done
```

---

## Quick Start

### 30 → 60 fps Gameplay (Recommended)
Cap the game internally (or with MangoHud / `-r 30` in-game cap) to a steady **30 fps**, then launch through Gamescope at **60 Hz**:

```bash
./build-alderlake/src/gamescope -w 1280 -h 800 -W 1920 -H 1200 -r 60 \
  -F fsr --fsr-sharpness 5 \
  --frame-gen opticalflow --frame-gen-multiplier 2 \
  --frame-gen-force-vsync \
  -- <your_game_command>
```

### Session VSync Requirements
- **KDE Plasma 6 (Wayland)**: System Settings → Display & Monitor → Compositor → uncheck **"Allow tearing in fullscreen windows"** (`AllowTearing=false` in `~/.config/kwinrc`).
- **TTY / DRM session (`gamescope -e`)**: Disable `--adaptive-sync` for fixed 30→60 cadence. See `fg_lab/TEARING_TRACK_A_SESSION_REQUIREMENTS.md` for full details.

---

## CLI Reference

| Flag | Description |
|---|---|
| `--frame-gen <off\|duplicate\|blend\|opticalflow>` | Enable FrameGen mode |
| `--frame-gen-multiplier <2\|3\|4>` | Output frame multiplier (default `2`) |
| `--frame-gen-preset <quality\|balanced\|performance\|low-latency>` | Resolution/sharpness/budget preset |
| `--frame-gen-params <fg_params.json>` | Load all 40 tunable shader constants (strict JSON) |
| `--frame-gen-print-config` | Print all 40 active parameters + provenance (`default`/`preset`/`file`/`CLI`) and exit |
| `--frame-gen-force-vsync` | Block async/immediate & off-vblank VRR flips while FrameGen is active |
| `--frame-gen-flow-div <2\|4>` | Flow resolution divisor (`4` = quarter-res, `2` = half-res) |
| `--frame-gen-scene-cut <float>` | Scene-cut luma-delta threshold (default `0.18`) |
| `--frame-gen-flow-scale <float>` | Motion vector scale multiplier (default `1.0`) |
| `--frame-gen-sharpness <0..1>` | Synthetic-frame adaptive sharpening |
| `--frame-gen-mask <x,y,w,h>` | Normalized `0..1` static HUD lock rectangle |
| `--frame-gen-auto-budget` | Closed-loop GPU-budget quality controller |
| `--frame-gen-low-latency` | Tighter midpoint pacing & stale-subframe drop |
| `--frame-gen-no-adaptive` | Disable automatic hitch/stutter multiplier throttling |
| `--frame-gen-debug <off\|split\|flow\|conf\|occl>` | Visual debug overlays + 0–4 ms GPU timing bar |
| `--frame-gen-stats` | Log Vulkan per-pass GPU timestamps to stderr |
| `--frame-gen-stats-json <path>` | Write live flip-timing, hardware-reality, GPU p50/p95/p99 & flow-diagnostic JSON |
| `--frame-gen-csv <path>` | Write per-frame pacing & flow-diagnostic CSV |

Precedence order: **built-in defaults < `--frame-gen-preset` < `--frame-gen-params` < explicit CLI flags**.

---

## FG-Lab: Headless Verification & Quality Suite

Every claim and optimization is verified through `fg_lab/`:

| Command | What It Verifies |
|---|---|
| `python3 fg_lab/test_golden.py --init-golden` (then without `--init-golden`) | Per-device deterministic golden regression on exact production SPIR-V |
| `python3 fg_lab/test_params_parity.py` | Preset provenance, partial-JSON seeding, `--debug-param-echo` bit-exact IEEE-754 40/40 round-trip, strict JSON rejection, 40-field sweep, 5 directional tests |
| `python3 fg_lab/test_symptom_metrics.py` | Unit tests for sharpness ratio, Immerkaer grain match, ghost energy, GPU/DIS halo error, 30 Hz temporal pulsing, HUD stability, and latency model |
| `python3 fg_lab/test_camera_turn_metrics.py` | Unit tests for `turn_judder`, synthetic camera-turn clips, and skipped-vblank threshold |
| `g++ -O2 -std=c++20 -pthread -I. fg_lab/test_flow_hist_unit.cpp -o /tmp/t && /tmp/t` | Log-spaced `0..512+ px` flow histogram accuracy (100–300 px + saturation counter) & per-call CPU µs benchmark |
| `python3 fg_lab/build_quality_smoke.py && python3 fg_lab/eval_symptoms.py` | Per-tag (`night-vision`, `fast-pan`, `HUD`, `particles`) symptom benchmark vs `duplicate`/`blend` |
| `python3 fg_lab/build_camera_turn_clips.py && python3 fg_lab/eval_symptoms.py --manifest fg_lab/camera_turn_smoke/manifest.json` | Camera-turn rotation + parallax + motion-blur judder & fallback benchmark |
| `python3 fg_lab/analyze_track_a_tearing.py --stats-json <json> --csv <csv> --assert-zero-off-vblank --max-skipped-vblank-pct 1.0` | Verifies zero off-vblank flips, DRM/Wayland hardware reality, CSV/JSON consistency, and per-pass GPU percentiles |

---

## Measured Data (Observed Results Only)

No estimated or unverified performance claims are listed here. Recorded measurements from real runs:

- **Intel Core i5-12450H UHD (Mesa ANV, `--frame-gen-stats`, 57-frame window)**:
  - `framegen warp`: **1882 µs avg** (`1.88 ms`)
  - `fsr+overlays`: **4638 µs avg** (`4.64 ms`)
- **Live Playtest — Call of Duty: Black Ops 1 (Intel i5-12450H UHD, 30 → 60 fps)**:
  - Steady **16.7 ms** per frame at **~30% GPU usage**
- **CPU Flow-Stats Micro-Benchmark (`fg_lab/test_flow_hist_unit.cpp`, `-O2`, 500 calls on `320×200` RGBA16F)**:
  - Log-spaced 256-bin `0..512+ px` histogram: **93.80 µs avg**, **92.02 µs p50**, **119.05 µs p99**

---

## Repository Layout

- `src/shaders/cs_framegen*.comp`, `src/shaders/fg_params_block.h` — Production Vulkan compute shaders & shared 40-float parameter block
- `src/fg_params.hpp` — Shared C++ parameter block, bounds table, strict JSON parser, provenance formatter
- `src/fg_telemetry.hpp` — Thread-safe DRM/Wayland reality, present-time jitter, per-pass GPU percentiles, and log-spaced flow histogram
- `src/rendervulkan.cpp`, `src/steamcompmgr.cpp`, `src/Backends/DRMBackend.cpp`, `src/Backends/WaylandBackend.cpp` — Compositor integration, flip-sync enforcement, async readback & GPU timestamp queries
- `fg_lab/` — Headless Vulkan runner (`fg_headless_runner.cpp`), parameter configs (`fg_params.json`, `fg_param_bounds.json`), unit/regression tests, smoke dataset builders, symptom/tearing analyzers, capture protocol (`REAL_GAME_CAPTURE_PROTOCOL.md`), and per-phase `*_VERIFY.md` / `*_RESULTS_TEMPLATE.md` guides
