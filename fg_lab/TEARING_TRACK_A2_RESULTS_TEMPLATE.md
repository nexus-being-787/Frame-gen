# Tearing Fix Milestone — Track A.2 Real Hardware Results

- **Date:** `<YYYY-MM-DD>`
- **Session Type:** `<TTY DRM / KDE Plasma Wayland (AllowTearing=false)>`
- **Game & Resolution:** `<e.g., NFS Most Wanted 1280x800 -> 1920x1200 @ 60 Hz>`
- **Patch:** `fg_lab/tearing_track_a2.patch`

## 1. Patch & Build
- `git apply --check fg_lab/tearing_track_a2.patch`: `<PASS / FAIL>`
- `ninja -C build-alderlake src/gamescope`: `<PASS / FAIL>`

## 2. Analyzer Output (`analyze_track_a_tearing.py`)
Paste exact stdout (including hardware reality table, per-pass GPU p50/p95/p99 table, and CSV cross-check):
```text
<paste output>
```

## 3. Checklist & Readiness for Track B
- [ ] `frametime_source == "actual_present_timestamp"` verified
- [ ] `flips_off_vblank == 0`, `drm_seq_delta_0 == 0`, `wl_feedback_no_vsync == 0`, and CSV/JSON match
- [ ] Per-pass GPU ms (`luma`, `pyramid`, `flow`, `warp`, `total`) populated with real Vulkan timestamps
- [ ] Ready to proceed to **Track B** (edge-tear metric, confidence calibration, and flags 1–5)
