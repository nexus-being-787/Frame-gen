# Tearing Fix Milestone — Track A Real Hardware Results

- **Date:** `<YYYY-MM-DD>`
- **Session Type:** `<TTY DRM / KDE Plasma Wayland (AllowTearing=false) / X11>`
- **Game & Resolution:** `<e.g., NFS Most Wanted 1280x800 -> 1920x1200 @ 60 Hz>`
- **Patch:** `fg_lab/tearing_track_a.patch`

## 1. Patch & Build
- `git apply --check fg_lab/tearing_track_a.patch`: `<PASS / FAIL>`
- `ninja -C build-alderlake src/gamescope`: `<PASS / FAIL>`

## 2. A/B Comparison (`analyze_track_a_tearing.py`)
Paste exact stdout from Step 3 (baseline vs `--frame-gen-force-vsync`):
```text
<paste A/B table output>
```

## 3. 10-Minute Soak Run (`--min-duration-sec 600 --assert-zero-off-vblank`)
Paste exact stdout from Step 4:
```text
<paste 10-minute soak output>
```

## 4. Visual Check & Readiness for Track B
- Visible horizontal screen tearing during 10-minute soak: `<NONE / DESCRIBE>`
- [ ] `flips_off_vblank == 0` and `flips_async_submitted == 0` verified in both JSON and CSV
- [ ] Ready to proceed to **Track B** (Edge-tear metric, confidence calibration, and flags 1–5)
