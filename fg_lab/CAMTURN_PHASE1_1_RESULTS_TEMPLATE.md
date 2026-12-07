# Camera-Turn Robustness — Phase 1.1 Real Hardware Results

- **Date:** `<YYYY-MM-DD>`
- **GPU / Driver:** `<e.g., Intel UHD Graphics (ADL-P GT2) / Mesa ANV ...>`
- **Patch:** `fg_lab/camturn_phase1_1.patch`

## 1. Patch, GLSL Compile-Check & Build
- `git apply --check fg_lab/camturn_phase1_1.patch`: `<PASS / FAIL>`
- `glslangValidator -V src/shaders/cs_framegen_flow.comp`: `<PASS / FAIL>`
- `ninja -C build-alderlake src/gamescope src/fg_headless_runner`: `<PASS / FAIL>`

## 2. Headless Runner Real Scene-Cut Export (`p11_normal` vs `p11_cut`)
Paste exact JSON output lines:
```text
<paste JSON output>
```

## 3. Live `flow_diagnostics` (`HOST_CACHED` + O(N) Histogram CPU µs)
Paste `"flow_diagnostics"` block from `/tmp/fg_p11_live.json`:
```json
<paste flow_diagnostics>
```

## 4. Ready for Phase 2?
- [ ] `scene_cut_from_shader: true` and `readback_host_cached: true` verified
- [ ] Per-call `stats_cpu_us_avg` / `stats_cpu_us_p99` acceptable on compositor thread
- [ ] Proceed to **Phase 2** (global-motion estimation, compensated scene-cut, global-motion fallback, dynamic search/prior, temporal flow stabilization)
