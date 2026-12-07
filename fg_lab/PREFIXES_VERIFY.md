# FG-Lab Pre-Fixes (1–4) Verification Guide

All commands run from the `gamescope-master` repository root after applying `fg_lab/phase_b_prefixes.patch` on top of `phase_b_patchups.patch`.

## 1. Apply patch & rebuild
```bash
git apply --check fg_lab/phase_b_prefixes.patch
git apply fg_lab/phase_b_prefixes.patch
ninja -C build-alderlake src/gamescope src/fg_headless_runner
```
**Pass criteria:**
- `git apply --check` exits `0` with no errors or warnings.
- `ninja` recompiles `cs_framegen.comp`, `cs_framegen_fp16.comp`, `src/main.cpp`, `src/rendervulkan.cpp`, and `fg_lab/fg_headless_runner.cpp` cleanly with all `static_assert`s passing.

## 2. Verify `--frame-gen-print-config` & partial JSON + preset seeding (Pre-Fixes #1 & #3)
```bash
./build-alderlake/src/gamescope --frame-gen-preset quality --frame-gen-print-config | python3 -m json.tool | head -n 30
```
**Pass criteria:**
- Output is valid JSON containing `"flow_div": {"value": 2, "source": "preset"}` and `"params"` with all **40** keys, each with `"value"` and `"source"` (`"default"`, `"preset"`, `"file"`, or `"CLI"`).
- `sharpness` reports `{"value": 0.4, "source": "preset"}`.

## 3. Run full Pre-Fixes + Patch-ups test suite (includes `--debug-param-echo`, Pre-Fix #2)
```bash
python3 fg_lab/test_params_parity.py \
  --runner build-alderlake/src/fg_headless_runner \
  --gamescope build-alderlake/src/gamescope \
  --params fg_lab/fg_params.json
```
**Pass criteria:**
- `[OK] --frame-gen-print-config prints all 40 fields + sources`
- `[OK] Partial JSON + --frame-gen-preset quality kept sharpness=0.40 (source='preset') and loaded file keys (source='file')`
- `[OK] Full provenance chain verified: default < preset < file < CLI`
- `[OK] --debug-param-echo passed bit-exact IEEE-754 equality on 40/40 fields (default + custom JSON)`
- `[OK] Strict JSON rejection passed with specific stderr matches (5/5 cases)`
- `[PARITY] defaults vs fg_params.json: max_abs_diff=0`
- `[GOLDEN] max_abs_diff<=1`
- `[PER-FIELD SWEEP] Tested 40/40 fields | zero_effect=[]`
- `[DIRECTIONAL] 5/5 passed`
- `[PASS] Phase B Pre-Fixes + Patch-ups complete.`

## 4. Production `uploadConstants` 256-byte limit verification (Pre-Fix #4)
Verified directly in `src/rendervulkan.hpp` and `src/rendervulkan.cpp`:
- `CVulkanCmdBuffer::uploadConstants<PushData>()` (`src/rendervulkan.cpp:1720`) allocates `sizeof(data)` bytes from `CVulkanDevice::m_uploadBuffer` (`upload_buffer_size = 1920 * 1080 * 4 = 8,294,400 B`) via `uploadBufferData(sizeof(data))`, aligned to `m_uUploadAlignment = max(16, minUniformBufferOffsetAlignment)`.
- `CVulkanCmdBuffer::dispatch()` (`src/rendervulkan.cpp:1825`) binds binding `0` as `VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER` with `offset = m_renderBufferOffset` and `range = VK_WHOLE_SIZE` (not `vkCmdPushConstants`).
- Compile-time `static_assert`s in `src/rendervulkan.cpp` and `fg_lab/fg_headless_runner.cpp` verify all three FrameGen UBO structs (`FrameGenLumaPushData_t` = 176 B, `FrameGenFlowPushData_t` = 192 B, `FrameGenPushData_t` = 216 B) are `<= 256 B` (matching `fg_headless_runner`'s 256 B UBO slot, `<= 16384 B` Vulkan minimum `maxUniformBufferRange`, and `<= CVulkanDevice::upload_buffer_size`).
