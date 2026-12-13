#!/usr/bin/env bash
# FG-Lab One-Command Full Verification Suite (Step 2 Fixes)
# - Uses --base <rev> (default HEAD) instead of a hardcoded hash
# - Uses exact src/meson.build glslang/glslangValidator flags (-V --vn <name> -o <out.h>)
# - Reports "PASS (N skipped)" and fails on ANY skip unless --allow-skip is passed
# - Writes fg_lab/RESULTS.md automatically and exits non-zero on failure
set -u

BUILD_DIR="build-alderlake"
SERIES_DIR="fg_lab/patch_series"
RESULTS_MD="fg_lab/RESULTS.md"
BASE_REV="HEAD"
BASE_EXPLICIT=0
ALLOW_SKIP=0
SKIP_SERIES=0
INIT_GOLDEN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --series-dir) SERIES_DIR="$2"; shift 2 ;;
    --results) RESULTS_MD="$2"; shift 2 ;;
    --base) BASE_REV="$2"; BASE_EXPLICIT=1; shift 2 ;;
    --allow-skip) ALLOW_SKIP=1; shift ;;
    --skip-series-check) SKIP_SERIES=1; shift ;;
    --init-golden) INIT_GOLDEN=1; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

ROOT_DIR="$(pwd)"
TMP_DIR="$(mktemp -d /tmp/fg_verify_all.XXXXXX)"
trap 'rm -rf "$TMP_DIR"' EXIT

declare -a CHECK_NAMES=()
declare -a CHECK_STATUS=()
declare -a CHECK_LOGS=()
FAIL_COUNT=0
SKIP_COUNT=0

run_check() {
  local name="$1"
  shift
  local log_file="$TMP_DIR/check_${#CHECK_NAMES[@]}.log"
  echo "=== [RUN] $name ==="
  if "$@" >"$log_file" 2>&1; then
    echo "    -> PASS"
    CHECK_NAMES+=("$name")
    CHECK_STATUS+=("PASS")
    CHECK_LOGS+=("$log_file")
  else
    local rc=$?
    echo "    -> FAIL (rc=$rc)"
    tail -n 15 "$log_file"
    CHECK_NAMES+=("$name")
    CHECK_STATUS+=("FAIL (rc=$rc)")
    CHECK_LOGS+=("$log_file")
    FAIL_COUNT=$((FAIL_COUNT + 1))
  fi
}

record_skip() {
  local name="$1"
  local reason="$2"
  local log_file="$TMP_DIR/check_${#CHECK_NAMES[@]}.log"
  echo "=== [SKIP] $name: $reason ==="
  echo "SKIP: $reason" >"$log_file"
  CHECK_NAMES+=("$name")
  CHECK_STATUS+=("SKIP")
  CHECK_LOGS+=("$log_file")
  SKIP_COUNT=$((SKIP_COUNT + 1))
}

# (a) Patch series check (sequential dependency-ordered apply on a throwaway copy at --base <rev>)
if [[ "$SKIP_SERIES" -eq 1 ]]; then
  record_skip "patch_series_check" "Skipped by --skip-series-check"
elif [[ ! -d "$SERIES_DIR" ]] || ! ls "$SERIES_DIR"/*.patch >/dev/null 2>&1; then
  record_skip "patch_series_check" "No *.patch files found in $SERIES_DIR"
elif ! git rev-parse --verify "${BASE_REV}^{commit}" >/dev/null 2>&1; then
  record_skip "patch_series_check" "Base rev '$BASE_REV' does not resolve to a commit"
elif [[ "$BASE_EXPLICIT" -eq 0 ]] && [[ -f "src/fg_params.hpp" ]] && [[ -f "src/fg_telemetry.hpp" ]]; then
  record_skip "patch_series_check" "HEAD already contains the patch series; pass --base <baseline_rev> to test fresh sequential apply"
else
  run_check "patch_series_check" bash -c "
    set -e
    BASE_SHA=\$(git rev-parse '${BASE_REV}^{commit}')
    CLONE='$TMP_DIR/series_clone'
    git clone -q '$ROOT_DIR' \"\$CLONE\"
    cd \"\$CLONE\"
    git checkout -q \"\$BASE_SHA\" -b series_verify
    for p in '$ROOT_DIR/$SERIES_DIR'/*.patch; do
      echo \"Checking \$(basename \"\$p\")\"
      git apply --check \"\$p\"
      git apply \"\$p\"
    done
    echo \"[OK] All patches applied sequentially in dependency order on \$BASE_SHA\"
  "
fi

# (b) GLSL compile-check using the EXACT same compiler & flags as src/meson.build
run_check "glsl_compile_all_shaders" bash -c "
  set -e
  GLSL_BIN=\$(command -v glslang || command -v glslangValidator || true)
  if [[ -z \"\$GLSL_BIN\" ]]; then
    echo 'Neither glslang nor glslangValidator found in PATH'
    exit 127
  fi
  echo \"Using compiler: \$GLSL_BIN\"
  for s in cs_framegen_luma cs_framegen_pyramid cs_framegen_flow cs_framegen cs_framegen_fp16; do
    echo \"Compiling src/shaders/\${s}.comp (-V --vn \${s})\"
    \"\$GLSL_BIN\" -V \"src/shaders/\${s}.comp\" --vn \"\${s}\" -o '$TMP_DIR'/\${s}.h
  done
  for s in cs_framegen_mask_pack cs_framegen_mask_dp4a cs_framegen_nn_dp4a; do
    echo \"Compiling src/shaders/\${s}.comp (-V --target-env vulkan1.3 --vn \${s})\"
    \"\$GLSL_BIN\" -V --target-env vulkan1.3 \"src/shaders/\${s}.comp\" --vn \"\${s}\" -o '$TMP_DIR'/\${s}.h
  done
  echo '[OK] 8/8 FrameGen + ML Refiner GLSL shaders compiled cleanly with meson flags'
"

# (c) Build gamescope and fg_headless_runner
run_check "build_gamescope_and_runner" ninja -C "$BUILD_DIR" src/gamescope src/fg_headless_runner

GAMESCOPE_BIN="$BUILD_DIR/src/gamescope"
RUNNER_BIN="$BUILD_DIR/src/fg_headless_runner"

# (d1) Resolved config print + sharpness regression test (default, preset, partial-JSON, CLI)
run_check "sharpness_regression_and_config" python3 fg_lab/test_sharpness_regression.py --gamescope "$GAMESCOPE_BIN"

# (d2) Golden regression test
if [[ "$INIT_GOLDEN" -eq 1 ]]; then
  run_check "golden_regression" python3 fg_lab/test_golden.py --runner "$RUNNER_BIN" --init-golden
else
  run_check "golden_regression" python3 fg_lab/test_golden.py --runner "$RUNNER_BIN"
fi

# (d3) Params-parity, provenance, --debug-param-echo (41/41 IEEE-754), 41-field sweep, directional tests
run_check "params_parity_and_param_echo" python3 fg_lab/test_params_parity.py \
  --runner "$RUNNER_BIN" \
  --gamescope "$GAMESCOPE_BIN" \
  --params fg_lab/fg_params.json

# (d4) Sequence mode + symptom smoke evaluation
run_check "sequence_smoke_eval" bash -c "
  set -e
  python3 fg_lab/build_quality_smoke.py --out-dir '$TMP_DIR/quality_smoke'
  python3 fg_lab/eval_symptoms.py \
    --manifest '$TMP_DIR/quality_smoke/manifest.json' \
    --runner '$RUNNER_BIN' \
    --params fg_lab/fg_params.json \
    --methods framegen \
    --out-dir '$TMP_DIR/smoke_rep' \
    --label verify_all_smoke
  cat '$TMP_DIR/smoke_rep/symptoms_report.md'
"

# (d4b) Tile-boundary 8x8 / 16x16 workgroup-edge audit
run_check "tile_boundary_audit" python3 -B fg_lab/test_tile_boundary.py --runner "$RUNNER_BIN" --params fg_lab/fg_params.json

# (d4c) ML Refiner shader ABI + zero-ghosting scene-cut suppression
run_check "ml_refiner_and_scenecut" python3 -B fg_lab/test_ml_refiner_and_scenecut.py --runner "$RUNNER_BIN"

# (d4d) 4x MFG monotonicity + per-pixel static HUD/crosshair protection
run_check "mfg_and_hud_protection" python3 -B fg_lab/test_mfg_and_hud.py --runner "$RUNNER_BIN" --params fg_lab/fg_params.json

# (d4e) 1/4-res nn_dp4a + foreground disocclusion healing + Reflex-style JIT pacing
run_check "disocclusion_and_nn_dp4a" python3 -B fg_lab/test_disocclusion_and_nn_dp4a.py --runner "$RUNNER_BIN" --params fg_lab/fg_params.json

# (d4f) 3-frame temporal history + 7x7 non-local attention + dynamic refresh-target MFG
run_check "three_frame_and_dynamic_mfg" python3 -B fg_lab/test_3frame_and_dynamic_mfg.py --runner "$RUNNER_BIN" --params fg_lab/fg_params.json

# (d5) Equivalence test (explicit SKIP if no dump exists)
DUMP_DIR="${FG_DUMP_DIR:-fg_lab/dump_data}"
if [[ -d "$DUMP_DIR" ]] && ls "$DUMP_DIR"/*meta.json >/dev/null 2>&1; then
  run_check "equivalence_test" python3 fg_lab/test_equivalence.py --runner "$RUNNER_BIN" --dump-dir "$DUMP_DIR"
else
  record_skip "equivalence_test" "No --frame-gen-dump found in '$DUMP_DIR' (set FG_DUMP_DIR=<path> or pass --allow-skip)"
fi

# (e) All CPU unit tests (using CHECK macro — active even under -DNDEBUG)
run_check "cpu_unit_symptom_metrics" python3 -B fg_lab/test_symptom_metrics.py
run_check "cpu_unit_camera_turn_metrics" python3 -B fg_lab/test_camera_turn_metrics.py
run_check "cpu_unit_particle_pop_scene" python3 -B fg_lab/test_params_parity.py --check-particle-scene
run_check "cpu_unit_motion_diagnose" python3 -B fg_lab/diagnose_motion_clips.py --self-test
run_check "cpu_unit_tile_boundary" python3 -B fg_lab/test_tile_boundary.py --self-test
run_check "cpu_unit_flow_histogram" bash -c "
  set -e
  g++ -O2 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -pthread -I. fg_lab/test_flow_hist_unit.cpp -o '$TMP_DIR/test_flow_hist_unit'
  '$TMP_DIR/test_flow_hist_unit'
"
run_check "cpu_unit_params_loader" bash -c "
  set -e
  g++ -O2 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -I. fg_lab/test_params_loader_unit.cpp -o '$TMP_DIR/test_params_loader_unit'
  '$TMP_DIR/test_params_loader_unit'
"
run_check "cpu_unit_ml_refiner_and_scenecut" python3 -B fg_lab/test_ml_refiner_and_scenecut.py --self-test
run_check "cpu_unit_mfg_and_hud" python3 -B fg_lab/test_mfg_and_hud.py --self-test
run_check "cpu_unit_disocclusion_and_nn_dp4a" python3 -B fg_lab/test_disocclusion_and_nn_dp4a.py --self-test
run_check "cpu_unit_three_frame_and_dynamic_mfg" python3 -B fg_lab/test_3frame_and_dynamic_mfg.py --self-test
run_check "cpu_unit_pacing_sim" python3 -B fg_lab/test_pacing_sim.py
run_check "cpu_unit_fg_pacing" bash -c "
  set -e
  g++ -O2 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -Isrc fg_lab/test_fg_pacing_unit.cpp -o '$TMP_DIR/test_fg_pacing_unit'
  '$TMP_DIR/test_fg_pacing_unit'
"

# (f) Collect machine info
CPU_INFO="$(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2- | xargs || echo unknown)"
GPU_INFO="$(lspci 2>/dev/null | grep -iE 'vga|3d|display' | head -n 2 | tr '\n' '; ' || echo unknown)"
MESA_INFO="$(pacman -Q mesa 2>/dev/null || glxinfo -B 2>/dev/null | grep -i 'OpenGL version' || echo unknown)"
KERNEL_INFO="$(uname -sr)"
SESSION_INFO="${XDG_SESSION_TYPE:-unknown} / ${XDG_CURRENT_DESKTOP:-unknown}"
GIT_HEAD="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
NOW_ISO="$(date -Iseconds)"

# Verdict logic: fail on ANY failure, and fail on ANY skip unless --allow-skip
EXIT_CODE=0
if [[ "$FAIL_COUNT" -gt 0 ]]; then
  VERDICT="**FAIL ($FAIL_COUNT failed, $SKIP_COUNT skipped)**"
  EXIT_CODE=1
elif [[ "$SKIP_COUNT" -gt 0 ]]; then
  if [[ "$ALLOW_SKIP" -eq 1 ]]; then
    VERDICT="**PASS ($SKIP_COUNT skipped)**"
    EXIT_CODE=0
  else
    VERDICT="**FAIL ($SKIP_COUNT skipped; pass --allow-skip to permit skips)**"
    EXIT_CODE=1
  fi
else
  VERDICT="**PASS (0 skipped)**"
  EXIT_CODE=0
fi

# (g) Write fg_lab/RESULTS.md automatically
{
  echo "# FG-Lab Verification Results"
  echo ""
  echo "- **Timestamp:** \`$NOW_ISO\`"
  echo "- **Git HEAD:** \`$GIT_HEAD\`"
  echo "- **Base rev:** \`$BASE_REV\`"
  echo "- **CPU:** \`$CPU_INFO\`"
  echo "- **GPU:** \`$GPU_INFO\`"
  echo "- **Mesa:** \`$MESA_INFO\`"
  echo "- **Kernel:** \`$KERNEL_INFO\`"
  echo "- **Session:** \`$SESSION_INFO\`"
  echo "- **Overall:** $VERDICT"
  echo ""
  echo "## Summary"
  echo ""
  echo "| Check | Status |"
  echo "|---|---|"
  for i in "${!CHECK_NAMES[@]}"; do
    echo "| \`${CHECK_NAMES[$i]}\` | ${CHECK_STATUS[$i]} |"
  done
  echo ""
  echo "## Raw Command Outputs"
  echo ""
  for i in "${!CHECK_NAMES[@]}"; do
    echo "### ${CHECK_NAMES[$i]} (${CHECK_STATUS[$i]})"
    echo '```text'
    cat "${CHECK_LOGS[$i]}"
    echo '```'
    echo ""
  done
} > "$RESULTS_MD"

echo "=== Wrote $RESULTS_MD: $VERDICT ==="
exit "$EXIT_CODE"
