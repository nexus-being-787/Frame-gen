#!/usr/bin/env bash
# FG-Lab Live Game Capture & Automated Telemetry Appender (Step 2 Fixes)
# Defaults to real launch profile: 720p -> 1080p, -F fsr, --framerate-limit 30 (all configurable).
# Prints resolved --frame-gen-print-config before launch and appends all results to fg_lab/RESULTS.md.
set -euo pipefail

BUILD_DIR="build-alderlake"
RESULTS_MD="fg_lab/RESULTS.md"
MINUTES=0
MAX_SKIPPED_PCT="1.0"
GAME_W=1280
GAME_H=720
OUT_W=1920
OUT_H=1080
OUT_HZ=60
UPSCALE_FILTER="fsr"
FPS_LIMIT=30
EXTRA_GS_ARGS=""

if [[ $# -eq 0 ]]; then
  echo "Usage: $0 \"<game command>\" [minutes]  OR  $0 [--minutes N] [--game-w 1280] [--game-h 720] [--out-w 1920] [--out-h 1080] [--filter fsr] [--fps-limit 30] [--extra-gs-args \"...\"] -- <game cmd...>" >&2
  exit 2
fi

GAME_CMD=()
if [[ "${1:-}" != --* ]]; then
  GAME_CMD=(bash -lc "$1")
  if [[ $# -ge 2 ]]; then
    MINUTES="$2"
  fi
else
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --build-dir) BUILD_DIR="$2"; shift 2 ;;
      --results) RESULTS_MD="$2"; shift 2 ;;
      --minutes) MINUTES="$2"; shift 2 ;;
      --max-skipped-pct) MAX_SKIPPED_PCT="$2"; shift 2 ;;
      --game-w) GAME_W="$2"; shift 2 ;;
      --game-h) GAME_H="$2"; shift 2 ;;
      --out-w) OUT_W="$2"; shift 2 ;;
      --out-h) OUT_H="$2"; shift 2 ;;
      --out-hz) OUT_HZ="$2"; shift 2 ;;
      --filter) UPSCALE_FILTER="$2"; shift 2 ;;
      --fps-limit) FPS_LIMIT="$2"; shift 2 ;;
      --extra-gs-args) EXTRA_GS_ARGS="$2"; shift 2 ;;
      --) shift; GAME_CMD=("$@"); break ;;
      *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
  done
fi

if [[ ${#GAME_CMD[@]} -eq 0 ]]; then
  echo "ERROR: Missing game command." >&2
  exit 2
fi

GAMESCOPE_BIN="$BUILD_DIR/src/gamescope"
if [[ ! -x "$GAMESCOPE_BIN" ]]; then
  echo "ERROR: Gamescope binary not found or not executable at $GAMESCOPE_BIN" >&2
  exit 2
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="fg_lab/live_captures/${STAMP}"
mkdir -p "$OUT_DIR"
STATS_JSON="${OUT_DIR}/stats.json"
PACING_CSV="${OUT_DIR}/pacing.csv"
ANALYZER_OUT="${OUT_DIR}/analyzer.md"
CONFIG_JSON="${OUT_DIR}/resolved_config.json"

GS_ARGS=(
  -w "$GAME_W" -h "$GAME_H" -W "$OUT_W" -H "$OUT_H" -r "$OUT_HZ"
  -F "$UPSCALE_FILTER"
  --framerate-limit "$FPS_LIMIT"
  --frame-gen opticalflow --frame-gen-multiplier 2
  --frame-gen-force-vsync --frame-gen-stats
  --frame-gen-stats-json "$STATS_JSON"
  --frame-gen-csv "$PACING_CSV"
)
if [[ -n "$EXTRA_GS_ARGS" ]]; then
  # shellcheck disable=SC2206
  GS_ARGS+=($EXTRA_GS_ARGS)
fi

echo "=== [LIVE CAPTURE] Resolved FrameGen Config ==="
"$GAMESCOPE_BIN" "${GS_ARGS[@]}" --frame-gen-print-config | tee "$CONFIG_JSON"

echo "=== [LIVE CAPTURE] Starting Gamescope (${GAME_W}x${GAME_H} -> ${OUT_W}x${OUT_H}@${OUT_HZ}Hz, -F ${UPSCALE_FILTER}, limit=${FPS_LIMIT}) -> $OUT_DIR ==="
set +e
if [[ "$MINUTES" -gt 0 ]]; then
  DURATION_SEC=$((MINUTES * 60))
  timeout -s INT "${DURATION_SEC}" "$GAMESCOPE_BIN" "${GS_ARGS[@]}" -- "${GAME_CMD[@]}"
  GS_RC=$?
  if [[ "$GS_RC" -eq 124 ]]; then GS_RC=0; fi
else
  "$GAMESCOPE_BIN" "${GS_ARGS[@]}" -- "${GAME_CMD[@]}"
  GS_RC=$?
fi
set -e

if [[ ! -f "$STATS_JSON" ]]; then
  echo "ERROR: $STATS_JSON was not produced (gamescope rc=$GS_RC)" >&2
  exit 1
fi

ANALYZE_ARGS=(
  --stats-json "$STATS_JSON"
  --csv "$PACING_CSV"
  --assert-zero-off-vblank
  --max-skipped-vblank-pct "$MAX_SKIPPED_PCT"
)
if [[ "$MINUTES" -gt 0 ]]; then
  ANALYZE_ARGS+=(--min-duration-sec "$((MINUTES * 60))")
fi

set +e
python3 fg_lab/analyze_track_a_tearing.py "${ANALYZE_ARGS[@]}" >"$ANALYZER_OUT" 2>&1
AN_RC=$?
set -e

cat "$ANALYZER_OUT"

{
  echo ""
  echo "## Live Capture — $STAMP ($( [[ $AN_RC -eq 0 ]] && echo 'PASS' || echo "FAIL (rc=$AN_RC)" ))"
  echo ""
  echo "- **Launch:** \`${GAME_W}x${GAME_H} -> ${OUT_W}x${OUT_H}@${OUT_HZ}Hz, -F ${UPSCALE_FILTER}, --framerate-limit ${FPS_LIMIT}\`"
  echo "- **Command:** \`${GAME_CMD[*]}\`"
  echo "- **Duration cap (min):** \`$MINUTES\`"
  echo "- **Stats JSON:** \`$STATS_JSON\`"
  echo "- **Pacing CSV:** \`$PACING_CSV\`"
  echo ""
  echo "### Resolved Config (\`--frame-gen-print-config\`)"
  echo '```json'
  cat "$CONFIG_JSON"
  echo '```'
  echo ""
  cat "$ANALYZER_OUT"
  echo ""
} >> "$RESULTS_MD"

echo "=== Appended live capture summary to $RESULTS_MD (analyzer rc=$AN_RC) ==="
exit "$AN_RC"
