# Consolidation Step 1 — Verification Guide

## Base Handling (Important)
Commit your existing Phase A / FrameGen v1–v13 working tree as your local baseline commit first (e.g., tag it `local-phase-a-base`), then apply the series on a scratch branch with `git am -3`:

```bash
# 1. Commit your current Phase A working tree as the local baseline
git add -A
git commit -m "Local Phase A baseline"
git tag -f local-phase-a-base

# 2. Create a scratch branch and apply all patches in dependency order
git checkout -b fg-consolidated local-phase-a-base
git am -3 fg_lab/patch_series/*.patch
```

## Option A — Dependency-Ordered Dry-Run on a Throwaway Copy
Always apply patches sequentially in dependency order on a throwaway copy checked out at `<base_rev>` (e.g., `local-phase-a-base` or `HEAD`):

```bash
BASE_REV="${1:-local-phase-a-base}"
TMP=$(mktemp -d /tmp/fg_series_check.XXXXXX)
git clone -q . "$TMP"
(
  cd "$TMP"
  git checkout -q "$BASE_REV" -b series-check
  for p in "$OLDPWD"/fg_lab/patch_series/*.patch; do
    git apply --check "$p" && git apply "$p" || exit 1
  done
  echo "[PASS] All patches applied sequentially in dependency order on $BASE_REV"
)
rm -rf "$TMP"
```

## Option B — Apply Directly via `git am -3` on a Scratch Branch
```bash
git checkout -b fg-consolidated <base_rev>
git am -3 fg_lab/patch_series/*.patch
```
**Pass criteria:**
- All patches apply cleanly in dependency order with zero conflicts and zero binary `.pyc` blobs.

## Compile-Check All 5 FrameGen Shaders (Exact `src/meson.build` Flags) & Build
```bash
GLSL_BIN=$(command -v glslang || command -v glslangValidator)
for s in cs_framegen_luma cs_framegen_pyramid cs_framegen_flow cs_framegen cs_framegen_fp16; do
  "$GLSL_BIN" -V "src/shaders/${s}.comp" --vn "${s}" -o "/tmp/${s}.h"
done
ninja -C build-alderlake src/gamescope src/fg_headless_runner
```
