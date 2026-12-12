#!/usr/bin/env python3
"""Sharpness-regression & resolved-config provenance test for Gamescope FrameGen.

Verifies that default, preset, partial-JSON + preset, and explicit CLI paths each report
the exact expected sharpness value and source via --frame-gen-print-config, and prints
the resolved config summary so any sharpness regression is immediately visible.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def query_config(gamescope_bin: str, extra_args: list[str]) -> dict:
    cmd = [gamescope_bin, *extra_args, "--frame-gen-print-config"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}\n{res.stderr}")
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    return json.loads(lines[-1])


def check_case(name: str, cfg: dict, exp_sharp: float, exp_src: str, exp_div: int | None = None) -> None:
    params = cfg.get("params", {})
    if len(params) != 40:
        raise AssertionError(f"[{name}] Expected 40 params in --frame-gen-print-config, got {len(params)}")
    sh = params["sharpness"]
    if abs(float(sh["value"]) - exp_sharp) > 1e-4 or sh["source"] != exp_src:
        raise AssertionError(
            f"[{name}] Sharpness regression: expected ({exp_sharp:.2f}, {exp_src!r}), "
            f"got ({sh['value']}, {sh['source']!r})"
        )
    if exp_div is not None and int(cfg["flow_div"]["value"]) != exp_div:
        raise AssertionError(f"[{name}] Expected flow_div={exp_div}, got {cfg['flow_div']}")
    print(f"[OK] {name}: sharpness={sh['value']:.2f} (source={sh['source']}), flow_div={cfg['flow_div']['value']} (source={cfg['flow_div']['source']})")


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify default, preset, and CLI sharpness paths via --frame-gen-print-config")
    ap.add_argument("--gamescope", default="build-alderlake/src/gamescope")
    args = ap.parse_args()

    if not Path(args.gamescope).exists():
        print(f"FAIL: gamescope binary not found at {args.gamescope}", file=sys.stderr)
        return 2

    # 1. Default path (no preset, no params, no CLI override)
    cfg_def = query_config(args.gamescope, [])
    check_case("default", cfg_def, 0.35, "default", exp_div=4)

    # 2. Preset paths
    cfg_qual = query_config(args.gamescope, ["--frame-gen-preset", "quality"])
    check_case("preset:quality", cfg_qual, 0.40, "preset", exp_div=2)

    cfg_perf = query_config(args.gamescope, ["--frame-gen-preset", "performance"])
    check_case("preset:performance", cfg_perf, 0.25, "preset", exp_div=4)

    cfg_bal = query_config(args.gamescope, ["--frame-gen-preset", "balanced"])
    check_case("preset:balanced", cfg_bal, 0.35, "preset", exp_div=4)

    # 3. Partial JSON + preset quality MUST preserve preset sharpness=0.40
    with tempfile.TemporaryDirectory(prefix="fg_sharp_reg_") as td:
        partial_p = Path(td) / "partial.json"
        partial_p.write_text(json.dumps({"ycocg_gamma": 1.10}))
        cfg_part = query_config(
            args.gamescope,
            ["--frame-gen-preset", "quality", "--frame-gen-params", str(partial_p)],
        )
        check_case("partial-json+preset:quality", cfg_part, 0.40, "preset", exp_div=2)

        # 4. Explicit CLI override MUST win over preset and file
        cfg_cli = query_config(
            args.gamescope,
            [
                "--frame-gen-preset", "quality",
                "--frame-gen-params", str(partial_p),
                "--frame-gen-sharpness", "0.55",
            ],
        )
        check_case("cli-override", cfg_cli, 0.55, "CLI", exp_div=2)

    print("\n--- Resolved Config Snapshot (--frame-gen-preset quality) ---")
    print(json.dumps(cfg_qual, indent=2))
    print("[PASS] Sharpness regression test passed across default, preset, partial-JSON, and CLI paths.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
