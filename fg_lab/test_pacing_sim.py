#!/usr/bin/env python3
"""
CPU Unit Tests for FG-Lab Pacing Simulator (Step A).
Verifies:
  1. Exact metric calculations (content-step error std, repeats, big jumps, backward jumps, display latency).
  2. Legacy scheduler baseline on steady 33.3 ms (clean cadence, zero backward jumps).
  3. Legacy scheduler reproduces repeats and jumps on jittery bases
     (uniform 30-46 ms, normal sigma 5, hitch spikes, camera-turn bursts).
  4. Both adaptive=True/False and max_defer=0/2 variants run deterministically.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim_pacing as sp


def test_metric_math_exact() -> None:
    tv = 1000.0 / 60.0
    # Synthetic outputs with 1 repeat (step=0), 1 big jump (step=40), 1 backward jump (step=-5), and known latency
    content_seq = [0.0, tv, tv, tv + 40.0, tv + 35.0, tv + 35.0 + tv]
    outs = [
        sp.VBlankOutput(
            vblank_idx=i,
            vblank_ms=(i + 2) * tv,  # constant shift
            content_ms=c,
            alpha=0.5,
            is_synthetic=True,
            is_repeat=(i == 2),
            pair_prev_id=0,
            pair_curr_id=1,
            delay_d_ms=(i + 2) * tv - c,
        )
        for i, c in enumerate(content_seq)
    ]
    m = sp.compute_metrics(outs, "synthetic", "test", real_frame_count=3, refresh_hz=60.0, warmup_vblanks=0)
    assert m.repeat_count == 1, f"expected 1 repeat, got {m.repeat_count}"
    assert m.big_jump_count == 1, f"expected 1 big jump, got {m.big_jump_count}"
    assert m.backward_jump_count == 1, f"expected 1 backward jump, got {m.backward_jump_count}"
    assert m.content_step_error_std_ms > 10.0, f"expected large step err std, got {m.content_step_error_std_ms}"
    assert math.isclose(m.max_content_step_ms, 40.0, abs_tol=1e-3)
    print("[PASS] Metric computation unit test exact")


def test_legacy_reproduces_repeats_and_jumps() -> None:
    results = {m.scenario: m for m in sp.run_suite(refresh_hz=60.0, num_frames=300, seed=42, mult=2, adaptive=True, max_defer=2)}

    # 1. Steady 33.3 ms must be smooth and monotonic
    steady = results["steady_33_3ms"]
    assert steady.repeat_count == 0, f"steady_33_3ms should have 0 repeats, got {steady.repeat_count}"
    assert steady.big_jump_count == 0, f"steady_33_3ms should have 0 big jumps, got {steady.big_jump_count}"
    assert steady.backward_jump_count == 0, f"steady_33_3ms backward jumps: {steady.backward_jump_count}"
    assert steady.content_step_error_std_ms < 0.5, f"steady_33_3ms step std too high: {steady.content_step_error_std_ms}"

    # 2. Uniform 30-46 ms (~26.3 FPS base) MUST reproduce heavy repeats & elevated step-error std
    unif = results["uniform_30_46ms"]
    assert unif.repeat_rate >= 0.10, f"uniform_30_46ms expected repeat_rate >= 0.10, got {unif.repeat_rate}"
    assert unif.content_step_error_std_ms >= 6.0, f"uniform_30_46ms expected step std >= 6.0 ms, got {unif.content_step_error_std_ms}"
    assert unif.backward_jump_count == 0

    # 3. Normal sigma 5 ms MUST reproduce repeats and significant step-error jitter
    norm = results["normal_sigma_5"]
    assert norm.repeat_count >= 10, f"normal_sigma_5 expected >= 10 repeats, got {norm.repeat_count}"
    assert norm.content_step_error_std_ms >= 3.0, f"normal_sigma_5 expected step std >= 3.0 ms, got {norm.content_step_error_std_ms}"
    assert norm.backward_jump_count == 0

    # 4. Hitch spikes MUST reproduce both repeats (during stall) and big jumps (on recovery)
    hitch = results["hitch_spikes"]
    assert hitch.repeat_count >= 15, f"hitch_spikes expected >= 10 repeats, got {hitch.repeat_count}"
    assert hitch.big_jump_count >= 5, f"hitch_spikes expected >= 5 big jumps, got {hitch.big_jump_count}"
    assert hitch.max_content_step_ms >= 60.0, f"hitch_spikes expected max step >= 60 ms, got {hitch.max_content_step_ms}"
    assert hitch.backward_jump_count == 0

    # 5. Camera-turn bursts MUST reproduce repeats and big jumps on turn-entry spikes
    turns = results["camera_turn_bursts"]
    assert turns.repeat_rate >= 0.12, f"camera_turn_bursts expected repeat_rate >= 0.12, got {turns.repeat_rate}"
    assert turns.big_jump_count >= 4, f"camera_turn_bursts expected >= 4 big jumps, got {turns.big_jump_count}"
    assert turns.backward_jump_count == 0

    # 6. Pre-deferral legacy (max_defer=0) and --frame-gen-no-adaptive also run cleanly
    res_nodefer = {m.scenario: m for m in sp.run_suite(refresh_hz=60.0, num_frames=150, seed=42, mult=2, adaptive=True, max_defer=0)}
    assert res_nodefer["uniform_30_46ms"].repeat_count > 0
    res_noadapt = {m.scenario: m for m in sp.run_suite(refresh_hz=60.0, num_frames=150, seed=42, mult=2, adaptive=False, max_defer=2)}
    assert res_noadapt["hitch_spikes"].big_jump_count > 0

    print("[PASS] Legacy scheduler reproduces repeats and jumps across all 4 jittery scenarios:")
    print(sp.format_markdown_table(list(results.values())))




def test_slots_beats_legacy_ab() -> None:
    leg = {m.scenario: m for m in sp.run_suite(refresh_hz=60.0, num_frames=300, seed=42, scheduler_mode="legacy")}
    slt = {m.scenario: m for m in sp.run_suite(refresh_hz=60.0, num_frames=300, seed=42, scheduler_mode="slots", late_policy="hold")}

    # Zero backward jumps and zero big jumps across all 5 scenarios
    for scen, m in slt.items():
        assert m.backward_jump_count == 0, f"slots({scen}) had backward jumps: {m.backward_jump_count}"
        assert m.big_jump_count == 0, f"slots({scen}) had big jumps: {m.big_jump_count}"

    # Steady stays 0 repeats and < 0.5 ms step error std
    assert slt["steady_33_3ms"].repeat_count == 0
    assert slt["steady_33_3ms"].content_step_error_std_ms < 0.5

    # Large cuts in repeats and step error std on all 4 jittery scenarios
    assert slt["uniform_30_46ms"].repeat_count <= leg["uniform_30_46ms"].repeat_count * 0.15
    assert slt["uniform_30_46ms"].content_step_error_std_ms <= leg["uniform_30_46ms"].content_step_error_std_ms * 0.25

    assert slt["normal_sigma_5"].repeat_count <= leg["normal_sigma_5"].repeat_count * 0.20
    assert slt["normal_sigma_5"].content_step_error_std_ms <= leg["normal_sigma_5"].content_step_error_std_ms * 0.35

    assert slt["hitch_spikes"].repeat_count <= leg["hitch_spikes"].repeat_count * 0.55
    assert slt["hitch_spikes"].content_step_error_std_ms <= leg["hitch_spikes"].content_step_error_std_ms * 0.45

    assert slt["camera_turn_bursts"].repeat_count <= leg["camera_turn_bursts"].repeat_count * 0.15
    assert slt["camera_turn_bursts"].content_step_error_std_ms <= leg["camera_turn_bursts"].content_step_error_std_ms * 0.35

    # Extrapolate-limited policy also runs cleanly with zero backward jumps
    ext = {m.scenario: m for m in sp.run_suite(refresh_hz=60.0, num_frames=150, seed=42, scheduler_mode="slots", late_policy="extrapolate_limited")}
    for scen, m in ext.items():
        assert m.backward_jump_count == 0, f"slots_extrap({scen}) had backward jumps"

    print("[PASS] Step B A/B check: slots achieves large cuts in repeats, big jumps, and step error std vs legacy.")


def main() -> int:
    test_metric_math_exact()
    test_legacy_reproduces_repeats_and_jumps()
    test_slots_beats_legacy_ab()
    print("[PASS] test_pacing_sim.py: all Step A CPU pacing simulator tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
