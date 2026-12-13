#!/usr/bin/env python3
"""
FG-Lab Pacing Milestone (Step A) — Time-Based VBlank Slot Scheduler Simulator.

Faithfully models the legacy FrameGen scheduler from src/steamcompmgr.cpp and
evaluates pacing quality across 5 deterministic real-frame arrival scenarios:
  1. steady_33_3ms      : exact 33.333 ms (30 FPS on 60 Hz)
  2. uniform_30_46ms    : Uniform(30, 46) ms (mean 38 ms ~ 26.3 FPS)
  3. normal_sigma_5     : Normal(33.333, 5.0) ms clamped to [18, 65] ms
  4. hitch_spikes       : 33.333 ms +/- 1 ms base with periodic 85-130 ms hitches
  5. camera_turn_bursts : steady 33.3 ms cruise alternating with 36-52 ms (+70 ms entry) turn bursts

Metrics reported per scenario (after warmup):
  - content_step_error_std_ms : stdev(dc[m] - Tv) in ms
  - repeat_count / repeat_rate: VBlanks with |dc[m]| < 0.5 ms
  - big_jump_count / big_jump_rate: VBlanks with dc[m] > 1.75 * Tv
  - backward_jump_count       : VBlanks with dc[m] < -0.5 ms
  - mean_display_latency_ms   : mean(v[m] - c[m]) in ms
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence


@dataclass(frozen=True)
class RealFrame:
    frame_id: int
    arrival_ms: float
    content_ms: float
    scene_cut: bool = False


@dataclass(frozen=True)
class VBlankOutput:
    vblank_idx: int
    vblank_ms: float
    content_ms: float
    alpha: float
    is_synthetic: bool
    is_repeat: bool
    pair_prev_id: int
    pair_curr_id: int
    delay_d_ms: float = 0.0


@dataclass(frozen=True)
class PacingMetrics:
    scenario: str
    scheduler: str
    vblank_count: int
    real_frame_count: int
    content_step_error_std_ms: float
    repeat_count: int
    repeat_rate: float
    big_jump_count: int
    big_jump_rate: float
    backward_jump_count: int
    mean_display_latency_ms: float
    p95_display_latency_ms: float
    max_content_step_ms: float


SCENARIO_NAMES = (
    "steady_33_3ms",
    "uniform_30_46ms",
    "normal_sigma_5",
    "hitch_spikes",
    "camera_turn_bursts",
)


def generate_scenario(
    name: str,
    num_frames: int = 300,
    seed: int = 42,
    start_offset_ms: float = 2.0,
) -> List[RealFrame]:
    """Generate a deterministic sequence of real game frames for a named pacing scenario."""
    if name not in SCENARIO_NAMES:
        raise ValueError(f"Unknown scenario '{name}'; expected one of {SCENARIO_NAMES}")

    rng = random.Random(seed)
    frames: List[RealFrame] = []
    t_ms = float(start_offset_ms)

    for i in range(num_frames):
        if i == 0:
            dt = 0.0
        elif name == "steady_33_3ms":
            dt = 1000.0 / 30.0
        elif name == "uniform_30_46ms":
            dt = rng.uniform(30.0, 46.0)
        elif name == "normal_sigma_5":
            dt = max(18.0, min(65.0, rng.gauss(1000.0 / 30.0, 5.0)))
        elif name == "hitch_spikes":
            if i % 35 == 0:
                dt = rng.uniform(85.0, 130.0)
            else:
                dt = max(22.0, min(45.0, rng.gauss(1000.0 / 30.0, 1.0)))
        elif name == "camera_turn_bursts":
            phase = i % 40
            if 15 <= phase < 35:
                # Camera-turn burst: heavy GPU load (entry spike + 36-52 ms jitter)
                if phase == 15:
                    dt = rng.uniform(62.0, 78.0)
                else:
                    dt = rng.uniform(36.0, 52.0)
            else:
                dt = max(28.0, min(38.0, rng.gauss(1000.0 / 30.0, 0.8)))
        else:
            raise AssertionError(name)

        t_ms += dt
        frames.append(RealFrame(frame_id=i, arrival_ms=t_ms, content_ms=t_ms, scene_cut=False))

    return frames


class LegacyScheduler:
    """
    Faithful CPU model of the legacy FrameGen scheduler in src/steamcompmgr.cpp:
      - EMA real-frame interval (0.80 / 0.20 clamped to [8, 100] ms)
      - Optional adaptive multiplier step-down (ema < 1.35*Tv -> 1x, last_delta > 55ms -> 1x)
      - On new real frame N+1 arrival: capture N+1, emit t = 1/mult immediately,
        schedule remaining (mult - 1) subframes (2/mult .. 1.0) on subsequent VBlanks.
      - Optional monotonic sub-frame deferral (max_defer=2 matches HEAD 944f99d;
        max_defer=0 matches pre-deferral legacy).
      - When no new real frame arrives and subframes_remaining == 0, repeats curr_frame.
    """

    def __init__(
        self,
        refresh_hz: float = 60.0,
        mult: int = 2,
        adaptive: bool = True,
        max_defer: int = 2,
    ) -> None:
        self.refresh_hz = float(refresh_hz)
        self.vblank_period_ms = 1000.0 / self.refresh_hz
        self.mult = max(2, min(4, int(mult)))
        self.adaptive = bool(adaptive)
        self.max_defer = max(0, int(max_defer))

    def run(self, frames: Sequence[RealFrame]) -> List[VBlankOutput]:
        if not frames:
            return []

        tv = self.vblank_period_ms
        t_end = frames[-1].arrival_ms + float(self.mult - 1) * tv + 0.5 * tv

        subframes_remaining = 0
        cycle_mult = self.mult
        deferred_real_vblanks = 0
        last_real_vblank_ms: Optional[float] = None
        ema_real_interval_ms = 33.333333

        prev_frame: Optional[RealFrame] = None
        curr_frame: Optional[RealFrame] = None
        pending_real: Optional[RealFrame] = None

        next_arrival_idx = 0
        n_frames = len(frames)
        outputs: List[VBlankOutput] = []

        v_idx = 0
        while True:
            v_ms = v_idx * tv
            if v_ms > t_end:
                break

            # Latch any real frames that arrived on or before this VBlank (latest wins, like HeldCommits)
            while next_arrival_idx < n_frames and frames[next_arrival_idx].arrival_ms <= v_ms:
                pending_real = frames[next_arrival_idx]
                next_arrival_idx += 1

            has_repaint = pending_real is not None
            defer_repaint = False

            if subframes_remaining > 0 and (not has_repaint or deferred_real_vblanks < self.max_defer):
                step = (cycle_mult - subframes_remaining) + 1
                alpha = float(max(1, min(step, cycle_mult))) / float(cycle_mult)
                subframes_remaining -= 1
                if has_repaint:
                    defer_repaint = True
                    deferred_real_vblanks += 1

                assert curr_frame is not None
                if alpha >= 0.99 or prev_frame is None:
                    c_out = curr_frame.content_ms
                    is_synth = False
                else:
                    c_out = (1.0 - alpha) * prev_frame.content_ms + alpha * curr_frame.content_ms
                    is_synth = True

                outputs.append(
                    VBlankOutput(
                        vblank_idx=v_idx,
                        vblank_ms=v_ms,
                        content_ms=c_out,
                        alpha=alpha,
                        is_synthetic=is_synth,
                        is_repeat=False,
                        pair_prev_id=prev_frame.frame_id if prev_frame else curr_frame.frame_id,
                        pair_curr_id=curr_frame.frame_id,
                        delay_d_ms=v_ms - c_out,
                    )
                )
            elif has_repaint:
                assert pending_real is not None
                deferred_real_vblanks = 0
                if last_real_vblank_ms is not None and v_ms > last_real_vblank_ms:
                    delta_ms = v_ms - last_real_vblank_ms
                    if 8.0 <= delta_ms <= 100.0:
                        ema_real_interval_ms = 0.80 * ema_real_interval_ms + 0.20 * delta_ms
                else:
                    delta_ms = ema_real_interval_ms
                last_real_vblank_ms = v_ms

                eff_mult = self.mult
                if self.adaptive:
                    if ema_real_interval_ms < tv * 1.35:
                        eff_mult = 1
                    elif delta_ms > 55.0:
                        eff_mult = 1
                    elif ema_real_interval_ms > 42.0 and eff_mult > 2:
                        eff_mult = 2
                if pending_real.scene_cut:
                    eff_mult = 1

                prev_frame = curr_frame
                curr_frame = pending_real
                if not defer_repaint:
                    pending_real = None

                cycle_mult = eff_mult
                subframes_remaining = eff_mult - 1
                alpha = (1.0 / float(eff_mult)) if eff_mult >= 2 else 1.0

                if eff_mult >= 2 and prev_frame is not None and alpha < 0.99:
                    c_out = (1.0 - alpha) * prev_frame.content_ms + alpha * curr_frame.content_ms
                    is_synth = True
                else:
                    c_out = curr_frame.content_ms
                    is_synth = False

                outputs.append(
                    VBlankOutput(
                        vblank_idx=v_idx,
                        vblank_ms=v_ms,
                        content_ms=c_out,
                        alpha=alpha,
                        is_synthetic=is_synth,
                        is_repeat=False,
                        pair_prev_id=prev_frame.frame_id if prev_frame else curr_frame.frame_id,
                        pair_curr_id=curr_frame.frame_id,
                        delay_d_ms=v_ms - c_out,
                    )
                )
            elif curr_frame is not None:
                # Starvation: no new real frame arrived and no sub-frames left -> repeat curr_frame!
                c_out = curr_frame.content_ms
                outputs.append(
                    VBlankOutput(
                        vblank_idx=v_idx,
                        vblank_ms=v_ms,
                        content_ms=c_out,
                        alpha=1.0,
                        is_synthetic=False,
                        is_repeat=True,
                        pair_prev_id=prev_frame.frame_id if prev_frame else curr_frame.frame_id,
                        pair_curr_id=curr_frame.frame_id,
                        delay_d_ms=v_ms - c_out,
                    )
                )

            v_idx += 1

        return outputs




class SlotScheduler:
    """
    1-to-1 Python mirror of src/fg_pacing.hpp (CFgSlotScheduler):
      - 8-entry real-frame ring with PLL-smoothed content timestamps + regularity detector
      - Adaptive, slew-rate-limited playout delay D from interval EMA, jitter, and late-frame stats
      - Strictly monotonic per-VBlank content time c = clamp(v - D, c_last, c_last + 1.45*Tv)
      - Policies for late frames (hold / extrapolate_limited), true scene cuts, and hitches
    """

    RING_CAP = 8

    def __init__(
        self,
        refresh_hz: float = 60.0,
        min_delay_ms: float = 18.0,
        max_delay_ms: float = 95.0,
        jitter_gain: float = 2.6,
        steady_margin_ratio: float = 0.25,
        late_boost_step_ms: float = 4.0,
        late_boost_decay_ms: float = 0.12,
        late_boost_max_ms: float = 28.0,
        max_slew_up_ms: float = 1.25,
        max_slew_down_ms: float = 0.50,
        max_catchup_step_ratio: float = 1.45,
        late_policy: str = "hold",
        max_extrap_alpha: float = 1.25,
    ) -> None:
        self.refresh_hz = float(refresh_hz)
        self.tv = 1000.0 / self.refresh_hz
        self.min_delay_ms = float(min_delay_ms)
        self.max_delay_ms = float(max_delay_ms)
        self.jitter_gain = float(jitter_gain)
        self.steady_margin_ratio = float(steady_margin_ratio)
        self.late_boost_step_ms = float(late_boost_step_ms)
        self.late_boost_decay_ms = float(late_boost_decay_ms)
        self.late_boost_max_ms = float(late_boost_max_ms)
        self.max_slew_up_ms = float(max_slew_up_ms)
        self.max_slew_down_ms = float(max_slew_down_ms)
        self.max_catchup_step_ratio = float(max_catchup_step_ratio)
        self.late_policy = str(late_policy)
        self.max_extrap_alpha = float(max_extrap_alpha)

    def run(self, frames: Sequence[RealFrame]) -> List[VBlankOutput]:
        if not frames:
            return []

        tv = self.tv
        t_end = frames[-1].arrival_ms + 1.5 * tv

        ring: List[RealFrame] = []
        has_arrivals = False
        last_arrival_ms = 0.0
        ema_dt_ms = 2.0 * tv
        jitter_ms = 0.0
        regularity = 1.0

        delay_d_ms = max(self.min_delay_ms, min(self.max_delay_ms, ema_dt_ms + self.steady_margin_ratio * tv))
        late_boost_ms = 0.0
        has_last_out = False
        last_content_ms = 0.0

        next_arrival_idx = 0
        n_frames = len(frames)
        outputs: List[VBlankOutput] = []

        v_idx = 0
        while True:
            v_ms = v_idx * tv
            if v_ms > t_end:
                break

            while next_arrival_idx < n_frames and frames[next_arrival_idx].arrival_ms <= v_ms:
                f = frames[next_arrival_idx]
                next_arrival_idx += 1

                if not has_arrivals:
                    has_arrivals = True
                    last_arrival_ms = f.arrival_ms
                    c_ms = f.arrival_ms
                else:
                    dt = max(0.5, f.arrival_ms - last_arrival_ms)
                    last_arrival_ms = f.arrival_ms
                    is_hitch = dt > max(65.0, 1.80 * ema_dt_ms)
                    prev_f = ring[-1]
                    if is_hitch:
                        capped_dt = min(dt, 1.35 * ema_dt_ms)
                        ema_dt_ms = max(8.0, min(80.0, 0.88 * ema_dt_ms + 0.12 * capped_dt))
                        jitter_ms = max(0.0, min(30.0, 0.85 * jitter_ms + 0.15 * min(abs(dt - ema_dt_ms), 25.0)))
                        c_ms = max(prev_f.content_ms + 1.0, f.arrival_ms)
                    else:
                        err_dt = abs(dt - ema_dt_ms)
                        ema_dt_ms = max(8.0, min(80.0, 0.88 * ema_dt_ms + 0.12 * max(8.0, min(80.0, dt))))
                        jitter_ms = max(0.0, min(30.0, 0.85 * jitter_ms + 0.15 * err_dt))
                        cv = jitter_ms / max(ema_dt_ms, 1.0)
                        t_reg = max(0.0, min(1.0, (cv - 0.04) / 0.08))
                        regularity = 1.0 - (t_reg * t_reg * (3.0 - 2.0 * t_reg))
                        predicted = prev_f.content_ms + ema_dt_ms
                        phase_err = f.arrival_ms - predicted
                        phase_gain = 0.08 + 0.32 * (1.0 - regularity)
                        c_ms = predicted + phase_gain * phase_err
                        max_drift = max(4.0, 0.60 * jitter_ms)
                        c_ms = max(f.arrival_ms - max_drift, min(f.arrival_ms + max_drift, c_ms))
                        c_ms = max(prev_f.content_ms + 1.0, c_ms)

                ring.append(RealFrame(frame_id=f.frame_id, arrival_ms=f.arrival_ms, content_ms=c_ms, scene_cut=f.scene_cut))
                if len(ring) > self.RING_CAP:
                    ring.pop(0)

            if not ring:
                v_idx += 1
                continue

            steady_margin = self.steady_margin_ratio * tv
            target_d = max(
                self.min_delay_ms,
                min(self.max_delay_ms, ema_dt_ms + steady_margin + self.jitter_gain * jitter_ms + late_boost_ms),
            )
            delta_d = target_d - delay_d_ms
            if delta_d > 0.0:
                delay_d_ms += min(delta_d, self.max_slew_up_ms)
            else:
                delay_d_ms += max(delta_d, -self.max_slew_down_ms)
            delay_d_ms = max(self.min_delay_ms, min(self.max_delay_ms, delay_d_ms))

            target_c = v_ms - delay_d_ms
            if has_last_out:
                max_step = max(1.05, self.max_catchup_step_ratio) * tv
                c_val = max(last_content_ms, min(last_content_ms + max_step, target_c))
            else:
                c_val = target_c

            oldest = ring[0]
            newest = ring[-1]

            if len(ring) == 1 or c_val <= oldest.content_ms:
                c_out = max(oldest.content_ms, last_content_ms) if has_last_out else oldest.content_ms
                alpha = 1.0
                is_synth = False
                prev_id = oldest.frame_id
                curr_id = oldest.frame_id
                late_boost_ms = max(0.0, late_boost_ms - self.late_boost_decay_ms)
            elif c_val <= newest.content_ms:
                p_prev = oldest
                p_curr = newest
                for i in range(len(ring) - 1):
                    if ring[i].content_ms <= c_val <= ring[i + 1].content_ms:
                        p_prev = ring[i]
                        p_curr = ring[i + 1]
                        break
                span = max(p_curr.content_ms - p_prev.content_ms, 1e-3)
                alpha = max(0.0, min(1.0, (c_val - p_prev.content_ms) / span))
                prev_id = p_prev.frame_id
                curr_id = p_curr.frame_id
                if p_curr.scene_cut:
                    alpha = 1.0
                    is_synth = False
                else:
                    is_synth = (0.01 < alpha < 0.99)
                c_out = c_val
                late_boost_ms = max(0.0, late_boost_ms - self.late_boost_decay_ms)
            else:
                late_boost_ms = min(self.late_boost_max_ms, late_boost_ms + self.late_boost_step_ms)
                p_prev = ring[-2]
                prev_id = p_prev.frame_id
                curr_id = newest.frame_id
                if self.late_policy == "extrapolate_limited" and not newest.scene_cut:
                    span = max(newest.content_ms - p_prev.content_ms, 1.0)
                    raw_a = (c_val - p_prev.content_ms) / span
                    alpha = max(1.0, min(self.max_extrap_alpha, raw_a))
                    extrap_c = p_prev.content_ms + alpha * span
                    c_out = max(extrap_c, last_content_ms) if has_last_out else extrap_c
                    is_synth = (alpha > 1.01)
                else:
                    alpha = 1.0
                    is_synth = False
                    c_out = max(newest.content_ms, last_content_ms) if has_last_out else newest.content_ms

            is_rep = has_last_out and (abs(c_out - last_content_ms) < 0.5)
            outputs.append(
                VBlankOutput(
                    vblank_idx=v_idx,
                    vblank_ms=v_ms,
                    content_ms=c_out,
                    alpha=alpha,
                    is_synthetic=is_synth,
                    is_repeat=is_rep,
                    pair_prev_id=prev_id,
                    pair_curr_id=curr_id,
                    delay_d_ms=delay_d_ms,
                )
            )
            has_last_out = True
            last_content_ms = c_out
            v_idx += 1

        return outputs


def compute_metrics(
    outputs: Sequence[VBlankOutput],
    scenario: str,
    scheduler: str,
    real_frame_count: int,
    refresh_hz: float = 60.0,
    warmup_vblanks: int = 4,
) -> PacingMetrics:
    """Compute step-error, repeat, jump, backward-jump, and display-latency metrics."""
    tv = 1000.0 / float(refresh_hz)
    trimmed = list(outputs[warmup_vblanks:])
    if len(trimmed) < 2:
        raise ValueError(f"Need at least 2 post-warmup VBlanks, got {len(trimmed)}")

    steps = [trimmed[i].content_ms - trimmed[i - 1].content_ms for i in range(1, len(trimmed))]
    errors = [dc - tv for dc in steps]
    latencies = [o.vblank_ms - o.content_ms for o in trimmed]

    step_err_std = statistics.pstdev(errors)
    repeat_count = sum(1 for dc in steps if abs(dc) < 0.5)
    big_jump_count = sum(1 for dc in steps if dc > 1.75 * tv)
    backward_jump_count = sum(1 for dc in steps if dc < -0.5)

    n_steps = len(steps)
    sorted_lat = sorted(latencies)
    p95_idx = min(len(sorted_lat) - 1, int(math.floor(0.95 * len(sorted_lat))))

    return PacingMetrics(
        scenario=scenario,
        scheduler=scheduler,
        vblank_count=len(trimmed),
        real_frame_count=real_frame_count,
        content_step_error_std_ms=round(step_err_std, 3),
        repeat_count=repeat_count,
        repeat_rate=round(repeat_count / float(n_steps), 4),
        big_jump_count=big_jump_count,
        big_jump_rate=round(big_jump_count / float(n_steps), 4),
        backward_jump_count=backward_jump_count,
        mean_display_latency_ms=round(statistics.mean(latencies), 3),
        p95_display_latency_ms=round(sorted_lat[p95_idx], 3),
        max_content_step_ms=round(max(steps), 3),
    )


def run_suite(
    refresh_hz: float = 60.0,
    num_frames: int = 300,
    seed: int = 42,
    mult: int = 2,
    adaptive: bool = True,
    max_defer: int = 2,
    scheduler_mode: str = "legacy",
    late_policy: str = "hold",
) -> List[PacingMetrics]:
    results: List[PacingMetrics] = []
    modes = ["legacy", "slots"] if scheduler_mode == "both" else [scheduler_mode]
    for scen in SCENARIO_NAMES:
        frames = generate_scenario(scen, num_frames=num_frames, seed=seed)
        for mode in modes:
            if mode == "legacy":
                sched_name = f"legacy(mult={mult},adapt={int(adaptive)},defer={max_defer})"
                outs = LegacyScheduler(refresh_hz=refresh_hz, mult=mult, adaptive=adaptive, max_defer=max_defer).run(frames)
            elif mode == "slots":
                sched_name = f"slots({late_policy})"
                outs = SlotScheduler(refresh_hz=refresh_hz, late_policy=late_policy).run(frames)
            else:
                raise ValueError(f"Unknown scheduler_mode: {mode}")
            results.append(
                compute_metrics(
                    outs,
                    scenario=scen,
                    scheduler=sched_name,
                    real_frame_count=len(frames),
                    refresh_hz=refresh_hz,
                )
            )
    return results


def format_markdown_table(metrics: Sequence[PacingMetrics]) -> str:
    lines = [
        "| Scenario | Scheduler | VBlanks | Step Err Std (ms) | Repeats (%) | Big Jumps (%) | Backward | Mean Lat (ms) | P95 Lat (ms) | Max Step (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in metrics:
        lines.append(
            f"| `{m.scenario}` | `{m.scheduler}` | {m.vblank_count} | "
            f"{m.content_step_error_std_ms:.2f} | {m.repeat_count} ({m.repeat_rate*100:.1f}%) | "
            f"{m.big_jump_count} ({m.big_jump_rate*100:.1f}%) | {m.backward_jump_count} | "
            f"{m.mean_display_latency_ms:.2f} | {m.p95_display_latency_ms:.2f} | {m.max_content_step_ms:.2f} |"
        )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="FG-Lab Pacing Simulator (Step A: Legacy Baseline)")
    ap.add_argument("--refresh-hz", type=float, default=60.0)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mult", type=int, default=2)
    ap.add_argument("--no-adaptive", action="store_true")
    ap.add_argument("--max-defer", type=int, default=2)
    ap.add_argument("--scheduler", choices=["legacy", "slots", "both"], default="both")
    ap.add_argument("--late-policy", choices=["hold", "extrapolate_limited"], default="hold")
    ap.add_argument("--json-out", type=str, default=None)
    args = ap.parse_args()

    res = run_suite(
        refresh_hz=args.refresh_hz,
        num_frames=args.frames,
        seed=args.seed,
        mult=args.mult,
        adaptive=not args.no_adaptive,
        max_defer=args.max_defer,
        scheduler_mode=args.scheduler,
        late_policy=args.late_policy,
    )
    print(format_markdown_table(res))

    if args.json_out:
        payload: Dict[str, object] = {
            "refresh_hz": args.refresh_hz,
            "frames": args.frames,
            "seed": args.seed,
            "results": [asdict(m) for m in res],
        }
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
