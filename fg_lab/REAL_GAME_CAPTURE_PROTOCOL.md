# Real-Game Lossless 60 fps Capture Protocol (Black Ops 1, NFS, optional RDR 2)

Use this protocol to capture lossless 60 fps ground-truth clips for `fg_lab/eval_symptoms.py` (even frames = 30 fps inputs, odd frames = 60 fps ground-truth midpoints).

## 1. Hardware Scope & RDR 2 Note
- **Primary 60 fps ground-truth targets (Intel i5-12450H UHD):** **Black Ops 1** and **NFS Most Wanted** can hold a locked native 60 fps at 720p/800p with FrameGen OFF, yielding clean 60 fps ground-truth triplets.
- **RDR 2 (optional):** RDR 2 cannot hold native 60 fps on the i5-12450H UHD laptop, so 60 fps ground-truth RDR 2 clips are **optional** (only capture if running on a faster machine or at ultra-low resolution). On this laptop, you can still capture native **30 fps** RDR 2 clips and evaluate them with `eval_symptoms.py` in **reference-free mode** (`turn_step_alternation`, `sharpness_ratio`, `grain_ratio`, `flow_stats`, and live `--frame-gen-stats-json` / CSV diagnostics).

## 2. In-Game Setup
- Lock the game to **native 60 fps** with **FrameGen OFF** (zero duplicate frames in source).
- Keep motion blur **ON** for `camera-turn` / `motion-blur` stress clips.
- Disable MangoHud / Steam overlay during capture unless specifically capturing a `HUD` clip.

## 3. Lossless 60 fps Recording (Arch Linux / Wayland)
- **Privilege note for `kmsgrab`:** FFmpeg's `-f kmsgrab` requires `CAP_SYS_ADMIN` (either run with `sudo` or grant `sudo setcap cap_sys_admin+ep $(which ffmpeg)`).
- **Recommended rootless Wayland alternative (KDE Plasma):** Use **OBS Studio (PipeWire Window/Screen Capture)** with **Output → Custom FFmpeg → `ffv1` or `libx264rgb` (`crf=0`)** at 60 fps, or `gpu-screen-recorder` in lossless mode.

```bash
# Option A: FFmpeg kmsgrab (requires CAP_SYS_ADMIN / sudo)
sudo ffmpeg -f kmsgrab -framerate 60 -i - -vf 'hwdownload,format=bgr0' \
  -c:v libx264rgb -crf 0 -preset ultrafast -t 8 capture_60fps.mkv
```

## 4. Extract Clean 60 fps PNG Triplet Sequence (61 frames = 1.0 s)
Use modern FFmpeg `-fps_mode passthrough` (replaces deprecated `-vsync 0`) to preserve exact source frames without dropping or duplicating:
```bash
mkdir -p fg_lab/real_clips/nfs_turn_01
ffmpeg -i capture_60fps.mkv -ss 00:00:02.0 -frames:v 61 -fps_mode passthrough \
  fg_lab/real_clips/nfs_turn_01/frame_%04d.png
```

## 5. Recommended Clips & Scenario Tags
| Clip ID | Game | Required? | Action to Perform | Tags | Normalized `hud_rects` `[x, y, w, h]` |
|---|---|---|---|---|---|
| `bo1_whip_01` | Black Ops 1 | Primary | Quick 90° mouse flick indoors with HUD | `["camera-turn", "HUD"]` | `[[0.02, 0.02, 0.18, 0.18], [0.78, 0.82, 0.20, 0.16]]` |
| `nfs_hairpin_01` | NFS Most Wanted | Primary | High-speed hairpin drift + camera swing | `["camera-turn", "fast-pan", "HUD"]` | `[[0.00, 0.65, 0.20, 0.35], [0.80, 0.65, 0.20, 0.35]]` |
| `rdr2_horse_turn_01` | RDR 2 | Optional (30 fps ref-free on laptop) | Camera orbit around Arthur + trees parallax | `["camera-turn", "rotation-parallax", "HUD"]` | `[[0.02, 0.72, 0.16, 0.24]]` |

## 6. Manifest Format (`fg_lab/real_clips/manifest.json`)
```json
{
  "dataset": "real_game_camera_turns",
  "fps_source": 60.0,
  "fps_input": 30.0,
  "clips": [
    {
      "clip_id": "bo1_whip_01",
      "game": "Black Ops 1",
      "split": "test",
      "base_fps": 30.0,
      "tags": ["camera-turn", "HUD"],
      "hud_rects": [[0.02, 0.02, 0.18, 0.18], [0.78, 0.82, 0.20, 0.16]],
      "frames_dir": "bo1_whip_01",
      "frames": ["frame_0001.png", "frame_0002.png", "..."],
      "license": "personal-capture-not-redistributed"
    }
  ]
}
```
Run `python3 fg_lab/eval_symptoms.py --manifest fg_lab/real_clips/manifest.json ...` to score captured clips.
