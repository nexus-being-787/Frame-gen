# Tearing Fix Milestone — Track A: Session & Flip-Timing Requirements

## 1. Commit/Flip Path Audit (Gamescope FrameGen Mode)

Audit of every place an async/immediate or off-vblank flip could occur when FrameGen is active:

| File & Location | Mechanism | Before `--frame-gen-force-vsync` | With `--frame-gen-force-vsync` |
|---|---|---|---|
| `src/steamcompmgr.cpp` (`predicted_present_time`) | Commit latch prediction | Returned `s_PredictedTearingPresentTime` if `commit.async && cv_tearing_enabled` | Forced to vblank-aligned `s_PredictedPresentTime` |
| `src/steamcompmgr.cpp` (main paint loop) | `FlipType` selection | `FlipType::VRR` could trigger `bShouldPaint = hasRepaint && bVRRCanFlip` without `vblank` | Forces `bForceSyncFlip = true` → `FlipType::Normal` (`vblank`-gated only) |
| `src/steamcompmgr.cpp` (`paint_all`) | Backend `Present(..., async)` | Passed `eFlipType == FlipType::Async` | Defense-in-depth hard clamp: `async = false` for both real and synthetic frames |
| `src/Backends/DRMBackend.cpp` (`drm_commit`) | Kernel atomic page-flip flag | Added `DRM_MODE_PAGE_FLIP_ASYNC` whenever `async \|\| g_bForceAsyncFlips` | Explicitly suppresses `DRM_MODE_PAGE_FLIP_ASYNC` while FG + `--frame-gen-force-vsync` are active |
| `src/rendervulkan.cpp` (nested swapchain) | Vulkan `VkSwapchainKHR` present mode | Hardcoded `VK_PRESENT_MODE_FIFO_KHR` | Remains `VK_PRESENT_MODE_FIFO_KHR` (strictly vsync'd to host compositor) |

## 2. Game Present Mode vs Gamescope Output Flip Isolation

- **Game side (inside Gamescope XWayland/Wayland):** Keeping the game uncapped/mailbox or DXVK `IMMEDIATE` at 30 fps (e.g., via `-r 30` / MangoHud FPS limit or game cap) is **safe** because Gamescope intercepts every game commit into its own compositor texture. With `--frame-gen-force-vsync`, `flips_async_requested` may be non-zero (the game asked for async), while `flips_async_submitted` and `flips_off_vblank` stay **0** (Gamescope presents exclusively on vblank).
- **Do NOT combine** `--frame-gen-force-vsync` with `--immediate-flips` expecting tearing; `--frame-gen-force-vsync` intentionally overrides `--immediate-flips` and `GAMESCOPE_ALLOW_TEARING` while FrameGen is active.

## 3. Session Requirements: TTY/DRM vs Nested Wayland vs Nested X11

### A. Embedded / TTY DRM Session (`gamescope -e` or launched from a VT / SteamOS) — **Lowest-Jitter Reference**
- Gamescope owns the DRM CRTC directly and receives kernel `DRM_MODE_PAGE_FLIP_EVENT` vblanks (`backend: "drm"`, `session_based: true`).
- `--frame-gen-force-vsync` guarantees zero `DRM_MODE_PAGE_FLIP_ASYNC` commits and zero off-vblank flips.
- Recommended env: `GAMESCOPE_DISABLE_ASYNC_FLIPS=1` as an extra kernel-level belt-and-suspenders guard if testing DRM drivers.
- Disable VRR (`--adaptive-sync` OFF) during 30→60 fixed-cadence FrameGen verification so the display runs on a fixed 59.88 / 60 Hz vblank grid.

### B. Nested Wayland (KDE Plasma 6 / KWin, GNOME Mutter, Hyprland) — **User's Arch Desktop**
- Gamescope presents through `WaylandBackend` / `VK_PRESENT_MODE_FIFO_KHR` (`backend: "nested"`, `session_based: false`).
- Gamescope itself cannot tear in nested Wayland, **but the host compositor can** if the host compositor forces tearing on fullscreen windows:
  - **KDE Plasma 6 (KWin):** System Settings → Display & Monitor → Compositor → **uncheck "Allow tearing in fullscreen windows"** (or set `AllowTearing=false` in `~/.config/kwinrc` under `[Compositing]`).
  - **Hyprland:** Set `general { allow_tearing = false }` in `hyprland.conf`.
  - **GNOME Mutter:** Vsync is enforced by default (experimental tearing must remain disabled).
- Match Gamescope's `-r <Hz>` / display refresh to the host monitor's exact refresh rate (e.g., `60` for 59.88 Hz) so host `wl_surface.frame` callbacks align 1:1 with Gamescope's synthetic pacing.

### C. Nested X11 (`--backend sdl` under Xorg)
- X11 tearing depends on the Xorg compositor (Picom / KWin-X11) and driver TearFree option:
  - For Intel iGPU under Xorg (`xf86-video-intel` or `modesetting`), enable `Option "TearFree" "true"` or run a vsync'd X11 compositor (`picom --vsync`).
  - Prefer **nested Wayland** (KDE Plasma Wayland) or **TTY DRM** over nested X11 for tear-free FrameGen.
