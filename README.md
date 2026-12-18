# Presence

**Turn any webcam and room into a 4K 60 FPS professional video studio—100% locally.**

Presence is a free, open-source virtual camera studio built in Rust with **GPUI** (the GPU-accelerated UI framework powering Zed and Discord Phoenix), **Apple Metal** compute shaders, and **CoreML / Apple Neural Engine** inference. Everything runs locally on Apple Silicon—no cloud, no accounts, no Xcode required.

See [SPEC.md](./SPEC.md) for the full product vision and roadmap.

## Key Features (Live Now)

- **Background Blur, Removal & Multi-Media Replacement (ANE + Metal GPU):** Apple Neural Engine person segmentation refined with a real-time Metal RGB-Guided Hair-Edge Filter, motion-compensated temporal matte stabilization, foreground edge color decontamination, and Hollywood Light Wrap. Includes 32-tap circular **DSLR Bokeh Blur**, clean **Studio / Chroma Key Green Removal**, and native-4K **Background Replacement** supporting **PNG, JPEG/JPG, WebP, Animated GIF, and hardware-decoded looping MP4/MOV video** (plus a native macOS Finder file picker).
- **Cinema 4K UHD Upscaling (Metal GPU):** Motion-compensated temporal + YCbCr chroma-targeted CMOS sensor denoise, 12-tap edge-directed Lanczos/EASU super-resolution, skin-protected FidelityFX CAS lens acutance, optical micro-texture, 35mm vignette, **100% 4K Pixel-Peep Loupe**, and **4K PNG Photo Snapshot**.
- **60 FPS Optical-Flow Frame Generation (Metal GPU):** 3-level pyramid Lucas-Kanade dense optical flow with bidirectional motion-compensated synthesis and occlusion anti-ghosting to turn 30 FPS webcams into silky-smooth 60 FPS.
- **32-Bit Linear Filmic Color Grading & Camera Settings:** Curated looks (`Natural`, `Warm`, `Cinema`, `Crisp`, `Noir`), Exposure (EV) with filmic highlight rolloff, Contrast, Highlights/Shadows, White Balance (Temp/Tint), Skin-Safe Vibrance, Lens Clarity, hardware AVFoundation AE/AWB locks, and custom Adobe/Resolve **`.cube` 3D LUT** support (bundled with `Kodak 2383 Studio` and `Fuji Classic Chrome`).
- **Neural Eye Contact (CoreML / ANE):** DeepWarp CNN gaze redirection (`gaze_L.onnx` / `gaze_R.onnx`) + Rigid-Iris engine with sub-pixel iris tracking, 1-click lens calibration, and vertical lift.
- **Studio Virtual PTZ Gimbal:** Tight / Studio / Wide framing presets, deadzone-damped 60 Hz tracking, and Auto-Level Horizon.
- **WYSIWYG Broadcast & Profiles:** Mirror Camera Output matches downstream apps 1:1, labeled `ORIGINAL` / `PRESENCE` split screen, live FPS + per-stage latency HUD, and saved local profiles.

## Requirements (macOS)

- Apple Silicon Mac (M1 or newer; tested on M3 Max)
- Xcode Command Line Tools (`xcode-select --install`) — full Xcode is **not** required
- Rust toolchain (`curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh`)

## Build & Package `Presence.app`

```bash
./scripts/download_models.sh
./scripts/package_mac.sh
open Presence.app
```

## Workspace Layout

- `crates/presence-app` — GPUI desktop UI, collapsible studio rail, profiles, live HUD
- `crates/presence-gpu` — Apple Metal compute shaders (Optical Flow 60 FPS, 4K EASU+CAS ISP, 32-bit Filmic Color Grading, `.cube` 3D LUT)
- `crates/presence-capture` — Native macOS 1080p AVFoundation capture, hardware AE/AWB locks, Vision 76-pt face/eye landmarks
- `crates/presence-ai` — CoreML DeepWarp neural eye contact, Rigid-Iris tracker, 60 Hz Studio Gimbal
- `crates/presence-pipeline` — Shared frame types, latency telemetry, and persistent profile storage
