# Presence

**Turn any webcam and room into a 4K 60 FPS professional video studio—100% locally.**

Presence is a free, open-source virtual camera studio built in Rust with **GPUI** (the GPU-accelerated UI framework powering Zed and Discord Phoenix), **Apple MetalFX**, **Apple VideoToolbox ML**, **Apple Metal** compute shaders, and **ONNX Runtime + CoreML** inference. Every feature runs on a single best-in-class local engine on Apple Silicon—no cloud, no accounts, no Xcode required.

See [SPEC.md](./SPEC.md) for the full product vision and roadmap.

## Key Features (Single Best-in-Class Engine Per Feature)

- **Background Blur, Removal & Multi-Media Replacement (RVM Recurrent Matting + Metal GPU):** **Robust Video Matting (RVM MobileNetV3)** with persistent recurrent hidden memory (`r1..r4`) eliminates hair flicker, refined by a full-res Metal RGB-Guided Hair-Edge Filter, foreground edge color decontamination, and Hollywood Light Wrap. Includes 32-tap circular **DSLR Bokeh Blur**, clean **Studio / Chroma Key Green Removal**, and native-4K **Background Replacement** supporting **PNG, JPEG/JPG, WebP, Animated GIF, and hardware-decoded looping MP4/MOV video** (plus a native macOS Finder file picker).
- **4K UHD Cinema Upscaling (Apple MetalFX Spatial Scaler + Metal ISP):** Native **Apple `MTLFXSpatialScaler`** (1080p → 3840×2160 in ~1.1 ms on M3 Max) paired with temporal + YCbCr chroma sensor denoise, skin-protected FidelityFX CAS lens acutance, optical micro-texture, 35mm vignette, **100% 4K Pixel-Peep Loupe**, and **4K PNG Photo Snapshot**.
- **60 FPS Frame Generation (Apple VideoToolbox ML):** Native **Apple `VTLowLatencyFrameInterpolation`** synthesizes crisp neural midpoint frames at 1080p on Apple Silicon ML hardware (overlapping asynchronously with RVM matting on a dedicated background worker so the 60 Hz UI stays locked and stutter-free).
- **32-Bit Linear Filmic Color Grading & Camera Settings:** Curated looks (`Natural`, `Warm`, `Cinema`, `Crisp`, `Noir`), Exposure (EV) with filmic highlight rolloff, Contrast, Highlights/Shadows, White Balance (Temp/Tint), Skin-Safe Vibrance, Lens Clarity, hardware AVFoundation AE/AWB locks, and custom Adobe/Resolve **`.cube` 3D LUT** support (bundled with `Kodak 2383 Studio` and `Fuji Classic Chrome`).
- **Neural Eye Contact (MediaPipe 478-pt Iris + DeepWarp CoreML):** Roll-normalized **MediaPipe FaceLandmarker V2** (478 3D landmarks + 10 dedicated iris points, ~2.1 ms) driving **DeepWarp CNN** gaze redirection (`gaze_L.onnx` / `gaze_R.onnx` on CoreML/ANE) with 1-click lens calibration and vertical lift.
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

- `crates/presence-app` — GPUI desktop UI, non-blocking background AI/VT worker, profiles, live HUD
- `crates/presence-gpu` — Apple MetalFX 4K spatial scaler, VideoToolbox ML 60 FPS frame interpolator, Metal compute ISP & 3D LUT engine
- `crates/presence-capture` — Native macOS 1080p AVFoundation capture, hardware AE/AWB locks, Vision face pose, Finder picker & VideoToolbox looping video decoder
- `crates/presence-ai` — Parallel MediaPipe 478-pt Iris + CoreML DeepWarp eye contact, RVM recurrent video matting, 60 Hz Studio Gimbal
- `crates/presence-pipeline` — Shared frame types, latency telemetry, and persistent profile storage
