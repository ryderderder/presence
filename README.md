# Presence

**Turn any webcam and room into a 4K 60 FPS professional video studio—100% locally.**

Presence is a free, open-source virtual camera & creator studio built in Rust with **GPUI** (Zed / Discord Phoenix UI framework), **Apple MetalFX**, **Apple VideoToolbox ML**, **Apple Metal** compute & 3D rasterization, and **ONNX Runtime + CoreML** inference. Every feature runs on a single best-in-class local engine on Apple Silicon—no cloud, no accounts, no Xcode required.

See [SPEC.md](./SPEC.md) for the full product vision.

## Key Features (Complete Studio Suite)

- **Background Blur, Removal & Multi-Media Replacement (RVM Recurrent Matting + Metal GPU):** **Robust Video Matting (RVM)** with persistent recurrent hidden memory (`r1..r4`) refined by Metal's RGB-Guided Hair-Edge Filter, foreground despill, and Hollywood Light Wrap. Includes 32-tap **DSLR Bokeh Blur**, **Studio / Chroma Key Green Removal**, and native-4K **Replacement** for **PNG, JPEG/JPG, WebP, Animated GIF, and hardware-decoded looping MP4/MOV video** (+ Finder importer).
- **4K UHD Cinema Upscaling (Apple MetalFX Spatial Scaler):** Native **Apple `MTLFXSpatialScaler`** (1080p → 4K in `~1.9 ms`) paired with sensor denoise, skin-protected CAS, micro-texture, 35mm vignette, **100% 4K Pixel Loupe**, and **4K PNG Snapshots**.
- **60 FPS Frame Generation (Apple VideoToolbox ML):** Native **`VTLowLatencyFrameInterpolation`** synthesizes crisp neural midpoint frames asynchronously off the UI thread.
- **3D Studio AI Relighting (Metal GPU + 478-pt Face Normals):** Movable virtual studio softbox key light (intensity, angle, warmth), RVM silhouette hair/shoulder rim backlight, DSLR iris catchlights, and under-eye shadow fill.
- **Grooming, Expression Assist & Best-Day Reference Look Transfer:** Frequency-separation skin polish, double-chin & jawline sculpting, clean-shaven shadow softening, resting smile assist (eases off automatically while speaking), teeth & sclera brightening, and **Reference-Photo Look Transfer** matching lighting, warmth, and skin tone from any uploaded portrait photo.
- **Neural Hair Color, Virtual Wardrobe & 3D Tracked Creative Filters (BiSeNet 19-Class):** Strand-level real-time hair coloring, virtual studio wardrobe (Charcoal Suit, Navy, White, Black, Olive), and 478-pt 3D tracked filters (**Studio Glasses**, **Cyber Visor**, **Depth-Ordered Neon Halo**, **Anime Ink**, **Hologram**, **Golden Sparkle**).
- **Live 60 FPS VTuber 3D Avatars + Custom `.VRM` / `.GLB` Importer:** Curated real-time Metal 3D SDF avatars (**Anime VTuber**, **3D Sculpt**, **Cyber Bot**) plus hardware Metal 3D rasterization for imported **`.vrm` / `.glb`** avatars—driven live by eye gaze, blinks, mouth lip-sync, eyebrows, and 3D head pose.
- **Neural Eye Contact & 60 Hz Studio Gimbal:** Roll-normalized **MediaPipe 478-pt + 10 Iris** driving **DeepWarp CoreML** gaze redirection + Tight/Studio/Wide PTZ framing and Auto-Level Horizon.
- **Creator & Broadcast Suite:** **Hardware 60 FPS H.264 MP4 Recording** (`AVAssetWriter` → `~/Movies/Presence`), **Step-Away Natural Nodding Freeze Loop**, **Webcam-Aligned Teleprompter HUD**, **Retina Broadcast Lower-Third Overlay**, **Simultaneous Dual-Camera Picture-in-Picture (PiP)**, **Quiet macOS Menu Bar Mode (`NSStatusItem`)**, **Clean Broadcast Output Window** (zero-chrome feed for OBS/Discord/Zoom), and ready-to-sign **CoreMediaIO Virtual Camera Extension** scaffold (`extensions/PresenceCameraExtension`).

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
