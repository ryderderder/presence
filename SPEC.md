# Presence — Product & Architecture Specification

**Presence** is a free, open-source, standalone desktop app that turns any webcam and room into a professional video studio—eliminating the need for physical lighting, green screens, makeup, HD cameras, and hardware face tracking.

---

## 1. Core Principles

- **100% Local & Private:** All AI inference runs locally on the user's GPU, NPU, and Apple Neural Engine. No accounts, no cloud streaming, no subscriptions.
- **Apple Silicon First (M1+):** macOS targets Apple Silicon exclusively (no Intel Mac support). Architecture stays modular for a future Windows port (DirectML/CUDA/NPU).
- **Quiet by Default, Studio on Demand:** Lives quietly in the macOS menu bar during calls. Opening the main window reveals a sleek, dark, Discord-inspired UI that is even simpler to use.
- **Curated Out of the Box, Open Under the Hood:** Ships with polished, one-click "Looks" while allowing power users to tweak sliders and import custom assets (backgrounds, LUTs, VRM avatars, shaders, and ONNX/CoreML models).
- **Honest Latency:** Always shows a live FPS and end-to-end latency monitor. Effects that exceed the live-call latency budget are clearly flagged or restricted to Recording Mode.

---

## 2. Inputs & Outputs

- **Inputs (Video-Only for Now):**
  - Multiple cameras and inputs simultaneously (built-in FaceTime cam, iPhone Continuity Camera, external USB/DSLR, image/video sources, picture-in-picture, and quick angle switching).
- **Primary Output:**
  - System-wide **Virtual Camera** feeding into Zoom, Discord, Google Meet, Teams, and OBS (via macOS CoreMediaIO Camera Extension).
- **Secondary Output:**
  - Built-in **Photo Booth replacement** for snapping photos and recording high-quality clips directly inside Presence.

---

## 3. Feature Vision

### Studio & Camera Controls
- **Face Tracking & Auto-Framing:** Smooth subject centering, virtual pan/tilt/zoom, and camera-angle correction (making a low laptop webcam appear eye-level).
- **Eye Contact Correction:** Real-time gaze redirection so you appear to look directly into the camera lens while reading notes or looking at your screen.
- **Virtual Lens:** Simulated DSLR shallow depth-of-field, framing presets, and color grading (LUTs).
- **AI Relighting:** Dynamic virtual key light, rim light, and ambient studio lighting that tracks face geometry and movement.
- **Superior Background Removal & Replacement:** Hair-accurate matting that beats stock macOS Portrait/Background effects.
- **Desk-View & Smart Overlays:** Auto-hide room clutter, clean lower-thirds, branding, and a built-in webcam-aligned teleprompter.
- **Step-Away / Freeze Loop:** Subtle, natural-looking AI loop of you nodding while you step away or sneeze.

### Appearance, Filters & Avatars
- **Reference-Photo Look Transfer:** Upload a photo from your "best day" to subtly match lighting, skin tone, and polish on any day.
- **Real-Time Grooming & Retouching:** Subtle complexion cleanup, double-chin/jawline refinement, and facial hair / clean-shaven simulation.
- **Expressions:** Default neutral expression or gentle smile assist when resting.
- **Creative & Fun Filters:** Snapchat-style effects, real-time hairstyle changes, virtual wardrobe (e.g., hoodie to blazer), body swaps (recording mode if too heavy for live latency), and **VTuber avatars** (VRM).

---

## 4. Technical Architecture

| Layer | Technology | Rationale |
|---|---|---|
| **Language** | Rust (Edition 2024) | Low overhead, predictable latency, memory safety, cross-platform core |
| **UI Framework** | **GPUI** (Zed / Discord Phoenix stack) | GPU-accelerated native rendering (Metal on macOS, DX/Vulkan later), 120 FPS, tiny RAM footprint |
| **Video Capture** | macOS AVFoundation (`objc2-av-foundation` / CoreVideo) | Zero-copy `CVPixelBuffer` / `IOSurface` frames directly into Metal |
| **AI Runtime** | CoreML + ONNX Runtime (`ort` with CoreML EP) | Uses Apple Neural Engine + Metal GPU; on-demand open-weight model downloads |
| **GPU Compositor** | Metal (`wgpu` / native Metal shaders) | Real-time warp, gaze redirection, relighting, matting, bokeh, and LUTs on GPU |
| **Virtual Camera** | macOS CoreMediaIO Camera Extension (Phase 2) | Native, sandbox-friendly virtual camera visible to Zoom, Discord, OBS, browsers |

### Workspace Crates

```text
presence/
├── crates/
│   ├── presence-app/       # GPUI desktop UI, menu bar integration, latency HUD
│   ├── presence-capture/   # Multi-camera capture abstraction (AVFoundation on macOS)
│   ├── presence-ai/        # Local model manager, face/eye tracking, gaze & studio ML
│   └── presence-pipeline/  # Frame graph, latency telemetry, GPU effect chain, recorder
├── models/                 # On-demand downloaded model weights (gitignored)
├── assets/                 # Curated presets, LUTs, overlays
├── SPEC.md                 # This document
└── Cargo.toml              # Rust workspace root
```

---

## 5. Phased Roadmap

### Phase 1 — Prototype: Face Tracking + Eye Contact (Current)
- GPUI dark-mode studio window with live webcam preview, Before/After toggle, and real-time **FPS + latency monitor**.
- Native macOS camera capture (`presence-capture`) with device picker.
- Local face & eye landmark tracking (`presence-ai`) running on Apple Silicon.
- Real-time **Eye Contact** gaze correction and smooth **Face-Tracked Auto-Framing**.

### Phase 2 — Virtual Camera & Studio Core
- macOS CoreMediaIO Virtual Camera Extension (visible in Discord, Zoom, OBS).
- Quiet macOS menu bar mode with quick toggles.
- Multi-camera input switching and picture-in-picture.
- High-precision background removal/replacement, AI relighting, and DSLR virtual lens blur.

### Phase 3 — Creator Tools & Photo Booth
- Built-in photo capture and video recording (including Recording-Only high-quality mode).
- Step-away / freeze loop, built-in teleprompter, and smart overlays.
- Custom asset importer (backgrounds, LUTs, overlays, presets).

### Phase 4 — Advanced AI & Avatars
- Reference-photo look transfer, grooming/retouching, expression assist.
- Real-time hair, wardrobe, and body swaps (automatically gated by latency telemetry).
- VRM VTuber avatar tracking.

### Phase 5 — Windows Port
- Windows capture (Media Foundation), DirectML/CUDA/NPU inference, and Windows Virtual Camera output.
