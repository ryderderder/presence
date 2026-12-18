# Presence

**Turn any webcam and room into a professional video studio—100% locally.**

Presence is a free, open-source virtual camera studio built in Rust with **GPUI** (the GPU-accelerated UI framework powering Zed and Discord Phoenix). It runs entirely on your local GPU and Neural Engine—no cloud, no accounts, no extra gear.

See [SPEC.md](./SPEC.md) for the full product vision, architecture, and roadmap.

## Requirements (macOS Prototype)

- Apple Silicon Mac (M1 or newer)
- Xcode Command Line Tools (`xcode-select --install`)
- Rust toolchain (`curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh`)

## Running

```bash
cargo run -p presence-app
```

## Workspace Layout

- `crates/presence-app` — GPUI desktop UI, live preview, latency HUD
- `crates/presence-capture` — Native multi-camera capture (macOS AVFoundation)
- `crates/presence-ai` — Local face tracking, eye-contact correction, model manager
- `crates/presence-pipeline` — Real-time frame graph, latency telemetry, GPU effects
