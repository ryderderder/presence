# Presence CoreMediaIO Virtual Camera Extension

This directory contains the ready-to-sign Apple `CMIOExtension` (CoreMediaIO System Extension) scaffold that exposes **Presence Studio Camera** system-wide to Zoom, Discord, Google Meet, Microsoft Teams, and OBS on macOS 14+.

## Why It Needs a Developer ID to Activate

macOS (`sysextd`) requires all CoreMediaIO System Extensions to be signed with an Apple Developer Team ID and the `com.apple.developer.system-extension.install` provisioning profile. Ad-hoc signed builds cannot install a system extension on stock macOS.

Until you sign with an Apple Developer ID, Presence provides **Clean Broadcast Output** (borderless 16:9 zero-chrome studio feed window for OBS / Discord / Zoom screen share) and native **Hardware 4K/60FPS MP4 Recording** out of the box with zero setup.

## Enabling Virtual Camera With an Apple Developer Account

1. Open an Xcode macOS Camera Extension target using `PresenceCameraProvider.swift` and `Info.plist`.
2. Set `DEVELOPMENT_TEAM` and App Group (`group.dev.presence.studio`).
3. Embed `PresenceCameraExtension.systemextension` inside `Presence.app/Contents/Library/SystemExtensions/`.
4. Activate via `OSSystemExtensionRequest.activationRequest(forExtensionWithIdentifier:queue:)`.
