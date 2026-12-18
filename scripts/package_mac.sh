#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
APP_DIR="$ROOT_DIR/Presence.app"
CARGO="${CARGO:-$HOME/.cargo/bin/cargo}"

"$CARGO" build --manifest-path "$ROOT_DIR/Cargo.toml" -p presence-app

rm -rf "$APP_DIR"
mkdir -p "$APP_DIR/Contents/MacOS" "$APP_DIR/Contents/Resources/models"

cp "$ROOT_DIR/target/debug/presence-app" "$APP_DIR/Contents/MacOS/Presence"

if [ -d "$ROOT_DIR/models" ]; then
    cp -f "$ROOT_DIR/models/"*.onnx "$APP_DIR/Contents/Resources/models/" 2>/dev/null || true
    cp -f "$ROOT_DIR/models/"*.json "$APP_DIR/Contents/Resources/models/" 2>/dev/null || true
fi

cat > "$APP_DIR/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key>
    <string>Presence</string>
    <key>CFBundleDisplayName</key>
    <string>Presence</string>
    <key>CFBundleIdentifier</key>
    <string>dev.presence.studio</string>
    <key>CFBundleVersion</key>
    <string>0.2.0</string>
    <key>CFBundleShortVersionString</key>
    <string>0.2.0</string>
    <key>CFBundleExecutable</key>
    <string>Presence</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSCameraUsageDescription</key>
    <string>Presence uses your camera locally for real-time face tracking, eye contact, and studio effects.</string>
</dict>
</plist>
PLIST

codesign --force --deep --sign - "$APP_DIR"
echo "Packaged $APP_DIR"
