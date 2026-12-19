#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
APP_DIR="$ROOT_DIR/Presence.app"
CARGO="${CARGO:-$HOME/.cargo/bin/cargo}"
PROFILE="${1:-release}"

if [ "$PROFILE" = "debug" ]; then
    "$CARGO" build --offline --manifest-path "$ROOT_DIR/Cargo.toml" -p presence-app
    BIN_PATH="$ROOT_DIR/target/debug/presence-app"
else
    "$CARGO" build --offline --release --manifest-path "$ROOT_DIR/Cargo.toml" -p presence-app
    BIN_PATH="$ROOT_DIR/target/release/presence-app"
fi

rm -rf "$APP_DIR"
mkdir -p "$APP_DIR/Contents/MacOS" \
         "$APP_DIR/Contents/Resources/models" \
         "$APP_DIR/Contents/Resources/luts" \
         "$APP_DIR/Contents/Resources/backgrounds"

cp "$BIN_PATH" "$APP_DIR/Contents/MacOS/Presence"

if [ -d "$ROOT_DIR/models" ]; then
    for m in face_landmarks.onnx face_parsing.onnx rvm_resnet50_fp32.onnx mobileone_s0_gaze.onnx nomos2x_fp16.bin; do
        if [ -f "$ROOT_DIR/models/$m" ]; then
            cp -f "$ROOT_DIR/models/$m" "$APP_DIR/Contents/Resources/models/"
        fi
    done
    if [ -d "$ROOT_DIR/models/DepthAnythingV2SmallF16.mlpackage" ]; then
        cp -R "$ROOT_DIR/models/DepthAnythingV2SmallF16.mlpackage" "$APP_DIR/Contents/Resources/models/"
    fi
fi

if [ -d "$ROOT_DIR/assets/luts" ]; then
    cp -f "$ROOT_DIR/assets/luts/"*.cube "$APP_DIR/Contents/Resources/luts/" 2>/dev/null || true
fi

if [ -d "$ROOT_DIR/assets/backgrounds" ]; then
    cp -f "$ROOT_DIR/assets/backgrounds/"* "$APP_DIR/Contents/Resources/backgrounds/" 2>/dev/null || true
fi

if [ -f "$ROOT_DIR/assets/AppIcon.icns" ]; then
    cp -f "$ROOT_DIR/assets/AppIcon.icns" "$APP_DIR/Contents/Resources/AppIcon.icns"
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
    <string>0.7.0</string>
    <key>CFBundleShortVersionString</key>
    <string>0.7.0</string>
    <key>CFBundleExecutable</key>
    <string>Presence</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSCameraUsageDescription</key>
    <string>Presence uses your camera locally for real-time background replacement, 4K upscaling, 60 FPS frame generation, color grading, face tracking, and eye contact.</string>
</dict>
</plist>
PLIST

codesign --force --deep --sign - "$APP_DIR"
touch "$APP_DIR"
/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$APP_DIR" 2>/dev/null || true
echo "Packaged $APP_DIR ($PROFILE)"
