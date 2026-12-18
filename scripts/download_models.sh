#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
MODELS_DIR="$ROOT_DIR/models"
mkdir -p "$MODELS_DIR"

BASE_URL="https://raw.githubusercontent.com/KypMon/coreml-eye-contact/master/neural"
for f in gaze_L.onnx gaze_R.onnx response_curve.json; do
    echo "Downloading $f..."
    curl -fsSL "$BASE_URL/$f" -o "$MODELS_DIR/$f"
done

echo "Models saved to $MODELS_DIR"
