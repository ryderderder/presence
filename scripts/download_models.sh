#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
MODELS_DIR="$ROOT_DIR/models"
mkdir -p "$MODELS_DIR"

echo "Downloading DeepWarp CNN gaze redirection models..."
DEEPWARP_BASE="https://raw.githubusercontent.com/KypMon/coreml-eye-contact/master/neural"
for f in gaze_L.onnx gaze_R.onnx response_curve.json; do
    echo "  -> $f"
    curl -fsSL "$DEEPWARP_BASE/$f" -o "$MODELS_DIR/$f"
done

echo "Downloading MediaPipe FaceLandmarker V2 (478-pt + 10 Iris NCHW)..."
curl -fsSL "https://github.com/yakhyo/mediapipe-face-mesh-onnx/releases/download/weights/face_landmarker_Nx3x256x256.onnx" \
    -o "$MODELS_DIR/face_landmarks.onnx"

echo "Downloading Robust Video Matting (RVM MobileNetV3 recurrent video matting)..."
curl -fsSL "https://huggingface.co/LPDoctor/video_matting/resolve/main/rvm_mobilenetv3_fp32.onnx" \
    -o "$MODELS_DIR/rvm_mobilenetv3_fp32.onnx"

echo "Downloading BiSeNet ResNet18 v2 (19-class hair, clothes, skin & mouth face parsing)..."
curl -fsSL "https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18_v2.onnx" \
    -o "$MODELS_DIR/face_parsing.onnx"

echo "All 5 SOTA models saved to $MODELS_DIR"
