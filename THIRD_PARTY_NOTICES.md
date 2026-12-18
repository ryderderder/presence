# Third-Party Model Notices

Model weights are downloaded locally via `scripts/download_models.sh` and are not committed to this repository.

## 1. DeepWarp Gaze Redirection Models (`gaze_L.onnx`, `gaze_R.onnx`, `response_curve.json`)

Derived from Chih-Fan Hsu's `gaze_correction` DeepWarp checkpoints (exported to ONNX with native-resolution optical flow and lighting-correction outputs via `KypMon/coreml-eye-contact`).

Licensed under the BSD 3-Clause License:

> Copyright 2019 Chih-Fan Hsu
>
> Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:
> 1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
> 2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.
> 3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission.

## 2. MediaPipe FaceLandmarker V2 478-Point + Iris Model (`face_landmarks.onnx`)

Google MediaPipe Face Landmarker V2 (478 facial + 10 dedicated iris landmarks), exported cleanly to NCHW ONNX via `yakhyo/mediapipe-face-mesh-onnx`.

Licensed under the Apache License, Version 2.0.

## 3. Robust Video Matting (`rvm_mobilenetv3_fp32.onnx`)

Robust High-Resolution Video Matting with Temporal Guidance (`PeterL1n/RobustVideoMatting`, MobileNetV3 backbone with persistent recurrent memory `r1..r4`, ONNX checkpoint hosted via `LPDoctor/video_matting`).

Licensed under the GNU General Public License v3.0 (GPL-3.0). See https://github.com/PeterL1n/RobustVideoMatting/blob/master/LICENSE for full terms.

## 4. BiSeNet ResNet18 v2 19-Class Face Parsing (`face_parsing.onnx`)

CelebAMask-HQ 19-class semantic face parsing (skin, hair, clothes, eyes, brows, glasses, lips, inner mouth) exported to ONNX via `yakhyo/face-parsing`.

Licensed under the MIT License.
