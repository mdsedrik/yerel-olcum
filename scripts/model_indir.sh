#!/usr/bin/env bash
# MediaPipe Pose Landmarker (heavy) modelini indirir. Yalnızca kurulumda internet gerekir;
# sonrasında program tamamen çevrimdışı çalışır.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models
curl -fL -o models/pose_landmarker_heavy.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task
echo "Model indirildi: models/pose_landmarker_heavy.task"
