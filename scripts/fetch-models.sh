#!/usr/bin/env sh
# Downloads Robust Video Matting ONNX models into ./models.
# RVM is by Shanchuan Lin et al., GPL-3.0: https://github.com/PeterL1n/RobustVideoMatting
set -eu
cd "$(dirname "$0")/.."
mkdir -p models
base=https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0
for m in "${@:-rvm_mobilenetv3_fp32.onnx}"; do
  if [ -f "models/$m" ]; then echo "models/$m already present"; continue; fi
  echo "fetching $m"
  curl -fL --retry 3 -o "models/$m.part" "$base/$m"
  mv "models/$m.part" "models/$m"
done
