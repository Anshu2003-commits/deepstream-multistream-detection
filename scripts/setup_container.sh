#!/usr/bin/env bash
# One-time setup INSIDE the DeepStream container:
#   docker exec -it ds bash scripts/setup_container.sh
# Installs codecs and Python deps, builds the DeepStream-Yolo parser library
# (with OpenCV, needed for INT8 calibration), and fetches the sample video.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
: "${CUDA_VER:=12.6}"   # DeepStream 7.1 on x86 = CUDA 12.6

echo "== codecs for file playback"
/opt/nvidia/deepstream/deepstream/user_additional_install.sh

echo "== build tools, OpenCV, Python packages"
apt-get update -qq
apt-get install -y -qq git unzip libopencv-dev python3-pip >/dev/null
pip3 install -q kafka-python matplotlib

echo "== DeepStream-Yolo custom parser + engine builder"
if [ ! -d DeepStream-Yolo ]; then
  git clone -q --depth 1 https://github.com/marcoslucianops/DeepStream-Yolo.git
fi
export CUDA_VER OPENCV=1
make -C DeepStream-Yolo/nvdsinfer_custom_impl_Yolo clean >/dev/null
make -C DeepStream-Yolo/nvdsinfer_custom_impl_Yolo -j"$(nproc)"
ls -lh DeepStream-Yolo/nvdsinfer_custom_impl_Yolo/libnvdsinfer_custom_impl_Yolo.so

echo "== sample 1080p video for benchmarks"
mkdir -p media
cp -n /opt/nvidia/deepstream/deepstream/samples/streams/sample_1080p_h264.mp4 media/ || true

echo "== check model files"
for f in deepstream/models/best.onnx deepstream/models/labels.txt; do
  [ -f "$f" ] && echo "ok  $f" || echo "MISSING  $f  (copy it from the Colab zip, see README)"
done
if [ -f deepstream/models/calib_images.zip ] && [ ! -f deepstream/calibration.txt ]; then
  (cd deepstream && unzip -qo models/calib_images.zip && realpath calib_images/* > calibration.txt)
  echo "ok  deepstream/calibration.txt ($(wc -l < deepstream/calibration.txt) images)"
fi
echo "Setup done."
