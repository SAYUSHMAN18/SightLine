#!/usr/bin/env bash
# Run inside the target DeepStream development image with matching TensorRT and CUDA.
set -euo pipefail
cd "$(dirname "$0")/.."
bundle=$(realpath "${1:?Pass the verified scene bundle directory}")
dst="${2:-/opt/sightline}"
ds="${DEEPSTREAM_ROOT:-/opt/nvidia/deepstream/deepstream}"
python -m scripts.fetch_scene_models "$bundle" --offline
mkdir -p "$dst/lib" "$dst/engines"
g++ -O2 -std=c++17 -shared -fPIC -I"$ds/sources/includes" -I/usr/local/cuda/include \
    deepstream/rfdetr_parser.cpp -o "$dst/lib/libnvdsinfer_rfdetr.so"
nvcc -std=c++17 -arch=native -Xcompiler=-fPIC -shared cuda/fuse_3dfov_zbuffer.cu -o "$dst/lib/libsightline_fusion.so"
trtexec --onnx="$bundle/rf-detr-coco/model.onnx" --fp16 \
    --minShapes=pixel_values:1x3x384x384 --optShapes=pixel_values:1x3x384x384 \
    --maxShapes=pixel_values:1x3x384x384 --saveEngine="$dst/engines/rfdetr.engine"
trtexec --onnx="$bundle/dwpose-wholebody/dw-ll_ucoco_384.onnx" --fp16 \
    --minShapes=input:1x3x384x288 --optShapes=input:1x3x384x288 \
    --maxShapes=input:1x3x384x288 --saveEngine="$dst/engines/dwpose.engine"
