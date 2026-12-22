# Third-party components

The local build includes the four unmodified Intel Open Model Zoo FP16 models supplied with this project. The manifest lists eight XML and BIN assets under the Apache License 2.0. See LICENSE-APACHE-2.0 for the license text and scripts/download_gaze_models.py for the original URLs and checksums. The Docker image excludes model files. Mount them separately for opt-in inference.

Python dependencies are installed separately. The direct runtime dependencies include NumPy, SciPy, FastAPI, Starlette, Pydantic, httpx, OpenVINO, OpenCV, Uvicorn and websockets. Consult the installed package metadata and bundled notices for each distribution and its dependencies. The source manifest is a model and direct-component inventory. It does not cover all transitive dependencies or the operating system image.

## Optional scene installation

The external directory holds evaluation checkpoints from [RF-DETR Nano ONNX](https://huggingface.co/onnx-community/rfdetr_nano-ONNX), [DINOv2](https://huggingface.co/facebook/dinov2-base), [Gaze-LLE](https://github.com/fkryan/gazelle), [Depth Anything V2 Metric Indoor Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf) and [DWPose](https://huggingface.co/yzd-v/DWPose). See sightline/compliance/scene.lock.json for exact origins, byte lengths and hashes. These assets are excluded from the source archive. Hashes establish expected file content. Training-data rights, upstream code attribution, redistribution and deployment permissions remain subject to review.

[CapStARE](https://github.com/toukapy/capsStare) and [L2CS-Net](https://huggingface.co/py-feat/l2cs#license-and-provenance) have no trained weights installed or distributed with this build. A source license does not establish a right to use trained weights commercially.

Optional dependencies include PyTorch, torchvision, timm, Transformers, safetensors and PyAV. Review the exact native libraries and codecs included by the selected PyAV/FFmpeg build and all transitive licenses before distribution. The direct component inventory omits native codec and operating-system dependencies.
