# DeepStream 9.2 pipeline wiring (PRD Sec 6) — SCAFFOLD, UNTESTED

No Jetson / dGPU / DeepStream SDK / model weights were available while building this. Nothing in this folder has been run.
It documents the intended element graph and the seam to the tested Python core (`sightline.pipeline.engine`).

```
nvurisrcbin -> nvv4l2decoder (NVDEC, NVMM) -> nvvideoconvert (undistort: custom CUDA/NPP, cached K,D)
  -> nvstreammux -> nvinfer[detector: RF-DETR/D-FINE .engine]  -> nvtracker (volatile, session-scoped int IDs)
  -> tee
       ├─ A: nvdspreprocess (periocular ROI crops, batch) -> nvinfer[L2CS/CapStARE .engine, high CUDA-stream priority]
       └─ B: nvinfer[DINOv2 ViT-B/14 once/frame] -> decoder heads (per-subject Gaze-LLE)
             nvinfer[Depth-Anything-V2-**Small** .engine]
             nvdspreprocess(cone-gated crops) -> nvinfer[DWPose 133kp .engine]
  -> custom CUDA fusion (cuda/fuse_3dfov_zbuffer.cu) -> appsink (pyds probe) -> SightLinePipeline.process() -> WS
```

Per-frame seam (what the probe must build; see `sightline/pipeline/types.py`):
`SubjectObservation` (eye origin & raw unit ray in OpenCV RDF metres, face px, yaw/pitch, blur, EAR, conf) and
`FrameObservation` (Capsules from DWPose via `build_capsules`, Gaze-LLE heatmap per subject, metric depth map).

Privacy invariants to enforce in the app (FR-18): no `nvvideoconvert` -> file/`filesink`/`nvjpegenc`, no `tmpfs` frame dumps,
NVMM ring buffer reused (zero on release); verify with `strace -f -e trace=write,openat` + eBPF for 24 h (gate B-01).
