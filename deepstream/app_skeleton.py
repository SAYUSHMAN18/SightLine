"""DeepStream 9.2 app skeleton (UNTESTED: needs pyds, GStreamer, NVIDIA runtime). Shows the probe->engine seam only."""
import time
# import gi; gi.require_version("Gst", "1.0"); from gi.repository import Gst; import pyds
from sightline.pipeline.engine import SightLinePipeline
from sightline.pipeline.types import FrameObservation, SubjectObservation, BackendUnavailable


def build_observation(batch_meta, frame_meta) -> FrameObservation:
    """TODO(Phase 3): read nvinfer tensor meta (eye vector, EAR, DWPose 133kp, Gaze-LLE heatmap, depth) from NvDs user meta,
    unproject with K and metric depth, call core.capsules.build_capsules(). Must not copy NVMM frame data to host."""
    raise BackendUnavailable("DeepStream backend not implemented; see deepstream/pipeline.md")


def osd_sink_pad_probe(pad, info, u_data):
    pipe: SightLinePipeline = u_data["pipe"]
    t0 = time.perf_counter()
    obs = build_observation(None, None)
    telemetry = pipe.process(obs, metrics=u_data["read_tegrastats"]())
    u_data["publish"](telemetry)                # WS egress; NVMM buffer is recycled by the pipeline after this returns
    return 0                                    # Gst.PadProbeReturn.OK
