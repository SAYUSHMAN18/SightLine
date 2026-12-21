"""Analytical ray-tapered-capsule intersection, Z-buffer and 3DFoV fusion
(PRD Eq 7.3, 7.4, Listing C.1). CPU/numpy reference of the CUDA kernel in /cuda.
FR-11, FR-12."""
from __future__ import annotations
from dataclasses import dataclass, field
import math
import numpy as np
from .capsules import Capsule
from .geometry import normalize, project
from .. import constants as C

BIG = 1e9


def ray_capsule_hits(o: np.ndarray, v: np.ndarray, A: np.ndarray, B: np.ndarray,
                     RA: np.ndarray, RB: np.ndarray, eps_tan: float):
    """Vectorised closest approach between ray r(t)=o+t v (t>=0) and tapered capsules.

    Returns (t, sdf, u, hit). Deviation from Listing C.1: when the unconstrained solution has
    t<0 we clamp t=0 and re-project the origin on the segment, so a capsule *behind* the eye
    can never register a hit and the near-origin case stays exact. Hit rule: sdf <= eps_tan * t.
    Note: with taper, R(u) is evaluated at the closest axis point (same approximation as the
    PRD's listing); error is < the taper delta (<= ~2 cm) and is dominated by eps_tan * t."""
    ab = B - A
    ab2 = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-8)
    ao = o[None, :] - A
    vv = float(v @ v)
    va = ab @ v
    denom = np.maximum(vv * ab2 - va * va, 1e-6)
    u = np.clip((vv * np.einsum("ij,ij->i", ao, ab) - va * (ao @ v)) / denom, 0.0, 1.0)
    p_seg = A + ab * u[:, None]
    t = ((p_seg - o[None, :]) @ v) / vv
    behind = t < 0.0
    if np.any(behind):
        u_b = np.clip(np.einsum("ij,ij->i", ao, ab) / ab2, 0.0, 1.0)
        u = np.where(behind, u_b, u)
        p_seg = A + ab * u[:, None]
        t = np.where(behind, 0.0, t)
    p_ray = o[None, :] + t[:, None] * v[None, :]
    r_u = RA + u * (RB - RA)
    sdf = np.linalg.norm(p_ray - p_seg, axis=1) - r_u
    hit = (sdf <= eps_tan * t + 1e-9) & (t > 0.0)
    return t, sdf, u, hit


@dataclass
class FusionParams:
    alpha: float = C.FUSION_ALPHA
    beta: float = C.FUSION_BETA
    delta: float = C.FUSION_DELTA
    gamma: float = C.FUSION_GAMMA
    phi_max_deg: float = C.FUSION_PHI_MAX_DEG
    tau_abstain: float = C.FUSION_TAU_ABSTAIN
    tie_window_m: float = C.ZBUFFER_TIE_WINDOW_M
    depth_sigma_m: float = C.DEPTH_CONSISTENCY_SIGMA_M
    priority_score_margin: float = 0.05           # PLACEHOLDER: scores within this are 'tied' for priority


@dataclass
class HitResult:
    target_type: str                      # human_capsule | background
    target_person_id: int | None = None
    body_part_zone: str | None = None
    zone_id: str | None = None
    sub_zone: str | None = None
    depth_m: float | None = None
    hit_point_3d_m: list | None = None
    fusion_score: float = 0.0
    z_buffer_rank: int | None = None
    confidence: float = 0.0
    candidates: int = field(default=0, repr=False)

    def to_json(self) -> dict:
        d = {k: getattr(self, k) for k in ("target_type", "target_person_id", "body_part_zone", "zone_id",
                                           "sub_zone", "depth_m", "hit_point_3d_m", "fusion_score",
                                           "z_buffer_rank", "confidence")}
        return d


def sample_map(m: np.ndarray | None, uv: np.ndarray, image_wh: tuple[int, int]) -> float:
    """Bilinear sample of a (h,w) map defined over the full image, at pixel uv=(u,v)."""
    if m is None:
        return 0.0
    h, w = m.shape[:2]
    x = float(uv[0]) / image_wh[0] * w - 0.5
    y = float(uv[1]) / image_wh[1] * h - 0.5
    if x < -0.5 or y < -0.5 or x > w - 0.5 or y > h - 0.5:
        return 0.0
    x0, y0 = int(math.floor(x)), int(math.floor(y))
    fx, fy = x - x0, y - y0
    def g(i, j):
        return float(m[min(max(j, 0), h - 1), min(max(i, 0), w - 1)])
    return (g(x0, y0) * (1 - fx) * (1 - fy) + g(x0 + 1, y0) * fx * (1 - fy)
            + g(x0, y0 + 1) * (1 - fx) * fy + g(x0 + 1, y0 + 1) * fx * fy)


def fuse_subject(origin: np.ndarray, ray: np.ndarray, theta_unc_deg: float, capsules: list[Capsule],
                 subject_person_id: int, *, K: np.ndarray, image_wh: tuple[int, int],
                 heatmap: np.ndarray | None = None, depth_map: np.ndarray | None = None,
                 params: FusionParams | None = None) -> HitResult:
    """Eq 7.3 + 7.4: pick the front-most capsule the (uncertainty-widened) ray hits,
    scored by 3DFoV cosine-cone weight x [alpha*heatmap + beta*depth consistency + delta*SDF contact]."""
    P = params or FusionParams()
    o = np.asarray(origin, dtype=np.float64)
    v = normalize(ray)
    caps = [c for c in capsules if c.person_id != subject_person_id]       # exclude self-body
    if not caps:
        return HitResult("background")
    A = np.stack([c.a for c in caps]); B = np.stack([c.b for c in caps])
    RA = np.array([c.ra for c in caps]); RB = np.array([c.rb for c in caps])
    eps_tan = math.tan(math.radians(theta_unc_deg))
    t, sdf, u, hit = ray_capsule_hits(o, v, A, B, RA, RB, eps_tan)
    cos_max = math.cos(math.radians(P.phi_max_deg))

    cand = []                                                            # (t, priority, -score, idx, p_k)
    for k in np.flatnonzero(hit):
        p_k = A[k] + u[k] * (B[k] - A[k])                                # s(u*): closest-approach point
        d_k = float(np.linalg.norm(p_k - o))
        if d_k < 1e-6:
            continue
        cos_phi = float(v @ (p_k - o)) / d_k
        w_fov = max(0.0, (cos_phi - cos_max) / (1.0 - cos_max)) ** P.gamma
        if w_fov <= 0.0:
            continue                                                     # distractor outside 3DFoV cone
        uv = project(p_k[None, :], K)[0]
        h_val = sample_map(heatmap, uv, image_wh)
        if depth_map is None:
            c_dep = 1.0                                                  # no depth evidence -> neutral
        else:
            z_map = sample_map(depth_map, uv, image_wh)
            # PRD Eq 7.4 says "depth consistency between capsule depth and Z_map": Z_map is camera-Z, so we
            # compare camera-Z of the capsule point (not ray range d_k, which the Listing C.1 uses).
            c_dep = math.exp(-abs(p_k[2] - z_map) / P.depth_sigma_m) if z_map > 0 else 0.0
        i_sdf = math.exp(-max(0.0, float(sdf[k])) / (eps_tan * float(t[k]) + 1e-4))
        score = w_fov * (P.alpha * h_val + P.beta * c_dep + P.delta * i_sdf)
        if score > P.tau_abstain:
            cand.append((float(t[k]), caps[k].priority, -score, int(k), p_k, score))
    if not cand:
        return HitResult("background", candidates=0)

    # Z-buffer: nearest valid hit wins; within the tie window, anatomical priority then score.
    cand.sort(key=lambda c: c[0])
    t_front = cand[0][0]
    tied = [c for c in cand if c[0] - t_front <= P.tie_window_m]
    # Score decides (PRD Listing C.1). Anatomical priority (Sec 8 table: face/hands = 0) only breaks
    # near-ties, so e.g. face beats the enclosing head capsule but a shoulder can't steal a chest-centre ray.
    best = max(c[5] for c in tied)
    near = [c for c in tied if c[5] >= best - P.priority_score_margin]
    win = sorted(near, key=lambda c: (c[1], c[2]))[0]
    rank = [c[3] for c in cand].index(win[3])
    cap = caps[win[3]]
    p_hit = o + win[0] * v
    conf = float(min(1.0, win[5]) * max(0.3, 1.0 - theta_unc_deg / (2.0 * C.UNC_THETA_MAX_DEG)))  # PLACEHOLDER calibration
    return HitResult("human_capsule", cap.person_id, cap.key if cap.sub_zone is None else cap.key,
                     cap.zone_id, cap.sub_zone, round(win[0], 4), [round(float(x), 4) for x in p_hit],
                     round(win[5], 4), rank, round(conf, 4), candidates=len(cand))
