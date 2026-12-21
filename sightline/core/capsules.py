"""Canonical 18-zone anatomical taxonomy (PRD Sec 8) built from DWPose 133 whole-body
keypoints (COCO-WholeBody order) as tapered 3D capsules, FR-09 / FR-10.

Keypoint layout (COCO-WholeBody): body 0-16 (COCO-17), feet 17-22, face 23-90 (68 pts),
left hand 91-111, right hand 112-132. "Left/right" = the subject's own left/right.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .. import constants as C

# COCO-17
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI = 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KNE, R_KNE, L_ANK, R_ANK = 11, 12, 13, 14, 15, 16
L_BIG_TOE, R_BIG_TOE = 17, 20
FACE0 = 23
CHIN = FACE0 + 8
L_HAND0, R_HAND0 = 91, 112
L_MIDDLE_MCP, R_MIDDLE_MCP = L_HAND0 + 9, R_HAND0 + 9
N_KEYPOINTS = 133

# zone_id -> (key, group, priority)   priority: 0 highest (wins z-ties), per Sec 8 table
ZONES = {
    "Z01": ("head", "Head & Neck", 1), "Z02": ("face", "Head & Neck", 0),
    "Z03": ("neck", "Head & Neck", 2), "Z04": ("chest", "Torso", 3),
    "Z05": ("abdomen", "Torso", 3), "Z06": ("shoulder_l", "Upper Limbs", 2),
    "Z07": ("shoulder_r", "Upper Limbs", 2), "Z08": ("upper_arm_l", "Upper Limbs", 2),
    "Z09": ("upper_arm_r", "Upper Limbs", 2), "Z10": ("forearm_l", "Upper Limbs", 1),
    "Z11": ("forearm_r", "Upper Limbs", 1), "Z12": ("hand_l", "Upper Limbs", 0),
    "Z13": ("hand_r", "Upper Limbs", 0), "Z14": ("thigh_l", "Lower Limbs", 3),
    "Z15": ("thigh_r", "Lower Limbs", 3), "Z16": ("calf_l", "Lower Limbs", 3),
    "Z17": ("calf_r", "Lower Limbs", 3), "Z18": ("feet", "Lower Limbs", 3),
}
ZONE_KEY_TO_ID = {v[0]: k for k, v in ZONES.items()}
MICRO_ZONES = ("face_eyes", "face_nose", "face_mouth", "face_ear")
assert len(ZONES) == 18

# Taper profiles (r_a, r_b) in metres, midpoints of the ranges in the Sec 8 table.
TAPER = {
    "Z01": (0.105, 0.100), "Z02": (0.075, 0.060), "Z03": (0.060, 0.055),
    "Z04": (0.140, 0.125), "Z05": (0.125, 0.135), "Z06": (0.075, 0.070), "Z07": (0.075, 0.070),
    "Z08": (0.055, 0.045), "Z09": (0.055, 0.045), "Z10": (0.045, 0.034), "Z11": (0.045, 0.034),
    "Z12": (0.048, 0.036), "Z13": (0.048, 0.036), "Z14": (0.085, 0.062), "Z15": (0.085, 0.062),
    "Z16": (0.058, 0.040), "Z17": (0.058, 0.040), "Z18": (0.048, 0.035),
}


@dataclass(frozen=True)
class Capsule:
    zone_id: str
    key: str
    a: np.ndarray
    b: np.ndarray
    ra: float
    rb: float
    person_id: int
    priority: int
    sub_zone: str | None = None

    @property
    def mid(self) -> np.ndarray:
        return 0.5 * (self.a + self.b)


def _mid(kp, i, j):
    return 0.5 * (kp[i] + kp[j])


def build_capsules(kp3d: np.ndarray, conf: np.ndarray, person_id: int, *,
                   conf_thr: float = 0.3, tier: int = 0, face_width_px: float = 0.0,
                   yaw_deg: float = 0.0) -> list[Capsule]:
    """Build capsules for one person from (133,3) camera-frame keypoints (metres) + (133,) conf.
    Capsules whose anchor keypoints are below `conf_thr` are omitted (never hallucinated).
    Micro-zones are emitted only at tier L0 and when activation rules hold (FR-10)."""
    kp = np.asarray(kp3d, dtype=np.float64)
    cf = np.asarray(conf, dtype=np.float64)
    if kp.shape != (N_KEYPOINTS, 3) or cf.shape != (N_KEYPOINTS,):
        raise ValueError("expected (133,3) keypoints and (133,) confidences")
    ok = lambda *idx: all(cf[i] >= conf_thr for i in idx)
    out: list[Capsule] = []

    def add(zid, a, b, sub=None, key=None):
        k, _, pri = ZONES[zid]
        ra, rb = TAPER[zid]
        out.append(Capsule(zid, key or k, np.asarray(a, float), np.asarray(b, float), ra, rb, person_id, pri, sub))

    have_sho = ok(L_SHO, R_SHO)
    have_hip = ok(L_HIP, R_HIP)
    mid_sho = _mid(kp, L_SHO, R_SHO) if have_sho else None
    mid_hip = _mid(kp, L_HIP, R_HIP) if have_hip else None

    # Head / face / neck
    skull = None
    if ok(L_EAR, R_EAR):
        skull = _mid(kp, L_EAR, R_EAR)
    elif ok(NOSE):
        skull = kp[NOSE] + np.array([0.0, -0.02, 0.09])        # nose is ~9 cm in front of skull centre
    neck_base = mid_sho
    if skull is not None:
        tgt = neck_base if neck_base is not None else skull + np.array([0.0, 0.18, 0.0])
        add("Z01", skull, skull + 0.3 * (tgt - skull))
    if ok(L_EYE, R_EYE):
        eyes = _mid(kp, L_EYE, R_EYE)
        chin = kp[CHIN] if ok(CHIN) else (kp[NOSE] + np.array([0.0, 0.07, 0.0]) if ok(NOSE) else eyes + np.array([0.0, 0.12, 0.0]))
        add("Z02", eyes, chin)
        if neck_base is not None:
            add("Z03", chin, neck_base)
    # Torso
    if have_sho and have_hip:
        sternum = mid_sho + 0.55 * (mid_hip - mid_sho)
        add("Z04", mid_sho, sternum)
        add("Z05", sternum, mid_hip)
    # Limbs (left = even zone ids in the l/r pairs)
    if have_sho:
        if ok(L_SHO): add("Z06", mid_sho, kp[L_SHO])
        if ok(R_SHO): add("Z07", mid_sho, kp[R_SHO])
    for zl, zr, (sl, el), (sr, er) in [("Z08", "Z09", (L_SHO, L_ELB), (R_SHO, R_ELB)),
                                        ("Z10", "Z11", (L_ELB, L_WRI), (R_ELB, R_WRI)),
                                        ("Z14", "Z15", (L_HIP, L_KNE), (R_HIP, R_KNE)),
                                        ("Z16", "Z17", (L_KNE, L_ANK), (R_KNE, R_ANK))]:
        if ok(sl, el): add(zl, kp[sl], kp[el])
        if ok(sr, er): add(zr, kp[sr], kp[er])
    # Hands: wrist <-> middle MCP (fallback: wrist + short stub toward forearm direction)
    for zid, wri, mcp, elb in (("Z12", L_WRI, L_MIDDLE_MCP, L_ELB), ("Z13", R_WRI, R_MIDDLE_MCP, R_ELB)):
        if ok(wri):
            if ok(mcp):
                end = kp[mcp]
            elif ok(elb):
                d = kp[wri] - kp[elb]
                end = kp[wri] + 0.4 * d / (np.linalg.norm(d) + 1e-9) * 0.18
            else:
                continue
            add(zid, kp[wri], end)
    # Feet: two sub-capsules under Z18
    for sub, ank, toe in (("foot_l", L_ANK, L_BIG_TOE), ("foot_r", R_ANK, R_BIG_TOE)):
        if ok(ank, toe):
            add("Z18", kp[ank], kp[toe], sub=sub)

    # Micro-zones: L0 only (FR-10). Never emitted for distant / low-res heads.
    if tier == 0 and face_width_px >= C.MICRO_FACE_MIN_WIDTH_PX and ok(L_EYE, R_EYE):
        f = lambda i: kp[FACE0 + i]
        fok = lambda *idx: all(cf[FACE0 + i] >= conf_thr for i in idx)
        micro = {}
        if fok(36, 39, 42, 45):
            micro["face_eyes"] = (0.5 * (f(36) + f(39)), 0.5 * (f(42) + f(45)), 0.030, 0.030)
        if fok(27, 33):
            micro["face_nose"] = (f(27), f(33), 0.020, 0.025)
        if fok(48, 54):
            micro["face_mouth"] = (f(48), f(54), 0.025, 0.025)
        for name, (a, b, ra, rb) in micro.items():
            out.append(Capsule("Z02", name, np.asarray(a, float), np.asarray(b, float), ra, rb, person_id, 0, sub_zone=name))
    if tier == 0 and abs(yaw_deg) >= C.MICRO_EAR_MIN_YAW_DEG:
        for side, idx in (("L", L_EAR), ("R", R_EAR)):
            if ok(idx):
                p = kp[idx]
                out.append(Capsule("Z02", "face_ear", p, p + np.array([0.0, 0.03, 0.0]), 0.03, 0.03,
                                   person_id, 0, sub_zone=f"face_ear_{side}"))
    return out
