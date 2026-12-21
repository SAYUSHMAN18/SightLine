"""S^2 gaze geometry, miss-radius model, unprojection and frame transforms.
PRD refs: Eq 7.1, 7.2, 7.7 and Appendix A."""
from __future__ import annotations
import math
import numpy as np

EPS = 1e-12


def yaw_pitch_to_unit(yaw_rad: float, pitch_rad: float) -> np.ndarray:
    """Eq 7.1: v = [cos(phi) sin(psi), -sin(phi), cos(phi) cos(psi)] (phi=pitch, psi=yaw).
    OpenCV RDF: +Y is down, so looking *down* increases v_y -> pitch>0 (up) gives -sin."""
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    return np.array([cp * math.sin(yaw_rad), -sp, cp * math.cos(yaw_rad)], dtype=np.float64)


def unit_to_yaw_pitch(v: np.ndarray) -> tuple[float, float]:
    v = normalize(v)
    return math.atan2(v[0], v[2]), math.asin(float(np.clip(-v[1], -1.0, 1.0)))


def normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / (np.linalg.norm(v) + EPS)


def geodesic_angle(u: np.ndarray, v: np.ndarray) -> float:
    """Eq 7.1: atan2(|u x v|, u.v); stable near 0 and pi (unlike arccos)."""
    return math.atan2(float(np.linalg.norm(np.cross(u, v))), float(np.dot(u, v)))


def slerp_s2(u: np.ndarray, v: np.ndarray, alpha: float) -> np.ndarray:
    omega = geodesic_angle(u, v)
    if omega < 1e-6:
        out = (1.0 - alpha) * u + alpha * v
    elif math.pi - omega < 1e-6:
        # antipodal: great circle undefined; pick any orthogonal axis deterministically
        axis = np.cross(u, np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(u, np.array([0.0, 1.0, 0.0]))
        axis = normalize(axis)
        out = math.cos(alpha * math.pi) * u + math.sin(alpha * math.pi) * axis
    else:
        s = math.sin(omega)
        out = (math.sin((1.0 - alpha) * omega) * u + math.sin(alpha * omega) * v) / s
    return normalize(out)


def miss_radius_m(distance_m: float, theta_deg: float) -> float:
    """Eq 7.2: r = d * tan(theta)."""
    return distance_m * math.tan(math.radians(theta_deg))


def unproject(uv: np.ndarray, z: np.ndarray | float, K: np.ndarray) -> np.ndarray:
    """Pixel (undistorted) + metric depth -> camera-frame point. p = Z * K^-1 [u,v,1]."""
    uv = np.atleast_2d(np.asarray(uv, dtype=np.float64))
    ones = np.ones((uv.shape[0], 1))
    rays = (np.linalg.inv(K) @ np.hstack([uv, ones]).T).T
    z = np.broadcast_to(np.asarray(z, dtype=np.float64), (uv.shape[0],))
    return rays * z[:, None]


def project(p_cam: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Camera-frame point(s) -> pixel(s)."""
    p = np.atleast_2d(np.asarray(p_cam, dtype=np.float64))
    z = np.maximum(p[:, 2:3], 1e-9)
    uvw = (K @ (p / z).T).T
    return uvw[:, :2]


def cam_to_world_point(p_cam: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """App. A: p_world = R^T (p_cam - t). (R,t) map world -> camera: p_cam = R p_w + t."""
    return (R.T @ (np.asarray(p_cam, dtype=np.float64) - np.asarray(t, dtype=np.float64).reshape(3))).reshape(3)


def cam_to_world_dir(v_cam: np.ndarray, R: np.ndarray) -> np.ndarray:
    """App. A: directions use rotation only so ||v|| is preserved."""
    return R.T @ np.asarray(v_cam, dtype=np.float64)


def rot_y(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)
