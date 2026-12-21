"""Multi-view least-squares skew-ray triangulation (PRD Eq 7.7), FR-17 (P2)."""
from __future__ import annotations
import numpy as np
from .geometry import normalize


def triangulate_rays(origins: list[np.ndarray], dirs: list[np.ndarray], theta_unc_deg: list[float] | None = None):
    """Solve (sum w (I - v v^T)) x = sum w (I - v v^T) o with w_c ~ 1/theta_c^2.
    Returns (x, residual_rms_m). Raises ValueError when rays are (near-)parallel (ill-posed)."""
    if len(origins) < 2:
        raise ValueError("need >= 2 rays")
    w = np.ones(len(origins)) if theta_unc_deg is None else 1.0 / np.maximum(np.asarray(theta_unc_deg, float), 1e-3) ** 2
    M = np.zeros((3, 3)); b = np.zeros(3)
    I = np.eye(3)
    for wc, o, v in zip(w, origins, dirs):
        v = normalize(v); P = I - np.outer(v, v)
        M += wc * P; b += wc * (P @ np.asarray(o, float))
    if np.linalg.cond(M) > 1e8:
        raise ValueError("rays are near-parallel; triangulation ill-conditioned")
    x = np.linalg.solve(M, b)
    res = [np.linalg.norm((I - np.outer(normalize(v), normalize(v))) @ (x - np.asarray(o, float))) for o, v in zip(origins, dirs)]
    return x, float(np.sqrt(np.mean(np.square(res))))
