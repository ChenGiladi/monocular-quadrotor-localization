"""Metric camera geometry. Optical axes: right, down, forward; depth is axial Z."""
import numpy as np


def backproject(depth, K):
    depth = np.asarray(depth)
    v, u = np.indices(depth.shape)
    rays = np.stack((u, v, np.ones_like(u)), axis=-1) @ np.linalg.inv(K).T
    return rays * depth[..., None]


def transform_points(points, T):
    return np.asarray(points) @ T[:3, :3].T + T[:3, 3]


def project(points, K):
    q = np.asarray(points) @ K.T
    with np.errstate(divide='ignore', invalid='ignore'):
        uv = q[..., :2] / q[..., 2:3]
    return uv, q[..., 2]


def warp_depth(previous_depth, K, previous_to_current):
    """Forward z-buffer. Returns current-grid depth/validity and previous-grid rigid flow."""
    h, w = previous_depth.shape
    points = transform_points(backproject(previous_depth, K), previous_to_current)
    uv, z = project(points, K)
    v, u = np.indices((h, w))
    flow = uv - np.stack((u, v), -1)
    valid = (np.isfinite(previous_depth) & (previous_depth > 0)
             & np.isfinite(uv).all(-1) & (z > 0))
    pixel = np.rint(np.nan_to_num(uv, nan=-1, posinf=-1, neginf=-1)).astype(int)
    valid &= (pixel[..., 0] >= 0) & (pixel[..., 0] < w) & (pixel[..., 1] >= 0) & (pixel[..., 1] < h)
    out = np.full(h*w, np.inf)
    np.minimum.at(out, pixel[..., 1][valid]*w+pixel[..., 0][valid], z[valid])
    out = out.reshape(h, w)
    mask = np.isfinite(out)
    return np.where(mask, out, 0).astype(np.float32), mask, flow.astype(np.float32)


def camera_covariance_to_world(covariance, camera_to_world):
    R = camera_to_world[:3, :3]
    return R @ covariance @ R.T


def symmetrize_psd(P, floor=1e-8):
    P = (P + P.T)*.5
    values, vectors = np.linalg.eigh(P)
    return (vectors*np.maximum(values, floor)) @ vectors.T
