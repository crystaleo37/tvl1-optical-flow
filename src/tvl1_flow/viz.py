"""Visualization helpers for optical flow fields."""

from __future__ import annotations

import numpy as np


def flow_to_hsv_rgb(u: np.ndarray, clip_mag: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Convert flow (dx, dy) to HSV-based RGB visualization.

    Args:
        u: Flow field with shape ``(H, W, 2)`` where ``u[..., 0]=dx`` and ``u[..., 1]=dy``.
        clip_mag: Magnitude value mapped to ``V=1``. Defaults to 95th percentile.

    Returns:
        ``(rgb_uint8, mag_float)`` where ``rgb_uint8`` has shape ``(H, W, 3)``.
    """

    arr = np.asarray(u, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[-1] != 2:
        raise ValueError(f"Expected flow with shape (H, W, 2), got {arr.shape}")

    dx = arr[..., 0]
    dy = arr[..., 1]
    ang = np.arctan2(dy, dx)
    hue = (ang + np.pi) / (2.0 * np.pi)
    mag = np.sqrt(dx * dx + dy * dy)

    if clip_mag is None:
        clip_mag = float(np.percentile(mag, 95.0))
    clip_mag = float(clip_mag)

    if clip_mag <= 1e-12:
        val = np.zeros_like(mag)
    else:
        val = np.clip(mag / clip_mag, 0.0, 1.0)
    sat = np.ones_like(val)

    hsv = np.stack([hue, sat, val], axis=-1)
    try:
        from matplotlib.colors import hsv_to_rgb
    except Exception as exc:  # pragma: no cover - dependency available in project env
        raise ImportError("matplotlib is required for HSV->RGB conversion.") from exc

    rgb = hsv_to_rgb(hsv)
    rgb_uint8 = np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)
    return rgb_uint8, mag
