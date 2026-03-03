"""Image warping utilities for optical-flow-based sampling."""

from __future__ import annotations

import numpy as np


def bilinear_sample(image: np.ndarray, y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Sample a 2D grayscale image with bilinear interpolation.

    Coordinates are clamped to image bounds before interpolation.

    Args:
        image: Grayscale image of shape ``(H, W)``.
        y: Row coordinates (scalar or array-like).
        x: Column coordinates (scalar or array-like).

    Returns:
        Interpolated values with shape equal to the broadcasted shape of ``y``
        and ``x``.
    """

    if image.ndim != 2:
        raise ValueError(f"Expected image with shape (H, W), got {image.shape}")

    h, w = image.shape
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)

    y = np.clip(y, 0.0, h - 1.0)
    x = np.clip(x, 0.0, w - 1.0)

    y0 = np.floor(y).astype(np.intp)
    x0 = np.floor(x).astype(np.intp)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)

    wy = y - y0
    wx = x - x0

    i00 = image[y0, x0]
    i01 = image[y0, x1]
    i10 = image[y1, x0]
    i11 = image[y1, x1]

    return (
        (1.0 - wy) * (1.0 - wx) * i00
        + (1.0 - wy) * wx * i01
        + wy * (1.0 - wx) * i10
        + wy * wx * i11
    )


def warp_image(image: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Warp a grayscale image using a flow field.

    Uses the flow convention ``u[..., 0] = dx`` and ``u[..., 1] = dy`` and
    computes:
    ``I_warp[y, x] = bilinear_sample(image, y + dy, x + dx)``.

    Args:
        image: Grayscale image of shape ``(H, W)``.
        u: Flow field of shape ``(H, W, 2)``.

    Returns:
        Warped image of shape ``(H, W)``.
    """

    if image.ndim != 2:
        raise ValueError(f"Expected image with shape (H, W), got {image.shape}")
    if u.ndim != 3 or u.shape[-1] != 2:
        raise ValueError(f"Expected flow with shape (H, W, 2), got {u.shape}")
    if u.shape[:2] != image.shape:
        raise ValueError(
            f"Flow/image shape mismatch: image {image.shape}, flow {u.shape}"
        )

    h, w = image.shape
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    return bilinear_sample(image, yy + u[..., 1], xx + u[..., 0])
