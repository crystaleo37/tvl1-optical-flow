"""Multi-scale image/flow pyramid utilities for TV-L1 optical flow."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .warp import bilinear_sample

try:
    from scipy.ndimage import gaussian_filter as _scipy_gaussian_filter
except Exception:  # pragma: no cover - exercised when scipy is unavailable
    _scipy_gaussian_filter = None


def _validate_image2d_float(img: np.ndarray, name: str = "img") -> np.ndarray:
    arr = np.asarray(img)
    if arr.ndim != 2:
        raise ValueError(f"Expected {name} with shape (H, W), got {arr.shape}")
    if not np.issubdtype(arr.dtype, np.floating):
        raise ValueError(f"Expected {name} to be a float array, got {arr.dtype}")
    return arr


def _gaussian_kernel1d(sigma: float) -> np.ndarray:
    if sigma <= 0:
        return np.array([1.0], dtype=np.float64)
    radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= np.sum(k)
    return k


def _convolve1d_replicate(img: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    radius = kernel.size // 2
    if axis == 0:
        padded = np.pad(img, ((radius, radius), (0, 0)), mode="edge")
        windows = sliding_window_view(padded, window_shape=kernel.size, axis=0)
    elif axis == 1:
        padded = np.pad(img, ((0, 0), (radius, radius)), mode="edge")
        windows = sliding_window_view(padded, window_shape=kernel.size, axis=1)
    else:
        raise ValueError(f"Axis must be 0 or 1, got {axis}")
    return np.tensordot(windows, kernel, axes=([-1], [0]))


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Blur a 2D float image with a Gaussian kernel.

    Uses ``scipy.ndimage.gaussian_filter`` when SciPy is available.
    Otherwise falls back to a separable NumPy implementation.

    Args:
        img: Grayscale image of shape ``(H, W)`` with float dtype.
        sigma: Standard deviation of the Gaussian kernel (>= 0).

    Returns:
        Blurred image of shape ``(H, W)``.
    """

    arr = _validate_image2d_float(img, name="img")
    sigma = float(sigma)
    if sigma < 0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")
    if sigma == 0:
        return arr.copy()

    if _scipy_gaussian_filter is not None:
        out = _scipy_gaussian_filter(arr, sigma=sigma, mode="nearest")
        return out.astype(arr.dtype, copy=False)

    kernel = _gaussian_kernel1d(sigma)
    tmp = _convolve1d_replicate(arr.astype(np.float64, copy=False), kernel, axis=1)
    out = _convolve1d_replicate(tmp, kernel, axis=0)
    return out.astype(arr.dtype, copy=False)


def downsample2(img: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Blur then downsample an image by a factor of 2.

    Args:
        img: Grayscale image of shape ``(H, W)`` with float dtype.
        sigma: Gaussian blur sigma applied before subsampling.

    Returns:
        Downsampled image ``blur(img)[::2, ::2]``.
    """

    arr = _validate_image2d_float(img, name="img")
    return gaussian_blur(arr, sigma=sigma)[::2, ::2]


def upsample2(img: np.ndarray, target_shape: Tuple[int, int]) -> np.ndarray:
    """Bilinearly upsample a 2D float image to ``target_shape``.

    Args:
        img: Grayscale image of shape ``(H, W)`` with float dtype.
        target_shape: Target shape ``(target_h, target_w)``.

    Returns:
        Upsampled image of shape ``target_shape``.
    """

    arr = _validate_image2d_float(img, name="img")
    if len(target_shape) != 2:
        raise ValueError(f"target_shape must be (H, W), got {target_shape}")
    target_h, target_w = int(target_shape[0]), int(target_shape[1])
    if target_h <= 0 or target_w <= 0:
        raise ValueError(f"target_shape must be positive, got {target_shape}")

    h, w = arr.shape
    y = np.linspace(0.0, h - 1.0, target_h, dtype=np.float64)
    x = np.linspace(0.0, w - 1.0, target_w, dtype=np.float64)
    yy, xx = np.meshgrid(y, x, indexing="ij")
    out = bilinear_sample(arr, yy, xx)
    return out.astype(arr.dtype, copy=False)


def build_pyramid(img: np.ndarray, n_levels: int, sigma: float = 1.0) -> List[np.ndarray]:
    """Build an image pyramid from full resolution to coarser levels.

    Args:
        img: Base image of shape ``(H, W)`` with float dtype.
        n_levels: Total number of levels (including full resolution).
        sigma: Blur sigma used before each downsample step.

    Returns:
        ``[level0, level1, ..., level_{n_levels-1}]`` where each subsequent
        level is obtained by applying :func:`downsample2` to the previous level.
    """

    arr = _validate_image2d_float(img, name="img")
    if n_levels < 1:
        raise ValueError(f"n_levels must be >= 1, got {n_levels}")

    levels = [arr.copy()]
    for _ in range(1, n_levels):
        levels.append(downsample2(levels[-1], sigma=sigma))
    return levels


def upsample_flow(flow: np.ndarray, target_shape: Tuple[int, int]) -> np.ndarray:
    """Upsample a flow field and scale displacements to target resolution.

    Flow convention is ``flow[..., 0] = dx`` and ``flow[..., 1] = dy``.
    For a 2x finer level, displacements are multiplied by 2 after upsampling.

    Args:
        flow: Flow field of shape ``(H, W, 2)`` with float dtype.
        target_shape: Target spatial shape ``(target_h, target_w)``.

    Returns:
        Upsampled flow of shape ``(target_h, target_w, 2)`` with displacement
        magnitudes scaled by the spatial resolution ratio.
    """

    arr = np.asarray(flow)
    if arr.ndim != 3 or arr.shape[-1] != 2:
        raise ValueError(f"Expected flow with shape (H, W, 2), got {arr.shape}")
    if not np.issubdtype(arr.dtype, np.floating):
        raise ValueError(f"Expected flow to be a float array, got {arr.dtype}")
    if len(target_shape) != 2:
        raise ValueError(f"target_shape must be (H, W), got {target_shape}")
    target_h, target_w = int(target_shape[0]), int(target_shape[1])
    if target_h <= 0 or target_w <= 0:
        raise ValueError(f"target_shape must be positive, got {target_shape}")

    h, w = arr.shape[:2]
    scale_y = target_h / h
    scale_x = target_w / w

    up_dx = upsample2(arr[..., 0], target_shape) * scale_x
    up_dy = upsample2(arr[..., 1], target_shape) * scale_y

    out = np.empty((target_h, target_w, 2), dtype=arr.dtype)
    out[..., 0] = up_dx
    out[..., 1] = up_dy
    return out
