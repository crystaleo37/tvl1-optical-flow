"""Evaluation metrics for optical flow experiments."""

from __future__ import annotations

import numpy as np


def photometric_error(i0: np.ndarray, i1_warp: np.ndarray) -> float:
    """Return mean absolute photometric error.

    Args:
        i0: Reference image of shape ``(H, W)``.
        i1_warp: Warped image of shape ``(H, W)``.

    Returns:
        ``mean(abs(i1_warp - i0))`` as a Python float.
    """

    a = np.asarray(i0)
    b = np.asarray(i1_warp)
    if a.ndim != 2 or b.ndim != 2 or a.shape != b.shape:
        raise ValueError(f"Expected matching 2D images, got {a.shape} and {b.shape}")
    return float(np.mean(np.abs(b - a)))
