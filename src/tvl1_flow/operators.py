"""Discrete differential operators used by TV-L1 optical flow."""

from __future__ import annotations

import numpy as np


def grad(f: np.ndarray) -> np.ndarray:
    """Compute forward differences with replicate (Neumann) boundary.

    Args:
        f: Scalar image/field of shape ``(H, W)``.

    Returns:
        Array of shape ``(H, W, 2)`` with component order ``(dy, dx)``:
        - ``g[..., 0]`` = forward difference along rows (y-direction)
        - ``g[..., 1]`` = forward difference along columns (x-direction)

    Notes:
        Boundary handling is Neumann/replicate, so the last row/column
        gradient values are zero.
    """

    if f.ndim != 2:
        raise ValueError(f"Expected f with shape (H, W), got {f.shape}")

    g = np.zeros(f.shape + (2,), dtype=f.dtype)
    g[:-1, :, 0] = f[1:, :] - f[:-1, :]
    g[:, :-1, 1] = f[:, 1:] - f[:, :-1]
    return g


def div(p: np.ndarray) -> np.ndarray:
    """Compute divergence as negative adjoint of ``grad``.

    Args:
        p: Vector field of shape ``(H, W, 2)`` with component order ``(dy, dx)``
           matching :func:`grad`.

    Returns:
        Scalar divergence of shape ``(H, W)`` satisfying the discrete adjoint
        property:
        ``<grad(f), p> = -<f, div(p)>`` for all scalar fields ``f`` and vector
        fields ``p`` (with the same inner-product weighting).
    """

    if p.ndim != 3 or p.shape[-1] != 2:
        raise ValueError(f"Expected p with shape (H, W, 2), got {p.shape}")

    h, w, _ = p.shape
    py = p[..., 0]
    px = p[..., 1]

    out = np.zeros((h, w), dtype=p.dtype)

    if h > 1:
        out[0, :] += py[0, :]
        if h > 2:
            out[1:-1, :] += py[1:-1, :] - py[:-2, :]
        out[-1, :] += -py[-2, :]

    if w > 1:
        out[:, 0] += px[:, 0]
        if w > 2:
            out[:, 1:-1] += px[:, 1:-1] - px[:, :-2]
        out[:, -1] += -px[:, -2]

    return out
