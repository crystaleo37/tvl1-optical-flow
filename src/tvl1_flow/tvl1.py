"""Single/multi-scale TV-L1 optical flow (Zach, Pock, Bischof 2007).

Flow convention is ``u[..., 0] = dx`` and ``u[..., 1] = dy``.
Warping follows ``I_warp[y, x] = I(y + dy, x + dx)`` to align ``I1`` toward ``I0``.
"""

from __future__ import annotations

import numpy as np

from .operators import div as div_field
from .operators import grad as grad_scalar
from .pyramid import build_pyramid, upsample_flow
from .warp import warp_image


def _validate_image(img: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(img)
    if arr.ndim != 2:
        raise ValueError(f"Expected {name} with shape (H, W), got {arr.shape}")
    if not np.issubdtype(arr.dtype, np.floating):
        raise ValueError(f"Expected {name} to be float, got {arr.dtype}")
    if np.min(arr) < -1e-9 or np.max(arr) > 1.0 + 1e-9:
        raise ValueError(f"Expected {name} normalized to [0, 1], got range {arr.min()}..{arr.max()}")
    return arr.astype(np.float64, copy=False)


def _to_float64_unit(img: np.ndarray, name: str) -> np.ndarray:
    """Convert a 2D image to float64 and normalize to [0, 1] when needed."""

    arr = np.asarray(img)
    if arr.ndim != 2:
        raise ValueError(f"Expected {name} with shape (H, W), got {arr.shape}")

    out = arr.astype(np.float64, copy=False)
    vmin = float(np.min(out))
    vmax = float(np.max(out))
    if vmin < 0.0 or vmax > 1.0:
        span = vmax - vmin
        if span <= 1e-12:
            return np.zeros_like(out)
        out = (out - vmin) / span
    return out


def _tv_prox_chambolle(
    v: np.ndarray,
    theta: float,
    tau: float,
    n_inner: int,
    p_init: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """TV proximal map for one scalar flow component via dual projection.

    Solves (approximately):
        min_u TV(u) + (1 / (2*theta)) * ||u - v||_2^2

    with Chambolle's projected dual iterations. The primal solution is:
        u = v + theta * div(p)
    """

    if p_init is None:
        p = np.zeros(v.shape + (2,), dtype=np.float64)
    else:
        p = p_init.astype(np.float64, copy=True)

    inv_theta = 1.0 / theta
    step = tau * inv_theta

    for _ in range(n_inner):
        u = v + theta * div_field(p)
        q = p + step * grad_scalar(u)
        q_norm = np.sqrt(q[..., 0] * q[..., 0] + q[..., 1] * q[..., 1])
        p = q / np.maximum(1.0, q_norm)[..., None]

    u = v + theta * div_field(p)
    return u, p


def tvl1_single_scale(
    I0: np.ndarray,
    I1: np.ndarray,
    lambda_: float = 40.0,
    theta: float = 0.3,
    tau: float = 0.125,
    n_warps: int = 5,
    n_outer: int = 30,
    n_inner: int = 10,
    u0: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate optical flow with a single-scale TV-L1 fixed-point solver.

    Conventions:
    - ``u.shape == (H, W, 2)``
    - ``u[..., 0] = dx`` (x/column displacement)
    - ``u[..., 1] = dy`` (y/row displacement)
    - ``grad_scalar(f)[..., 0] = dy`` and ``[..., 1] = dx``

    Args:
        I0: Reference image in ``[0, 1]``, shape ``(H, W)``.
        I1: Target image in ``[0, 1]``, shape ``(H, W)``.
        lambda_: TV-L1 data-term weight.
        theta: Coupling parameter between auxiliary and primal variables.
        tau: Dual ascent step used in Chambolle iterations.
        n_warps: Number of linearization/warping steps.
        n_outer: Number of outer fixed-point updates per warp.
        n_inner: Number of dual TV prox iterations per outer step.
        u0: Optional initialization flow, shape ``(H, W, 2)``.

    Returns:
        Estimated flow ``u`` with shape ``(H, W, 2)``.
    """

    I0f = _validate_image(I0, "I0")
    I1f = _validate_image(I1, "I1")
    if I0f.shape != I1f.shape:
        raise ValueError(f"I0 and I1 must have same shape, got {I0f.shape} and {I1f.shape}")
    if theta <= 0.0:
        raise ValueError(f"theta must be > 0, got {theta}")
    if tau <= 0.0:
        raise ValueError(f"tau must be > 0, got {tau}")
    if n_warps < 1 or n_outer < 1 or n_inner < 1:
        raise ValueError(
            f"Expected positive iteration counts, got n_warps={n_warps}, "
            f"n_outer={n_outer}, n_inner={n_inner}"
        )

    h, w = I0f.shape
    if u0 is None:
        u = np.zeros((h, w, 2), dtype=np.float64)
    else:
        u = np.asarray(u0, dtype=np.float64)
        if u.shape != (h, w, 2):
            raise ValueError(f"Expected u0 shape {(h, w, 2)}, got {u.shape}")
        u = u.copy()

    eps = 1e-12
    lam_theta = float(lambda_ * theta)

    for _ in range(n_warps):
        # Linearize data term around current flow estimate.
        u_warp = u.copy()
        I1_w = warp_image(I1f, u)
        grad_w = grad_scalar(I1_w)
        Iy = grad_w[..., 0]
        Ix = grad_w[..., 1]
        g2 = Ix * Ix + Iy * Iy + eps
        rho_c = I1_w - I0f - Ix * u_warp[..., 0] - Iy * u_warp[..., 1]

        p_dx = np.zeros((h, w, 2), dtype=np.float64)
        p_dy = np.zeros((h, w, 2), dtype=np.float64)

        for _ in range(n_outer):
            # Pointwise shrinkage for the linearized L1 data term.
            rho = rho_c + Ix * u[..., 0] + Iy * u[..., 1]
            thresh = lam_theta * g2

            v = np.empty_like(u)
            v[..., 0] = u[..., 0]
            v[..., 1] = u[..., 1]

            mask_low = rho < -thresh
            mask_high = rho > thresh
            mask_mid = ~(mask_low | mask_high)

            v[..., 0][mask_low] = u[..., 0][mask_low] + lam_theta * Ix[mask_low]
            v[..., 1][mask_low] = u[..., 1][mask_low] + lam_theta * Iy[mask_low]

            v[..., 0][mask_high] = u[..., 0][mask_high] - lam_theta * Ix[mask_high]
            v[..., 1][mask_high] = u[..., 1][mask_high] - lam_theta * Iy[mask_high]

            alpha = rho / g2
            v[..., 0][mask_mid] = u[..., 0][mask_mid] - alpha[mask_mid] * Ix[mask_mid]
            v[..., 1][mask_mid] = u[..., 1][mask_mid] - alpha[mask_mid] * Iy[mask_mid]

            # TV proximal step, solved independently for dx and dy components.
            u_dx, p_dx = _tv_prox_chambolle(v[..., 0], theta, tau, n_inner, p_init=p_dx)
            u_dy, p_dy = _tv_prox_chambolle(v[..., 1], theta, tau, n_inner, p_init=p_dy)

            u[..., 0] = u_dx
            u[..., 1] = u_dy

    return u


def tvl1_multiscale(
    I0: np.ndarray,
    I1: np.ndarray,
    n_levels: int = 5,
    pyramid_sigma: float = 1.0,
    lambda_: float = 40.0,
    theta: float = 0.3,
    tau: float = 0.125,
    n_warps: int = 5,
    n_outer: int = 30,
    n_inner: int = 10,
    u0: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate optical flow using coarse-to-fine single-scale TV-L1.

    Inputs are converted to ``float64`` and normalized to ``[0, 1]`` if needed.
    At each finer level, the current flow estimate is resized with
    :func:`tvl1_flow.pyramid.upsample_flow`, which also rescales displacement
    magnitudes according to the resolution change.

    Args:
        I0: Reference image, shape ``(H, W)``.
        I1: Target image, shape ``(H, W)``.
        n_levels: Number of pyramid levels including full resolution.
        pyramid_sigma: Gaussian sigma used for pyramid construction.
        lambda_: TV-L1 data-term weight.
        theta: Coupling parameter between auxiliary and primal variables.
        tau: Dual ascent step used in Chambolle iterations.
        n_warps: Number of warps per level.
        n_outer: Number of outer fixed-point iterations per warp.
        n_inner: Number of dual iterations per outer step.
        u0: Optional initial flow, typically at full resolution.

    Returns:
        Full-resolution flow ``u`` with shape ``(H, W, 2)`` where
        ``u[..., 0] = dx`` and ``u[..., 1] = dy``.
    """

    if n_levels < 1:
        raise ValueError(f"n_levels must be >= 1, got {n_levels}")

    I0f = _to_float64_unit(I0, "I0")
    I1f = _to_float64_unit(I1, "I1")
    if I0f.shape != I1f.shape:
        raise ValueError(f"I0 and I1 must have same shape, got {I0f.shape} and {I1f.shape}")

    pyr0 = build_pyramid(I0f, n_levels=n_levels, sigma=pyramid_sigma)
    pyr1 = build_pyramid(I1f, n_levels=n_levels, sigma=pyramid_sigma)

    coarsest_shape = pyr0[-1].shape
    if u0 is None:
        u = np.zeros(coarsest_shape + (2,), dtype=np.float64)
    else:
        u_arr = np.asarray(u0, dtype=np.float64)
        if u_arr.ndim != 3 or u_arr.shape[-1] != 2:
            raise ValueError(f"Expected u0 with shape (H, W, 2), got {u_arr.shape}")
        u = upsample_flow(u_arr, target_shape=coarsest_shape)

    for level in range(n_levels - 1, -1, -1):
        i0_level = pyr0[level]
        i1_level = pyr1[level]
        if level != n_levels - 1:
            u = upsample_flow(u, target_shape=i0_level.shape)
        u = tvl1_single_scale(
            i0_level,
            i1_level,
            lambda_=lambda_,
            theta=theta,
            tau=tau,
            n_warps=n_warps,
            n_outer=n_outer,
            n_inner=n_inner,
            u0=u,
        )

    return u
