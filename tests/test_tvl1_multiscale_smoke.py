import numpy as np

from tvl1_flow.metrics import photometric_error
from tvl1_flow.tvl1 import tvl1_multiscale
from tvl1_flow.warp import bilinear_sample, warp_image


def _synthetic_image(h: int, w: int) -> np.ndarray:
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, h, dtype=np.float64),
        np.linspace(0.0, 1.0, w, dtype=np.float64),
        indexing="ij",
    )
    img = 0.30 * yy + 0.70 * xx
    img += 0.15 * np.sin(2.0 * np.pi * xx) * np.cos(2.0 * np.pi * yy)
    img[24:58, 32:74] += 0.20
    return np.clip(img, 0.0, 1.0)


def test_tvl1_multiscale_large_translation_smoke():
    h, w = 96, 128
    dx_true = 10.0
    dy_true = -6.0

    i0 = _synthetic_image(h, w)
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    i1 = bilinear_sample(i0, yy - dy_true, xx - dx_true)

    u_zero = np.zeros((h, w, 2), dtype=np.float64)
    err_before = photometric_error(i0, warp_image(i1, u_zero))

    u = tvl1_multiscale(
        i0,
        i1,
        n_levels=4,
        pyramid_sigma=1.0,
        lambda_=40.0,
        theta=0.3,
        tau=0.125,
        n_warps=4,
        n_outer=10,
        n_inner=6,
    )
    err_after = photometric_error(i0, warp_image(i1, u))
    assert err_after < err_before

    interior = u[12:-12, 12:-12]
    med_dx = float(np.median(interior[..., 0]))
    med_dy = float(np.median(interior[..., 1]))

    baseline_dist = np.hypot(dx_true, dy_true)
    est_dist = np.hypot(med_dx - dx_true, med_dy - dy_true)
    assert est_dist < baseline_dist
    assert abs(med_dx - dx_true) < 2.0
    assert abs(med_dy - dy_true) < 2.0
