import numpy as np

from tvl1_flow.metrics import photometric_error
from tvl1_flow.tvl1 import tvl1_single_scale
from tvl1_flow.warp import bilinear_sample, warp_image


def _synthetic_image(h: int, w: int) -> np.ndarray:
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, h, dtype=np.float64),
        np.linspace(0.0, 1.0, w, dtype=np.float64),
        indexing="ij",
    )
    img = 0.35 * yy + 0.65 * xx
    img += 0.12 * np.sin(2.0 * np.pi * xx) * np.cos(2.0 * np.pi * yy)
    img[18:42, 24:56] += 0.18
    img = np.clip(img, 0.0, 1.0)
    return img


def test_tvl1_single_scale_translation_smoke():
    h, w = 64, 80
    dx_true = 2.6
    dy_true = -1.4

    i0 = _synthetic_image(h, w)
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    i1 = bilinear_sample(i0, yy - dy_true, xx - dx_true)

    u_init = np.zeros((h, w, 2), dtype=np.float64)
    err_init = photometric_error(i0, warp_image(i1, u_init))

    u = tvl1_single_scale(
        i0,
        i1,
        lambda_=40.0,
        theta=0.3,
        tau=0.125,
        n_warps=4,
        n_outer=12,
        n_inner=8,
        u0=u_init,
    )

    err_final = photometric_error(i0, warp_image(i1, u))

    assert err_final < err_init

    interior = u[8:-8, 8:-8]
    med_dx = float(np.median(interior[..., 0]))
    med_dy = float(np.median(interior[..., 1]))

    assert abs(med_dx - dx_true) < 1.0
    assert abs(med_dy - dy_true) < 1.0
