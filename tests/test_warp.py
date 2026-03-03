import numpy as np

from tvl1_flow.warp import bilinear_sample, warp_image


def test_bilinear_sample_basic_points():
    image = np.array([[0.0, 1.0], [2.0, 3.0]])

    v_center = bilinear_sample(image, 0.5, 0.5)
    np.testing.assert_allclose(v_center, 1.5, atol=1e-12)

    # Clamped out-of-bounds should sample corners.
    np.testing.assert_allclose(bilinear_sample(image, -5.0, -2.0), 0.0, atol=1e-12)
    np.testing.assert_allclose(bilinear_sample(image, 5.0, 3.0), 3.0, atol=1e-12)


def test_warp_identity_returns_same_image():
    rng = np.random.default_rng(1)
    image = rng.normal(size=(25, 31))
    u = np.zeros((25, 31, 2), dtype=np.float64)

    warped = warp_image(image, u)
    np.testing.assert_allclose(warped, image, atol=1e-6, rtol=0.0)


def test_warp_constant_translation_matches_expected():
    h, w = 40, 50
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")

    # Affine image: bilinear interpolation is exact under translation.
    image = 0.2 * yy + 0.4 * xx + 1.0

    dx = 1.25
    dy = -0.75
    u = np.zeros((h, w, 2), dtype=np.float64)
    u[..., 0] = dx
    u[..., 1] = dy

    warped = warp_image(image, u)

    yq = np.clip(yy + dy, 0.0, h - 1.0)
    xq = np.clip(xx + dx, 0.0, w - 1.0)
    expected = 0.2 * yq + 0.4 * xq + 1.0

    np.testing.assert_allclose(warped, expected, atol=1e-6, rtol=0.0)
