import numpy as np

from tvl1_flow.pyramid import build_pyramid, upsample2, upsample_flow


def test_build_pyramid_shapes():
    img = np.zeros((17, 10), dtype=np.float64)
    pyr = build_pyramid(img, n_levels=4, sigma=1.0)

    assert [p.shape for p in pyr] == [(17, 10), (9, 5), (5, 3), (3, 2)]


def test_upsample2_returns_target_shape():
    img = np.random.default_rng(0).normal(size=(7, 11)).astype(np.float64)
    up = upsample2(img, target_shape=(15, 22))
    assert up.shape == (15, 22)


def test_upsample_flow_constant_and_scaled():
    flow = np.zeros((6, 8, 2), dtype=np.float64)
    flow[..., 0] = 1.25
    flow[..., 1] = -0.75

    up = upsample_flow(flow, target_shape=(12, 16))

    assert up.shape == (12, 16, 2)
    np.testing.assert_allclose(up[..., 0], 2.5, atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(up[..., 1], -1.5, atol=1e-6, rtol=0.0)
