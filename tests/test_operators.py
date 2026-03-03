import numpy as np

from tvl1_flow.operators import div, grad


def test_grad_shape_and_convention():
    f = np.array([[1.0, 2.0], [4.0, 7.0]])
    g = grad(f)

    assert g.shape == (2, 2, 2)
    # dy
    np.testing.assert_allclose(g[..., 0], np.array([[3.0, 5.0], [0.0, 0.0]]))
    # dx
    np.testing.assert_allclose(g[..., 1], np.array([[1.0, 0.0], [3.0, 0.0]]))


def test_grad_div_discrete_adjoint():
    rng = np.random.default_rng(0)
    h, w = 37, 29
    f = rng.normal(size=(h, w))
    p = rng.normal(size=(h, w, 2))

    lhs = np.vdot(grad(f), p)
    rhs = -np.vdot(f, div(p))

    np.testing.assert_allclose(lhs, rhs, rtol=1e-12, atol=1e-12)
