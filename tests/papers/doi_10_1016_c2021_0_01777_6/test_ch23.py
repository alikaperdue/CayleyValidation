# SPDX-License-Identifier: Apache-2.0
from functools import reduce

import numpy as np
import pytest
from numpy.testing import assert_allclose

from tests.support.quaternion_spin import boost_spin, complex_product, lorentz

pytestmark = pytest.mark.cpu
X, Y, _ = np.eye(3)
METRIC = np.diag([1, -1, -1])


@pytest.mark.parametrize("rapidity", [-1.1, 0, 0.73, 2.0])
def test_planar_boost_and_light_aberration(rapidity):
    axis = np.array([0.6, 0.8, 0])
    b = lorentz(boost_spin(axis, rapidity))
    h0, hx, hy = np.r_[np.cosh(rapidity / 2), axis[:2] * np.sinh(rapidity / 2)]
    formula = [
        [h0 * h0 + hx * hx + hy * hy, 2 * h0 * hx, 2 * h0 * hy],
        [2 * h0 * hx, h0 * h0 + hx * hx - hy * hy, 2 * hx * hy],
        [2 * h0 * hy, 2 * hx * hy, h0 * h0 + hy * hy - hx * hx],
    ]
    assert_allclose(b[:3, :3], formula, atol=1e-12)
    assert_allclose(b[:3, :3].T @ METRIC @ b[:3, :3], METRIC, atol=1e-12)
    assert_allclose(b[3], [0, 0, 0, 1], atol=1e-12)
    alpha = 1.3
    ray = np.array([1, np.cos(alpha), np.sin(alpha), 0])
    seen = lorentz(boost_spin(X, rapidity)) @ ray
    beta = np.tanh(rapidity)
    assert_allclose(seen[1] / seen[0], (np.cos(alpha) + beta) / (1 + beta * np.cos(alpha)))
    assert_allclose(np.linalg.norm(seen[1:]) / abs(seen[0]), 1)


def test_noncommuting_boost_loop_and_residual_orders():
    generator = np.zeros((4, 4))
    generator[1, 2], generator[2, 1] = 1, -1
    errors = []
    for step in [0.04, 0.02, 0.01]:
        lifts = [boost_spin(axis, sign * step) for axis, sign in [(X, -1), (Y, -1), (X, 1), (Y, 1)]]
        result = lorentz(reduce(complex_product, lifts))
        assert_allclose(result, reduce(np.matmul, map(lorentz, lifts)), atol=1e-12)
        errors.append(np.linalg.norm(result - np.eye(4) - step**2 * generator))
        assert abs(result[0, 1]) > step**3 / 3
    assert_allclose(np.array(errors[:-1]) / errors[1:], [8, 8], rtol=0.01)
