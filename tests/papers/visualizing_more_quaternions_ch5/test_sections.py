# SPDX-License-Identifier: Apache-2.0
import CayleyKernel as ck
import numpy as np
import pytest
from numpy.testing import assert_allclose

from tests.support.quaternion_spin import axial
from tests.support.rotation_geometry import sandwich

pytestmark = pytest.mark.cpu


def rolling(direction, angle):
    n = np.r_[direction, 0]
    w = np.eye(len(n))[-1]
    return (
        np.eye(len(n))
        + (np.cos(angle) - 1) * (np.outer(n, n) + np.outer(w, w))
        + np.sin(angle) * (np.outer(n, w) - np.outer(w, n))
    )


@pytest.mark.parametrize("drag", [[3, -2], [1, 0], [0, 0]])
def test_three_dimensional_drag(drag):
    radius = 3
    length = np.linalg.norm(drag)
    if length == 0:
        assert_allclose(sandwich(np.eye(4)[0]), np.eye(3))
        return
    direction = np.array(drag) / length
    axis = np.r_[-direction[1], direction[0], 0]
    angle = np.arctan2(length, radius)
    assert_allclose(sandwich(axial(axis, angle)), rolling(direction, angle), atol=1e-12)


def test_four_dimensional_drag_from_pair_action():
    n = np.array([2, 2, -1]) / 3
    q = axial(n, np.arctan2(7, 3))
    basis = np.eye(4)[[1, 2, 3, 0]]
    columns = np.column_stack([ck.cpu_multiply(ck.cpu_multiply(q, v), q) for v in basis])
    assert_allclose(basis @ columns, rolling(n, np.arctan2(7, 3)), atol=1e-12)


@pytest.mark.parametrize("dimension", [3, 4, 8, 16])
def test_controller_loop_has_second_order_tangent_rotation(dimension):
    direction = np.eye(dimension - 1)
    identity = np.eye(dimension)
    generator = np.zeros_like(identity)
    generator[0, 1], generator[1, 0] = -1, 1
    errors = []
    for h in [0.02, 0.01, 0.005]:
        a, b = rolling(direction[0], h), rolling(direction[1], h)
        loop = a @ b @ a.T @ b.T
        assert_allclose(loop.T @ loop, identity, atol=1e-12)
        errors.append(np.linalg.norm(loop - identity - h * h * generator))
    assert_allclose(np.array(errors[:-1]) / errors[1:], 8, rtol=0.01)
