# SPDX-License-Identifier: Apache-2.0
import CayleyKernel as ck
import numpy as np
import pytest
from numpy.testing import assert_allclose

from tests.support.quaternion_spin import axial

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("dimension", [2, 4, 8, 16, 32])
def test_drop_coordinate_hemisphere_metric(dimension):
    # A two-term slice gives any meridian in its radial/tangential chart.
    b = np.eye(dimension)
    for r in (0.0, 0.4, 0.98):
        theta = np.arcsin(r)
        q = np.cos(theta) * b[0] + np.sin(theta) * b[-1]
        tangent = ck.cpu_multiply(b[-1], q)
        assert_allclose(q @ q, 1)
        assert_allclose(q @ tangent, 0, atol=1e-12)
        assert_allclose(tangent[-1], np.sqrt(1 - r * r))
        h = 1e-6
        finite_difference = (np.arcsin(r + h) - np.arcsin(r - h)) / (2 * h)
        assert_allclose(finite_difference, 1 / tangent[-1], rtol=1e-8)


def test_opposite_charts_share_equator_and_lose_hemisphere_sign():
    axis = np.array([2, -1, 2]) / 3
    equator = np.r_[0, axis]
    for scalar in [1, -1]:
        assert_allclose(np.r_[scalar * np.sqrt(max(0, 1 - axis @ axis)), axis], equator, atol=2e-8)
    angle = 1.2
    q, other = axial(axis, angle), axial(axis, 2 * np.pi - angle)
    assert_allclose(q[1:], other[1:])
    assert_allclose(q[0], -other[0])
    assert abs(ck.cpu_multiply(q, ck.conjugate(other))[0]) < 0.9
    # The omitted-coordinate map is locally one-to-one only inside a hemisphere.
    r = 0.7
    R = np.diag([r, 0.2])
    north = np.vstack([np.sqrt(1 - np.sum(R**2, axis=0)), R])
    south = np.diag([-1, 1, 1]) @ north
    assert_allclose(north[1:], south[1:])


def test_overlapping_charts_switch_omitted_coordinate_across_equator():
    # The scalar-omitting northern chart overlaps the chart with x>0.
    for t in [-0.2, 0, 0.2]:
        q = ck.cpu_multiply([np.cos(t), np.sin(t), 0, 0], [0, 1, 0, 0])
        visible = q[[0, 2, 3]]
        recovered = np.r_[visible[0], np.sqrt(1 - visible @ visible), visible[1:]]
        assert_allclose(recovered, q, atol=1e-12)
    q_north = axial(np.eye(3)[0], np.pi - 0.4)
    visible_in_north = q_north[1:]
    scalar = np.sqrt(1 - visible_in_north @ visible_in_north)
    assert_allclose([scalar, *visible_in_north], q_north, atol=1e-12)
