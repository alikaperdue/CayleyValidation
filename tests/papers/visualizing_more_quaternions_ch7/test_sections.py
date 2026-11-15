# SPDX-License-Identifier: Apache-2.0
import CayleyKernel as ck
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from tests.support.quaternion_spin import axial
from tests.support.rotation_geometry import (
    adjugate,
    closest_rotation,
    largest_column_unit,
    sandwich,
)

pytestmark = pytest.mark.cpu


def planar(q):
    return np.column_stack([ck.cpu_multiply(ck.cpu_multiply(q, q), e) for e in np.eye(2)])


@pytest.mark.parametrize("c,s,noise", [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (-0.6, -0.8, 0.3)])
def test_planar_covariance_adjugate_and_loss(c, s, noise):
    x = np.random.default_rng(7).normal(size=(2, 12))
    x -= x.mean(axis=1, keepdims=True)
    u = np.array([[c, -s], [s, c]]) @ x + noise * np.random.default_rng(71).normal(size=x.shape)
    u -= u.mean(axis=1, keepdims=True)
    e = x @ u.T
    c, s = np.trace(e), e[0, 1] - e[1, 0]
    lam = np.hypot(c, s)
    m = np.array([[c, s], [s, -c]])
    a = -adjugate(m - lam * np.eye(2))
    assert_allclose(a, m + lam * np.eye(2), atol=1e-12)
    if s == 0:
        assert np.count_nonzero(a) == 1
    rotation = planar(largest_column_unit(a))
    assert_allclose(rotation, np.array([[c, -s], [s, c]]) / lam, atol=1e-12)
    assert_allclose(rotation, closest_rotation(e.T), atol=1e-12)
    assert_allclose(np.sum((rotation @ x - u) ** 2), np.sum(x * x + u * u) - 2 * lam, atol=1e-12)


def test_flat_profile_degeneracy():
    e = np.diag([1, -1])
    assert_array_equal(adjugate(np.zeros((2, 2))), np.zeros((2, 2)))
    for q in ([1, 0], [0, 1], np.full(2, 1 / np.sqrt(2))):
        assert_allclose(np.trace(planar(q) @ e), 0, atol=1e-12)


def test_line_alignment_has_unobserved_twist():
    x, u = np.eye(3)[:2]
    rotation = axial(np.cross(x, u), np.pi / 2)
    for twist in (0, 0.8, np.pi):
        q = ck.cpu_multiply(axial(u, twist), rotation)
        assert_allclose(sandwich(q) @ x, u, atol=1e-12)
    assert np.linalg.norm(sandwich(q) - sandwich(rotation)) > 2
