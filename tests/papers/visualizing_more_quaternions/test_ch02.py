# SPDX-License-Identifier: Apache-2.0
import CayleyKernel as ck
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from tests.support.quaternion_spin import axial
from tests.support.rotation_geometry import sandwich

pytestmark = pytest.mark.cpu
MUL = ck.cpu_multiply


@pytest.mark.parametrize("dimension", [4, 8, 16, 32, 64])
def test_adjoint_identities_and_conjugation(dimension):
    q, p, r = np.random.default_rng(2).integers(-4, 5, size=(3, dimension))
    assert r @ MUL(q, p) == q @ MUL(r, ck.conjugate(p)) == p @ MUL(ck.conjugate(q), r)
    assert_array_equal(ck.conjugate(MUL(q, p)), MUL(ck.conjugate(p), ck.conjugate(q)))
    assert_array_equal(MUL(q, ck.conjugate(q)), np.r_[q @ q, np.zeros(dimension - 1)])


def test_left_and_right_matrices():
    q, p = np.array([[2, -4, 7, 3], [-3, 5, 6, -2]])
    s, x, y, z = q
    left = np.array([[s, -x, -y, -z], [x, s, -z, y], [y, z, s, -x], [z, -y, x, s]])
    right = left.copy()
    right[1:, 1:] = left[1:, 1:].T
    assert_array_equal(left @ p, MUL(q, p))
    assert_array_equal(right @ p, MUL(p, q))
    assert_array_equal(left.T @ left, (q @ q) * np.eye(4))
    assert_array_equal(left @ right, right @ left)


@pytest.mark.parametrize("angle", [0, 0.76, np.pi])
def test_axis_transport_and_scalar_preservation(angle):
    z, y = np.eye(3)[2], np.eye(3)[1]
    tilt = axial(y, 0.8)
    n = sandwich(tilt) @ z
    q = MUL(MUL(tilt, axial(z, angle)), ck.conjugate(tilt))
    assert_allclose(q, axial(n, angle), atol=1e-12)
    assert_allclose(sandwich(q) @ n, n, atol=1e-12)
    assert_allclose(
        MUL(MUL(q, [2, 1, -3, 2]), ck.conjugate(q)), np.r_[2, sandwich(q) @ [1, -3, 2]], atol=1e-12
    )


@pytest.mark.parametrize("phi", [1e-9, 0.7, 2.2])
def test_signed_slerp_matches_quaternion_power(phi):
    q = np.full(4, 0.5)
    n = np.array([2, 1, -2]) / 3
    p = MUL(q, axial(n, 2 * phi))
    for t in [0, 0.33, 1, 2 * np.pi / phi]:
        sine_blend = (np.sin((1 - t) * phi) * q + np.sin(t * phi) * p) / np.sin(phi)
        # For tiny angles and a very long extrapolation, the sine blend
        # subtracts large nearly equal coefficients.
        tolerance = 3e-7 if phi < 1e-8 and t > 1 else 1e-12
        assert_allclose(sine_blend, MUL(q, axial(n, 2 * t * phi)), atol=tolerance, rtol=0)
