# SPDX-License-Identifier: Apache-2.0
import CayleyKernel as ck
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from tests.support.quaternion_spin import axial, spin
from tests.support.rotation_geometry import sandwich

pytestmark = pytest.mark.cpu


def test_pair_of_complex_numbers_and_pauli_representations():
    p, q = np.array([[2, -1, 3, 5], [-3, 4, 2, -1]])
    a, b = p[::2] + 1j * p[1::2]
    c, d = q[::2] + 1j * q[1::2]
    first, second = a * c - b * d.conjugate(), a * d + b * c.conjugate()
    result = ck.cpu_multiply(p, q)
    assert_array_equal(result, [first.real, first.imag, second.real, second.imag])
    assert_array_equal(spin(result), spin(p) @ spin(q))
    assert_allclose(np.linalg.det(spin(q)), q @ q)


@pytest.mark.parametrize("angle", [0, 0.8, np.pi, 2.7])
def test_double_reflection_matches_hamilton_rotor(angle):
    a = np.array([1, 0, 0])
    b = np.array([np.cos(angle / 2), np.sin(angle / 2), 0])
    q = np.r_[a @ b, np.cross(a, b)]
    identity = np.eye(3)
    assert_allclose(
        sandwich(q), (identity - 2 * np.outer(b, b)) @ (identity - 2 * np.outer(a, a)), atol=1e-12
    )


@pytest.mark.parametrize("axis", [np.array([1, 2, 2]) / 3, np.eye(3)[2]])
def test_mobius_fixed_axis_in_homogeneous_coordinates(axis):
    q = axial(axis, 1.2)
    matrix = spin(q).conj()
    for n in (axis, -axis):
        pair = np.array([n[0] + 1j * n[1], 1 - n[2]]) if n[2] < 1 else np.array([1, 0])
        assert_allclose(np.linalg.det(np.column_stack([pair, matrix @ pair])), 0, atol=1e-12)
        assert_allclose(sandwich(q) @ n, n, atol=1e-12)
    pair = np.array([1 - 1j, 2])
    assert abs(np.linalg.det(np.column_stack([pair, matrix @ pair]))) > 0.1


def test_quaternion_copy_embeds_in_octonions_but_associativity_is_lost():
    u = np.eye(8)
    p, q = np.array([1, -2, 3, 4]), np.array([3, 3, -1, 1])
    m = ck.cpu_multiply
    assert_array_equal(m(np.r_[p, np.zeros(4)], np.r_[q, np.zeros(4)]), np.r_[m(p, q), np.zeros(4)])
    assert_array_equal(m(m(u[1], u[2]), u[5]), -u[6])
    assert_array_equal(m(u[1], m(u[2], u[5])), u[6])
