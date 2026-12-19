# SPDX-License-Identifier: Apache-2.0
"""Chapter 1 quaternion checks and independent geometric references."""

from itertools import product

import CayleyKernel as ck
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

pytestmark = pytest.mark.cpu
TOL = 1e-12
Q = np.eye(4)
ONE, UNIT_I, _, UNIT_K = Q
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
MATRIX_BASIS = np.concatenate([np.eye(2)[None], -1j * PAULI])


def pure(vector):
    return np.r_[0, vector]


def rotate(q, vector):
    return ck.cpu_multiply(ck.cpu_multiply(q, pure(vector)), ck.conjugate(q))


def rotation_matrix(q):
    columns = np.column_stack([rotate(q, axis) for axis in np.eye(3)])
    assert_allclose(columns[0], 0, atol=TOL, rtol=0)
    return columns[1:]


def axis_angle(axis, angle):
    return np.r_[np.cos(angle / 2), np.sin(angle / 2) * axis]


def test_hamilton_table_and_associativity():
    # Signed one-based basis labels in scalar, i, j, k order.
    table = [[1, 2, 3, 4], [2, -1, 4, -3], [3, -4, -1, 2], [4, 3, -2, -1]]
    for row, col in product(range(4), repeat=2):
        expected = table[row][col]
        sign = 1 if expected > 0 else -1
        assert ck.basis(row + 1, col + 1) == expected
        assert ck.twist(row, col) == sign
        assert_array_equal(ck.cpu_multiply(Q[row], Q[col]), sign * Q[abs(expected) - 1])
    for a, b, c in product(range(1, 5), repeat=3):
        assert ck.basis(ck.basis(a, b), c) == ck.basis(a, ck.basis(b, c))
    assert ck.basis(ck.basis(2, 3), 4) == -1


@pytest.mark.parametrize("axis_index", [1, 2, 3])
def test_three_complex_subalgebras(axis_index):
    a, b = 2 - 3j, -5 + 7j
    unit = Q[axis_index]
    expected = a * b
    assert_array_equal(
        ck.cpu_multiply(a.real * ONE + a.imag * unit, b.real * ONE + b.imag * unit),
        expected.real * ONE + expected.imag * unit,
    )


@pytest.mark.parametrize("angle", [0, 1e-9, np.pi / 2, np.pi, 2 * np.pi, -0.8])
def test_conjugation_matches_rodrigues(angle):
    axis = np.array([1, -2, 3]) / np.sqrt(14)
    q = axis_angle(axis, angle)
    matrix = rotation_matrix(q)
    expected = np.column_stack(
        [
            v * np.cos(angle)
            + np.cross(axis, v) * np.sin(angle)
            + axis * (axis @ v) * (1 - np.cos(angle))
            for v in np.eye(3)
        ]
    )
    assert_allclose(matrix, expected, atol=TOL, rtol=0)
    assert_allclose(matrix.T @ matrix, np.eye(3), atol=TOL, rtol=0)
    assert_allclose(np.linalg.det(matrix), 1, atol=TOL, rtol=0)
    assert_array_equal(rotation_matrix(-q), matrix)


def test_half_turn_fixes_axis_and_negates_perpendicular_plane():
    axis = np.array([1, 1, 1]) / np.sqrt(3)
    rotation = rotation_matrix(pure(axis))
    assert_allclose(rotation, 2 * np.outer(axis, axis) - np.eye(3), atol=TOL, rtol=0)
    assert_allclose(rotation @ axis, axis, atol=TOL, rtol=0)
    perpendicular = np.array([1, -1, 0])
    assert_allclose(rotation @ perpendicular, -perpendicular, atol=TOL, rtol=0)


def test_unit_quaternion_group_and_rotation_homomorphism():
    x = np.array([2, -1, 3, 1]) / np.sqrt(15)
    y = np.array([-1, 4, 1, 2]) / np.sqrt(22)
    xy = ck.cpu_multiply(x, y)
    assert_allclose(xy @ xy, 1, atol=TOL, rtol=0)
    assert_array_equal(ck.cpu_multiply(x, ONE), x)
    assert_allclose(ck.cpu_multiply(x, ck.conjugate(x)), ONE, atol=TOL, rtol=0)
    assert_allclose(rotation_matrix(xy), rotation_matrix(x) @ rotation_matrix(y), atol=TOL, rtol=0)
    # Both central unit quaternions act as the identity.
    assert_array_equal(rotation_matrix(ONE), np.eye(3))
    assert_array_equal(rotation_matrix(-ONE), np.eye(3))


def test_pauli_matrix_representation():
    for a, b in product(range(4), repeat=2):
        assert_array_equal(
            ck.cpu_multiply(Q[a], Q[b]) @ MATRIX_BASIS.reshape(4, 4),
            (MATRIX_BASIS[a] @ MATRIX_BASIS[b]).ravel(),
        )
    q = np.array([1, 2, -3, 4]) / np.sqrt(30)
    matrix = np.einsum("i,ijk->jk", q, MATRIX_BASIS)
    assert_allclose(matrix.conj().T @ matrix, np.eye(2), atol=TOL, rtol=0)
    assert_allclose(np.linalg.det(matrix), 1, atol=TOL, rtol=0)


def dual_pose(rotation, translation):
    return rotation, 0.5 * ck.cpu_multiply(pure(translation), rotation)


def dual_product(left, right):
    r, d = left
    s, e = right
    m = ck.cpu_multiply
    return m(r, s), m(r, e) + m(d, s)


def transform_point(pose, point):
    r, d = pose
    translation = 2 * ck.cpu_multiply(d, ck.conjugate(r))
    result = rotate(r, point) + translation
    assert_allclose(result[0], 0, atol=TOL, rtol=0)
    return result[1:]


def test_dual_quaternion_rigid_motion():
    turn = dual_pose(axis_angle(UNIT_K[1:], np.pi / 2), [0, 0, 0])
    shift = dual_pose(ONE, [1, 2, 3])
    forward = dual_product(shift, turn)
    reverse = dual_product(turn, shift)
    assert_allclose(transform_point(forward, [0, 0, 0]), [1, 2, 3], atol=TOL, rtol=0)
    assert_allclose(transform_point(forward, [1, 1, 1]), [0, 3, 4], atol=TOL, rtol=0)
    assert_allclose(transform_point(reverse, [1, 1, 1]), [-3, 2, 4], atol=TOL, rtol=0)
    r, d = dual_pose(turn[0], [0, 0, 3])
    assert_allclose(r @ d, 0, atol=TOL, rtol=0)
    assert_allclose(d[0], -1.5 / np.sqrt(2), atol=TOL, rtol=0)


def complex_product(a, b):
    """Extend the real CPU product by complex bilinearity."""
    m = ck.cpu_multiply
    return m(a.real, b.real) - m(a.imag, b.imag) + 1j * (m(a.real, b.imag) + m(a.imag, b.real))


@pytest.mark.parametrize("rapidity", [-0.7, 0.0, 1.2])
def test_complexified_quaternion_boost(rapidity):
    # M(q) = exp(rapidity * sigma_x / 2); M(p) = t I + x sigma_x + ...
    q = np.cosh(rapidity / 2) * ONE + 1j * np.sinh(rapidity / 2) * UNIT_I
    q_dagger = ck.conjugate(q.conj())
    t, x, y, z = 2.0, -0.5, 0.75, 1.25
    p = np.array([t, 1j * x, 1j * y, 1j * z])
    result = complex_product(complex_product(q, p), q_dagger)
    c, s = np.cosh(rapidity), np.sinh(rapidity)
    expected = np.array([c * t + s * x, 1j * (s * t + c * x), 1j * y, 1j * z])
    assert_allclose(result, expected, atol=TOL, rtol=0)
    matrix = np.einsum("i,ijk->jk", result, MATRIX_BASIS)
    assert_allclose(matrix.conj().T, matrix, atol=TOL, rtol=0)
    assert_allclose(np.linalg.det(matrix), t * t - x * x - y * y - z * z, atol=TOL, rtol=0)
