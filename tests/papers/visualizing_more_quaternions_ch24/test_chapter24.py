# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest
from numpy.testing import assert_allclose

from tests.support.quaternion_spin import (
    HERM,
    PAULI,
    axial,
    boost_spin,
    complex_product,
    lorentz,
    spin,
)
from tests.support.rotation_geometry import sandwich

pytestmark = pytest.mark.cpu
ETA = np.diag([1, -1, -1, -1])


@pytest.mark.parametrize("rapidity", [-1.3, 0, 0.81])
def test_generic_boost_and_rotation_spin_matrix_congruence(rapidity):
    axis = np.array([1, 2, -2]) / 3
    q = axial(np.array([3, 0, 4]) / 5, 0.8)
    h = boost_spin(axis, rapidity)
    expected = np.eye(4)
    c, s = np.cosh(rapidity), np.sinh(rapidity)
    expected[0, 0] = c
    expected[0, 1:] = expected[1:, 0] = s * axis
    expected[1:, 1:] += (c - 1) * np.outer(axis, axis)
    assert_allclose(lorentz(h), expected, atol=1e-12)
    rotation = np.eye(4)
    rotation[1:, 1:] = sandwich(q)
    mixed = complex_product(h, q.astype(complex))
    a = spin(mixed)
    assert_allclose(a, spin(h) @ spin(q), atol=1e-12)
    assert_allclose(np.linalg.det(a), 1)
    matrix = lorentz(mixed)
    assert_allclose(matrix, expected @ rotation, atol=1e-12)
    assert_allclose(matrix, lorentz(-mixed), atol=1e-12)
    assert_allclose(matrix.T @ ETA @ matrix, ETA, atol=1e-12)
    for column, hermitian in zip(matrix.T, HERM):
        assert_allclose(
            a @ hermitian @ a.conj().T, np.einsum("i,ijk->jk", column, HERM), atol=1e-12
        )


def test_pauli_clifford_and_minkowski_determinant():
    for i, left in enumerate(PAULI):
        for j, right in enumerate(PAULI):
            assert_allclose(left @ right + right @ left, 2 * (i == j) * np.eye(2), atol=0)
    for point in ([2, 1, 0, 0], [1, 0, 0, 1], [1, 3, 1, 2]):
        point = np.array(point)
        assert_allclose(
            np.linalg.det(np.einsum("i,ijk->jk", point, HERM)), point @ ETA @ point, atol=1e-12
        )
