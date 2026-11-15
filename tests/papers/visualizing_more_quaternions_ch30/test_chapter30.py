# SPDX-License-Identifier: Apache-2.0
import CayleyKernel as ck
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from tests.support.oracles import doubling_sign_at_level, recursive_product
from tests.support.rotation_geometry import sandwich

pytestmark = pytest.mark.cpu


def test_hamilton_component_matrix_and_dot_forms():
    p, q = np.array([[2, -3, 1, 5], [-1, 4, -2, 3]])
    w, x, y, z = p
    matrix = [[w, -x, -y, -z], [x, w, -z, y], [y, z, w, -x], [z, -y, x, w]]
    vector = p[0] * q[1:] + q[0] * p[1:] + np.cross(p[1:], q[1:])
    result = ck.cpu_multiply(p, q)
    assert_array_equal(result, np.r_[p[0] * q[0] - p[1:] @ q[1:], vector])
    assert_array_equal(result, np.asarray(matrix) @ q)
    assert ck.cpu_multiply(p, ck.conjugate(q))[0] == p @ q


@pytest.mark.parametrize("dimension", [4, 8, 16, 32, 64, 128])
def test_conjugate_norm_persists_in_dense_products(dimension):
    rng = np.random.default_rng(30)
    p, q = rng.integers(-4, 5, size=(2, dimension))
    m = ck.cpu_multiply
    assert_array_equal(m(p, q), recursive_product(p, q, xp=np, calc_dtype=np.int64))
    assert_array_equal(m(q, ck.conjugate(q)), np.r_[q @ q, np.zeros(dimension - 1)])
    assert_array_equal(ck.conjugate(m(p, q)), m(ck.conjugate(q), ck.conjugate(p)))


@pytest.mark.parametrize("level", [64, 129, 257])
def test_sparse_basis_agrees_with_independent_doubling(level):
    pairs = [
        (0, (1 << level) - 1),
        (1 << (level - 1), 3),
        ((1 << level) - 1, (1 << level) - 5),
        (1 << (level - 1), 1 << (level - 1)),
    ]
    for i, j in pairs:
        sign = doubling_sign_at_level(i, j, level)
        assert ck.twist(i, j) == sign
        assert ck.basis(-(i + 1), j + 1) == -sign * ((i ^ j) + 1)


def test_nonunit_quaternion_sandwich_scales_quadratically():
    w, x, y, z = q = np.array([2, -3, 1, 5])
    expected = np.array(
        [
            [w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z],
        ]
    )
    assert_array_equal(sandwich(q), expected)
    assert_array_equal(expected.T @ expected, (q @ q) ** 2 * np.eye(3))
    unit_rotation = sandwich(q / np.linalg.norm(q))
    assert_allclose(np.linalg.det(unit_rotation), 1)
