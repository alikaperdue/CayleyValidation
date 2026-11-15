# SPDX-License-Identifier: Apache-2.0
import CayleyKernel as ck
import numpy as np
import pytest
from numpy.testing import assert_allclose

from tests.support.rotation_geometry import adjugate, sandwich

pytestmark = pytest.mark.cpu


def area(a, b, c):
    return 2 * np.arctan2(abs(np.linalg.det([a, b, c])), 1 + a @ b + b @ c + c @ a)


def test_spherical_area_partition_does_not_reconstruct_unit_point():
    a, b, c = sandwich(np.full(4, 0.5)).T
    point = (a + b + c) / np.sqrt(3)
    total = area(a, b, c)
    assert_allclose(total, np.pi / 2)
    weights = np.array([area(point, b, c), area(a, point, c), area(a, b, point)]) / total
    assert_allclose(weights, np.ones(3) / 3)
    assert_allclose(np.linalg.norm(weights @ [a, b, c]), 1 / np.sqrt(3))


@pytest.mark.parametrize("dimension", [3, 4, 8, 16])
def test_dual_coordinates_reconstruct_without_affine_normalization(dimension):
    basis = np.eye(dimension)
    vertices = (basis + 0.2 * np.roll(basis, 1, axis=0)) / np.sqrt(1.04)
    if dimension == 4:
        vertices = np.column_stack([ck.cpu_multiply(np.full(4, 0.5), v) for v in vertices.T])
    point = vertices @ np.arange(1, dimension + 1)
    point /= np.linalg.norm(point)
    cofactors = adjugate(vertices)
    assert_allclose(cofactors @ vertices, np.linalg.det(vertices) * basis, atol=1e-12)
    weights = cofactors @ point / np.linalg.det(vertices)
    assert_allclose(weights, np.linalg.solve(vertices, point), atol=1e-12)
    assert_allclose(vertices @ weights, point, atol=1e-12)
    assert weights.sum() > 1.1


def test_slerp_coefficients_are_determinant_ratios():
    angle = 1.2
    p, q = np.array([1, 0]), np.array([np.cos(angle), np.sin(angle)])
    for t in (0, 0.25, 0.7, 1):
        point = ck.cpu_multiply(p, [np.cos(t * angle), np.sin(t * angle)])
        weights = np.array([np.linalg.det([point, q]), np.linalg.det([p, point])]) / np.sin(angle)
        assert_allclose(weights, np.sin([angle * (1 - t), angle * t]) / np.sin(angle), atol=1e-12)
