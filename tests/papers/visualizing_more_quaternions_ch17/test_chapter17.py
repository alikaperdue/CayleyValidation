# SPDX-License-Identifier: Apache-2.0
import CayleyKernel as ck
import numpy as np
import pytest
from numpy.testing import assert_allclose

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("dimension", [1, 2, 3, 4, 8])
def test_signed_simplex_volume_ratios(dimension):
    rng = np.random.default_rng(17)
    origin = rng.normal(size=dimension)
    vertices = np.column_stack([origin, origin[:, None] + np.diag(np.arange(1, dimension + 1))])
    homogeneous = np.vstack([vertices, np.ones(dimension + 1)])
    for weights in (
        np.ones(dimension + 1) / (dimension + 1),
        np.r_[-1, 2, np.zeros(dimension - 1)],
    ):
        point = homogeneous @ weights
        ratios = []
        for i in range(dimension + 1):
            sub = homogeneous.copy()
            sub[:, i] = point
            ratios.append(np.linalg.det(sub) / np.linalg.det(homogeneous))
        assert_allclose(ratios, weights, atol=1e-12)
        assert_allclose(homogeneous @ ratios, point, atol=1e-12)


@pytest.mark.parametrize("dimension", [4, 8, 16, 32])
def test_euclidean_centroid_equivariance_under_left_product(dimension):
    rng = np.random.default_rng(171)
    cloud = rng.integers(-4, 5, size=(7, dimension)).astype(float)
    center = cloud.mean(axis=0)
    shift = np.arange(dimension) / 4
    assert_allclose(
        np.sum((cloud - center - shift) ** 2),
        np.sum((cloud - center) ** 2) + len(cloud) * (shift @ shift),
    )
    multiplier = np.eye(dimension)[3] + np.eye(dimension)[-2]
    mapped = np.array([ck.cpu_multiply(multiplier, point) for point in cloud])
    assert_allclose(mapped.mean(axis=0), ck.cpu_multiply(multiplier, center), atol=1e-12)
