# SPDX-License-Identifier: Apache-2.0
import CayleyKernel as ck
import numpy as np
import pytest
from numpy.testing import assert_allclose

from tests.support.rotation_geometry import (
    adjugate,
    closest_rotation,
    largest_column_unit,
    profile,
    quaternion_decoder,
    sandwich,
)

pytestmark = pytest.mark.cpu
BASIS = np.eye(4)


@pytest.fixture(scope="module")
def decoder():
    return quaternion_decoder()


@pytest.mark.parametrize("kind", ["exact", "noisy", "reflection"])
def test_two_quaternion_eigenproblems_and_svd(kind, decoder):
    x = np.random.default_rng(8).normal(size=(3, 14))
    x -= x.mean(axis=1, keepdims=True)
    q = np.array([1, -2, 3, 4]) / np.sqrt(30)
    u = sandwich(q) @ x
    if kind == "noisy":
        u += 0.1 * np.random.default_rng(81).normal(size=u.shape)
    elif kind == "reflection":
        u[0] *= -1
    u -= u.mean(axis=1, keepdims=True)
    e = x @ u.T
    m = profile(e, decoder)
    b = np.zeros((4, 4))
    for p, t in zip(x.T, u.T):
        delta = np.column_stack(
            [ck.cpu_multiply(v, np.r_[0, p]) - ck.cpu_multiply(np.r_[0, t], v) for v in BASIS]
        )
        b += delta.T @ delta
    constant = np.sum(x * x + u * u)
    assert_allclose(b, constant * BASIS - 2 * m, atol=1e-12)
    values, vectors = np.linalg.eigh(m)
    estimate = sandwich(vectors[:, -1])
    assert_allclose(estimate, closest_rotation(e.T), atol=1e-12)
    assert_allclose(np.linalg.eigvalsh(b)[0], np.sum((estimate @ x - u) ** 2), atol=1e-12)
    if kind == "exact":
        assert_allclose(estimate, sandwich(q), atol=1e-12)
    if kind == "reflection":
        assert np.linalg.eigvalsh(b)[0] > 1


@pytest.mark.parametrize(
    "covariance", [np.diag([4, 2, 1]), np.array([[2, 3, -1], [0, 4, 2], [1, 0, 1]])]
)
def test_quartic_coefficients_and_minor_eigenvector_formula(covariance, decoder):
    e = covariance
    gram = e @ e.T
    coefficients = [
        1,
        0,
        -2 * np.trace(gram),
        -8 * np.linalg.det(e),
        2 * np.trace(gram @ gram) - np.trace(gram) ** 2,
    ]
    m = profile(e, decoder)
    values, vectors = np.linalg.eigh(m)
    assert_allclose(np.poly(values), coefficients, atol=1e-10)
    assert_allclose(np.sort(np.roots(coefficients)), values, atol=1e-10)
    top = values[-1]
    squared = [
        np.prod(top - np.linalg.eigvalsh(np.delete(np.delete(m, i, 0), i, 1)))
        / np.prod(top - values[:-1])
        for i in range(4)
    ]
    assert_allclose(squared, vectors[:, -1] ** 2, atol=1e-12)
    assert_allclose(
        sandwich(largest_column_unit(adjugate(m - top * BASIS))),
        sandwich(vectors[:, -1]),
        atol=1e-12,
    )
    rotated = e @ sandwich(np.full(4, 0.5)).T
    assert_allclose(np.linalg.eigvalsh(profile(rotated, decoder)), values, atol=1e-12)


@pytest.mark.parametrize("mirror", [-1, 0, 1])
def test_signed_singular_values_give_all_four_profile_roots(mirror, decoder):
    left = sandwich(np.full(4, 0.5))
    right = sandwich(np.array([1, 2, -1, 2]) / np.sqrt(10))
    e = left @ np.diag([4, 2, mirror]) @ right.T
    a, b, c = np.linalg.svd(e, compute_uv=False)
    c *= np.sign(np.linalg.det(e))
    expected = sorted([a + b + c, a - b - c, -a + b - c, -a - b + c])
    assert_allclose(np.linalg.eigvalsh(profile(e, decoder)), expected, atol=1e-12)
