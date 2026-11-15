# SPDX-License-Identifier: Apache-2.0
import CayleyKernel as ck
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from tests.support.rotation_geometry import closest_rotation, profile, quaternion_decoder, sandwich

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("alpha", [0, 0.3, np.pi / 2, np.pi])
def test_distance_and_frobenius_identities(alpha):
    p = np.full(4, 0.5)
    q = ck.cpu_multiply([np.cos(alpha), np.sin(alpha), 0, 0], p)
    relative = ck.cpu_multiply(q, ck.conjugate(p))
    assert_allclose(relative[0], q @ p, atol=1e-12)
    assert_allclose(np.linalg.norm(q - p) ** 2, 2 - 2 * relative[0], atol=1e-12)
    assert_allclose(np.linalg.norm(q - p * (p @ q)) ** 2, 1 - relative[0] ** 2, atol=1e-12)
    assert_allclose(
        np.linalg.norm(sandwich(q) - sandwich(p)) ** 2, 8 * (1 - relative[0] ** 2), atol=1e-12
    )


def test_weighted_frobenius_mean_and_antipodes():
    samples = np.array([[1, 2, 1, 0], [2, -1, 0, 1], [3, 1, 2, -1]], dtype=float)
    samples /= np.linalg.norm(samples, axis=1, keepdims=True)
    weights = np.array([2, 3, 4])
    f = samples.T @ (weights[:, None] * samples)
    average = sum(w * sandwich(q) for w, q in zip(weights, samples))
    assert_allclose(profile(average.T, quaternion_decoder()), 4 * f - weights.sum() * np.eye(4))
    mean = np.linalg.eigh(f)[1][:, -1]
    assert_allclose(sandwich(mean), closest_rotation(average), atol=1e-12)
    flipped = samples * [[-1], [1], [-1]]
    assert_array_equal(f, flipped.T @ (weights[:, None] * flipped))


def test_geodesic_mean_differs_from_frobenius_mean_and_ties():
    angles = np.array([0, 0, 1.8])
    samples = np.column_stack([np.cos(angles / 2), np.zeros((3, 2)), np.sin(angles / 2)])
    mean = np.linalg.eigh(samples.T @ samples)[1][:, -1]
    frobenius = np.arctan2(sandwich(mean)[1, 0], sandwich(mean)[0, 0])
    assert_allclose(frobenius, np.angle(np.exp(1j * angles).sum()))
    assert np.sum((angles - angles.mean()) ** 2) < np.sum((angles - frobenius) ** 2)
    tied = np.eye(4)[:2]
    assert_array_equal(np.linalg.eigvalsh(tied.T @ tied), [0, 0, 1, 1])


@pytest.mark.parametrize("dimension", [8, 16, 32, 64])
def test_projection_loss_identity_survives_beyond_quaternions(dimension):
    identity = np.eye(dimension)
    q = (identity[1] + identity[2]) / np.sqrt(2)
    p = (identity[1] + identity[-1]) / np.sqrt(2)
    scalar = ck.cpu_multiply(q, ck.conjugate(p))[0]
    assert_allclose(scalar, 0.5)
    assert_allclose(np.linalg.norm(p - scalar * q) ** 2, 1 - scalar**2)
