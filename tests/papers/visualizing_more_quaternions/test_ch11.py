# SPDX-License-Identifier: Apache-2.0
import CayleyKernel as ck
import numpy as np
import pytest
from numpy.testing import assert_allclose

from tests.support.quaternion_spin import axial
from tests.support.rotation_geometry import closest_rotation, profile, quaternion_decoder, sandwich

pytestmark = pytest.mark.cpu


@pytest.fixture(scope="module")
def profiles():
    point = axial(np.eye(3)[0], 0.8)
    frame = axial(np.eye(3)[2], 1.8)
    # Anisotropic point covariance and exact frame correspondences.
    e = np.diag([9, 2, 1]) @ sandwich(point).T
    s = 3 * sandwich(frame).T
    d = quaternion_decoder()
    x, f = profile(e, d), profile(s, d)
    lx, lf = np.linalg.eigvalsh(x)[-1], np.linalg.eigvalsh(f)[-1]
    return e / lx, s / lf, x / lx, f / lf, point, frame


@pytest.mark.parametrize("sigma", [0, 0.8, 1, 1.15])
def test_composite_profile_endpoint_bound_and_matrix_reference(profiles, sigma):
    e, s, x, f, point, frame = profiles
    for t in [0, 0.25, 0.5, 0.72, 1]:
        covariance = (1 - t) * e + t * sigma * s
        values, vectors = np.linalg.eigh((1 - t) * x + t * sigma * f)
        top = values[-1]
        assert top <= (1 - t) + t * sigma + 1e-12
        if sigma > 0 and 0 < t < 1:
            assert top < (1 - t) + t * sigma - 1e-3
        if sigma == 0 and t == 1:
            assert_allclose(values, 0, atol=0)
            continue
        rotation = sandwich(vectors[:, -1])
        assert_allclose(rotation, closest_rotation(covariance.T), atol=1e-12)
        if t == 0:
            assert_allclose(rotation, sandwich(point), atol=1e-12)
        if t == 1:
            assert_allclose(rotation, sandwich(frame), atol=1e-12)


def test_slerp_is_approximation_and_has_an_off_plane_witness(profiles):
    _, _, x, f, p, q = profiles
    t = 0.38
    rel = ck.cpu_multiply(ck.conjugate(p), q)
    angle = np.arctan2(np.linalg.norm(rel[1:]), rel[0])
    blend = (np.sin((1 - t) * angle) * p + np.sin(t * angle) * q) / np.sin(angle)
    matrix = (1 - t) * x + t * f
    values, vectors = np.linalg.eigh(matrix)
    assert values[-1] - blend @ matrix @ blend > 1e-3
    plane = np.linalg.qr(np.column_stack([p, q]))[0]
    best = vectors[:, -1]
    assert np.linalg.norm(best - plane @ (plane.T @ best)) > 1e-2
