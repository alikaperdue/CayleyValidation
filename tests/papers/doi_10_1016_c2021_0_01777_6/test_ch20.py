# SPDX-License-Identifier: Apache-2.0
import CayleyKernel as ck
import numpy as np
import pytest
from numpy.testing import assert_allclose

from tests.support.rotation_geometry import closest_rotation

pytestmark = pytest.mark.cpu
BASIS = np.eye(4)


def pair_action(p, q):
    m = ck.cpu_multiply
    return np.column_stack([m(m(p, x), ck.conjugate(q)) for x in BASIS])


def pair_tensor():
    return np.array([[pair_action(p, q) for q in BASIS] for p in BASIS])


def test_pair_composition_and_spectrum():
    p = np.array([np.cos(0.4), np.sin(0.4), 0, 0])
    q = np.array([np.cos(0.7), 0, 0, np.sin(0.7)])
    a, b = np.full(4, 0.5), BASIS[2]
    r = pair_action(p, q)
    m = ck.cpu_multiply
    assert_allclose(r.T @ r, BASIS, atol=1e-12)
    assert_allclose(np.linalg.det(r), 1)
    assert_allclose(r @ pair_action(a, b), pair_action(m(p, a), m(q, b)), atol=1e-12)
    assert_allclose(pair_action(-p, -q), r)
    assert_allclose(np.sort(np.angle(np.linalg.eigvals(r))), [-1.1, -0.3, 0.3, 1.1])


@pytest.mark.parametrize("case", ["exact", "noisy", "reflection"])
def test_two_sided_svd_alignment_and_pair_extraction(case):
    t = pair_tensor()
    rng = np.random.default_rng(20)
    x = rng.normal(size=(4, 21))
    generated = pair_action(np.full(4, 0.5), np.array([1, 2, 3, -4]) / np.sqrt(30))
    y = generated @ x
    if case == "noisy":
        y += 0.15 * rng.normal(size=y.shape)
    elif case == "reflection":
        y[0] *= -1
    covariance = x @ y.T
    m = np.einsum("ijab,ba->ij", t, covariance)
    u, s, vh = np.linalg.svd(m)
    rotation = pair_action(u[:, 0], vh[0])
    assert_allclose(rotation, closest_rotation(covariance.T), atol=1e-12)
    assert_allclose(np.trace(rotation @ covariance), s[0])
    if case == "exact":
        assert_allclose(rotation, generated, atol=1e-12)
    associate = np.einsum("ijab,ab->ij", t, rotation) / 4
    assert_allclose(associate, np.outer(u[:, 0], vh[0]), atol=1e-12)


def test_frame_alignment_profile_sums_relative_frames():
    t = pair_tensor()
    a = [pair_action(np.full(4, 0.5), BASIS[i]) for i in range(4)]
    truth = pair_action(BASIS[2], np.full(4, 0.5))
    b = [truth @ f for f in a]
    covariance = sum(f @ g.T for f, g in zip(a, b))
    u, _, vh = np.linalg.svd(np.einsum("ijab,ba->ij", t, covariance))
    assert_allclose(pair_action(u[:, 0], vh[0]), truth, atol=1e-12)


def test_octonion_left_actions_fail_pair_composition_law():
    basis = np.eye(8)
    m = ck.cpu_multiply
    p, q, x = basis[[1, 2, 5]]
    assert_allclose(m(p, m(q, x)), basis[6])
    assert_allclose(m(m(p, q), x), -basis[6])


def test_pure_imaginary_factor_has_nonzero_spectrum():
    # The ordinary sign function in the transcription of Eq. 20.4
    # would multiply all the square-root terms by zero here.
    rotation = pair_action(BASIS[1], BASIS[0])
    assert_allclose(rotation @ rotation, -BASIS)
    assert_allclose(np.sort(np.linalg.eigvals(rotation).imag), [-1, -1, 1, 1])
