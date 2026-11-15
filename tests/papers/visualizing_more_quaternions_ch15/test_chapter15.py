# SPDX-License-Identifier: Apache-2.0
"""3D matching and camera pose in quaternion adjugate coordinates."""

from itertools import combinations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from tests.support.rotation_geometry import (
    adjugate,
    closest_rotation,
    largest_column_unit,
    profile,
    quaternion_decoder,
    sandwich,
)

pytestmark = pytest.mark.cpu
TOL = 3e-12
X = np.random.default_rng(150).normal(size=(3, 15))
X -= X.mean(axis=1, keepdims=True)
Q = np.array([1, -2, 3, 4]) / np.sqrt(30)


@pytest.fixture(scope="module")
def decoder():
    return quaternion_decoder()


def chapter_rotation(a):
    w, x, y, z = a.diagonal()
    return np.array(
        [
            [w + x - y - z, 2 * (a[1, 2] - a[0, 3]), 2 * (a[1, 3] + a[0, 2])],
            [2 * (a[1, 2] + a[0, 3]), w - x + y - z, 2 * (a[2, 3] - a[0, 1])],
            [2 * (a[1, 3] - a[0, 2]), 2 * (a[2, 3] + a[0, 1]), w - x - y + z],
        ]
    )


def test_adjugate_decoder_and_sign_consistency(decoder):
    good = np.outer(Q, Q)
    assert_allclose(chapter_rotation(good), sandwich(Q), atol=TOL, rtol=0)
    assert_allclose(np.einsum("ij,ijab->ab", good, decoder), sandwich(-Q), atol=TOL, rtol=0)
    bad = (2 * np.eye(4) - np.ones((4, 4))) / 4
    for a in (good, bad):
        assert_allclose(np.trace(a), 1, atol=TOL, rtol=0)
        for i, j in combinations(range(4), 2):
            assert_allclose(a[i, i] * a[j, j], a[i, j] ** 2, atol=TOL, rtol=0)
    assert np.linalg.eigvalsh(bad)[0] < 0
    # The signed product around a triangle must be nonnegative for qq^T.
    assert bad[0, 1] * bad[1, 2] * bad[2, 0] == -1 / 64
    rotation = chapter_rotation(bad)
    assert_array_equal(rotation.T @ rotation, np.eye(3))
    assert np.linalg.det(rotation) == -1


def test_profile_entries_from_trace_identity(decoder):
    # Use nine independent matrix units to certify the linear dependence on E.
    for e in np.eye(9).reshape(9, 3, 3):
        (ux, vx, wx), (uy, vy, wy), (uz, vz, wz) = e
        expected = np.array(
            [
                [ux + vy + wz, wy - vz, uz - wx, vx - uy],
                [wy - vz, ux - vy - wz, vx + uy, uz + wx],
                [uz - wx, vx + uy, -ux + vy - wz, wy + vz],
                [vx - uy, uz + wx, wy + vz, -ux - vy + wz],
            ]
        )
        assert_array_equal(profile(e, decoder), expected)
        assert_allclose(Q @ expected @ Q, np.trace(sandwich(Q) @ e), atol=TOL, rtol=0)
    # Record two discriminating fixtures for the first rendering of Eq. 15.9.
    e = np.diag([1, 0, 0])
    assert_array_equal(profile(e, decoder).diagonal(), [1, 1, -1, -1])
    probe = np.eye(4)[2]
    assert np.trace(sandwich(probe) @ e) == -1  # first rendering gives +1
    e = np.zeros((3, 3))
    e[1, 2] = 1  # wy
    assert profile(e, decoder)[2, 3] == 1  # first rendering gives 0


@pytest.mark.parametrize(
    "zero_coordinates", [z for k in (1, 2, 3) for z in combinations(range(4), k)]
)
def test_fourteen_zero_column_patterns(decoder, zero_coordinates):
    q = np.arange(1, 5, dtype=float)
    q[list(zero_coordinates)] = 0
    q /= np.linalg.norm(q)
    rotation = sandwich(q)
    m = profile(rotation.T, decoder)
    value = np.linalg.eigvalsh(m)[-1]
    a = -adjugate(m - value * np.eye(4))
    assert_allclose(a / np.trace(a), np.outer(q, q), atol=TOL, rtol=0)
    assert_allclose(a[:, zero_coordinates], 0, atol=TOL, rtol=0)
    assert_allclose(sandwich(largest_column_unit(a)), rotation, atol=TOL, rtol=0)


def test_repeated_top_eigenvalue_annuls_adjugate(decoder):
    m = profile(np.diag([1, 0, 0]), decoder)
    assert_array_equal(np.linalg.eigvalsh(m), [-1, -1, 1, 1])
    assert_array_equal(adjugate(m - np.eye(4)), np.zeros((4, 4)))
    assert_array_equal(sandwich(np.eye(4)[0])[:, 0], sandwich(np.eye(4)[1])[:, 0])


def determinant_rows(points, observations):
    gram = points @ points.T
    rows = []
    for rhs in (points @ observations.T).T:
        row = []
        for i in range(len(gram)):
            replaced = gram.copy()
            replaced[:, i] = rhs
            row.append(np.linalg.det(replaced) / np.linalg.det(gram))
        rows.append(row)
    return np.array(rows)


def test_determinant_ratios_and_orthographic_completion():
    rotation = sandwich(Q)
    image = rotation[:2] @ X
    assert_allclose(determinant_rows(X, rotation @ X), rotation, atol=TOL, rtol=0)
    rows = determinant_rows(X, image)
    gram = X @ X.T
    u, v = (X @ image.T).T
    last = np.array([np.linalg.det(np.column_stack([g, u, v])) for g in gram.T])
    last /= np.linalg.det(gram)
    assert_allclose(last, np.cross(*rows), atol=TOL, rtol=0)
    assert_allclose(np.vstack([rows, last]), rotation, atol=TOL, rtol=0)


def test_noisy_bar_itzhack_is_frobenius_optimal(decoder):
    image = sandwich(Q) @ X + 0.4 * np.random.default_rng(15).normal(size=X.shape)
    raw = determinant_rows(X, image)
    assert np.linalg.norm(raw.T @ raw - np.eye(3)) > 0.1
    _, vectors = np.linalg.eigh(profile(raw.T, decoder))
    corrected = sandwich(vectors[:, -1])
    assert_allclose(corrected, closest_rotation(raw), atol=TOL, rtol=0)
    optimal = closest_rotation(image @ X.T)
    assert np.sum((corrected @ X - image) ** 2) > np.sum((optimal @ X - image) ** 2) + 1e-3


def camera_operators(image):
    rays = np.vstack([image, np.ones(image.shape[1])]).T
    unit = rays / np.linalg.norm(rays, axis=1, keepdims=True)
    lhm = np.eye(3) - unit[:, :, None] * unit[:, None, :]
    z_prime = np.eye(3) - rays[:, :, None] * np.array([0, 0, 1])
    return lhm, z_prime


@pytest.mark.parametrize("noise", [0, 0.02])
def test_perspective_trace_constrained_fit(decoder, noise):
    rotation = sandwich(Q)
    offset = np.array([[0], [0], [5]])
    points = rotation @ X + offset
    assert np.min(points[2]) > 0
    image = points[:2] / points[2] + noise * np.random.default_rng(151).normal(size=(2, X.shape[1]))
    lhm, z_prime = camera_operators(image)
    probe = sandwich(np.array([1, 2, 1, -1]) / np.sqrt(7)) @ X + offset
    horizontal = np.einsum("kij,jk->ki", z_prime, probe)
    perpendicular = np.einsum("kij,jk->ki", lhm, probe)
    radial = horizontal - perpendicular
    assert_allclose(np.sum(radial * perpendicular, axis=1), 0, atol=TOL, rtol=0)
    assert_allclose(
        np.sum(horizontal**2, axis=1),
        probe[2] ** 2 * np.sum((probe[:2] / probe[2] - image) ** 2, axis=0),
        atol=TOL,
        rtol=0,
    )

    # Trace-one affine chart with nine free symmetric coordinates. This is
    # equivalent to eliminating q00 in the quadratic normal equations.
    origin = decoder[0, 0]
    variations = [decoder[i, i] - origin for i in range(1, 4)]
    variations += [2 * decoder[i, j] for i, j in combinations(range(4), 2)]
    for operators in (lhm, z_prime):
        design = np.einsum("kij,ajb,bk->kia", operators, variations, X).reshape(-1, 9)
        rhs = -np.einsum("kij,jk->ki", operators, origin @ X + offset).ravel()
        coefficients, _, rank, _ = np.linalg.lstsq(design, rhs, rcond=None)
        assert rank == 9
        fit = origin + np.einsum("a,aij->ij", coefficients, variations)
        if noise == 0:
            assert_allclose(fit, rotation, atol=TOL, rtol=0)
            assert_allclose(design @ coefficients, rhs, atol=TOL, rtol=0)
        else:
            assert np.linalg.norm(fit.T @ fit - np.eye(3)) > 1e-3
            assert abs(np.linalg.det(closest_rotation(fit)) - 1) < TOL


def test_octonion_sandwich_excludes_single_plane_pose():
    # On the six-space perpendicular to Im(q), the symmetric part is
    # cos(theta) I. A single-plane nontrivial rotation has different multiplicities.
    q = np.array([2, 1, 3, 2, -1, 0, 2, 1]) / np.sqrt(24)
    rotation = sandwich(q)
    cosine = 2 * q[0] ** 2 - 1
    assert_allclose(rotation.T @ rotation, np.eye(7), atol=TOL, rtol=0)
    assert_allclose(
        np.linalg.eigvalsh((rotation + rotation.T) / 2), [cosine] * 6 + [1], atol=TOL, rtol=0
    )
    target = np.eye(7)
    target[:2, :2] = [[0, -1], [1, 0]]
    assert_array_equal(np.linalg.eigvalsh((target + target.T) / 2), [0, 0, 1, 1, 1, 1, 1])
