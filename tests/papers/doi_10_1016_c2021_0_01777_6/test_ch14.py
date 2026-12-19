# SPDX-License-Identifier: Apache-2.0
"""Planar matching, projected pose, and perspective loss in Chapter 14."""

import CayleyKernel as ck
import numpy as np
import pytest
from numpy.polynomial import Polynomial
from numpy.testing import assert_allclose, assert_array_equal

from tests.support.rotation_geometry import adjugate, closest_rotation, largest_column_unit

pytestmark = pytest.mark.cpu
TOL = 2e-12
X = np.array([[2.0, -2, 0, 0, 1, -1], [0, 0, 0.5, -0.5, -0.2, 0.2]])


def planar(c, s):
    return np.array([[c, -s], [s, c]])


def decode(q):
    z = ck.cpu_multiply(q, q)
    return np.column_stack([ck.cpu_multiply(z, e) for e in np.eye(2)])


def half_angle(theta):
    return np.array([np.cos(theta / 2), np.sin(theta / 2)])


@pytest.mark.parametrize("theta,noise", [(0, 0), (np.pi, 0), (0.7, 0), (-0.7, 0.25)])
def test_adjugate_planar_alignment(theta, noise):
    generated = planar(np.cos(theta), np.sin(theta))
    u = generated @ X + noise * np.random.default_rng(14).normal(size=X.shape)
    e = X @ u.T
    a, b = np.trace(e), e[0, 1] - e[1, 0]
    eigenvalue = np.hypot(a, b)
    m = np.array([[a, b], [b, -a]])
    adj = -adjugate(m - eigenvalue * np.eye(2))
    projector = adj / np.trace(adj)
    assert_allclose(projector @ projector, projector, atol=TOL, rtol=0)
    assert_allclose(np.linalg.det(projector), 0, atol=TOL, rtol=0)
    rotation = decode(largest_column_unit(adj))
    assert_allclose(rotation, planar(a, b) / eigenvalue, atol=TOL, rtol=0)
    assert_allclose(rotation, closest_rotation(e.T), atol=TOL, rtol=0)

    # The rotation-structured relaxation and free 2-by-2 linear fit use
    # distinct denominators. Both give the generating rotation for exact data.
    structured = planar(a, b) / np.sum(X * X)
    gram = X @ X.T
    det_ratios = np.array(
        [
            [
                np.linalg.det(np.column_stack([rhs, gram[:, 1]])),
                np.linalg.det(np.column_stack([gram[:, 0], rhs])),
            ]
            for rhs in e.T
        ]
    ) / np.linalg.det(gram)
    assert_allclose(det_ratios, np.linalg.lstsq(X.T, u.T, rcond=None)[0].T, atol=TOL, rtol=0)
    assert_allclose(closest_rotation(structured), rotation, atol=TOL, rtol=0)
    if noise:
        assert np.linalg.norm(structured - det_ratios) > 1e-2
        assert np.sum((det_ratios @ X - u) ** 2) < np.sum((rotation @ X - u) ** 2)
    else:
        assert_allclose(structured, generated, atol=TOL, rtol=0)
        assert_allclose(det_ratios, generated, atol=TOL, rtol=0)


def test_zero_planar_profile_leaves_all_angles_optimal():
    source = np.eye(2)
    target = np.diag([1, -1])
    covariance = source @ target.T
    assert np.trace(covariance) == covariance[0, 1] - covariance[1, 0] == 0
    assert_array_equal(adjugate(np.zeros((2, 2))), np.zeros((2, 2)))
    for theta in (0, 0.45, -1.8, np.pi):
        assert_allclose(np.sum((decode(half_angle(theta)) @ source - target) ** 2), 4, atol=TOL)


def test_orthographic_completion_and_noisy_stationarity():
    gram = X @ X.T
    expected = decode(half_angle(-0.8))
    for row in (expected[0], [0.4, 0.6]):
        image = row @ X
        fit = adjugate(gram) @ X @ image / np.linalg.det(gram)
        assert_allclose(fit, row, atol=TOL, rtol=0)
        c, minus_s = fit / np.linalg.norm(fit)
        theta = np.arctan2(-minus_s, c)
        rotation = decode(half_angle(theta))
        assert_allclose(rotation, planar(c, -minus_s), atol=TOL, rtol=0)
        derivative = 2 * (rotation[0] @ X - image) @ (-rotation[1] @ X)
        if np.allclose(row, expected[0]):
            assert_allclose(rotation, expected, atol=TOL, rtol=0)
            assert_allclose(derivative, 0, atol=TOL, rtol=0)
        else:
            assert abs(derivative) > 0.1
            step = -np.sign(derivative) * 0.01
            loss = np.sum((rotation[0] @ X - image) ** 2)
            assert np.sum((decode(half_angle(theta + step))[0] @ X - image) ** 2) < loss


def perspective_terms(points, observed, depth):
    x, y = points
    return np.column_stack([x - observed * y, -y - observed * x]), depth * observed


@pytest.mark.parametrize("noise", [0, 0.03])
def test_perspective_losses_and_quartic(noise):
    depth = 4
    truth = -0.65
    points = decode(half_angle(truth)) @ X
    u = points[0] / (points[1] + depth) + noise * np.array([1, -1, 2, 0, 1, 0])
    design, rhs = perspective_terms(X, u, depth)
    pose = decode(half_angle(0.24)) @ X + np.array([[0], [depth]])
    rays = np.stack([u, np.ones_like(u)])
    projected = rays * (np.sum(pose * rays, axis=0) / np.sum(rays * rays, axis=0))
    horizontal = pose - rays * pose[1]
    lhm = pose - projected
    radial = projected - rays * pose[1]
    weight = 1 / (1 + u * u)
    assert_allclose(np.sum(lhm * radial, axis=0), 0, atol=TOL)
    assert_allclose(np.sum(lhm**2, axis=0), weight * horizontal[0] ** 2, atol=TOL)
    assert_allclose(np.sum(radial**2, axis=0), (1 - weight) * horizontal[0] ** 2, atol=TOL)
    assert_allclose(horizontal[0], design @ [np.cos(0.24), np.sin(0.24)] - rhs, atol=TOL)

    for weights in (np.ones_like(u), weight, 1 - weight):
        # t = tan(theta/2). Each residual is N(t)/(1+t^2).
        denominator = Polynomial([1, 0, 1])
        derivative = Polynomial([0.0])
        for (a, b), target, w in zip(design, rhs, weights):
            numerator = Polynomial([a - target, 2 * b, -a - target])
            derivative += (
                w * numerator * (numerator.deriv() * denominator - numerator * denominator.deriv())
            )
        assert derivative.degree() == 4
        roots = derivative.roots()
        candidates = [np.pi, *(2 * np.arctan(root.real) for root in roots if abs(root.imag) < 1e-8)]

        def loss(angle):
            residual = design @ [np.cos(angle), np.sin(angle)] - rhs
            return weights @ residual**2

        best = min(candidates, key=loss)
        grid = np.linspace(-np.pi, np.pi, 4097)
        grid_loss = weights @ (design @ np.stack([np.cos(grid), np.sin(grid)]) - rhs[:, None]) ** 2
        assert loss(best) <= grid_loss.min() + TOL
        assert loss(best) <= loss(truth) + TOL
        if noise == 0:
            assert_allclose(best, truth, atol=TOL, rtol=0)
            estimate = np.linalg.lstsq(
                design * np.sqrt(weights[:, None]), rhs * np.sqrt(weights), rcond=None
            )[0]
            assert_allclose(estimate, [np.cos(truth), np.sin(truth)], atol=TOL, rtol=0)
        else:
            assert abs(best - truth) > 1e-4


@pytest.mark.parametrize("dimension", [4, 8, 16, 32, 64])
def test_two_dimensional_rotation_blocks_in_tower(dimension):
    # A complex basis slice generates orthogonal left multiplication even in 16D+.
    basis = np.eye(dimension)
    j = np.column_stack([ck.cpu_multiply(basis[1], e) for e in basis])
    assert_array_equal(j.T, -j)
    assert_array_equal(j @ j, -basis)
    for index in range(0, dimension, 2):
        swapped = index ^ 1
        sign = ck.twist(1, index)
        pair = basis[:, [index, swapped]] * [1, sign]
        z = np.cos(0.83) * basis[0] + np.sin(0.83) * basis[1]
        result = np.column_stack([ck.cpu_multiply(z, e) for e in pair.T])
        assert_allclose(result, pair @ decode(half_angle(0.83)), atol=TOL, rtol=0)


def test_expanded_perspective_alpha_squared_coefficient():
    x, y, u = 2.0, 1.0, 0.5
    # With beta = gamma = depth = 0, only the alpha^2 term survives.
    point = decode(np.array([1, 0])) @ [x, y]
    residual = point[0] - u * point[1]
    assert residual**2 == (u * y - x) ** 2 == 2.25  # uyx2 in Eq. 14.51
    assert (u * x + y) ** 2 == 4  # uxy2 as listed for a4 in Eq. 14.49
