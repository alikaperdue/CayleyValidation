# SPDX-License-Identifier: Apache-2.0
from itertools import combinations

import CayleyKernel as ck
import numpy as np
import pytest
from numpy.testing import assert_allclose

from tests.support.quaternion_spin import axial

pytestmark = pytest.mark.cpu
BASIS = np.eye(4)


@pytest.mark.parametrize("scale", [1, 2.7])
def test_veronese_norm_metric_and_antipodal_fiber(scale):
    q, p = scale * np.full(4, 0.5), np.array([1, 2, 3, 4]) / np.sqrt(30)
    i, j = np.triu_indices(4, 1)

    def embed(x):
        return np.r_[x * x, np.sqrt(2) * x[i] * x[j]]

    a, b = embed(q), embed(p)
    assert_allclose(a @ a, scale**4)
    assert_allclose(a @ b, ck.cpu_multiply(q, ck.conjugate(p))[0] ** 2)
    assert_allclose(embed(-q), a)
    tangent = ck.cpu_multiply(q, BASIS[1])
    derivative = np.r_[2 * q * tangent, np.sqrt(2) * (tangent[i] * q[j] + q[i] * tangent[j])]
    assert_allclose(derivative @ derivative, 2 * scale**4)


def test_maurer_cartan_coefficients_on_invariant_fields():
    q = np.full(4, 0.5)
    m = ck.cpu_multiply
    for i, j in combinations(range(1, 4), 2):
        bracket = m(q, m(BASIS[i], BASIS[j]) - m(BASIS[j], BASIS[i]))
        pulled_back = m(ck.conjugate(q), bracket)
        assert_allclose(-pulled_back, -2 * np.r_[0, np.cross(BASIS[i, 1:], BASIS[j, 1:])])


def radii(r, s):
    a = np.sqrt(r**4 + np.sqrt(r**8 - s**8)) / (np.sqrt(2) * r)
    return a, s**4 / (2 * r * r * a)


def angular_embedding(q, a, b):
    w, x, y, z = q
    diagonal = (a * q**2 + b * q[::-1] ** 2) / np.sqrt(2)
    return np.r_[
        diagonal,
        a * w * x - b * y * z,
        a * y * z - b * w * x,
        a * w * y + b * x * z,
        a * x * z + b * w * y,
        (a - b) * w * z,
        (a - b) * x * y,
    ]


def polar_quaternion(theta, phi, psi):
    return np.array(
        [
            np.cos(theta / 2) * np.cos((phi + psi) / 2),
            np.sin(theta / 2) * np.cos((phi - psi) / 2),
            np.sin(theta / 2) * np.sin((phi - psi) / 2),
            np.cos(theta / 2) * np.sin((phi + psi) / 2),
        ]
    )


@pytest.mark.parametrize("r,s", [(1.03, 1), (1.7, 0.8), (4, 1.3)])
def test_interpolation_and_local_metric(r, s):
    a, b = radii(r, s)
    h = 1 - (s / r) ** 4
    assert_allclose(a * a + b * b, r * r)
    assert_allclose((a - b) ** 2, r * r * h)
    theta, phi, psi = 1.02, -0.45, 0.78
    q = polar_quaternion(theta, phi, psi)
    assert_allclose(
        ck.cpu_multiply(q, axial(BASIS[3, 1:], 0.3)),
        polar_quaternion(theta, phi, psi + 0.3),
        atol=1e-12,
    )
    step = 1e-5

    def sample(radius, t, f, p):
        return angular_embedding(polar_quaternion(t, f, p), *radii(radius, s))

    coordinates = np.array([r, theta, phi, psi])
    jacobian = np.column_stack(
        [
            (sample(*(coordinates + step * e)) - sample(*(coordinates - step * e))) / (2 * step)
            for e in BASIS
        ]
    )
    c_prime = np.sqrt((3 * s**4 + r**4) / (s**4 + r**4))
    metric = jacobian.T @ jacobian
    metric[0, 0] += c_prime**2 / 2
    expected = np.diag(
        [1 / h, r * r / 4, r * r * (np.sin(theta) ** 2 + h * np.cos(theta) ** 2) / 4, r * r * h / 4]
    )
    expected[2, 3] = expected[3, 2] = r * r * h * np.cos(theta) / 4
    assert_allclose(metric, expected, rtol=2e-7, atol=2e-8)


def test_bolt_collapses_hopf_fiber():
    a, b = radii(1.2, 1.2)
    q = polar_quaternion(1.3, 0.7, 2.4)
    for angle in (0.1, 1.2, np.pi):
        moved = ck.cpu_multiply(q, axial(BASIS[3, 1:], angle))
        assert_allclose(angular_embedding(moved, a, b), angular_embedding(q, a, b), atol=1e-12)
    distinct = polar_quaternion(1.7, 0.7, 2.4)
    assert np.linalg.norm(angular_embedding(distinct, a, b) - angular_embedding(q, a, b)) > 0.1


def test_radial_integration_at_bolt():
    nodes, weights = np.polynomial.legendre.leggauss(32)
    u = (nodes + 1) / 2
    integral = weights @ np.sqrt((3 + u**4) / (1 + u**4)) / 2
    assert_allclose(integral, 1.65069, atol=5e-6, rtol=0)
