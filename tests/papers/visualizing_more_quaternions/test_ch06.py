# SPDX-License-Identifier: Apache-2.0
import CayleyKernel as ck
import numpy as np
import pytest
from numpy.testing import assert_allclose

from tests.support.quaternion_spin import axial
from tests.support.rotation_geometry import sandwich

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("method", ["shoemake", "gaussian", "cube"])
def test_second_moments_do_not_detect_cube_bias(method):
    rng = np.random.default_rng(6)
    count = 24000
    if method == "shoemake":
        a, b, c = rng.random((3, count))
        samples = np.column_stack(
            [
                np.sqrt(a) * np.cos(2 * np.pi * b),
                np.sqrt(a) * np.sin(2 * np.pi * b),
                np.sqrt(1 - a) * np.cos(2 * np.pi * c),
                np.sqrt(1 - a) * np.sin(2 * np.pi * c),
            ]
        )
    else:
        samples = (
            rng.normal(size=(count, 4)) if method == "gaussian" else rng.uniform(-1, 1, (count, 4))
        )
        samples /= np.linalg.norm(samples, axis=1, keepdims=True)
    assert_allclose(samples.T @ samples / count, np.eye(4) / 4, atol=0.008, rtol=0)
    fourth = np.mean(samples[:, 0] ** 4)
    if method == "cube":
        assert fourth < 0.115
    else:
        assert_allclose(fourth, 1 / 8, atol=0.005, rtol=0)
        rotated = np.array([ck.cpu_multiply(np.full(4, 0.5), x) for x in samples[:4000]])
        assert_allclose(np.linalg.norm(rotated, axis=1), 1, atol=1e-12)
        assert_allclose(np.mean(rotated[:, 0] ** 4), 1 / 8, atol=0.012, rtol=0)


@pytest.mark.parametrize("ambient", [2, 3, 4, 8])
def test_axis_density_fourth_moment(ambient):
    # Substitution x = cos(theta) cancels the endpoint singularity for S^1.
    nodes, weights = np.polynomial.legendre.leggauss(48)
    theta = (nodes + 1) * np.pi / 2
    mass = weights * np.sin(theta) ** (ambient - 2)
    assert_allclose(
        mass @ np.cos(theta) ** 4 / mass.sum(), 3 / (ambient * (ambient + 2)), atol=1e-12
    )


def test_zyz_euler_order_against_matrix_reference():
    phi, theta, psi = 0.4, -1.2, 2.3
    z, y = np.eye(3)[2], np.eye(3)[1]

    def rz(t):
        c, s = np.cos(t), np.sin(t)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    c, s = np.cos(theta), np.sin(theta)
    ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    q = ck.cpu_multiply(ck.cpu_multiply(axial(z, phi), axial(y, theta)), axial(z, psi))
    assert_allclose(sandwich(q), rz(phi) @ ry @ rz(psi), atol=1e-12)
