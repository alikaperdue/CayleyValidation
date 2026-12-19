# SPDX-License-Identifier: Apache-2.0
import CayleyKernel as ck
import numpy as np
import pytest
from numpy.polynomial import Polynomial
from numpy.testing import assert_allclose, assert_array_equal

from tests.support.ade_geometry import UNIT_I, Z, presentation
from tests.support.quaternion_spin import axial, spin
from tests.support.rotation_geometry import sandwich

pytestmark = pytest.mark.cpu


def sphere(pair):
    a, b = pair
    x = a * b.conj()
    return np.array([2 * x.real, 2 * x.imag, abs(a) ** 2 - abs(b) ** 2]) / np.vdot(pair, pair).real


def test_mobius_projective_action_including_infinity():
    q = np.full(4, 0.5)
    p = np.array([1, -2, 3, 4]) / np.sqrt(30)
    m = ck.cpu_multiply
    a, b = spin(q).conj(), spin(p).conj()
    assert_allclose(spin(m(q, p)).conj(), a @ b, atol=1e-12)
    for pair in (np.array([1, 0]), np.array([0, 1]), np.array([1 - 1j, 2j])):
        out = a @ pair
        assert_allclose(sphere(out), sandwich(q) @ sphere(pair), atol=1e-12)
        if abs(out[1]) > 1e-12:
            point = sphere(out)
            assert_allclose(out[0] / out[1], (point[0] + 1j * point[1]) / (1 - point[2]))
        assert_allclose(sphere(-out), sphere(out), atol=1e-12)


@pytest.mark.parametrize("k", [4, 5, 7])
def test_cyclic_and_dihedral_invariants_under_binary_generators(k):
    def cyclic(a, b):
        return np.array([a ** (2 * k), b ** (2 * k), a * b])

    def dihedral(a, b):
        n = k - 2
        return np.array(
            [
                a * b * (a ** (2 * n) - b ** (2 * n)) / 2,
                (a ** (2 * n) + b ** (2 * n)) / 2,
                (a * b) ** 2,
            ]
        )

    pair = np.array([0.7 + 0.11j, -0.35 + 0.23j])
    x, y, z = cyclic(*pair)
    assert_allclose(x * y, z ** (2 * k), atol=1e-13)
    assert_allclose(
        cyclic(*(spin(axial(Z, 2 * np.pi / k)).conj() @ pair)), cyclic(*pair), atol=1e-13
    )
    # Eq. 28.24's -i swap is the antipodal choice of the binary lift.
    x, y, z = dihedral(*pair)
    assert_allclose(x * x - z * y * y + z ** (k - 1), 0, atol=1e-13)
    flipped = dihedral(*(spin(UNIT_I).conj() @ pair))
    assert_allclose(flipped, [(-1) ** (k - 2) * x, (-1) ** (k - 2) * y, z], atol=1e-13)


def octahedron(a, b):
    return (
        a**12 - 33 * a**8 * b**4 - 33 * a**4 * b**8 + b**12,
        a**8 + 14 * a**4 * b**4 + b**8,
        a * b * (a**4 - b**4),
    )


def icosahedron(a, b):
    return (
        a**30
        + 522 * a**25 * b**5
        - 10005 * a**20 * b**10
        - 10005 * a**10 * b**20
        - 522 * a**5 * b**25
        + b**30,
        a**20 - 228 * a**15 * b**5 + 494 * a**10 * b**10 + 228 * a**5 * b**15 + b**20,
        a * b * (a**10 + 11 * a**5 * b**5 - b**10),
    )


def test_exceptional_relations_coefficientwise_and_octahedral_action():
    a = Polynomial(np.array([0, 1], dtype=object))
    for forms, coefficient, power in [(octahedron, 108, 4), (icosahedron, -1728, 5)]:
        x, y, z = forms(a, 1)
        assert_array_equal((x * x - y**3 + coefficient * z**power).coef, [0])
    pair = np.array([0.31 + 0.22j, 0.55 - 0.43j])
    for generator in presentation("E7")[0]:
        transformed = octahedron(*(spin(generator).conj() @ pair))
        # X and Z can change sign; X², Y, and Z² are invariant.
        x, y, z = octahedron(*pair)
        xx, yy, zz = transformed
        assert_allclose([xx**2, yy, zz**2], [x**2, y, z**2], atol=1e-12)


@pytest.mark.parametrize("k", [1, 2, 5])
def test_cyclic_root_splitting_removes_affine_critical_points_on_surface(k):
    roots = np.arange(-k, k + 1, 2)
    p = Polynomial.fromroots(roots)
    assert_allclose(p(roots), 0, atol=1e-12)
    assert np.all(np.abs(p.deriv()(roots)) > 0)


@pytest.mark.parametrize("n", [2, 3, 5])
def test_dihedral_parity_controls_flip_invariant_generators(n):
    a, b = np.array([0.7 + 0.11j, -0.35 + 0.23j])
    parity = (-1) ** n

    def forms(a, b):
        return (
            a * b * (a ** (2 * n) - parity * b ** (2 * n)) / 2,
            (a ** (2 * n) + parity * b ** (2 * n)) / 2,
            (a * b) ** 2,
        )

    x, y, z = forms(a, b)
    assert_allclose(x * x - z * y * y + parity * z ** (n + 1), 0, atol=1e-13)
    for q in (axial(Z, 2 * np.pi / n), UNIT_I):
        assert_allclose(forms(*(spin(q).conj() @ [a, b])), [x, y, z], atol=1e-13)


def test_tetrahedral_relation_on_complex_samples():
    root = 2j * np.sqrt(3)
    for a, b in [(1, 0), (0, 1), (0.3 + 0.4j, -0.5 + 0.1j)]:
        x = a * b * (a**4 - b**4)
        y = a**4 - root * a * a * b * b + b**4
        z = a**4 + root * a * a * b * b + b**4
        assert_allclose(12j * np.sqrt(3) * x * x + y**3 - z**3, 0, atol=1e-13)
