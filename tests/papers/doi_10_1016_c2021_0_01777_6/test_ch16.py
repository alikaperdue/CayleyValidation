# SPDX-License-Identifier: Apache-2.0
"""Synthetic frame maps, geodesics, and axial freedom for Chapter 16."""

import CayleyKernel as ck
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from tests.support.rotation_geometry import profile, quaternion_decoder, sandwich

pytestmark = pytest.mark.cpu
TOL = 3e-12


@pytest.fixture(scope="module")
def decoder():
    return quaternion_decoder()


def unit(v):
    length = np.linalg.norm(v)
    if length < 1e-14:
        raise ValueError("undefined direction")
    return v / length


def frame(first, hint):
    x = unit(first)
    z = unit(np.cross(x, unit(hint)))
    return np.column_stack([x, np.cross(z, x), z])


def encode(rotation, decoder):
    return np.linalg.eigh(profile(rotation.T, decoder))[1][:, -1]


def axial(axis, theta):
    return np.r_[np.cos(theta / 2), np.sin(theta / 2) * axis]


def distance(p, q):
    relative = ck.cpu_multiply(p, ck.conjugate(q))
    return 2 * np.arctan2(np.linalg.norm(relative[1:]), abs(relative[0]))


def slerp(p, q, t):
    if p @ q < 0:
        q = -q
    phi = distance(p, q) / 2
    # The sinc form also covers coincident endpoints.
    return (
        (1 - t) * np.sinc((1 - t) * phi / np.pi) * p + t * np.sinc(t * phi / np.pi) * q
    ) / np.sinc(phi / np.pi)


@pytest.mark.parametrize("theta", [0.0, 1e-10, 0.8, np.pi])
@pytest.mark.parametrize("sign", [-1, 1])
def test_slerp_against_relative_product(theta, sign):
    p = np.array([0.5, -0.5, 0.5, 0.5])
    axis = unit(np.array([1, 2, -3]))
    q = ck.cpu_multiply(axial(axis, theta), p)
    if theta == np.pi:
        # An exact tie has two equally short lifts. Test each selected branch.
        relative = ck.cpu_multiply(q, ck.conjugate(p))
        if (p @ (sign * q)) < 0:
            relative = -sign * relative
        else:
            relative = sign * relative
        axis = unit(relative[1:])
    assert_allclose(distance(p, sign * q), theta, atol=TOL, rtol=0)
    for t in (0, 0.2, 0.5, 0.8, 1):
        step = slerp(p, sign * q, t)
        expected = ck.cpu_multiply(axial(axis, t * theta), p)
        assert_allclose(step, expected, atol=TOL, rtol=0)
        assert_allclose(step @ step, 1, atol=TOL, rtol=0)
        assert_allclose(distance(p, step), t * theta, atol=TOL, rtol=0)
    assert_allclose(sandwich(slerp(p, sign * q, 1)), sandwich(q), atol=TOL, rtol=0)


def helix(a, b, p, t):
    tangent = np.array([-a * np.sin(t), b * np.cos(t), p])
    acceleration = np.array([-a * np.cos(t), -b * np.sin(t), 0])
    return frame(tangent, acceleration)


def force_close(values):
    lifted = np.array(values, copy=True)
    for i in range(1, len(lifted)):
        if lifted[i - 1] @ lifted[i] < 0:
            lifted[i] *= -1
    return lifted


@pytest.mark.parametrize("pitch", [-3.1, 0, 3.1])
def test_circular_helix_lift_and_total_turning(pitch):
    r = 2.3
    length = np.hypot(pitch, r)
    a = 0.5 * np.sqrt((length + r) / length)
    b = pitch / (2 * np.sqrt(length * (length + r)))
    initial = np.array([a, b, -b, a])
    z = np.array([0, 0, 1])
    times = np.linspace(0, 4 * np.pi, 65)
    quaternions = np.array([ck.cpu_multiply(axial(z, t), initial) for t in times])
    for t, q in zip(times, quaternions):
        assert_allclose(sandwich(q), helix(r, r, pitch, t), atol=TOL, rtol=0)
        assert_allclose(q @ q, 1, atol=TOL, rtol=0)
    scrambled = quaternions * np.where(np.arange(len(times)) % 3 == 1, -1, 1)[:, None]
    lifted = force_close(scrambled)
    assert_allclose(lifted, quaternions, atol=TOL, rtol=0)
    assert_allclose(lifted[32], -lifted[0], atol=TOL, rtol=0)
    assert_allclose(lifted[-1], lifted[0], atol=TOL, rtol=0)
    assert_allclose(
        sum(distance(p, q) for p, q in zip(lifted[:-1], lifted[1:])), 4 * np.pi, atol=TOL, rtol=0
    )


def test_exact_half_turn_sign_tie():
    p, q = np.eye(4)[:2]
    assert p @ q == 0
    plus = slerp(p, q, 0.5)
    minus = slerp(p, -q, 0.5)
    assert_allclose(distance(p, plus), np.pi / 2, atol=TOL)
    assert_allclose(distance(p, minus), np.pi / 2, atol=TOL)
    assert_allclose(distance(plus, minus), np.pi, atol=TOL)
    assert_array_equal(sandwich(q), sandwich(-q))


def test_flattened_helix_alternates_two_frames_and_four_lifts(decoder):
    frames = [helix(1, 0.1, 0.5, n * np.pi) for n in range(6)]
    quaternions = [encode(rotation, decoder) for rotation in frames]
    for n, q in enumerate(quaternions):
        assert_allclose(sandwich(q), frames[n % 2], atol=TOL, rtol=0)
    # The two frames are related by a physical half turn about world z.
    assert_allclose(frames[1], np.diag([-1, -1, 1]) @ frames[0], atol=TOL, rtol=0)
    p, q = quaternions[:2]
    assert_allclose(distance(p, q), np.pi, atol=TOL)
    lifts = np.stack([p, q, -p, -q])
    assert_allclose(lifts @ lifts.T, np.eye(4) - np.roll(np.eye(4), 2, axis=0), atol=TOL, rtol=0)


def test_star_squared_preserves_triangle_information():
    star = np.array([[-np.sqrt(3) / 2, np.sqrt(3) / 2, 0], [-0.5, -0.5, 1]])
    assert_allclose(star @ star.T, 1.5 * np.eye(2), atol=TOL, rtol=0)
    q = np.full(4, 0.5)
    identity = np.eye(4)[0]
    # Keep the three plotted vertices separate before comparing the collapsed sum.
    vertices = star * q[1:] ** 2
    assert_allclose(vertices.sum(axis=1), 0, atol=TOL)
    assert_array_equal(star * identity[1:] ** 2, np.zeros((2, 3)))
    assert_allclose(np.linalg.norm(vertices, axis=0), [0.25] * 3, atol=TOL)
    assert_allclose(distance(q, identity), 2 * np.pi / 3, atol=TOL)
    qz = axial(np.array([0, 0, 1]), np.deg2rad(160))
    assert_allclose(star @ qz[1:] ** 2, [0, np.sin(np.deg2rad(80)) ** 2], atol=TOL)


@pytest.mark.parametrize("kind", ["calpha", "peptide"])
def test_residue_frames_are_equivariant_under_rigid_motion(decoder, kind):
    alpha, carbon, nitrogen, next_nitrogen = np.array(
        [[1, 2, 1], [2, 3, 0], [0, 3, 1], [1, 4, -2]], dtype=float
    )

    def residue(a, c, n, next_n):
        return frame(c - a, n - a) if kind == "calpha" else frame(a - c, next_n - c)

    atoms = np.stack([alpha, carbon, nitrogen, next_nitrogen])
    original = residue(*atoms)
    spin = axial(unit(np.array([2, -1, 3])), 1.1)
    moved = residue(*(atoms @ sandwich(spin).T + [2, 5, -1]))
    q = encode(original, decoder)
    assert_allclose(sandwich(q), original, atol=TOL, rtol=0)
    assert_allclose(moved, sandwich(ck.cpu_multiply(spin, q)), atol=TOL, rtol=0)
    assert_allclose(moved.T @ moved, np.eye(3), atol=TOL, rtol=0)
    assert_allclose(np.linalg.det(moved), 1, atol=TOL, rtol=0)


def test_collinear_residue_has_undefined_frame():
    with pytest.raises(ValueError, match="undefined direction"):
        frame(np.array([1, 0, 0]), np.array([-2, 0, 0]))


def test_axial_freedom_is_a_great_circle_with_fixed_world_axis():
    initial = np.array([1, -2, 3, 4]) / np.sqrt(30)
    x = np.eye(3)[0]
    fixed = sandwich(initial) @ x
    tangent = ck.cpu_multiply(np.r_[0, fixed], initial)
    assert_allclose(initial @ tangent, 0, atol=TOL)
    assert_allclose(tangent @ tangent, 1, atol=TOL)
    for theta in np.linspace(0, 4 * np.pi, 9):
        q = ck.cpu_multiply(axial(fixed, theta), initial)
        assert_allclose(q, np.cos(theta / 2) * initial + np.sin(theta / 2) * tangent, atol=TOL)
        assert_allclose(sandwich(q) @ x, fixed, atol=TOL)
        assert_allclose(q, ck.cpu_multiply(initial, axial(x, theta)), atol=TOL)


@pytest.mark.parametrize("dimension", [8, 16, 32, 64])
def test_axial_left_product_circle_and_its_degeneracy(dimension):
    basis = np.eye(dimension)
    m = ck.cpu_multiply
    if dimension == 8:
        a = (basis[3] + basis[6]) / np.sqrt(2)
        b = (basis[2] - basis[7]) / np.sqrt(2)
        tangent = m(a, b)
        assert_allclose(tangent @ b, 0, atol=TOL)
        assert_allclose(tangent @ tangent, 1, atol=TOL)
    else:
        a = (basis[3] + basis[10]) / np.sqrt(2)
        b = (basis[6] - basis[15]) / np.sqrt(2)
        tangent = m(a, b)
        assert_array_equal(tangent, np.zeros(dimension))
    for t in (0, np.pi / 4, np.pi / 2):
        q = np.cos(t) * basis[0] + np.sin(t) * a
        assert_allclose(q @ q, 1, atol=TOL)
        orbit = m(q, b)
        assert_allclose(orbit, np.cos(t) * b + np.sin(t) * tangent, atol=TOL)
        assert_allclose(orbit @ orbit, 1 if dimension == 8 else np.cos(t) ** 2, atol=TOL)
