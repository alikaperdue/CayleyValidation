# SPDX-License-Identifier: Apache-2.0
import CayleyKernel as ck
import numpy as np
import pytest
from numpy.testing import assert_allclose

from tests.support.quaternion_spin import axial
from tests.support.rotation_geometry import sandwich

pytestmark = pytest.mark.cpu
MUL = ck.cpu_multiply
ONE = np.eye(4)[0]
AXIS = np.array([1, 2, -2]) / 3


def dual_pose(q, translation):
    return q, MUL(np.r_[0, translation], q) / 2


def product(left, right):
    a, b = left
    c, d = right
    return MUL(a, c), MUL(a, d) + MUL(b, c)


def affine(pose):
    q, d = pose
    transform = np.eye(4)
    transform[:3, :3] = sandwich(q)
    transform[:3, 3] = 2 * MUL(d, ck.conjugate(q))[1:]
    return transform


def test_dual_pose_group_law_and_point_sandwich():
    first = dual_pose(axial(AXIS, 1.7), [1, 2, 3])
    second = dual_pose(axial(np.eye(3)[0], -0.9), [-2, 1, 1])
    q, d = pose = product(first, second)
    assert_allclose(q @ d, 0, atol=1e-12)
    assert_allclose(q @ q, 1)
    assert_allclose(affine(pose), affine(first) @ affine(second), atol=1e-12)
    inverse = ck.conjugate(q), ck.conjugate(d)
    assert_allclose(product(pose, inverse), [ONE, np.zeros(4)], atol=1e-12)
    point = np.array([2, -1, 4])
    transformed = product(
        product(pose, (ONE, np.r_[0, point])), (ck.conjugate(q), -ck.conjugate(d))
    )
    assert_allclose(transformed, [ONE, np.r_[0, (affine(pose) @ np.r_[point, 1])[:3]]], atol=1e-12)


@pytest.mark.parametrize("angle", [0.2, 1.4, np.pi])
def test_fixed_axis_dual_trigonometry_and_screw_subdivision(angle):
    translation = np.array([1, -2, 0.5])
    travel = translation @ AXIS
    perpendicular = translation - travel * AXIS
    center = (perpendicular + np.cross(AXIS, perpendicular) / np.tan(angle / 2)) / 2
    moment = np.cross(center, AXIS)

    def screw(t):
        q = axial(AXIS, t * angle)
        s, c = np.sin(t * angle / 2), np.cos(t * angle / 2)
        return q, np.r_[-t * travel * s / 2, s * moment + t * travel * c * AXIS / 2]

    assert_allclose(screw(1), dual_pose(axial(AXIS, angle), translation), atol=1e-12)
    assert_allclose(product(screw(0.3), screw(0.7)), screw(1), atol=1e-12)
    assert_allclose(affine(screw(0.3)) @ np.r_[center, 1], np.r_[center + 0.3 * travel * AXIS, 1])
    assert_allclose(screw(0), [ONE, np.zeros(4)], atol=1e-12)


def test_translation_nilpotent_element_differs_from_octonion_unit():
    zero = np.zeros(4)
    assert_allclose(product((zero, ONE), (zero, ONE)), [zero, zero], atol=0)
    unit = np.eye(8)
    assert_allclose(MUL(unit[4], unit[4]), -unit[0], atol=0)


def test_pure_translation_subdivision():
    shift = np.array([1, 2, -3])
    whole = dual_pose(ONE, shift)
    assert_allclose(product(dual_pose(ONE, 0.25 * shift), dual_pose(ONE, 0.75 * shift)), whole)
    assert_allclose(affine(whole)[:3, 3], shift)
    assert_allclose(affine(whole)[:3, :3], np.eye(3))
