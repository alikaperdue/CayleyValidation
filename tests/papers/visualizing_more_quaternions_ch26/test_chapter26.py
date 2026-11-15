# SPDX-License-Identifier: Apache-2.0
import CayleyKernel as ck
import numpy as np
import pytest
from numpy.testing import assert_allclose

from tests.support.ade_geometry import (
    UNIT_I,
    Z,
    centers,
    presentation,
    quaternion_group,
    triangular_faces,
    vertices,
)
from tests.support.quaternion_spin import axial, spin
from tests.support.rotation_geometry import sandwich

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("kind", ["A", "D", "E6", "E7", "E8"])
def test_binary_orders_inverse_pairs_and_matrix_homomorphism(kind):
    generators, _, count = presentation(kind)
    group = quaternion_group(generators, count)
    assert len(group) == count
    assert_allclose(np.linalg.norm(group, axis=1), 1)
    for q in group:
        assert_allclose(np.min(np.linalg.norm(group + q, axis=1)), 0, atol=1e-12)
        assert_allclose(np.min(np.linalg.norm(group - ck.conjugate(q), axis=1)), 0, atol=1e-12)
        for p in generators:
            assert_allclose(spin(ck.cpu_multiply(q, p)), spin(q) @ spin(p), atol=1e-12)
    rotations = np.array([sandwich(q) for q in group])
    distances = np.linalg.norm(rotations[:, None] - rotations, axis=(2, 3))
    assert np.all((distances < 1e-10).sum(axis=1) == 2)


@pytest.mark.parametrize("kind,expected", [("E6", 12), ("E7", 24), ("E8", 60)])
def test_axis_catalogue_matches_generated_projective_group(kind, expected):
    v = vertices(kind)
    e, f = centers(v, triangular_faces(v))
    order = {"E6": 3, "E7": 4, "E8": 5}[kind]
    groups = [v, e, f]
    orders = [order, 2, 3]
    generators, _, count = presentation(kind)
    group = quaternion_group(generators, count)
    catalogue = [np.eye(4)[0]]
    for axes, degree in zip(groups, orders):
        for axis in axes:
            for i in range(1, degree):
                q = axial(axis, 2 * np.pi * i / degree)
                if np.max(np.abs(np.array(catalogue) @ q)) < 1 - 1e-10:
                    catalogue.append(q)
    assert len(catalogue) == expected
    assert_allclose(np.max(np.abs(group @ np.array(catalogue).T), axis=1), 1, atol=1e-12)


@pytest.mark.parametrize("axis", [Z, -Z, np.array([1, 2, 2]) / 3])
def test_alignment_conjugates_reference_axis_and_handles_poles(axis):
    angle = np.arccos(np.clip(axis @ Z, -1, 1))
    normal = np.cross(axis, Z)
    d = (
        axial(normal / np.linalg.norm(normal), angle)
        if np.linalg.norm(normal)
        else axial(UNIT_I[1:], angle)
    )
    assert_allclose(sandwich(d) @ axis, Z, atol=1e-12)
    reference = axial(Z, 0.83)
    result = ck.cpu_multiply(ck.cpu_multiply(ck.conjugate(d), reference), d)
    assert_allclose(result, axial(axis, 0.83), atol=1e-12)
