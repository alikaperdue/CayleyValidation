# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest
from numpy.testing import assert_allclose

from tests.support.ade_geometry import (
    GOLDEN,
    UNIT_I,
    Z,
    centers,
    presentation,
    triangular_faces,
    vertices,
)
from tests.support.quaternion_spin import axial
from tests.support.rotation_geometry import sandwich

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize(
    "kind,counts", [("E6", (4, 6, 4)), ("E7", (6, 12, 8)), ("E8", (12, 30, 20))]
)
def test_platonic_vertex_edge_and_face_orbits(kind, counts):
    v = vertices(kind)
    e, f = centers(v, triangular_faces(v))
    assert (len(v), len(e), len(f)) == counts
    assert len(v) - len(e) + len(f) == 2
    for points in (v, e, f):
        assert_allclose(np.linalg.norm(points, axis=1), 1)
        for q in presentation(kind)[0]:
            moved = points @ sandwich(q).T
            assert_allclose(
                np.min(np.linalg.norm(moved[:, None] - points, axis=2), axis=1), 0, atol=1e-12
            )
    if kind == "E6":
        assert_allclose(np.min(np.linalg.norm(f[:, None] + v, axis=2), axis=1), 0, atol=1e-12)
    if kind == "E8":
        plane = v[np.isclose(v[:, 2], 0)]
        assert_allclose(np.ptp(plane[:, 1]) / np.ptp(plane[:, 0]), GOLDEN)


@pytest.mark.parametrize("n", [3, 5, 8])
def test_cyclic_poles_and_dihedral_bipyramid(n):
    theta = np.pi * (2 * np.arange(n) - 1) / n
    v = np.vstack([np.column_stack([np.cos(theta), np.sin(theta), np.zeros(n)]), Z, -Z])
    faces = [(i, (i + 1) % n, pole) for i in range(n) for pole in (n, n + 1)]
    e, f = centers(v, faces)
    assert (len(v), len(e), len(f)) == (n + 2, 3 * n, 2 * n)
    a, b = sandwich(axial(Z, 2 * np.pi / n)), sandwich(UNIT_I)
    assert_allclose(a @ Z, Z)
    assert_allclose(b @ Z, -Z)
    for points in (v, e, f):
        for matrix in (a, b):
            distances = np.linalg.norm((points @ matrix.T)[:, None] - points, axis=2)
            assert_allclose(distances.min(axis=1), 0, atol=1e-12)
    assert_allclose((v[0] + v[1]) / np.linalg.norm(v[0] + v[1]), [1, 0, 0], atol=1e-12)


def test_cyclic_digon_edges_and_faces_are_distinct_orbits():
    n = 7
    turn = sandwich(axial(Z, 2 * np.pi / n))
    for offset in [0, np.pi / n]:
        angles = 2 * np.pi * np.arange(n) / n + offset
        points = np.column_stack([np.cos(angles), np.sin(angles), np.zeros(n)])
        assert_allclose(points @ turn.T, np.roll(points, -1, axis=0), atol=1e-12)
