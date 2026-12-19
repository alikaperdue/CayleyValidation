# SPDX-License-Identifier: Apache-2.0
from itertools import product

import CayleyKernel as ck
import numpy as np
import pytest
from numpy.testing import assert_allclose

from tests.support.rotation_geometry import profile, quaternion_decoder, sandwich

pytestmark = pytest.mark.cpu
MUL = ck.cpu_multiply


def test_triple_rotation_trace_and_frame_signs():
    rng = np.random.default_rng(10)
    q, *sources = rng.normal(size=(6, 4))
    q /= np.linalg.norm(q)
    p = np.asarray(sources)
    r = rng.normal(size=(5, 4))
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    r /= np.linalg.norm(r, axis=1, keepdims=True)
    t = np.array([MUL(a, ck.conjugate(b)) for a, b in zip(r, p)])
    score = np.array([MUL(q, a) @ b for a, b in zip(p, r)])
    assert_allclose(score, t @ q, atol=1e-12)
    e = sum(sandwich(a) @ sandwich(b).T for a, b in zip(p, r))
    u = profile(e, quaternion_decoder())
    assert_allclose(u, 4 * t.T @ t - len(t) * np.eye(4), atol=1e-12)
    assert_allclose(np.trace(sandwich(q) @ e), 4 * np.sum(score**2) - len(t), atol=1e-12)
    for a, b in zip(p, r):
        qp = MUL(q, a)
        assert_allclose(min(np.sum((qp - b) ** 2), np.sum((qp + b) ** 2)), 2 - 2 * abs(qp @ b))
    flipped = t * [[1], [-1], [1], [-1], [-1]]
    assert_allclose(flipped.T @ flipped, t.T @ t, atol=0)


def test_global_chord_optimum_can_differ_from_quadratic_frame_fit():
    angles = np.array([0, 0, 1.8])
    targets = np.column_stack([np.cos(angles / 2), np.zeros((3, 2)), np.sin(angles / 2)])
    all_signed_sums = np.array(list(product([-1, 1], repeat=len(targets)))) @ targets
    best = all_signed_sums[np.argmax(np.linalg.norm(all_signed_sums, axis=1))]
    best /= np.linalg.norm(best)
    squared_fit = np.linalg.eigh(targets.T @ targets)[1][:, -1]
    assert np.sum(abs(targets @ best)) > np.sum(abs(targets @ squared_fit)) + 1e-4
    assert np.sum((targets @ squared_fit) ** 2) > np.sum((targets @ best) ** 2) + 1e-4


def test_exact_frame_alignment_survives_independent_input_lifts():
    truth = np.array([1, -2, 2, 4]) / 5
    sources = np.eye(4)
    targets = np.array([MUL(truth, p) for p in sources]) * [[1], [-1], [-1], [1]]
    relatives = np.array([MUL(r, ck.conjugate(p)) for r, p in zip(targets, sources)])
    assert_allclose(relatives.T @ relatives, 4 * np.outer(truth, truth), atol=1e-12)
    assert_allclose(
        sandwich(np.linalg.eigh(relatives.T @ relatives)[1][:, -1]), sandwich(truth), atol=1e-12
    )


@pytest.mark.parametrize("dimension", [8, 16, 32, 64])
def test_relative_dot_identity_survives_but_unit_frame_transport_can_fail(dimension):
    unit = np.eye(dimension)
    if dimension == 8:
        q, p = (unit[3] + unit[6]) / np.sqrt(2), (unit[2] - unit[7]) / np.sqrt(2)
    else:
        q, p = (unit[3] + unit[10]) / np.sqrt(2), (unit[6] - unit[15]) / np.sqrt(2)
    r = np.arange(1, dimension + 1, dtype=float)
    r /= np.linalg.norm(r)
    moved = MUL(q, p)
    assert_allclose(moved @ r, q @ MUL(r, ck.conjugate(p)), atol=1e-12)
    assert_allclose(moved @ moved, 1 if dimension == 8 else 0, atol=1e-12)
