# SPDX-License-Identifier: Apache-2.0
from itertools import combinations

import CayleyKernel as ck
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


@pytest.mark.parametrize("c,s", [(1, 0), (-1, 0), (-0.6, 0.8), (-0.6, -0.8)])
def test_2d_characteristic_adjugate_and_complementary_charts(c, s):
    k = np.array([[c, s], [s, -c]])
    chi = k - np.eye(2)
    a = -adjugate(chi)
    assert_allclose(a, np.eye(2) + k, atol=1e-12)
    assert_allclose(chi @ a, np.zeros((2, 2)), atol=1e-12)
    assert_allclose(np.trace(a), 2, atol=1e-12)
    q = largest_column_unit(a)
    assert_allclose(ck.cpu_multiply(q, q), [c, s], atol=1e-12)
    if s == 0:
        assert_array_equal(np.sort(np.linalg.norm(a, axis=0)), [0, 2])


@pytest.fixture(scope="module")
def decoder():
    return quaternion_decoder()


@pytest.mark.parametrize("missing", [z for k in range(4) for z in combinations(range(4), k)])
def test_projective_chart_max_diagonal_has_uniform_lower_bound(missing, decoder):
    q = np.array([1, -1, 1, -1], dtype=float)
    q[list(missing)] = 0
    q /= np.linalg.norm(q)
    rotation = sandwich(q)
    k = profile(rotation.T, decoder)
    a = (k + np.eye(4)) / 4
    assert_allclose(a, np.outer(q, q), atol=1e-12)
    assert_allclose(np.sort(np.linalg.norm(a, axis=0)), np.sort(np.abs(q)), atol=1e-12)
    assert a.diagonal().max() >= 0.25 - 1e-12
    assert_allclose(sandwich(largest_column_unit(a)), rotation, atol=1e-12)
    if missing:
        assert_allclose(a[:, missing], 0, atol=1e-12)


def test_noisy_profile_shift_is_not_rank_one_and_fit_remains_proper(decoder):
    matrix = sandwich(np.full(4, 0.5)) + np.diag([0.3, -0.2, 0.1])
    k = profile(matrix.T, decoder)
    top = np.linalg.eigvalsh(k)[-1]
    shifted = (k + np.eye(4)) / 4
    assert np.linalg.norm(shifted @ shifted - shifted) > 0.1
    a = adjugate(k - top * np.eye(4))
    normalized = a / np.trace(a)
    assert_allclose(normalized @ normalized, normalized, atol=1e-12)
    q = largest_column_unit(a)
    assert_allclose(sandwich(q), closest_rotation(matrix), atol=1e-12)


def test_largest_chart_transition_changes_only_the_lift_sign(decoder):
    lifts = []
    for offset in [-1e-6, 0.0, 1e-6]:
        q = np.array([1 + offset, -1, 0, 0])
        q /= np.linalg.norm(q)
        r = sandwich(q)
        a = (profile(r.T, decoder) + np.eye(4)) / 4
        for i in (0, 1):
            assert_allclose(sandwich(a[:, i] / np.linalg.norm(a[:, i])), r, atol=1e-12)
        lifts.append(largest_column_unit(a))
    assert lifts[0] @ lifts[-1] < -0.999999
    assert np.linalg.norm(sandwich(lifts[0]) - sandwich(lifts[-1])) < 4e-6
