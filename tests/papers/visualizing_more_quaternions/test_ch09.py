# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest
from numpy.testing import assert_allclose

from tests.support.rotation_geometry import (
    adjugate,
    closest_rotation,
    largest_column_unit,
    profile,
    quaternion_decoder,
    sandwich,
)

pytestmark = pytest.mark.cpu
Q = np.array([1, -3, 2, 2]) / np.sqrt(18)


@pytest.fixture(scope="module")
def decoder():
    return quaternion_decoder()


@pytest.mark.parametrize("case", ["exact", "noisy", "improper"])
def test_bar_itzhack_adjugate_and_frobenius_optimum(case, decoder):
    target = sandwich(Q)
    if case == "noisy":
        target += np.array([[0.2, -0.1, 0], [0.2, 0, 0.1], [0, -0.3, 0.1]])
    elif case == "improper":
        target = np.diag([3, 2, -1]) @ target
    k = profile(target.T, decoder)
    top = np.linalg.eigvalsh(k)[-1]
    q = largest_column_unit(adjugate(k - top * np.eye(4)))
    r = sandwich(q)
    assert_allclose(r, closest_rotation(target), atol=1e-12)
    assert_allclose(np.sum((r - target) ** 2), 3 + np.sum(target**2) - 2 * top, atol=1e-12)
    if case == "exact":
        assert_allclose((k + np.eye(4)) / 4, np.outer(Q, Q), atol=1e-12)


@pytest.mark.parametrize("perturbation", [0, 0.3])
def test_two_row_profile_matches_rectangular_procrustes(perturbation, decoder):
    expected = sandwich(Q)
    rows = expected[:2] + perturbation * np.array([[1, 1, 0], [-1, 0, 2]])
    (x1, y1, z1), (x2, y2, z2) = rows
    formula = np.array(
        [
            [x1 + y2, -z2, z1, x2 - y1],
            [-z2, x1 - y2, x2 + y1, z1],
            [z1, x2 + y1, y2 - x1, z2],
            [x2 - y1, z1, z2, -x1 - y2],
        ]
    )
    padded = np.vstack([rows, np.zeros(3)])
    k = profile(padded.T, decoder)
    assert_allclose(k, formula, atol=1e-12)
    values, vectors = np.linalg.eigh(k)
    r = sandwich(vectors[:, -1])
    u, s, vh = np.linalg.svd(rows, full_matrices=False)
    optimal_rows = u @ vh
    assert_allclose(r, np.vstack([optimal_rows, np.cross(*optimal_rows)]), atol=1e-12)
    assert_allclose(values, [-sum(s), s[1] - s[0], s[0] - s[1], sum(s)], atol=1e-12)
    if perturbation:
        assert_allclose(r, closest_rotation(np.vstack([rows, np.cross(*rows)])), atol=1e-12)
    else:
        assert_allclose(r, expected, atol=1e-12)


def test_rank_one_two_row_fit_has_a_two_dimensional_top_eigenspace(decoder):
    target = np.diag([2, 0, 0])
    k = profile(target.T, decoder)
    assert_allclose(np.linalg.eigvalsh(k), [-2, -2, 2, 2])
    assert_allclose(adjugate(k - 2 * np.eye(4)), 0, atol=0)
    for q in (np.eye(4)[0], np.eye(4)[1]):
        assert_allclose(np.trace(sandwich(q) @ target), 2)
