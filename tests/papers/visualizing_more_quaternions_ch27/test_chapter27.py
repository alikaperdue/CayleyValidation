# SPDX-License-Identifier: Apache-2.0
import CayleyKernel as ck
import numpy as np
import pytest
from numpy.testing import assert_allclose

from tests.support.ade_geometry import ONE, presentation, quaternion_group

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("kind", ["A", "D", "E6", "E7", "E8"])
def test_generator_powers_first_reach_negative_identity(kind):
    generators, orders, _ = presentation(kind)
    for generator, order in zip(generators, orders):
        power = ONE
        for k in range(1, 2 * order + 1):
            power = ck.cpu_multiply(power, generator)
            if k == order:
                assert_allclose(power, -ONE, atol=1e-12)
            elif k == 2 * order:
                assert_allclose(power, ONE, atol=1e-12)
            else:
                assert abs(power[0]) < 1 - 1e-10


@pytest.mark.parametrize("kind", ["D", "E6", "E7", "E8"])
def test_vef_cycle_and_redundancy(kind):
    generators, _, count = presentation(kind)
    v, e = generators[:2]
    m = ck.cpu_multiply
    f = m(v, e) if kind == "D" else generators[2]
    assert_allclose(m(m(v, e), f), -ONE, atol=1e-12)
    assert_allclose(f, -ck.conjugate(m(v, e)), atol=1e-12)
    assert len(quaternion_group([v, e], count)) == count


def test_tetrahedral_edge_square_and_vertex_angle_discrepancies():
    _, edge, _ = presentation("E6")[0]
    assert_allclose(ck.cpu_multiply(edge, edge), -ONE)
    assert_allclose(ck.cpu_multiply(-ONE, edge), -edge)
    vertex = presentation("E8")[0][0]
    assert_allclose(2 * np.arccos(vertex[0]), 2 * np.pi / 5)
