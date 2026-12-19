# SPDX-License-Identifier: Apache-2.0
"""Exact finite certificates in the real Cayley–Dickson tower."""

from itertools import combinations

import CayleyKernel as ck
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from tests.support.oracles import doubling_sign_at_level, recursive_product

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("dimension", [1, 2, 4, 8])
def test_norm_composition_as_polynomial(dimension):
    # L(x)^T L(x) = ||x||^2 I coefficient by coefficient.
    identity = np.eye(dimension, dtype=np.int64)
    operators = np.array(
        [np.column_stack([ck.cpu_multiply(a, b) for b in identity]) for a in identity]
    )
    for left in operators:
        assert_array_equal(left.T @ left, identity)
    for left, right in combinations(operators, 2):
        assert_array_equal(left.T @ right + right.T @ left, np.zeros_like(identity))


def test_octonion_clifford_operators_and_nonassociativity():
    basis = np.eye(8)
    identity = basis
    operators = [np.column_stack([ck.cpu_multiply(a, b) for b in basis]) for a in basis[1:]]
    # Composition of left operators satisfies the Cl(0,7) generator relations.
    for operator in operators:
        assert_array_equal(operator @ operator, -identity)
    for left, right in combinations(operators, 2):
        assert_array_equal(left @ right + right @ left, np.zeros_like(identity))
    # (e1 e2)e5 and e1(e2 e5) differ despite the operator relations.
    a, b, c = basis[[1, 2, 5]]
    m = ck.cpu_multiply
    assert_array_equal(m(m(a, b), c), -basis[6])
    assert_array_equal(m(a, m(b, c)), basis[6])
    # The relation L(u)^2 = -||u||^2 I for imaginary u establishes left
    # alternativity after adding a scalar. Check both sides on dense operands.
    x = np.arange(-4, 4)
    y = np.arange(7, -1, -1)
    assert_array_equal(m(m(x, x), y), m(x, m(x, y)))
    assert_array_equal(m(m(y, x), x), m(y, m(x, x)))


@pytest.mark.parametrize("dimension", [4, 8, 16, 32, 64])
def test_conjugation_flexibility_and_powers(dimension):
    rng = np.random.default_rng(1)
    x, y = rng.integers(-3, 4, size=(2, dimension))
    m, conj = ck.cpu_multiply, ck.conjugate
    xy, xx = m(x, y), m(x, x)
    assert_array_equal(xy, recursive_product(x, y, xp=np, calc_dtype=np.int64))
    assert_array_equal(conj(conj(x)), x)
    assert_array_equal(conj(xy), m(conj(y), conj(x)))
    assert_array_equal(m(xy, x), m(x, m(y, x)))
    assert_array_equal(m(xx, xx), m(x, m(x, xx)))


@pytest.mark.parametrize("dimension", [16, 32, 64])
def test_zero_divisors_alternativity_failure_and_norm_distortion(dimension):
    unit = np.eye(dimension, dtype=np.int64)
    m = ck.cpu_multiply
    a, b = unit[3] + unit[10], unit[6] - unit[15]
    assert_array_equal(m(a, b), np.zeros(dimension))
    assert_array_equal(m(b, a), np.zeros(dimension))
    assert_array_equal(m(a, a), -2 * unit[0])
    assert_array_equal(m(m(a, a), b) - m(a, m(a, b)), -2 * b)
    assert_array_equal(m(a, unit[6] + unit[15]), 2 * (unit[5] + unit[12]))

    # Verify each column against independent doubling. Bounded integer
    # coefficients are exact in float64 and are safe to cast after comparison.
    columns = np.column_stack([m(a, e) for e in unit])
    expected = recursive_product(a, unit, xp=np, calc_dtype=np.int64).T
    assert_array_equal(columns, expected)
    gram = expected.T @ expected
    assert_array_equal(gram @ (gram - 2 * unit) @ (gram - 4 * unit), np.zeros_like(gram))
    # The polynomial restricts the spectrum to {0,2,4}. Two exact trace
    # equations determine the three multiplicities together with dimension.
    assert np.trace(gram) == 2 * dimension
    assert np.trace(gram @ gram) == 6 * dimension


def test_sparse_high_bit_zero_divisor_certificate():
    # Copy the XOR rectangle to the final doubling block of a 2^80 algebra.
    high = 1 << 79
    a = [(3, 1), (high + 2, 1)]
    b = [(6, 1), (high + 7, -1)]
    coefficients = {}
    for i, ai in a:
        for j, bj in b:
            sign = ck.twist(i, j)
            assert sign == doubling_sign_at_level(i, j, 80)
            assert ck.basis(i + 1, j + 1) == sign * ((i ^ j) + 1)
            coefficients[i ^ j] = coefficients.get(i ^ j, 0) + ai * bj * sign
    assert coefficients == {5: 0, high + 4: 0}
