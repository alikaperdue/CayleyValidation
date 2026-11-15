# SPDX-License-Identifier: Apache-2.0
"""Spin matrices, real-kernel complexification, and axis-angle fixtures."""

import CayleyKernel as ck
import numpy as np

PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
HERM = np.concatenate([np.eye(2)[None], PAULI])


def spin(q):
    return q[0] * np.eye(2) - 1j * np.einsum("i,ijk->jk", q[1:], PAULI)


def axial(axis, angle):
    return np.r_[np.cos(angle / 2), np.sin(angle / 2) * np.asarray(axis)]


def complex_product(a, b):
    m = ck.cpu_multiply
    return m(a.real, b.real) - m(a.imag, b.imag) + 1j * (m(a.real, b.imag) + m(a.imag, b.real))


def boost_spin(axis, rapidity):
    return np.r_[np.cosh(rapidity / 2), 1j * np.sinh(rapidity / 2) * np.asarray(axis)]


def lorentz(q):
    dagger = ck.conjugate(q.conj())
    basis = np.eye(4, dtype=complex)
    basis[1:] *= 1j
    return np.column_stack(
        [complex_product(complex_product(q, v), dagger) / [1, 1j, 1j, 1j] for v in basis]
    )
