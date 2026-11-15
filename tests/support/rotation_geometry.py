# SPDX-License-Identifier: Apache-2.0
"""CayleyKernel decoders and matrix references for the geometry companions."""

import CayleyKernel as ck
import numpy as np


def sandwich(q):
    """Matrix of x -> (q x) conjugate(q) on imaginary coordinates."""
    m = ck.cpu_multiply
    conjugate = ck.conjugate(q)
    return np.column_stack([m(m(q, v), conjugate)[1:] for v in np.eye(len(q))[1:]])


def quaternion_decoder():
    """Tensor of symmetric coefficients for the homogeneous rotation formula."""
    basis = np.eye(4)
    m = ck.cpu_multiply
    terms = np.array(
        [
            [np.column_stack([m(m(a, v), ck.conjugate(b))[1:] for v in basis[1:]]) for b in basis]
            for a in basis
        ]
    )
    return (terms + terms.swapaxes(0, 1)) / 2


def profile(covariance, decoder):
    """Quadratic form for tr(R(q) E) with source-by-target covariance E."""
    return np.einsum("ijab,ba->ij", decoder, covariance)


def closest_rotation(matrix):
    """Frobenius-nearest proper rotation from a determinant-corrected SVD."""
    left, _, right = np.linalg.svd(matrix)
    left[:, -1] *= np.linalg.det(left @ right)
    return left @ right


def adjugate(matrix):
    """Adjugate by transposed cofactors, including at singular matrices."""
    size = len(matrix)
    return np.array(
        [
            [
                (-1) ** (i + j) * np.linalg.det(np.delete(np.delete(matrix, j, 0), i, 1))
                for j in range(size)
            ]
            for i in range(size)
        ]
    )


def largest_column_unit(matrix):
    column = matrix[:, np.argmax(np.linalg.norm(matrix, axis=0))]
    return column / np.linalg.norm(column)
