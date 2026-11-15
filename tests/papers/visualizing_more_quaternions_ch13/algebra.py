# SPDX-License-Identifier: Apache-2.0
"""CayleyKernel rotation constructions and independent matrix alignment."""

from itertools import combinations

import CayleyKernel as ck
import numpy as np


def action(left, right, *, imaginary=True, multiply=ck.cpu_multiply):
    """Columns of x -> (left * x) * conjugate(right), with fixed bracketing."""
    start = int(imaginary)
    basis = np.eye(len(left))[start:]
    conjugate = ck.conjugate(right)
    return np.column_stack([multiply(multiply(left, x), conjugate)[start:] for x in basis])


def quadratic_decoder(dimension):
    """Symmetric coefficient tensor mapping qq^T to a sandwich matrix."""
    basis = np.eye(dimension)
    if dimension == 2:
        columns = [
            ck.cpu_multiply(ck.cpu_multiply(a, b), x) for a in basis for b in basis for x in basis
        ]
        terms = np.array(columns).reshape(2, 2, 2, 2).swapaxes(-1, -2)
    else:
        terms = np.array([[action(a, b) for b in basis] for a in basis])
    return (terms + terms.swapaxes(0, 1)) / 2


def decode(projector, decoder):
    return np.einsum("...ij,ijab->...ab", projector, decoder)


def projector(q):
    return q[..., :, None] * q[..., None, :]


def unit_samples(rng, count, dimension):
    q = rng.normal(size=(count, dimension))
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def procrustes(covariance):
    """Optimize tr(R E) over SO(d), for E = X @ U.T."""
    left, _, right = np.linalg.svd(np.swapaxes(covariance, -1, -2))
    left[..., :, -1] *= np.linalg.det(left @ right)[..., None]
    return left @ right


def quadratic_alignment(covariance, decoder):
    score = np.einsum("ijab,...ba->...ij", decoder, covariance)
    values, vectors = np.linalg.eigh(score)
    q = vectors[..., :, -1]
    return decode(projector(q), decoder), values, q


def quaternion_pair_decoder():
    basis = np.eye(4)
    return np.array([[action(a, b, imaginary=False) for b in basis] for a in basis])


def pair_alignment(covariance, decoder):
    score = np.einsum("ijab,...ba->...ij", decoder, covariance)
    left, values, right = np.linalg.svd(score)
    pair = left[..., :, 0, None] * right[..., None, 0, :]
    return decode(pair, decoder), values


def octonion_projector(rotation):
    symmetric = (rotation + rotation.T) / 2
    scalar_squared = (np.trace(symmetric) + 5) / 12
    imaginary_outer = (symmetric - (2 * scalar_squared - 1) * np.eye(7)) / 2
    basis = np.eye(8)[1:]
    cross = np.array([np.column_stack([ck.cpu_multiply(a, b)[1:] for b in basis]) for a in basis])
    mixed = np.einsum("ijk,jk->i", cross, (rotation - rotation.T) / 2) / 12
    return np.block(
        [[np.array([[scalar_squared]]), mixed[None, :]], [mixed[:, None], imaginary_outer]]
    )


def norm_certificate(dimension):
    identity = np.eye(dimension, dtype=np.int64)
    operators = np.zeros((dimension, dimension, dimension), dtype=np.int64)
    for i in range(dimension):
        for j in range(dimension):
            label = ck.basis(i + 1, j + 1)
            operators[i, abs(label) - 1, j] = 1 if label > 0 else -1

    failed_squares = [i for i, op in enumerate(operators) if np.any(op.T @ op != identity)]
    failed_pairs = []
    first_mixed_entry = None
    for i, j in combinations(range(dimension), 2):
        coefficient = operators[i].T @ operators[j]
        coefficient += coefficient.T.copy()
        if np.any(coefficient):
            failed_pairs.append([i, j])
            if first_mixed_entry is None:
                row, column = map(int, np.argwhere(coefficient)[0])
                first_mixed_entry = [i, j, row, column, int(coefficient[row, column])]
    return {
        "dimension": dimension,
        "failed_squares": failed_squares,
        "failed_pairs": failed_pairs,
        "first_mixed_entry": first_mixed_entry,
    }
