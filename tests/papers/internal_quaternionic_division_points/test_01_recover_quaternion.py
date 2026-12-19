# SPDX-License-Identifier: Apache-2.0
"""Exact Rosati-pair reconstruction for the rank-five model in Lemma 2.2."""

import unittest
from fractions import Fraction
from itertools import combinations, product

import CayleyKernel as ck

try:
    import pytest
except ImportError:
    pass
else:
    pytestmark = pytest.mark.cpu

ONE, I, J, K = tuple(tuple(int(row == col) for row in range(4)) for col in range(4))
BASIS = (ONE, I, J, K)

# Columns are the images of 1, i, j, ij under left multiplication,
# derived directly from i^2=2, j^2=3, and ji=-ij.
LEFT_I = ((0, 2, 0, 0), (1, 0, 0, 0), (0, 0, 0, 2), (0, 0, 1, 0))
LEFT_J = ((0, 0, 3, 0), (0, 0, 0, -3), (1, 0, 0, 0), (0, -1, 0, 0))


def transpose(matrix):
    return tuple(zip(*matrix))


def matmul(left, right):
    columns = transpose(right)
    return tuple(tuple(sum(a * b for a, b in zip(row, col)) for col in columns) for row in left)


def conjugate(x):
    scalar, *pure = x
    return (scalar, *(-coefficient for coefficient in pure))


class RosatiPairReconstruction(unittest.TestCase):
    def test_recovers_indefinite_division_symbol(self):
        # The CD sign convention determines where the ordered product ij lands.
        labels = (1, 2, 3, ck.basis(2, 3))
        decoded = {abs(label): (index, label > 0) for index, label in enumerate(labels)}
        products = tuple(ck.basis_many(product(labels, repeat=2)))

        def multiply(x, y):
            result = [0] * 4
            for (row, col), label in zip(product(range(4), repeat=2), products):
                index, positive = decoded[abs(label)]
                sign = 1 if (label > 0) == positive else -1
                overlap = row & col
                # Replace the CD generator squares -1 with 2 and 3.
                weight_i = -2 if overlap & 1 else 1
                weight_j = -3 if overlap & 2 else 1
                result[index] += sign * weight_i * weight_j * x[row] * y[col]
            return tuple(result)

        matrix_basis = (BASIS, LEFT_I, LEFT_J, matmul(LEFT_I, LEFT_J))

        def left_regular(x):
            return tuple(
                tuple(sum(c * matrix[r][s] for c, matrix in zip(x, matrix_basis))
                      for s in range(4))
                for r in range(4)
            )

        def rosati(x):
            k_inverse = (0, 0, 0, Fraction(-1, 6))
            return multiply(multiply(k_inverse, conjugate(x)), K)

        def pairing(x, y):
            xy = matmul(left_regular(x), left_regular(y))
            return Fraction(sum(xy[i][i] for i in range(4)), 4)

        # Evaluation at 1 sends the four action matrices to the standard basis.
        self.assertEqual(tuple(transpose(matrix)[0] for matrix in matrix_basis), BASIS)

        # Solve the Rosati fixed space from its four signed eigenvectors.
        eigenvalues = tuple(rosati(x)[i] for i, x in enumerate(BASIS))
        self.assertEqual(eigenvalues, (1, 1, 1, -1))
        for x, eigenvalue in zip(BASIS, eigenvalues):
            self.assertEqual(rosati(x), tuple(eigenvalue * value for value in x))
        self.assertEqual(tuple(pairing(x, ONE) for x in BASIS), (1, 0, 0, 0))

        psi = tuple(
            tuple(2 * multiply(multiply(conjugate(x), K), y)[0] for y in BASIS)
            for x in BASIS
        )
        self.assertEqual(
            psi, ((0, 0, 0, -12), (0, 0, -12, 0), (0, 12, 0, 0), (12, 0, 0, 0))
        )
        u, v = (0, 1, 1, 0), (0, 2, -1, 0)
        samples = (*BASIS, u, v, (Fraction(2, 3), Fraction(-1, 2), 2, 1))
        for x in samples:
            matrix = left_regular(x)
            self.assertEqual(matmul(transpose(matrix), psi), matmul(psi, left_regular(rosati(x))))
            for y in samples:
                self.assertEqual(
                    left_regular(multiply(x, y)), matmul(matrix, left_regular(y)), (x, y)
                )

        self.assertEqual(multiply(u, v), (1, 0, 0, -3))
        self.assertEqual(multiply(v, u), (1, 0, 0, 3))
        gram = tuple(tuple(pairing(x, y) for y in (u, v)) for x in (u, v))
        self.assertEqual(gram, ((5, 1), (1, 11)))
        self.assertEqual(gram[0][0] * gram[1][1] - gram[0][1] ** 2, 54)

        w = tuple(y - gram[0][1] / gram[0][0] * x for x, y in zip(u, v))
        self.assertEqual(w, (0, Fraction(9, 5), Fraction(-6, 5), 0))
        self.assertEqual(multiply(u, u), (5, 0, 0, 0))
        self.assertEqual(multiply(w, w), (Fraction(54, 5), 0, 0, 0))
        self.assertEqual(multiply(u, w), (0, 0, 0, -3))
        self.assertEqual(multiply(w, u), (0, 0, 0, 3))

        # A primitive 3-adic norm-zero vector would satisfy
        # x0^2 - 2*x1^2 = 3*(x2^2 - 2*x3^2). The first pair must vanish
        # modulo 3, so dividing by 3 forces the same for the second pair.
        norm_zeros_mod_3 = [(s, t) for s, t in product(range(3), repeat=2)
                            if (s * s - 2 * t * t) % 3 == 0]
        self.assertEqual(norm_zeros_mod_3, [(0, 0)])
        norm_diagonal = (1, -2, -3, 6)
        for x, value in zip(BASIS, norm_diagonal):
            self.assertEqual(multiply(x, conjugate(x)), (value, 0, 0, 0))
        for (x, x_norm), (y, y_norm) in combinations(zip(BASIS, norm_diagonal), 2):
            pair_sum = tuple(a + b for a, b in zip(x, y))
            self.assertEqual(multiply(pair_sum, conjugate(pair_sum)), (x_norm + y_norm, 0, 0, 0))

        # Over R the normalized generator i/sqrt(2) squares to 1.
        real_i = ((1, 0), (0, -1))
        real_j = ((0, 3), (1, 0))
        real_k = matmul(real_i, real_j)
        self.assertEqual(matmul(real_i, real_i), ((1, 0), (0, 1)))
        self.assertEqual(matmul(real_j, real_j), ((3, 0), (0, 3)))
        self.assertEqual(matmul(real_j, real_i), tuple(tuple(-v for v in row) for row in real_k))
        # The diagonal basis (1, real_i) has determinant -2; the two
        # off-diagonal generators span by the nonzero determinant -6.
        self.assertEqual(
            real_j[0][1] * real_k[1][0] - real_k[0][1] * real_j[1][0], -6
        )

        print(f"CayleyKernel CPU backend: {ck.cpu_backend()}")
        print("Rosati fixed basis: 1, i, j; trace-free basis: i, j")
        print("Gram: [[5, 1], [1, 11]], determinant 54; recovered symbol: (5, 54/5)")
        print(f"Regular-representation comparisons: {len(samples)**2}")
        print("Local checks: norm anisotropic over Q_3; algebra split over R")
