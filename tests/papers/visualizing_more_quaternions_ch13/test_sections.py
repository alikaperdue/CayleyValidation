# SPDX-License-Identifier: Apache-2.0
"""Deterministic checks of Chapter 13 and its higher-dimensional extensions."""

import unittest

import CayleyKernel as ck
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from .algebra import (
    action,
    decode,
    norm_certificate,
    octonion_projector,
    pair_alignment,
    procrustes,
    projector,
    quadratic_alignment,
    quadratic_decoder,
    quaternion_pair_decoder,
    unit_samples,
)

try:
    import pytest
except ImportError:
    pass
else:
    pytestmark = pytest.mark.cpu

SEED = 13
TOL = 2e-12


def assert_rotation(rotation):
    gram = rotation.swapaxes(-1, -2) @ rotation
    assert_allclose(gram, np.broadcast_to(np.eye(rotation.shape[-1]), gram.shape), atol=TOL)
    assert_allclose(np.linalg.det(rotation), 1, atol=TOL)


class Chapter13(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(SEED)

    def test_half_angle_loops_and_hemisphere_seam(self):
        angles = np.linspace(0, 2 * np.pi, 257)
        cos, sin = np.cos(angles / 2), np.sin(angles / 2)
        q2 = np.stack([cos, sin], axis=-1)
        q3 = np.pad(q2, ((0, 0), (0, 2)))
        for q in (q2, q3):
            decoder = quadratic_decoder(q.shape[-1])
            rotations = decode(projector(q), decoder)
            assert_allclose(rotations[0], rotations[-1], atol=TOL)
            assert_allclose(q[0], -q[-1], atol=TOL)
            assert_rotation(rotations)
            canonical = np.where(q[:, :1] < 0, -q, q)
            assert_array_equal(rotations, decode(projector(canonical), decoder))
            self.assertLess(canonical[127] @ canonical[129], -0.999)
            self.assertLess(np.linalg.norm(rotations[127] - rotations[129]), 0.07)
        expected = np.array(
            [[np.cos(angles), -np.sin(angles)], [np.sin(angles), np.cos(angles)]]
        ).transpose(2, 0, 1)
        assert_allclose(decode(projector(q2), quadratic_decoder(2)), expected, atol=TOL)

    def test_quaternion_labels_and_local_inverse(self):
        q = unit_samples(self.rng, 32, 4)
        rotations = decode(projector(q), quadratic_decoder(4))
        assert_array_equal(rotations, decode(projector(-q), quadratic_decoder(4)))
        prediction = self.rng.normal(size=q.shape)
        label_loss = (
            np.sum((prediction - q) ** 2, axis=1) + np.sum((prediction + q) ** 2, axis=1)
        ) / 2
        assert_allclose(label_loss, 1 + np.sum(prediction**2, axis=1), atol=TOL)
        positive = np.abs(q)
        column = np.argmax(positive, axis=1)
        outer = projector(positive)
        selected = outer[np.arange(len(q)), :, column]
        recovered = selected / np.linalg.norm(selected, axis=-1, keepdims=True)
        assert_allclose(recovered, positive, atol=TOL)

    def test_chapter_adjugate_decoder_and_loss(self):
        q, p = unit_samples(self.rng, 2, 4)
        a, b, c, d = q
        expected = np.array(
            [
                [a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
                [2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b)],
                [2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d],
            ]
        )
        decoder = quadratic_decoder(4)
        outer = projector(q)
        assert_allclose(decode(outer, decoder), expected, atol=TOL)
        assert_allclose(np.linalg.eigvalsh(outer), [0, 0, 0, 1], atol=TOL)
        assert_array_equal(decode(np.eye(4), decoder), np.zeros((3, 3)))
        assert_allclose(decode(outer + np.eye(4), decoder), expected, atol=TOL)
        difference = outer - projector(p)
        assert_allclose(np.sum(decode(difference, decoder) ** 2), 4 * np.sum(difference**2))

    def test_top_eigenvector_sensitivity_at_a_tie(self):
        diagonal = np.diag([0.5, 0.5, 0.0, 0.0])
        decoder = quadratic_decoder(4)
        epsilon = 1e-9
        perturbation = np.diag([epsilon, -epsilon, 0.0, 0.0])
        first = np.linalg.eigh(diagonal + perturbation)[1][:, -1]
        second = np.linalg.eigh(diagonal - perturbation)[1][:, -1]
        self.assertEqual(first @ second, 0.0)
        difference = decode(projector(first) - projector(second), decoder)
        self.assertEqual(np.sum(difference**2), 8.0)

    def test_r6_cross_product_requires_orthonormal_rows(self):
        a, b = np.array([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        assert_array_equal(np.stack([a, b, np.cross(a, b)]), np.diag([2, 1, 2]))
        for epsilon in (1, 1e-4, 1e-8):
            raw = np.array([2.0, epsilon, 0.0])
            first = a / np.linalg.norm(a)
            second = raw - (raw @ first) * first
            second /= np.linalg.norm(second)
            assert_rotation(np.stack([first, second, np.cross(first, second)]))

    def test_noisy_alignment_and_covariance_invariance(self):
        x = self.rng.normal(size=(24, 3, 12))
        x -= x.mean(axis=-1, keepdims=True)
        decoder = quadratic_decoder(4)
        initial = decode(projector(unit_samples(self.rng, len(x), 4)), decoder)
        noise = self.rng.normal(scale=0.2, size=x.shape)
        noise -= noise.mean(axis=-1, keepdims=True)
        target = initial @ x + noise
        covariance = x @ target.swapaxes(-1, -2)
        optimal, eigenvalues, _ = quadratic_alignment(covariance, decoder)
        assert_allclose(optimal, procrustes(covariance), atol=TOL)
        self.assertTrue(np.all(eigenvalues[:, -1] > eigenvalues[:, -2]))
        sse = np.sum((optimal @ x - target) ** 2, axis=(-1, -2))
        assert_allclose(
            sse,
            np.sum(x * x + target * target, axis=(-1, -2))
            - 2 * np.trace(optimal @ covariance, axis1=-2, axis2=-1),
            atol=TOL,
        )
        self.assertTrue(np.all(sse < np.sum(noise**2, axis=(-1, -2))))
        mixing, _ = np.linalg.qr(self.rng.normal(size=(12, 12)))
        assert_allclose((x @ mixing) @ (target @ mixing).swapaxes(-1, -2), covariance, atol=TOL)

    def test_noise_can_cross_positive_chart_boundary(self):
        initial = np.array([1.0, 0.2, 0.001, 0.3])
        initial /= np.linalg.norm(initial)
        optimum = initial * [1, 1, -1, 1]
        decoder = quadratic_decoder(4)
        x = np.column_stack([np.eye(3), -np.eye(3)])
        noise = decode(projector(optimum) - projector(initial), decoder) @ x
        target = decode(projector(initial), decoder) @ x + noise
        rotation, _, q = quadratic_alignment(x @ target.T, decoder)
        assert_allclose(rotation @ x, target, atol=TOL)
        assert_allclose(projector(q), projector(optimum), atol=TOL)
        self.assertLess(np.min(q), 0)
        self.assertGreater(np.max(q), 0)
        self.assertLess(np.linalg.norm(noise), 0.01)

    def test_rank_one_reflection_and_near_ties(self):
        decoder = quadratic_decoder(4)
        for epsilon in (0, 1e-7, 1e-3):
            covariance = np.diag([3.0, epsilon, 0.0])
            rotation, values, _ = quadratic_alignment(covariance, decoder)
            assert_allclose(values[-1] - values[-2], 2 * epsilon, atol=TOL)
            assert_allclose(np.trace(rotation @ covariance), 3 + epsilon, atol=TOL)
        reflection = np.diag([3.0, 2.0, -1.0])
        rotation, _, _ = quadratic_alignment(reflection, decoder)
        assert_rotation(rotation)
        assert_allclose(rotation, procrustes(reflection), atol=TOL)
        assert_allclose(np.trace(rotation @ reflection), 4.0, atol=TOL)

    def test_full_so4_round_trip_and_noisy_optimum(self):
        decoder = quaternion_pair_decoder()
        transform = decoder.reshape(16, 16).T
        assert_array_equal(transform.T @ transform, 4 * np.eye(16))
        matrices = self.rng.normal(size=(32, 4, 4))
        rotations = procrustes(matrices)
        pairs = np.einsum("ijab,...ab->...ij", decoder, rotations) / 4
        singular_values = np.linalg.svd(pairs, compute_uv=False)
        assert_allclose(singular_values, np.tile([1.0, 0.0, 0.0, 0.0], (32, 1)), atol=TOL)
        assert_allclose(decode(pairs, decoder), rotations, atol=TOL)
        aligned, _ = pair_alignment(matrices, decoder)
        assert_allclose(aligned, rotations, atol=TOL)
        a, b = unit_samples(self.rng, 2, 4)
        assert_allclose(action(a, b, imaginary=False), decode(np.outer(a, b), decoder), atol=TOL)
        assert_array_equal(action(a, b, imaginary=False), action(-a, -b, imaginary=False))

    def test_octonion_projector_round_trip_including_half_turn(self):
        decoder = quadratic_decoder(8)
        quaternions = np.vstack([np.eye(8), unit_samples(self.rng, 24, 8)])
        for q in quaternions:
            rotation = action(q, q)
            assert_rotation(rotation)
            assert_allclose(rotation, decode(projector(q), decoder), atol=TOL)
            assert_array_equal(rotation, action(-q, -q))
            assert_allclose(octonion_projector(rotation), projector(q), atol=TOL)

    def test_octonion_alignment_has_a_representation_gap(self):
        q = unit_samples(self.rng, 1, 8)[0]
        x = np.column_stack([np.eye(7), -np.eye(7)])
        decoder = quadratic_decoder(8)
        for generating, expected_sse in [(action(q, q), 0), (np.diag([-1, -1, 1, 1, 1, 1, 1]), 16)]:
            target = generating @ x
            covariance = x @ target.T
            restricted, values, _ = quadratic_alignment(covariance, decoder)
            unrestricted = procrustes(covariance)
            assert_rotation(restricted)
            assert_allclose(np.trace(restricted @ covariance), values[-1], atol=TOL)
            assert_allclose(np.sum((unrestricted @ x - target) ** 2), 0, atol=TOL)
            assert_allclose(np.sum((restricted @ x - target) ** 2), expected_sse, atol=TOL)

    def test_exact_norm_composition_coefficients(self):
        for dimension, expected_failures in [(1, 0), (2, 0), (4, 0), (8, 0), (16, 42)]:
            with self.subTest(dimension=dimension):
                certificate = norm_certificate(dimension)
                self.assertEqual(certificate["failed_squares"], [])
                self.assertEqual(len(certificate["failed_pairs"]), expected_failures)

    def test_octonion_sandwich_is_not_a_homomorphism(self):
        e = np.eye(8)
        ab = ck.cpu_multiply(e[1], e[2])
        assert_array_equal(action(ab, ab) @ e[4, 1:], -e[4, 1:])
        assert_array_equal(action(e[1], e[1]) @ action(e[2], e[2]) @ e[4, 1:], e[4, 1:])

    def test_sedenion_annihilator_and_embedding(self):
        for dimension in (16, 32):
            e = np.eye(dimension)
            a, b = e[3] + e[10], e[6] - e[15]
            assert_array_equal(ck.cpu_multiply(a, b), np.zeros(dimension))
            q = a / np.sqrt(2)
            assert_allclose(ck.cpu_multiply(q, ck.conjugate(q)), e[0], atol=TOL)
            assert_allclose(ck.cpu_multiply(ck.conjugate(q), q), e[0], atol=TOL)
            assert_array_equal(action(q, q) @ b[1:], np.zeros(dimension - 1))
