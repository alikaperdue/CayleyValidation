# SPDX-License-Identifier: Apache-2.0
"""Spherical coordinates and finite quaternion group fixtures for Chapters 25–28."""

from itertools import combinations, product

import CayleyKernel as ck
import numpy as np

from tests.support.quaternion_spin import axial

GOLDEN = (1 + np.sqrt(5)) / 2
ONE, UNIT_I = np.eye(4)[:2]
Z = np.eye(3)[2]


def vertices(kind):
    if kind == "E6":
        values = np.array([v for v in product([-1, 1], repeat=3) if np.prod(v) == -1])
    elif kind == "E7":
        values = np.concatenate([np.eye(3), -np.eye(3)])
    else:
        values = np.array(
            [
                np.roll([a, b * GOLDEN, 0], k)
                for k in range(3)
                for a, b in product([-1, 1], repeat=2)
            ]
        )
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def centers(v, faces):
    edges = sorted({tuple(sorted(edge)) for face in faces for edge in combinations(face, 2)})
    points = []
    for indices in (edges, faces):
        sums = np.sum(v[np.array(indices)], axis=1)
        points.append(sums / np.linalg.norm(sums, axis=1, keepdims=True))
    return points


def triangular_faces(v):
    pairs = list(combinations(range(len(v)), 2))
    chord = min(np.linalg.norm(v[i] - v[j]) for i, j in pairs)
    edges = {pair for pair in pairs if np.isclose(np.linalg.norm(v[pair[0]] - v[pair[1]]), chord)}
    return [
        tri
        for tri in combinations(range(len(v)), 3)
        if all(e in edges for e in combinations(tri, 2))
    ]


def presentation(kind, n=5):
    if kind == "A":
        return [axial(Z, 2 * np.pi / n)], [n], 2 * n
    if kind == "D":
        return [axial(Z, 2 * np.pi / n), UNIT_I], [n, 2], 4 * n
    if kind == "E6":
        return [np.array([1, 1, -1, 1]) / 2, UNIT_I, np.full(4, 0.5)], [3, 2, 3], 24
    if kind == "E7":
        return (
            [
                np.array([1, 1, 0, 0]) / np.sqrt(2),
                np.array([0, 1, 1, 0]) / np.sqrt(2),
                np.full(4, 0.5),
            ],
            [4, 2, 3],
            48,
        )
    phi = GOLDEN
    return (
        [
            np.array([phi, 1 / phi, 1, 0]) / 2,
            np.array([0, 1 / phi, phi, 1]) / 2,
            np.full(4, 0.5),
        ],
        [5, 2, 3],
        120,
    )


def quaternion_group(generators, maximum):
    """Enumerate signed lifts under right multiplication, with a finite guard."""
    group = [ONE]
    for q in group:
        for gen in generators:
            candidate = ck.cpu_multiply(q, gen)
            if np.min(np.linalg.norm(group - candidate, axis=1)) > 1e-10:
                group.append(candidate)
                if len(group) > maximum:
                    raise AssertionError("generated more lifts than expected")
    return np.array(group)
