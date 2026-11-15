# SPDX-License-Identifier: Apache-2.0
import CayleyKernel as ck
import numpy as np
import pytest
from numpy.testing import assert_allclose

from tests.support.quaternion_spin import PAULI, axial, spin
from tests.support.rotation_geometry import sandwich

pytestmark = pytest.mark.cpu


def bloch(state):
    return np.einsum("i,aij,j->a", state.conj(), PAULI, state).real


@pytest.mark.parametrize("polar", [0, 0.7, np.pi])
def test_hopf_phase_fiber_and_rotation_equivariance(polar):
    azimuth = -0.8
    state = np.array([np.cos(polar / 2), np.exp(1j * azimuth) * np.sin(polar / 2)])
    point = np.array(
        [np.cos(azimuth) * np.sin(polar), np.sin(azimuth) * np.sin(polar), np.cos(polar)]
    )
    assert_allclose(bloch(np.exp(0.731j) * state), point, atol=1e-12)
    q = np.full(4, 0.5)
    assert_allclose(bloch(spin(q) @ state), sandwich(q) @ point, atol=1e-12)


def test_hadamard_and_phase_composition_with_phase_restored():
    phi = 0.62
    a = np.array([0, 1, 0, 1]) / np.sqrt(2)
    b = axial(np.eye(3)[2], phi)
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    phase = np.diag([1, np.exp(1j * phi)])
    assert_allclose(1j * spin(a), h, atol=1e-12)
    assert_allclose(np.exp(0.5j * phi) * spin(b), phase, atol=1e-12)
    assert_allclose(1j * np.exp(0.5j * phi) * spin(ck.cpu_multiply(a, b)), h @ phase, atol=1e-12)


@pytest.mark.parametrize("qubits", [1, 2, 3])
def test_density_embedding_norm_and_overlap(qubits):
    dimension = 1 << qubits
    rng = np.random.default_rng(22)
    states = rng.normal(size=(2, dimension)) + 1j * rng.normal(size=(2, dimension))
    states /= np.linalg.norm(states, axis=1, keepdims=True)
    i, j = np.triu_indices(dimension, 1)

    def embed(state):
        rho = np.outer(state, state.conj())
        assert_allclose(rho @ rho, rho, atol=1e-12)
        return np.r_[rho.diagonal().real, np.sqrt(2) * rho[i, j].real, np.sqrt(2) * rho[i, j].imag]

    a, b = states
    assert_allclose(embed(a) @ embed(a), 1)
    assert_allclose(embed(a) @ embed(b), abs(np.vdot(a, b)) ** 2)
    assert_allclose(embed(a), embed(np.exp(1.2j) * a), atol=1e-12)
    if qubits > 1:
        # Coordinate blocks encode qubit amplitudes, while entangled states
        # cannot in general be factored into such independent blocks.
        bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
        assert np.linalg.matrix_rank(bell.reshape(2, 2)) == 2


def test_bloch_azimuth_sign_of_transcribed_state():
    azimuth, polar = 0.7, 1.1
    state = np.array([np.exp(1j * azimuth) * np.cos(polar / 2), np.sin(polar / 2)])
    # The ordinary sigma_y expectation is negative for this placement
    # of the phase. Eq. 22.9 uses the opposite orientation.
    assert_allclose(bloch(state)[1], -np.sin(azimuth) * np.sin(polar))
