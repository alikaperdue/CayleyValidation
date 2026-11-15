# SPDX-License-Identifier: Apache-2.0
"""Replay chapter and extension actions through the compiled CUDA/C++ path."""

import CayleyKernel as ck
import numpy as np
import pytest
from numpy.testing import assert_allclose

from .algebra import action, unit_samples


@pytest.mark.parametrize("dimension", [4, 8, 16])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cuda_sandwich_parity(gpu_kernel, dimension, dtype):
    rng = np.random.default_rng(13)
    q = unit_samples(rng, 32, dimension).astype(dtype)
    if dimension == 16:
        q[0] = 0
        q[0, [3, 10]] = 1 / np.sqrt(2)
    x = gpu_kernel.asarray(np.eye(dimension, dtype=dtype)[1:])
    left = gpu_kernel.asarray(q[:, None, :])
    right = gpu_kernel.asarray(ck.conjugate(q)[:, None, :])
    result = ck.multiply(ck.multiply(left, x), right).get().swapaxes(-1, -2)
    expected = np.array([action(a, a, imaginary=False)[:, 1:] for a in q])
    tolerance = 3e-6 if dtype == np.float32 else 2e-12
    assert_allclose(result, expected, atol=tolerance, rtol=tolerance)
