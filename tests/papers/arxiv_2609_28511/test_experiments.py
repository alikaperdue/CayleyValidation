# SPDX-License-Identifier: Apache-2.0
"""Pytest entry points; use run.py to save all research metrics and provenance."""

import pytest

from .experiments import EXPERIMENTS, Engine


@pytest.mark.cpu
@pytest.mark.parametrize("name", EXPERIMENTS)
def test_cpu_paper_experiment(name):
    EXPERIMENTS[name](Engine("cpu"), 260928511, 8, [5, 9])


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("name", EXPERIMENTS)
def test_gpu_paper_experiment(name, dtype, gpu_kernel):
    EXPERIMENTS[name](Engine("gpu", dtype), 260928511, 8, [5, 9])
