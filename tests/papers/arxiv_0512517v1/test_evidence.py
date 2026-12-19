# SPDX-License-Identifier: Apache-2.0
"""Replay published mathematical counterexamples and preserve FP32 limitations."""

import json

import pytest

from .review import verify
from .run import ROOT


@pytest.mark.cpu
def test_published_exact_witnesses_and_report_consistency():
    evidence = ROOT / "docs/papers/0512517v1/results/reviewed-2026-12-10"
    result = verify(evidence)
    assert result["checks_per_run"] == 359
    assert result["false_scientific_checks_per_run"] == 6
    assert result["numerical_nullity_differences"] == [
        {
            "case": "stiefel",
            "dimension": 32,
            "sample": 3,
            "measurement_path": "rank",
            "cpu_f64": 0,
            "gpu_f32": 4,
        }
    ]
    exact = json.loads((evidence / "analysis.json").read_text())["exact_replay"]
    assert len(exact["unit_value_counterexamples"]) == 3
    assert all(x["exact_nullity"] == 4 for x in exact["unit_value_counterexamples"])
    assert all(x["exact_nullity"] == 0 for x in exact["stiefel_counterexamples"])
