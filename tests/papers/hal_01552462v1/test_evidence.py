# SPDX-License-Identifier: Apache-2.0
"""Validate public evidence and reject incomplete or altered measurements."""

import copy
import json

import pytest

from .review import PACK, audit_pack, audit_pairing, audit_report

pytestmark = pytest.mark.cpu


def test_public_evidence_hashes_sources_measurements_and_pairing():
    reviewed = audit_pack()
    assert set(reviewed) == {"cpu-fp64", "gpu-fp64", "gpu-fp32", "preparation-cpu-wide"}
    assert reviewed["gpu-fp64"]["compiled_gpu_calls"] == 72
    assert reviewed["gpu-fp32"]["max_residual_outside_input_rounding"] == 0
    assert reviewed["preparation-cpu-wide"]["outer_workloads"] == 34


def test_review_rejects_missing_trials_changed_residuals_and_unpaired_sources():
    r = json.loads((PACK / "cpu-fp64.json").read_text())
    altered = copy.deepcopy(r)
    altered["cases"][0]["trials"].pop()
    with pytest.raises(ValueError, match="trial completeness"):
        audit_report(altered)
    altered = copy.deepcopy(r)
    altered["cases"][0]["trials"][0]["methods"][0]["comparison"]["tolerance"] *= 2
    with pytest.raises(ValueError, match="residual/tolerance mismatch"):
        audit_report(altered)
    reports = {
        name: json.loads((PACK / f"{name}.json").read_text())
        for name in ("cpu-fp64", "gpu-fp64", "gpu-fp32")
    }
    reports["gpu-fp64"]["provenance"]["kernel"]["head"] = "unpaired"
    with pytest.raises(ValueError, match="source identity differs"):
        audit_pairing(reports)
