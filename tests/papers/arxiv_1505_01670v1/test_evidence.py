# SPDX-License-Identifier: Apache-2.0
"""Integrity and scientific interpretation of the public returned evidence."""

import json
from pathlib import Path

import pytest

from . import review

pytestmark = pytest.mark.cpu
ROOT = Path(__file__).resolve().parents[3]
PACK = ROOT / "docs/papers/1505.01670v1/results/reviewed-v1"


def reports():
    return {name: json.loads((PACK / f"{name}.json").read_text()) for name in review.RUNS}


def test_public_manifest_covers_every_file_and_measured_source():
    listed = set()
    for line in (PACK / "SHA256SUMS").read_text().splitlines():
        expected, relative = line.split("  ", 1)
        path = (PACK / relative).resolve()
        assert path.is_relative_to(PACK.resolve())
        assert review.sha(path) == expected
        assert relative not in listed
        listed.add(relative)
    assert listed == {
        p.relative_to(PACK).as_posix()
        for p in PACK.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS"
    }
    provenance = reports()["cpu-f64"]["provenance"]
    count = 0
    for label, expected in provenance["measured_sha256"].items():
        if label.split("/", 1)[0] not in {
            "campaign",
            "validation",
            "kernel-python",
            "kernel-source",
        }:
            continue
        assert review.sha(PACK / "source" / label) == expected
        if label.startswith("campaign/"):
            assert review.sha(Path(__file__).parent / label.split("/", 1)[1]) == expected
        count += 1
    assert count == 24
    audit = json.loads((PACK / "review.json").read_text())
    assert audit["review_tool_sha256"] == review.sha(review.__file__)


def test_summary_is_derived_from_complete_case_payloads():
    data = reports()
    assert review.summarize(data) == json.loads((PACK / "summary.json").read_text())
    assert data["cpu-f64"]["cases"] == data["gpu-f64"]["cases"]
    for name, r in data.items():
        assert r["state"] == "passed" and len(r["cases"]) == r["expected_cases"] == 22
        assert not r["failures"]
        assert all(c["passed"] for c in r["cases"])
        assert r["precision"]["mantissa_bits"] == (24 if name == "gpu-f32" else 53)
        if name != "cpu-f64":
            assert r["gpu"]["kernel_abi"] == 5
        assert "elapsed_seconds" not in r
        assert "dirty" not in r["provenance"]
        assert str(ROOT) not in json.dumps(r)


def test_passing_reports_preserve_discrepancies_and_numerical_flags():
    summary = json.loads((PACK / "summary.json").read_text())["runs"]
    for name, r in reports().items():
        angle = next(c for c in r["cases"] if c["case"] == "angle_discrepancies")
        q4 = next(m for m in angle["records"] if m["dimension"] == 4 and m["k"] == 4)
        assert q4["regression_passed"] and not q4["printed_power_equation_agrees"]
        assert q4["symbolic_defect_exact"] == "-8"
        assert angle["quaternion_negative_scalar_log_homogeneity_defect"] == -2
        assert summary[name]["literal_root_outside_tolerance"] == 26
        assert summary[name]["literal_root_zero_denominators"] == (20 if name == "gpu-f32" else 10)
        assert summary[name]["sequential_flags"] == (12 if name == "gpu-f32" else 7)
        assert summary[name]["maximum_stable_root_residual"] < (
            1e-6 if name == "gpu-f32" else 1e-14
        )
