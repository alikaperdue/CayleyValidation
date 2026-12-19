# SPDX-License-Identifier: Apache-2.0
"""Integrity and falsification checks for the published scientific evidence."""

import copy
import json
from pathlib import Path

import pytest

from .review import RUNS, sha, validate_report

pytestmark = pytest.mark.cpu
EVIDENCE = Path(__file__).resolve().parents[3] / "docs/papers/2611.20105v1/results"


def test_public_evidence_checksums_and_audit_source():
    entries = [line.split() for line in (EVIDENCE / "SHA256SUMS").read_text().splitlines()]
    assert {name for _, name in entries} == {name + ".json" for name in RUNS} | {"audit.json"}
    for expected, name in entries:
        assert sha(EVIDENCE / name) == expected
    audit = json.loads((EVIDENCE / "audit.json").read_text())
    assert audit["status"] == "verified"
    assert audit["reviewer_source_sha256"] == sha(Path(__file__).with_name("review.py"))
    assert audit["gpu_product_count_each"] == 5962
    for name in RUNS:
        evidence = json.loads((EVIDENCE / (name + ".json")).read_text())
        assert evidence["source_report_sha256"] == audit["source_report_sha256"][name]


@pytest.mark.parametrize("name", RUNS)
def test_published_report_completeness(name):
    report = json.loads((EVIDENCE / (name + ".json")).read_text())
    validate_report(report, name)
    if name.startswith("gpu"):
        cpu = json.loads((EVIDENCE / "cpu-main.json").read_text())
        assert report["levels"] == cpu["levels"]
        assert all(r["residual_scaled"] == 0 for r in report["gpu_replays"])


@pytest.mark.parametrize("damage", ["missing_batch", "bad_tolerance", "wrong_samples"])
def test_report_audit_rejects_incomplete_or_changed_measurements(damage):
    report = copy.deepcopy(json.loads((EVIDENCE / "gpu-f32.json").read_text()))
    if damage == "missing_batch":
        report["gpu_replays"].pop()
    elif damage == "bad_tolerance":
        report["gpu_replays"][0]["tolerance_scaled"] *= 2
    else:
        report["parameters"]["samples"] += 1
    with pytest.raises(ValueError):
        validate_report(report, "gpu-f32")
