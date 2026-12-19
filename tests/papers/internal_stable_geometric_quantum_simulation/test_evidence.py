# SPDX-License-Identifier: Apache-2.0
"""Audit immutable reviewed evidence, without GPU execution or private raw reports."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from . import review

pytestmark = pytest.mark.cpu
PACK = (
    Path(__file__).resolve().parents[3]
    / "docs/papers/Stable Geometric Quantum Simulation/results/reviewed-v1"
)


def load(name):
    return json.loads((PACK / (name + ".json")).read_text())


def as_report(extract):
    return {**extract, "state": "passed", "failures": []}


def test_public_manifest_and_archived_sources():
    listed = set()
    for line in (PACK / "SHA256SUMS").read_text().splitlines():
        sha, label = line.split("  ", 1)
        file = (PACK / label).resolve()
        assert file.is_relative_to(PACK.resolve())
        assert review.digest(file) == sha
        listed.add(label)
    assert listed == {
        p.relative_to(PACK).as_posix()
        for p in PACK.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS"
    }
    baseline = load("cpu-f64-r1")
    for file in (PACK / "source").rglob("*"):
        if file.is_file():
            assert (
                review.digest(file)
                == baseline["provenance"]["source_sha256"][
                    file.relative_to(PACK / "source").as_posix()
                ]
            )
    assert review.digest(PACK / "review.py") == load("review")["analysis_source_sha256"]


@pytest.mark.parametrize("name", review.RUNS)
def test_reviewed_case_completeness_and_regenerated_inputs(name):
    extract = load(name)
    result = review.verify_report(as_report(extract), name)
    saved = load("review")["runs"][name]
    assert result["top_level_rows"] == saved["top_level_rows"]
    assert result["regenerated_input_hashes"] == saved["regenerated_input_hashes"]
    raw = json.dumps(extract)
    assert all(
        x not in raw for x in ("/home/", "/tmp/", "PYTHONPATH", "elapsed_seconds", "hostname")
    )
    assert extract["source_report_sha256"] == saved["source_report_sha256"]


def test_threshold_replay_handles_blas_rounding_but_rejects_changed_hash(monkeypatch):
    extract = load("gpu-threshold-f64-r1")
    row = next(r for r in extract["cases"][0]["rows"] if r["ensemble"] == "orthonormal")
    p = extract["parameters"]
    native_dot = np.dot

    def rounded_dot(a, b):
        return np.nextafter(native_dot(a, b), np.inf)

    monkeypatch.setattr(np, "dot", rounded_dot)
    assert (
        review._input_digest("dense", row, p["seed"], row["trial"], np.dot) != row["input_sha256"]
    )
    assert review.verify_inputs("dense", row, p) == 1
    with pytest.raises(ValueError, match="input digest mismatch"):
        review.verify_inputs("dense", {**row, "input_sha256": "0" * 64}, p)


def test_pairing_and_precision_comparisons():
    baseline = load("cpu-f64-r1")
    saved = load("review")
    for name in review.RUNS[1:3]:
        assert review.paired_comparison(baseline, load(name)) == saved["comparisons_to_cpu"][name]
    assert all(
        x == 0
        for x in saved["comparisons_to_cpu"]["gpu-f64-r2"][
            "maximum_absolute_measurement_difference_by_case"
        ].values()
    )
    assert review.summaries({name: load(name) for name in review.RUNS}) == saved["dense_statistics"]


def test_review_rejects_missing_trial_even_with_adjusted_stored_count():
    report = as_report(load("cpu-f64-r1"))
    report["cases"][0]["rows"].pop()
    report["cases"][0]["expected_rows"] -= 1
    with pytest.raises(ValueError, match="row count mismatch"):
        review.verify_report(report, "cpu-f64-r1")


def test_review_rejects_changed_input_and_claim_target():
    report = as_report(load("cpu-f64-r1"))
    wrong_input = copy.deepcopy(report)
    wrong_input["cases"][0]["rows"][0]["input_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="input digest mismatch"):
        review.verify_report(wrong_input, "cpu-f64-r1")
    report["cases"][0]["rows"][0]["associator_gap"]["target"] = 0
    with pytest.raises(ValueError, match="claim residual mismatch"):
        review.verify_report(report, "cpu-f64-r1")
