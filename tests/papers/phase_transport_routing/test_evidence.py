# SPDX-License-Identifier: Apache-2.0
"""Integrity and reproducibility checks for the reviewed public campaign."""

import hashlib
import json
from pathlib import Path

import pytest

from .review import TAGS, audit, compare, summarize

pytestmark = pytest.mark.cpu
PACK = (
    Path(__file__).resolve().parents[3]
    / "docs/papers/Phase-Transport Operational Routing/results/reviewed-20261212"
)
ORIGINAL_HASHES = {
    "cpu-f64": "1afd892b93f457b0cf4bff175ffc34d41ab98dab45a1de7b4ae63264dba872b3",
    "gpu-f64": "85056e832a048f5d7daef3771566e42198b103e15e27cd624e4a21cf8aa52688",
    "gpu-f32": "a2097c6814b77e89637f23773c782bd0dfc63a3c676265da759dd5e63be0a327",
}


def read(name):
    return json.loads((PACK / name).read_text())


def test_public_evidence_checksums_and_measured_source_snapshots():
    listed = set()
    for line in (PACK / "SHA256SUMS").read_text().splitlines():
        digest, relative = line.split("  ", 1)
        path = (PACK / relative).resolve()
        assert path.is_relative_to(PACK.resolve())
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        listed.add(relative)
    assert listed == {
        p.relative_to(PACK).as_posix()
        for p in PACK.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS"
    }
    manifest = read("audit.json")
    assert manifest["original_report_sha256"] == ORIGINAL_HASHES
    assert (
        hashlib.sha256((PACK / "review-source/review.py").read_bytes()).hexdigest()
        == manifest["review_tool_sha256"]
    )
    for label, digest in manifest["source_snapshot_sha256"].items():
        assert hashlib.sha256((PACK / "source" / label).read_bytes()).hexdigest() == digest


def test_reviewed_rows_audits_pairing_and_aggregates():
    manifest, summary = read("audit.json"), read("summary.json")
    reports = {tag: read(f"{tag}.json") for tag in TAGS}
    for tag, report in reports.items():
        assert report["original_report_sha256"] == ORIGINAL_HASHES[tag]
        assert audit(report, tag) == manifest["audits"][tag]
        assert summarize(report) == summary[tag]
        assert "elapsed_seconds" not in report
        assert "/home/" not in json.dumps(report)
    assert (
        compare(reports["cpu-f64"], reports["gpu-f64"])
        == manifest["paired_comparisons"]["cpu_f64_vs_gpu_f64"]
    )
    assert (
        compare(reports["gpu-f64"], reports["gpu-f32"])
        == manifest["paired_comparisons"]["gpu_f64_vs_gpu_f32"]
    )


def test_passing_discrepancy_regression_is_not_printed_claim_confirmation():
    report = read("gpu-f64.json")
    certificate = report["cases"][0]["rows"][0]
    assert certificate["checks"]["universal_recovery_counterexample_reproduced"]
    assert certificate["a_times_b"] == {}
    assert certificate["a_squared_times_b"] == {"6": -2, "15": 2}
    rows = report["cases"][1]["rows"]
    full = [r for r in rows if r["kind"] == "full" and r["level"] == 12]
    assert all(r["negative_recovery_residual"] > 0.98 for r in full)
    assert all(r["raw_unbinding_cosine"] < -0.70 for r in full)
