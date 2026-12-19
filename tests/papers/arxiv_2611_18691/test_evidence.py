# SPDX-License-Identifier: Apache-2.0
"""Integrity checks on reviewed evidence, independent of private raw reports."""

import json
import math
from collections import Counter
from pathlib import Path

import pytest

from .publish_evidence import CASES, RUNS, differences, sha

pytestmark = pytest.mark.cpu
EVIDENCE = (
    Path(__file__).resolve().parents[3] / "docs/papers/2611.18691v1/results/reviewed-2026-11-22"
)


def test_public_evidence_integrity():
    for line in (EVIDENCE / "SHA256SUMS").read_text().splitlines():
        expected, filename = line.split()
        assert sha(EVIDENCE / filename) == expected
    index = json.loads((EVIDENCE / "index.json").read_text())
    assert tuple(r["id"] for r in index["runs"]) == RUNS
    assert index["exporter_sha256"] == sha(Path(__file__).with_name("publish_evidence.py"))
    for run in index["runs"]:
        path = EVIDENCE / run["file"]
        assert sha(path) == run["sha256"]
        report = json.loads(path.read_text())
        assert report["original_report_sha256"] == run["original_report_sha256"]
        assert tuple(c["id"] for c in report["experiments"]) == CASES
        assert all(
            c["status"] == "completed" and all(v["passed"] for v in c["controls"])
            for c in report["experiments"]
        )
        assert "/home/" not in path.read_text() and "/tmp/" not in path.read_text()


def test_character_counterexample_certificates():
    certs = json.loads((EVIDENCE / "character-certificates.json").read_text())
    for cert in certs:
        q, a, b = (cert[k] for k in ("Q", "a", "b"))
        counts = Counter((a * x + b * pow(x, -1, q)) % q for x in range(q) if math.gcd(x, q) == 1)
        assert {str(k): v for k, v in counts.items()} == cert["phase_residue_counts"]
    assert certs[0]["phase_residue_counts"] == {"2": 8, "14": 8, "50": 8, "62": 8}
    # Exact histogram yields 16(cos(pi/16)+sin(pi/16)); see Findings for strict proof.
    assert 16 * (math.cos(math.pi / 16) + math.sin(math.pi / 16)) > certs[0]["printed_bound"]


def test_precision_comparison_excludes_changed_domains():
    assert (
        differences({"excluded_near_poles": [], "norm": 2}, {"excluded_near_poles": [1], "norm": 3})
        == []
    )
    assert differences({"tolerance": 1, "value": 2}, {"tolerance": 2, "value": 2}) == [
        {"path": "/value", "absolute_difference": 0}
    ]
