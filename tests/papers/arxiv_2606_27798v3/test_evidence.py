# SPDX-License-Identifier: Apache-2.0
"""Validate published evidence and reject corrupted scientific measurements."""

import copy
import hashlib
import json
from pathlib import Path

import pytest

from .review import compare_reports, validate_science

pytestmark = pytest.mark.cpu
PACK = Path(__file__).resolve().parents[3] / "docs/papers/2606.27798v3/results/reviewed-v1"


def reports():
    return {
        name: json.loads((PACK / (name + ".json")).read_text())
        for name in ("cpu-f64", "gpu-f64", "gpu-f32")
    }


def test_public_evidence_hashes_and_measured_sources():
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
    data = reports()
    actual = compare_reports(data, source_root=PACK / "source")
    saved = json.loads((PACK / "review.json").read_text())
    assert actual == {k: v for k, v in saved.items() if k != "original_report_sha256"}
    for name, report in data.items():
        assert report["original_report_sha256"] == saved["original_report_sha256"][name]
        for case in report["cases"]:
            value = dict(case)
            digest = value.pop("scientific_sha256")
            assert (
                hashlib.sha256(
                    json.dumps(value, sort_keys=True, allow_nan=False).encode()
                ).hexdigest()
                == digest
            )


@pytest.mark.parametrize("corruption", ["measurement", "candidate", "accepted_set", "rank"])
def test_review_rejects_corrupt_scientific_evidence(corruption):
    report = copy.deepcopy(reports()["cpu-f64"])
    if corruption == "measurement":
        m = report["cases"][0]["rows"][0]["measurements"]["random_anti"]
        m["max_abs"] = m["tolerance"] * 2
    elif corruption == "candidate":
        report["cases"][1]["rows"][0]["candidates"].pop()
    elif corruption == "accepted_set":
        report["cases"][1]["rows"][0]["accepted"].pop()
    else:
        report["cases"][5]["rows"][-1]["nucleus"]["exact_integer_nullity"] = 2
    with pytest.raises(ValueError):
        validate_science(report)
