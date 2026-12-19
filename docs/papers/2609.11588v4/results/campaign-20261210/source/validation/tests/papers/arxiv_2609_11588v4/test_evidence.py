# SPDX-License-Identifier: Apache-2.0
"""Audit published scientific extracts without original local reports or a GPU."""

import copy
import hashlib
import json
from pathlib import Path

import pytest

from . import review

pytestmark = pytest.mark.cpu
EVIDENCE = Path(__file__).resolve().parents[3] / "docs/papers/2609.11588v4/results"


def read_public():
    return json.loads((EVIDENCE / "measurements.json").read_text())


def write_raw_fixture(tmp_path, report):
    directory = tmp_path / "run"
    directory.mkdir()
    (directory / "report.json").write_text(json.dumps(report))
    (directory / "measurements.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in report["records"])
    )
    (directory / "SHA256SUMS").write_text(
        "".join(
            f"{review.sha(directory / name)}  {name}\n"
            for name in ("report.json", "measurements.jsonl")
        )
    )
    return directory


def full_report():
    public = read_public()
    report = copy.deepcopy(public["runs"]["cpu-float64"])
    report.update(
        schema="cayley-validation/2609.11588v4/1",
        paper_id=public["paper_id"],
        reviewed_pdf_sha256=public["reviewed_pdf_sha256"],
        supplied_pdf_sha256=public["reviewed_pdf_sha256"],
        local_pdf_verified=True,
        complete=True,
        failures=[],
    )
    return report


def test_evidence_hashes_and_recomputed_summaries():
    for line in (EVIDENCE / "SHA256SUMS").read_text().splitlines():
        checksum, name = line.split("  ")
        assert hashlib.sha256((EVIDENCE / name).read_bytes()).hexdigest() == checksum
    public = read_public()
    summary = json.loads((EVIDENCE / "summary.json").read_text())
    assert summary["total_records"] == 4036
    assert summary["device_comparisons"] == 348
    assert public["reviewer_source_sha256"] == review.sha(Path(review.__file__))
    for dtype in review.DTYPES:
        cpu, gpu = public["runs"][f"cpu-{dtype}"], public["runs"][f"gpu-{dtype}"]
        assert summary["by_dtype"][dtype] == review.summarize(cpu, gpu)
        assert {review.identity(row) for row in cpu["records"]} == review.expected_identities(
            cpu["parameters"]
        )
        assert {review.identity(row) for row in gpu["records"]} == review.expected_identities(
            gpu["parameters"]
        )
        assert cpu["records"] == [
            row for row in gpu["records"] if row["case"] != "6_gpu_vs_paper_ql"
        ]


def test_reviewer_accepts_complete_report(tmp_path):
    original = full_report()
    directory = write_raw_fixture(tmp_path, original)
    parsed, checksums = review.load_report(directory)
    assert parsed == original and len(checksums) == 3


@pytest.mark.parametrize("mutation", ["duplicate", "missing", "failed", "jsonl", "checksum"])
def test_reviewer_rejects_invalid_evidence(tmp_path, mutation):
    report = full_report()
    if mutation == "duplicate":
        report["records"].append(report["records"][0])
    elif mutation == "missing":
        report["records"].pop()
    elif mutation == "failed":
        report["records"][0]["passed"] = False
    directory = write_raw_fixture(tmp_path, report)
    if mutation == "jsonl":
        (directory / "measurements.jsonl").write_text("")
        (directory / "SHA256SUMS").write_text(
            "".join(
                f"{review.sha(directory / name)}  {name}\n"
                for name in ("report.json", "measurements.jsonl")
            )
        )
    elif mutation == "checksum":
        with (directory / "report.json").open("a") as stream:
            stream.write(" ")
    with pytest.raises(ValueError):
        review.load_report(directory)


def test_publication_removes_timings_and_rejects_nonfinite():
    assert review.sanitized(
        {"host_ql_seconds": 0.1, "metric": {"gpu_seconds": 2.0, "eta": 1.5}}
    ) == {"metric": {"eta": 1.5}}
    with pytest.raises(ValueError):
        review.sanitized({"residual": float("nan")})
