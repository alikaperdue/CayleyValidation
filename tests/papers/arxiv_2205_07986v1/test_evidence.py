"""Published evidence integrity and interpretation; no experiments are executed."""

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from .review import audit, check_manifest, key, load
from .review_retry import MODULE, audit_retry, read_rows

pytestmark = pytest.mark.cpu
PACK = Path(__file__).resolve().parents[3] / "docs/papers/2205.07986v1/results/reviewed-v1"
RETRY = PACK.parent / "fp32-retry-v1"


def test_public_checksums_sources_completeness_and_pairing():
    check_manifest(PACK)
    review = load(PACK / "review.json")
    reports, rows = {}, {}
    for name in ("cpu-f64", "gpu-f64", "gpu-f32"):
        reports[name] = load(PACK / name / "report.json")
        rows[name] = [
            json.loads(line)
            for line in (PACK / name / "measurements.jsonl").read_text().splitlines()
        ]
        audit(reports[name], rows[name])
        assert (
            hashlib.sha256((PACK / name / "report.json").read_bytes()).hexdigest()
            == review["original_checksums"][name]["report_sha256"]
        )
        assert load(PACK / name / "failures.json") == []
    assert [len(rows[n]) for n in ("cpu-f64", "gpu-f64", "gpu-f32")] == [177, 96, 0]
    assert reports["gpu-f32"]["status"] == "error"
    assert not review["fp32_measurements_available"]
    assert len({r["provenance"]["source_id"] for r in reports.values()}) == 1
    cpu = {key(row): row for row in rows["cpu-f64"] if row["case"].startswith("E6")}
    for row in rows["gpu-f64"]:
        assert cpu[key(row)]["input_sha256"] == row["input_sha256"]
        assert cpu[key(row)]["rounded_input_sha256"] == row["rounded_input_sha256"]
    for logical, checksum in review["archived_executable_sources"].items():
        assert hashlib.sha256((PACK / "source" / logical).read_bytes()).hexdigest() == checksum
        assert checksum == reports["cpu-f64"]["provenance"]["files"][logical]


def test_audit_rejects_missing_case_and_false_discrepancy_pass():
    report = load(PACK / "cpu-f64/report.json")
    rows = [
        json.loads(line) for line in (PACK / "cpu-f64/measurements.jsonl").read_text().splitlines()
    ]
    changed = copy.deepcopy(report)
    changed["records"] -= 1
    with pytest.raises(AssertionError):
        audit(changed, rows[:-1])
    changed_rows = copy.deepcopy(rows)
    discrepancy = next(
        row for row in changed_rows if row["classification"] == "discrepancy_regression"
    )
    discrepancy["mismatches"] = 0
    with pytest.raises(AssertionError):
        audit(report, changed_rows)


def retry_data():
    return (
        load(RETRY / "report.json"),
        read_rows(RETRY),
        load(PACK / "cpu-f64/report.json"),
        read_rows(PACK / "cpu-f64"),
        load(PACK / "gpu-f64/report.json"),
        read_rows(PACK / "gpu-f64"),
        (PACK / "source" / (MODULE + "experiments.py")).read_bytes(),
        (RETRY / "source" / (MODULE + "experiments.py")).read_bytes(),
    )


def test_fp32_retry_checksums_sources_and_precision_pairing():
    check_manifest(RETRY)
    subprocess.run(
        [sys.executable, str(RETRY / "reviewer/review_retry.py"), "--help"],
        check=True,
        capture_output=True,
    )
    check_manifest(RETRY)  # A standalone audit must not create cache files in public evidence.
    review = load(RETRY / "review.json")
    assert (
        review["baseline_manifest_sha256"]
        == hashlib.sha256((PACK / "SHA256SUMS").read_bytes()).hexdigest()
    )
    data = retry_data()
    assert audit_retry(*data) == review["source_bridge"]
    assert len(data[1]) == data[0]["records"] == 96
    assert data[0]["status"] == "complete" and data[0]["failed_records"] == 0
    assert load(RETRY / "failures.json") == []
    for logical, checksum in review["archived_executable_sources"].items():
        assert hashlib.sha256((RETRY / "source" / logical).read_bytes()).hexdigest() == checksum
        assert checksum == data[0]["provenance"]["files"][logical]


def test_retry_bridge_rejects_input_or_scientific_source_changes():
    data = list(retry_data())
    rows = copy.deepcopy(data[1])
    rows[0]["input_sha256"] = "0" * 64
    with pytest.raises(AssertionError):
        audit_retry(data[0], rows, *data[2:])
    changed_report = copy.deepcopy(data[0])
    changed_code = data[-1] + b"\n# unreviewed scientific source edit\n"
    changed_report["provenance"]["files"][MODULE + "experiments.py"] = hashlib.sha256(
        changed_code
    ).hexdigest()
    with pytest.raises(AssertionError):
        audit_retry(changed_report, *data[1:-1], changed_code)
