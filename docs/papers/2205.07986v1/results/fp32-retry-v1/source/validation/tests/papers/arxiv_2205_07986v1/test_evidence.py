"""Published evidence integrity and interpretation; no experiments are executed."""

import copy
import hashlib
import json
from pathlib import Path

import pytest

from .review import audit, check_manifest, key, load

pytestmark = pytest.mark.cpu
PACK = Path(__file__).resolve().parents[3] / "docs/papers/2205.07986v1/results/reviewed-v1"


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
