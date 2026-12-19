"""Scientific and report-contract checks for this companion."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from .run import Products, enumerate_case, overlap

pytestmark = pytest.mark.cpu


def test_octonion_counts_and_coordinate_intersection():
    counts, intersection = enumerate_case(Products("cpu", "float64"), 3, 8, 257)
    assert [c["idempotents"] for c in counts] == [758, 758]
    assert [c["nilpotents_including_zero"] for c in counts] == [729, 729]
    assert intersection == 297
    assert intersection != 3**3 + 3**2 - 3


def test_partition_counterexample_with_explicit_parentheses():
    result = overlap(Products("cpu", "float64"), 5, 16)
    assert result["certificate_valid"] and result["associator_nonzero"]
    assert any(result["left_(inverse_a)_b"])
    assert not any(result["right_inverse_(ab)"])


def test_report_roundtrip_and_refuse_overwrite(tmp_path):
    output = tmp_path / "fresh"
    command = [
        sys.executable,
        "-m",
        "tests.papers.jcbi_617_0702_2024.run",
        "--mode",
        "cpu",
        "--primes",
        "3",
        "--dimensions",
        "16",
        "--output",
        str(output),
    ]
    first = subprocess.run(command, capture_output=True)
    assert first.returncode == 0, first.stdout
    raw = (output / "report.json").read_bytes()
    report = json.loads(raw)
    assert report["status"] == "complete"
    assert report["provenance"]["source_sha256"]
    assert str(Path.home()) not in raw.decode()
    assert str(tmp_path) not in raw.decode()
    assert subprocess.run(command, capture_output=True).returncode != 0
    assert (output / "report.json").read_bytes() == raw


def test_failed_run_retains_sanitized_report(tmp_path, monkeypatch):
    from . import run

    output = tmp_path / "failed"
    monkeypatch.setattr(sys, "argv", ["run", "--mode", "cpu", "--output", str(output)])

    def fail(args, report):
        report["records"].append({"case": "completed_before_failure"})
        raise RuntimeError("private /home/example/device-details")

    monkeypatch.setattr(run, "investigate", fail)
    assert run.main() == 1
    raw = (output / "report.json").read_text()
    report = json.loads(raw)
    assert report["status"] == "failed"
    assert report["records"] == [{"case": "completed_before_failure"}]
    assert report["failures"][0]["exception_type"] == "RuntimeError"
    assert "private" not in raw and "/home/" not in raw
    assert (output / "SHA256SUMS").is_file()
