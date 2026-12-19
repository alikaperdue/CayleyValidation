# SPDX-License-Identifier: Apache-2.0
"""CPU checks of companion claims and report integrity, never of CK primitives."""

import hashlib
import json
from pathlib import Path

import pytest

from . import run
from .experiments import Engine, run_case, scientific_digest

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize(
    "case", ["real_involutions", "shears", "matrix_example", "table1", "remark4"]
)
def test_paper_cases(case):
    result = run_case(case, Engine(), 260627798, 2, [1, 2, 4])
    assert result["checks"]
    assert all(result["checks"].values())


def test_finite_classification():
    result = run_case("finite_dual", Engine(), 260627798, 2, [1])
    assert all(result["checks"].values())
    assert all(
        row["accepted"]
        for row in result["rows"]
        if "mu1=1,mu2=2" not in row["label"] and "mu1=2,mu2=1" not in row["label"]
    )
    assert {row["parameter_pair_count"] for row in result["rows"]} == {16, 81, 256}


def test_reports_preserve_failures_and_refuse_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)
    output = tmp_path / "failed-paper"
    paper = tmp_path / "different.pdf"
    paper.write_bytes(b"different reviewed source")
    args = ["--backend", "cpu", "--cases", "table1", "--paper", str(paper), "--output", str(output)]
    assert run.main(args) == 1
    original = (output / "report.json").read_bytes()
    report = json.loads(original)
    assert report["state"] == "failed"
    assert report["cases"] == []
    assert report["failures"][0]["code"] == "reviewed_pdf_mismatch"
    assert str(tmp_path) not in original.decode()
    assert (output / "SHA256SUMS").read_text().split()[0] == hashlib.sha256(original).hexdigest()
    with pytest.raises(SystemExit):
        run.main(args)
    assert original == (output / "report.json").read_bytes()


def test_gpu_setup_failure_is_reported_without_fallback(tmp_path, monkeypatch):
    # No GPU calls: simulate an unavailable device before constructing an engine.
    def unavailable(*args):
        raise RuntimeError("private path /home/private must not leak")

    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(run, "Engine", unavailable)
    assert (
        run.main(["--backend", "gpu", "--cases", "table1", "--output", str(tmp_path / "no-gpu")])
        == 1
    )
    text = (tmp_path / "no-gpu/report.json").read_text()
    report = json.loads(text)
    assert report["state"] == "failed"
    assert report["compiled_gpu_calls"] == 0
    assert report["cases"] == []
    assert "/home/private" not in text


def test_successful_report_has_replayable_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)
    args = ["--backend", "cpu", "--cases", "table1", "--output", str(tmp_path / "good")]
    assert run.main(args) == 0
    report = json.loads((tmp_path / "good/report.json").read_text())
    result = report["cases"][0]
    saved = result.pop("scientific_sha256")
    assert saved == scientific_digest(result)
    assert report["product_vectors"] > 0
    assert report["provenance"]["source_sha256"]
    assert str(Path.home()) not in json.dumps(report)
