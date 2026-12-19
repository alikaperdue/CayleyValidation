# SPDX-License-Identifier: Apache-2.0
"""Scientific fixtures and report safety; no tests of CK multiplication."""

import hashlib
import json

import pytest

from . import run
from .experiments import CASES, Engine, run_case

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("level", [3, 4])
def test_paper_cases_and_counterexamples_without_gpu(level):
    engine = Engine("cpu", "float64")
    for case in CASES:
        rows = list(run_case(case, engine, level, 702075, 2, [4, 20, 40]))
        assert rows
        for row in rows:
            assert row["checks"], (case, row["label"])
            assert all(row["checks"].values()), (case, row["label"], row["checks"])
            json.dumps(row, allow_nan=False)
    assert engine.gpu_calls == 0


def test_report_preserves_failure_and_refuses_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "provenance", lambda: {"reviewed_pdf_sha256": run.PAPER_SHA256})

    def unavailable(*args):
        raise RuntimeError("private path /home/private-user/build and SECRET=do-not-record")

    monkeypatch.setattr(run, "Engine", unavailable)
    output = tmp_path / "validation-output" / "unavailable"
    args = ["--backend", "gpu", "--output", str(output)]
    # Mocked setup only: no device query or GPU experiment is performed.
    assert run.main(args) == 1
    original = (output / "report.json").read_bytes()
    report = json.loads(original)
    assert report["state"] == "failed" and report["jobs_completed"] == []
    assert report["failures"] == [{"code": "setup_exception", "type": "RuntimeError"}]
    assert report["product_counts"]["products"] == 0
    assert b"private-user" not in original and b"SECRET" not in original
    assert (output / "SHA256SUMS").read_text().split()[0] == hashlib.sha256(original).hexdigest()
    with pytest.raises(SystemExit):
        run.main(args)
    assert (output / "report.json").read_bytes() == original


def test_complete_report_has_comparable_inputs_and_rejects_wrong_pdf(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "provenance", lambda: {"reviewed_pdf_sha256": run.PAPER_SHA256})
    output = tmp_path / "validation-output" / "success"
    args = [
        "--backend",
        "cpu",
        "--levels",
        "3",
        "--samples",
        "1",
        "--cases",
        "formula",
        "--output",
        str(output),
    ]
    assert run.main(args) == 0
    report = json.loads((output / "report.json").read_text())
    assert report["state"] == "complete"
    assert report["jobs_completed"] == report["jobs_requested"] == [["formula", 3]]
    assert len(report["rows"]) == 3
    repeated = list(run_case("formula", Engine(), 3, 702075, 1, [4, 12, 20, 30, 40]))
    assert [row["input_sha256"] for row in repeated] == [
        row["input_sha256"] for row in report["rows"]
    ]
    wrong_pdf = tmp_path / "private-name.pdf"
    wrong_pdf.write_bytes(b"not the reviewed paper")
    failed = tmp_path / "validation-output" / "wrong-pdf"
    assert run.main(["--backend", "cpu", "--paper", str(wrong_pdf), "--output", str(failed)]) == 1
    text = (failed / "report.json").read_text()
    assert "private-name" not in text
    assert json.loads(text)["provenance"]["supplied_pdf_sha256"] != run.PAPER_SHA256
