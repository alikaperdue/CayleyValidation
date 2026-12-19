# SPDX-License-Identifier: Apache-2.0
"""CPU paper-level regressions and report safety, independent of GPU availability."""

import hashlib
import json

import numpy as np
import pytest

from . import run
from .experiments import CASES, Engine, classical_product, run_case

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("case", CASES)
def test_paper_cases(case):
    result = run_case(case, Engine(), 12070996, 3, [1, 2, 4, 8, 16], [1, 2, 4, 16])
    assert result["rows"]
    assert result["passed"], [r for r in result["rows"] if not r["passed"]]


def test_literal_unit_witness():
    # Printed construction gives (0,2) on real unit pairs; equation (2) gives (1,0).
    u, v = classical_product(
        Engine(), np.array([1.0]), np.array([0.0]), np.array([1.0]), np.array([0.0])
    )
    assert u.tolist() == [0.0]
    assert v.tolist() == [2.0]


def test_reports_refuse_overwrite_and_preserve_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)
    out = tmp_path / "failed"
    monkeypatch.setattr(run, "provenance", lambda output: {"reviewed_pdf_sha256": run.PAPER_SHA256})

    def unavailable(*args):
        raise RuntimeError("private local path must not be serialized")

    monkeypatch.setattr(run, "Engine", unavailable)
    args = ["--backend", "gpu", "--output", str(out)]
    assert run.main(args) == 1
    report = json.loads((out / "report.json").read_text())
    assert report["state"] == "failed"
    assert report["completed_cases"] == []
    assert report["failures"][0]["exception_type"] == "RuntimeError"
    assert "private local path" not in (out / "report.json").read_text()
    before = (out / "report.json").read_bytes()
    with pytest.raises(SystemExit):
        run.main(args)
    assert (out / "report.json").read_bytes() == before


def test_successful_report_is_complete_and_checksummed(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)
    out = tmp_path / "success"
    assert (
        run.main(
            [
                "--backend",
                "cpu",
                "--samples",
                "2",
                "--dimensions",
                "1",
                "4",
                "--cutoffs",
                "1",
                "2",
                "--output",
                str(out),
            ]
        )
        == 0
    )
    report = json.loads((out / "report.json").read_text())
    assert report["completed_cases"] == list(CASES)
    assert report["state"] == "complete"
    assert not report["failures"]
    assert report["ck_products"] > 0
    for line in (out / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == expected
