# SPDX-License-Identifier: Apache-2.0
"""Checks of scientific witnesses and report integrity; no kernel correctness tests."""

import json

import numpy as np
import pytest

from . import run
from .experiments import Engine, angle_discrepancies, norm, roots, square_root, weighted

pytestmark = pytest.mark.cpu


def test_folded_argument_reproduces_discrepancy_with_complex_control():
    evidence = angle_discrepancies(Engine("cpu", "float64"), 8)
    assert evidence["passed"]
    assert evidence["quaternion_negative_scalar_log_homogeneity_defect"] == -2
    q4 = next(r for r in evidence["records"] if r["dimension"] == 4 and r["k"] == 4)
    assert q4["symbolic_defect_exact"] == "-8"
    assert not q4["printed_power_equation_agrees"]
    assert all(
        r["symbolic_defect_exact"] == "0" for r in evidence["records"] if r["dimension"] == 2
    )
    assert all(r["passed"] for r in evidence["complex_control"])


def test_weighted_classification_retains_equality_boundary_and_strict_witness():
    evidence = weighted(Engine("cpu", "float64"), 4, 150501670, 1, 4)
    assert evidence["passed"]
    axis = evidence["trajectories"][1]["measurements"]
    boundary = next(r for r in axis if r["k"] == 2 and r["u"] == 4 and r["v"] == 2)
    strict = next(r for r in axis if r["k"] == 2 and r["u"] == 4.001 and r["v"] == 2)
    assert boundary["strong_prediction"] and boundary["log_stability_ratio"] == 0
    assert not strict["strong_prediction"] and strict["log_stability_ratio"] > 0


def test_printed_root_cancellation_is_not_silently_repaired():
    a = np.array([-1.0, 1e-12, 0, 0])
    assert square_root(a, stable=False) is None
    b = square_root(a, stable=True)
    assert float(norm(Engine("cpu", "float64").product(b, b) - a)) < 1e-15
    result = roots(Engine("cpu", "float64"), 4, 150501670, 1)
    assert result["passed"]
    assert any(r["status"] == "zero_rounded_denominator" for r in result["records"])


def test_fresh_complete_report_and_refused_overwrite(tmp_path):
    output = tmp_path / "new"
    args = [
        "--backend",
        "cpu",
        "--dimensions",
        "2",
        "--samples",
        "1",
        "--cutoff",
        "4",
        "--output",
        str(output),
    ]
    assert run.main(args) == 0
    before = (output / "report.json").read_bytes()
    report = json.loads(before)
    assert report["state"] == "passed" and len(report["cases"]) == report["expected_cases"] == 6
    assert (output / "SHA256SUMS").read_text() == run.digest(
        output / "report.json"
    ) + "  report.json\n"
    with pytest.raises(SystemExit):
        run.main(args)
    assert (output / "report.json").read_bytes() == before


def test_mocked_gpu_prerequisite_failure_writes_sanitized_report(tmp_path, monkeypatch):
    # No device query, kernel launch, or GPU experiment is performed by this check.
    def unavailable(backend, dtype):
        assert backend == "gpu"
        raise RuntimeError("sensitive /home/example/credential/path must not appear")

    monkeypatch.setattr(run, "Engine", unavailable)
    output = tmp_path / "failed"
    assert run.main(["--backend", "gpu", "--output", str(output)]) == 1
    text = (output / "report.json").read_text()
    report = json.loads(text)
    assert report["state"] == "failed" and report["product_calls"] == 0
    assert report["failures"] and report["failures"][0]["error_type"] == "RuntimeError"
    assert "sensitive" not in text and "/home/" not in text and str(tmp_path) not in text


def test_wrong_paper_identity_is_recorded_without_copying_pdf(tmp_path):
    paper = tmp_path / "private-name.pdf"
    paper.write_bytes(b"different document")
    output = tmp_path / "wrong-paper"
    assert run.main(["--backend", "cpu", "--paper", str(paper), "--output", str(output)]) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["state"] == "failed"
    assert (
        report["provenance"]["supplied_pdf_sha256"] != report["provenance"]["reviewed_pdf_sha256"]
    )
    assert not any(p.suffix == ".pdf" for p in output.iterdir())
