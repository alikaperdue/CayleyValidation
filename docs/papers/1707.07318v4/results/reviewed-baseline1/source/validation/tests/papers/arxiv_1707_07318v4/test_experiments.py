"""Verify paper adapters and discrepancy reporting; never test kernel primitives."""

import json

import pytest

from .experiments import Products, dense_cases, exact_cases
from .run import main

pytestmark = pytest.mark.cpu


def test_paper_formula_audit():
    rows = {r["case"]: r for r in exact_cases(16, 3)}
    assert rows["candidate-elimination"]["violations"] == 0
    for case in ("12.13-printed", "12.14-printed"):
        assert rows[case]["status"] == "contradicted"
        assert rows[case.replace("printed", "repair")]["status"] == "pass"
    assert all(
        r["violations"] == 0
        for key, r in rows.items()
        if key.startswith(("section13", "table14", "transpose"))
    )
    assert rows["tree"]["violations"] == 0


def test_kernel_backed_paper_laws():
    rows = dense_cases(Products("cpu", "float64"), [3, 4], 2, 1234)
    assert all(r["status"] == "pass" for r in rows if r["case"] == "dense-law")
    for row in rows:
        if row["case"] == "zero-divisor-family" and row["role"] == "paper-claim":
            assert row["nonzero_products"] == 0
        if row.get("octonion_control"):
            assert row["nonzero_samples"] == 0


def test_report_identity_and_no_overwrite(tmp_path, monkeypatch):
    from . import run

    # Keep this verification output under the required ignored output root.
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "provenance", lambda: {"source_sha256": {}})
    args = [
        "--mode",
        "cpu",
        "--levels",
        "3",
        "--samples",
        "1",
        "--cutoff",
        "8",
        "--max-bit",
        "1",
        "--output",
        "validation-output/test",
    ]
    assert main(args) == 0
    saved = (tmp_path / "validation-output/test/report.json").read_bytes()
    report = json.loads(saved)
    assert report["status"] == "complete"
    assert report["parameters"]["seed"] == 170707318
    assert not report["failures"]
    with pytest.raises(FileExistsError):
        main(args)
    assert (tmp_path / "validation-output/test/report.json").read_bytes() == saved


def test_failure_report_is_retained(tmp_path, monkeypatch):
    from . import run

    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "provenance", lambda: {})

    def unavailable(*_):
        raise RuntimeError("private path must not be saved")

    monkeypatch.setattr(run, "Products", unavailable)
    assert main(["--mode", "gpu", "--output", "validation-output/failure"]) == 2
    saved = (tmp_path / "validation-output/failure/report.json").read_text()
    assert "private path" not in saved
    assert json.loads(saved)["status"] == "error"
