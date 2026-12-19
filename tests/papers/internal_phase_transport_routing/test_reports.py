# SPDX-License-Identifier: Apache-2.0
"""Integration checks for scientific controls and durable, private reports."""

import json

import pytest

from . import run

pytestmark = pytest.mark.cpu


def small_args(output):
    return [
        "--backend",
        "cpu",
        "--levels",
        "4",
        "--samples",
        "1",
        "--steps",
        "16",
        "--burn-in",
        "0",
        "--loads",
        "1",
        "15",
        "--probes",
        "8",
        "--output",
        str(output),
    ]


def test_complete_controls_freshness_and_privacy(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)
    out = tmp_path / "complete"
    assert run.main(small_args(out)) == 0
    before = (out / "report.json").read_bytes()
    report = json.loads(before)
    assert report["state"] == "passed"
    assert report["product_counts"]["dense_calls"] > 0
    assert report["product_counts"]["compiled_gpu_calls"] == 0
    assert [b["id"] for b in report["cases"]] == list(run.CASES)
    assert all(len(b["rows"]) == b["expected_rows"] for b in report["cases"])
    assert report["source_unchanged_during_run"]
    assert "/home/" not in before.decode() and str(tmp_path) not in before.decode()
    assert (out / "SHA256SUMS").read_text() == run.digest(out / "report.json") + "  report.json\n"
    with pytest.raises(SystemExit):
        run.main(small_args(out))
    assert before == (out / "report.json").read_bytes()


def test_partial_failure_is_saved_and_later_cases_run(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)

    def fail(*args):
        yield {"measurement": 1}
        raise ValueError("private /home/reviewer/workspace")

    monkeypatch.setitem(run.DISPATCH, "unbinding", fail)
    out = tmp_path / "failure"
    assert run.main(small_args(out) + ["--cases", "unbinding", "capacity"]) == 1
    raw = (out / "report.json").read_text()
    report = json.loads(raw)
    assert report["cases"][0]["rows"] == [{"measurement": 1}]
    assert report["cases"][0]["state"] == "failed"
    assert report["cases"][1]["state"] == "measured"
    assert "private" not in raw


def test_bad_pdf_is_a_recorded_setup_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)
    paper = tmp_path / "wrong.pdf"
    paper.write_bytes(b"wrong")
    out = tmp_path / "wrong"
    assert run.main(small_args(out) + ["--paper", str(paper)]) == 1
    report = json.loads((out / "report.json").read_text())
    assert report["failures"][0]["code"] == "reviewed_pdf_mismatch"
    assert report["cases"] == []


def test_nonfinite_measurement_cannot_corrupt_report(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setitem(run.DISPATCH, "capacity", lambda *args: iter([{"bad": float("nan")}]))
    out = tmp_path / "nonfinite"
    assert run.main(small_args(out) + ["--cases", "capacity"]) == 1
    report = json.loads((out / "report.json").read_text())
    assert report["state"] == "failed" and report["cases"][0]["rows"] == []


def test_gpu_setup_failure_has_no_fallback_without_opening_device(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(run, "provenance", lambda backend: {})

    def unavailable(*args):
        raise RuntimeError("private device path")

    monkeypatch.setattr(run, "Engine", unavailable)
    out = tmp_path / "gpu-failure"
    assert run.main(["--backend", "gpu", "--output", str(out)]) == 1
    raw = (out / "report.json").read_text()
    report = json.loads(raw)
    assert report["state"] == "failed" and report["cases"] == []
    assert report["product_counts"]["compiled_gpu_calls"] == 0
    assert "private device path" not in raw
