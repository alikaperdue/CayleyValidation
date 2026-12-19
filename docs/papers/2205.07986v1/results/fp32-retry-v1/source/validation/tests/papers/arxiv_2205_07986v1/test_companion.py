"""Checks of paper transcription and report behavior, not of kernel primitives."""

import json

import CayleyKernel as ck
import numpy as np
import pytest

from . import experiments as ex
from . import run

pytestmark = pytest.mark.cpu


def test_distinct_positive_branches_and_split_formula():
    rows = list(ex.finite([1, 2, 3, 4]))
    assert all(not ex.failed(row) for row in rows)
    assert all(
        row["mismatches"] > 0
        for row in rows
        if row["case"] == "C1_highest_bit_degree" and row["scope"]["level"] >= 3
    )
    branches = rows[-3]["branch_counts"]
    assert min(branches.values()) > 0


def test_printed_discrepancy_is_not_silently_corrected():
    rows = list(ex.textual_discrepancies())
    assert all(not ex.failed(row) for row in rows)
    assert rows[0]["mismatches"] > 0
    witness = rows[1]["witnesses"][0]
    assert witness == dict(a=0, b=0, an=0, bn=0, oracle=0, printed_or_candidate=1)
    assert rows[2]["classification"] == "proposed_correction"
    assert rows[2]["mismatches"] == 0


def test_extension_investigations_cover_structured_cases():
    rows = list(ex.large_indices([8, 128], 3, 7)) + list(ex.associators(3))
    assert all(not ex.failed(row) for row in rows)
    assert rows[-1]["nonassociative_triples"] > 0
    assert rows[-2]["nonassociative_triples"] == 0


def test_cpu_dense_uses_no_gpu(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("CPU suite attempted device multiplication")

    monkeypatch.setattr(ck, "multiply", forbidden)
    rows = list(ex.dense([2, 3], 3, 7, "cpu", "float64"))
    assert len(rows) == 12
    assert all(not ex.failed(row) for row in rows)
    for n in (2, 3):
        ordinary = [
            r["input_sha256"]
            for r in rows
            if r["case"] == "E6_dense_ordinary" and r["scope"]["level"] == n
        ]
        split = [
            r["input_sha256"]
            for r in rows
            if r["case"] == "E6_dense_split" and r["scope"]["level"] == n
        ]
        assert ordinary == split


def test_fresh_output_and_failure_report(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "ROOT", tmp_path)
    output = tmp_path / "validation-output/failed"
    args = ["--mode", "cpu", "--output", str(output), "--paper", str(tmp_path / "absent.pdf")]
    assert run.main(args) == 2
    report = json.loads((output / "report.json").read_text())
    assert report["errors"][0]["phase"] == "paper_identity"
    assert str(tmp_path) not in (output / "report.json").read_text()
    original = (output / "report.json").read_bytes()
    with pytest.raises(FileExistsError):
        run.main(args)
    assert (output / "report.json").read_bytes() == original
    assert (output / "SHA256SUMS").is_file()


def test_nonfinite_measurements_remain_serializable_failures(monkeypatch):
    monkeypatch.setattr(ck, "cpu_multiply", lambda a, b: np.full(len(a), np.nan))
    rows = list(ex.dense([1], 1, 7, "cpu", "float64"))
    assert all(ex.failed(row) and not row["finite"] for row in rows)
    assert all(row["max_residual"] is None for row in rows)
    json.dumps(rows, allow_nan=False)


def test_float32_report_metadata_serializes_without_a_device():
    # Only exercise host record construction/serialization. This is not FP32 device evidence.
    rows = list(ex.dense([3], 1, 7, "cpu", "float32"))
    assert type(rows[0]["tolerance"]["eps"]) is float
    assert rows[0]["tolerance"]["eps"] == float(np.finfo(np.float32).eps)
    json.dumps(rows, allow_nan=False)


def test_missing_gpu_produces_error_without_fallback(tmp_path, monkeypatch):
    # Simulated missing prerequisite only. No device API or GPU experiment runs in this test.
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "snapshot", lambda output, ck: {"source_id": "test-fixture"})
    monkeypatch.setattr(ck, "cp", None)
    output = tmp_path / "validation-output/no-gpu"
    assert run.main(["--mode", "gpu", "--output", str(output)]) == 2
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "error"
    assert report["records"] == 0
    assert report["errors"][0]["phase"] == "gpu_prerequisites"
