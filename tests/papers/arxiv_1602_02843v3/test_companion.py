# SPDX-License-Identifier: Apache-2.0
"""CPU verification of paper claims and report integrity; no GPU execution."""

import hashlib
import json

import pytest

from . import experiments as ex
from . import run

pytestmark = pytest.mark.cpu


def test_finite_claims_and_controls():
    records = list(ex.exact_cases(3, [8, 128], 6, 160202843))
    assert len(records) == 16 * 3 + 16 * 2 + 27
    assert all(r["passed"] for r in records), [r for r in records if not r["passed"]]
    controls = [r for r in records if r["case"] == "negative-control-drop-block"]
    assert len(controls) == 8
    assert all(r["counterexample"]["lhs"] != r["counterexample"]["incorrect_rhs"] for r in controls)


def test_reduction_extension_includes_every_finite_pair():
    for p in range(64):
        for q in range(64):
            a, b, factor = ex.reduce_pair(p, q)
            assert ex.sign(p, q) == factor * ex.sign(a, b), (p, q, a, b)
    records = list(ex.dense_cases(ex.Engine("cpu", "float64"), [3, 4], 2, 19))
    assert len(records) == 18
    assert all(r["passed"] for r in records)
    assert all(r["tolerance"] == 0 for r in records if r["parameters"].get("family") == "integer")


def test_fresh_checkpointed_reports_and_failure_preservation(tmp_path, monkeypatch):
    # Constrain the production output root to an isolated pytest directory.
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)
    args = ["--mode", "cpu", "--max-n", "1", "--samples", "1", "--widths", "8", "--levels", "3"]
    output = tmp_path / "ok"
    assert run.main(args + ["--output", str(output)]) == 0
    original = (output / "report.json").read_bytes()
    report = json.loads(original)
    assert report["record_count"] == report["expected_records"] == 64
    assert report["arithmetic"]["gpu_product_calls"] == 0
    assert report["provenance"]["source_sha256"]
    assert str(tmp_path).encode() not in original
    assert (output / "SHA256SUMS").read_text() == hashlib.sha256(
        original
    ).hexdigest() + "  report.json\n"
    with pytest.raises(SystemExit):
        run.main(args + ["--output", str(output)])
    assert (output / "report.json").read_bytes() == original
    with pytest.raises(SystemExit):
        run.main(args + ["--output", str(tmp_path.parent / "outside")])
    bad_pdf = tmp_path / "private-paper.pdf"
    bad_pdf.write_bytes(b"wrong version")
    failed = tmp_path / "pdf-failure"
    assert run.main(args + ["--output", str(failed), "--paper", str(bad_pdf)]) == 1
    data = json.loads((failed / "report.json").read_text())
    assert data["errors"] == [{"stage": "provenance", "type": "ValueError"}]
    assert data["records"] == []

    def unavailable(*args):
        raise RuntimeError("private path must not leak")

    monkeypatch.setattr(ex, "Engine", unavailable)
    failed = tmp_path / "gpu-prerequisite-failure"
    assert run.main(["--mode", "gpu", "--output", str(failed)]) == 1
    data = json.loads((failed / "report.json").read_text())
    assert data["errors"] == [{"stage": "gpu-prerequisites", "type": "RuntimeError"}]
    assert "private path" not in (failed / "report.json").read_text()
    assert data["arithmetic"]["gpu_product_calls"] == 0


def test_partial_measurements_survive_interruption(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)

    def interrupted(*args):
        yield ex.record("completed-measurement", {}, 1)
        raise KeyboardInterrupt

    monkeypatch.setattr(ex, "exact_cases", interrupted)
    output = tmp_path / "interrupted"
    assert run.main(["--mode", "cpu", "--output", str(output)]) == 1
    data = json.loads((output / "report.json").read_text())
    assert data["status"] == "interrupted"
    assert data["record_count"] == 1
    assert data["records"][0]["case"] == "completed-measurement"


def test_wheel_provenance_cannot_inherit_parent_git_identity():
    nested = run.ROOT / ".venv/lib/python/site-packages"
    assert run.git_identity(nested) == {"head": None, "dirty": None}
