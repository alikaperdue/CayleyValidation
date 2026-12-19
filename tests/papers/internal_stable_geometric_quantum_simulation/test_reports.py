# SPDX-License-Identifier: Apache-2.0
"""CPU integration checks for report integrity and experiment orchestration."""

import json

import pytest

from . import run
from .experiments import seeded

pytestmark = pytest.mark.cpu


def small_args(output):
    return [
        "--backend",
        "cpu",
        "--levels",
        "4",
        "--operator-levels",
        "4",
        "--samples",
        "2",
        "--noise-samples",
        "2",
        "--output",
        str(output),
    ]


def test_complete_cpu_report_freshness_and_privacy(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)
    output = tmp_path / "complete"
    assert run.main(small_args(output)) == 0
    before = (output / "report.json").read_bytes()
    report = json.loads(before)
    assert report["state"] == "passed"
    assert report["product_counts"]["compiled_gpu_calls"] == 0
    assert report["product_counts"]["vectors"] > 0
    assert [b["id"] for b in report["cases"]] == list(run.CASES)
    for block in report["cases"]:
        assert block["state"] == "measured"
        assert len(block["rows"]) == block["expected_rows"]
    assert report["provenance"]["source_sha256"]["experiment/experiments.py"]
    assert str(tmp_path) not in before.decode() and "/home/" not in before.decode()
    assert (output / "SHA256SUMS").read_text() == run.digest(
        output / "report.json"
    ) + "  report.json\n"
    with pytest.raises(SystemExit):
        run.main(small_args(output))
    assert (output / "report.json").read_bytes() == before


def test_claim_disagreement_does_not_become_run_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)

    def disagree(*args):
        for i in range(4):
            yield {
                "trial": i,
                "claim": {"absolute_residual": 0.25, "within_arithmetic_tolerance": False},
            }

    monkeypatch.setitem(run.DISPATCH, "dense", disagree)
    output = tmp_path / "disagree"
    assert run.main(small_args(output) + ["--cases", "dense"]) == 0
    assert json.loads((output / "report.json").read_text())["state"] == "passed"


def test_case_failure_preserves_partial_and_continues(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)

    def interrupted(*args):
        yield {"partial_measurement": 0.125}
        raise ValueError("private /home/reviewer/path")

    monkeypatch.setitem(run.DISPATCH, "dense", interrupted)
    output = tmp_path / "partial"
    assert run.main(small_args(output) + ["--cases", "dense", "orbits"]) == 1
    raw = (output / "report.json").read_text()
    report = json.loads(raw)
    assert report["cases"][0]["rows"] == [{"partial_measurement": 0.125}]
    assert report["cases"][0]["state"] == "failed"
    assert report["cases"][1]["state"] == "measured"
    assert "/home/reviewer" not in raw


def test_nonfinite_row_rejected_without_corrupting_report(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)

    def nonfinite(*args):
        yield {"bad": float("inf")}

    monkeypatch.setitem(run.DISPATCH, "dense", nonfinite)
    output = tmp_path / "nonfinite"
    assert run.main(small_args(output) + ["--cases", "dense"]) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["state"] == "failed" and report["cases"][0]["rows"] == []


def test_bad_pdf_saves_failed_report(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)
    pdf = tmp_path / "private.pdf"
    pdf.write_bytes(b"wrong PDF")
    output = tmp_path / "bad-pdf"
    assert run.main(small_args(output) + ["--paper", str(pdf)]) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["state"] == "failed" and report["cases"] == []
    assert report["failures"][0]["code"] == "reviewed_pdf_mismatch"


def test_simulated_gpu_setup_failure_saves_report_without_gpu_use(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(run, "provenance", lambda backend: {})

    def unavailable(*args):
        raise RuntimeError("private device setup path")

    monkeypatch.setattr(run, "Engine", unavailable)
    output = tmp_path / "no-gpu"
    assert run.main(["--backend", "gpu", "--output", str(output)]) == 1
    raw = (output / "report.json").read_text()
    report = json.loads(raw)
    assert report["state"] == "failed" and report["cases"] == []
    assert report["product_counts"]["compiled_gpu_calls"] == 0
    assert "private device setup path" not in raw


def test_common_input_streams_do_not_depend_on_scan_selection():
    # Seeded inputs can be paired across CPU/GPU, FP32/FP64 and partial reruns.
    a = seeded(123, "dense", 5, 3).normal(size=8)
    seeded(123, "noise", 8, 0).normal(size=256)
    b = seeded(123, "dense", 5, 3).normal(size=8)
    assert a.tolist() == b.tolist()
    assert a.tolist() != seeded(124, "dense", 5, 3).normal(size=8).tolist()


def test_sparse_gpu_dispatch_refuses_missing_compiled_symbol(monkeypatch):
    # Only the dispatch guard is exercised; no device is opened or called.
    import CayleyKernel._sparse as sparse

    from .experiments import Engine, PrerequisiteError

    monkeypatch.setattr(sparse, "_sparse_kernel_handle", lambda dtype: None)

    def forbidden(*args):
        raise AssertionError("public sparse API must never be called when it could fall back")

    monkeypatch.setattr(run.ck, "sparse_multiply", forbidden)
    engine = Engine.__new__(Engine)
    engine.backend, engine.dtype = "gpu", "float64"
    with pytest.raises(PrerequisiteError, match="required_compiled_sparse_entrypoint_unavailable"):
        engine.sparse_product({3: 1, 10: 1}, {6: 1, 15: -1}, 2**17)
