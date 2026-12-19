# SPDX-License-Identifier: Apache-2.0
"""Verify scientific analysis and report integrity, not CK multiplication."""

import json

import numpy as np
import pytest

from . import run
from .experiments import analyze_trajectory, normalized_tangent, trajectory_inputs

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
        "4",
        "--bootstrap",
        "100",
        "--orbit-trials",
        "1",
        "--steps",
        "40",
        "--burn-in",
        "0",
        "--output",
        str(output),
    ]


def test_spectral_analysis_known_signal_and_offset():
    t = np.arange(200)
    states = np.column_stack([3 + np.cos(2 * np.pi * t / 5), -7 + np.sin(2 * np.pi * t / 5)])
    result = analyze_trajectory(states)
    assert result["fft_peak_frequency"] == pytest.approx(0.2)
    assert result["fft_peak_energy"] == pytest.approx(1)
    assert result["pca_energy_fractions"] == pytest.approx([0.5, 0.5])
    assert result["pca_participation_ratio"] == pytest.approx(2)
    assert sum(result["fft_energy_fractions"]) == pytest.approx(1)


def test_analytic_tangent_against_independent_central_difference():
    matrix = np.array([[1, 2, -0.2], [-0.5, 1, 0], [0.3, 0, 2]])
    x = np.array([1.0, 2, -3])
    x /= np.linalg.norm(x)
    w = np.array([2.0, -1, 0])
    w /= np.linalg.norm(w)
    _, tangent = normalized_tangent(matrix @ x, matrix @ w)

    def f(z):
        a = matrix @ z
        return a / np.linalg.norm(a)

    h = 1e-5
    finite_difference = (f(x + h * w) - f(x - h * w)) / (2 * h)
    np.testing.assert_allclose(tangent, finite_difference, atol=1e-9, rtol=0)


def test_complete_cpu_report_and_overwrite_refusal(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)
    output = tmp_path / "complete"
    assert run.main(small_args(output)) == 0
    before = (output / "report.json").read_bytes()
    report = json.loads(before)
    assert report["state"] == "passed"
    assert report["source_unchanged_during_run"]
    assert report["product_counts"]["compiled_gpu_calls"] == 0
    assert [b["id"] for b in report["cases"]] == list(run.CASES)
    for block in report["cases"]:
        assert block["state"] == "measured"
        assert len(block["rows"]) == block["expected_rows"]
    trajectory = next(b for b in report["cases"] if b["id"] == "trajectories")
    operator = next(b for b in report["cases"] if b["id"] == "operators")
    assert [r["input_sha256"] for r in trajectory["rows"]] == [
        r["input_sha256"] for r in operator["rows"]
    ]
    assert "/home/" not in before.decode() and str(tmp_path) not in before.decode()
    assert (output / "SHA256SUMS").read_text() == run.digest(
        output / "report.json"
    ) + "  report.json\n"
    with pytest.raises(SystemExit):
        run.main(small_args(output))
    assert (output / "report.json").read_bytes() == before


def test_failure_checkpoint_and_remaining_cases(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)

    def interrupted(*args):
        yield {"partial_measurement": 0.125}
        raise ValueError("private /home/reviewer/path")

    monkeypatch.setitem(run.DISPATCH, "statistics", interrupted)
    output = tmp_path / "failure"
    assert run.main(small_args(output) + ["--cases", "statistics", "zero_search"]) == 1
    raw = (output / "report.json").read_text()
    report = json.loads(raw)
    assert report["cases"][0]["rows"] == [{"partial_measurement": 0.125}]
    assert report["cases"][0]["state"] == "failed"
    assert report["cases"][1]["state"] == "measured"
    assert "private" not in raw


def test_nonfinite_measurement_cannot_corrupt_json(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)

    def nonfinite(*args):
        yield {"measurement": float("nan")}

    monkeypatch.setitem(run.DISPATCH, "statistics", nonfinite)
    output = tmp_path / "nonfinite"
    assert run.main(small_args(output) + ["--cases", "statistics"]) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["cases"][0]["rows"] == []
    assert report["cases"][0]["state"] == "failed"


def test_gpu_prerequisite_failure_is_recorded_without_opening_device(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(run, "provenance", lambda backend: {})

    def unavailable(*args):
        raise run.PrerequisiteError("required_gpu_device_or_library_unavailable")

    monkeypatch.setattr(run, "Engine", unavailable)
    output = tmp_path / "simulated-no-gpu"
    assert run.main(["--backend", "gpu", "--levels", "4", "--output", str(output)]) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["state"] == "failed"
    assert report["cases"] == []
    assert report["product_counts"]["compiled_gpu_calls"] == 0


def test_pdf_identity_failure_preserves_sanitized_report(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)
    pdf = tmp_path / "private.pdf"
    pdf.write_bytes(b"wrong version")
    output = tmp_path / "bad-pdf"
    assert run.main(small_args(output) + ["--paper", str(pdf)]) == 1
    raw = (output / "report.json").read_text()
    report = json.loads(raw)
    assert report["failures"][0]["code"] == "reviewed_pdf_mismatch"
    assert report["cases"] == [] and "private.pdf" not in raw


def test_disagreement_is_a_measurement_not_a_runner_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)

    def disagree(e, args):
        for i in range(run.expected_rows("statistics", args)):
            yield {"trial": i, "printed_comparison": {"residual": 0.3}}

    monkeypatch.setitem(run.DISPATCH, "statistics", disagree)
    assert run.main(small_args(tmp_path / "disagree") + ["--cases", "statistics"]) == 0


def test_input_pairing_independent_of_selection_and_precision():
    cpu = run.parser().parse_args(small_args("unused"))
    gpu = run.parser().parse_args(
        small_args("unused") + ["--backend", "gpu", "--dtype", "float32", "--levels", "4", "8"]
    )
    for a, b in zip(trajectory_inputs(cpu, 4, 0, "full"), trajectory_inputs(gpu, 4, 0, "full")):
        assert np.array_equal(a, b)
