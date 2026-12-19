# SPDX-License-Identifier: Apache-2.0
"""Verify the paper implementation and report contract, not CayleyKernel primitives."""

import json

import numpy as np
import pytest
import sympy as sp

from . import run
from .experiments import Engine, modular_certificate, run_case

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize(
    "case", ["block_schur", "spectrum_orbits", "constructions", "printed_spectral_lift", "stiefel"]
)
def test_paper_controls(case):
    records = run_case(case, Engine(), [8, 16], 2, 517)
    assert records
    for record in records:
        assert all(record["checks"].values()), record


def test_integer_certificate_against_exact_linear_algebra():
    # Exercise row swaps, skipped columns, singular cases and nonsingular cases.
    for matrix in ([[0, 2], [3, 4]], [[0, 1, 2], [0, 2, 4]], [[1, 2], [2, 4]]):
        a = np.array(matrix, dtype=float)
        result = modular_certificate(a)
        assert result["rank_mod_prime"] == sp.Matrix(matrix).rank()
        if a.shape[0] == a.shape[1]:
            assert result["determinant_mod_prime"] == int(sp.Matrix(matrix).det()) % 65521
    assert not modular_certificate(np.array([[0.5]]))["eligible"]


def test_all_cases_produce_serializable_measurements():
    for case in (
        "block_schur",
        "spectrum_orbits",
        "constructions",
        "printed_spectral_lift",
        "stiefel",
    ):
        records = run_case(case, Engine(), [8, 16, 32], 2, 517)
        # NumPy booleans must not escape into checkpoints or prevent failure reports.
        assert json.loads(json.dumps(records, allow_nan=False)) == records


def test_report_refuses_overwrite_and_excludes_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)
    output = tmp_path / "fresh"
    argv = [
        "--backend",
        "cpu",
        "--samples",
        "1",
        "--dimensions",
        "8",
        "--cases",
        "constructions",
        "--output",
        str(output),
    ]
    assert run.main(argv) == 0
    original = (output / "report.json").read_bytes()
    report = json.loads(original)
    assert report["state"] == "complete"
    assert report["execution"]["compiled_gpu_calls"] == 0
    assert len(report["cases"]) == 1
    assert str(tmp_path).encode() not in original
    assert b"/home/" not in original
    with pytest.raises(SystemExit):
        run.main(argv)
    assert (output / "report.json").read_bytes() == original
    for name in ("report.json", "report.md"):
        assert run.digest(output / name) + "  " + name in (output / "SHA256SUMS").read_text()


def test_setup_failure_keeps_sanitized_report(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)

    def unavailable(*args):
        raise RuntimeError("private path /home/person/private/library.so")

    monkeypatch.setattr(run, "Engine", unavailable)
    output = tmp_path / "failure"
    assert run.main(["--backend", "gpu", "--output", str(output)]) == 1
    content = (output / "report.json").read_text()
    report = json.loads(content)
    assert report["state"] == "error"
    assert report["failures"][0]["exception_type"] == "RuntimeError"
    assert "private path" not in content
    assert "compiled_gpu_calls" not in content


def test_scientific_failure_is_preserved_and_returns_nonzero(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)

    def disputed(*args):
        yield {
            "case": "spectrum_orbits",
            "dimension": 32,
            "sample": 0,
            "checks": {"printed_claim": False},
            "measurements": {"residual": 1},
        }

    monkeypatch.setattr(run, "iter_case", disputed)
    output = tmp_path / "disputed"
    assert (
        run.main(["--backend", "cpu", "--cases", "spectrum_orbits", "--output", str(output)]) == 1
    )
    report = json.loads((output / "report.json").read_text())
    assert report["state"] == "completed_with_failures"
    assert report["cases"][0]["state"] == "complete"
    assert report["failures"][0]["kind"] == "scientific_check"


def test_output_boundary_and_cpu_precision(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path / "allowed")
    with pytest.raises(SystemExit):
        run.main(["--backend", "cpu", "--output", str(tmp_path / "outside")])
    with pytest.raises(SystemExit):
        run.main(
            ["--backend", "cpu", "--dtype", "float32", "--output", str(tmp_path / "allowed" / "x")]
        )


def test_interrupt_keeps_completed_measurements(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)

    def interrupted(*args):
        yield {
            "case": "stiefel",
            "dimension": 8,
            "sample": 0,
            "checks": {"control": True},
            "measurements": {"residual": 0},
        }
        raise KeyboardInterrupt

    monkeypatch.setattr(run, "iter_case", interrupted)
    output = tmp_path / "interrupted"
    assert run.main(["--backend", "cpu", "--cases", "stiefel", "--output", str(output)]) == 1
    report = json.loads((output / "report.json").read_text())
    assert report["state"] == "interrupted"
    assert len(report["records"]) == 1
