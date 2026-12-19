# SPDX-License-Identifier: Apache-2.0
"""CPU checks of paper cases, finite controls and report integrity."""

import json

import numpy as np
import pytest

from . import run
from .experiments import CASES, Engine, exact_characteristic, input_digest, run_case

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("case", CASES)
def test_paper_experiments(case):
    result = run_case(case, Engine(), 261213949, 2, [2, 4], [4], 8)
    assert result["checks"]
    assert all(result["checks"].values()), result


def test_polynomial_certificate_refuses_rounding():
    with pytest.raises(ValueError):
        exact_characteristic(np.eye(4) * 1.00000001)


def test_report_completeness_freshness_and_sanitization(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)
    output = tmp_path / "cpu"
    args = ["--backend", "cpu", "--cases", "examples", "--output", str(output)]
    assert run.main(args) == 0
    original = (output / "report.json").read_bytes()
    report = json.loads(original)
    assert report["state"] == "passed"
    assert report["parameters"]["cases"] == [c["id"] for c in report["cases"]]
    assert report["compiled_gpu_calls"] == 0 and report["product_vectors"] > 0
    assert str(tmp_path) not in original.decode()
    assert "/home/" not in original.decode()
    assert report["cases"][0]["input_sha256"] == input_digest(report["cases"][0])
    assert (output / "SHA256SUMS").read_text() == run.digest(
        output / "report.json"
    ) + "  report.json\n"
    with pytest.raises(SystemExit):
        run.main(args)
    assert (output / "report.json").read_bytes() == original
    wrong = tmp_path / "wrong.pdf"
    wrong.write_bytes(b"not the reviewed version")
    assert (
        run.main(["--backend", "cpu", "--paper", str(wrong), "--output", str(tmp_path / "bad-pdf")])
        == 1
    )
    bad = json.loads((tmp_path / "bad-pdf/report.json").read_text())
    assert bad["state"] == "failed" and bad["cases"] == []
    assert bad["failures"][0]["code"] == "reviewed_pdf_mismatch"


def test_gpu_setup_failure_saves_report_without_running_gpu(tmp_path, monkeypatch):
    # Simulated setup failure: this CPU test never opens a GPU device.
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)

    def unavailable(*args):
        raise RuntimeError("simulated prerequisite failure at /private/path")

    monkeypatch.setattr(run, "Engine", unavailable)
    output = tmp_path / "missing-device"
    assert run.main(["--backend", "gpu", "--output", str(output)]) == 1
    raw = (output / "report.json").read_text()
    report = json.loads(raw)
    assert report["state"] == "failed" and not report["cases"]
    assert report["compiled_gpu_calls"] == report["product_vectors"] == 0
    assert "/private/path" not in raw


def test_case_failure_keeps_earlier_measurements_and_continues(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)
    original = run.run_case

    def fail_middle(case, *args):
        if case == "cubic":
            raise ValueError("simulated measurement failure")
        return original(case, *args)

    monkeypatch.setattr(run, "run_case", fail_middle)
    output = tmp_path / "partial"
    assert (
        run.main(
            [
                "--backend",
                "cpu",
                "--cases",
                "examples",
                "cubic",
                "nonreal",
                "--points",
                "8",
                "--output",
                str(output),
            ]
        )
        == 1
    )
    report = json.loads((output / "report.json").read_text())
    assert report["state"] == "failed"
    assert [c["id"] for c in report["cases"]] == ["examples", "nonreal"]
    assert report["failures"] == [{"case": "cubic", "code": "case_exception", "type": "ValueError"}]
