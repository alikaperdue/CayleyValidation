"""Scientific and report-integrity checks; no tests of kernel primitives."""

import json

import numpy as np
import pytest

from . import experiments as ex
from . import run

pytestmark = pytest.mark.cpu


def test_bracket_correction_and_pole_regressions():
    assert ex.exact_witness()["status"] == "pass"
    rows = list(ex.transformations(ex.Arithmetic("cpu", "float64"), 191201351, 4, 2e-11))
    assert all(r["status"] == "pass" for r in rows)
    census = rows[0]
    assert len(census["triples"]) == 512
    assert np.count_nonzero(census["printed_residuals"]) == 168
    assert any(r.get("printed_relative_defect", 0) > 0.1 for r in rows)


def test_regularity_analytic_derivatives_against_step_scan():
    rows = list(ex.regularity(ex.Arithmetic("cpu", "float64"), 2e-11))
    assert all(r["status"] == "pass" for r in rows if "regularity" in r["case"])
    scans = [r for r in rows if r["case"] == "derivative-step-scan"]
    assert max(r["max_jacobian_error"] for r in scans if r["h"] == 1e-5) < 2e-8
    assert scans[2]["max_jacobian_error"] < scans[0]["max_jacobian_error"] / 1000


def test_anisotropic_sign_exposes_cubic_cancellation():
    ar = ex.Arithmetic("cpu", "float64")
    rows = list(ex.series(ar, [1], 8192, 2e-11))
    signs = {r["lattice"]: r for r in rows if r["case"] == "zeta-sign"}
    radical = signs["radical"]
    assert np.linalg.norm(radical["predicted_printed_defect"]) > 0.1
    assert np.linalg.norm(signs["cubic"]["predicted_printed_defect"]) < 1e-12
    np.testing.assert_allclose(
        radical["printed_derivative_defect"], radical["predicted_printed_defect"], atol=2e-5, rtol=0
    )
    assert np.linalg.norm(radical["proposed_derivative_defect"]) < 2e-5
    assert rows[-1]["status"] == "pass"


def test_report_retains_failure_without_paths_and_refuses_overwrite(tmp_path, monkeypatch):
    # Mock setup: this never queries a device or executes a GPU experiment.
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "provenance", lambda output, mode: {"test": "mock"})

    def unavailable(mode, precision):
        raise RuntimeError("private /path/must/not/be/published")

    monkeypatch.setattr(ex, "Arithmetic", unavailable)
    output = tmp_path / "validation-output" / "missing-device"
    args = ["--mode", "gpu", "--output", str(output)]
    assert run.main(args) == 1
    original = (output / "report.json").read_bytes()
    report = json.loads(original)
    assert report["status"] == "failed" and report["record_count"] == 0
    assert report["failures"] == [{"case": "setup", "kind": "RuntimeError"}]
    assert b"private /path" not in original
    with pytest.raises(SystemExit):
        run.main(args)
    assert (output / "report.json").read_bytes() == original


def test_nonfinite_measurement_preserves_strict_report(tmp_path):
    report = {"records": [{"observed": [float("nan"), float("inf")], "status": "fail"}]}
    run.checkpoint(tmp_path, report)
    saved = json.loads((tmp_path / "report.json").read_text())
    assert saved["records"][0]["observed"] == ["nan", "inf"]
    assert "report.json" in (tmp_path / "SHA256SUMS").read_text()
